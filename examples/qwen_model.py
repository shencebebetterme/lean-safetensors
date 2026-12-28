"""One immutable checkpoint, 28 decoder sessions and a shared full vocabulary head."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import numpy as np
import onnx
from tokenizers import Tokenizer

import awq_capture as cap
import awq_matrix
import qwen_checkpoint as checkpoint
import qwen_data as data
import qwen_decode as decode
import qwen_ort as runtime
from qwen_trace import BIT_CONTROLS, FAULTS, STOP, render

COLUMNS = dict(zip(data.PROJECTIONS, ("q_linear", "k_linear", "v_linear", "o", "gate", "up", "down"),
                   strict=True))


class Weights:
    def __init__(self, folder):
        report, self.nbytes = checkpoint.verify(folder)
        self.folder = folder
        self.report = report
        self.fields = {r["name"]: r for r in report["tensors"]}
        self.cfg = json.loads((folder / "config.json").read_bytes())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if set(json.loads((folder / "generation_config.json").read_bytes())["eos_token_id"]) != STOP:
            raise ValueError("unexpected stop tokens")

    def ids(self, prompt):
        if not 0 < len(prompt) <= 1024 or "<|" in prompt:
            raise ValueError("expected one ordinary user text of at most 1024 characters")
        ids = self.tokenizer.encode(render(prompt), add_special_tokens=False).ids
        if len(ids) > 128:
            raise ValueError("prompt exceeds 128 tokens after applying the chat template")
        return ids

    def array(self, name):
        field = self.fields[name]
        kind = {"I32": "<i4", "F16": "<f2"}[field["dtype"]]
        lo, end = field["file_offsets"]
        view = np.memmap(self.folder / field["shard"], mode="r", dtype=kind,
                         offset=lo, shape=tuple(field["shape"]))
        if view.nbytes != end - lo:
            raise ValueError(f"unexpected byte count for {name}")
        return np.asarray(view)

    def layer(self, i):
        prefix = f"model.layers.{i}."
        block = {name[len(prefix):]: self.array(name) for name in self.fields if name.startswith(prefix)}
        if len(block) != 26:
            raise ValueError(f"unexpected tensor count in decoder {i}")
        return block


def verify_matrix(model, block, name):
    """Select the actual buffers in the MatMulNBits input order at the intended node."""
    n = block[name + ".scales"].shape[1]
    k = block[name + ".qweight"].shape[0]
    node, = (op for op in model.graph.node if list(op.output) == [COLUMNS[name]])
    attrs = {a.name: a.i for a in node.attribute}
    inputs = [name + "." + key for key in ("B", "scales", "zeros")]
    if (node.domain != "com.microsoft" or node.op_type != "MatMulNBits" or
            list(node.input)[1:] != inputs or len(node.attribute) != 5 or
            attrs != {"bits": 4, "accuracy_level": 1, "K": k, "N": n, "block_size": 128}):
        raise ValueError(f"unexpected packed node for {name}")
    result = runtime.verify(block, name, runtime.buffers(model, name))
    scales = block[name + ".scales"]
    small = np.argwhere(scales.view("<u2") < 1024)
    return {**result, "scales": int(scales.size), "subnormals": int(len(small)),
            "examples": [{"group": int(g), "output": int(j),
                          "f16_bits": int(scales.view("<u2")[g, j])} for g, j in small[:16]]}


def wrong_digit(raw, tensors, projection, source, row, col):
    """Read exactly one source digit using sequential physical order. Keep its neighbor intact."""
    if source not in {"qweight", "qzeros"}:
        raise ValueError("expected a packed AWQ source word")
    table = tensors[projection + "." + source]
    if not 0 <= row < table.shape[0] or not 0 <= col < 8 * table.shape[1]:
        raise ValueError("source digit outside the tensor")
    q = int(table[row, col // 8])
    lane = col % 8
    logical = (q >> (4 * (lane // 2 + 4 * (lane % 2)))) & 15
    sequential = (q >> (4 * lane)) & 15
    shift = 4 * (row % 2)
    index = col * (table.shape[0] // 2) + row // 2
    field = projection + (".B" if source == "qweight" else ".zeros")
    model = onnx.load_from_string(raw)
    target, = (v for v in model.graph.initializer if v.name == field)
    packed = bytearray(target.raw_data)
    if ((packed[index] >> shift) & 15) != logical:
        raise ValueError("the unmodified model has the wrong source digit")
    mask = (logical ^ sequential) << shift
    if mask.bit_count() != 1:
        raise ValueError("the selected nibble order does not give a single-bit change")
    packed[index] ^= mask
    target.raw_data = bytes(packed)
    onnx.checker.check_model(model)
    changed = model.SerializeToString()
    if len(raw) != len(changed):
        raise ValueError("the serialized model size changed")
    # Check the entire protobuf, including graph attributes and all unused inputs.
    different = np.frombuffer(raw, np.uint8) != np.frombuffer(changed, np.uint8)
    if np.count_nonzero(different) != 1:
        raise ValueError("expected exactly one changed byte in the entire graph")
    at = int(np.argmax(different))
    if raw[at] ^ changed[at] != mask:
        raise ValueError("unexpected bit mask in the serialized graph")
    return changed, {"file_byte": at, "bit": mask.bit_length()-1, "graph_bytes": len(raw),
                     "initializer_byte": index, "correct": raw[at], "sequential": changed[at]}


def verify_control(raw, block, name, fields, *, layer=0, source="qweight"):
    """Show that the ordinary validator catches the negative control, and locate a differing digit."""
    model = onnx.load_from_string(raw)
    try:
        verify_matrix(model, block, name)
    except runtime.ConversionRejected as exc:
        diagnostic = "B mismatch" if source == "qweight" else "scale or zero-point mismatch"
        if diagnostic not in exc.native["message"]:
            raise
        native = exc.native
    else:
        raise ValueError(f"matrix check unexpectedly accepted the {name} control")
    origin = {key: fields[f"model.layers.{layer}." + name + "." + key] for key in ("qweight", "qzeros", "scales")}
    spans = {key: {"file": item["shard"], "file_offsets": item["file_offsets"]}
             for key, item in origin.items()}
    first = awq_matrix.first_difference(block, name, runtime.buffers(model, name), spans)
    if not first or first["source"] != source:
        raise ValueError("unable to locate a control mismatch")
    return {"changed_layer": layer, "projection": name, "sha256": cap.digest(raw),
            "native": native, "first_difference": first}


def build(weights, modes, threads):
    """One session per layer. Duplicate just the changed layer for each control."""
    originals, controls, entries, faults = [], {}, [], {}
    if modes[0] != "correct" or len(modes) != len(set(modes)):
        raise ValueError("expected one reference and distinct controls")
    cfg = weights.cfg
    late = [m for m in modes if m in BIT_CONTROLS]
    if late and cfg["num_hidden_layers"] != 28:
        raise ValueError("the one-bit controls require the pinned 28-layer model")
    decode.configure(threads)
    with ThreadPoolExecutor(max_workers=min(4, threads)) as pool:
        for i in range(cfg["num_hidden_layers"]):
            block = weights.layer(i)
            raw = runtime.graph(block, cfg, None, expose=bool(late) and i == 27)
            model = onnx.load_from_string(raw)
            futures = {name: pool.submit(verify_matrix, model, block, name) for name in data.PROJECTIONS}
            checks = {name: job.result() for name, job in futures.items()}
            del model
            entries.append({"index": i, "sha256": cap.digest(raw), "projections": checks})
            originals.append(decode.session(raw))
            if i == 0:
                for label in modes[1:]:
                    if label in late:
                        continue
                    name = FAULTS[label]
                    wrong = runtime.wrong_projection(raw, block, name)
                    faults[label] = verify_control(wrong, block, name, weights.fields)
                    controls[label] = decode.session(wrong)
                    del wrong
            if i == 27:
                for label in late:
                    name = FAULTS[label]
                    field, row, col = BIT_CONTROLS[label]
                    wrong, bit = wrong_digit(raw, block, name, field, row, col)
                    error = verify_control(wrong, block, name, weights.fields, layer=i, source=field)
                    faults[label] = dict(error, bit=bit)
                    controls[label] = decode.session(wrong)
                    del wrong
            print(f"Layer {i + 1}/{cfg['num_hidden_layers']} verified, 7 projections", file=sys.stderr,
                  flush=True)
            del raw, block
    head = decode.head_graph(weights.array("model.norm.weight"), cfg)
    plan = {"layers": entries, "controls": faults, "head_sha256": cap.digest(head),
            "projection_count": sum(len(row["projections"]) for row in entries),
            "checked_coefficients": sum(p["checked_coefficients"] for row in entries
                                        for p in row["projections"].values()),
            "scales": sum(p["scales"] for row in entries for p in row["projections"].values()),
            "subnormals": sum(p["subnormals"] for row in entries for p in row["projections"].values())}
    first = [originals[0] if m == "correct" or m in late else controls[m] for m in modes]
    last = [controls[m] if m in late else originals[-1] for m in modes] if late else []
    return Engine(cfg, first, originals[1:-1] if late else originals[1:], decode.session(head),
                  weights.array(data.EMBED), weights.array("lm_head.weight"), last), plan


class Engine:
    def __init__(self, cfg, first, shared, head, lookup, classifier, last):
        self.cfg = cfg
        self.first, self.shared, self.last = first, shared, last
        self.probe = []
        self.head = head
        self.lookup = lookup
        self.classifier = classifier.astype(np.float32, copy=False)

    def stream(self, prompt, limit):
        """Yield [variants,vocabulary] F32 rows. No sampling or logits processor."""
        batch = len(self.first)
        first_cache = [decode.Cache(self.cfg, 1) for _ in self.first]
        common_cache = [decode.Cache(self.cfg, batch) for _ in self.shared]
        last_cache = [decode.Cache(self.cfg, 1) for _ in self.last]
        self.probe = [{} for _ in self.last]
        tokens = np.tile(np.array(prompt, np.int64), (batch, 1))
        stopped = np.zeros(batch, dtype=np.bool_)
        past = 0
        for _ in range(limit):
            x = self.lookup[tokens].astype(np.float32)
            factors = decode.positions(self.cfg, past, x.shape[1])
            outputs = [cache.step(runner, x[i:i+1], factors)
                       for i, (runner, cache) in enumerate(zip(self.first, first_cache, strict=True))]
            x = np.concatenate(outputs, axis=0)
            for runner, cache in zip(self.shared, common_cache, strict=True):
                x = cache.step(runner, x, factors)
            if self.last:
                outputs = [cache.step(runner, x[i:i+1], factors, self.probe[i] if past == 0 else None)
                           for i, (runner, cache) in enumerate(zip(self.last, last_cache, strict=True))]
                x = np.concatenate(outputs, axis=0)
            logits, = self.head.run(["logits"],
                                    {"last": np.ascontiguousarray(x[:, -1]), "classifier": self.classifier})
            if (logits.shape != (batch, self.cfg["vocab_size"]) or logits.dtype != np.float32
                    or not np.isfinite(logits).all()):
                raise ValueError("unexpected vocabulary output")
            choice = np.argmax(logits, axis=-1)
            yield logits, choice, ~stopped
            stopped |= np.isin(choice, list(STOP))
            if stopped.all():
                break
            past += tokens.shape[1]
            tokens = np.where(stopped, 151645, choice)[:, None]
