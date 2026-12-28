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
from qwen_trace import FAULTS, STOP, render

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


def verify_control(raw, block, name, fields):
    """Show that the ordinary validator catches the negative control, and locate a differing digit."""
    model = onnx.load_from_string(raw)
    try:
        verify_matrix(model, block, name)
    except runtime.ConversionRejected as exc:
        if "B mismatch" not in exc.native["message"]:
            raise
        native = exc.native
    else:
        raise ValueError(f"matrix check unexpectedly accepted the {name} control")
    source = {key: fields[data.PREFIX + name + "." + key] for key in ("qweight", "qzeros", "scales")}
    spans = {key: {"file": item["shard"], "file_offsets": item["file_offsets"]}
             for key, item in source.items()}
    first = awq_matrix.first_difference(block, name, runtime.buffers(model, name), spans)
    if not first:
        raise ValueError("unable to locate a control mismatch")
    return {"changed_layer": 0, "projection": name, "sha256": cap.digest(raw),
            "native": native, "first_difference": first}


def build(weights, modes, threads):
    """One session per layer. Only the changed first layer is duplicated per control."""
    originals, controls, entries, faults = [], {}, [], {}
    if modes[0] != "correct" or len(modes) != len(set(modes)):
        raise ValueError("expected one reference and distinct controls")
    cfg = weights.cfg
    decode.ort.set_global_thread_pool_sizes(intra_op_num_threads=threads, inter_op_num_threads=1)
    with ThreadPoolExecutor(max_workers=min(4, threads)) as pool:
        for i in range(cfg["num_hidden_layers"]):
            block = weights.layer(i)
            raw = runtime.graph(block, cfg, None)
            model = onnx.load_from_string(raw)
            futures = {name: pool.submit(verify_matrix, model, block, name) for name in data.PROJECTIONS}
            checks = {name: job.result() for name, job in futures.items()}
            del model
            entries.append({"index": i, "sha256": cap.digest(raw), "projections": checks})
            originals.append(decode.session(raw))
            if i == 0:
                for label in modes[1:]:
                    name = FAULTS[label]
                    wrong = runtime.wrong_projection(raw, block, name)
                    faults[label] = verify_control(wrong, block, name, weights.fields)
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
    return Engine(cfg, [originals[0], *controls.values()], originals[1:], decode.session(head),
                  weights.array(data.EMBED), weights.array("lm_head.weight")), plan


class Engine:
    def __init__(self, cfg, first, shared, head, lookup, classifier):
        self.cfg = cfg
        self.first, self.shared = first, shared
        self.head = head
        self.lookup = lookup
        self.classifier = classifier.astype(np.float32, copy=False)

    def stream(self, prompt, limit):
        """Yield [variants,vocabulary] F32 rows. No sampling or logits processor."""
        batch = len(self.first)
        first_cache = [decode.Cache(self.cfg, 1) for _ in self.first]
        common_cache = [decode.Cache(self.cfg, batch) for _ in self.shared]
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
