"""Replay a one-bit source-rounding change through two full CPU graphs."""
import hashlib
import json
import sys

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.numpy_helper import to_array, from_array
import onnxruntime as ort
from safetensors.numpy import save_file
from tokenizers import Tokenizer

from int8_graph import digest, initializers, require, snapshot
from qwen_trace import EXAMPLE_PROMPTS, STOP, top

VOCAB = 151_936
PROMPT = EXAMPLE_PROMPTS[3]
MODES = ("export", "one_bit", "ideal")
UP = "/model/layers.0/mlp/up_proj/MatMul_quant"
DOWN = "/model/layers.0/mlp/down_proj/MatMul_quant"


def input_ids(tokenizer):
    # Match the explicit system message used by the lean-quantization runs.
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{PROMPT}<|im_end|>\n<|im_start|>assistant\n")
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    require(len(ids) == 39, "unexpected template or tokenizer")
    return ids


def patch(raw, changes, moved):
    """Change only named bytes of the original serialized protobuf, with no graph rewrite."""
    tensors = initializers(onnx.load_from_string(raw))
    starts, offsets = {}, set()
    result = bytearray(raw)
    for event in changes:
        name = event.moved_weight if moved else event.base_weight
        row = event.moved if moved else event.channel
        b = tensors[name]
        if name not in starts:
            data = b.raw_data
            start = raw.find(data)
            require(data and start >= 0 and raw.find(data, start + 1) < 0, "ambiguous matrix payload")
            starts[name] = start
        require(b.data_type == TensorProto.INT8 and len(b.dims) == 2 and
                0 <= row < b.dims[0] and 0 <= event.output < b.dims[1], "invalid byte coordinate")
        offset = starts[name] + row * b.dims[1] + event.output
        require(offset not in offsets and raw[offset] == event.original % 256 and
                event.alternate != event.original, "duplicate or inconsistent byte edit")
        result[offset] = event.alternate % 256
        offsets.add(offset)
    delta = np.bitwise_xor(np.frombuffer(raw, "u1"), np.frombuffer(result, "u1"))
    require(np.flatnonzero(delta).tolist() == sorted(offsets), "unexpected serialized graph change")
    if len(changes) == 1:
        require(delta.max() == 1, "the example must change only bit zero")
    check = onnx.load_from_string(bytes(result))
    for name, tensor in initializers(check).items():
        if name in starts:
            b = to_array(tensor)
            if moved:
                require(np.all(abs(b[::2].astype("i2") + b[1::2]) <= 128), "unsafe repaired control")
            for event in changes:
                if name == (event.moved_weight if moved else event.base_weight):
                    row = event.moved if moved else event.channel
                    require(int(b[row, event.output]) == event.alternate, "wrong edited initializer")
    return bytes(result)


def session(raw):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(raw, sess_options=options, providers=["CPUExecutionProvider"])


def feed(ids, past=None):
    if past is None:
        past = [np.empty((1, 2, 0, 64), np.float32)] * 48
    n = past[0].shape[2]
    x = {"attention_mask": np.ones((1, n + len(ids)), np.int64),
         "input_ids": np.array([ids], np.int64),
         "position_ids": np.arange(n, n + len(ids), dtype=np.int64)[None, :]}
    for i, tensor in enumerate(past):
        x[f"past_key_values.{i//2}." + ("value" if i % 2 else "key")] = tensor
    return x


def fingerprint(values):
    return [digest(v.tobytes()) for v in values]


def decode(raw, ids):
    runtime = session(raw)
    require([out.name for out in runtime.get_outputs()] ==
            ["logits", *(f"present.{i}.{k}" for i in range(24) for k in ("key", "value"))],
            "invalid graph output order")
    all_steps, tokens, scores = hashlib.sha256(), [], []
    first = None
    current, past = ids, None
    for _ in range(32):
        result = runtime.run(None, feed(current, past))
        if first is None:
            first = fingerprint(result)
        logits, *cache = result
        n = len(ids) + len(tokens)
        require(logits.shape == (1, len(current), VOCAB) and logits.dtype == np.float32 and
                np.isfinite(logits).all(), "invalid logits")
        for i, tensor in enumerate(cache):
            require(tensor.shape == (1, 2, n, 64) and tensor.dtype == np.float32 and
                    np.isfinite(tensor).all(), "invalid KV tensors")
            if past is not None:
                require(tensor[:, :, :-1].tobytes() == past[i].tobytes(), "mutated KV prefix")
        for value in result:
            all_steps.update(value.tobytes())
        score = logits[0, -1].copy()
        scores.append(score)
        token = int(np.argmax(score))
        tokens.append(token)
        if token in STOP:
            break
        current, past = [token], cache
    values = np.stack(scores)
    winners, runners, gaps = top(values)
    require(winners.tolist() == tokens and tokens[-1] in STOP, "example did not complete strictly")
    return {"tokens": tokens, "minimum_gap": float(gaps.min()),
            "outputs_sha256": all_steps.hexdigest(), "scores_sha256": digest(values.tobytes()),
            "prefill_sha256": digest("".join(first).encode())}, first, values, runners


def probe(raw, ids, expected):
    """Expose both integer projections around the intervening dynamic quantizer."""
    m = onnx.load_from_string(raw)
    nodes = {n.name: n for n in m.graph.node}
    up, down = nodes[UP], nodes[DOWN]
    q = next(n for n in m.graph.node if down.input[0] in n.output)
    require(q.op_type == "DynamicQuantizeLinear" and list(q.output)[::2] ==
            [down.input[0], down.input[2]], "unexpected bridge between projections")
    u, i, f = TensorProto.UINT8, TensorProto.INT32, TensorProto.FLOAT
    values = {"x": (up.input[0], u, 896), "z": (up.input[2], u, None),
              "up": (up.output[0], i, 4864), "before": (q.input[0], f, 4864),
              "codes": (q.output[0], u, 4864), "scale": (q.output[1], f, None),
              "zero": (q.output[2], u, None), "down": (down.output[0], i, 896)}
    for j in range(24):
        values[f"hidden{j}"] = (f"/model/layers.{j}/Add_1_output_0", f, 896)
    for name, dtype, width in values.values():
        shape = [] if width is None else [1, None, width]
        m.graph.output.append(helper.make_tensor_value_info(name, dtype, shape))
    observed = session(m.SerializeToString()).run(None, feed(ids))
    require(fingerprint(observed[:49]) == expected, "instrumentation changed model outputs")
    return dict(zip(values, observed[49:], strict=True)), observed[0]


def intervention(raw, ids, location, byte, expected):
    """Modify one unsigned activation *after* quantization for this prefill only."""
    m = onnx.load_from_string(raw)
    index, node = next((i, n) for i, n in enumerate(m.graph.node) if n.name == DOWN)
    src = node.input[0]
    node.input[0] = "patched_activation"
    override = helper.make_node("ScatterND", [src, "patched_location", "patched_value"],
                                ["patched_activation"])
    m.graph.node.insert(index, override)
    m.graph.initializer.extend([from_array(np.asarray([location], dtype="<i8"), "patched_location"),
                                from_array(np.asarray([byte], dtype="u1"), "patched_value")])
    onnx.checker.check_model(m)
    outputs = session(m.SerializeToString()).run(None, feed(ids))
    require(len(outputs) == 49 and fingerprint(outputs) == expected,
            "one-byte intervention did not reproduce all logits and cache outputs")


def analyze(raw, original, alternate, logits, second, folder):
    for key in ("x", "z", "scale", "zero"):
        require(original[key].tobytes() == alternate[key].tobytes(), f"unexpected change in {key}")
    x, z = original["x"][0, :, 485], int(original["z"])
    old, new = original["up"][0], alternate["up"][0]
    up_delta = np.zeros_like(old, dtype="<i8")
    up_delta[:, 4679] = z - x.astype("<i8")
    require(np.array_equal(new.astype("i8") - old, up_delta), "up projection integer error")
    where = np.argwhere(original["codes"] != alternate["codes"])
    require(where.tolist() == [[0, 19, 4679]], "the recorded single activation changed")
    pos = tuple(where[0])
    require((int(original["codes"][pos]), int(alternate["codes"][pos])) == (110, 109),
            "wrong dynamic quantization codes")
    for stage in (original, alternate):
        expected = np.rint(stage["before"] / stage["scale"]) + stage["zero"]
        require(np.array_equal(expected.clip(0, 255).astype("u1"), stage["codes"]),
                "unexpected rounding at the next activation")
    m = onnx.load_from_string(raw)
    name = next(t for t in m.graph.node if t.name == DOWN).input[1]
    row = to_array(initializers(m)[name])[4679].copy()
    down_delta = np.zeros_like(original["down"], dtype="<i8")
    down_delta[0, 19, :] = -row.astype("<i8")
    require(np.array_equal(alternate["down"].astype("i8") - original["down"], down_delta),
            "down projection integer error")
    local = {"x": x.copy(), "z": original["z"], "before_up": old[:, 4679].copy(),
             "after_up": new[:, 4679].copy(), "down_row": row, "before_down": original["down"][0, 19].copy(),
             "after_down": alternate["down"][0, 19].copy()}
    path = folder / "bridge.safetensors"
    save_file(local, path)
    layers = []
    for j in range(24):
        a, b = original[f"hidden{j}"], alternate[f"hidden{j}"]
        layers.append({"layer": j, "changed": int(np.count_nonzero(a.view("u4") != b.view("u4"))),
                       "max_abs": float(abs(a.astype("f8") - b).max())})
    return {"up_zero": z, "up_changed": int(np.count_nonzero(up_delta)),
            "up_max_delta": int(abs(up_delta).max()), "down_location": where.tolist()[0],
            "down_inputs": [float(stage["before"][pos]) for stage in (original, alternate)],
            "down_scale": float(original["scale"]), "down_zero": int(original["zero"]),
            "down_codes": [110, 109], "down_changed": int(np.count_nonzero(down_delta)),
            "position_19": {"activation": int(x[19]), "up": [int(old[19, 4679]), int(new[19, 4679])]},
            "changed_prefill_logits": int(np.count_nonzero(logits.view("u4") != second.view("u4"))),
            "prefill_logits": logits.size, "activation_checks": original["codes"].size,
            "hidden_size": original["hidden0"].size, "hidden": layers,
            "evidence_sha256": digest(path.read_bytes())}


def run(raw, moved, changes, focus, tokenizer_path, folder):
    """Run both layouts for the export, one raw bit and all exact-ratio changes."""
    tok = Tokenizer.from_str(snapshot(tokenizer_path, "tokenizer.json").decode())
    ids = input_ids(tok)
    selected = [c for c in changes if (c.name, c.output, c.channel) == focus]
    require(len(selected) == 1 and len(changes) == 130, "missing the recorded control edits")
    trajectories, witnesses, prefills, scores = {}, {}, {}, {}
    for mode, edits in zip(MODES, [[], selected, changes], strict=True):
        a, b = (patch(raw, edits, False), patch(moved, edits, True)) if edits else (raw, moved)
        path, first, x, runner = decode(a, ids)
        paired, other, y, _ = decode(b, ids)
        require(path == paired and first == other and x.tobytes() == y.tobytes(),
                f"two graph layouts differ for {mode}")
        traces = {"runtime": x, "reference": y, "tokens": np.asarray(path["tokens"], "<u4")[:, None],
                  "runners": runner.astype("<u4")[:, None]}
        save_file(traces, folder / (mode + ".safetensors"))
        path.update(text=tok.decode(path["tokens"]), changed_bytes=len(edits),
                    graph_sha256=digest(a), reordered_sha256=digest(b))
        trajectories[mode], scores[mode], prefills[mode] = path, x[0], first
        if mode != "ideal":
            witnesses[mode] = probe(a, ids, first)
        print(f"{mode}: {path['text']!r}", file=sys.stderr, flush=True)
        del a, b
    first_tokens = [r["tokens"][0] for r in trajectories.values()]
    require(first_tokens == [785, 1, 2304], "the recorded first-token choices changed")
    for mode, r in trajectories.items():
        r["first_scores"] = [float(v) for v in scores[mode][first_tokens]]
    x, y = witnesses["export"], witnesses["one_bit"]
    evidence = analyze(raw, x[0], y[0], x[1], y[1], folder)
    intervention(raw, ids, evidence["down_location"], 109, prefills["one_bit"])
    intervention(patch(raw, selected, False), ids, evidence["down_location"], 110, prefills["export"])
    result = {"schema": "lean-safetensors/qwen-int8-decode-v1", "prompt": PROMPT, "input_ids": ids,
              "system": "You are a helpful assistant.", "runtime": ort.__version__, "threads": 4,
              "provider": "CPUExecutionProvider", "optimization": "ORT_DISABLE_ALL", "vocabulary": VOCAB,
              "modes": trajectories, "bridge": evidence, "both_interventions": True,
              "compared_steps": sum(len(t["tokens"]) for t in trajectories.values())}
    (folder / "decoding.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
