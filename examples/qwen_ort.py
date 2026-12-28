"""Qwen2 decoder layer 0 with seven packed com.microsoft::MatMulNBits operators."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from safetensors.numpy import save_file

from qwen_data import PROJECTIONS, QUERY

CHECKER = Path(__file__).resolve().parents[1] / ".lake/build/bin/awq-check"
BLOCK = 128


def convert(tensors, name, *, sequential=False):
    """Change the packing axis for a complete projection and pair adjacent zero points."""
    q, z, s = [tensors[f"{name}.{key}"] for key in ("qweight", "qzeros", "scales")]
    k, packs = q.shape
    n, groups = packs * 8, k // BLOCK
    if (k == 0 or k % (2 * BLOCK) or z.shape != (groups, packs) or s.shape != (groups, n)
            or q.dtype != np.int32 or z.dtype != np.int32 or s.dtype != np.float16):
        raise ValueError(f"expected complete pairs of AWQ input groups for {name}")
    if not np.all(np.isfinite(s) & (s > 0)):
        raise ValueError(f"expected positive finite F16 scales for {name}")

    def combine(words):
        b = words.view(np.uint8)
        digits = np.stack((b & 15, b >> 4), axis=-1).reshape(-1, packs, 2, 4)
        logical = digits if sequential else digits.swapaxes(-2, -1)
        a = logical.reshape(-1, n)
        return (a[::2] | (a[1::2] << 4)).T.copy()

    return {"B": combine(q).reshape(n, groups, 64), "zeros": combine(z),
            "scales": s.T.astype(np.float32, order="C")}


class ConversionRejected(ValueError):
    """Preserve the native JSON object for callers that produce structured reports."""

    def __init__(self, name, text):
        self.native = json.loads(text)
        super().__init__(f"{name} conversion rejected: {text[:400]}")


def verify(tensors, name, converted, *, output=None):
    """Check all raw and packed fields with the native Lean validator."""
    fields = {f"raw.{key}": tensors[f"{name}.{key}"] for key in ("qweight", "qzeros", "scales")}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "conversion.safetensors"
        save_file({**fields, **converted}, path)
        proc = subprocess.run([CHECKER, "--matrix", "--", path], capture_output=True,
                              encoding="utf-8", timeout=240)
        if proc.returncode == 1 and not proc.stderr.strip():
            raise ConversionRejected(name, proc.stdout)
        if proc.returncode or proc.stderr.strip():
            raise ValueError(f"{name} conversion rejected: {(proc.stderr or proc.stdout)[:400]}")
        result = json.loads(proc.stdout)
        k, packs = fields["raw.qweight"].shape
        if not result["ok"] or result["checked_coefficients"] != k * packs * 8:
            raise ValueError(f"incomplete Lean check of {name}")
        if output is not None:
            with output.open("xb") as target:
                target.write(path.read_bytes())
    return result


def graph(tensors, cfg, tokens, *, expose=False):
    """Build one bias-aware decoder. tokens=None selects batched past/present KV I/O."""
    cached = tokens is None
    h, heads, kv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = h // heads
    if h % heads or heads % kv or d % 2 or cfg["hidden_act"] != "silu" or cfg["use_sliding_window"]:
        raise ValueError("unsupported Qwen attention or activation configuration")
    nodes, init = [], []

    def const(name, x):
        init.append(numpy_helper.from_array(np.asarray(x), name))
        return name

    def op(kind, name, *xs, **attrs):
        nodes.append(helper.make_node(kind, list(xs), [name], **attrs))
        return name

    def norm(x, name, field):
        squared = op("Mul", name + "_squared", x, x)
        mean = op("ReduceMean", name + "_mean", squared, "last_axis", keepdims=1)
        root = op("Sqrt", name + "_rms", op("Add", name + "_sum", mean, "eps"))
        weight = const(field, tensors[field].astype(np.float32))
        return op("Mul", name, op("Div", name + "_unit", x, root), weight)

    def linear(x, field, name):
        values = convert(tensors, field)
        n, groups, _ = values["B"].shape
        buffers = [const(field + "." + key, values[key]) for key in ("B", "scales", "zeros")]
        bias = field + ".bias"
        y = op("MatMulNBits", name + "_linear" if bias in tensors else name, x, *buffers,
               domain="com.microsoft", bits=4, K=groups * BLOCK, N=n, block_size=BLOCK,
               accuracy_level=1)
        if bias in tensors:
            y = op("Add", name, y, const(bias, tensors[bias].astype(np.float32)))
        return y

    def rope(x, name):
        rotated = op("Gather", name + "_swapped", x, "swap", axis=3 if cached else 2)
        a = op("Mul", name + "_cos", x, "cos")
        b = op("Mul", name + "_sin", rotated, "signed_sin")
        return op("Add", name, a, b)

    const("last_axis", np.array([-1], dtype=np.int64))
    const("eps", np.float32(cfg["rms_norm_eps"]))
    lead = [0, 0] if cached else [tokens]
    const("q_shape", np.array([*lead, heads, d], dtype=np.int64))
    const("kv_shape", np.array([*lead, kv, d], dtype=np.int64))
    const("merged", np.array([*lead, h], dtype=np.int64))
    const("kv_map", np.repeat(np.arange(kv, dtype=np.int64), heads // kv))
    const("swap", np.r_[d//2:d, :d//2].astype(np.int64))
    if not cached:
        const("mask", np.triu(np.full((tokens, tokens), -1e30, np.float32), 1))
    const("root_d", np.float32(np.sqrt(d)))
    if not cached:
        # Fixed positions 0..tokens-1, default Qwen2 RoPE with split halves.
        frequencies = np.float32(cfg["rope_theta"]) ** (-np.arange(0, d, 2, dtype=np.float32) / d)
        angles = np.arange(tokens, dtype=np.float32)[:, None, None] * np.tile(frequencies, 2)
        const("cos", np.cos(angles))
        const("signed_sin", np.sin(angles) * np.repeat(np.array([-1, 1], np.float32), d // 2))

    x = norm("embedding", "input_norm", "input_layernorm.weight")
    q = linear(x, PROJECTIONS[0], "q")
    k = linear(x, PROJECTIONS[1], "k")
    v = linear(x, PROJECTIONS[2], "v")
    q = rope(op("Reshape", "q_heads", q, "q_shape"), "q_rotated")
    k = rope(op("Reshape", "k_heads", k, "kv_shape"), "k_rotated")
    v = op("Reshape", "v_heads", v, "kv_shape")
    if cached:
        k = op("Concat", "present_k", "past_k", k, axis=1)
        v = op("Concat", "present_v", "past_v", v, axis=1)
    exchange = [0, 2, 1, 3] if cached else [1, 0, 2]
    key_order = [0, 2, 3, 1] if cached else [1, 2, 0]
    head_axis = 2 if cached else 1
    qt = op("Transpose", "q_transposed", q, perm=exchange)
    kt = op("Transpose", "k_transposed", op("Gather", "k_repeated", k, "kv_map", axis=head_axis),
            perm=key_order)
    vt = op("Transpose", "v_transposed", op("Gather", "v_repeated", v, "kv_map", axis=head_axis),
            perm=exchange)
    scores = op("Div", "scores", op("MatMul", "logits", qt, kt), "root_d")
    weights = op("Softmax", "attention", op("Add", "causal", scores, "mask"), axis=-1)
    context = op("Transpose", "context_heads", op("MatMul", "weighted", weights, vt), perm=exchange)
    context = op("Reshape", "context", context, "merged")
    attn = linear(context, PROJECTIONS[3], "o")
    residual = op("Add", "attn_residual", "embedding", attn)
    x = norm(residual, "post_norm", "post_attention_layernorm.weight")
    gate = linear(x, PROJECTIONS[4], "gate")
    up = linear(x, PROJECTIONS[5], "up")
    silu = op("Mul", "silu", gate, op("Sigmoid", "sigmoid", gate))
    down = linear(op("Mul", "activated", silu, up), PROJECTIONS[6], "down")
    op("Add", "hidden", residual, down)
    shapes = {name: [tokens, h] for name in
              ("input_norm", "q", "context", "attn_residual", "post_norm", "down", "hidden")}
    shapes.update(k=[tokens, kv * d], v=[tokens, kv * d], attention=[heads, tokens, tokens])
    inputs = {"embedding": [tokens, h]}
    if cached:
        inputs = {"embedding": ["B", "T", h], "cos": [1, "T", 1, d],
                  "signed_sin": [1, "T", 1, d], "mask": ["T", "S"],
                  "past_k": ["B", "P", kv, d], "past_v": ["B", "P", kv, d]}
        shapes = {"hidden": ["B", "T", h], "present_k": ["B", "S", kv, d],
                  "present_v": ["B", "S", kv, d]}
        if expose:
            shapes.update(activated=["B", "T", cfg["intermediate_size"]],
                          down=["B", "T", h], attn_residual=["B", "T", h])

    def values(items):
        return [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in items.items()]

    graph = helper.make_graph(nodes, "Qwen2 cached decoder" if cached else "Qwen2 layer 0",
                              values(inputs), values(shapes), initializer=init)
    model = helper.make_model(graph, ir_version=10, producer_name="lean-safetensors",
                              opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)])
    onnx.checker.check_model(model)
    return model.SerializeToString()


def buffers(model, name):
    initializers = {v.name: v for v in model.graph.initializer}
    return {key: numpy_helper.to_array(initializers[f"{name}.{key}"])
            for key in ("B", "zeros", "scales")}


def wrong_projection(raw, tensors, projection):
    """Replace exactly one projection's weight and zero point with sequentially read data."""
    model = onnx.load_from_string(raw)
    naive = convert(tensors, projection, sequential=True)
    changed = set()
    for t in model.graph.initializer:
        if t.name in (projection + ".B", projection + ".zeros"):
            replacement = naive[t.name.split(".")[-1]].tobytes()
            if t.raw_data != replacement:
                t.raw_data = replacement
                changed.add(t.name)
    if changed != {projection + ".B", projection + ".zeros"}:
        raise ValueError("expected exactly two changed initializers")
    onnx.checker.check_model(model)
    return model.SerializeToString()


def wrong_query(raw, tensors):
    return wrong_projection(raw, tensors, QUERY)


def run(raw, embeddings):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("expected CPU execution only")
    out = session.run(None, {"embedding": embeddings.astype(np.float32)})
    if not all(np.isfinite(x).all() and x.dtype == np.float32 for x in out):
        raise ValueError("unexpected layer output")
    return dict(zip((o.name for o in session.get_outputs()), out, strict=True))
