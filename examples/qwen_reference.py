"""Independent, group-at-a-time binary64 evaluation of the Qwen2 layer equations."""
import numpy as np

from qwen_data import PROJECTIONS, QUERY


def evaluate(layer, *, naive):
    cfg, tensors = layer.config, layer.tensors
    x = layer.embeddings.astype(np.float64)
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    length, width = x.shape
    d = width // heads
    state = {}

    def norm(a, key):
        inv = (np.mean(a * a, axis=1, keepdims=True) + cfg["rms_norm_eps"]) ** -0.5
        return a * inv * tensors[key + ".weight"]

    def affine(a, key):
        q, z, scales = [tensors[key + "." + k] for k in ("qweight", "qzeros", "scales")]
        regular = naive and key == QUERY
        order = list(range(8)) if regular else [0, 4, 1, 5, 2, 6, 3, 7]
        shift = 4 * np.array(order, np.int32)
        result = np.zeros((length, scales.shape[1]), np.float64)
        for i in range(z.shape[0]):
            rows = slice(128 * i, 128 * (i + 1))
            values = ((q[rows, :, None] >> shift) & 15).reshape(128, -1)
            zero = ((z[i, :, None] >> shift) & 15).reshape(1, -1)
            result += np.einsum("ik,kj->ij", a[:, rows], values - zero) * scales[i]
        if key + ".bias" in tensors:
            result += tensors[key + ".bias"]
        return result

    # Complex multiplication performs the split-half rotation without a
    # Gather, a sign table, or any frequencies copied from the ONNX graph.
    freq = cfg["rope_theta"] ** (-2 * np.arange(d // 2, dtype=np.float64) / d)
    rotation = np.exp(1j * np.outer(np.arange(length), freq))

    def rotate(a):
        re, im = np.split(a, 2, axis=1)
        b = (re + 1j * im) * rotation
        return np.concatenate((b.real, b.imag), axis=1)

    state["input_norm"] = norm(x, "input_layernorm")
    for key, name in zip(("q", "k", "v"), PROJECTIONS[:3], strict=True):
        state[key] = affine(state["input_norm"], name)
    attention = np.zeros((heads, length, length), dtype=np.float64)
    context = np.empty_like(x)
    for h in range(heads):
        head = slice(d * h, d * (h + 1))
        g = h // (heads // kv)
        group = slice(d * g, d * (g + 1))
        q = rotate(state["q"][:, head])
        k = rotate(state["k"][:, group])
        for i in range(length):
            logits = (k[:i+1] @ q[i]) / np.sqrt(d)
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            attention[h, i, :i+1] = weights
            context[i, head] = weights @ state["v"][:i+1, group]
    state.update(attention=attention, context=context)
    residual = x + affine(context, PROJECTIONS[3])
    state["attn_residual"] = residual
    state["post_norm"] = norm(residual, "post_attention_layernorm")
    gate, up = (affine(state["post_norm"], key) for key in PROJECTIONS[4:6])
    silu = gate * np.exp(-np.logaddexp(0, -gate))
    state["down"] = affine(silu * up, PROJECTIONS[6])
    state["hidden"] = residual + state["down"]
    return state


def compare(layer, measured, *, naive):
    summary = {}
    for key, ref in evaluate(layer, naive=naive).items():
        if ref.shape != measured[key].shape or not np.isfinite(ref).all():
            raise ValueError(f"invalid binary64 reference for {key}")
        delta = measured[key].astype(np.float64) - ref
        peak = float(np.abs(delta).max())
        rel = float(np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-20))
        if not (rel <= 2e-4 and peak <= 1e-3):
            raise ValueError(f"{key} disagreement, relative L2 {rel}, maximum error {peak}")
        summary[key] = {"max_abs": peak, "relative_l2": rel}
    return summary
