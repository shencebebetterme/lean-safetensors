"""Batched Qwen2 CPU prefill and incremental decoding with per-layer KV caches."""
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


@lru_cache(maxsize=1)
def configure(threads):
    """Keep a single intra-op pool for all decoder and classifier sessions."""
    ort.set_global_thread_pool_sizes(intra_op_num_threads=threads, inter_op_num_threads=1)


def session(raw):
    options = ort.SessionOptions()
    options.use_per_session_threads = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    # ORT Python keeps a reference to byte-string models for provider resets.
    # Use short-lived local files so 28 copies of the protobuf are unnecessary.
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "layer.onnx"
        path.write_bytes(raw)
        runner = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    if runner.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("expected CPU execution only")
    return runner


def positions(cfg, past, count):
    """One request per call. Batch members are variants of the same length."""
    d = cfg["hidden_size"] // cfg["num_attention_heads"]
    freq = np.float32(cfg["rope_theta"]) ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    angle = np.arange(past, past + count, dtype=np.float32)[None, :, None, None] * np.tile(freq, 2)
    mask = np.triu(np.full((count, past + count), -1e30, np.float32), past + 1)
    return {"mask": mask, "cos": np.cos(angle),
            "signed_sin": np.sin(angle) * np.repeat(np.array([-1, 1], np.float32), d // 2)}


class Cache:
    """A separate cache for each stream. A reusable layer session holds no token state."""

    def __init__(self, cfg, batch):
        kv = cfg["num_key_value_heads"]
        d = cfg["hidden_size"] // cfg["num_attention_heads"]
        self.k = np.empty((batch, 0, kv, d), np.float32)
        self.v = np.empty_like(self.k)

    def step(self, runner, x, factors, capture=None):
        size = (x.shape[0], self.k.shape[1] + x.shape[1], *self.k.shape[2:])
        feed = {"embedding": x, "past_k": self.k, "past_v": self.v, **factors}
        extra = [] if capture is None else ["activated", "down", "attn_residual"]
        y, k, v, *observed = runner.run(["hidden", "present_k", "present_v", *extra], feed)
        if capture is not None:
            for key, values in zip(["hidden", *extra], [y, *observed], strict=True):
                if values.shape[0] != 1 or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError(f"invalid local probe {key}")
                capture[key] = values[0, -1].copy()
        if (y.shape != x.shape or k.shape != size or v.shape != size or
                not all(np.isfinite(t).all() and t.dtype == np.float32 for t in (y, k, v))):
            raise ValueError("decoder returned an invalid hidden state or cache")
        self.k, self.v = k, v
        return y


def head_graph(norm, cfg):
    """Final RMSNorm and complete vocabulary projection. Pass the 2.18 GB F32 head as input."""
    d, vocab = cfg["hidden_size"], cfg["vocab_size"]
    nodes = [
        helper.make_node("Mul", ["last", "last"], ["squared"]),
        helper.make_node("ReduceMean", ["squared", "axis"], ["mean"], keepdims=1),
        helper.make_node("Add", ["mean", "eps"], ["adjusted"]),
        helper.make_node("Sqrt", ["adjusted"], ["rms"]),
        helper.make_node("Div", ["last", "rms"], ["unit"]),
        helper.make_node("Mul", ["unit", "weight"], ["normalized"]),
        helper.make_node("Gemm", ["normalized", "classifier"], ["logits"], transB=1),
    ]
    init = [numpy_helper.from_array(norm.astype(np.float32), "weight"),
            numpy_helper.from_array(np.array([-1], np.int64), "axis"),
            numpy_helper.from_array(np.float32(cfg["rms_norm_eps"]), "eps")]
    inputs = [helper.make_tensor_value_info("last", TensorProto.FLOAT, ["B", d]),
              helper.make_tensor_value_info("classifier", TensorProto.FLOAT, [vocab, d])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", vocab])]
    g = helper.make_graph(nodes, "Final RMSNorm and LM head", inputs, outputs, initializer=init)
    m = helper.make_model(g, ir_version=10, producer_name="lean-safetensors",
                          opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(m)
    return m.SerializeToString()
