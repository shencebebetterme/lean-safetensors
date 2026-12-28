"""One complete 128-row AWQ GEMM group converted to two MatMulNBits graphs."""
from dataclasses import dataclass
import struct

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

K = 128
PROVIDER = "CPUExecutionProvider"


@dataclass(frozen=True)
class Run:
    model: bytes
    packed: np.ndarray  # [N, 1, 64] bytes, read back from the serialized graph
    zeros: np.ndarray   # [N, 1], high nibble unused
    scales: np.ndarray  # [N, 1], binary32
    basis: np.ndarray   # observed output [128, N]
    dense: np.ndarray   # observed output [1, N]


def bits(a):
    """Preserve all bits, including the sign of zero."""
    return np.asarray(a, dtype="<f4").view("<u4")


def validate(data):
    n = len(data["scales"]) // 2
    if not n or n % 8 or n > 3584:
        raise ValueError("expected 8 to 3584 outputs in complete packs of eight")
    expected = {"qweight": K * n // 2, "qzeros": n // 2, "scales": 2 * n}
    for name, extent in expected.items():
        if len(data[name]) != extent:
            raise ValueError(f"unexpected {name} length, expected {extent} bytes")
    fields = np.frombuffer(data["scales"], "<u2")
    if np.any((fields < 1024) | (fields >= 31744)):
        raise ValueError("only positive normal F16 scales are supported")
    return n


def reference(data, n, *, naive):
    """Independent decoder following vLLM's signed I32 shifts, no byte rearrangement."""
    shift = 4 * np.array(range(8) if naive else [0, 4, 1, 5, 2, 6, 3, 7], np.int32)

    def extract(key):
        words = np.frombuffer(data[key], "<i4")
        return ((words[:, None] >> shift) & 15).reshape(-1, n)

    centered = extract("qweight") - extract("qzeros")
    scale = np.array([v for v, in struct.iter_unpack("<e", data["scales"])])
    # Integer sums first. A 128-term sum has at most 22 significant bits
    # after including the 11-bit significand of the common binary16 scale.
    return centered * scale, centered.sum(axis=0, keepdims=True) * scale


def pack(data, n, *, naive):
    """Repack from bytes directly. AWQ stores four evens followed by four odds."""
    def lanes(key):
        b = np.frombuffer(data[key], np.uint8)
        pairs = np.stack((b & 15, b >> 4), axis=-1).reshape(-1, n // 8, 2, 4)
        # Negative control omits this step for both the weights and the zero points.
        logical = pairs if naive else pairs.swapaxes(-1, -2)
        return logical.reshape(-1, n)

    digits = lanes("qweight")
    packed = (digits[0::2] | (digits[1::2] << 4)).T.reshape(n, 1, K // 2)
    zeros = lanes("qzeros").reshape(n, 1)
    scales = np.frombuffer(data["scales"], "<f2").astype(np.float32).reshape(n, 1)
    return packed, scales, zeros


def model_bytes(data, n, *, naive):
    names = ["B", "scales", "zeros"]
    init = [numpy_helper.from_array(v, name)
            for v, name in zip(pack(data, n, naive=naive), names, strict=True)]
    op = helper.make_node("MatMulNBits", ["X", *names], ["Y"], domain="com.microsoft",
                          K=K, N=n, bits=4, block_size=K)
    graph = helper.make_graph(
        [op], "AWQ group",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, K])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, n])],
        initializer=init,
    )
    model = helper.make_model(
        graph, ir_version=10, producer_name="lean-safetensors",
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)],
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def execute(data, *, naive):
    n = validate(data)
    model = model_bytes(data, n, naive=naive)
    # The certificate uses bytes from this exact protobuf and observations of
    # this exact session. It never regenerates initializer values from an oracle.
    initializers = {v.name: numpy_helper.to_array(v)
                    for v in onnx.load_from_string(model).graph.initializer}
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=opts, providers=[PROVIDER])
    if session.get_providers() != [PROVIDER]:
        raise RuntimeError("expected a CPU-only ONNX Runtime session")
    basis, dense = (session.run(["Y"], {"X": x})[0] for x in
                    (np.eye(K, dtype=np.float32), np.ones((1, K), dtype=np.float32)))
    oracle = reference(data, n, naive=naive)
    for name, y, expected in zip(("basis", "dense"), (basis, dense), oracle, strict=True):
        if y.dtype != np.float32 or y.shape != expected.shape or not np.isfinite(y).all():
            raise RuntimeError(f"unexpected {name} output type, shape or value")
        diff = np.argwhere(bits(y) != bits(expected))
        if len(diff):
            row, col = diff[0]
            raise RuntimeError(f"runtime disagrees with signed-shift reference at {name}"
                               f"[{row},{col}], naive={naive}")
    return Run(model, initializers["B"], initializers["zeros"], initializers["scales"],
               basis, dense)


def observations(data, good, bad):
    """Keep both measured outputs and actual graph buffers for Lean-only rechecks."""
    from safetensors.numpy import save

    n = validate(data)
    fields = {
        "raw.qweight": np.frombuffer(data["qweight"], "<i4").reshape(K, n // 8),
        "raw.qzeros": np.frombuffer(data["qzeros"], "<i4").reshape(1, n // 8),
        "raw.scales": np.frombuffer(data["scales"], "<f2").reshape(1, n),
    }
    for name, run in (("correct", good), ("naive", bad)):
        fields.update({name + ".B": run.packed, name + ".zeros": run.zeros,
                       name + ".scales": run.scales, name + ".basis": run.basis,
                       name + ".ones": run.dense})
    return save(fields)
