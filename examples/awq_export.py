"""Read bounded AWQ source ranges and inspect inline MatMulNBits parameters.

This is a buffer comparison. A successful check does not authorize executing
an untrusted graph, nor does it validate surrounding graph semantics.
"""
import os
import stat

import onnx

import awq_capture as cap
import hub

GROUP = 128
MAX_GROUP_GRAPH = 1_000_000
MAX_MATRIX_GRAPH = 150_000_000


def identity(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("expected a regular file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def profile(k, packs, *, whole):
    if whole:
        if not (256 <= k <= 18944 and k % 256 == 0 and 1 <= packs <= 2368):
            raise ValueError("expected 2..148 paired 128-row groups and 1..2368 output packs")
        g = k // GROUP
        # Keep the six-field witness below the awq-check --matrix file limit.
        if (128 + 1 + 6) * g * 8 * packs + 64_008 > 75_000_000:
            raise ValueError("the full matrix exceeds the checker size limit")
    elif not 1 <= packs <= 448 or not k or k % GROUP:
        raise ValueError("expected 1..448 output packs and complete 128-row groups")
    else:
        g = 1
    return {"qweight": ("I32", [k, packs], g * GROUP * 4 * packs),
            "qzeros": ("I32", [k // GROUP, packs], g * 4 * packs),
            "scales": ("F16", [k // GROUP, 8 * packs], g * 16 * packs)}


def select(path, indexed, layer, group):
    """Read three bounded ranges from an immutable release. None selects the full matrix."""
    if group is not None and not 0 <= group < 2**64 // GROUP:
        raise ValueError("group number is out of range")
    path = path.absolute()
    files = {path: identity(path.stat())}
    data, ranges = {}, {}
    for key in ("qweight", "qzeros", "scales"):
        name = f"{layer}.{key}" if layer else key
        count = GROUP if key == "qweight" else 1
        rows = None if group is None else (group * count, count)
        result = hub.run_check(path, ["--index"] if indexed else [], name, False, rows)
        if not result["ok"]:
            raise ValueError(f'{result["code"]}: {result["message"]}')
        t, = result["tensors"]
        if key == "qweight":
            if len(t["shape"]) != 2:
                raise ValueError("expected a rank-two qweight")
            expected = profile(*t["shape"], whole=group is None)
        dtype, shape, size = expected[key]
        if t["name"] != name or t["dtype"] != dtype or t["shape"] != shape:
            raise ValueError(f"expected {name} to be {dtype} {shape}")
        filename = t.get("shard", path.name)
        source = path.parent / filename if indexed else path
        if indexed and (source.parent != path.parent or source.is_symlink()):
            raise ValueError("expected a regular sibling shard")
        span = t if group is None else t["rows"]
        lo, end = span["file_offsets"]
        if end - lo != size or lo < 8:
            raise ValueError(f"invalid planned length for {key}")
        with source.open("rb") as f:
            before = files.setdefault(source, identity(os.fstat(f.fileno())))
            f.seek(lo)
            data[key] = f.read(size)
            if len(data[key]) != size or identity(os.fstat(f.fileno())) != before:
                raise ValueError(f"file changed while reading {key}")
        ranges[key] = {"file": filename, "http_range": span["http_range"]}
        if group is None:
            ranges[key].update(shape=shape, file_offsets=[lo, end])
    if any(identity(p.stat()) != sig for p, sig in files.items()):
        raise ValueError("release changed during projection selection")
    return data, ranges


def candidate(path, k, n, *, node_output=None):
    """Select a unique top-level node. Only inline raw_data can supply its parameters."""
    one = k == GROUP
    limit = MAX_GROUP_GRAPH if one else MAX_MATRIX_GRAPH
    identity(path.stat())
    with path.open("rb") as f:
        identity(os.fstat(f.fileno()))
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"candidate exceeds the {limit}-byte limit")
    model = onnx.load_from_string(raw)
    digest = cap.digest(raw)
    del raw
    graph = model.graph
    if [v.version for v in model.opset_import if v.domain == "com.microsoft"] != [1]:
        raise ValueError("expected com.microsoft opset 1")
    if any(f.domain == "com.microsoft" and f.name == "MatMulNBits" for f in model.functions):
        raise ValueError("ambiguous MatMulNBits function")
    if one and len(graph.node) != 1:
        raise ValueError("expected a single MatMulNBits node")
    nodes = [node for node in graph.node if
             (node_output in node.output if node_output is not None else
              node.op_type == "MatMulNBits" and node.domain == "com.microsoft")]
    if len(nodes) != 1:
        raise ValueError("expected one matching MatMulNBits node, select it with --node-output")
    node, = nodes
    if (node.domain != "com.microsoft" or node.op_type != "MatMulNBits" or len(node.input) != 4
            or len(node.output) != 1 or not node.output[0] or node.overload):
        raise ValueError("expected com.microsoft::MatMulNBits with four inputs and one output")
    attrs = {a.name: a.i for a in node.attribute if a.type == onnx.AttributeProto.INT and not a.ref_attr_name}
    required = {"K": k, "N": n, "bits": 4, "block_size": GROUP}
    if (len(attrs) != len(node.attribute) or attrs.pop("accuracy_level", 0) not in (0, 1)
            or attrs != required):
        raise ValueError(f"expected MatMulNBits attributes {required} and accuracy_level 0 or 1")
    initializers = {t.name: t for t in graph.initializer}
    keys = set(node.input[1:])
    if (len(initializers) != len(graph.initializer) or len(set(node.input)) != 4 or
            any(not name for name in node.input) or not keys <= initializers.keys() or
            (one and len(initializers) != 3) or graph.sparse_initializer):
        raise ValueError("expected three distinct, inline initializer inputs")
    producers = [out for op in graph.node for out in op.output]
    if (keys.intersection(producers) or keys.intersection(t.name for t in graph.input)
            or node.output[0] in initializers or producers.count(node.output[0]) != 1):
        raise ValueError("ambiguous or overridable MatMulNBits buffers")
    g = k // GROUP
    z = (g + 1) // 2
    descriptors = [("B", onnx.TensorProto.UINT8, [n, g, 64], n * g * 64),
                   ("scales", onnx.TensorProto.FLOAT, [n, g], n * g * 4),
                   ("zeros", onnx.TensorProto.UINT8, [n, z], n * z)]
    values = {}
    for name, (key, kind, shape, length) in zip(node.input[1:], descriptors, strict=True):
        tensor = initializers[name]
        if (tensor.data_type != kind or list(tensor.dims) != shape or tensor.external_data or
                tensor.data_location != onnx.TensorProto.DEFAULT or tensor.HasField("segment") or
                len(tensor.raw_data) != length or tensor.int32_data or tensor.float_data or
                tensor.int64_data or tensor.uint64_data or tensor.string_data or tensor.double_data):
            raise ValueError(f"expected dense inline {key} with shape {shape}")
        values[key] = tensor.raw_data
    return values, digest, node.output[0]
