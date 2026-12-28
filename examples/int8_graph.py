"""Bind the two INT8 graph layouts. Only the row-only repair is accepted."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.numpy_helper import to_array

import hub

SOURCE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
EXPORT = "onnx-community/Qwen2.5-0.5B-Instruct"
EXPORT_REV = "22942cb7d7ba4cc81bb4673549ca4d4614469b5e"
PINS = {
    "model.safetensors": (SOURCE, REVISION, "model.safetensors", 988_097_824,
                          "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"),
    "model_int8.onnx": (EXPORT, EXPORT_REV, "onnx/model_int8.onnx", 512_096_557,
                        "41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100"),
    "tokenizer.json": (EXPORT, EXPORT_REV, "tokenizer.json", 7_031_673,
                       "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"),
}
EMBED = "model.embed_tokens.weight"
INT8 = re.compile(r"/model/layers\.(\d+)/(self_attn/[qkov]|mlp/(?:down|up|gate))_proj/MatMul_quant")
BLOCK = 16 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(path, name):
    size, sha = PINS[name][-2:]
    st = path.stat()
    require(stat.S_ISREG(st.st_mode) and st.st_size == size, f"expected {size} bytes in {path}")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == sha, f"{name} SHA-256 mismatch")


def snapshot(path, name=None):
    size = path.stat().st_size
    require(stat.S_ISREG(path.stat().st_mode) and 0 < size <= 600_000_000, "invalid file size or type")
    with path.open("rb") as f:
        data = f.read(size + 1)
    require(len(data) == size, f"{path} size changed while reading")
    if name is not None:
        require((len(data), digest(data)) == PINS[name][-2:], f"wrong length or SHA-256 for {name}")
    return data


def fetch(folder):
    """Download public pins only when explicitly requested. Keep verified files."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    new = 0
    for name, (model, revision, remote, size, _) in PINS.items():
        path = folder / name
        if path.exists() or path.is_symlink():
            verify(path, name)
            continue
        url = f"https://huggingface.co/{model}/resolve/{revision}/{remote}"
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part = Path(tmp) / name
            with part.open("xb") as f:
                for start in range(0, size, BLOCK):
                    stop = min(start + BLOCK, size)
                    body, total = hub.byte_range(url, start, stop - 1)
                    require(total == size and len(body) == stop - start, f"wrong range for {name}")
                    f.write(body)
                    new += len(body)
                    if stop == size or stop % (BLOCK * 8) == 0:
                        print(f"{name} {stop:,} / {size:,}", file=sys.stderr, flush=True)
            verify(part, name)
            os.link(part, path)
    return {"ok": True, "new_response_bytes": new, "directory": str(folder)}


def index_by(items, key, label):
    out = {}
    for item in items:
        name = key(item)
        require(name and name not in out, f"empty or duplicate {label} {name!r}")
        out[name] = item
    return out


def initializers(m):
    values = index_by(m.graph.initializer, lambda t: t.name, "initializer")
    for t in values.values():
        require(not t.external_data and t.data_location == TensorProto.DEFAULT,
                f"external data disallowed for {t.name}")
    return values


def array(tensor, dtype):
    x = to_array(tensor)
    require(x.dtype == np.dtype(dtype), f"{tensor.name} has unexpected dtype {x.dtype}")
    return x


def signed_name(n):
    require(INT8.fullmatch(n.name), f"unknown projection {n.name}")
    return n.name[1:].removesuffix("/MatMul_quant").replace("/", ".") + ".weight"


def parts(n):
    require(n.op_type == "MatMulInteger" and n.domain == "" and len(n.input) == 4 and
            len(n.output) == 1, "expected a four-input MatMulInteger")
    return n.input


def projections(model):
    """Follow each integer weight, input zero point and final scale product."""
    nodes = index_by(model.graph.node, lambda n: n.name, "source node")
    parents = index_by((n for n in nodes.values() if len(n.output) == 1),
                       lambda n: n.output[0], "source node result")
    by_output = {s: n for n in nodes.values() for s in n.output}
    result = index_by((n for n in nodes.values() if n.op_type == "MatMulInteger"),
                      signed_name, "projection")
    for n in result.values():
        x, b, zx, zb = parts(n)
        stem = b.removesuffix("_quantized")
        q = by_output[x]
        mul = nodes[n.name + "_scales_mul"]
        out = nodes[n.name + "_output_scale_mul"]
        cast = parents[out.input[0]]
        require(q.op_type == "DynamicQuantizeLinear" and q.output[0] == x and q.output[2] == zx and
                zb == stem + "_zero_point" and mul.op_type == out.op_type == "Mul" and
                list(mul.input) == [q.output[1], stem + "_scale"] and mul.output[0] == out.input[1] and
                cast.op_type == "Cast" and list(cast.input) == list(n.output),
                f"missing scale, zero point or cast for {n.name}")
    require(len({n.input[1] for n in result.values()}) == len(result), "aliased projection weights")
    observed = {tuple(n.input) for n in model.graph.node if n.op_type == "DequantizeLinear"}
    require(observed == {
        ("/model/embed_tokens/Gather_output_0_quantized", EMBED + "_scale", EMBED + "_zero_point"),
        (EMBED + "_transposed_quantized", EMBED + "_scale", EMBED + "_zero_point")},
        "expected one shared embedding scale")
    g = parents["/model/embed_tokens/Gather_output_0_quantized"]
    tr = parents[EMBED + "_transposed_quantized"]
    head = parents["logits"]
    require(g.op_type == "Gather" and list(g.input) == [EMBED + "_quantized", "input_ids"] and
            tr.op_type == "Transpose" and list(tr.input) == [EMBED + "_quantized"] and
            head.op_type == "MatMul" and head.input[1] == EMBED + "_transposed",
            "expected tied input and output weights")
    return result


@dataclass
class Permutation:
    weight: str
    order_name: str
    order: np.ndarray
    rows: np.ndarray


def metadata(message, skip):
    return {field.name: value for field, value in message.ListFields() if field.name not in skip}


def check_rewrite(base, altered):
    """Accept only a last-axis Gather per activation and paired I8 row moves.

    Check the complete node list in order. Also compare untouched initializers,
    input/output metadata, opset and all other parsed fields of the two models.
    The Lean checker rechecks the concrete row mapping and pair condition.
    """
    require(metadata(base, {"graph"}) == metadata(altered, {"graph"}) and
            metadata(base.graph, {"node", "initializer"}) ==
            metadata(altered.graph, {"node", "initializer"}), "unexpected graph metadata change")
    before, after = initializers(base), initializers(altered)
    nodes = iter(base.graph.node)
    expected = next(nodes, None)
    extra, users, perms = {}, {}, {}
    new_weights, orders = set(), {}
    for node in altered.graph.node:
        if node.op_type == "Gather" and not node.name:
            require(len(node.input) == 2 and len(node.output) == 1 and
                    node == helper.make_node("Gather", node.input, node.output, axis=-1),
                    "expected an unmodified last-axis Gather")
            key = node.output[0]
            require(key and key not in extra, "duplicate Gather output")
            extra[key] = tuple(node.input)
            continue
        require(expected is not None, "trailing node in reordered graph")
        if expected.op_type == "MatMulInteger":
            orig, old_weight, _, _ = parts(expected)
            new, weight, _, _ = parts(node)
            template = onnx.NodeProto()
            template.CopyFrom(expected)
            template.input[0], template.input[1] = new, weight
            require(template == node and new in extra and extra[new][0] == orig,
                    f"wrong activation or changed projection {expected.name}")
            require(users.setdefault(orig, new) == new, "duplicate Gather for an activation")
            index = extra[new][1]
            require(weight not in new_weights and weight not in before and index not in before,
                    "aliased or reused projection initializer")
            new_weights.add(weight)
            if index not in orders:
                orders[index] = array(after[index], "<i8")
            order = orders[index]
            rows = array(after[weight], "i1")
            dims = tuple(before[old_weight].dims)
            require(len(dims) == 2 and rows.shape == dims and order.shape == (dims[0],),
                    f"invalid repair shape at {expected.name}")
            require(np.array_equal(np.sort(order), np.arange(len(order))),
                    f"invalid permutation at {expected.name}")
            require(np.array_equal(array(before[old_weight], "i1")[order], rows),
                    f"weight rows differ at {expected.name}")
            perms[old_weight] = Permutation(weight, index, order, rows)
        else:
            require(expected == node, f"unexpected change to {expected.name}")
        expected = next(nodes, None)
    require(expected is None and set(users.values()) == set(extra), "missing nodes or unused Gather")
    untouched = set(before) - set(perms)
    require(set(after) == untouched | set(orders) | new_weights and
            all(before[k] == after[k] for k in untouched), "unexpected initializer change")
    uses = Counter(order for _, order in extra.values())
    summary = {"gathers": len(extra), "orders": [
        {"width": len(v), "gathers": uses[k], "moved": int(np.count_nonzero(v != np.arange(len(v)))),
         "sha256": digest(v.tobytes())} for k, v in orders.items()]}
    return perms, summary


def load(base_raw, repaired_raw):
    original = onnx.load_from_string(base_raw)
    tensors = initializers(original)
    nodes = projections(original)
    require(len(nodes) == 168, "expected 24 layers of seven signed projections")
    if repaired_raw is None:
        return tensors, nodes, {}, None
    other = onnx.load_from_string(repaired_raw)
    perms, summary = check_rewrite(original, other)
    require(len(perms) == 168 and summary["gathers"] == 96, "incomplete repaired graph")
    onnx.checker.check_model(other)
    summary["sha256"] = digest(repaired_raw)
    return tensors, nodes, perms, summary
