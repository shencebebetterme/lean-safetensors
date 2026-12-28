#!/usr/bin/env python3
"""Rebuild the published pair-safe ONNX file from two short permutation descriptions."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.numpy_helper import from_array

import int8_graph as g
from int8_graph import require

PATH = Path(__file__).resolve().parents[1] / "docs/qwen-orders.json"
EXPECTED = "f61d60c24759a3e10e814e873fc44601f9364bf41fc06cec486ac2285a127ef6"


def permutation(size, cycles):
    out = np.arange(size, dtype="<i8")
    seen = set()
    for cycle in cycles:
        require(type(cycle) is list and len(cycle) >= 2, "expected nontrivial cycles")
        for i, j in zip(cycle, cycle[1:] + cycle[:1], strict=True):
            require(type(i) is int and 0 <= i < size and i not in seen and type(j) is int and 0 <= j < size,
                    "not disjoint cycles in bounds")
            seen.add(i)
            out[i] = j
    return out


def orders():
    raw = json.loads(PATH.read_bytes())
    tables = {k: permutation(k, raw[str(k)]) for k in (896, 4864)}
    for key, digest in [(896, "37f50666193e7bdbe53ec1f0e644cbd9544fe5d801b3f0d4f915723388f50f4e"),
                        (4864, "6954a5fe8def78ed1b18e70ada305c51a6fafb253651d22e7fb4a174a11a57a1")]:
        require(g.digest(tables[key].tobytes()) == digest, "wrong order table")
    return tables


def apply(model, tables):
    """Re-emit the graph in node order. Preserve the cross-project initializer names."""
    matrix = g.initializers(model)
    graph = model.graph
    weights = {g.parts(node)[1] for node in graph.node if node.op_type == "MatMulInteger"}
    for i in range(len(graph.initializer) - 1, -1, -1):
        if graph.initializer[i].name in weights:
            del graph.initializer[i]
    fresh, table_names, nodes = {}, {}, []
    for i, node in enumerate(graph.node):
        if node.op_type == "MatMulInteger":
            src, name, _, _ = g.parts(node)
            rows = g.array(matrix[name], "i1")
            k = len(rows)
            order = tables[k]
            if k not in table_names:
                table_names[k] = f"__lean_pair_group_{i}_order"
                graph.initializer.append(from_array(order, table_names[k]))
            if src not in fresh:
                fresh[src] = f"__lean_pair_group_{i}_x"
                nodes.append(onnx.helper.make_node("Gather", [src, table_names[k]], [fresh[src]], axis=-1))
            node.input[0] = fresh[src]
            node.input[1] = f"__lean_pair_ordered_{i}"
            graph.initializer.append(from_array(rows[order], node.input[1]))
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def rebuild(source, output):
    raw = g.snapshot(source, "model_int8.onnx")
    model = apply(onnx.load_from_string(raw), orders())
    data = model.SerializeToString(deterministic=True)
    require(g.digest(data) == EXPECTED, "reconstructed graph differs from the jointly checked artifact")
    with output.open("xb") as handle:
        handle.write(data)
    return {"sha256": EXPECTED, "bytes": len(data), "path": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pinned model_int8.onnx")
    parser.add_argument("output", type=Path, help="new perm.onnx path")
    args = parser.parse_args()
    try:
        print(json.dumps(rebuild(args.source, args.output), indent=2))
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"Repair failed: {exc}") from None


if __name__ == "__main__":
    main()
