#!/usr/bin/env python3
"""Re-extract two complete BF16 rows and aligned I8 columns from the pinned local releases."""
import argparse
import json
from pathlib import Path
import sys

import ml_dtypes
import numpy as np
from safetensors import safe_open

import hub
import int8_graph as g
from int8_graph import require
from qwen_int8 import classify
from qwen_int8_block import OUTPUTS, ROWS, WIDTH, digest, measure


def extract(row, source, info, rust, raw, inits, nodes):
    meta = row.metadata()
    desc = next(d for d in info["tensors"] if d["name"] == row.name)
    weights = rust.get_tensor(row.name)
    require(desc["dtype"] == "BF16" and desc["shape"] == meta["shape"] and
            weights.dtype == ml_dtypes.bfloat16 and list(weights.shape) == meta["shape"] and
            desc["data_offsets"][0] + info["header_bytes"] + 8 == row.tensor_start,
            f"wrong layout for {row.name}")
    words = weights.view("<u2")[row.output:row.output + 1]
    source.seek(meta["source_byte"])
    bf16 = source.read(2 * WIDTH)
    require(words.tobytes() == bf16 and (words & 32767).max() == (weights.view("<u2") & 32767).max(),
            f"wrong row or missing matrix peak for {row.name}")

    _, name, _, zp = g.parts(nodes[row.name])
    require(name == row.initializer, f"unexpected graph input for {row.name}")
    tensor = inits[name]
    actual = g.array(tensor, "i1")
    scale = g.array(inits[name.removesuffix("_quantized") + "_scale"], "<f4")
    zero = g.array(inits[zp], "i1")
    payload = tensor.raw_data
    require(actual.shape == (WIDTH, OUTPUTS) and scale.shape == zero.shape == () and
            payload == actual.tobytes() and raw.find(payload) == raw.rfind(payload) == row.initializer_start,
            f"wrong payload or layout for {name}")
    start = meta["graph_byte"]
    target = raw[start:start + WIDTH * OUTPUTS:OUTPUTS]
    require(target == actual[:, row.output].tobytes(), f"wrong transposed column for {name}")
    packed = dict(bf16_le=bf16, onnx_i8=target, scale_le=scale.tobytes(), zero_i8=zero.tobytes())

    # The ORT helper operates on the observed row independently of the Lean proof.
    peak, s, z, table, _, counts = classify(words, True)
    expected = measure(packed)
    require(peak == expected["peak"] and s.tobytes() == scale.tobytes() and z.tobytes() == zero.tobytes()
            and table[words].tobytes() == target and counts["half_peaks"] == expected["half_peaks"]
            and all(counts[k] == expected[k + "_differences"] for k in ("ideal", "division64", "reciprocal32")),
            f"ORT or alternative policy disagreement for {row.name}")
    # The chosen rows contain all half peaks of the corresponding full
    # matrices. Verify this selection separately in the external recorder.
    full = weights.view("<u2")
    p, scale_all, zero_all, table_all, _, counts_all = classify(full, True)
    require(p == peak and scale_all.tobytes() == packed["scale_le"] and zero_all.tobytes() == packed["zero_i8"]
            and np.array_equal(table_all[full], actual.T) and
            all(counts[k] == counts_all[k] for k in ("half_peaks", "ideal", "division64", "reciprocal32")),
            f"full matrix differs from the graph or has another changed position in {row.name}")
    require(digest(packed) == row.digest, f"capture differs from the published row for {row.name}")
    print(row.name, row.output, digest(packed), expected)
    return {**meta, **{k: v.hex() for k, v in packed.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new directory for both JSON rows")
    args = p.parse_args()
    require(sys.byteorder == "little", "this adapter requires little-endian NumPy")
    require(not args.output.exists(), "refusing to replace a capture")
    g.verify(args.source, "model.safetensors")
    info = hub.run_check(args.source, [], None, True)
    require(info["ok"] and info["tensor_count"] == 290, "wrong BF16 checkpoint")
    raw = g.snapshot(args.onnx, "model_int8.onnx")
    inits, nodes, _, _ = g.load(raw, None)
    with args.source.open("rb") as f, safe_open(args.source, framework="numpy") as rust:
        rows = [extract(row, f, info, rust, raw, inits, nodes) for row in ROWS]
    args.output.mkdir(parents=True)
    for row, capture in zip(ROWS, rows, strict=True):
        (args.output / row.filename).write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
