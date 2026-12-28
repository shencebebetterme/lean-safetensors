#!/usr/bin/env python3
"""Verify a complete AWQ projection against one node of a local ONNX export."""
import argparse
import json
from pathlib import Path
import subprocess

from google.protobuf.message import DecodeError
import numpy as np

import awq_capture as cap
import awq_export as export
import qwen_data as data
import qwen_ort as runtime


def select_capture(folder, layer):
    """Select real checkpoint bytes from a previously pinned layer recording."""
    short = layer.removeprefix(data.PREFIX)
    if short not in data.PROJECTIONS or data.PREFIX + short != layer:
        raise ValueError(f"choose a projection in {data.PREFIX} for the pinned recording")
    captured = data.load(folder)
    raw, ranges = {}, {}
    for key in ("qweight", "qzeros", "scales"):
        desc = captured.descriptors[f"{layer}.{key}"]
        raw[key] = captured.tensors[f"{short}.{key}"].tobytes()
        ranges[key] = {"file": desc["shard"], "http_range": desc["http_range"],
                       "shape": desc["shape"], "file_offsets": desc["file_offsets"]}
    export.profile(*ranges["qweight"]["shape"], whole=True)
    return raw, ranges


def first_difference(tensors, name, actual, ranges):
    """Locate one differing parameter in both layouts after a native rejection.

    Scan one complete field at a time in B, zeros, scales order. The Lean
    check visits parameters in group order, so its first diagnostic may differ.
    """
    expected = runtime.convert(tensors, name)
    n, groups, _ = expected["B"].shape
    for key in ("B", "zeros", "scales"):
        before = expected[key].view(np.uint8).reshape(-1)
        after = actual[key].view(np.uint8).reshape(-1)
        mask = before != after
        if not mask.any():
            continue
        i = int(np.argmax(mask))
        a, b = int(before[i]), int(after[i])
        change = {"initializer": key, "byte": i, "expected": a, "actual": b}
        if key == "scales":
            col, group = divmod(i // 4, groups)
            source = "scales"
            delta = 2 * (group * n + col)
            change.update(output=col, group=group, source_bytes=2)
        else:
            weight = key == "B"
            col, offset = divmod(i, groups * 64 if weight else groups // 2)
            side = int(((a ^ b) & 15) == 0)
            row = 2 * offset + side
            source = "qweight" if weight else "qzeros"
            slot = (col % 8) // 2 + 4 * (col % 2)
            delta = 4 * (row * (n // 8) + col // 8) + slot // 2
            change.update(output=col, group=row // 128 if weight else row,
                          target_nibble=side, source_nibble=slot % 2, source_bytes=1,
                          expected_digit=(a >> (4 * side)) & 15, actual_digit=(b >> (4 * side)) & 15)
            if weight:
                change["input"] = row
        span = ranges[source]
        change.update(source=source, file=span["file"], file_offset=span["file_offsets"][0] + delta)
        return change
    return None


def verify(raw, ranges, layer, graph, node_output=None, witness=None):
    if witness is not None and witness.exists():
        raise FileExistsError(f"refusing to overwrite {witness}")
    k, packs = ranges["qweight"]["shape"]
    g, n = k // export.GROUP, packs * 8
    name = layer or "projection"
    tensors = {f"{name}.{key}": np.frombuffer(v, "<f2" if key == "scales" else "<i4")
               .reshape(ranges[key]["shape"]) for key, v in raw.items()}
    buffers, digest, output = export.candidate(graph, k, n, node_output=node_output)
    converted = {"B": np.frombuffer(buffers["B"], "u1").reshape(n, g, 64),
                 "zeros": np.frombuffer(buffers["zeros"], "u1").reshape(n, g // 2),
                 "scales": np.frombuffer(buffers["scales"], "<f4").reshape(n, g)}
    report = {"schema": "lean-safetensors/awq-matrix-v1", "ok": True,
              "layer": layer, "node_output": output, "graph_sha256": digest,
              "source_sha256": {key: cap.digest(v) for key, v in raw.items()}, "ranges": ranges}
    try:
        report["native"] = runtime.verify(tensors, name, converted, output=witness)
    except runtime.ConversionRejected as exc:
        report.update(ok=False, message=exc.native["message"], native=exc.native)
        try:
            mismatch = first_difference(tensors, name, converted, ranges)
        except ValueError:
            # Invalid source scales cannot define a reference conversion.
            mismatch = None
        if mismatch is not None:
            report["first_difference"] = mismatch
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--file", type=Path, help="unsharded local AWQ checkpoint")
    choices.add_argument("--index", type=Path, help="Hugging Face shard index")
    choices.add_argument("--from-capture", type=Path, help="pinned capture folder from awq_layer.py")
    parser.add_argument("--layer", default="", help="checkpoint prefix before .qweight/.qzeros/.scales")
    parser.add_argument("--candidate", type=Path, required=True, help="local ONNX file with inline weights")
    parser.add_argument("--node-output", help="unique MatMulNBits output tensor, required for multiple nodes")
    parser.add_argument("--witness", type=Path, help="new six-tensor file for awq-check --matrix")
    args = parser.parse_args()
    try:
        if args.from_capture:
            raw, ranges = select_capture(args.from_capture, args.layer)
        else:
            raw, ranges = export.select(args.file or args.index, bool(args.index), args.layer, None)
        report = verify(raw, ranges, args.layer, args.candidate, args.node_output, args.witness)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, DecodeError) as exc:
        report = {"ok": False, "message": str(exc)}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
