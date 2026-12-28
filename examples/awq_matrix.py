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
                       "shape": desc["shape"]}
    export.profile(*ranges["qweight"]["shape"], whole=True)
    return raw, ranges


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
    checked = runtime.verify(tensors, name, converted, output=witness)
    return {"schema": "lean-safetensors/awq-matrix-v1", "ok": True,
            "layer": layer, "node_output": output, "graph_sha256": digest,
            "source_sha256": {key: cap.digest(v) for key, v in raw.items()},
            "ranges": ranges, "native": checked}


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
