#!/usr/bin/env python3
"""Check a local AWQ GEMM group and optionally compare another exporter's packed buffers."""
import argparse
import json
from pathlib import Path
import subprocess

from google.protobuf.message import DecodeError
import numpy as np

import awq
import awq_capture as cap
import awq_export as export
import awq_ort as runtime
import hub

MAX_GRAPH = export.MAX_GROUP_GRAPH


def local(path, indexed, layer, group):
    return export.select(path, indexed, layer, group)


def buffers(path, n):
    values, digest, _ = export.candidate(path, runtime.K, n)
    return values, digest


def compare(path, good, bad, group):
    """Locate a differing nibble even when dequantization hides a simultaneous zero shift."""
    actual, digest = buffers(path, good.packed.shape[0])

    def raw(run):
        return {"B": run.packed.tobytes(), "zeros": run.zeros.tobytes(),
                "scales": run.scales.astype("<f4", copy=False).tobytes()}

    expected = raw(good)
    result = {"sha256": digest, "initializers_match": actual == expected,
              "matches_naive": actual == raw(bad)}
    for key in expected:
        if actual[key] == expected[key]:
            continue
        i = next(i for i, (a, b) in enumerate(zip(expected[key], actual[key], strict=True)) if a != b)
        a, b = expected[key][i], actual[key][i]
        change = {"initializer": key, "byte": i, "expected": a, "actual": b}
        if key == "B":
            side = int((a ^ b) & 15 == 0)
            change.update(input=runtime.K * group + 2 * (i % 64) + side, output=i // 64,
                          expected_q=(a >> (4 * side)) & 15, actual_q=(b >> (4 * side)) & 15)
        else:
            change["output"] = i // 4 if key == "scales" else i
        result["first_difference"] = change
        break
    return result


def verify(data, ranges, layer, group, *, candidate=None, output=None):
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    good, bad = (runtime.execute(data, naive=v) for v in (False, True))
    saved = runtime.observations(data, good, bad)
    metrics = {"shape": list(good.basis.shape),
               "naive_mismatches": int(np.count_nonzero(runtime.bits(good.basis) != runtime.bits(bad.basis))),
               "ones": {"naive_mismatches": int(np.count_nonzero(runtime.bits(good.dense) !=
                                                                  runtime.bits(bad.dense)))}}
    checked = awq.recheck(saved, metrics)
    report = {"schema": "lean-safetensors/awq-group-v1", "ok": True, "layer": layer,
              "group": group, "ranges": ranges, "native": checked}
    if candidate is not None:
        report["candidate"] = compare(candidate, good, bad, group)
        report["ok"] = report["candidate"]["initializers_match"]
    if output is not None and report["ok"]:
        output.mkdir(parents=True)
        (output / "observations.safetensors").write_bytes(saved)
        (output / "correct.onnx").write_bytes(good.model)
        (output / "naive.onnx").write_bytes(bad.model)
        (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", type=Path, help="unsharded local AWQ checkpoint")
    source.add_argument("--index", type=Path, help="Hugging Face shard index")
    source.add_argument("--from-capture", type=Path, help="pinned Qwen capture from awq.py")
    parser.add_argument("--layer", help="projection prefix, default is unprefixed qweight/qzeros/scales")
    parser.add_argument("--group", type=hub.row_number, help="zero-based input group, default 0")
    parser.add_argument("--candidate", type=Path, help="compare inline buffers in a single-group ONNX file")
    parser.add_argument("--output", type=Path, help="optional new folder for the verified reference artifacts")
    args = parser.parse_args()
    if args.from_capture and (args.layer is not None or args.group is not None):
        parser.error("the pinned capture already selects a layer and group")
    try:
        if args.from_capture:
            capture = cap.load(args.from_capture)
            data, layer, group = capture.data, cap.LAYER, 1
            ranges = {k: {"file": cap.SHARDS[0], "http_range": v["http_range"]}
                      for k, v in capture.plans.items()}
        else:
            layer, group = args.layer or "", args.group or 0
            data, ranges = local(args.file or args.index, bool(args.index), layer, group)
        report = verify(data, ranges, layer, group, candidate=args.candidate, output=args.output)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, DecodeError) as exc:
        report = {"ok": False, "message": str(exc)}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
