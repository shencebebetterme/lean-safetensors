#!/usr/bin/env python3
"""Check a local AWQ GEMM group and optionally compare another exporter's packed buffers."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess

from google.protobuf.message import DecodeError
import numpy as np
import onnx

import awq
import awq_capture as cap
import awq_ort as runtime
import hub

MAX_GRAPH = 1_000_000


def identity(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("expected a regular file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def local(path, indexed, layer, group):
    """Read three bounded ranges from an immutable release. Preserve the index directory."""
    if group < 0 or group >= 2**64 // runtime.K:
        raise ValueError("group number is out of range")
    path = path.absolute()
    files = {path: identity(path.stat())}
    data, ranges = {}, {}
    for key in ("qweight", "qzeros", "scales"):
        name = f"{layer}.{key}" if layer else key
        count = runtime.K if key == "qweight" else 1
        result = hub.run_check(path, ["--index"] if indexed else [], name, False,
                               (group * count, count))
        if not result["ok"]:
            raise ValueError(f'{result["code"]}: {result["message"]}')
        t, = result["tensors"]
        if key == "qweight":
            if len(t["shape"]) != 2:
                raise ValueError("expected a rank-two qweight")
            k, packs = t["shape"]
            if not 1 <= packs <= 448 or not k or k % runtime.K:
                raise ValueError("expected 1..448 output packs and complete 128-row groups")
            expected = {"qweight": ("I32", [k, packs], runtime.K * 4 * packs),
                        "qzeros": ("I32", [k // runtime.K, packs], 4 * packs),
                        "scales": ("F16", [k // runtime.K, 8 * packs], 16 * packs)}
        dtype, shape, size = expected[key]
        if t["name"] != name or t["dtype"] != dtype or t["shape"] != shape:
            raise ValueError(f"expected {name} to be {dtype} {shape}")
        filename = t.get("shard", path.name)
        source = path.parent / filename if indexed else path
        if indexed and (source.parent != path.parent or source.is_symlink()):
            raise ValueError("expected a regular sibling shard")
        lo, end = t["rows"]["file_offsets"]
        if end - lo != size or lo < 8:
            raise ValueError(f"invalid planned length for {key}")
        with source.open("rb") as f:
            before = files.setdefault(source, identity(os.fstat(f.fileno())))
            f.seek(lo)
            data[key] = f.read(size)
            if len(data[key]) != size or identity(os.fstat(f.fileno())) != before:
                raise ValueError(f"file changed while reading {key}")
        ranges[key] = {"file": filename, "http_range": t["rows"]["http_range"]}
    if any(identity(p.stat()) != sig for p, sig in files.items()):
        raise ValueError("release changed during group selection")
    return data, ranges


def buffers(path, n):
    """Read inline initializers only. Never execute a supplied graph or load external data."""
    identity(path.stat())
    with path.open("rb") as f:
        identity(os.fstat(f.fileno()))
        raw = f.read(MAX_GRAPH + 1)
    if len(raw) > MAX_GRAPH:
        raise ValueError("candidate exceeds the 1000000-byte single-group limit")
    graph = onnx.load_from_string(raw).graph
    if len(graph.node) != 1:
        raise ValueError("expected a single MatMulNBits node")
    node = graph.node[0]
    if node.domain != "com.microsoft" or node.op_type != "MatMulNBits" or len(node.input) != 4:
        raise ValueError("expected com.microsoft::MatMulNBits with four inputs")
    attrs = {a.name: a.i for a in node.attribute if a.type == onnx.AttributeProto.INT}
    required = {"K": runtime.K, "N": n, "bits": 4, "block_size": runtime.K}
    if (len(attrs) != len(node.attribute) or attrs.pop("accuracy_level", 0) not in (0, 1)
            or attrs != required):
        raise ValueError(f"expected MatMulNBits attributes {required} and accuracy_level 0 or 1")
    initializers = {t.name: t for t in graph.initializer}
    if (len(initializers) != 3 or len(graph.initializer) != 3 or len(set(node.input)) != 4 or
            any(not name for name in node.input) or set(initializers) != set(node.input[1:]) or
            graph.sparse_initializer):
        raise ValueError("expected exactly three distinct, inline initializer inputs")
    descriptors = [("B", onnx.TensorProto.UINT8, [n, 1, 64], n * 64),
                   ("scales", onnx.TensorProto.FLOAT, [n, 1], n * 4),
                   ("zeros", onnx.TensorProto.UINT8, [n, 1], n)]
    values = {}
    for name, (key, kind, shape, length) in zip(node.input[1:], descriptors, strict=True):
        tensor = initializers[name]
        if (tensor.data_type != kind or list(tensor.dims) != shape or tensor.external_data or
                tensor.data_location != onnx.TensorProto.DEFAULT or tensor.HasField("segment") or
                len(tensor.raw_data) != length or tensor.int32_data or tensor.float_data or
                tensor.int64_data or tensor.uint64_data or tensor.string_data or tensor.double_data):
            raise ValueError(f"expected dense inline {key} with shape {shape}")
        values[key] = tensor.raw_data
    return values, cap.digest(raw)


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
