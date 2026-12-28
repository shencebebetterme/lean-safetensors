#!/usr/bin/env python3
"""Audit a Qwen AWQ input group, run two ONNX graphs and certify the sign-flip tile."""
import argparse
import http.client
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

import awq_capture as cap
import awq_cert as cert
import awq_ort as runtime
import certify

CHECKER = certify.ROOT / ".lake/build/bin/awq-check"


def counterexample(capture, good, bad):
    """Report the largest absolute error, retaining shard-local source addresses."""
    diff = np.abs(good.basis.astype(np.float64) - bad.basis)
    i, j = map(int, np.unravel_index(np.argmax(diff), diff.shape))
    if diff[i, j] == 0:
        raise ValueError("the negative control unexpectedly preserved all outputs")
    weight_at = i * (good.basis.shape[1] // 2) + 4 * (j // 8)
    zero_at = 4 * (j // 8)
    w = capture.data["qweight"][weight_at:weight_at + 4]
    z = capture.data["qzeros"][zero_at:zero_at + 4]
    s = capture.data["scales"][j * 2:j * 2 + 2]
    naive = j % 8
    lane = naive // 2 + 4 * (naive % 2)

    def digit(b, p):
        return (int.from_bytes(b, "little") >> (4 * p)) & 15

    pos = {key: capture.plans[key]["file_offsets"][0] for key in cap.ROWS}
    return {
        "input": i + cert.START, "output": j, "correct_slot": lane, "naive_slot": naive,
        "weight_offset": pos["qweight"] + weight_at, "weight_bytes": w.hex(),
        "zero_offset": pos["qzeros"] + zero_at, "zero_bytes": z.hex(),
        "scale_offset": pos["scales"] + 2 * j, "scale_bytes": s.hex(),
        "scale": struct.unpack("<e", s)[0],
        "correct_weight": digit(w, lane), "correct_zero": digit(z, lane),
        "naive_weight": digit(w, naive), "naive_zero": digit(z, naive),
        "correct_code": digit(w, lane) - digit(z, lane),
        "naive_code": digit(w, naive) - digit(z, naive),
        "correct": float(good.basis[i, j]), "naive": float(bad.basis[i, j]),
        "correct_bits": f"0x{int(runtime.bits(good.basis[i, j])):08x}",
        "naive_bits": f"0x{int(runtime.bits(bad.basis[i, j])):08x}",
        "absolute_error": float(diff[i, j]),
    }


def compare(capture, good, bad):
    """Count differing output *bits* against the same correct signed-shift reference."""
    n = good.basis.shape[1]
    ref, dense = runtime.reference(capture.data, n, naive=False)
    y = runtime.bits(ref)
    correct = runtime.bits(good.basis) != y
    naive = runtime.bits(bad.basis) != y
    sample = counterexample(capture, good, bad)
    j = sample["output"]
    report = capture.report
    metadata = capture.config_bytes + report["requested_bytes"]
    payload = sum(map(len, capture.data.values()))
    return {
        "schema": "lean-safetensors/awq-audit-v1",
        "model": cap.MODEL, "revision": cap.REVISION, "layer": cap.LAYER,
        "capture_sha256": cap.digest(capture.archive),
        "shard": cap.SHARDS[0], "shard_count": report["shard_count"],
        "tensor_count": report["tensor_count"], "data_bytes": report["data_bytes"],
        "metadata_bytes": metadata, "payload_bytes": payload, "requested_bytes": metadata + payload,
        "ranges": {key: plan["http_range"] for key, plan in capture.plans.items()},
        "runtime": {"onnxruntime": runtime.ort.__version__, "onnx": runtime.onnx.__version__,
                    "provider": runtime.PROVIDER, "operator": "com.microsoft::MatMulNBits",
                    "bits": 4, "block_size": runtime.K},
        "input_start": cert.START, "output_start": cert.COL, "shape": [runtime.K, cert.WIDTH],
        "correct_mismatches": int(correct[:, cert.CHANNELS].sum()),
        "naive_mismatches": int(naive[:, cert.CHANNELS].sum()),
        "counterexample": sample,
        "group": {
            "shape": [runtime.K, n],
            "correct_mismatches": int(correct.sum()), "naive_mismatches": int(naive.sum()),
            "ones": {
                "correct_mismatches": int(np.count_nonzero(runtime.bits(good.dense) != runtime.bits(dense))),
                "naive_mismatches": int(np.count_nonzero(runtime.bits(bad.dense) != runtime.bits(dense))),
                "output": j, "correct": float(good.dense[0, j]), "naive": float(bad.dense[0, j]),
            },
        },
        "models": {name: {"sha256": cap.digest(run.model), "bytes": len(run.model)}
                   for name, run in (("correct.onnx", good), ("naive.onnx", bad))},
    }


def recheck(data, group):
    """Invoke the compiled Lean checker on every pack of the exact artifact to be saved."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "observations.safetensors"
        path.write_bytes(data)
        result = subprocess.run([CHECKER, "--", path], capture_output=True,
                                encoding="utf-8", timeout=120)
    if result.returncode or result.stderr.strip():
        raise RuntimeError(f"awq-check failed: {(result.stderr or result.stdout)[:500]}")
    checked = json.loads(result.stdout)
    if (not checked["ok"] or checked["shape"] != group["shape"] or
            checked["naive_mismatches"] != group["naive_mismatches"] or
            checked["ones_naive_mismatches"] != group["ones"]["naive_mismatches"]):
        raise RuntimeError("Lean and the independent reference disagree on the group")
    return dict(checked, bytes=len(data), sha256=cap.digest(data))


def audit(output, *, recording=None):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not cap.hub.CHECKER.is_file() or not CHECKER.is_file():
        raise ValueError("run lake build first")
    capture = cap.load(recording)
    good = runtime.execute(capture.data, naive=False)
    bad = runtime.execute(capture.data, naive=True)
    result = compare(capture, good, bad)
    observations = runtime.observations(capture.data, good, bad)
    result["native"] = recheck(observations, result["group"])
    files = cert.sources(capture, good, bad, result["naive_mismatches"], result["counterexample"])
    result["roots"] = cert.ROOTS
    result["declarations"] = certify.verify(files, cert.ROOTS)
    output.mkdir(parents=True)
    for name, data in (("capture.json", capture.archive),
                       ("observations.safetensors", observations),
                       ("correct.onnx", good.model), ("naive.onnx", bad.model)):
        (output / name).write_bytes(data)
    for module, text in files.items():
        (output / f"{module}.lean").write_text(text, encoding="utf-8")
    (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=["qwen7b"], help="capture a pinned Qwen AWQ group")
    parser.add_argument("--from-capture", type=Path, metavar="FILE", help="replay an AWQ capture offline")
    parser.add_argument("--output", type=Path, required=True, help="new folder for graphs and evidence")
    args = parser.parse_args()
    if bool(args.model) == bool(args.from_capture):
        parser.error("choose either qwen7b or --from-capture FILE")
    try:
        result = audit(args.output, recording=args.from_capture)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, http.client.HTTPException,
            subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"AWQ audit failed: {exc}") from None
    peak = result["counterexample"]
    print(f'{cap.MODEL}  {cap.LAYER}  CPU MatMulNBits')
    for label, row in (("Group", result["group"]), ("Certified tile", result)):
        print(f'{label} {row["shape"]}  correct errors {row["correct_mismatches"]:,}'
              f'  naive errors {row["naive_mismatches"]:,}')
    print(f'Input {peak["input"]}, output {peak["output"]}  '
          f'{peak["correct"]} ({peak["correct_bits"]}) vs {peak["naive"]} ({peak["naive_bits"]})')
    print(f'Wrote {args.output / "audit.json"}')


if __name__ == "__main__":
    main()
