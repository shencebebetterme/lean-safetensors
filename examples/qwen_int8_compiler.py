#!/usr/bin/env python3
"""Recheck a lean-quantization reciprocal/weights.py compiler report without running a compiler."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import re
import sys

import ml_dtypes
import numpy as np
import onnx
from safetensors import safe_open

import certify
import hub
import int8_graph as g
from int8_evidence import natural, require
from qwen_int8 import u32
from qwen_records import read_raw, unique

OUTPUTS = {"direct", "multiply"} | {f"{op}/{variant}" for op in ("Divide", "QuantizeLinear", "Reciprocal")
                                    for variant in ("constant", "dynamic")}
COLUMNS = ("peak", "scale", "bf16", "base", "inputs", "outputs", "input", "output", "source_offset",
           "original", "alternate")
TITLE = "RecordedChanges"


def groups(report):
    """Validate an exhaustive partition by digest. Empty baselines still have an entry."""
    changes, outputs = report["changes"], report["outputs"]
    require(set(outputs) == OUTPUTS and set(changes) == {r["sha256"] for r in outputs.values()},
            "missing route or unmatched digest")
    for key, records in changes.items():
        require(re.fullmatch("[0-9a-f]{64}", key) and len(records) <= 1075, "invalid change group")
    for name, arm in outputs.items():
        require(natural(arm["edits"], 1076) == len(changes[arm["sha256"]]), "inconsistent edit count")
    require(outputs["direct"]["edits"] == 0, "expected an exact direct export")
    pending = {h: defaultdict(list) for h in changes}
    for h, edits in changes.items():
        for edit in edits:
            pending[h][edit["name"]].append(edit)
    return pending


def verify_edits(edits, tensor, words, base, scale, peak, weight, claims):
    x = weight.copy()
    n, k = words.shape
    seen = set()
    for event in edits:
        i, o = natural(event["input"], k), natural(event["output"], n)
        original, alternate = event["original"], event["alternate"]
        require(type(original) is int and type(alternate) is int and
                {abs(original), abs(alternate)} == {63, 64} and original * alternate > 0,
                "expected a signed transition between 63 and 64")
        bits = natural(event["bf16"], 65536)
        require(natural(event["scale"], 2**32) == scale and
                natural(event["source_offset"], 988_097_824) == base + 2 * (o * k + i) and
                bits == int(words[o, i]) and (bits & 32767) + 128 == peak,
                f"bad half-peak source at {tensor}[{o},{i}]")
        require((i, o) not in seen and original == x[i, o], f"altered or duplicate source at {tensor}[{o},{i}]")
        seen.add((i, o))
        x[i, o] = alternate
        claims.append({**event, "base": base, "peak": peak, "inputs": k, "outputs": n})
    return x


def verify(source, graph, report):
    g.verify(source, "model.safetensors")
    info = hub.run_check(source, [], None, True)
    require(info["ok"] and info["tensor_count"] == 290 and report["elements"] == 357_826_560 and
            report["source"]["sha256"] == g.PINS["model.safetensors"][-1] and
            report["exported"]["sha256"] == g.PINS["model_int8.onnx"][-1], "unrecognized model")
    desc = {t["name"]: t for t in info["tensors"]}
    model = onnx.load_from_string(g.snapshot(graph, "model_int8.onnx"))
    arrays = g.initializers(model)
    nodes = g.projections(model)
    require(len(nodes) == len(report["tensors"]) == 168, "missing projection inventory")
    pending = groups(report)
    claims = {h: [] for h in pending}
    fingerprints = {h: hashlib.sha256() for h in pending}
    half = 0
    with safe_open(source, framework="numpy") as weights:
        for node, observed in zip(sorted(nodes.values(), key=lambda n: n.name), report["tensors"], strict=True):
            name = g.signed_name(node)
            kernel = weights.get_tensor(name)
            require(kernel.dtype == ml_dtypes.bfloat16, "expected BF16")
            raw = kernel.view("<u2")
            x = np.ascontiguousarray(kernel.T.astype("<f4"))
            peak = np.abs(x).max()
            prefix = node.input[1].removesuffix("_quantized")
            scale = g.array(arrays[prefix + "_scale"], "<f4")[()]
            old = g.array(arrays[node.input[1]], "i1")
            base = desc[name]["file_offsets"][0]
            direct = x / scale
            alternate = x * (np.float32(1) / scale)
            require(np.array_equal(np.rint(direct), old) and u32(float(peak) / 127) == u32(scale),
                    f"cannot reproduce {name}")
            positions = int(np.count_nonzero(abs(x) * 2 == peak))
            half += positions
            require(observed == {"name": name, "weight": node.input[1], "shape": list(old.shape),
                                 "source_offset": base, "peak": u32(peak), "scale": u32(scale),
                                 "stored": g.digest(old.tobytes()), "half_peaks": positions,
                                 "fp32_changes": int(np.count_nonzero(direct != alternate))},
                    f"different source or graph descriptors for {name}")
            for h, remaining in pending.items():
                b = verify_edits(remaining.pop(name, []), name, raw, base, u32(scale),
                                 u32(peak) >> 16, old, claims[h])
                if h == report["outputs"]["multiply"]["sha256"]:
                    require(np.array_equal(b, np.rint(alternate)), "reciprocal reference output differs")
                fingerprints[h].update(b.tobytes())
    require(half == 1075 and not any(pending.values()), "wrong half-peak count or unknown matrix")
    for h, actual in fingerprints.items():
        require(actual.hexdigest() == h, "reconstructed complete output digest differs")
    g.verify(source, "model.safetensors")
    return claims


def sources(claims):
    lines = ["import SafeTensors.BF16Compiler", f"namespace {TITLE}",
             "open SafeTensors.BF16.Compiler", "set_option maxRecDepth 16384",
             "set_option maxHeartbeats 80000000", ""]
    roots = []
    for index, h in enumerate(sorted(claims)):
        changes = claims[h]
        row = f"edits{index}"
        values = []
        for r in changes:
            require(all(type(r[k]) is int and abs(r[k]) <= 2**32 for k in COLUMNS),
                    "invalid certificate data")
            values.append("  ⟨" + ", ".join(str(r[k]) for k in COLUMNS) + "⟩")
        count = sum(abs(r["original"]) == 63 for r in changes)
        lines += [f"def {row} : List Change := [\n" + ",\n".join(values) + "]",
                  f"theorem {row}_check : {row}.length = {len(changes)} ∧",
                  f"    {row}.countP (fun r => r.old.natAbs == 63) = {count} ∧",
                  f"    {row}.all Change.check = true := by decide +kernel",
                  f"theorem {row}_correct : ∀ r ∈ {row}, r.Correct :=",
                  f"  fun r mem => r.correct (List.all_eq_true.mp {row}_check.2.2 r mem)", ""]
        roots.extend(f"{TITLE}.{row}_{suffix}" for suffix in ("check", "correct"))
    lines += ["#print axioms edits0_correct", f"end {TITLE}", ""]
    return {TITLE: "\n".join(lines)}, roots


def audit(source, graph, record, output=None):
    require(output is None or not output.exists(), "expected a new output directory")
    raw = read_raw(record, 8_000_000)
    report = json.loads(raw, object_pairs_hook=unique)
    claims = verify(source, graph, report)
    files, roots = sources(claims)
    with redirect_stdout(sys.stderr):
        count = certify.verify(files, roots)
    cases = []
    for index, h in enumerate(sorted(claims)):
        entries = claims[h]
        by_magnitude = Counter(abs(r["original"]) for r in entries)
        cases.append({"group": index, "sha256": h, "edits": len(entries),
                      "matrices": len({r["name"] for r in entries}),
                      "63_to_64": by_magnitude[63], "64_to_63": by_magnitude[64],
                      "routes": sorted(k for k, v in report["outputs"].items() if v["sha256"] == h)})
    result = {"schema": "lean-safetensors/qwen-int8-compiler-v1", "record_sha256": g.digest(raw),
              "code_sha256": g.digest(files[TITLE].encode()), "matrices": 168, "elements": 357_826_560,
              "half_peaks": 1075, "groups": cases, "roots": roots, "declarations": count,
              "scope": "Reported changes checked against both pinned files. Compiler execution is external."}
    if output is not None:
        output.mkdir(mode=0o700, parents=True)
        (output / f"{TITLE}.lean").write_text(files[TITLE], encoding="utf-8")
        (output / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True, help="lean-quantization reciprocal/weights.py output")
    p.add_argument("--output", type=Path, help="new private directory for the generated certificates")
    args = p.parse_args()
    try:
        result = audit(args.source, args.onnx, args.record, args.output)
    except (ValueError, KeyError, RuntimeError, TypeError, IndexError, OSError) as exc:
        raise SystemExit(f"Record check failed: {exc}") from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
