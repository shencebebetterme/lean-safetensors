#!/usr/bin/env python3
"""Check the entire Qwen2.5-0.5B BF16 source against pinned ONNX weights and a row repair."""
import argparse
from dataclasses import dataclass
import http.client
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import ml_dtypes
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization.quant_utils import quantize_data
from safetensors import safe_open
from safetensors.numpy import save_file

import hub
import int8_graph as g
from int8_graph import require

CHECKER = hub.CHECKER.with_name("bf16-check")
FOCUS = ("model.layers.0.mlp.up_proj.weight", 4679, 485)
SCHEMA = "lean-safetensors/qwen-int8-v1"
PROFILES = ("ideal", "division64", "reciprocal32", "ties_away")


def u32(x):
    return int(np.asarray(x, dtype="<f4").view("<u4"))


def unsafe(b):
    return int(np.count_nonzero(abs(b[::2].astype("<i2") + b[1::2]) > 128))


@dataclass(frozen=True)
class Change:
    name: str
    output: int
    channel: int
    moved: int | None
    bf16: int
    quotient: int
    original: int
    alternate: int
    base_weight: str
    moved_weight: str | None


def error_ceil(values, peak, ratios):
    """Exact bound in units of 2^-32 for each nonzero input ratio. Zeros must be exact."""
    p, d = float(peak).as_integer_ratio()
    result = [0] * len(ratios)
    for word, *alternatives in zip(values, *ratios, strict=True):
        if word == 0:
            require(all(a == 0 for a in alternatives), "nonzero quotient for zero")
            continue
        v, u = abs(float(word)).as_integer_ratio()
        for i, value in enumerate(alternatives):
            a, b = abs(float(value)).as_integer_ratio()
            # Compare a/b to (127 * v * d) / (p * u) using only integers.
            base = 127 * v * d * b
            gap = abs(a * p * u - base)
            require(65536 * gap <= base, "relative error exceeds the half-peak theorem's premise")
            result[i] = max(result[i], ((gap << 32) + base - 1) // base)
    return result


def classify(words, signed):
    """Run ORT's Python quantizer on every distinct BF16 word with exact multiplicities."""
    require(words.dtype == np.dtype("<u2") and words.ndim == 2 and words.size > 0, "invalid matrix")
    counts = np.zeros(65536, dtype="<i8")
    for start in range(0, len(words), 8192):
        counts += np.bincount(words[start:start+8192].ravel(), minlength=65536)
    keys = np.flatnonzero(counts)
    frequency = counts[keys]
    values = (keys.astype("<u4") << 16).view("<f4")
    peak = abs(values).max()
    require(np.isfinite(peak) and peak > 0, "expected finite BF16 values with a nonzero peak")
    kind = onnx.TensorProto.INT8 if signed else onnx.TensorProto.UINT8
    zero, scale, deployed = quantize_data(values, kind, symmetric=True, reduce_range=False)
    width = 254 if signed else 255
    require(int(zero) == (0 if signed else 128) and
            u32(scale) == u32(float(peak) * 2 / width), "unexpected ORT quantizer parameters")
    lo, hi = (-127, 127) if signed else (0, 255)

    def encode(q):
        return (q + int(zero)).clip(lo, hi).astype(deployed.dtype)

    q = values / scale
    require(np.array_equal(encode(np.rint(q)), deployed), "unexpected ORT signed rounding")
    # Float64 is only a cross-check for the direct ratio. Lean counts differences
    # separately using the exact integer numerator and denominator.
    direct = values.astype("<f8") * width / (2 * float(peak))
    alternatives = {
        "ideal": encode(np.rint(direct)),
        "division64": encode(np.rint(values.astype("<f8") / float(scale))),
        "reciprocal32": encode(np.rint(values * (np.float32(1) / scale))),
        "ties_away": encode(np.copysign(np.floor(np.abs(q).astype("<f8") + 0.5), q)),
    }
    changes = {profile: int(frequency[byte != deployed].sum()) for profile, byte in alternatives.items()}
    changes["ties"] = int(frequency[np.abs(q) % 1 == 0.5].sum())
    changes["ideal_ties"] = int(frequency[np.abs(direct) % 1 == 0.5].sum())
    halves = abs(values.astype("<f8")) * 2 == float(peak)
    changes["half_peaks"] = int(frequency[halves].sum())
    if signed:
        changes["distinct"] = len(keys)
        numer, denom = float(peak).as_integer_ratio()
        require(math.gcd(127, numer * (2**149 // denom)) == 1, "unhandled peak significand")
        require(np.array_equal(halves, np.abs(direct) % 1 == 0.5), "unexpected ideal tie")
        for output in alternatives.values():
            require(np.array_equal(output[~halves], deployed[~halves]), "non-half-peak change")
        ratios = [q, values.astype("<f8") / float(scale), values * (np.float32(1) / scale)]
        changes["relative_units"] = error_ceil(values, peak, ratios)
    changed = alternatives["ideal"] != deployed
    exceptions = {int(key): (u32(abs(rounded)), int(old), int(new))
                  for key, rounded, old, new in zip(keys[changed], q[changed], deployed[changed],
                                                   alternatives["ideal"][changed], strict=True)}
    table = np.zeros(65536, dtype=deployed.dtype)
    table[keys] = deployed
    peak_bits = u32(peak) >> 16
    return peak_bits, scale, zero, table, exceptions, changes


def matrix(name, words, prefix, fields, perm):
    """Check every exported byte in source order and retain alternate positions locally."""
    signed = name != g.EMBED
    ty = "i1" if signed else "u1"
    actual = g.array(fields[prefix + "_quantized"], ty)
    scale = g.array(fields[prefix + "_scale"], "<f4")
    zero = g.array(fields[prefix + "_zero_point"], ty)
    aligned = actual.T if signed else actual
    require(aligned.shape == words.shape and scale.shape == () and zero.shape == (),
            f"wrong scale, zero or orientation for {name}")
    peak, s, z, table, exceptions, counts = classify(words, signed)
    require(scale.tobytes() == s.tobytes() and zero.tobytes() == z.tobytes(),
            f"scale or zero mismatch for {name}")
    where = None
    for start in range(0, len(words), 8192):
        rows = words[start:start+8192]
        require(np.array_equal(table[rows], aligned[start:start+len(rows)]), f"wrong bytes for {name}")
        if where is None:
            bits = rows & 32767
            i = int(np.argmax(bits))
            o, col = divmod(i, rows.shape[1])
            if bits[o, col] == peak:
                where = [start+o, col]
    require(where is not None, f"peak not attained by {name}")
    native = {"kind": "I8" if signed else "U8", "name": name, "values": words.size,
              "peak": peak, "scale": u32(s), "zero": int(z), "ideal_differences": counts["ideal"],
              "half_peaks": counts["half_peaks"]}
    observed = {name + ".B": actual, name + ".scale": scale, name + ".zero": zero,
                name + ".peak": np.asarray(where, dtype="<u4")}
    inv = None
    if perm is not None:
        observed.update({name + ".order": perm.order, name + ".reordered": perm.rows})
        inv = np.argsort(perm.order)
        require(unsafe(perm.rows) == 0, f"unsafe adjacent pair in repaired {name}")
    changes = []
    for bits, (quotient, before, after) in exceptions.items():
        require(signed and abs(before) == 63 and abs(after) == 64,
                f"unexpected alternative case in pinned export {name}")
        for o, i in zip(*np.nonzero(words == bits), strict=True):
            changes.append(Change(name, int(o), int(i), None if inv is None else int(inv[i]),
                                  bits, quotient, before, after, prefix + "_quantized",
                                  None if perm is None else perm.weight))
    require(len(changes) == counts["ideal"], f"wrong difference count for {name}")
    if signed:
        counts["unsafe_pairs"] = unsafe(actual)
    return observed, native, counts, changes


def payload_offset(raw, array):
    value = array.tobytes()
    start = raw.find(value)
    require(start >= 0 and raw.find(value, start+1) < 0, "expected a unique complete initializer payload")
    return start


def focus(change, desc, fields, raw, repair):
    name = change.name
    o, i = change.output, change.channel
    lo = desc["file_offsets"][0]
    source = lo + 2 * (o * desc["shape"][1] + i)
    start = payload_offset(raw, fields[name + ".B"])
    result = {"name": name, "output": o, "input": i, "source_byte": source, "bf16": change.bf16,
              "peak": fields[name + ".peak"].tolist(), "scale": u32(fields[name + ".scale"]),
              "abs_quotient": change.quotient, "export": change.original, "ideal": change.alternate,
              "initializer_start": start, "graph_byte": start + i * desc["shape"][0] + o}
    if repair is not None:
        moved = payload_offset(repair, fields[name + ".reordered"])
        result.update(reordered_input=change.moved, reordered_start=moved,
                      reordered_byte=moved + change.moved * desc["shape"][0] + o)
    return result


def summarize(verification, rows, repair, example):
    projections = [x for x in rows if x["kind"] == "I8"]
    totals = {kind: sum(x["values"] for x in rows if x["kind"] == kind)
              for kind in ("I8", "U8", "F32")}
    require(totals == {"I8": 357_826_560, "U8": 136_134_656, "F32": 71_552},
            "unexpected source parameter inventory")
    profiles = {scenario: {"bytes": sum(x[scenario] for x in projections),
                           "matrices": sum(x[scenario] > 0 for x in projections)} for scenario in PROFILES}
    columns = ["name", "peak", "scale", "values", "unsafe_pairs", "ties", "half_peaks", *PROFILES]
    summary = {"tensors": len(rows), "values": sum(totals.values()), "by_target": totals,
               "projections": len(projections), "reordered_projections": len(projections) if repair else 0,
               "unsafe_pairs": sum(x["unsafe_pairs"] for x in projections),
               "reordered_unsafe_pairs": 0 if repair else None,
               "distinct_per_matrix": sum(x["distinct"] for x in projections),
               "relative_error_ceiling_2pow32": dict(zip(["division32", "division64", "reciprocal32"],
                   [max(x["relative_units"][i] for x in projections) for i in range(3)], strict=True)),
               "half_peaks": sum(x["half_peaks"] for x in projections),
               "ties": sum(x["ties"] for x in projections),
               "ideal_ties": sum(x["ideal_ties"] for x in projections)}
    return {"schema": SCHEMA, "source": {"model": g.SOURCE, "revision": g.REVISION,
            "sha256": g.PINS["model.safetensors"][-1], "bytes": verification["file_bytes"]},
            "export": {"model": g.EXPORT, "revision": g.EXPORT_REV, "sha256": g.PINS["model_int8.onnx"][-1],
                       "bytes": g.PINS["model_int8.onnx"][-2]},
            "quantizer": f"onnxruntime {ort.__version__}", "reordered": repair, "summary": summary,
            "counterfactuals": profiles, "focus": example,
            "matrix_columns": columns, "matrices": [[r[k] for k in columns] for r in projections]}


def extract(source, raw, repair=None):
    require(sys.byteorder == "little", "this adapter requires little-endian NumPy")
    g.verify(source, "model.safetensors")
    info = hub.run_check(source, [], None, True)
    require(info["ok"] and info["tensor_count"] == 290, "unexpected Safetensors inventory")
    inits, nodes, perms, altered = g.load(raw, repair)
    fields, expected, rows, differences = {}, [], [], []
    example = None
    with safe_open(source, framework="numpy") as rust:
        for desc in info["tensors"]:
            name = desc["name"]
            x = rust.get_tensor(name)
            require(x.dtype == ml_dtypes.bfloat16 and list(x.shape) == desc["shape"] and
                    desc["dtype"] == "BF16", f"Rust and Lean disagree on {name}")
            words = x.view("<u2")
            if name not in nodes and name != g.EMBED:
                target = g.array(inits[name], "<f4")
                require(words.ndim == 1 and np.array_equal(target.view("<u4"), words.astype("<u4") << 16),
                        f"dense widening mismatch in {name}")
                fields[name + ".F32"] = target
                expected.append({"name": name, "kind": "F32", "values": x.size})
                rows.append(expected[-1])
                continue
            prefix = name if name == g.EMBED else nodes[name].input[1].removesuffix("_quantized")
            perm = perms.get(prefix + "_quantized")
            block, row, counts, changes = matrix(name, words, prefix, inits, perm)
            fields.update(block)
            expected.append(row)
            rows.append({**row, **counts})
            differences.extend(changes)
            for change in changes:
                if (name, change.output, change.channel) == FOCUS:
                    example = focus(change, desc, fields, raw, repair)
    require(example is not None and len(differences) == 130, "the recorded half-peak example changed")
    return fields, expected, differences, summarize(info, rows, altered, example)


def recheck(source, links, expected, repair):
    flags = ["--repair"] if repair else []
    p = subprocess.run([CHECKER, *flags, "--", source, links], text=True, capture_output=True, timeout=1800)
    if p.returncode or p.stderr:
        raise ValueError(f"Lean conversion failed: {(p.stdout + p.stderr)[:600]}")
    require(json.loads(p.stdout) == {"ok": True, "projections": 168, "repair": repair, "rows": expected},
            "native and ORT quantizer checks disagree")
    g.verify(source, "model.safetensors")


def run(source, export, reordered, folder, tokenizer=None):
    raw = g.snapshot(export, "model_int8.onnx")
    altered = g.snapshot(reordered) if reordered else None
    fields, expected, changes, report = extract(source, raw, altered)
    links = folder / "observations.safetensors"
    save_file(fields, links)
    del fields
    print("Checking 290 tensors against the original BF16 source with Lean…", file=sys.stderr, flush=True)
    recheck(source, links, expected, reordered is not None)
    if tokenizer:
        import int8_decode
        int8_decode.run(raw, altered, changes, FOCUS, tokenizer, folder)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", type=Path, help="download the three public pins to this directory and exit")
    parser.add_argument("--source", type=Path, help="pinned model.safetensors")
    parser.add_argument("--onnx", type=Path, help="pinned model_int8.onnx")
    parser.add_argument("--reordered", type=Path, help="optional row-only repair from lean-quantization")
    parser.add_argument("--output", type=Path, help="new private directory to retain the initializer bytes")
    parser.add_argument("--experiment", metavar="TOKENIZER", type=Path,
                        help="also replay all three controls using the pinned tokenizer")
    args = parser.parse_args()
    if args.experiment and not (args.reordered and args.output):
        parser.error("--experiment requires --output and --reordered")
    try:
        if args.fetch:
            if args.source or args.onnx or args.reordered or args.output or args.experiment:
                parser.error("--fetch is a separate network operation")
            report = g.fetch(args.fetch)
        elif not args.source or not args.onnx:
            parser.error("local mode requires --source and --onnx")
        elif args.output:
            args.output.mkdir(mode=0o700, parents=True)
            report = run(args.source, args.onnx, args.reordered, args.output, args.experiment)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                report = run(args.source, args.onnx, args.reordered, Path(tmp))
    except (ValueError, OSError, http.client.HTTPException, RuntimeError, KeyError,
            subprocess.TimeoutExpired, onnx.checker.ValidationError) as exc:
        raise SystemExit(f"Source check failed: {exc}") from None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
