#!/usr/bin/env python3
"""Recheck a recorded save_model/load_model pair and its exact SGD step."""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BASE, HEAD = "embedding.weight", "lm_head.weight"
FIXED = dict(schema="lean-safetensors/tied-step-v1",
             versions=dict(safetensors="0.8.0", torch="2.10.0+cpu"),
             optimizer=dict(name="SGD", learning_rate="1/8", weight_decay="1/16",
                            momentum=0, foreach=False, fused=False),
             strict=True, missing=[], unexpected=[])
UNIT = 1 << 149
LIMIT = 64
MAX_INPUT = 65536


def obj(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def reject(_):
    raise ValueError("only integer JSON numbers are allowed")


def fields(x, *keys):
    if type(x) is not dict or set(x) != set(keys):
        raise ValueError(f"expected exactly {', '.join(keys)}")


def array(xs, size=None):
    if type(xs) is not list or len(xs) > LIMIT or (size is not None and len(xs) != size):
        raise ValueError("invalid array extent")
    return xs


def number(x, lo=0, hi=2**32 - 1):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"expected integer in [{lo}, {hi}]")


def parse(raw):
    """Project only bounded integers. No user strings appear in Lean syntax."""
    if len(raw) > MAX_INPUT:
        raise ValueError("record larger than 64 KiB")
    r = json.loads(raw.decode("utf-8"), object_pairs_hook=obj, parse_float=reject, parse_constant=reject)
    fields(r, *FIXED, "checkpoint", "probe", "source", "loaded")
    if json.dumps({k: r[k] for k in FIXED}, sort_keys=True) != json.dumps(FIXED, sort_keys=True):
        raise ValueError("unsupported schema, runtime, optimizer or strict load result")
    if type(r["checkpoint"]) is not str or not re.fullmatch(r"(?:[a-f0-9]{2}){1,512}", r["checkpoint"]):
        raise ValueError("expected 1-512 checkpoint bytes in lowercase hex")
    b = r["probe"]
    fields(b, "tokens", "upstream", "x", "dy")
    for token in array(b["tokens"]):
        number(token)
    for xs in [b["x"], b["dy"], *array(b["upstream"])]:
        for v in array(xs):
            number(v, -32768, 32767)
    for run in (r["source"], r["loaded"]):
        fields(run, BASE, HEAD, "parameters", "loss")
        number(run["parameters"])
        number(run["loss"])
        for view in (run[BASE], run[HEAD]):
            keys = ("offset", "storage", "capacity", "parameter", "slot")
            fields(view, *keys, "shape", "stride", "before", "grad", "after")
            for x in [*array(view["stride"], 2), *(view[k] for k in keys)]:
                number(x)
            for x in array(view["shape"], 2):
                number(x, 1, LIMIT)
            if view["shape"][0] * view["shape"][1] > LIMIT:
                raise ValueError("matrix larger than 64 cells")
            for k in ("before", "grad", "after"):
                for word in array(view[k]):
                    number(word)
    return r


def frame(shape, words):
    rows, cols = shape
    description = {"__metadata__": {HEAD: BASE},
                   BASE: dict(dtype="F32", shape=shape, data_offsets=[0, 4 * rows * cols])}
    header = json.dumps(description, separators=(",", ":")).encode("ascii")
    header += b" " * (-len(header) % 8)
    return (struct.pack("<Q", len(header)) + header + struct.pack(f"<{len(words)}I", *words)).hex()


def units(word):
    """Exact signed integer in units of the smallest F32 subnormal."""
    sign, mag = divmod(word, 1 << 31)
    e, mantissa = divmod(mag, 1 << 23)
    y = mantissa if not e else ((1 << 23) + mantissa) << (e - 1)
    return -y if sign else y


def tied(s):
    return s[BASE]["parameter"] == s[HEAD]["parameter"]


def coefficients(b, rows, cols, heads):
    tokens, upstream, x, dy = (b[k] for k in ("tokens", "upstream", "x", "dy"))
    if (len(tokens) != len(upstream) or len(x) != cols or len(dy) != heads or
            any(len(u) != cols for u in upstream) or any(t >= rows for t in tokens)):
        return None
    lookup = [0] * (rows * cols)
    for token, grad in zip(tokens, upstream):
        for j, v in enumerate(grad):
            lookup[token * cols + j] += v
    return lookup, [y * v for y in dy for v in x]


def replay(s, rows, cols, heads, words, grad):
    """Predict a diagnosis independently. Only the kernel can approve the certificate."""
    base, head = s[BASE], s[HEAD]
    n, k, start = rows * cols, heads * cols, head["offset"]
    for t, height in ((base, rows), (head, heads)):
        if (t["shape"] != [height, cols] or t["stride"] != [cols, 1] or
                t["capacity"] != 4 * n or t["storage"] != base["storage"]):
            return "storage_layout"
        if any(len(t[key]) != height * cols for key in ("before", "grad", "after")):
            return "extent"
        if any((u >> 23) & 255 == 255 for u in t["before"] + t["grad"] + t["after"] + [s["loss"]]):
            return "nonfinite"
    if base["offset"] or start % cols or start + k > n or (tied(s) and (start or n != k)):
        return "view_geometry"
    if base["slot"] != 0 or head["slot"] != int(not tied(s)) or s["parameters"] != 1 + head["slot"]:
        return "optimizer_slots"
    if base["before"] != words or head["before"] != words[start:start+k]:
        return "load_words"
    a, b = grad
    w = list(map(units, words))
    if units(s["loss"]) != sum(v * g for v, g in zip(w + w[start:start+k], a + b)):
        return "loss"
    if tied(s):
        if base["grad"] != head["grad"]:
            return "gradient"
        a = b = [u + v for u, v in zip(a, b)]
    if list(map(units, base["grad"] + head["grad"])) != [v * UNIT for v in a + b]:
        return "gradient"
    writes = [(0, a)] if tied(s) else [(0, a), (start, b)]
    for offset, gradient in writes:
        for i, g in enumerate(gradient, offset):
            w[i], remainder = divmod(127 * w[i] - 16 * g * UNIT, 128)
            if remainder:
                return "inexact_sgd"
    if list(map(units, base["after"])) != w or head["after"] != base["after"][start:start+k]:
        return "sgd_update"
    return None


def observations(r):
    src = r["source"]
    shape, words = src[BASE]["shape"], src[BASE]["before"]
    rows, cols = shape
    heads = src[HEAD]["shape"][0]
    if r["checkpoint"] != frame(shape, words):
        return "checkpoint_bytes"
    grad = coefficients(r["probe"], rows, cols, heads)
    if grad is None:
        return "probe_shape"
    for key in ("source", "loaded"):
        error = replay(r[key], rows, cols, heads, words, grad)
        if error:
            return f"{key}_{error}"
    return None


def report(r):
    a, b = r["source"], r["loaded"]
    error = observations(r)
    result = dict(observed=error is None, accepted=False, error=error)
    if error:
        return result
    if tied(a) != tied(b):
        error = "parameter_identity"
    elif a[HEAD]["offset"] != b[HEAD]["offset"]:
        error = "view_offset"

    def differences(key, names):
        return sum(units(x) != units(y) for name in names for x, y in zip(a[name][key], b[name][key]))

    def twice(run):
        start = run[HEAD]["offset"]
        return set() if tied(run) else set(range(start, start + len(run[HEAD]["before"])))

    result.update(accepted=error is None, error=error, cells=len(a[BASE]["before"]),
                  head_cells=len(a[HEAD]["before"]), parameters=[a["parameters"], b["parameters"]],
                  offsets=[a[HEAD]["offset"], b[HEAD]["offset"]],
                  losses=[str(Fraction(units(run["loss"]), UNIT)) for run in (a, b)],
                  initial_differences=differences("before", (BASE, HEAD)),
                  gradient_differences=differences("grad", (BASE, HEAD)),
                  update_differences=differences("after", (BASE,)),
                  counter_differences=len(twice(a) ^ twice(b)))
    return result


def vector(xs, indent, width=12):
    groups = (", ".join(map(str, xs[i:i+width])) for i in range(0, len(xs), width))
    return "[" + (",\n" + " " * indent).join(groups) + "]"


def binding(t):
    layout = [*t["shape"], *t["stride"], t["offset"], t["storage"], t["capacity"],
              t["parameter"], t["slot"]]
    values = ",\n      ".join(vector(t[k], 7) for k in ("before", "grad", "after"))
    return "⟨" + ", ".join(map(str, layout)) + ",\n      " + values + "⟩"


def execution(s):
    return f"""⟨{binding(s[BASE])},
     {binding(s[HEAD])},
     {s['parameters']}, {s['loss']}⟩"""


def loss_claim(s, name):
    ratio = Fraction(units(s["loss"]), UNIT)
    return (f"SafeTensors.AWQ.units32 sample.{name}.loss * {ratio.denominator} = "
            f"({ratio.numerator}) * 2^149")


def certificate(r, result, digest):
    # Numeric literals only. No raw JSON, filenames or runtime-supplied code.
    b = r["probe"]
    declarations = ""
    rows = b["upstream"]
    # Elaborate large signed matrices one row at a time. Resolving thousands
    # of simultaneous overloaded minus signs in one term can dominate replay.
    if sum(map(len, rows)) > 256:
        declarations = "".join(f"def upstream{i} : List Int := {vector(row, 4)}\n"
                               for i, row in enumerate(rows)) + "\n"
        rows = [f"upstream{i}" for i in range(len(rows))]
    code = f"""import SafeTensors.Ties
-- Input SHA-256 {digest}
namespace TiedReplay
set_option maxRecDepth 16384
set_option maxHeartbeats 16000000

{declarations}def sample : SafeTensors.Ties.Record :=
  ⟨-- Complete checkpoint, then the linear probe
   {vector(bytes.fromhex(r["checkpoint"]), 4, 20)},
   ⟨{b["tokens"]}, {vector(rows, 5, 1)}, {b["x"]}, {b["dy"]}⟩,
   -- Source. Each binding contains layout, initial words, gradients and updated words.
   {execution(r["source"])},
   -- Strictly loaded model
   {execution(r["loaded"])}⟩

"""
    if result["accepted"]:
        code += """theorem checked : sample.check = true := by decide +kernel
theorem result : sample.Preserved := SafeTensors.Ties.sound checked
"""
    else:
        code += """theorem rejected : sample.check = false := by decide +kernel
"""
        if result["observed"]:
            code += """theorem measured : sample.observed = true := by decide +kernel
theorem address : sample.Mapped := sample.mapped measured
theorem incompatible :
    ¬sample.source.plan.Equivalent sample.loaded.plan sample.shape.size :=
  sample.refusal measured rejected
theorem distinguished :
    sample.source.history SafeTensors.Ties.Plan.counter 1 ≠
    sample.loaded.history SafeTensors.Ties.Plan.counter 1 :=
  sample.distinguish measured rejected
"""
            if tied(r["source"]) and not tied(r["loaded"]):
                code += """theorem delta (i : Nat) (hi : i < sample.shape.size) :
    16384 * (sample.loaded.updated.1[i]?.getD 0 - sample.source.updated.1[i]?.getD 0) =
    16 * (sample.probe.gradients sample.shape.rows sample.shape.cols).1[i]?.getD 0 -
    127 * sample.source.weights.1[i]?.getD 0 :=
  sample.split_effect measured (by decide +kernel) (by decide +kernel) i hi
"""
            if result["update_differences"]:
                code += """theorem changed : sample.source.updated ≠ sample.loaded.updated := by decide +kernel
theorem diverges : sample.source.history sample.driver 1 ≠ sample.loaded.history sample.driver 1 :=
  sample.divergence measured changed
"""
        else:
            code += """theorem inconsistent : sample.observed = false := by decide +kernel
"""
    if result["observed"]:
        code += f"""theorem losses :
    {loss_claim(r["source"], "source")} ∧
    {loss_claim(r["loaded"], "loaded")} := by decide +kernel

theorem differences :
    sample.initialDifferences = {result['initial_differences']} ∧
    sample.gradientDifferences = {result['gradient_differences']} ∧
    sample.updateDifferences = {result['update_differences']} ∧
    sample.counterDifferences = {result['counter_differences']} := by decide +kernel
"""
    return (code + "end TiedReplay\n").encode("utf-8")


def kernel(source):
    with tempfile.TemporaryDirectory() as tmp:
        generated = Path(tmp) / "TiedReplay.lean"
        generated.write_bytes(source)
        # The library has no Lake dependencies. Run the checker directly so a
        # timeout stops Lean itself and the search path only contains this build.
        env = dict(os.environ, LEAN_PATH=str(ROOT / ".lake/build/lib/lean"))
        p = subprocess.run(["lean", "--trust=0", "-s64000", "-DwarningAsError=true",
                            f"--root={tmp}", str(generated)], cwd=ROOT, env=env,
                           capture_output=True, timeout=120)
        if p.returncode or p.stderr:
            raise ValueError("kernel check failed: " + (p.stderr or p.stdout)[:2000].decode(errors="replace"))


def run(args):
    with args.input.open("rb") as f:
        raw = f.read(MAX_INPUT + 1)
    digest = hashlib.sha256(raw).hexdigest()
    supplied = None
    if args.verify:
        with args.verify.open("rb") as f:
            supplied = f.read(256 * 1024 + 1)
        if not supplied.startswith(f"import SafeTensors.Ties\n-- Input SHA-256 {digest}\n".encode()):
            raise ValueError("certificate mismatch: input changed")
    r = parse(raw)
    result = report(r)
    source = certificate(r, result, digest)
    if supplied is not None and supplied != source:
        raise ValueError("certificate mismatch: expected exact regeneration")
    kernel(source)
    if args.write:
        with args.write.open("xb") as f:
            f.write(source)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, help="write a new Lean certificate")
    mode.add_argument("--verify", type=Path, help="match the regenerated certificate and recheck it")
    try:
        result = run(p.parse_args())
    except (OSError, RecursionError, ValueError, subprocess.TimeoutExpired) as e:
        print(json.dumps(dict(error=str(e))), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
