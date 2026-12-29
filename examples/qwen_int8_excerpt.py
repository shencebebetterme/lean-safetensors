#!/usr/bin/env python3
"""Replay a Qwen INT8 report pair. Optional external certificates are compared as inert bytes."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import certify
from int8_evidence import activation_source, declarations, numeric, selected_source
import int8_reports

DOCS = Path(__file__).resolve().parents[1] / "docs"
TITLE = "PublishedINT8"
INVENTORY = DOCS / "qwen-int8.json"
DECODE = DOCS / "qwen-rounding.json"
LIMIT = 128 * 1024


class InputError(ValueError):
    """Malformed input, as distinct from a rejected measurement."""


def read(path):
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise InputError(f"report exceeds {LIMIT} bytes")
    return raw


def parse(raw):
    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise InputError("duplicate report field")
        return values

    def reject(_):
        raise InputError("non-finite JSON number")

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=reject)
    except (ValueError, RecursionError) as exc:
        raise InputError(f"invalid JSON: {exc}") from None


def path_source(record, index):
    ids = record["tokens"]
    words = [numeric(x) for x in record["first_scores"]]
    name = f"branch{index}"
    return f"""def {name} : List Nat := {ids}
theorem {name}_checked :
    {name}.head? = some {ids[0]} ∧ {name}.getLast? = some 151645 ∧
    {name}.dropLast.all (fun t => !stop t) = true ∧
    {words}.all finite32 = true ∧
    units32 {words[(index+1)%3]} < units32 {words[index]} ∧
    units32 {words[(index+2)%3]} < units32 {words[index]} := by decide +kernel
"""


def sources(inventory, decode):
    rows = int8_reports.inventory(inventory)
    modes = int8_reports.decode(decode, inventory)
    bridge = decode["bridge"]
    paths = "\n".join(path_source(m, i) for i, m in enumerate(modes))
    source = f"""import SafeTensors.BF16Policies
import SafeTensors.BF16Evidence
import SafeTensors.AWQGeneration
namespace {TITLE}
open SafeTensors.BF16 SafeTensors.BF16.Train SafeTensors.AWQ SafeTensors.AWQ.Greedy
set_option maxRecDepth 8192
set_option maxHeartbeats 80000000

{declarations(rows)}
{activation_source(bridge)}
{selected_source(rows, inventory["focus"], bridge)}
{paths}
#print axioms changes
#print axioms observed_delta
#print axioms codes
end {TITLE}
"""
    names = ["valid", "scales", "away", "sampled_precision", "changes", "changes_if_covered", "totals",
             "codes", "indexed", "location", "selected", "observed_delta",
             "branch0_checked", "branch1_checked", "branch2_checked"]
    roots = [TITLE + "." + name for name in names]
    roots += ["SafeTensors.BF16.Train." + name for name in
              ("rounding", "positions", "repaired", "up_delta", "down_delta")]
    return {TITLE: source}, roots


def coverage(report):
    """Native replay of the independent coverage premise at all observed scales."""
    pairs = sorted({(r["peak"], r["scale"]) for r in int8_reports.inventory(report).values()})
    check = DOCS.parent / ".lake/build/bin/bf16-check"
    result = subprocess.run([check, "--policies", *(str(n) for pair in pairs for n in pair)],
                            capture_output=True, timeout=300)
    if result.returncode == 1:
        raise ValueError(json.loads(result.stdout)["message"])
    count = sum(peak + 1 for peak, _ in pairs)
    expected = dict(ok=True, pairs=len(pairs), magnitudes=count, signed_words=2 * count)
    if result.returncode or json.loads(result.stdout) != expected:
        raise RuntimeError("bf16-check failed to confirm all policy pairs")
    return expected


def run(output=None, *, inventory=INVENTORY, decode=DECODE, verify_lean=None, exhaustive=False):
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    left, right = read(inventory), read(decode)
    # Both reports are byte-exact, including whitespace. Hex cannot break out
    # of a Lean line comment. Check the prefix even for a corrupted JSON file.
    binding = f"-- inventory utf8-hex {left.hex()}\n-- decode utf8-hex {right.hex()}\n"
    supplied = None
    if verify_lean is not None:
        with verify_lean.open("rb") as f:
            supplied = f.read(len(binding) + LIMIT + 1)
        if not supplied.startswith(binding.encode()):
            raise ValueError("certificate mismatch: different inventory or decode bytes")
    report, recording = parse(left), parse(right)
    files, roots = sources(report, recording)
    files[TITLE] = binding + files[TITLE]
    generated = files[TITLE].encode("utf-8")
    if len(generated) > len(binding) + LIMIT:
        raise InputError("certificate source budget exceeded")
    if supplied is not None and supplied != generated:
        raise ValueError("certificate mismatch: expected exact regeneration")
    with redirect_stdout(sys.stderr):
        count = certify.verify(files, roots)
    stats, alternatives = report["summary"], report["counterfactuals"]
    result = {"schema": "lean-safetensors/int8-excerpt-v1", "valid": True,
              "matrices": stats["projections"], "half_peaks": stats["half_peaks"],
              "binary32_ties": stats["ties"], "ideal_differences": alternatives["ideal"]["bytes"],
              "division64_differences": alternatives["division64"]["bytes"],
              "reciprocal32_differences": alternatives["reciprocal32"]["bytes"],
              "choices": [recording["modes"][m]["tokens"][0] for m in int8_reports.MODES],
              "activation": recording["bridge"]["down_codes"],
              "inventory_sha256": hashlib.sha256(left).hexdigest(),
              "decode_sha256": hashlib.sha256(right).hexdigest(),
              "roots": len(roots), "declarations": count, "source_sha256": hashlib.sha256(generated).hexdigest(),
              "scope": "Recorded peaks, frequencies and selected scalars. Full matrix and logit checks run separately."}
    if exhaustive:
        result["native_coverage"] = coverage(report)
    if output is not None:
        output.mkdir(parents=True)
        (output / f"{TITLE}.lean").write_bytes(generated)
        (output / "excerpt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory", type=Path, default=INVENTORY, help="Qwen INT8 projection inventory")
    p.add_argument("--decode", type=Path, default=DECODE, help="recorded paired CPU measurements")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="new directory for the checked public source")
    mode.add_argument("--verify-lean", type=Path, help="compare saved bytes and replay regenerated source")
    p.add_argument("--exhaustive", action="store_true", help="also scan all in-range BF16 magnitudes natively")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    def fail(exc, code):
        if args.json:
            print(json.dumps({"valid": False, "detail": str(exc)}))
        else:
            print(f"Excerpt check failed: {exc}", file=sys.stderr)
        return code

    try:
        summary = run(args.output, inventory=args.inventory, decode=args.decode,
                      verify_lean=args.verify_lean, exhaustive=args.exhaustive)
    except (OSError, InputError, KeyError, TypeError, OverflowError, RecursionError,
            SystemExit, subprocess.TimeoutExpired) as exc:
        return fail(exc, 2)
    except ValueError as exc:
        return fail(exc, 1)
    except RuntimeError as exc:
        # A false concrete proposition is a counterexample. Other Lean
        # failures, including exhausted resources, remain tool errors.
        msg = str(exc)
        if "Tactic `decide` proved that the proposition" in msg and "is false" in msg:
            for side in ("before", "after"):
                if f"{side}.check = true" in msg:
                    return fail(f"lean failed: activation_mismatch ({side})", 1)
            return fail(exc, 1)
        return fail(exc, 2)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f'Checked {summary["matrices"]} scales and {summary["half_peaks"]:,} supplied half-peak positions.')
        print(f'Removing both binary32 roundings changes {summary["ideal_differences"]} codes. '
              f'F64 division changes {summary["division64_differences"]}.')
        print(f'F32 reciprocal multiplication changes {summary["reciprocal32_differences"]}. '
              'The recorded activation changes from 110 to 109.')
        if args.exhaustive:
            coverage = summary["native_coverage"]
            print(f'Native coverage: {coverage["magnitudes"]:,} magnitudes across {coverage["pairs"]} pairs.')
        print(summary["scope"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
