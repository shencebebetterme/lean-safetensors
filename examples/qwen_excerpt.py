#!/usr/bin/env python3
"""Replay the paired scores and two conditional one-bit theorems without downloading Qwen."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import certify

DOCS = Path(__file__).resolve().parents[1] / "docs"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
SUITES = (("qwen-generation", 4, ("q_order", "o_order", "v_order", "down_order")),
          ("qwen-bits", 3, ("weight_bit", "zero_bit")))
PRELUDE = """import SafeTensors.AWQBitMatrix
import SafeTensors.AWQGeneration
import SafeTensors.AWQRMS

open SafeTensors SafeTensors.AWQ SafeTensors.AWQ.Single SafeTensors.AWQ.Greedy
namespace PublishedExamples

def two (left right : Nat) (i : Fin 2) := if i.val = 0 then left else right

def Wins (r : Row 2) (w : Fin 2) :=
  Winner r.x w ∧ Winner r.y w ∧
  ∀ z : Fin 2 → Int, (∀ i, (r.x i - z i).natAbs ≤ r.result.error) → Winner z w

theorem wins (r : Row 2) (ok : r.result.ok = true)
    (stable : (r.record r.result.error).stable = true) : Wins r r.chosen :=
  ⟨(r.winners ok).1, (r.winners ok).2, r.robust ok stable⟩

def Accurate (x y : Row 2) (base alt : RMS) : Prop :=
  RMS.Epsilon RMS.epsLo 1 ∧ RMS.Epsilon RMS.epsHi 1 ∧
  ∀ a b : Nat, RMS.Epsilon a b →
    base.Enclosed ⟨x.runtime 0, x.runtime 1⟩ a b ∧
    base.Enclosed ⟨x.reference 0, x.reference 1⟩ a b ∧
    alt.Enclosed ⟨y.runtime 0, y.runtime 1⟩ a b ∧
    alt.Enclosed ⟨y.reference 0, y.reference 1⟩ a b

theorem accurate (x y : Row 2) (base alt : RMS)
    (ok : base.check ⟨x.runtime 0, x.runtime 1⟩ = true ∧
          base.check ⟨x.reference 0, x.reference 1⟩ = true ∧
          alt.check ⟨y.runtime 0, y.runtime 1⟩ = true ∧
          alt.check ⟨y.reference 0, y.reference 1⟩ = true) : Accurate x y base alt := by
  obtain ⟨_,_,_,_,_,_,lo,hi⟩ := RMS.endpoints
  exact ⟨lo, hi, fun _ _ eps =>
    ⟨base.enclosed _ ok.1 eps, base.enclosed _ ok.2.1 eps,
      alt.enclosed _ ok.2.2.1 eps, alt.enclosed _ ok.2.2.2 eps⟩⟩
"""


def unique(keys):
    result = dict(keys)
    if len(result) != len(keys):
        raise ValueError("duplicate report field")
    return result


def natural(value, upper):
    if type(value) is not int or not 0 <= value < upper:
        raise ValueError(f"expected an integer in 0..{upper-1}")
    return value


def f32(value):
    """Reject unrepresentable or rounded values instead of silently narrowing to F32."""
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("expected a finite score")
    binary = struct.pack("<f", value)
    if struct.unpack("<f", binary)[0] != value:
        raise ValueError("non-exact binary32 value")
    return int.from_bytes(binary, "little")


def two_scores(record, a, b):
    if (natural(record["winner"], 152064), natural(record["alternative"], 152064)) != (a, b):
        raise ValueError("reported candidates differ from the first mismatched IDs")
    return [f32(record["winner_logit"]), f32(record["alternative_logit"])]


def exact_integer(text):
    if type(text) is not str or not 1 <= len(text) <= 180:
        raise ValueError("expected a bounded decimal integer")
    n = int(text)
    if text != str(n):
        raise ValueError("expected a canonical decimal integer")
    return n


def aggregates(index, detail, record):
    if (record["epsilon"] != 1e-6 or record["epsilon_f32_bits"] != 0x358637BD or
            record["tolerance"] != 1e-4):
        raise ValueError("unexpected normalization settings")
    terms = []
    for branch, tag, sign in [("correct", "before", 1), ("control", "after", -1)]:
        fields = record[branch]
        energy = exact_integer(fields["energy_units"])
        margin = exact_integer(fields["margin_units"])
        if energy <= 0 or sign * margin <= 0:
            raise ValueError("invalid RMS aggregates")
        terms.append(f"def {tag}{index} : RMS := ⟨3584, {energy}, {margin}⟩\n")
        # The floating fields are display values. Lean checks the exact integers.
        ideal = (margin / 2**197) / math.sqrt(energy / (3584 * 2**298) + record["epsilon"])
        errors = []
        for impl in ("ort", "transformers"):
            pair = detail[branch + "_" + impl]
            observed = sign * (pair["winner_logit"] - pair["alternative_logit"])
            if fields[impl + "_gap"] != observed:
                raise ValueError("printed pair gap differs from the scores")
            errors.append(abs(observed - ideal))
        if (not math.isclose(fields["normalized_gap"], ideal, rel_tol=1e-13) or
                not math.isclose(fields["max_abs"], max(errors), abs_tol=1e-14)):
            raise ValueError("printed RMS values differ from the exact aggregates")
    names = f"base{index} alt{index} before{index} after{index}"
    return "".join(terms), f" ∧ Accurate {names}", f",\n    accurate {names} (by decide +kernel)"


def comparison(index, original, alternative, left, right, detail, normalized):
    # Align both rows by candidate ID. Index 0 always means the original first token.
    rows = []
    for side, a, b, order in [("correct", left, right, 1), ("control", right, left, -1)]:
        words = [two_scores(detail[side + "_" + run], a, b)[::order] for run in ("ort", "transformers")]
        rows.append(", ".join(f"two {x} {y}" for x, y in words))
    extra = claim = evidence = ""
    if normalized is not None:
        extra, claim, evidence = aggregates(index, detail, normalized)
    return f"""
{extra}def base{index} : Row 2 := ⟨{rows[0]}, 0, 1⟩
def alt{index} : Row 2 := ⟨{rows[1]}, 1, 0⟩
theorem compare{index} :
    {original}.head? = some {left} ∧ {alternative}.head? = some {right} ∧
    ({left} : Nat) ≠ {right} ∧ Wins base{index} 0 ∧ Wins alt{index} 1{claim} :=
  ⟨rfl, rfl, by decide +kernel, wins base{index} (by decide +kernel) (by decide +kernel),
    wins alt{index} (by decide +kernel) (by decide +kernel){evidence}⟩
"""


def bit_case(tag, event, control):
    """Prove the exact difference for arbitrary matrices consistent with the published digits."""
    zero = event["source"] == "qzeros"
    row = natural(event["row"], 148 if zero else 18944)
    col = natural(event["output"], 3584)
    off = natural(event["initializer_byte"], 3584 * (74 if zero else 9472))
    start, end = natural(event["before"], 256), natural(event["after"], 256)
    bit = natural(event["bit"], 8)
    diff = control["first_difference"]
    good, bad = natural(diff["expected_digit"], 16), natural(diff["actual_digit"], 16)
    lane, pack = col % 8, col // 8
    group = row if zero else row // 128
    mode = "zero_bit" if zero else "weight_bit"
    if (event["mode"] != mode or (start, end, off, bit) !=
            (diff["expected"], diff["actual"], diff["byte"], control["bit"]["bit"]) or
            (diff["source"], diff["group" if zero else "input"], diff["output"]) !=
            (event["source"], row, col) or row % 2 != 1):
        raise ValueError("inconsistent last-layer example")
    source = f"a.qzeros.word {row} {pack}" if zero else f"a.qweight.word {row} {pack}"
    scale = f"(a.source {group} {pack}).scales {lane}"
    flag = str(zero).lower()
    change = good - bad if zero else bad - good
    total = f"((List.range' {group*128} 128).map x).sum" if zero else f"x {row}"
    simplify = "rfl" if zero else (f"change ([x {row}].sum : Int) * _ * _ = _\n"
                                   "    rw [List.sum_cons, List.sum_nil, Int.add_zero]\n"
                                   "    rfl")
    return f"""
namespace {tag}
def digit (a : Matrix 74 448) : Digit :=
  ⟨{source}, {lane}, {flag}, true, {start}, {end}, {bit}, {scale}⟩

theorem checked (a : Matrix 74 448) (ok : a.check = true)
    (normal : ({source}).read {lane} = {good})
    (naive : ({source}).nibble {lane} = {bad}) : (digit a).check = true := by
  simp only [Digit.check, Bool.and_eq_true, decide_eq_true_eq]
  refine ⟨(a.column {group} {pack} ok {lane}).1, ?_, ?_, ?_, ?_⟩
  · change ({start} : Nat) ^^^ {end} = 2^{bit}
    decide +kernel
  · change lower {start} = lower {end}
    decide +kernel
  · exact (show upper {start} = {good} by decide +kernel).trans normal.symm
  · exact (show upper {end} = {bad} by decide +kernel).trans naive.symm

theorem delta (a : Matrix 74 448) (ok : a.check = true)
    (normal : ({source}).read {lane} = {good})
    (naive : ({source}).nibble {lane} = {bad})
    (before : a.field {flag} {off} = {start})
    (x : Nat → Int) (p : Fin 448) (j : J) :
    a.patched p j (digit a) {off} x - a.original p j x =
      if (Group.col p j).val = {col} then
        {total} * ({change}) * ({scale}).scaleUnits else 0 := by
  have valid := checked a ok normal naive
  have scale : (Group.col p j).val = {col} →
      a.scalesAt (Group.col p j) ({group} : Fin 148).val = (digit a).scale.scaleUnits := by
    intro eq
    have pos : Group.col p j = Group.col {pack} {lane} := Fin.ext eq
    rw [pos, a.checked_scale {group} {pack} {lane} ok]
    rfl
  have h := a.patch_delta p j (digit a) ok valid {col} {row}
    (by change {row} < {148 if zero else 18944}; decide +kernel) before
    (by change true = decide ({row} % 2 = 1); decide +kernel) x scale
  have ch : (digit a).change = {change} := by
    rw [(digit a).source_change valid]
    simp only [digit, normal, naive]
    decide +kernel
  refine h.trans ?_
  split
  · rw [Digit.adjustment, ch]
    {simplify}
  · rfl
end {tag}
"""


def history(key, record):
    ids = record["token_ids"]
    if type(ids) is not list or not 1 <= len(ids) <= 32 or type(record["complete"]) is not bool:
        raise ValueError("expected a bounded history")
    ids = [natural(x, 152064) for x in ids]
    complete = str(record["complete"]).lower()
    finish = f"{key}.length = 32" if not record["complete"] else f"{key}.length ≤ 32"
    return ids, f"""
def {key} : List Nat := {ids}
theorem {key}_ok :
    {key}.length = {len(ids)} ∧ ({key}.all fun id => decide (id < 152064)) = true ∧
    ({key}.dropLast.all fun i => !stop i) = true ∧
    {key}.getLast? = some {ids[-1]} ∧ stop {ids[-1]} = {complete} ∧ {finish} := by
  decide +kernel
"""


def sources(suites):
    """Only numeric literals and internal identifiers enter generated Lean syntax."""
    lines, roots, changes = [PRELUDE], [], []
    pair_ids = []
    study = suites[1]
    events = study["impact"]["events"]
    if len(events) != 2:
        raise ValueError("expected two bit controls")
    normalized = {(event["request"], event["mode"]): event["normalization"] for event in events}
    histories = checks = steps = complete = rms_pairs = 0
    for data, (_, count, modes) in zip(suites, SUITES, strict=True):
        if (data["revision"] != REVISION or data["model"] != "Qwen/Qwen2.5-7B-Instruct-AWQ" or
                data["max_new_tokens"] != 32 or len(data["requests"]) != count):
            raise ValueError("unexpected release or request count")
        for request, record in enumerate(data["requests"]):
            if set(record["modes"]) != {"correct", *modes}:
                raise ValueError("unexpected comparison set")
            for mode in ("correct", *modes):
                state = record["modes"][mode]
                key = f"ids{histories}"
                ids, definition = history(key, state)
                lines.append(definition)
                roots.append(key + "_ok")
                histories += 1
                complete += int(state["complete"])
                steps += len(ids)
                if mode == "correct":
                    baseline, original = ids, key
                    continue
                if state["first_change"] is None:
                    lines.append(f"theorem compare{checks} : {original} = {key} := by decide +kernel\n")
                else:
                    # All published differences are at the first generated position.
                    natural(state["first_change"], 1)
                    sample = normalized.get((request, mode))
                    if sample is not None:
                        rms_pairs += 4
                    lines.append(comparison(checks, original, key, baseline[0], ids[0],
                                            state["comparison"], sample))
                    changes.append(dict(request=request, mode=mode, before=baseline[0], after=ids[0]))
                pair_ids.append(f"({original}, {key})")
                roots.append(f"compare{checks}")
                checks += 1
    lines.append(f"""
def runs := [{", ".join(f"ids{i}" for i in range(histories))}]
def pairs := [{", ".join(pair_ids)}]

theorem coverage :
    runs.length = {histories} ∧ (runs.map List.length).sum = {steps} ∧
    runs.countP (fun ids => stop (ids.getLast?.getD 0)) = {complete} ∧
    pairs.length = {checks} ∧ pairs.countP (fun p => p.1 == p.2) = {checks-len(changes)} := by
  decide +kernel
""")
    roots.append("coverage")
    if rms_pairs != 8:
        raise ValueError("expected eight RMS comparisons")
    for idx, (mode, event) in enumerate(zip(SUITES[1][2], events, strict=True)):
        if (event["mode"] != mode or event["source"] != ("qweight", "qzeros")[idx] or
                natural(event["request"], 3) != idx or
                dict(request=event["request"], mode=mode, before=event["from_token"],
                     after=event["to_token"]) not in changes):
            raise ValueError("bit change does not match the generation event")
        name = f"Bit{idx}"
        lines.append(bit_case(name, event, study["controls"][mode]))
        roots += [name + ".checked", name + ".delta"]
    lines.append("end PublishedExamples\n")
    summary = {"histories": histories, "steps": steps, "complete": complete, "comparisons": checks,
               "equal": checks - len(changes), "reversals": changes,
               "normalized_gap_checks": rms_pairs,
               "pairwise_score_words": 8 * len(changes), "conditional_matrix_changes": len(events)}
    return "".join(lines), ["PublishedExamples." + key for key in roots], summary


def replay(output=None):
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    reports, hashes = [], {}
    for name, _, _ in SUITES:
        path = DOCS / (name + ".json")
        with path.open("rb") as file:
            data = file.read(100_001)
        if len(data) > 100_000:
            raise ValueError("oversized report")
        reports.append(json.loads(data, object_pairs_hook=unique))
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    code, roots, summary = sources(reports)
    with redirect_stdout(sys.stderr):
        declarations = certify.verify({"PublishedExamples": code}, roots)
    summary.update(schema="lean-safetensors/qwen-excerpt-v1", revision=REVISION,
                   roots=roots, declarations=declarations, reports=hashes,
                   source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                   scope="Two candidates at first changes, supplied RMS aggregates and symbolic matrix deltas. No full-vocabulary or runtime claim.")
    if output is not None:
        output.mkdir(mode=0o700, parents=True)
        (output / "PublishedExamples.lean").write_text(code, encoding="utf-8")
        (output / "excerpt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path, help="new directory for the replayed Lean module and audit")
    args = parser.parse_args()
    try:
        result = replay(args.output)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RuntimeError) as exc:
        raise SystemExit(f"Public replay failed: {exc}") from None
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"{result['histories']} token histories, {result['complete']} ended, {result['steps']} choices")
    print(f"{result['equal']} identical pairs, {len(result['reversals'])} first-token changes")
    print(f"{result['pairwise_score_words']} F32 scores across two candidates per change and both frameworks")
    for change in result["reversals"]:
        if change["mode"] in ("q_order", "weight_bit", "zero_bit"):
            print(f"  {change['mode']}: token {change['before']} -> {change['after']}")
    print(f"{result['normalized_gap_checks']} normalized score gaps within 0.0001 using the recorded aggregates")
    print(f"{result['conditional_matrix_changes']} conditional matrix differences, {len(result['roots'])} theorem roots")
    print(result["scope"])


if __name__ == "__main__":
    main()
