#!/usr/bin/env python3
"""Trace a single misplaced AWQ digit to a changed final score ordering on recorded inputs."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import onnx
from safetensors.numpy import load

import awq_capture as cap
import certify
import qwen_answers as answers
import qwen_model as model
import qwen_records as records
import qwen_trace as trace

PREFIX = "model.layers.27.mlp.down_proj."
HEAD = "lm_head.weight"
NORM = "model.norm.weight"
EVENTS = ((0, "weight_bit", "WeightCase"), (1, "zero_bit", "ZeroCase"))


def raw(x):
    return "⟨" + ", ".join(map(str, x.tobytes())) + "⟩"


def units(x, shift):
    return int(math.ldexp(float(x), shift))


def blocks(rows, label, lines):
    # Elaborate small declarations independently. A single literal tree of 3,584
    # nested half-word structures exceeds the elaborator's recursion budget.
    names = []
    for i in range(0, len(rows), 64):
        name = label + str(i // 64)
        names.append(name)
        lines += [f"def {name} : List Feature := [", ",\n".join("  " + t for t in rows[i:i+64]) + "]", ""]
    return "[" + ", ".join(names) + "]"


def locations(report):
    """Prove membership in the second shard and instantiate the matrix geometry."""
    part = [item for item in report["tensors"] if item["shard"] == cap.SHARDS[1]]
    names = {item["name"]: i for i, item in enumerate(part)}
    lines = ["import Checkpoint", "open SafeTensors SafeTensors.AWQ CertifiedCheckpoint",
             "namespace LastLayer", "set_option maxRecDepth 8192", ""]
    tags = {"weights": PREFIX + "qweight", "zeros": PREFIX + "qzeros", "scales": PREFIX + "scales",
            "head": HEAD, "norm": NORM}
    for tag, key in tags.items():
        index = names[key]
        lines += [f"def {tag} : Tensor := {certify.descriptor(part[index])}",
                  f"theorem {tag}_mem : {tag} ∈ shard2.file.tensors :=",
                  f"  List.mem_of_getElem (l := shard2.file.tensors) (i := {index})",
                  "    (h := by decide +kernel) rfl", ""]
    lines += ["def down : Projection shard2.file 148 448 where"]
    for key in ("weight", "zero", "scale"):
        lines += [f"  {key} := {key}s", f"  {key}_mem := {key}s_mem",
                  f"  {key}_dtype := rfl", f"  {key}_shape := rfl"]
    base = part[names[HEAD]]["file_offsets"][0]
    lines += ["", "theorem classifier (t : Fin 152064) (j : Fin 3584) :",
              f"    Cell shard2.file head t.val j.val 2 ({base} + (t.val * 3584 + j.val) * 2) :=",
              "  matrix_cell head_mem rfl rfl t.isLt j.isLt", "",
              "theorem norm_size : norm.shape = [3584] ∧ norm.dtype = .F16 := ⟨rfl, rfl⟩",
              "", "end LastLayer", ""]
    return "\n".join(lines), ["LastLayer." + key for key in ("classifier", "norm_mem", "norm_size")]


def diagnose(req, mode, capture):
    """Require the measured prefill states to agree outside the selected coordinate."""
    _, _, column = trace.BIT_CONTROLS[mode]
    for key in ("activated", "down", "attn_residual", "hidden"):
        expected = [column] if key in ("hidden", "down") else []
        a, b = capture["correct." + key], capture[mode + "." + key]
        width = 18944 if key == "activated" else 3584
        if (a.shape != (width,) or b.shape != a.shape or
                any(t.dtype != np.float32 or not np.isfinite(t).all() for t in (a, b))):
            raise ValueError(f"invalid activation {key}")
        if np.flatnonzero(a.view("<u4") != b.view("<u4")).tolist() != expected:
            raise ValueError(f"request {req}, {mode}: unexpected numerical change in {key}")


def readout(baseline, alternative, col, norm, left, right):
    """Raw signed F16 readout factors and the observed F32 hidden states."""
    if any(t.shape != (3584,) or t.dtype != np.float16 or not np.isfinite(t).all()
           for t in (norm, left, right)):
        raise ValueError("expected three finite signed F16 readout vectors")
    h = baseline.view("<u4")
    terms = [f"⟨{h[j]}, {raw(norm[j])}, {raw(left[j])}, {raw(right[j])}⟩" for j in range(len(h))]
    lines = []
    before = blocks(terms[:col], "groupA", lines)
    after = blocks(terms[col+1:], "groupB", lines)
    lines += ["def readout : Readout :=", f"  ⟨{before},",
              f"    {terms[col]}, {alternative.view('<u4')[col]}, {after}⟩", ""]
    slopes = [units(n, 24) * (units(a, 24) - units(b, 24))
              for n, a, b in zip(norm, left, right, strict=True)]

    def margin(x):
        return sum(units(y, 149) * m for y, m in zip(x, slopes, strict=True))

    before, after = margin(baseline), margin(alternative)
    if not before > 0 > after:
        raise ValueError("the exact readout did not reverse the order")
    return lines, before, after, slopes[col]


def full_projection(col, stride, row, group, zero, byte, amount):
    """Bind a complete 18,944-term change to the measured activation slice."""
    arg = f"(List.range' {group*128} 128).map x" if zero else f"[x {row}]"
    return [
        "theorem full_projection (buf : Nat → UInt8)",
        "    (x : Nat → Int) (other : Nat → U4) (scales : Nat → Int)",
        f"    (j : Nat) (atByte : buf {byte:d} = digit.before)",
        f"    (scale : j = {col} → scales {group} = digit.scale.scaleUnits)",
        f"    (same : j = {col} → {arg} = probe.inputs.map units32) :",
        f"    digit.dot (patch buf {byte:d} digit.after) {stride} j x other scales (List.range 18944) -",
        f"      digit.dot buf {stride} j x other scales (List.range 18944) =",
        f"      if j = {col} then {amount} else 0 := by",
        f"  have h := digit.full_delta digit_ok buf {stride} {col} {row} (by decide +kernel)",
        "    atByte (by decide +kernel) j x other scales scale",
        "  refine h.trans ?_",
        f"  by_cases selected : j = {col}",
        "  · rw [ite_eq_left selected, ite_eq_left selected]",
        f"    change digit.adjustment ({arg}) = _",
        "    rw [same selected]",
        "    exact exact_delta",
        "  · simp only [ite_eq_right selected]", ""]


def matrix_projection(col, row, group, zero, byte, amount):
    """Compare a patched MatMulNBits initializer directly with the source AWQ words."""
    arg = f"(List.range' {group*128} 128).map x" if zero else f"[x {row}]"
    return [
        "theorem source_projection (a : Matrix 74 448) (ok : a.check = true)",
        f"    (before : a.field digit.zero {byte:d} = digit.before)",
        f"    (factor : (a.source {group} {col//8}).scales digit.lane = digit.scale)",
        f"    (x : Nat → Int) (same : {arg} = probe.inputs.map units32)",
        "    (p : Fin 448) (lane : J) :",
        f"    a.patched p lane digit {byte:d} x - a.original p lane x =",
        f"      if (Group.col p lane).val = {col} then {amount} else 0 := by",
        f"  have scale : (Group.col p lane).val = {col} →",
        f"      a.scalesAt (Group.col p lane) ({group} : Fin 148).val = digit.scale.scaleUnits := by",
        "    intro selected",
        f"    have eq : Group.col p lane = Group.col {col//8} digit.lane := Fin.ext selected",
        f"    rw [eq, a.checked_scale {group} {col//8} digit.lane ok, factor]",
        f"  have h := a.patch_delta p lane digit ok digit_ok {col} {row} (by decide +kernel)",
        "    before (by decide +kernel) x scale",
        "  refine h.trans ?_",
        "  split",
        f"  · change digit.adjustment ({arg}) = _",
        "    rw [same]",
        "    exact exact_delta",
        "  · rfl", ""]


def normalized_scores(mode, primary, secondary, hidden, switched, before, after, recorded):
    """Bind the supplied first-step F32 pair to the exact RMS-normalized readout gap."""
    lines = ["theorem rms_features (control : Bool) :",
             "    (readout.rms control).width = (readout.data control).length ∧",
             "    (readout.rms control).energy = ((readout.data control).map Feature.square).sum ∧",
             "    (readout.rms control).margin =",
             "      ((readout.data control).map Feature.lhs).sum -",
             "      ((readout.data control).map Feature.rhs).sum := readout.rms_terms control", ""]
    report = {"epsilon": 1e-6, "epsilon_f32_bits": 0x358637BD, "tolerance": 0.0001}
    for name, state, margin, control, label, proven in (
            ("correct", hidden, before, "false", "clean", "clean"),
            (mode, switched, after, "true", "altered", "patched")):
        energy = sum(units(v, 149)**2 for v in state)
        exact = (margin / 2**197) / math.sqrt(energy / (len(state) * 2**298) + report["epsilon"])
        # Decimal strings keep the aggregate integers exact even in JSON readers
        # limited to 53 bits. No individual hidden coordinates or weights are exposed.
        values = {"energy_units": str(energy), "margin_units": str(margin), "normalized_gap": exact}
        lines += [f"theorem {label}_energy : readout.energy {control} = {energy} := by decide +kernel", ""]
        for implementation, scores in zip(("ort", "transformers"), recorded[name], strict=True):
            if scores.shape != (trace.VOCAB,) or scores.dtype != np.float32:
                raise ValueError("expected complete binary32 first-step scores")
            a, b = scores[primary], scores[secondary]
            observed = (units(a, 149) - units(b, 149)) / 2**149
            if not (observed * exact > 0 and abs(observed - exact) < report["tolerance"]):
                raise ValueError("normalized readout gap is outside the measured tolerance")
            values[implementation + "_gap"] = observed
            pair = label + "_" + implementation
            lines += [f"def {pair} : RMS.Pair := ⟨{a.view('<u4')}, {b.view('<u4')}⟩",
                      f"theorem {pair}_ok : (readout.rms {control}).check {pair} = true := by",
                      "  unfold Readout.rms",
                      f"  rw [readout_inputs.2.1, {label}_energy, {proven}]",
                      "  decide +kernel",
                      f"theorem {pair}_bound (a b : Nat) (eps : RMS.Epsilon a b) :",
                      f"    (readout.rms {control}).Enclosed {pair} a b :=",
                      f"  RMS.enclosed _ _ {pair}_ok eps", ""]
        values["max_abs"] = max(abs(values[i + "_gap"] - exact) for i in ("ort", "transformers"))
        report["control" if name == mode else "correct"] = values
    return lines, report


def proof(weights, directory, req, mode, tag, record, fault, recorded):
    key, row, col = trace.BIT_CONTROLS[mode]
    zero = key == "qzeros"
    group = row if zero else row // 128
    stride = 74 if zero else 9472
    pack, lane = divmod(col, 8)
    slot = lane // 2 + 4 * (lane % 2)
    diff = fault["first_difference"]
    source_base = weights.fields[PREFIX + key]["file_offsets"][0]
    word_at = source_base + (row * 448 + pack) * 4
    scale_at = weights.fields[PREFIX + "scales"]["file_offsets"][0] + (group * 3584 + col) * 2
    if (word_at + slot // 2 != diff["file_offset"] or col*stride + row//2 != diff["byte"] or
            slot % 2 != diff["source_nibble"] or diff["target_nibble"] != row % 2):
        raise ValueError("incorrect file or initializer location")
    word = weights.array(PREFIX + key)[row, pack]
    scale = weights.array(PREFIX + "scales")[group, col]
    raw_word = int(word)
    good = (raw_word >> (4 * slot)) & 15
    bad = (raw_word >> (4 * lane)) & 15
    before, after = diff["expected"], diff["actual"]
    bit = fault["bit"]["bit"]
    if (good != diff["expected_digit"] or bad != diff["actual_digit"] or
            ((before ^ after) != 1 << bit) or (before >> 4) != good or (after >> 4) != bad):
        raise ValueError("unexpected one-bit conversion")
    probe = directory / f"prefill-{req}.safetensors"
    capture = load(records.read_raw(probe, 2_000_000, record["probe_sha256"]))
    diagnose(req, mode, capture)
    focus = slice(group*128, (group+1)*128) if zero else slice(row, row+1)
    x = capture["correct.activated"][focus]
    down = [capture[m + ".down"][col] for m in ("correct", mode)]
    old, new = [capture[m + ".hidden"] for m in ("correct", mode)]
    activations = list(map(int, x.view("<u4")))
    logits = record["modes"]
    a = logits["correct"]["token_ids"][0]
    b = logits[mode]["token_ids"][0]
    if a == b:
        raise ValueError(f"the requested {mode} event is absent")
    head, norm = weights.array(HEAD), weights.array(NORM)
    features, margin, switched, slope = readout(old, new, col, norm, head[a], head[b])
    change = good-bad if zero else bad-good
    amount = sum(units(v, 149) for v in x) * units(scale, 149) * change
    predicted = margin * 2**149 + slope * amount
    if predicted >= 0:
        raise ValueError("the exact projected change is insufficient to reverse the order")

    lines = ["import LastLayer", "import SafeTensors.AWQBitMatrix", "import SafeTensors.AWQRMS", "",
             "open SafeTensors SafeTensors.AWQ SafeTensors.AWQ.Single CertifiedCheckpoint LastLayer",
             f"namespace {tag}", "set_option maxRecDepth 16384", "set_option maxHeartbeats 80000000", "",
             f"def digit : Digit := ⟨{raw(word)}, {lane}, {str(zero).lower()}, true,",
             f"    {before}, {after}, {bit}, {raw(scale)}⟩",
             f"def probe : Probe := ⟨digit, {activations},",
             f"    {down[0].view('<u4')}, {down[1].view('<u4')}⟩", ""]
    lines += ["theorem digit_ok : digit.check = true := by decide +kernel",
              "theorem digit_order :",
              f"    digit.source.read digit.lane = {good} ∧ digit.source.nibble digit.lane = {bad} ∧",
              f"    digit.before.toNat ^^^ digit.after.toNat = 2^{bit} := by decide +kernel", "",
              "theorem word :",
              f"    Cell shard2.file down.{'zero' if zero else 'weight'} {row} {pack} 4 {word_at} :=",
              f"  down.{'zero_cell' if zero else 'weight_cell'} {group} {pack} {0 if zero else row%128}",
              f"theorem scale : Cell shard2.file down.scale {group} {col} 2 {scale_at} :=",
              f"  down.scale_cell {group} {pack} 0 digit.lane",
              "theorem locations :",
              f"    output {pack} digit.lane = {col} ∧",
              f"    {word_at} + (slot digit.lane).val / 2 = {diff['file_offset']:d} ∧",
              f"    (slot digit.lane).val % 2 = {slot%2} ∧",
              f"    {col} * {stride} + {row} / 2 = {diff['byte']:d} ∧ {row} % 2 = 1 := by decide +kernel", ""]
    affected = f"{group*128} ≤ k ∧ k < {(group+1)*128}" if zero else f"k = {row}"
    lines += ["-- Arbitrary other bytes and positive scales. Only this byte is patched.",
              "theorem affected (buf : Nat → UInt8)",
              f"    (atByte : buf {diff['byte']:d} = digit.before)",
              "    (j k : Nat) (hk : k < 18944) (other : U4) (s : Int) (pos : 0 < s) :",
              f"    coefficient digit.zero (patch buf {diff['byte']:d} digit.after) {stride} j k other s ≠",
              f"      coefficient digit.zero buf {stride} j k other s ↔ j = {col} ∧ {affected} := by",
              f"  have h := digit.coefficients digit_ok buf {stride} {col} {row} (by decide) atByte",
              f"    (by decide +kernel) j k (by change {'k/128' if zero else 'k'} < 2 * {stride}; omega)",
              "    other s pos", "  rw [h]",
              f"  change (j = {col} ∧ {'k/128' if zero else 'k'} = {row}) ↔ _", "  omega", "",
              "theorem activations : probe.check = true := by decide +kernel",
              f"theorem exact_delta : probe.predicted = {amount} := by decide +kernel",
              "theorem projection_delta (xs : List (Int × Int))",
              "    (same : xs.map Prod.fst = probe.inputs.map units32) :",
              "    digit.contribution true xs - digit.contribution false xs =",
              f"      {amount} := (probe.exact xs same).trans exact_delta", "",
              *full_projection(col, stride, row, group, zero, diff["byte"], amount),
              *matrix_projection(col, row, group, zero, diff["byte"], amount),
              "theorem measured : probe.close probe.downBefore probe.downAfter = true := by decide +kernel",
              "", *features]

    lines += ["theorem readout_inputs : readout.check = true ∧ readout.size = 3584 ∧",
              f"    readout.position = {col} := by decide +kernel",
              f"theorem unchanged (j : Nat) (ne : j ≠ {col}) :",
              "    (readout.data true)[j]? = (readout.data false)[j]? :=",
              "  readout.unchanged j (by rw [readout_inputs.2.2]; exact ne)",
              "theorem hidden : probe.close readout.focus.hidden readout.replacement = true := by",
              "  decide +kernel", "",
              "-- Exact readout numerators in units of 2^-197.",
              f"theorem clean : readout.margin false = {margin} := by decide +kernel",
              f"theorem patched : readout.margin true = {switched} := by decide +kernel",
              "theorem ordered :",
              "    ((readout.data false).map Feature.rhs).sum < ((readout.data false).map Feature.lhs).sum ∧",
              "    ((readout.data true).map Feature.lhs).sum < ((readout.data true).map Feature.rhs).sum :=",
              "  readout.order (by rw [clean, patched]; decide +kernel)", "",
              "-- Even applying only the predicted exact change to the original hidden value",
              "-- pushes the new candidate ahead of the old one.",
              "theorem ideal_flip : 0 < readout.margin false ∧",
              "    readout.margin false * 2^149 + probe.predicted * readout.focus.slope < 0 := by",
              "  rw [clean, exact_delta]", "  decide +kernel", "",
              "-- Every alternative hidden value within 0.001 of the predicted change reverses the order.",
              "theorem stable_order (candidate : Nat)",
              "    (near : probe.close readout.focus.hidden candidate = true) :",
              "    ((({readout with replacement := candidate} : Readout).data true).map Feature.lhs).sum <",
              "      ((({readout with replacement := candidate} : Readout).data true).map Feature.rhs).sum := by",
              "  apply readout.stable_order probe _ candidate near",
              "  rw [clean, exact_delta]",
              "  decide +kernel", "",
              "theorem discrepancy :",
              "    ((readout.margin true - readout.margin false) * 2^149 -",
              "      probe.predicted * readout.focus.slope).natAbs * 1000 ≤",
              "        2^298 * readout.focus.slope.natAbs := readout.margin_bound probe hidden", ""]
    extra, normalization = normalized_scores(mode, a, b, old, new, margin, switched, recorded)
    lines += extra
    for label, token in [("original", a), ("alternative", b)]:
        lines += [f"theorem {label}_row (j : Fin 3584) :",
                  f"    Cell shard2.file LastLayer.head {token} j.val 2",
                  f"      ({weights.fields[HEAD]['file_offsets'][0]} + ({token} * 3584 + j.val) * 2) :=",
                  f"  LastLayer.classifier {token} j", ""]
    lines += ["#print axioms clean_ort_bound", "#print axioms altered_transformers_bound",
              "#print axioms source_projection",
              "#print axioms full_projection", "#print axioms stable_order",
              "#print axioms affected", "#print axioms projection_delta", "#print axioms ideal_flip",
              "#print axioms ordered", f"end {tag}", ""]
    roots = [tag + "." + line.split()[1] for line in lines if line.startswith("theorem ")]
    summary = {"request": req, "mode": mode, "source": key, "row": row, "output": col,
               "affected_coefficients": len(x), "source_word_offset": word_at,
               "scale_offset": scale_at, "initializer_byte": diff["byte"], "bit": bit,
               "before": before, "after": after, "changed_hidden_values": 1,
               "activation_sum": sum(map(float, x)), "correct_hidden": float(old[col]),
               "control_hidden": float(new[col]), "correct_down": float(down[0]), "control_down": float(down[1]),
               "exact_delta": amount / 2**298,
               "down_delta": float(down[1])-float(down[0]),
               "absolute_error": abs((float(down[1])-float(down[0])) - amount/2**298),
               "from_token": a, "to_token": b, "original_margin": margin / 2**197,
               "control_margin": switched / 2**197, "predicted_margin": predicted / 2**346,
               "normalization": normalization}
    return "\n".join(lines), roots, summary


def graph_check(weights, plan):
    """Reconstruct the byte comparison from the pinned release, independently of the log."""
    layer = weights.layer(27)
    raw = model.runtime.graph(layer, weights.cfg, None, expose=True)
    original = plan["layers"][27]
    if cap.digest(raw) != original["sha256"]:
        raise ValueError("the baseline decoder differs from the recorded graph")
    decoded = onnx.load_from_string(raw)
    name = "mlp.down_proj"
    if model.verify_matrix(decoded, layer, name) != original["projections"][name]:
        raise ValueError("the down projection differs from its matrix certificate")
    del decoded
    for mode, (field, row, col) in trace.BIT_CONTROLS.items():
        bad, bit = model.wrong_digit(raw, layer, name, field, row, col)
        fault = model.verify_control(bad, layer, name, weights.fields, layer=27, source=field)
        if dict(fault, bit=bit) != plan["controls"][mode]:
            raise ValueError(f"the reconstructed {mode} change differs from its record")
        del bad


def sources(weights, run, verified):
    report = records.read_json(verified / "verification.json")
    info, cases = records.inspect(run, digest=report["generation_sha256"])
    if (report["ok"] is not True or tuple(r["prompt"] for r in info["requests"]) != trace.BIT_PROMPTS or
            tuple(info["modes"]) != trace.BIT_MODES or report["revision"] != cap.REVISION):
        raise ValueError("expected the verified --bit-demo recording")
    for item in info["requests"]:
        if item["input_ids"] != weights.ids(item["prompt"]):
            raise ValueError("the recorded prompt tokens differ from the pinned tokenizer")
    plan = records.read_json(run / "matrices.json", info["matrices_sha256"])
    graph_check(weights, plan)
    lookup = {(s.request, s.mode): (s, j) for s, j in zip(cases, report["rows"], strict=True)}
    structure, locations_roots = locations(weights.report)
    parts = {"Checkpoint": certify.source(weights.report), "LastLayer": structure}
    roots = ["CertifiedCheckpoint." + name for name in ("checked", "inventory", "statistics")]
    roots += locations_roots
    summaries = []
    if weights.cfg["rms_norm_eps"] != 1e-6:
        raise ValueError("unexpected pinned RMSNorm epsilon")
    for i, mode, label in EVENTS:
        recorded = {}
        for branch in ("correct", mode):
            recorded[branch] = tuple(scores[0].copy() for scores in answers.scores(*lookup[i, branch], verified))
        code, events, summary = proof(weights, run, i, mode, label,
                                      info["requests"][i], plan["controls"][mode], recorded)
        parts[label] = code
        roots += events
        summaries.append(summary)
    # Keep both event proofs reachable from one exported module.
    parts["Impact"] = "import WeightCase\nimport ZeroCase\n"
    return parts, roots, {"generation_sha256": report["generation_sha256"], "events": summaries}


def verify(local, run, verified, output):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    parts, roots, result = sources(model.Weights(local), run, verified)
    count = certify.verify(parts, roots)
    result.update(roots=roots, declarations=count,
                  source_sha256={name: cap.digest(code.encode()) for name, code in parts.items()})
    output.mkdir(parents=True, mode=0o700)
    for name, code in parts.items():
        (output / f"{name}.lean").write_text(code, encoding="utf-8")
    (output / "impact.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "run", "verified", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify(args.local, args.run, args.verified, args.output)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Impact verification failed: {exc}") from None
    print(json.dumps(result["events"], indent=2))


if __name__ == "__main__":
    main()
