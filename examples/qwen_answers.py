#!/usr/bin/env python3
"""Certify complete vocabulary rankings for recorded Qwen answers, offline."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import load

import awq_capture as cap
import certify
import qwen_records as records
import qwen_trace as trace

WORDS = 256


def witness(case, row):
    """Bind the pair of raw score matrices to the original ORT witness and native result."""
    if ((row["request"], row["mode"]) != (case.request, case.mode)
            or row["mismatched_steps"] or row["native"]["ok"] is not True):
        raise ValueError(f"unverified trajectory for request {case.request}, {case.mode}")
    return row["sha256"]


def scores(case, row, folder):
    digest = witness(case, row)
    raw = records.read_raw(folder / case.file.name, 64_000_000, digest)
    pair = load(raw)
    actual = records.read_scores(case)
    if set(pair) != {*actual, "reference"}:
        raise ValueError("unexpected certified trace fields")
    for name, original in actual.items():
        a = pair[name]
        if a.shape != original.shape or a.dtype != original.dtype or a.tobytes() != original.tobytes():
            raise ValueError("verification and original generation contain different scores or IDs")
    ref = pair["reference"]
    if ref.shape != actual["runtime"].shape or ref.dtype != np.float32:
        raise ValueError("invalid reference dimensions or dtype")
    # Run the native exact difference scan again over the same immutable byte snapshot.
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "scores.safetensors"
        file.write_bytes(raw)
        proc = subprocess.run([records.CHECKER, "--trace", "--", file], capture_output=True,
                              encoding="utf-8", timeout=240)
    if proc.returncode or proc.stderr or json.loads(proc.stdout) != row["native"]:
        raise ValueError(f"native recheck differs in {case.file.name}")
    return pair["runtime"], ref


def blocks(words):
    """Render raw little-endian U32 words as fixed-width chunks of a natural number."""
    chunks = []
    for i in range(0, len(words), WORDS):
        block = words[i:i+WORDS]
        raw = int.from_bytes(block.tobytes(), "little")
        chunks.append(f"  ⟨{len(block)}, 0x{raw:x}⟩")
    return "[\n" + ",\n".join(chunks) + "]"


def encode(values, token, *, vocab=None):
    vocab = trace.VOCAB if vocab is None else vocab
    if (values.shape != (vocab,) or values.dtype != np.float32 or
            type(token) is not int or not 0 <= token < len(values)):
        raise ValueError("invalid vocabulary row")
    if not values[token] > 0:
        raise ValueError("packed proof requires a positive maximum, native --trace supports any sign")
    words = values.view("<u4")
    return f"⟨{blocks(words[:token])}, 0x{words[token]:x}, {blocks(words[token+1:])}⟩"


def step_source(name, token, x, y, *, vocab=None):
    vocab = trace.VOCAB if vocab is None else vocab
    return f"""import SafeTensors.AWQPacked
namespace CertifiedAnswers
open SafeTensors.AWQ.Greedy.Packed
set_option maxRecDepth 8192
set_option maxHeartbeats 80000000

def {name} : Step := ⟨{token:d},
  {encode(x, token, vocab=vocab)},
  {encode(y, token, vocab=vocab)}⟩

theorem {name}_ok : {name}.check {vocab} = true := by decide +kernel
end CertifiedAnswers
"""


def run_source(label, names, tokens, complete, *, vocab=None):
    vocab = trace.VOCAB if vocab is None else vocab
    status = str(complete).lower()
    lines = [f"def {label} : Run := ⟨[{', '.join(names)}]⟩",
             f"theorem {label}_tokens : {label}.tokens = {tokens} := by decide +kernel",
             f"theorem {label}_ok : {label}.check {vocab} {status} = true := by",
             f"  simp only [Run.check, {label}, List.all_cons, List.all_nil,",
             "    " + ", ".join(name + "_ok" for name in names) + ", Bool.true_and]",
             "  decide +kernel",
             f"theorem {label}_strict : ∀ s ∈ {label}.rows, s.Strict {vocab} :=",
             f"  ({label}.checked {label}_ok).1",
             f"theorem {label}_path (reference : Bool) (model : List Nat → Fin {vocab} → Int)",
             f"    (recorded : {label}.Matches reference prompt model) : {label}.Path prompt model :=",
             f"  {label}.path {label}_ok recorded", ""]
    roots = [label + suffix for suffix in ("_tokens", "_ok", "_strict", "_path")]
    return lines, roots


def fork_source(left, right, index=1):
    suffix = "" if index == 1 else str(index)
    label = "control" + suffix
    for k, (a, b) in enumerate(zip(left, right)):
        if a != b:
            u, v = f"a{k}", "abcde"[index] + str(k)
            lines = [f"theorem common_prefix{suffix} :",
                     f"    prompt ++ baseline.tokens.take {k} = prompt ++ {label}.tokens.take {k} ∧",
                     f"    baseline.rows[{k}]? = some {u} ∧ {label}.rows[{k}]? = some {v} ∧",
                     f"    {u}.token = {a} ∧ {v}.token = {b} := by",
                     f"  refine ⟨by decide +kernel, rfl, rfl, rfl, rfl⟩", "",
                     f"theorem reversed{suffix} :",
                     f"    (∀ r ∈ [{u}.runtime, {u}.reference], units32 (r.bits {b}) < units32 (r.bits {a})) ∧",
                     f"    (∀ r ∈ [{v}.runtime, {v}.reference], units32 (r.bits {a}) < units32 (r.bits {b})) :=",
                     f"  {u}.reversed {v} {u}_ok {v}_ok (by decide +kernel)", ""]
            return lines, ["common_prefix" + suffix, "reversed" + suffix], k
    if left != right:
        raise ValueError("one trajectory is a strict prefix of the other")
    return [f"theorem same{suffix} : baseline.tokens = {label}.tokens := by decide +kernel", ""], [
        "same" + suffix], None


def sources(prompt, branches, *, vocab=None):
    """Only bounded natural numbers and internal identifiers enter Lean syntax."""
    vocab = trace.VOCAB if vocab is None else vocab
    if (type(vocab) is not int or not 2 <= vocab <= trace.VOCAB or
            type(prompt) is not list or not 1 <= len(prompt) <= 128 or not 1 <= len(branches) <= trace.MAX_MODES or
            any(type(i) is not int or not 0 <= i < vocab for i in prompt)):
        raise ValueError("unexpected prompt IDs or branch count")
    files, lines, roots, forks = {}, [], [], []
    for j, (tokens, x, y) in enumerate(branches):
        if type(tokens) is not list or not 1 <= len(tokens) <= trace.MAX_STEPS:
            raise ValueError("unexpected trajectory length")
        names = []
        for k, (token, actual, ref) in enumerate(zip(tokens, x, y, strict=True)):
            name = "abcde"[j] + str(k)
            names.append(name)
            files["Step" + name] = step_source(name, token, actual, ref, vocab=vocab)
            roots.append(name + "_ok")
        label = ("baseline", "control", "control2", "control3", "control4")[j]
        extra, theorems = run_source(label, names, tokens, tokens[-1] in trace.STOP, vocab=vocab)
        lines += extra
        roots += theorems
    for j in range(1, len(branches)):
        extra, theorems, fork = fork_source(branches[0][0], branches[j][0], j)
        lines += extra
        roots += theorems
        forks.append(fork)
    start = [*(f"import {module}" for module in files), "", "namespace CertifiedAnswers",
             "open SafeTensors.AWQ SafeTensors.AWQ.Greedy.Packed", "set_option maxRecDepth 8192",
             "set_option maxHeartbeats 80000000", "", f"def prompt : List Nat := {prompt}", ""]
    files["Answers"] = "\n".join([*start, *lines, "#print axioms baseline_path",
                                     "#print axioms " + roots[-1], "end CertifiedAnswers", ""])
    return files, ["CertifiedAnswers." + name for name in roots], forks


def certify_run(run, verified, output, request=0, control=None, all_controls=False):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if type(request) is not int or not 0 <= request < trace.MAX_PROMPTS:
        raise ValueError("invalid request index")
    if control is not None and control not in trace.FAULTS:
        raise ValueError("invalid control")
    report = records.read_json(verified / "verification.json")
    if (report["schema"] != "lean-safetensors/qwen-teacher-v1" or
            report["model"] != cap.MODEL or report["revision"] != cap.REVISION):
        raise ValueError("unexpected reference report")
    info, cases = records.inspect(run, digest=report["generation_sha256"])
    if request >= len(info["requests"]) or (control and control not in info["modes"]):
        raise ValueError("no such request or control in the recording")
    if len(cases) != len(report["rows"]):
        raise ValueError("incomplete verification report")
    rows = {(s.request, s.mode): (s, t) for s, t in zip(cases, report["rows"], strict=True)}
    modes = info["modes"] if all_controls else (["correct", control] if control else ["correct"])
    observations, branches = [], []
    for mode in modes:
        case, row = rows[request, mode]
        x, y = scores(case, row, verified)
        observations.append({"mode": mode, "sha256": row["sha256"], "token_ids": case.tokens,
                             "complete": case.tokens[-1] in trace.STOP})
        branches.append((case.tokens, x, y))
    prompt = info["requests"][request]["input_ids"]
    files, roots, forks = sources(prompt, branches)
    steps = sum(len(ids) for ids, _, _ in branches)
    print(f"Replaying {steps} token choices over {2 * trace.VOCAB * steps:,} F32 scores", flush=True)
    count = certify.verify(files, roots)
    audit = {"schema": "lean-safetensors/qwen-answers-v1", "reported_revision": cap.REVISION,
             "scope": "Complete supplied F32 rows and token histories. Model provenance is external.",
             "generation_sha256": report["generation_sha256"],
             "request": request, "prompt_ids": prompt, "trajectories": observations,
             "first_changes": dict(zip(modes[1:], forks, strict=True)),
             "steps": steps, "vocabulary": trace.VOCAB,
             "scores": 2 * trace.VOCAB * steps,
             "roots": roots, "declarations": count,
             "source_sha256": {key: cap.digest(value.encode()) for key, value in files.items()}}
    output.mkdir(parents=True, mode=0o700)
    for module, code in files.items():
        (output / (module + ".lean")).write_text(code, encoding="utf-8")
    (output / "answers.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="awq_generate.py run directory")
    parser.add_argument("--verified", required=True, type=Path, help="qwen_teacher.py witness directory")
    parser.add_argument("--request", type=int, default=0, help="zero-based request ID, default 0")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--control", choices=list(trace.FAULTS), help="also certify one control")
    controls.add_argument("--all-controls", action="store_true", help="certify every mode for this request")
    parser.add_argument("--output", required=True, type=Path, help="new local certificate directory")
    args = parser.parse_args()
    try:
        audit = certify_run(args.run, args.verified, args.output, args.request, args.control, args.all_controls)
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Certificate failed: {exc}") from None
    print(f"Kernel checked {audit['scores']:,} scores. First changes: {audit['first_changes']}")


if __name__ == "__main__":
    main()
