#!/usr/bin/env python3
"""Summarize the fixed Qwen examples without copying any weights or score arrays."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import awq_capture as cap
import qwen_answers as proofs
import qwen_data as data
import qwen_impact as effects
import qwen_model as model
import qwen_records as records
import qwen_trace as trace


def divergence(a, b):
    for i, (m, n) in enumerate(zip(a, b)):
        if m != n:
            return i
    if a != b:
        raise ValueError("unexpected strict prefix in a pair of generated answers")
    return None


def candidate(row, winner, other):
    return {"winner": winner, "alternative": other, "winner_logit": float(row[winner]),
            "alternative_logit": float(row[other]),
            "alternative_rank": 1 + int(np.sum(row > row[other]))}


def summarize(case, row, verified, tokenizer):
    if (case.request, case.mode) != (row["request"], row["mode"]):
        raise ValueError("trace order differs")
    native = row["native"]
    if (native["ok"] is not True or row["mismatched_steps"] or
            native["shape"] != [len(case.tokens), trace.VOCAB] or
            [e["token"] for e in native["records"]] != case.tokens or
            native["complete"] is not (case.tokens[-1] in trace.STOP)):
        raise ValueError(f"expected a verified trace for {case.file.name}")
    x, y = proofs.scores(case, row, verified)
    for scores in (x, y):
        ids, _, _ = trace.top(scores)
        if ids.tolist() != case.tokens:
            raise ValueError("strict winner differs")
    _, _, margins = trace.top(x)
    delta = x.astype(np.float64) - y
    error = np.max(np.abs(delta), axis=1)
    relative = np.linalg.norm(delta) / max(np.linalg.norm(y.astype(np.float64)), 1e-20)
    stable = margins > 2 * error
    for k, entry in enumerate(native["records"]):
        if (entry["stable"] is not bool(stable[k]) or
                math.ldexp(entry["margin_units"], -149) != margins[k] or
                math.ldexp(entry["max_error_units"], -149) != error[k]):
            raise ValueError("native and vectorized score comparisons differ")
    if (row["max_abs"] != float(error.max()) or native["stable_steps"] != int(stable.sum())
            or not math.isclose(row["relative_l2"], relative, rel_tol=5e-11)):
        raise ValueError("unexpected trace summary")
    return {"text": tokenizer.decode(case.tokens, skip_special_tokens=True),
            "token_ids": case.tokens, "complete": native["complete"],
            "stable_steps": native["stable_steps"], "min_top1_gap": float(margins.min()),
            "max_abs": row["max_abs"], "relative_l2": row["relative_l2"],
            "witness_sha256": row["sha256"]}, (x, y)


def bind_sources(path, audit, files, roots):
    """Only read independently reconstructed module names. Never execute supplied Lean source."""
    if (audit["roots"] != roots or type(audit["declarations"]) is not int or
            audit["declarations"] <= len(roots) or set(audit["source_sha256"]) != set(files)):
        raise ValueError("unexpected theorem coverage")
    for name, value in files.items():
        expected = value.encode()
        actual = records.read_raw(path / f"{name}.lean", len(expected), audit["source_sha256"][name])
        if actual != expected:
            raise ValueError(f"proof source differs from observed data in {name}")


def audit_paths(directories, info, generation_sha256):
    audits = {}
    for path in directories:
        audit = records.read_json(path / "answers.json")
        req = audit["request"]
        if (type(req) is not int or req in audits or not 0 <= req < len(info["requests"]) or
                audit["schema"] != "lean-safetensors/qwen-answers-v1" or
                audit["reported_revision"] != cap.REVISION or
                audit["generation_sha256"] != generation_sha256 or
                audit["prompt_ids"] != info["requests"][req]["input_ids"] or
                [b["mode"] for b in audit["trajectories"]] != info["modes"]):
            raise ValueError("missing, duplicate or unrelated certificate")
        audits[req] = (path, audit)
    if len(audits) != len(info["requests"]):
        raise ValueError("expected a certificate for every example request")
    return audits


def certificate(path, audit, modes, branches):
    files, roots, forks = proofs.sources(audit["prompt_ids"], branches)
    bind_sources(path, audit, files, roots)
    tokens = 0
    for branch in audit["trajectories"]:
        state = modes[branch["mode"]]
        if (state["token_ids"] != branch["token_ids"] or state["witness_sha256"] != branch["sha256"]
                or state["complete"] is not branch["complete"]):
            raise ValueError("certificate witness mismatch")
        tokens += len(state["token_ids"])
    expected = dict(zip(list(modes)[1:], forks, strict=True))
    if (audit["steps"] != tokens or audit["scores"] != 2 * trace.VOCAB * tokens or
            audit["first_changes"] != expected or audit["vocabulary"] != trace.VOCAB):
        raise ValueError("certificate coverage differs")
    return {"request": audit["request"], "modes": list(modes), "steps": tokens, "scores": audit["scores"],
            "roots": len(roots), "declarations": audit["declarations"],
            "answers_sha256": trace.sha256(path / "answers.json")}


def build(run, verified, local, answers=None, impact=None):
    tokenizer = Tokenizer.from_str(data._read(local, "tokenizer.json").decode())
    ref = records.read_json(verified / "verification.json")
    info, cases = records.inspect(run, digest=ref["generation_sha256"])
    plan = records.read_json(run / "matrices.json", info["matrices_sha256"])
    suite = (tuple(info["modes"]), tuple(r["prompt"] for r in info["requests"]))
    if (suite not in ((trace.EXAMPLE_MODES, trace.EXAMPLE_PROMPTS), (trace.BIT_MODES, trace.BIT_PROMPTS))
            or ref["ok"] is not True or info["max_new_tokens"] != 32 or
            ref["schema"] != "lean-safetensors/qwen-teacher-v1" or ref["model"] != cap.MODEL or
            ref["revision"] != cap.REVISION or ref["requests"] != len(info["requests"]) or
            ref["variants"] != len(info["modes"])):
        raise ValueError("only the fixed --demo and --bit-demo recordings with 32 steps are supported")
    audits = audit_paths(answers, info, ref["generation_sha256"]) if answers else {}
    checks = []
    lookup = {(s.request, s.mode): (s, j) for s, j in zip(cases, ref["rows"], strict=True)}
    prompts, totals = [], {"stable_steps": 0, "completed": 0, "steps": 0}
    for i, req in enumerate(info["requests"]):
        expected = tokenizer.encode(trace.render(req["prompt"]), add_special_tokens=False).ids
        if expected != req["input_ids"]:
            raise ValueError("prompt tokens differ")
        modes, baseline, branches = {}, None, []
        for mode in info["modes"]:
            state, (x, y) = summarize(*lookup[i, mode], verified, tokenizer)
            if state["text"] != req["modes"][mode]["text"]:
                raise ValueError("decoded answer differs from recorded text")
            if audits:
                branches.append((state["token_ids"], x, y))
            totals["steps"] += len(state["token_ids"])
            totals["completed"] += int(state["complete"])
            totals["stable_steps"] += state["stable_steps"]
            if baseline is None:
                baseline = state["token_ids"], x, y
            else:
                before, run0, ref0 = baseline
                after = state["token_ids"]
                k = divergence(before, after)
                state["first_change"] = k
                if k is not None:
                    state["comparison"] = {
                        "correct_ort": candidate(run0[k], before[k], after[k]),
                        "control_ort": candidate(x[k], after[k], before[k]),
                        "correct_transformers": candidate(ref0[k], before[k], after[k]),
                        "control_transformers": candidate(y[k], after[k], before[k])}
            modes[mode] = state
        if audits:
            checks.append(certificate(*audits[i], modes, branches))
        prompts.append({"prompt": req["prompt"], "input_tokens": len(expected), "modes": modes})
    totals.update(checked_pairs=totals["steps"] * trace.VOCAB)
    if any(totals[k] != ref[k] for k in totals):
        raise ValueError("wrong totals in verification report")

    report = {"model": cap.MODEL, "revision": cap.REVISION, "file_bytes": info["file_bytes"],
              "matrices_sha256": info["matrices_sha256"], "generation_sha256": ref["generation_sha256"],
              "verification_sha256": trace.sha256(verified / "verification.json"),
              "graphs": {str(q["index"]): q["sha256"] for q in plan["layers"]},
              "head_sha256": plan["head_sha256"], "controls": plan["controls"],
              "runtime": info["runtime"], "max_new_tokens": info["max_new_tokens"],
              "reference": {k: ref[k] for k in ("torch", "transformers", "threads")},
              "projection_count": plan["projection_count"], "checked_coefficients": plan["checked_coefficients"],
              "scales": plan["scales"], "subnormals": plan["subnormals"], "vocabulary": trace.VOCAB,
              "native": totals, "requests": prompts}
    if answers:
        report["kernel"] = {"scores": sum(x["scores"] for x in checks),
                            "roots": sum(x["roots"] for x in checks), "requests": checks}
    if impact is not None:
        detail = records.read_json(impact / "impact.json")
        if suite[0] != trace.BIT_MODES or detail["generation_sha256"] != ref["generation_sha256"]:
            raise ValueError("unexpected impact certificate")
        files, roots, observed = effects.sources(model.Weights(local), run, verified)
        if observed["events"] != detail["events"]:
            raise ValueError("impact events differ from reconstructed graph and activations")
        bind_sources(impact, detail, files, roots)
        report["impact"] = {"events": detail["events"], "declarations": detail["declarations"],
                            "roots": len(detail["roots"]), "sha256": trace.sha256(impact / "impact.json")}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "run", "verified"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--answers", type=Path, action="append", help="one per --all-controls run")
    parser.add_argument("--impact", type=Path, help="optional qwen_impact.py result for --bit-demo")
    args = parser.parse_args()
    print(json.dumps(build(args.run, args.verified, args.local, args.answers, args.impact),
                     ensure_ascii=False, indent=2))
