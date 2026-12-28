#!/usr/bin/env python3
"""Recheck local, full-vocabulary paired ORT traces and both sides of an activation change."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import load
from tokenizers import Tokenizer

import certify
from int8_decode import MODES, PROMPT, VOCAB, input_ids
from int8_evidence import activation_source
from int8_graph import PINS, digest, require, snapshot
import qwen_answers
from qwen_records import CHECKER, read_json, read_raw
from qwen_trace import STOP, top


def rows(a, b, c):
    return "[\n" + ",\n".join(f"  ⟨{int(i)}, {int(j)}, {int(k)}⟩"
                              for i, j, k in zip(a, b, c, strict=True)) + "]"


def bridge_source(data, detail):
    arrays = {"x": ("u1", (39,)), "z": ("u1", ()), "before_up": ("<i4", (39,)),
              "after_up": ("<i4", (39,)), "down_row": ("i1", (896,)),
              "before_down": ("<i4", (896,)), "after_down": ("<i4", (896,))}
    require(set(data) == set(arrays) and all(data[n].dtype == np.dtype(t) and data[n].shape == shape
                                            for n, (t, shape) in arrays.items()), "malformed probe")
    require(int(data["z"]) == detail["up_zero"] == 154 and detail["position_19"] ==
            {"activation": int(data["x"][19]), "up": [int(data[n][19]) for n in ("before_up", "after_up")]},
            "inconsistent position 19")
    up = rows(data["x"], data["before_up"], data["after_up"])
    down = rows(data["down_row"], data["before_down"], data["after_down"])
    return f"""import SafeTensors.BF16Evidence

namespace MeasuredBridge
open SafeTensors.BF16 SafeTensors.BF16.Train
set_option maxRecDepth 16384
set_option maxHeartbeats 20000000

{activation_source(detail)}
def up : List Observation := {up}
def down : List Observation := {down}

theorem changes :
    up.length = 39 ∧ down.length = 896 ∧ up.all Observation.up = true ∧
    down.all Observation.down = true ∧
    up.countP (fun r => r.before != r.after) = 39 ∧
    down.countP (fun r => r.before != r.after) = 843 := by decide +kernel

theorem first (r : Observation) (mem : r ∈ up)
    (x a b : Fin 896 → Int) (observed : x 485 = r.value)
    (old : a 485 = decode (p.byte w)) (new : b 485 = decode (p.idealByte w))
    (same : ∀ j, j ≠ 485 → b j = a j) :
    dot x b 154 - dot x a 154 = r.after - r.before :=
  r.first (List.all_eq_true.mp changes.2.2.1 r mem) x a b observed old new same

theorem second (r : Observation) (mem : r ∈ down)
    (x y col : Fin 4864 → Int) (z : Int) (observed : col 4679 = r.value)
    (old : x 4679 = 110) (new : y 4679 = 109)
    (same : ∀ j, j ≠ 4679 → y j = x j) :
    dot y col z - dot x col z = r.after - r.before :=
  r.second (List.all_eq_true.mp changes.2.2.2.1 r mem) x y col z observed old new same

#print axioms first
#print axioms second
end MeasuredBridge
"""


def branch(raw, record, tokenizer):
    data = load(raw)
    tokens = record["tokens"]
    rows = len(tokens)
    require(type(tokens) is list and 1 <= rows <= 32 and tokens[-1] in STOP and
            all(type(i) is int and 0 <= i < VOCAB for i in tokens), "unexpected token IDs")
    for name, dt, width in [("runtime", "<f4", VOCAB), ("reference", "<f4", VOCAB),
                            ("tokens", "<u4", 1), ("runners", "<u4", 1)]:
        require(data[name].shape == (rows, width) and data[name].dtype == np.dtype(dt), "invalid trace field")
    x, y = data["runtime"], data["reference"]
    require(x.tobytes() == y.tobytes() and digest(x.tobytes()) == record["scores_sha256"],
            "mismatched paired scores")
    winner, runner, gap = top(x)
    require(winner.tolist() == tokens == data["tokens"].ravel().tolist() and
            runner.tolist() == data["runners"].ravel().tolist() and gap.min() == record["minimum_gap"] and
            x[0, [785, 1, 2304]].tolist() == record["first_scores"] and tokenizer.decode(tokens) == record["text"],
            "inconsistent token or score report")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "trace.safetensors"
        file.write_bytes(raw)
        p = subprocess.run([CHECKER, "--trace", "--", file], text=True, capture_output=True, timeout=240)
        require(not p.returncode and not p.stderr and json.loads(p.stdout)["stable_steps"] == rows,
                "native paired trace rejected")
    return tokens, x, y


def generate(folder, tokenizer_path):
    tok = Tokenizer.from_str(snapshot(tokenizer_path, "tokenizer.json").decode())
    report = read_json(folder / "decoding.json")
    require(report["schema"] == "lean-safetensors/qwen-int8-decode-v1" and
            report["prompt"] == PROMPT and report["input_ids"] == input_ids(tok) and
            report["vocabulary"] == VOCAB and tuple(report["modes"]) == MODES and
            report["modes"]["export"]["graph_sha256"] == PINS["model_int8.onnx"][-1],
            "unexpected Qwen experiment")
    observation = report["bridge"]
    data = load(read_raw(folder / "bridge.safetensors", 64_000, observation["evidence_sha256"]))
    probe = bridge_source(data, observation)
    branches = [branch(read_raw(folder / f"{m}.safetensors", 40_000_000), report["modes"][m], tok)
                for m in MODES]
    steps = sum(len(t) for t, _, _ in branches)
    files, roots, forks = qwen_answers.sources(report["input_ids"], branches, vocab=VOCAB)
    require(forks == [0, 0] and steps == report["compared_steps"], "wrong coverage")
    files["Answers"] = "import MeasuredBridge\n" + files["Answers"]
    roots += ["MeasuredBridge." + key for key in ("codes", "changes", "first", "second")]
    return {"MeasuredBridge": probe, **files}, roots, steps


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="experiment output from qwen_int8.py")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="new private directory for local proof files")
    args = p.parse_args()
    try:
        require(not args.output.exists(), f"refusing to overwrite {args.output}")
        files, roots, steps = generate(args.run, args.tokenizer)
        count = certify.verify(files, roots)
        audit = {"schema": "lean-safetensors/qwen-int8-proof-v1", "paired_steps": steps,
                 "paired_scores": VOCAB * steps, "roots": roots, "declarations": count,
                 "source_sha256": {name: digest(text.encode()) for name, text in files.items()}}
        args.output.mkdir(mode=0o700, parents=True)
        for name, text in files.items():
            (args.output / f"{name}.lean").write_text(text, encoding="utf-8")
        (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, RuntimeError, KeyError, TypeError, IndexError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Proof check failed: {exc}") from None


if __name__ == "__main__":
    main()
