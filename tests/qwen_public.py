"""Offline consistency of the published measurements. The raw model run remains optional."""
from fractions import Fraction
import json
import math
import struct
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import awq_capture as cap
import qwen_checkpoint as checkpoint
from qwen_report import bind_sources, divergence
import qwen_trace as trace
sys.path.insert(0, str(ROOT / "scripts"))
import generation_chart as chart


def read(name):
    return json.loads((ROOT / "docs" / (name + ".json")).read_bytes())


class Reports(unittest.TestCase):
    def test_charts(self):
        for name in ("qwen-generation", "qwen-bits"):
            path = ROOT / "docs" / (name + ".json")
            svg = subprocess.check_output([sys.executable, ROOT / "scripts/generation_chart.py", path])
            self.assertEqual(svg, path.with_suffix(".svg").read_bytes())
            self.assertEqual(ElementTree.fromstring(svg).tag, "{http://www.w3.org/2000/svg}svg")

    def test_chart_claims_follow_results(self):
        report = read("qwen-generation")
        report["requests"][3]["modes"]["q_order"]["text"] = "The train leaves at 7:30."
        with self.assertRaisesRegex(ValueError, "translation"):
            chart.render(report)
        report = read("qwen-bits")
        report["impact"]["events"][0]["bit"] ^= 1
        with self.assertRaisesRegex(ValueError, "one-bit"):
            chart.render(report)
        report = read("qwen-bits")
        report["impact"]["events"][0]["normalization"]["control"]["ort_gap"] = 0
        with self.assertRaisesRegex(ValueError, "normalized"):
            chart.render(report)

    def test_answer_files_match_reconstructed_terms(self):
        roots = ["Example.ok"]
        files = {"Example": "theorem ok : 0 = 0 := rfl"}
        audit = {"roots": roots, "declarations": 2,
                 "source_sha256": {"Example": cap.digest(files["Example"].encode())}}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "Example.lean"
            source.write_text(files["Example"])
            bind_sources(directory, audit, files, roots)
            raw = files["Example"].replace("0", "1").encode()
            source.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "digest"):
                bind_sources(directory, audit, files, roots)
            audit["source_sha256"]["Example"] = cap.digest(raw)
            with self.assertRaisesRegex(ValueError, "differs from observed"):
                bind_sources(directory, audit, files, roots)
            audit["source_sha256"]["../Other"] = cap.digest(b"")
            with self.assertRaisesRegex(ValueError, "coverage"):
                bind_sources(directory, audit, files, roots)

    def test_release_and_branches(self):
        observed, roots = 0, 0
        for name, prompts, modes, steps, eos in (
                ("qwen-generation", trace.EXAMPLE_PROMPTS, trace.EXAMPLE_MODES, 333, 12),
                ("qwen-bits", trace.BIT_PROMPTS, trace.BIT_MODES, 80, 9)):
            data = read(name)
            self.assertEqual((data["model"], data["revision"]), (cap.MODEL, cap.REVISION))
            self.assertEqual(data["file_bytes"], sum(n for n, _ in checkpoint.PINS.values()))
            self.assertEqual((len(data["graphs"]), data["projection_count"]), (28, 196))
            self.assertEqual((data["scales"], data["subnormals"]), (50_978_816, 14))
            self.assertEqual(data["checked_coefficients"], 128 * data["scales"])
            self.assertEqual(data["vocabulary"], trace.VOCAB)
            self.assertEqual(data["native"], {"steps": steps, "stable_steps": steps,
                                              "completed": eos, "checked_pairs": steps * trace.VOCAB})
            self.assertEqual(tuple(r["prompt"] for r in data["requests"]), prompts)
            count = done = 0
            for i, (r, proof) in enumerate(zip(data["requests"], data["kernel"]["requests"], strict=True)):
                self.assertEqual((proof["request"], tuple(proof["modes"])), (i, modes))
                self.assertEqual(tuple(r["modes"]), modes)
                total = 0
                for label, case in r["modes"].items():
                    ids = case["token_ids"]
                    self.assertEqual(case["complete"], ids[-1] in trace.STOP)
                    self.assertFalse(any(token in trace.STOP for token in ids[:-1]))
                    self.assertEqual(len(ids), case["stable_steps"])
                    self.assertGreater(case["min_top1_gap"], 2 * case["max_abs"])
                    if not case["complete"]:
                        self.assertEqual(len(ids), data["max_new_tokens"])
                    if label != "correct":
                        self.assertFalse(data["controls"][label]["native"]["ok"])
                        baseline = r["modes"]["correct"]["token_ids"]
                        k = divergence(baseline, ids)
                        self.assertEqual(case["first_change"], k)
                        if k is not None:
                            for branch, example in case["comparison"].items():
                                win, alt = (baseline[k], ids[k]) if branch.startswith("correct") else (ids[k], baseline[k])
                                self.assertEqual((example["winner"], example["alternative"]), (win, alt))
                                self.assertGreater(example["winner_logit"], example["alternative_logit"])
                    total += len(ids)
                    done += int(case["complete"])
                count += total
                self.assertEqual((proof["steps"], proof["scores"]), (total, 2 * total * trace.VOCAB))
                self.assertGreater(proof["declarations"], proof["roots"])
            self.assertEqual((count, done), (steps, eos))
            self.assertEqual(data["kernel"]["scores"], 2 * steps * trace.VOCAB)
            observed += data["kernel"]["scores"]
            roots += data["kernel"]["roots"]
        self.assertEqual((observed, roots), (125_604_864, 563))

    def test_exact_rms_intervals(self):
        data = read("qwen-bits")
        for event in data["impact"]["events"]:
            mode = event["mode"]
            scores = data["requests"][event["request"]]["modes"][mode]["comparison"]
            n = event["normalization"]
            lo = Fraction.from_float(struct.unpack("<f", struct.pack("<I", n["epsilon_f32_bits"]))[0])
            hi = Fraction(1, 1_000_000)
            self.assertLess(lo, hi)
            self.assertEqual(n["tolerance"], 1e-4)
            for key, sign in [("correct", 1), ("control", -1)]:
                row = n[key]
                m = Fraction(int(row["margin_units"]), 2**197)
                mean = Fraction(int(row["energy_units"]), 3584 * 2**298)
                self.assertGreater(sign * m, 0)
                ideal = float(m) / math.sqrt(float(mean + hi))
                self.assertAlmostEqual(ideal, row["normalized_gap"])
                for impl in ("ort", "transformers"):
                    pair = scores[key + "_" + impl]
                    gap = Fraction(pair["winner_logit"]) - Fraction(pair["alternative_logit"])
                    self.assertEqual(sign * float(gap), row[impl + "_gap"])
                    self.assertGreater(gap, Fraction(1, 10000))
                    for eps in (lo, (lo + hi)/2, hi):
                        squared = m**2 / (mean + eps)
                        self.assertLess((gap - Fraction(1, 10000))**2, squared)
                        self.assertLess(squared, (gap + Fraction(1, 10000))**2)
                self.assertLess(row["max_abs"], 1e-4)

    def test_identified_changes(self):
        examples = read("qwen-generation")["requests"]
        self.assertEqual([q["modes"]["q_order"]["first_change"] for q in examples], [None, None, None, 0])
        self.assertEqual(examples[3]["modes"]["correct"]["text"], "Le train part à 7h30.")
        self.assertEqual(examples[3]["modes"]["q_order"]["text"], "The train leaves at 7:31.")
        data = read("qwen-bits")
        self.assertEqual(len(data["impact"]["events"]), 2)
        self.assertEqual(data["impact"]["roots"], 74)
        self.assertGreater(data["impact"]["declarations"], data["impact"]["roots"])
        for event in data["impact"]["events"]:
            control = data["controls"][event["mode"]]
            target = control["first_difference"]
            self.assertEqual(event["before"] ^ event["after"], 1 << event["bit"])
            self.assertEqual(event["affected_coefficients"], 128 if event["source"] == "qzeros" else 1)
            self.assertEqual(event["changed_hidden_values"], 1)
            self.assertEqual((event["row"], event["output"]), trace.BIT_CONTROLS[event["mode"]][1:])
            self.assertEqual((target["expected"], target["actual"]), (event["before"], event["after"]))
            self.assertEqual(target["byte"], control["bit"]["initializer_byte"])
            self.assertGreater(event["original_margin"], 0)
            self.assertLess(max(event["control_margin"], event["predicted_margin"]), 0)
            self.assertLess(event["absolute_error"], 0.001)
            self.assertAlmostEqual(event["control_hidden"] - event["correct_hidden"], event["down_delta"])


if __name__ == "__main__":
    unittest.main()
