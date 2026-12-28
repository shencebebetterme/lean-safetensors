"""No model files or numerical Python packages are required for these checks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import qwen_excerpt as excerpt


def reports():
    return [json.loads((excerpt.DOCS / (name + ".json")).read_bytes())
            for name, _, _ in excerpt.SUITES]


class Excerpt(unittest.TestCase):
    def test_kernel_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "local"
            p = subprocess.run([sys.executable, "-S", ROOT / "examples/qwen_excerpt.py",
                                "--json", "--output", output], cwd=folder, capture_output=True,
                               text=True, timeout=180)
            self.assertEqual(p.returncode, 0, p.stderr)
            report = json.loads(p.stdout)
            self.assertEqual(report, json.loads((output / "excerpt.json").read_bytes()))
            sha = hashlib.sha256((output / "PublishedExamples.lean").read_bytes()).hexdigest()
            self.assertEqual(report["source_sha256"], sha)
            self.assertEqual((report["histories"], report["steps"], report["complete"]), (29, 413, 21))
            self.assertEqual((report["comparisons"], report["equal"], len(report["reversals"])), (22, 10, 12))
            self.assertEqual((report["pairwise_score_words"], report["conditional_matrix_changes"]), (96, 2))
            self.assertEqual(report["normalized_gap_checks"], 8)
            self.assertEqual(len(report["roots"]), 56)
            self.assertIn("PublishedExamples.coverage", report["roots"])
            self.assertIn("PublishedExamples.Bit1.delta", report["roots"])
            with self.assertRaises(FileExistsError):
                excerpt.replay(output)

    def test_false_winner(self):
        data = reports()
        translation = data[0]["requests"][3]["modes"]["q_order"]
        translation["comparison"]["control_ort"]["winner_logit"] = -1.0
        code, roots, _ = excerpt.sources(data)
        with self.assertRaisesRegex(RuntimeError, "lean failed"):
            excerpt.certify.verify({"PublishedExamples": code}, roots)

    def test_consistent_display_can_still_have_the_wrong_margin(self):
        data = reports()
        row = data[1]["impact"]["events"][0]["normalization"]["correct"]
        row["margin_units"] = str(2 * int(row["margin_units"]))
        row["normalized_gap"] *= 2
        row["max_abs"] = max(abs(row["normalized_gap"] - row[key]) for key in ("ort_gap", "transformers_gap"))
        code, roots, _ = excerpt.sources(data)
        with self.assertRaisesRegex(RuntimeError, "lean failed"):
            excerpt.certify.verify({"PublishedExamples": code}, roots)
        for value in ("+1", "0001", "1" * 181, "0.5", " 1", "2 + 3", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                excerpt.exact_integer(value)

    def test_bounded_literals(self):
        for invalid in (float("nan"), float("inf"), 0.1, "0.5", True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                excerpt.f32(invalid)
        data = reports()
        data[0]["requests"][0]["prompt"] = "prompt-must-not-become-Lean"
        code, _, _ = excerpt.sources(data)
        self.assertNotIn("prompt-must-not-become-Lean", code)
        data[0]["requests"][0]["modes"]["correct"]["token_ids"][0] = "not-a-token"
        with self.assertRaises(ValueError):
            excerpt.sources(data)
        data = reports()
        data[1]["impact"]["events"][1]["output"] = -1
        with self.assertRaises(ValueError):
            excerpt.sources(data)


if __name__ == "__main__":
    unittest.main()
