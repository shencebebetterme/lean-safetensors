"""Offline checks for score binding and independently replayed full-vocabulary proofs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import certify
import qwen_answers as answers
import qwen_records as records
import qwen_trace as trace


def matrices():
    """A parser-only fixture for the release's matrix coverage report."""
    result = {"layers": [], "controls": {}, "projection_count": 196,
              "checked_coefficients": 6_525_288_448, "scales": 50_978_816, "subnormals": 14}
    for i in range(28):
        layers = {}
        for name, (k, n) in records.SHAPES.items():
            sub = {(1, "mlp.gate_proj"): 2, (1, "mlp.up_proj"): 12}.get((i, name), 0)
            layers[name] = {"shape": [k, n], "ok": True, "groups": k // 128, "checked_coefficients": k*n,
                            "scales": k*n // 128, "subnormals": sub, "examples": [{}] * sub}
        result["layers"].append({"index": i, "projections": layers})
    return result


class AnswerTests(unittest.TestCase):
    def test_matrix_coverage(self):
        result = matrices()
        records.matrices(result, ["correct"])
        for field, invalid in (("ok", False), ("groups", 29), ("subnormals", 0), ("shape", [18944, 3584])):
            entry = result["layers"][1]["projections"]["mlp.up_proj"]
            with self.subTest(field=field), patch.dict(entry, {field: invalid}), self.assertRaises(ValueError):
                records.matrices(result, ["correct"])
        result["layers"][2]["index"] = 1
        with self.assertRaises(ValueError):
            records.matrices(result, ["correct"])

    def test_reports_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "report.json"
            p.write_bytes(b'{"modes":[],"modes":[]}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                records.read_json(p)
            p.write_bytes(b"{}")
            for digest in ("", None, 0, trace.sha256(p)[1:]):
                with self.assertRaisesRegex(ValueError, "digest"):
                    records.read_json(p, digest)
            with self.assertRaisesRegex(ValueError, "oversized"):
                records.read_raw(p, 1)

    @patch.object(trace, "VOCAB", 4)
    def test_commitment_includes_losing_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            verified = folder / "witness"
            verified.mkdir()
            x = np.array([[1, -0.0, 5, 2]], np.float32)
            path = folder / trace.filename(1, "correct")
            runtime = dict(runtime=x, tokens=np.array([[2]], np.uint32), runners=np.array([[3]], np.uint32))
            save_file(runtime, path)
            case = records.Case(1, "correct", [1], [2], path, trace.sha256(path))
            paired = verified / path.name
            save_file(dict(runtime, reference=x), paired)
            native = json.loads(subprocess.check_output([records.CHECKER, "--trace", paired], timeout=10))
            row = {"request": 1, "mode": "correct", "mismatched_steps": [],
                   "sha256": trace.sha256(paired), "native": native}
            answers.scores(case, row, verified)
            row["native"]["stable_steps"] = 0
            with self.assertRaisesRegex(ValueError, "native recheck"):
                answers.scores(case, row, verified)
            x[0, 1] = 0.0  # Same mathematical scores and ranking. One recorded bit has changed.
            save_file(dict(runtime, reference=x), paired)
            row["sha256"] = trace.sha256(paired)
            with self.assertRaisesRegex(ValueError, "different scores"):
                answers.scores(case, row, verified)

    @patch.object(trace, "VOCAB", 4)
    def test_replay_and_mutation(self):
        x = np.array([[1, 2, 3, -0.0], [2, 9, 1, 0]], np.float32)
        y = np.array([[1, 2, 3, -2.0], [2, 1, -3, 5]], np.float32)
        with patch.object(answers, "WORDS", 2):
            files, roots, k = answers.sources([2, 3], [([2, 1], x, x), ([2, 3], y, y), ([2, 1], x, x)])
        self.assertEqual(k, [1, None])
        self.assertIn("CertifiedAnswers.same2", roots)
        self.assertIn("CertifiedAnswers.reversed", roots)
        self.assertGreater(certify.verify(files, roots), len(roots))
        # Falsify one unselected competitor in only the reference row.
        y[0, 3] = 4
        broken = answers.step_source("a0", 2, x[0], y[0])
        with self.assertRaisesRegex(RuntimeError, "lean failed"):
            certify.verify({"Stepa0": broken}, ["CertifiedAnswers.a0_ok"])
        with self.assertRaises(ValueError):
            answers.sources(["#eval"], [([2, 1], x, x)])
        with self.assertRaises(ValueError):
            answers.sources([1], [([2, False], x, x)])
        with self.assertRaisesRegex(ValueError, "positive maximum"):
            answers.encode(np.full(4, -2, np.float32), 0)

    def test_same_or_missing_suffix(self):
        self.assertEqual(answers.fork_source([7], [7])[1:], (["same"], None))
        with self.assertRaisesRegex(ValueError, "strict prefix"):
            answers.fork_source([7], [7, 2])


if __name__ == "__main__":
    unittest.main()
