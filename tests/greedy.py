"""Independent exact arithmetic and negative cases for full-vocabulary greedy traces."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

CHECK = Path(__file__).resolve().parents[1] / ".lake/build/bin/awq-check"


def units(value):
    """Convert finite F32 to integer multiples of 2^-149, exactly via binary64."""
    n, d = float(value).as_integer_ratio()
    return (n * 2**149) // d


class Greedy(unittest.TestCase):
    def run_native(self, data, ok=True):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "--trace"
            save_file(data, path)
            p = subprocess.run([CHECK, "--trace", "--", path.name], cwd=tmp,
                               capture_output=True, timeout=45)
            self.assertEqual(p.returncode, 0 if ok else 1, (p.stdout, p.stderr))
            result = json.loads(p.stdout)
            self.assertEqual(result["ok"], ok)
            return result

    def scores(self):
        x = np.array([[2, 1, 1, -2], [-2, -1, -3, -4], [2, -2, -3, 4]], np.float32)
        y = x.copy()
        y[0, 0] -= 0.25
        y[2, 1] += 1  # Same strict winner, but 2 * max error equals the margin.
        return {"runtime": x, "reference": y, "tokens": np.array([[0], [1], [3]], "<u4"),
                "runners": np.array([[1], [0], [0]], "<u4")}

    def test_all_scores_and_radius(self):
        data = self.scores()
        result = self.run_native(data)
        self.assertFalse(result["complete"])
        self.assertEqual(result["stable_steps"], 2)
        self.assertEqual(result["checked_pairs"], 12)
        self.assertEqual(len(result["records"]), 3)
        for i, record in enumerate(result["records"]):
            a, b = data["runtime"][i], data["reference"][i]
            best, second = record["token"], record["runner"]
            self.assertEqual(best, int(a.argmax()))
            self.assertEqual(best, int(b.argmax()))
            self.assertEqual(units(a[best]) - units(a[second]), record["margin_units"])
            self.assertEqual(record["max_error_units"], max(abs(units(x)-units(y))
                                                           for x, y in zip(a, b, strict=True)))
            self.assertEqual(record["stable"], record["margin_units"] > 2 * record["max_error_units"])

    def test_tiny_and_extreme_values(self):
        least = np.nextafter(np.float32(0), np.float32(1))
        maximum = np.finfo(np.float32).max
        x = np.array([[least, -0., -least], [maximum, least, -maximum]], np.float32)
        y = x.copy()
        y[1, 2] = 0
        ids = np.array([[0], [0]], np.uint32)
        rows = self.run_native(dict(runtime=x, reference=y, tokens=ids, runners=ids+1))["records"]
        self.assertEqual(rows[0]["margin_units"], 1)
        self.assertEqual(rows[1]["max_error_units"], units(maximum))

    def test_tie_invalid_id_wrong_ranking_and_nonfinite(self):
        for field, row, j, value in (
                ("tokens", 0, 0, 4), ("tokens", 0, 0, 1), ("runners", 1, 0, 3),
                ("runners", 0, 0, 0), ("runtime", 0, 2, 2), ("runtime", 0, 2, np.inf),
                ("runtime", 0, 1, -np.inf), ("reference", 1, 3, np.nan),
                ("reference", 0, 1, 1.75), ("reference", 2, 0, 5)):
            data = self.scores()
            data[field][row, j] = value
            with self.subTest(field=field, value=value):
                err = self.run_native(data, False)
                self.assertIn(f"step {row}", err["message"])
        for field, value in (("tokens", np.zeros((3,), np.uint32)), ("runners", np.zeros((3, 1), np.int32)),
                             ("runtime", np.zeros((49, 4), np.float32)),
                             ("reference", np.zeros((3, 3), np.float32))):
            data = self.scores()
            data[field] = value
            self.run_native(data, False)

    def test_complete_and_early_stopping(self):
        x = np.zeros((2, 152064), np.float32)
        x[0, 7] = x[1, 151645] = 1
        data = dict(runtime=x, reference=x.copy(), tokens=np.array([[7], [151645]], np.uint32),
                    runners=np.zeros((2, 1), np.uint32))
        self.assertTrue(self.run_native(data)["complete"])
        x[0, 151643] = data["reference"][0, 151643] = 2
        data["tokens"][0, 0] = 151643
        self.assertIn("step 0", self.run_native(data, False)["message"])


if __name__ == "__main__":
    unittest.main()
