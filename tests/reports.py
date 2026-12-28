"""Check the public scalar evidence and plot for consistency without fetching weights."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import awq_capture as cap
import qwen_data as data


class Reports(unittest.TestCase):
    def setUp(self):
        self.file = ROOT / "docs/qwen-layer.json"
        self.run = json.loads(self.file.read_bytes())

    def test_release_and_coverage(self):
        r = self.run
        self.assertEqual((r["model"], r["revision"]), (cap.MODEL, cap.REVISION))
        self.assertEqual(r["capture_sha256"], {k: v[1] for k, v in data.PIN.items()})
        self.assertEqual(r["payload_bytes"], sum(data.PIN[k][0] for k in (*data.SPANS, "embedding.bin")))
        self.assertEqual(r["requested_bytes"], r["metadata_bytes"] + r["tokenizer_bytes"] + r["payload_bytes"])
        self.assertEqual((r["text"], r["token_ids"]), (data.TEXT, data.IDS))
        self.assertEqual(set(r["projections"]), set(data.PROJECTIONS))
        total = 0
        for name, p in r["projections"].items():
            k, n = p["shape"]
            self.assertTrue(p["ok"], name)
            self.assertEqual(p["groups"] * 128, k)
            self.assertEqual(p["checked_coefficients"], k * n)
            total += k * n
        self.assertEqual(total, r["checked_coefficients"])
        self.assertEqual(r["changed_initializers"], [data.QUERY + k for k in (".B", ".zeros")])
        self.assertTrue(r["negative_control_rejected"])

    def test_numerical_consistency(self):
        q = self.run["query"]
        self.assertEqual(q["terms"], 3584)
        self.assertGreater(q["correct"], 20)
        self.assertLess(q["naive"], -19)
        reference = json.loads((ROOT / "docs/qwen-transformers.json").read_bytes())
        for mode in ("correct", "naive"):
            error = abs(q[mode] - q[f"exact_{mode}_rounded_to_f64"])
            self.assertAlmostEqual(q[mode + "_abs_error"], error, delta=5e-15)
            self.assertLess(error, 1e-4)
            for compare, count in ((self.run["numpy_reference"], 10), (reference, 8)):
                self.assertEqual(len(compare[mode]), count)
                for field in compare[mode].values():
                    self.assertTrue(0 <= field["relative_l2"] <= 2e-4)
                    self.assertTrue(0 <= field["max_abs"] <= 1e-3)
            a = self.run["attention"]
            self.assertEqual(a[mode], a[mode + "_row"][a["key"]])
        h = self.run["hidden"]
        self.assertEqual(h["different_values"], sum(h["different_per_token"]))

    def test_prefix_runs(self):
        sweep = json.loads((ROOT / "docs/qwen-prefixes.json").read_bytes())
        for field in ("model", "revision", "token_ids"):
            self.assertEqual(sweep[field], self.run[field])
        self.assertEqual(sweep["output"], self.run["query"]["output"])
        self.assertEqual([case["length"] for case in sweep["prefixes"]], [1, 2, 3, 4])
        for case in sweep["prefixes"]:
            n = case["length"]
            self.assertEqual(case["query_changes"], [2688] * n)
            self.assertEqual(case["hidden_changes"], [0] + [3584] * (n - 1))
        q = self.run["query"]
        self.assertEqual(sweep["prefixes"][-1]["query_at_first_token"], [q["correct"], q["naive"]])

    def test_chart(self):
        expected = (ROOT / "docs/qwen-layer.svg").read_bytes()
        ElementTree.fromstring(expected)
        regenerated = subprocess.check_output([sys.executable, ROOT / "scripts/awq_chart.py", self.file],
                                               timeout=30)
        self.assertEqual(regenerated, expected)


if __name__ == "__main__":
    unittest.main()
