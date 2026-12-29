"""Offline replay of real Qwen reports with adversarial state and certificate substitutions."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import qwen_int8_excerpt as replay


class Replay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.manifest = self.work / "manifest.json"
        self.decode = self.work / "decode.json"
        self.manifest.write_bytes(replay.INVENTORY.read_bytes())
        self.decode.write_bytes(replay.DECODE.read_bytes())

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-S", ROOT / "examples/qwen_int8_excerpt.py",
                            "--inventory", self.manifest, "--decode", self.decode, "--json", *args],
                           cwd=self.work, capture_output=True, text=True, timeout=180)
        self.assertEqual(p.returncode, code, p.stdout[:600] + p.stderr[:600])
        result = json.loads(p.stdout)
        self.assertIs(result["valid"], code == 0)
        return result

    def test_bound_replay(self):
        output = self.work / "evidence"
        report = self.cli("--output", output)
        self.assertEqual(report, json.loads((output / "excerpt.json").read_bytes()))
        proof = output / "PublishedINT8.lean"
        raw = proof.read_bytes()
        self.assertEqual(report["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["roots"], 20)
        self.assertEqual(report["choices"], [785, 1, 2304])
        checked = self.cli("--verify-lean", proof, "--exhaustive")
        self.assertEqual(checked.pop("native_coverage"),
                         dict(ok=True, pairs=134, magnitudes=2148060, signed_words=4296120))
        self.assertEqual(report, checked)
        for path in (self.manifest, self.decode):
            original = path.read_bytes()
            self.assertIn(original.hex().encode(), raw)
            for alternate in (original + b"\n", b"[" + original[1:]):
                with self.subTest(path=path.name):
                    path.write_bytes(alternate)
                    result = self.cli("--verify-lean", proof, code=1)
                    self.assertIn("certificate mismatch", result["detail"])
                    path.write_bytes(original)
        # The fake program would create a marker even if eventually rejected.
        # The verifier only replays locally generated source.
        marker = self.work / "must-not-exist"
        injected = raw + f'\n#eval IO.FS.writeFile "{marker}" "executed"\n'.encode()
        for changed in (raw[:-1], injected, raw.replace(b"theorem changes", b"theorem changed")):
            proof.write_bytes(changed)
            result = self.cli("--verify-lean", proof, code=1)
            self.assertIn("certificate mismatch", result["detail"])
            self.assertFalse(marker.exists())
        self.assertIn("overwrite", self.cli("--output", output, code=2)["detail"])

    def test_coverage_errors(self):
        check = ROOT / ".lake/build/bin/bf16-check"
        for args, code in [([], 2), (["1"], 2), (["1", "-1"], 2), (["256", "0"], 1),
                           (["16015", "990912576"], 1), (["16015", "990912577"] * 2, 1)]:
            with self.subTest(args=args):
                p = subprocess.run([check, "--policies", *args], capture_output=True, timeout=30)
                self.assertEqual(p.returncode, code, p)
                if code == 1:
                    self.assertFalse(json.loads(p.stdout)["ok"])

    def test_rejected_inputs(self):
        original = self.decode.read_bytes()
        for malformed in (original[:-1] + b"$", b'{"modes":{},' + original[1:], b'{"x":NaN}',
                          b" " * (replay.LIMIT + 1), b"\xff"):
            self.decode.write_bytes(malformed)
            self.cli(code=2)
        report = json.loads(original)
        report["modes"]["one_bit"]["changed_bytes"] = 0
        self.decode.write_text(json.dumps(report))
        self.assertIn("edit count", self.cli(code=1)["detail"])

    def test_report_mismatches(self):
        original = (json.loads(self.manifest.read_bytes()), json.loads(self.decode.read_bytes()))
        for path, new in [
            ((0, "source", "revision"), "latest"), ((0, "summary", "projections"), 1),
            ((0, "summary", "reordered_unsafe_pairs"), 1), ((0, "reordered", "gathers"), 0),
            ((0, "focus", "initializer_start"), 0), ((0, "focus", "reordered_start"), 0),
            ((0, "focus", "peak"), [0, 0]), ((0, "matrices", 0, 2), 1),
            ((0, "matrices", 0, 1), True), ((0, "matrices", 0, 7), 1),
            ((0, "matrices", 1, 0), original[0]["matrices"][0][0]),
            ((0, "counterfactuals", "ideal", "bytes"), 0),
            ((1, "vocabulary"), 1), ((1, "both_interventions"), False),
            ((1, "modes", "ideal", "first_scores", 2), -1.0),
            ((1, "modes", "one_bit", "tokens", 0), True),
            ((1, "modes", "export", "tokens", 2), 151643),
            ((1, "modes", "export", "graph_sha256"), "0" * 64),
            ((1, "bridge", "activation_checks"), 0), ((1, "bridge", "up_zero"), "154"),
            ((1, "bridge", "hidden", 2, "layer"), 3), ((1, "bridge", "position_19", "up"), [0, 0]),
        ]:
            pair = deepcopy(original)
            target = pair
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = new
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay.sources(*pair)

    def test_false_activation_claim(self):
        # Still finite binary32 and structurally well formed. Only the kernel
        # can accept the regenerated theorem about the claimed code.
        report = json.loads(self.decode.read_bytes())
        report["bridge"]["down_inputs"][0] = 0.0
        negative = ROOT / "examples/qwen-bad-activation.json"
        self.assertEqual(json.loads(negative.read_bytes()), report)
        self.decode.write_bytes(negative.read_bytes())
        rejected = self.cli(code=1)
        self.assertEqual(rejected["detail"], "lean failed: activation_mismatch (before)")


if __name__ == "__main__":
    unittest.main()
