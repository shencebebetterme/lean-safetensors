"""Public Qwen rows, adverse inputs, and independent kernel rejection of false counts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import qwen_int8_block as block


class Block(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.path = self.work / "input.json"
        self.raw = (block.DOCS / block.ROWS[0].filename).read_bytes()
        self.path.write_bytes(self.raw)

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-S", ROOT / "examples/qwen_int8_block.py",
                            "--input", self.path, "--json", *args], cwd=self.work, capture_output=True,
                           text=True, timeout=180)
        self.assertEqual(p.returncode, code, p.stdout[:600] + p.stderr[:600])
        report = json.loads(p.stdout)
        self.assertIs(report["valid"], code == 0)
        return report

    def test_rows_and_binding(self):
        out = self.work / "first"
        result = self.cli("--output", out)
        self.assertEqual(result, json.loads((out / "block.json").read_bytes()))
        self.assertEqual([result[k] for k in ["values", "peak", "half_peaks", "ideal_differences",
                                              "division64_differences", "reciprocal32_differences"]],
                         [896, 16149, 3, 3, 0, 3])
        self.assertEqual(result["sites"], [[54, 48789, -63, -64, -63, -64],
                                           [388, 16021, 63, 64, 63, 64], [464, 16021, 63, 64, 63, 64]])
        proof = out / "QwenBlock.lean"
        source = proof.read_bytes()
        self.assertEqual(result["input_sha256"], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(result["source_sha256"], hashlib.sha256(source).hexdigest())
        self.assertIn(self.raw.hex().encode(), source)
        self.assertEqual(result["roots"], 9)
        self.cli("--output", out, code=2)
        other = (block.DOCS / block.ROWS[1].filename).read_bytes()
        for raw in (self.raw + b"\n", b"!" + self.raw[1:], other):
            self.path.write_bytes(raw)
            self.assertIn("certificate mismatch", self.cli("--verify-lean", proof, code=1)["detail"])
        self.path.write_bytes(self.raw)
        marker = self.work / "must-not-run"
        proof.write_bytes(source + f'\n#eval IO.FS.writeFile "{marker}" "executed"\n'.encode())
        self.assertIn("certificate mismatch", self.cli("--verify-lean", proof, code=1)["detail"])
        self.assertFalse(marker.exists())

        # Use verification mode for a successful replay of the second row.
        self.path.write_bytes(other)
        row, packed = block.unpack(block.parse(other))
        code, _ = block.sources(row, packed, block.measure(packed))
        proof.write_text("-- block utf8-hex " + other.hex() + "\n" + code, encoding="utf-8")
        second = self.cli("--verify-lean", proof)
        self.assertEqual([second[k] for k in ["values", "peak", "half_peaks", "ideal_differences",
                                              "division64_differences", "reciprocal32_differences"]],
                         [896, 16124, 1, 0, 1, 0])
        self.assertEqual(second["sites"], [[144, 15996, 64, 64, 63, 64]])

    def test_no_substitutions(self):
        for key in block.OCTETS:
            report = json.loads(self.raw)
            s = report[key]
            report[key] = ("f" if s[0] != "f" else "e") + s[1:]
            self.path.write_text(json.dumps(report), encoding="utf-8")
            self.assertIn("block mismatch", self.cli(code=1)["detail"])
        for key, value in (("output", 567.0), ("source_byte", 0), ("stride", 1), ("shape", [896, 4864]),
                           ("bf16_le", "01"), ("onnx_i8", None), ("ideal_differences", 3)):
            self.path.write_text(json.dumps({**json.loads(self.raw), key: value}), encoding="utf-8")
            self.cli(code=2)
        self.path.write_bytes(b'{"output":567,' + self.raw[1:])
        self.assertIn("duplicate", self.cli(code=2)["detail"])

    def test_kernel_rejects_bad_proposals(self):
        # Bypass the pinned-input guard deliberately. Both attacks must
        # fail inside Lean even if the generator or local adapter is wrong.
        row, packed = block.unpack(block.parse(self.raw))
        stats = block.measure(packed)
        actual = packed["onnx_i8"]
        broken = dict(packed, onnx_i8=bytes([actual[0] ^ 1]) + actual[1:])
        for payload, proposal in ((broken, stats), (packed, dict(stats, ideal_differences=0))):
            code, roots = block.sources(row, payload, proposal)
            with self.assertRaisesRegex(RuntimeError, "Tactic `decide` proved that the proposition"):
                block.certify.verify({block.TITLE: code}, roots)


if __name__ == "__main__":
    unittest.main()
