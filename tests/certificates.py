"""Build and independently replay actual certificates. No network or tensor runtimes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from cli import frame, tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import certify


class Certificates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.index = root / "model.safetensors.index.json"
        self.out = root / "checked"
        self.a = "first.safetensors"
        self.b = "second.safetensors"
        # Deliberately different manifest, file, header and lexical orders.
        self.special = "模型 🧭\\\n\"#check embedded' "
        (root / self.a).write_bytes(frame({
            "z": tensor("U8", [1], [1, 2]),
            self.special: tensor("F4", [2], [0, 1]),
            "zero": tensor("BF16", [0, 5], [1, 1]),
        }, b"AB"))
        (root / self.b).write_bytes(frame({"a": tensor("U8", [], [0, 1])}, b"C"))
        self.manifest = {"weight_map": {self.special: self.a, "a": self.b,
                                        "z": self.a, "zero": self.a},
                         "metadata": {"total_size": 3}}
        self.index.write_text(json.dumps(self.manifest))

    def test_replay(self):
        report = certify.certify(self.out, index=self.index)
        self.assertEqual(report["data_bytes"], 3)
        self.assertEqual(report["shard_count"], 2)
        self.assertEqual(report["tensor_count"], 4)
        self.assertEqual(json.loads((self.out / "audit.json").read_text()), report)
        src = (self.out / "Checkpoint.lean").read_text()
        self.assertNotIn("#check embedded", src)
        self.assertIn("Char.ofNat 10", src)
        self.assertIn("CertifiedCheckpoint.total", report["roots"])
        with self.assertRaises(FileExistsError):
            certify.certify(self.out, index=self.index)
        # Keep file names and shapes valid but break the byte ownership and
        # then the permutation of bindings. Both changes must fail in Lean.
        for changed in (src.replace(".F4, [2]", ".F4, [4]", 1),
                        src.replace('("a", "second.safetensors")', '("a", "first.safetensors")'),
                        src.replace("def byFile : List Nat := [", "def byFile : List Nat := [0, ")):
            self.assertNotEqual(src, changed)
            with self.assertRaisesRegex(RuntimeError, "lean failed"):
                certify.verify({"Checkpoint": changed}, report["roots"])

    def test_omitted_total(self):
        del self.manifest["metadata"]
        self.index.write_text(json.dumps(self.manifest))
        report = certify.certify(self.out, index=self.index)
        self.assertIsNone(report["declared_size"])
        self.assertNotIn("CertifiedCheckpoint.total", report["roots"])

    def test_rejected_before_writing(self):
        self.manifest["metadata"]["total_size"] = 5
        self.index.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "total_size"):
            certify.certify(self.out, index=self.index)
        with self.assertRaisesRegex(ValueError, "pinned"):
            certify.certify(self.out, capture=self.index)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
