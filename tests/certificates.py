"""Build and independently replay actual certificates. No network or tensor runtimes."""
import json
import os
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
        self.special = "模型 🧭\\\n\"#check embedded' \x00\r\t\u2028\u2029\U0010ffff"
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
        self.assertIn(r"\u005c\u000a\u0022\u0023check", src)
        self.assertIn(r"\u0000\u000d\u0009\u2028\u2029", src)
        self.assertIn("🧭", src)
        self.assertIn("Char.ofNat 10", src)
        self.assertIn("CertifiedCheckpoint.total", report["roots"])
        with self.assertRaises(FileExistsError):
            certify.certify(self.out, index=self.index)
        # Each invalid extent, binding, prefix or permutation must produce
        # a source diagnostic from Lean.
        prefix = list((self.index.parent / self.a).read_bytes()[:8])
        for changed in (src.replace(".F4, [2]", ".F4, [4]", 1),
                        src.replace('("a", "second.safetensors")', '("a", "first.safetensors")'),
                        src.replace(f"items1, {prefix}", f"items1, {[0] * 8}"),
                        src.replace("def byFile : List Nat := [", "def byFile : List Nat := [0, ")):
            self.assertNotEqual(src, changed)
            with self.assertRaisesRegex(RuntimeError, r"lean failed: Checkpoint\.lean:\d+:\d+: error:"):
                certify.verify({"Checkpoint": changed}, report["roots"])

    def test_name_literals(self):
        # Preserve distinct spellings and treat every possible delimiter as data.
        names = ["模型.weight", "模型.\uff57eight", "模型.we\u0456ght", "模型.é", "模型.e\u0301",
                 "\\u0022", '"', '#check "name"\n', "模型.\u202eweight", "𠀀🧭"]
        literals = [certify.string(n) for n in names]
        self.assertEqual([json.loads(s) for s in literals], names)
        self.assertEqual(len(set(literals)), len(names))
        for literal in literals:
            self.assertEqual(literal.count('"'), 2)
            self.assertNotIn("#", literal)
            self.assertNotIn("\n", literal)
        for bad in ("\ud800", "\udfff"):
            with self.assertRaises(ValueError):
                certify.string(bad)
        # Check the spellings, including confusables and canonical equivalents,
        # as real distinct weights in Lean and in the independent replay.
        weights = {name: self.a if i % 2 == 0 else self.b for i, name in enumerate(names)}
        for filename in (self.a, self.b):
            group = [name for name in names if weights[name] == filename]
            items = {name: tensor(offsets=[i, i+1]) for i, name in enumerate(group)}
            (self.index.parent / filename).write_bytes(frame(items, bytes(len(items))))
        self.index.write_text(json.dumps({"weight_map": weights}, ensure_ascii=False), encoding="utf-8")
        report = certify.certify(self.out, index=self.index)
        self.assertEqual(report["tensor_count"], len(names))

    def test_index_symlink_uses_directory_of_link(self):
        # An index can be shared by several releases. Check exactly the files
        # a loader would find beside the path supplied on the command line.
        root = self.index.parent
        release = root / "发布 release"
        release.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(release)
        link = Path("--list")  # The option terminator keeps this as a filename.
        link.symlink_to(Path("..") / self.index.name)
        a, b = release / self.a, release / self.b
        valid = (root / self.a).read_bytes()
        a.write_bytes(valid[:-1])
        b.write_bytes((root / self.b).read_bytes())
        self.assertEqual(certify.hub.run_check(link, ["--index"], None, True)["code"], "truncated")
        with self.assertRaisesRegex(ValueError, "truncated"):
            certify.certify(self.out, index=link)
        a.unlink()
        a.symlink_to(root / self.a)
        with self.assertRaisesRegex(ValueError, "symlink_shard"):
            certify.certify(self.out, index=link)
        self.assertFalse(self.out.exists())
        # Only the release directory now has the complete shard set.
        a.unlink()
        a.write_bytes(valid)
        (root / self.a).unlink()
        report = certify.certify(self.out, index=link)
        self.assertEqual(report["data_bytes"], 3)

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
