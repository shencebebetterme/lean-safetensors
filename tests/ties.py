"""Standard-library tests of byte binding, kernel refusals and measured aliasing."""
import hashlib
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ties

BASE, HEAD = ties.BASE, ties.HEAD
CASES = ROOT / "examples" / "ties"
# error, loss, slots, offsets, differing named gradients and physical updates
PROBES = {
    "tied": (None, "74", [1, 1], [0, 0], 0, 0),
    "view": (None, "18", [2, 2], [2, 2], 0, 0),
    "split": ("parameter_identity", "74", [1, 2], [0, 0], 14, 8),
    "shifted": ("view_offset", "18", [2, 2], [2, 4], 0, 6),
    "silent": ("view_offset", "-383", [2, 2], [2, 4], 0, 0),
}


def path(name):
    return CASES / f"{name}.json"


def expectation(name):
    error, loss, slots, offsets, gradients, changed = PROBES[name]
    return dict(accepted=error is None, observed=True, error=error, cells=8,
                head_cells=8 if name in ("tied", "split") else 4,
                losses=[loss, loss], parameters=slots, offsets=offsets, initial_differences=0,
                gradient_differences=gradients, update_differences=changed,
                counter_differences=8 if name == "split" else 4 if error else 0)


class Ties(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.raw = path("tied").read_bytes()

    def cli(self, file, *args, code=0):
        p = subprocess.run([sys.executable, "-S", ROOT / "scripts/ties.py", file, *args],
                           cwd=self.work, capture_output=True, text=True, timeout=150)
        self.assertEqual(p.returncode, code, p.stdout[:600] + p.stderr[:600])
        self.assertFalse(p.stdout if code == 2 else p.stderr)
        return json.loads(p.stderr if code == 2 else p.stdout)

    def mismatch(self, file, proof):
        before = proof.read_bytes()
        result = self.cli(file, "--verify", proof, code=2)
        self.assertIn("certificate mismatch", result["error"])
        self.assertEqual(proof.read_bytes(), before)

    def test_measured(self):
        proofs = {}
        for name in PROBES:
            expected = expectation(name)
            status = int(not expected["accepted"])
            proof = proofs[name] = self.work / f"{name}.lean"
            self.assertEqual(self.cli(path(name), "--write", proof, code=status), expected)
            self.assertEqual(self.cli(path(name), "--verify", proof, code=status), expected)
            text = proof.read_text()
            self.assertIn("theorem result" if not status else "theorem incompatible", text)
            self.assertEqual("theorem diverges" in text, bool(expected["update_differences"]))
            self.assertEqual("theorem delta" in text, name == "split")
            if status:
                self.assertIn("theorem distinguished", text)
        self.assertEqual(self.cli(path("split"), code=1), expectation("split"))
        for name, other in permutations(PROBES, 2):
            self.mismatch(path(name), proofs[other])
        for name, code in (("tied", 0), ("split", 1)):
            proof = proofs[name]
            moved = self.work / f"{name} moved.json"
            raw = path(name).read_bytes()
            moved.write_bytes(raw)
            self.assertEqual(self.cli(moved, "--verify", proof, code=code), expectation(name))
            moved.write_bytes(raw + b"\n")
            changed = self.work / f"{name}-new.lean"
            self.assertEqual(self.cli(moved, "--write", changed, code=code), expectation(name))
            self.assertNotEqual(changed.read_bytes(), proof.read_bytes())
            self.mismatch(moved, proof)
            self.mismatch(path(name), changed)
            self.cli(path(name), "--write", proof, code=2)
            tampered = self.work / "Other.lean"
            marker = self.work / "ran"
            for bad in (proof.read_bytes()[:-1],
                        proof.read_bytes() + f'\n#eval IO.FS.writeFile "{marker}" "bad"\n'.encode()):
                tampered.write_bytes(bad)
                self.mismatch(path(name), tampered)
                self.assertFalse(marker.exists())

    def test_whole_checkpoint(self):
        """Both controls reuse the exact good file for the corresponding case."""
        for good, bad in (("tied", "split"), ("view", "shifted")):
            a, b = (ties.parse(path(name).read_bytes()) for name in (good, bad))
            for field in ("checkpoint", "source", "probe"):
                self.assertEqual(a[field], b[field])
            checkpoint = self.work / f"{good}.safetensors"
            checkpoint.write_bytes(bytes.fromhex(a["checkpoint"]))
            p = subprocess.run([ROOT / ".lake/build/bin/safetensors-check", "--json", "--list",
                                checkpoint], capture_output=True, text=True, check=True)
            self.assertIn(BASE, p.stdout)
            self.assertNotIn(HEAD, p.stdout)

    def test_malformed(self):
        invalid = [b"{", b"\xff", b'{"schema":0,' + self.raw[1:], b" " * 65537,
                   self.raw.replace(b'"slot": 0', b'"slot": 0.0'),
                   self.raw.replace(b'"slot": 0', b'"slot": NaN')]
        for key, value in (("storage", True), ("slot", -1), ("offset", 2**32),
                           ("stride", [1]), ("grad", [0] * 65), ("shape", [9, 9]),
                           ("before", [False]), ("capacity", "0\n#eval 0"), ("unknown", 1)):
            data = json.loads(self.raw)
            data["loaded"][BASE][key] = value
            invalid.append(json.dumps(data).encode())
        for key, value in (("checkpoint", "AA"), ("strict", 1), ("unexpected", ["extra"]),
                           ("missing", [HEAD]), ("versions", {}), ("optimizer", {})):
            data = json.loads(self.raw)
            data[key] = value
            invalid.append(json.dumps(data).encode())
        target, proof = self.work / "bad.json", self.work / "bad.lean"
        for raw in invalid:
            with self.assertRaises((ValueError, UnicodeDecodeError)):
                ties.parse(raw)
        target.write_bytes(invalid[2])
        self.cli(target, "--write", proof, code=2)
        self.assertFalse(proof.exists())

    def test_semantic_edits(self):
        """Replay the entire set once with the kernel, including the inexact first write."""
        controls = []
        for field, value, error in (
                ("storage", 3, "storage_layout"), ("stride", [1, 1], "storage_layout"),
                ("capacity", 1024, "storage_layout"), ("offset", 1, "view_geometry"),
                ("parameter", 7, "optimizer_slots"), ("slot", 2, "optimizer_slots"),
                ("grad", [0] * 8, "gradient"), ("grad", [0x7f800000] * 8, "nonfinite"),
                ("before", [0] * 8, "load_words"), ("after", [0] * 8, "sgd_update"),
                ("before", [1], "extent")):
            data = json.loads(self.raw)
            data["loaded"][HEAD][field] = value
            controls.append((data, "loaded_" + error))
        # A single Parameter cannot have two bit patterns in one gradient buffer.
        data = json.loads(self.raw)
        self.assertEqual(data["loaded"][HEAD]["grad"][4], 0)
        data["loaded"][HEAD]["grad"][4] = 0x80000000
        controls.append((data, "loaded_gradient"))
        data = json.loads(self.raw)
        data["source"]["loss"] = 0
        controls.append((data, "source_loss"))
        data = json.loads(self.raw)
        data["probe"]["tokens"][0] = 4
        controls.append((data, "probe_shape"))
        for i in (0, 20, -1):
            data = json.loads(self.raw)
            file = bytearray.fromhex(data["checkpoint"])
            file[i] ^= 1
            data["checkpoint"] = file.hex()
            controls.append((data, "checkpoint_bytes"))
        # The total gradient for cell 4 vanishes, so this subnormal leaves the
        # exact scalar loss unchanged. 127/128 of one unit cannot be represented.
        data = json.loads(self.raw)
        for name in (BASE, HEAD):
            data["source"][name]["before"][4] = 1
        data["checkpoint"] = ties.frame([4, 2], data["source"][BASE]["before"])
        controls.append((data, "source_inexact_sgd"))
        snippets = ["import SafeTensors.Ties"]
        for i, (record, error) in enumerate(controls):
            raw = json.dumps(record).encode()
            result = ties.report(ties.parse(raw))
            self.assertEqual(result, dict(observed=False, accepted=False, error=error))
            source = ties.certificate(record, result, hashlib.sha256(raw).hexdigest())
            snippets.append(source.decode().split("\n", 1)[1].replace("TiedReplay", f"Control{i}"))
        ties.kernel("\n".join(snippets).encode())

    def test_renumbering_and_false_claim(self):
        record = json.loads(self.raw)
        for name in (BASE, HEAD):
            record["loaded"][name].update(parameter=87, storage=42)
        moved = self.work / "renumbered.json"
        moved.write_text(json.dumps(record))
        self.assertEqual(self.cli(moved), expectation("tied"))
        # Try to get the trusted issuer to assert acceptance on the real refusal.
        raw = path("split").read_bytes()
        wrong = ties.certificate(ties.parse(raw), expectation("tied"), hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError, "kernel check failed"):
            ties.kernel(wrong)


if __name__ == "__main__":
    unittest.main()
