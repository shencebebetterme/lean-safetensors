"""Offline AWQ integration: Rust-written shards, ONNX Runtime CPU and independent replay."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load, save, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import awq
import awq_capture as cap
import awq_cert as cert
import awq_ort as runtime
import certify


def synthetic_export(folder):
    """Write a real two-shard export. No public checkpoint data is used."""
    n = 3584
    rng = np.random.default_rng(734)
    weights = rng.integers(0, 2**32, (n, n // 8), dtype=np.uint32)
    zeros = rng.integers(0, 2**32, (n // 128, n // 8), dtype=np.uint32)
    scales = np.full((n // 128, n), 2**-10, dtype=np.float16)
    # Unique strongest error at (205, 509), in a negative I32 word.
    zeros[1, 63] = 0x8F012345
    weights[128:256, 63] = zeros[1, 63]
    weights[205, 63] = 0x80F12345
    scales[1, 509] = 1.5
    tensors = {cap.LAYER + ".qweight": weights.view(np.int32),
               cap.LAYER + ".qzeros": zeros.view(np.int32), cap.LAYER + ".scales": scales}
    groups = (tensors, {"bias": np.arange(8, dtype=np.int8)})
    shards, bindings = {}, {}
    total = 0
    for name, items in zip(cap.SHARDS, groups, strict=True):
        path = folder / name
        save_file(items, path)
        bindings.update({key: name for key in items})
        total += sum(t.nbytes for t in items.values())
        with path.open("rb") as f:
            prefix = f.read(8)
            shards[name] = prefix + f.read(int.from_bytes(prefix, "little")), path.stat().st_size
    index = json.dumps({"metadata": {"total_size": total}, "weight_map": bindings}).encode()
    config = json.dumps({"hidden_size": n, "torch_dtype": "float16",
                         "quantization_config": {"quant_method": "awq", "version": "gemm",
                                                 "bits": 4, "group_size": 128, "zero_point": True}}).encode()
    return config, index, shards


def fixture():
    """All 256 byte patterns, both signs of I32, and both normal F16 endpoints."""
    return {"qweight": bytes(range(256)) * 2, "qzeros": bytes.fromhex("1234abf0"),
            "scales": np.array([2**-14, 2**-13, 0.25, 1, 2, 7.5, 10, 65504], "<f2").tobytes()}


def native(folder, data, expected):
    path = folder / "--probe"
    path.write_bytes(data)
    p = subprocess.run([awq.CHECKER, "--", path.name], capture_output=True, cwd=folder,
                       encoding="utf-8", timeout=30)
    if p.returncode != expected or p.stderr.strip():
        raise AssertionError((p.returncode, p.stdout[:400], p.stderr[:400]))
    return json.loads(p.stdout)


class AWQ(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_signed_words_and_serialized_graphs(self):
        data = fixture()
        runs = [runtime.execute(data, naive=v) for v in (False, True)]
        for run, physical_order in zip(runs, ([0, 2, 4, 6, 1, 3, 5, 7], range(8)), strict=True):
            self.assertEqual(run.packed.shape, (8, 1, 64))
            for row in range(128):
                for slot, channel in enumerate(physical_order):
                    raw = data["qweight"][4 * row + slot // 2]
                    raw_zero = data["qzeros"][slot // 2]
                    q, z = ((b >> (4 * (slot % 2))) % 16 for b in (raw, raw_zero))
                    packed = int(run.packed[channel, 0, row // 2])
                    self.assertEqual((packed >> (4 * (row % 2))) % 16, q)
                    self.assertEqual(run.zeros[channel, 0], z)
                    self.assertEqual(run.basis[row, channel], (q - z) * run.scales[channel, 0])
        saved = runtime.observations(data, *runs)
        report = native(self.folder, saved, 0)
        self.assertEqual(report["checked_coefficients"], 1024)
        self.assertEqual(report["naive_mismatches"], int((runs[0].basis != runs[1].basis).sum()))
        self.assertEqual(report["ones_naive_mismatches"], int((runs[0].dense != runs[1].dense).sum()))

    def test_negative_values_and_shapes(self):
        data = fixture()
        for name in data:
            with self.assertRaises(ValueError):
                runtime.execute(dict(data, **{name: data[name][:-1]}), naive=False)
        for value in (0, -1, 2**-24, float("inf"), float("nan")):
            scales = np.full(8, value, dtype="<f2").tobytes()
            with self.assertRaisesRegex(ValueError, "positive normal"):
                runtime.validate(dict(data, scales=scales))
        with self.assertRaises(ValueError):
            runtime.validate(dict(data, scales=b""))
        with self.assertRaises(ValueError):
            runtime.validate(dict(data, scales=bytes(2 * 3592)))

    def test_detect_each_corrupted_field(self):
        raw = fixture()
        saved = runtime.observations(raw, *(runtime.execute(raw, naive=b) for b in (False, True)))
        fields = load(saved)
        self.assertEqual(len(fields), 13)
        for name, a in fields.items():
            changed = a.copy()
            changed.view(np.uint8).flat[0] ^= 1
            with self.subTest(name=name):
                error = native(self.folder, save(dict(fields, **{name: changed})), 1)
                self.assertFalse(error["ok"])
                self.assertTrue(error["message"])
        # Flipping an unused zero-point padding bit has no numerical effect,
        # but must fail the claimed byte-for-byte repacking.
        padding = fields["correct.zeros"].copy()
        padding[0, 0] ^= 128
        for update in ({"correct.zeros": padding}, {"raw.qzeros": fields["raw.qzeros"].reshape(1)},
                       {"naive.B": fields["naive.B"].reshape(8, 64)},
                       {"correct.B": fields["correct.B"].view(np.int8)},
                       {"extra": np.ones(1, np.uint8)}):
            self.assertFalse(native(self.folder, save(dict(fields, **update)), 1)["ok"])
        for malformed in (b"", saved[:-1], saved + b"X", bytes(5_000_001)):
            self.assertFalse(native(self.folder, malformed, 1)["ok"])

    def test_shards_cpu_and_kernel(self):
        config, index, shards = synthetic_export(self.folder)
        report, plans = cap.inspect(index, shards)
        self.assertEqual((report["tensor_count"], report["shard_count"]), (4, 2))
        data = {}
        path = self.folder / cap.SHARDS[0]
        with path.open("rb") as f, safe_open(path, framework="np") as rust:
            for key, plan in plans.items():
                lo, end = plan["file_offsets"]
                f.seek(lo)
                data[key] = f.read(end - lo)
                start, count = plan["start"], plan["count"]
                self.assertEqual(data[key], rust.get_slice(cap.LAYER + "." + key)
                                 [start:start+count].tobytes())

        recording = self.folder / "recording.json"
        recording.write_bytes(cap.encode(config, index, shards, plans, data))
        out = self.folder / "results"
        with (patch.object(cap, "SHA256", cap.digest(recording.read_bytes())),
              patch.object(cap.hub, "open_remote", side_effect=AssertionError("network access")),
              patch.object(cap.hub, "byte_range", side_effect=AssertionError("network access"))):
            result = awq.audit(out, recording=recording)
            with self.assertRaises(FileExistsError):
                awq.audit(out, recording=recording)
        self.assertEqual(result, json.loads((out / "audit.json").read_bytes()))
        self.assertEqual(result["counterexample"]["correct"], -22.5)
        self.assertEqual(result["counterexample"]["naive"], 22.5)
        self.assertEqual(result["group"]["correct_mismatches"], 0)
        self.assertEqual(result["native"]["checked_coefficients"], 458752)
        self.assertGreater(result["declarations"], len(cert.ROOTS))
        self.assertEqual((out / "capture.json").read_bytes(), recording.read_bytes())
        for filename in ("correct.onnx", "naive.onnx"):
            self.assertEqual(cap.digest((out / filename).read_bytes()), result["models"][filename]["sha256"])

        files = {module: (out / (module + ".lean")).read_text(encoding="utf-8")
                 for module in ("Checkpoint", "AwqInputs")}
        src = files["AwqInputs"]
        # A single wrong address must fail even though all numeric outputs match.
        offset = plans["qweight"]["file_offsets"][0] + cert.COL // 2
        moved = src.replace(f"⟨{offset},", f"⟨{offset + 1},", 1)
        self.assertNotEqual(src, moved)
        with self.assertRaisesRegex(RuntimeError, r"lean failed: AwqInputs\.lean:"):
            certify.verify(dict(files, AwqInputs=moved), ["CertifiedAwq.addresses"])
        # The same holds if a graph presents an invalid scale bit pattern.
        changed = src.replace("(eight 981467136 ", "(eight 981467137 ", 1)
        self.assertNotEqual(src, changed)
        with self.assertRaisesRegex(RuntimeError, r"lean failed: AwqInputs\.lean:"):
            certify.verify(dict(files, AwqInputs=changed), ["CertifiedAwq.params_ok"])

    def test_pin_and_network_boundaries(self):
        path = self.folder / "capture.json"
        with patch.object(cap.hub, "open_remote", side_effect=AssertionError("network access")):
            for content in (b"", b"{}", bytes(cap.LIMIT + 1)):
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, "pinned"):
                    cap.load(path)
        name = cap.SHARDS[0]
        size, length = cap.SIZES[name]
        with patch.object(cap.hub, "byte_range", return_value=(bytes(8), size + 1)):
            with self.assertRaisesRegex(ValueError, "size or range"):
                cap._headers()
        with patch.object(cap.hub, "byte_range", return_value=((length+1).to_bytes(8, "little"), size)) as call:
            with self.assertRaisesRegex(ValueError, "header length"):
                cap._headers()
            call.assert_called_once()
        config, index, shards = synthetic_export(self.folder)
        with self.assertRaisesRegex(ValueError, "profile"):
            cap._profile(config.replace(b"gemm", b"gemv"))
        with self.assertRaisesRegex(ValueError, "wrong_shard"):
            changed = json.loads(index)
            changed["weight_map"][cap.LAYER + ".qzeros"] = cap.SHARDS[1]
            cap.inspect(json.dumps(changed).encode(), shards)


if __name__ == "__main__":
    unittest.main()
