"""Local exporter checks. All fixtures are synthetic and deterministic."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import awq_group as group
import awq_ort as runtime


class GroupExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.layer = "层.0.q_proj"
        self.file = self.folder / "--file"
        self.index = self.folder / "model.index.json"
        self.out = self.folder / "reference"
        self.data = {"qweight": bytes(range(255, -1, -1)) * 2,
                     "qzeros": bytes.fromhex("56789abc"),
                     "scales": np.arange(1, 9, dtype="<f2").tobytes()}
        self.arrays = {}
        for key, (dtype, shape) in {
                "qweight": ("<i4", (128, 1)), "qzeros": ("<i4", (1, 1)),
                "scales": ("<f2", (1, 8))}.items():
            array = np.frombuffer(self.data[key], dtype).reshape(shape)
            self.arrays[key] = np.vstack((np.ones_like(array), array))
        save_file(self.arrays, self.file)
        bindings = {}
        for key, value in self.arrays.items():
            name = self.layer + "." + key
            bindings[name] = f"model-{key}.safetensors"
            save_file({name: value}, self.folder / bindings[name])
        self.index.write_text(json.dumps({"weight_map": bindings}))

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, group.__file__, *args], cwd=self.folder,
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, code, (result.stderr, result.stdout))
        return json.loads(result.stdout)

    def test_local_and_sharded(self):
        for path, indexed, layer in ((self.file, False, ""), (self.index, True, self.layer)):
            data, plans = group.local(path, indexed, layer, 1)
            self.assertEqual(data, self.data)
            self.assertEqual(len(set(p["file"] for p in plans.values())), 3 if indexed else 1)
        result = self.cli("--file", self.file, "--group", "1", "--output", self.out)
        self.assertTrue(result["ok"])
        self.assertEqual(result["native"]["checked_coefficients"], 1024)
        self.assertTrue((self.out / "observations.safetensors").exists())
        check = ["--index", self.index, "--layer", self.layer, "--group", "1", "--candidate"]
        passed = self.cli(*check, self.out / "correct.onnx")
        self.assertTrue(passed["candidate"]["initializers_match"])
        error = self.cli(*check, self.out / "naive.onnx", "--output", "failed", code=1)
        self.assertTrue(error["candidate"]["matches_naive"])
        self.assertEqual(error["candidate"]["first_difference"]["initializer"], "B")
        self.assertFalse((self.folder / "failed").exists())
        # A valid shape cannot stand in for evidence of a specific group.
        wrong = self.cli("--file", self.file, "--group", "0", "--candidate", self.out / "correct.onnx", code=1)
        self.assertFalse(wrong["candidate"]["initializers_match"])

    def test_bad_requests(self):
        for value in (2, 2**64):
            with self.assertRaises(ValueError):
                group.local(self.file, False, "", value)
        for update in ({"qweight": self.arrays["qweight"][:129]},
                       {"qzeros": self.arrays["qzeros"].view("<u4")},
                       {"scales": self.arrays["scales"].reshape(2, 4, 2)}):
            save_file(dict(self.arrays, **update), self.file)
            with self.assertRaises(ValueError):
                group.local(self.file, False, "", 0)
        link = self.folder / "model-qweight.safetensors"
        link.unlink()
        link.symlink_to(self.file)
        with self.assertRaisesRegex(ValueError, "symlink_shard"):
            group.local(self.index, True, self.layer, 0)

    def test_buffer_comparisons(self):
        good, bad = (runtime.execute(self.data, naive=flag) for flag in (False, True))
        path = self.folder / "candidate.onnx"
        for key, index, mask, col in (("B", 447, 16, 6), ("scales", 9, 1, 2), ("zeros", 7, 128, 7)):
            graph = onnx.load_from_string(good.model)
            tensor = next(t for t in graph.graph.initializer if t.name == key)
            raw = bytearray(tensor.raw_data)
            raw[index] ^= mask
            tensor.raw_data = bytes(raw)
            path.write_bytes(graph.SerializeToString())
            detail = group.compare(path, good, bad, 1)["first_difference"]
            self.assertEqual((detail["initializer"], detail["output"]), (key, col))
            if key == "B":
                self.assertEqual(detail["input"], 255)

    def test_no_external_loading(self):
        raw = runtime.model_bytes(self.data, 8, naive=False)
        path = self.folder / "candidate.onnx"
        for fault in ("shape", "external", "attrs", "kind", "duplicate", "node", "ambiguous"):
            graph = onnx.load_from_string(raw)
            t = graph.graph.initializer[0]
            if fault == "shape":
                t.dims[0] += 1
            elif fault == "external":
                t.data_location = onnx.TensorProto.EXTERNAL
                t.external_data.add(key="location", value="out-of-scope.bin")
            elif fault == "attrs":
                graph.graph.node[0].attribute[0].i = 42
            elif fault == "kind":
                t.data_type = onnx.TensorProto.INT8
            elif fault == "duplicate":
                graph.graph.initializer.append(t)
            elif fault == "node":
                graph.graph.node[0].op_type = "MatMul"
            elif fault == "ambiguous":
                t.int32_data.append(1)
            path.write_bytes(graph.SerializeToString())
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                group.buffers(path, 8)
        path.write_bytes(bytes(group.MAX_GRAPH + 1))
        with self.assertRaisesRegex(ValueError, "limit"):
            group.buffers(path, 8)


if __name__ == "__main__":
    unittest.main()
