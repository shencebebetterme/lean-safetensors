"""Compare actual serialized MatMulNBits buffers to local synthetic checkpoint ranges."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import onnx
from safetensors.numpy import save_file

from qwen_layer import tiny
import awq_export as export
import qwen_data as data
import qwen_ort as runtime

SCRIPT = Path(__file__).resolve().parents[1] / "examples/awq_matrix.py"


class MatrixExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.layer = tiny()
        self.name = "模型.0." + data.QUERY
        self.file = self.folder / "--projection.safetensors"
        self.index = self.folder / "index.json"
        self.model = self.folder / "layer.onnx"
        self.witness = self.folder / "matrix.safetensors"
        self.tensors = {key.split(".")[-1]: value for key, value in self.layer.tensors.items()
                        if key.startswith(data.QUERY + ".") and not key.endswith(".bias")}
        save_file(self.tensors, self.file)
        entries = {}
        for key, values in self.tensors.items():
            name = f"{self.name}.{key}"
            entries[name] = f"source-{key}.safetensors"
            save_file({name: values}, self.folder / entries[name])
        self.index.write_text(json.dumps({"weight_map": entries}), encoding="utf-8")
        self.raw = runtime.graph(self.layer.tensors, self.layer.config, 4)
        self.model.write_bytes(self.raw)

    def cli(self, *args, code=0):
        result = subprocess.run([sys.executable, SCRIPT, "--candidate", self.model, *args],
                                cwd=self.folder, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, code, (result.stderr, result.stdout))
        return json.loads(result.stdout)

    def test_sharded_and_unsharded(self):
        raw, spans = export.select(self.index, True, self.name, None)
        self.assertEqual(raw, {k: v.tobytes() for k, v in self.tensors.items()})
        self.assertEqual(len(set(v["file"] for v in spans.values())), 3)
        select = ["--node-output", "q_linear"]
        result = self.cli("--index", self.index, "--layer", self.name, *select, "--witness", self.witness)
        self.assertEqual(result["ranges"], spans)
        self.assertEqual(result["native"]["checked_coefficients"], 65536)
        check = subprocess.run([runtime.CHECKER, "--matrix", self.witness],
                               capture_output=True, check=True, timeout=30)
        self.assertEqual(json.loads(check.stdout), result["native"])
        local = self.cli("--file", self.file, *select)
        self.assertEqual(local["source_sha256"], result["source_sha256"])
        error = self.cli("--file", self.file, *select, "--witness", self.witness, code=1)
        self.assertIn("overwrite", error["message"])

    def test_wrong_binding_and_negative_control(self):
        for extra in ([], ["--node-output", "k_linear"], ["--node-output", "o"],
                      ["--node-output", "q"], ["--node-output", "absent"]):
            self.assertFalse(self.cli("--file", self.file, *extra, code=1)["ok"])
        self.model.write_bytes(runtime.wrong_query(self.raw, self.layer.tensors))
        err = self.cli("--file", self.file, "--node-output", "q_linear",
                       "--witness", self.witness, code=1)
        self.assertIn("B mismatch", err["message"])
        self.assertFalse(self.witness.exists())

    def test_node_ambiguity_and_inline_buffers(self):
        for fault in ("duplicate", "external", "override", "alias", "opset", "producer"):
            model = onnx.load_from_string(self.raw)
            graph = model.graph
            op = next(v for v in graph.node if "q_linear" in v.output)
            buf = next(t for t in graph.initializer if t.name == op.input[1])
            if fault == "duplicate":
                graph.node.append(op)
            elif fault == "external":
                buf.external_data.add(key="location", value="not-read.bin")
                buf.data_location = onnx.TensorProto.EXTERNAL
            elif fault == "override":
                graph.input.add(name=buf.name)
            elif fault == "alias":
                op.input[2] = buf.name
            elif fault == "opset":
                model.opset_import[-1].version = 2
            elif fault == "producer":
                graph.node[0].output[0] = buf.name
            self.model.write_bytes(model.SerializeToString())
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                export.candidate(self.model, 256, 256, node_output="q_linear")

    def test_dimensions_and_limits(self):
        for k, packs in ((0, 1), (128, 1), (257, 1), (384, 1), (256, 2369),
                         (19200, 1), (18944, 2368)):
            with self.subTest(k=k, packs=packs), self.assertRaises(ValueError):
                export.profile(k, packs, whole=True)
        for k, n in ((3584, 3584), (3584, 512), (3584, 18944), (18944, 3584)):
            profile = export.profile(k, n // 8, whole=True)
            self.assertEqual(profile["qweight"][-1], k * n // 2)
        save_file({**self.tensors, "qzeros": self.tensors["qzeros"].reshape(1, -1)}, self.file)
        with self.assertRaisesRegex(ValueError, "qzeros"):
            export.select(self.file, False, "", None)


if __name__ == "__main__":
    unittest.main()
