"""Black-box tests for local sharded checkpoints."""

import json
from pathlib import Path
import tempfile
import unittest

from cli import frame, invoke, tensor


class Index(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "model.safetensors.index.json"
        self.a = "model-00001-of-00002.safetensors"
        self.b = "model-00002-of-00002.safetensors"
        self.first = self.root / self.a
        self.second = self.root / self.b
        self.first.write_bytes(frame({"x": tensor()}, b"A"))
        self.second.write_bytes(frame({"y": tensor("F16", [], [0, 2])}, b"BC"))
        self.entries = {"y": self.b, "x": self.a}

    def check(self, idx, code=None, *args):
        data = idx if isinstance(idx, bytes) else json.dumps(idx, indent=2).encode() + b"\n"
        self.path.write_bytes(data)
        run = invoke("--index", "--json", *args, self.path, status=int(code is not None))
        self.assertEqual(run.stderr, "")
        row = json.loads(run.stdout)
        self.assertEqual(row["source"], "index")
        self.assertEqual(row["schema"], "lean-safetensors/index-v1")
        self.assertEqual(row["path"], str(self.path))
        self.assertEqual(row["ok"], code is None)
        self.assertEqual(row.get("code"), code)
        return row

    def test_complete(self):
        (self.root / "unrelated.safetensors").write_bytes(b"ignore me")
        idx = {"metadata": {"total_size": 3, "total_parameters": 2, "format": "pt"},
               "weight_map": self.entries}
        row = self.check(idx, None, "--list")
        self.assertEqual(row["data_bytes"], row["declared_size"])
        self.assertEqual(row["data_bytes"], 3)
        self.assertEqual(row["shard_count"], 2)
        self.assertEqual(row["tensor_count"], 2)
        self.assertEqual(row["index_bytes"], self.path.stat().st_size)
        self.assertEqual(row["requested_bytes"],
                         sum(p.stat().st_size for p in (self.path, self.first, self.second)) - 3)
        self.assertEqual([t["shard"] for t in row["tensors"]], [self.a, self.b])
        for t in row["tensors"]:
            lo, hi = t["file_offsets"]
            self.assertEqual((self.root / t["shard"]).read_bytes()[lo:hi],
                             {"x": b"A", "y": b"BC"}[t["name"]])
        one = self.check({"weight_map": self.entries}, None, "--tensor", "y")
        self.assertIsNone(one["declared_size"])
        self.assertEqual(one["tensors"], row["tensors"][1:])
        self.check(idx, "missing_tensor", "--tensor", "z")
        self.assertIn("shards=2", invoke("--index", self.path).stdout)
        invoke("--remote-size", "5", "--index", self.path, status=2)

    def test_empty(self):
        self.check({"weight_map": {}}, "empty_index")
        self.first.write_bytes(frame({"zero": tensor("F32", [0], [0, 0])}))
        idx = {"metadata": {"total_size": 0}, "weight_map": {"zero": self.a}}
        row = self.check(idx, None, "--list")
        self.assertIsNone(row["tensors"][0]["http_range"])

    def test_schema(self):
        for index in [
            b"{}", b"[]", b"{", b'{"weight_map":[]}', b'{"weight_map":{"x":2}}',
            b'{"weight_map":{},"weight_map":{}}', b'{"metadata":{},"metadata":{}}',
            b'{"weight_map":{},"metadata":{"total_size":1,"total_size":2}}',
            b'{"weight_map":{},"metadata":{"total_size":-1}}',
            b'{"weight_map":{},"metadata":{"total_size":"1"}}', b'{"weight_map":{},"extra":1}',
            b'\xff',
        ]:
            self.check(index, "index_json")
        self.check(br'{"weight_map":{"x":"a.safetensors","\u0078":"b.safetensors"}}',
                   "duplicate_key")

    def test_flat_paths(self):
        for name in ("", "..", "../parent.safetensors", "dir/nested.safetensors",
                     "/tmp/abs.safetensors", r"C:\win.safetensors", "C:win.safetensors",
                     "file.pt", ".safetensors", "nul\x00foo.safetensors", "x\ny.safetensors"):
            self.check({"weight_map": {"x": name}}, "invalid_filename")
        self.second.unlink()
        self.check({"weight_map": self.entries}, "missing_shard")
        self.second.symlink_to(self.first)
        self.check({"weight_map": self.entries}, "symlink_shard")
        self.second.unlink()
        self.second.mkdir()
        self.check({"weight_map": self.entries}, "not_regular")

    def test_inventory_errors(self):
        self.check({"weight_map": self.entries, "metadata": {"total_size": 4}}, "total_size")
        wrong = self.check({"weight_map": {"x": self.b, "y": self.a}}, "wrong_shard")
        self.assertEqual((wrong["tensor"], wrong["expected"], wrong["actual"]),
                         ("x", self.b, self.a))
        self.check({"weight_map": {**self.entries, "z": self.a}}, "missing_weight")
        self.first.write_bytes(frame({"x": tensor(), "extra": tensor(offsets=[1, 2])}, b"AD"))
        self.check({"weight_map": self.entries}, "unexpected_weight")
        self.first.write_bytes(frame({"x": tensor(), "y": tensor(offsets=[1, 2])}, b"AD"))
        self.check({"weight_map": self.entries}, "duplicate_tensor")
        self.first.write_bytes(frame({"x": tensor()}))
        row = self.check({"weight_map": self.entries}, "truncated", "--tensor", "y")
        self.assertEqual(row["shard"], self.a)

    def test_many_weights(self):
        total = 12000
        filenames = [f"model_{i}.safetensors" for i in range(4)]
        entries = {}
        for i, file in enumerate(filenames):
            table = {}
            for off, k in enumerate(range(i, total, len(filenames))):
                key = f"layer.{k}.weight"
                table[key] = tensor(offsets=[off, off+1])
                entries[key] = file
            (self.root / file).write_bytes(frame(table, bytes(len(table))))
        row = self.check({"weight_map": entries}, None, "--tensor", "layer.9999.weight")
        self.assertEqual(row["tensor_count"], total)
        self.assertEqual(row["tensors"][0]["shard"], filenames[3])


if __name__ == "__main__":
    unittest.main()
