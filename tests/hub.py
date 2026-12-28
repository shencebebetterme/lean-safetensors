"""Offline tests of range handling and the shipped checkpoint example."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import hub

URL = hub.url_for(*hub.MODELS["minilm"], "model.safetensors")


class Response(io.BytesIO):
    def __init__(self, data, status=206, content_range="bytes 0-7/200", **headers):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": content_range, **headers}


class Ranges(unittest.TestCase):
    def test_range(self):
        def opener(req, timeout):
            self.assertEqual(req.get_header("Range"), "bytes=0-7")
            self.assertEqual(req.get_header("Accept-encoding"), "identity")
            return Response(b"01234567")
        self.assertEqual(hub.byte_range(URL, 0, 7, opener), (b"01234567", 200))

    def test_retry(self):
        failed = hub.urllib.error.URLError("temporary loss of connectivity")
        with patch.object(hub.time, "sleep") as pause, patch.object(
                hub.urllib.request, "urlopen", side_effect=[failed, Response(b"01234567")]) as fetch:
            self.assertEqual(hub.byte_range(URL, 0, 7), (b"01234567", 200))
            self.assertEqual(fetch.call_count, 2)
            pause.assert_called_once_with(1)
        with patch.object(hub.time, "sleep"), patch.object(
                hub.urllib.request, "urlopen", side_effect=failed) as fetch:
            with self.assertRaises(hub.urllib.error.URLError):
                hub.byte_range(URL, 0, 7)
            self.assertEqual(fetch.call_count, 3)
        for bad in (Response(b"01234567", 200), Response(b"123")):
            with patch.object(hub.urllib.request, "urlopen", return_value=bad) as fetch:
                with self.assertRaises(ValueError):
                    hub.byte_range(URL, 0, 7)
                self.assertEqual(fetch.call_count, 1)

    def test_bad_ranges(self):
        body = b"01234567"
        for reply in (
            Response(body, 200), Response(body[:-1]), Response(body + b"8"),
            Response(body, content_range=""), Response(body, content_range="bytes 1-8/200"),
            Response(body, content_range="bytes 0-7/7"),
            Response(body, **{"Content-Encoding": "gzip"}),
            Response(body, **{"Content-Length": "200"}),
        ):
            with self.subTest(headers=reply.headers), self.assertRaises(ValueError):
                hub.byte_range(URL, 0, 7, lambda *a, **kw: reply)

    def test_inconsistent_object(self):
        def fetch(url, a, b):
            if a == 0:
                return (2).to_bytes(8, "little"), 10
            return b"{}", 11
        with self.assertRaisesRegex(ValueError, "size changed"):
            hub.capture(URL, fetch)
        for n in (0, 1, 193, hub.LIMIT + 1):
            with self.assertRaisesRegex(ValueError, "invalid header size"):
                hub.capture(URL, lambda *a: (n.to_bytes(8, "little"), 200))

    def test_single_row_plan_only_fetches_metadata(self):
        header = b'{"x":{"dtype":"F6_E2M3","shape":[4],"data_offsets":[0,3]}}'
        base = len(header) + 8
        replies = [
            Response(len(header).to_bytes(8, "little"), 206, f"bytes 0-7/{base+3}"),
            Response(header, 206, f"bytes 8-{base-1}/{base+3}"),
        ]
        with patch.object(hub.urllib.request, "urlopen", side_effect=replies) as fetch:
            result = hub.inspect(URL, "x", rows=(1, 1))
            self.assertEqual([call.args[0].get_header("Range") for call in fetch.call_args_list],
                             ["bytes=0-7", f"bytes=8-{base-1}"])
        self.assertEqual(result["range_body_bytes"], base)
        plan = result["tensors"][0]["rows"]
        self.assertEqual(plan["http_range"], f"bytes={base}-{base+1}")
        self.assertEqual((plan["leading_bits"], plan["trailing_bits"]), (6, 4))

    def test_row_usage_before_network(self):
        for args in [["--rows", "1", "1"], ["--tensor", "x", "--rows", "1"],
                     ["--tensor", "x", "--rows", "1", "1", "--rows", "2", "0"],
                     ["--tensor", "x", "--rows", "1_0", "0"],
                     ["--tensor", "x", "--rows", "0", str(2**64)],
                     ["--tensor", "x", "--rows", "9" * 50000, "0"]]:
            with patch.object(sys, "argv", ["hub.py", "minilm", *args]), \
                    patch.object(hub.urllib.request, "urlopen") as fetch, \
                    patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as bad:
                hub.main()
            self.assertEqual(bad.exception.code, 2)
            fetch.assert_not_called()

    def test_pinned_and_local_name(self):
        model, rev = hub.MODELS["minilm"]
        for args in [(model, "main", "model.safetensors"),
                     (model, rev, "../weights.safetensors"),
                     ("other/url//path", rev, "model.safetensors")]:
            with self.assertRaises(ValueError):
                hub.url_for(*args)

    def test_recording_usage_before_network(self):
        for args in (["minilm", "--save-headers", "a"], ["owner/model", "--from-headers", "a"],
                     ["qwen7b", "--filename", "", "--from-headers", "a"],
                     ["qwen7b", "--save-headers", "a", "--from-headers", "b"]):
            with patch.object(sys, "argv", ["hub.py", *args]), \
                    patch.object(hub.urllib.request, "urlopen") as fetch, \
                    patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as bad:
                hub.main()
            self.assertEqual(bad.exception.code, 2)
            fetch.assert_not_called()


class Checkpoint(unittest.TestCase):
    def setUp(self):
        self.mapping = {f"x{i}": f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
        self.index = {"metadata": {"total_size": 4}, "weight_map": self.mapping.copy()}

    def scan(self, index, name="x2", list_all=False, rows=None, save_headers=None):
        def capture(url):
            key = next(k for k, file in self.mapping.items() if url.endswith("/" + file))
            raw = json.dumps({key: {"shape": [1], "dtype": "U8", "data_offsets": [0, 1]}}).encode()
            return len(raw).to_bytes(8, "little") + raw, len(raw) + 9
        raw = index if isinstance(index, bytes) else json.dumps(index).encode()
        with patch.object(hub, "capture", capture), patch.object(
                hub.urllib.request, "urlopen", return_value=Response(raw, 200)):
            return hub.sharded_example(name, list_all=list_all, rows=rows, save_headers=save_headers)

    def test_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "capture.json"
            malformed = b'{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}'
            self.assertFalse(self.scan(malformed, save_headers=dest)["ok"])
            self.assertFalse(dest.exists())
            remote = self.scan(self.index, rows=(0, 1), save_headers=dest)
            original = dest.read_bytes()
            self.assertFalse(remote["offline"])
            with patch.object(hub.urllib.request, "urlopen", side_effect=AssertionError("network")):
                local = hub.sharded_example("x2", rows=(0, 1), from_headers=dest)
                self.assertEqual(local, {**remote, "offline": True})
                inventory = hub.sharded_example(list_all=True, from_headers=dest)
                self.assertEqual({t["name"]: t["shard"] for t in inventory["tensors"]}, self.mapping)
                with self.assertRaises(FileExistsError):
                    hub.sharded_example(save_headers=dest)
                self.assertEqual(dest.read_bytes(), original)
                # Change the saved size and then truncate a header. Both still
                # have a canonical envelope and must fail in the Lean checker.
                index, shards = hub.read_capture(dest)
                key = self.mapping["x1"]
                body, size = shards[key]
                for change in ((body, size+1), (body[:-1], size)):
                    dest.write_bytes(hub.encode_capture(index, {**shards, key: change}))
                    self.assertFalse(hub.sharded_example(from_headers=dest)["ok"])
                dest.write_bytes(hub.encode_capture(malformed, shards))
                self.assertEqual(hub.sharded_example(from_headers=dest)["code"], "duplicate_key")

    def test_malformed_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "capture.json"
            self.scan(self.index, save_headers=dest)
            raw = dest.read_bytes()
            _, revision = hub.MODELS["qwen7b"]
            for bad in (raw.replace(revision.encode(), b"0" * 40),
                        raw.replace(b'"file_bytes": ', b'"file_bytes": true, "bad": '),
                        raw.replace(b'"index_base64": "', b'"index_base64": "!'),
                        raw.replace(self.mapping["x2"].encode(), b"../x"),
                        raw.replace(b'"format": ', b'"format": "x", "format": '),
                        raw + b"\n", raw[:40], b"1" * (hub.ARCHIVE_LIMIT + 1)):
                dest.write_bytes(bad)
                with patch.object(hub.urllib.request, "urlopen") as fetch, self.assertRaises(ValueError):
                    hub.sharded_example(from_headers=dest)
                fetch.assert_not_called()

    def test_sharded_rows(self):
        report = self.scan(self.index, rows=(0, 1))
        self.assertEqual(report["selected"]["shard"], self.mapping["x2"])
        self.assertEqual(report["selected"]["rows"]["http_range"], report["selected"]["http_range"])
        self.assertEqual(self.scan(self.index, rows=(1, 1))["code"], "rows_out_of_bounds")
        broken = {**self.index, "metadata": {"total_size": 5}}
        self.assertEqual(self.scan(broken, rows=(0, 0))["code"], "total_size")

    def test_embedding_row(self):
        # Synthetic inventory using the public dimensions and shard-1 header size.
        name = "model.embed_tokens.weight"
        mapping = {name: self.mapping["x1"], **{k: v for k, v in self.mapping.items() if k != "x1"}}
        size = 152064 * 3584 * 2
        index = {"metadata": {"total_size": size + 3}, "weight_map": mapping}

        def capture(url):
            key = next(k for k, file in mapping.items() if url.endswith("/" + file))
            dims, dtype, n = ([152064, 3584], "BF16", size) if key == name else ([1], "U8", 1)
            raw = json.dumps({key: {"shape": dims, "dtype": dtype, "data_offsets": [0, n]}}).encode()
            if key == name:
                raw = raw.ljust(9368, b" ")
            return len(raw).to_bytes(8, "little") + raw, len(raw) + 8 + n

        with patch.object(hub, "capture", side_effect=capture) as fetch, patch.object(
                hub.urllib.request, "urlopen", return_value=Response(json.dumps(index).encode(), 200)):
            result = hub.sharded_example(name, rows=(42, 1))
        self.assertEqual(fetch.call_count, 4)
        self.assertEqual(result["selected"]["shard"], mapping[name])
        self.assertEqual(result["selected"]["rows"], {
            "start": 42, "count": 1, "byte_count": 7168,
            "bit_offsets": [2408448, 2465792], "bit_count": 57344,
            "leading_bits": 0, "trailing_bits": 0,
            "file_offsets": [310432, 317600], "http_range": "bytes=310432-317599",
        })

    def test_checked_ranges(self):
        report = self.scan(self.index)
        self.assertTrue(report["ok"])
        self.assertEqual(report["tensor_count"], 4)
        self.assertEqual(report["selected"]["shard"], self.mapping["x2"])
        self.assertEqual(report["file_bytes"], report["range_body_bytes"] + 4)
        self.assertEqual(report["source"], "index_capture")
        self.assertEqual(report["requested_bytes"], report["range_body_bytes"] + report["index_bytes"])
        self.assertIsNone(self.scan(self.index, None)["selected"])

    def test_list(self):
        result = self.scan(self.index, None, list_all=True)
        self.assertNotIn("selected", result)
        self.assertEqual({t["name"]: t["shard"] for t in result["tensors"]}, self.mapping)
        self.assertEqual([t["byte_count"] for t in result["tensors"]], [1, 1, 1, 1])
        with patch.object(hub, "capture", return_value=((2).to_bytes(8, "little") + b"{}", 10)):
            self.assertEqual(hub.inspect(URL, list_all=True)["tensors"], [])

    def test_index(self):
        self.assertEqual(self.scan(b'{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}')["code"],
                         "duplicate_key")
        self.assertEqual(self.scan(self.index, "missing")["code"], "missing_tensor")
        self.assertEqual(self.scan({**self.index, "metadata": {"total_size": 5}})["code"], "total_size")
        with self.assertRaisesRegex(ValueError, "expected total_size"):
            self.scan({"weight_map": self.mapping})
        self.index["weight_map"]["x2"] = self.mapping["x3"]
        self.assertEqual(self.scan(self.index)["code"], "capture_set")
        self.index["weight_map"]["x3"] = self.mapping["x2"]
        self.assertEqual(self.scan(self.index)["code"], "wrong_shard")


if __name__ == "__main__":
    unittest.main()
