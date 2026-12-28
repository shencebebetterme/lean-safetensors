"""Offline tests of range handling and the shipped checkpoint example."""
import io
import json
from pathlib import Path
import sys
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

    def test_pinned_and_local_name(self):
        model, rev = hub.MODELS["minilm"]
        for args in [(model, "main", "model.safetensors"),
                     (model, rev, "../weights.safetensors"),
                     ("other/url//path", rev, "model.safetensors")]:
            with self.assertRaises(ValueError):
                hub.url_for(*args)


class Checkpoint(unittest.TestCase):
    def setUp(self):
        self.mapping = {f"x{i}": f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
        self.index = {"metadata": {"total_size": 4}, "weight_map": self.mapping.copy()}

    def scan(self, index, name="x2", list_all=False):
        def capture(url):
            key = next(k for k, file in self.mapping.items() if url.endswith("/" + file))
            raw = json.dumps({key: {"shape": [1], "dtype": "U8", "data_offsets": [0, 1]}}).encode()
            return len(raw).to_bytes(8, "little") + raw, len(raw) + 9
        raw = index if isinstance(index, bytes) else json.dumps(index).encode()
        with patch.object(hub, "capture", capture), patch.object(
                hub.urllib.request, "urlopen", return_value=Response(raw, 200)):
            return hub.sharded_example(name, list_all=list_all)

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
