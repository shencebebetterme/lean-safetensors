"""Black-box tests of the compiled Lean reader. Standard library only."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/safetensors-check"


def invoke(*args, status=0):
    run = subprocess.run([BIN, *args], text=True, capture_output=True, timeout=30, check=False)
    if run.returncode != status:
        raise AssertionError(f"{args}: expected exit {status}, got {run}")
    return run


def prefix(n):
    return n.to_bytes(8, "little")


def frame(header, payload=b""):
    if isinstance(header, dict):
        header = json.dumps(header, separators=(",", ":")).encode()
    return prefix(len(header)) + header + payload


def tensor(dtype="U8", shape=(1,), offsets=(0, 1)):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": list(offsets)}


class Reader(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "test.safetensors"

    def check(self, data, code=None, *args):
        self.path.write_bytes(data)
        run = invoke("--json", *args, self.path, status=int(code is not None))
        self.assertEqual(run.stderr, "")
        row = json.loads(run.stdout)
        self.assertEqual(row["path"], str(self.path))
        self.assertEqual(row["schema"], "lean-safetensors/v1")
        self.assertEqual(row["ok"], code is None)
        self.assertEqual(row.get("code"), code)
        return row

    def test_file_and_empty_archive(self):
        for n in range(8):
            self.check(bytes(n), "short_prefix")
        self.check(prefix(100000001), "oversized")
        self.check(prefix(2**64-1), "oversized")
        self.check(prefix(100000000), "short_header")
        self.check(prefix(3) + b"{}", "short_header")
        self.check(frame(b'{"x":"\xff"}'), "invalid_utf8")
        self.check(frame(b""), "header")
        self.check(frame(b"{}", b"\x00"), "trailing")
        row = self.check(frame(b"{\n}    "), None, "--list")
        self.assertEqual(row["requested_bytes"], 15)
        self.assertEqual(row["tensors"], [])

    def test_strict_json_and_unique_keys(self):
        item = b'{"dtype":"U8","shape":[0],"data_offsets":[0,0]}'
        for bad in [
            b" {}", b"{}\n", b"{}x", b"[]", b'{"x":null}', b'{"__metadata__":null}',
            b'{"__metadata__":{"bad":1}}', b'{"__metadata__":{"k":"a","k":"b"}}',
            b'{"__metadata__":{},"__metadata__":{}}',
            b'{"x":' + item + br',"\u0078":' + item + b'}',
            b'{"x":' + item + b',}', b'{"x":' + item.replace(b'[0]', b'[0,]') + b'}',
            b'{"x":' + item.replace(b'[0,0]', b'[0,0,0]') + b'}',
            b'{"x":' + item.replace(b'[0,0]', b'[0]') + b'}',
            b'{"x":' + item.replace(b'"U8"', b'"FLOAT"') + b'}',
            b'{"x":' + item.replace(b'"U8"', b'42') + b'}',
            b'{"x":' + item.replace(b'"U8"', b'"U8","dtype":"U8"') + b'}',
            b'{"x":' + item.replace(b'"U8"', b'"U8","other":1') + b'}',
            b'{"x":' + item.replace(b'"U8",', b'"U8", "shape": [0],') + b'}',
            b'{"x":' + item.replace(b'"dtype":"U8",', b'') + b'}',
            b'{"x":' + item.replace(b'"shape":[0],', b'') + b'}',
            b'{"x":' + item.replace(b',"data_offsets":[0,0]', b'') + b'}',
            b'{"x":' + b'[' * 100_000,
        ]:
            with self.subTest(bad=bad[:100]):
                self.check(frame(bad), "header")
        for token in (b'-0', b'-1', b'01', b'0e0', b'0.0', b'false', b'"0"',
                      b'18446744073709551616', b'9' * 50_000):
            self.check(frame(b'{"x":' + item.replace(b'[0]', b'['+token+b']') + b'}'), "header")
        for key in (br'\udfff', br'\ud800', br'\ud800\u1234', br'\uzzzz', br'\q', b'\x00'):
            self.check(frame(b'{"' + key + b'":' + item + b'}'), "header")

    def test_layout_diagnostics(self):
        for entry, code in [
            (tensor("U8", [0], [1, 1]), "gap"),
            (tensor("F4", [1], [0, 1]), "unaligned"),
            (tensor("F6_E2M3", [3], [0, 2]), "unaligned"),
            (tensor("U8", [2**63, 2, 0]), "shape_overflow"),
            (tensor("U64", [2**58]), "bit_overflow"),
            (tensor("F32", [], [0, 1]), "wrong_size"),
        ]:
            self.assertEqual(self.check(frame({"t": entry}), code)["tensor"], "t")
        self.check(frame({"a": tensor(), "b": tensor()}, b"a"), "overlap")
        self.check(frame({"a": tensor(), "b": tensor(offsets=(1, 0))}, b"a"), "reversed")
        exc = self.check(frame({"a": tensor()}), "truncated")
        self.assertEqual((exc["expected"], exc["actual"]), (1, 0))
        self.check(frame({"a": tensor()}, b"ab"), "trailing")
        self.check(frame({"empty": tensor(shape=[0, 2**64-1], offsets=[0, 0])}))

    def test_ranges_unicode_and_shapes(self):
        key = 'é📦\n"\\\t\x00'
        header = {
            "__metadata__": {"format": "pt", "路径": "\u2603"},
            key: tensor("F6_E3M2", [2, 2], [4, 7]),
            "empty": tensor("F64", [4, 0], [4, 4]),
            "scalar": tensor("F32", [], [0, 4]),
            "also_empty": tensor("U8", [0], [4, 4]),
        }
        data = frame(header, b"abcdefg")
        row = self.check(data, None, "--list")
        size = len(data) - 7
        self.assertEqual(row["requested_bytes"], size)
        self.assertEqual(row["data_bytes"], 7)
        self.assertEqual(row["tensor_count"], 4)
        self.assertEqual(row["empty_count"], 2)
        self.assertEqual(row["scalar_count"], 1)
        self.assertEqual([t["name"] for t in row["tensors"]],
                         ["scalar", "empty", "also_empty", key])
        for t in row["tensors"]:
            lo, hi = header[t["name"]]["data_offsets"]
            self.assertEqual(t["file_offsets"], [size+lo, size+hi])
            self.assertEqual(t["http_range"], f"bytes={size+lo}-{size+hi-1}" if hi > lo else None)
            self.assertEqual(t["byte_count"], hi-lo)
        one = self.check(data, None, "--tensor", "scalar")
        self.assertEqual(one["tensors"], row["tensors"][:1])
        self.check(data, "missing_tensor", "--tensor", "missing")
        self.check(data[:-1], "truncated", "--tensor", "scalar")

    def test_byte_lookup(self):
        header = {
            "empty": tensor("U64", [0, 2], [0, 0]),
            "bias": tensor("F32", [], [0, 4]),
            "six": tensor("F6_E2M3", [2, 2], [4, 7]),
            "four": tensor("F4", [2, 2], [7, 9]),
            "tail": tensor("U8", [2, 3, 4], [9, 33]),
        }
        widths = {"F32": 32, "F6_E2M3": 6, "F4": 4, "U8": 8}
        data = frame(header, bytes(range(33)))
        base = len(data) - 33
        for offset in (0, 7, base-1, len(data), 2**64-1):
            self.check(data, "outside_payload", "--byte", str(offset))
        for name, entry in header.items():
            lo, hi = entry["data_offsets"]
            for byte in range(lo, hi):
                row = self.check(data, None, "--byte", str(base+byte))
                self.assertEqual(row["tensors"][0]["name"], name)
                loc = row["byte_lookup"]
                self.assertEqual(loc["file_offset"], base+byte)
                self.assertEqual(loc["tensor_byte"], byte-lo)
                for field, bit in (("first", 0), ("last", 7)):
                    linear, within = divmod((byte-lo)*8+bit, widths[entry["dtype"]])
                    n = linear
                    rev = []
                    for d in reversed(entry["shape"]):
                        n, axis = divmod(n, d)
                        rev.append(axis)
                    self.assertEqual(loc[field], {"linear": linear, "indices": rev[::-1], "bit": within})
        self.check(data[:-1], "truncated", "--byte", str(base))

    def test_rows(self):
        data = frame({
            "bias": tensor("F32", [], [0, 4]),
            "packed": tensor("F6_E3M2", [4], [4, 7]),
            "tail": tensor("U8", [1], [7, 8]),
        }, b"abcdefgh")
        base = len(data) - 4
        args = ("--tensor", "packed", "--rows")
        full = self.check(data, None, "--tensor", "packed")["tensors"][0]
        one = self.check(data, None, *args, "1", "1")["tensors"][0]
        self.assertEqual(one.pop("rows"), {
            "start": 1, "count": 1, "bit_offsets": [6, 12], "bit_count": 6,
            "file_offsets": [base, base+2], "byte_count": 2, "leading_bits": 6,
            "trailing_bits": 4, "http_range": f"bytes={base}-{base+1}",
        })
        self.assertEqual(one, full)
        text = invoke(*args, "1", "1", self.path).stdout
        self.assertIn("skip 6 leading and 4 trailing bits", text)
        self.assertNotIn(full["http_range"], text)
        empty = self.check(data, None, *args, "1", "0")["tensors"][0]["rows"]
        self.assertEqual(empty, {
            "start": 1, "count": 0, "bit_offsets": [6, 6], "bit_count": 0,
            "file_offsets": None, "byte_count": 0, "leading_bits": 0,
            "trailing_bits": 0, "http_range": None,
        })
        self.assertIn("no HTTP range", invoke(*args, "4", "0", self.path).stdout)
        for start, count in [(4, 1), (5, 0), (2, 3), (2**64-1, 1)]:
            failure = self.check(data, "rows_out_of_bounds", *args, str(start), str(count))
            self.assertEqual((failure["tensor"], failure["axis_size"]), ("packed", 4))
        self.check(data, "scalar_rows", "--tensor", "bias", "--rows", "0", "0")
        self.check(data, "missing_tensor", "--tensor", "absent", "--rows", "0", "0")
        self.check(data[:-1], "truncated", *args, "0", "0")

    def test_rows_boundaries(self):
        args = ("--tensor", "t", "--rows")
        huge = 2**64 - 1
        for shape, count in [([0] + [huge]*4096, 0), ([huge, 0, huge, huge], huge)]:
            data = frame({"t": tensor("F4", shape, [0, 0])})
            plan = self.check(data, None, *args, "0", str(count))["tensors"][0]["rows"]
            self.assertEqual(plan["bit_offsets"], [0, 0])
            self.assertIsNone(plan["http_range"])
            self.check(data, "rows_out_of_bounds", *args, str(count), "1")
        # A constant-size capture for a payload near the maximum legal bit count.
        n = 2**61-1
        header = frame({"t": tensor("U8", [n], [0, n])})
        total = len(header)+n
        report = self.check(header, None, "--remote-size", str(total), *args, str(n-1), "1")
        self.assertEqual(report["requested_bytes"], len(header))
        plan = report["tensors"][0]["rows"]
        self.assertEqual(plan["bit_offsets"], [(n-1)*8, n*8])
        self.assertEqual(plan["http_range"], f"bytes={total-1}-{total-1}")

    def test_rows_usage(self):
        for args in [("--rows", "0", "1"), ("--list", "--rows", "0", "1"),
                     ("--tensor", "t", "--rows"), ("--tensor", "t", "--rows", "0"),
                     ("--tensor", "t", "--rows", "0", "1", "--rows", "0", "1")]:
            invoke(*args, self.path, status=2)
        for bad in ["", "-1", "+1", " 1", "1.5", "1e0", "1_0", "١", str(2**64), "9"*50000]:
            invoke("--tensor", "t", "--rows", bad, "1", self.path, status=2)
            invoke("--tensor", "t", "--rows", "0", bad, self.path, status=2)

    def test_remote_and_sparse(self):
        size = 64 * 1024**3
        header = frame({"embed": tensor("BF16", [2**21, 2**14], [0, size])})
        total = size + len(header)
        row = self.check(header, None, "--remote-size", str(total), "--list")
        self.assertEqual(row["source"], "capture")
        self.assertEqual(row["file_bytes"], total)
        self.assertEqual(row["requested_bytes"], len(header))
        self.assertEqual(row["tensors"][0]["http_range"], f"bytes={len(header)}-{total-1}")
        end = self.check(header, None, "--remote-size", str(total), "--byte", str(total-1))
        self.assertEqual(end["byte_lookup"]["last"],
                         {"linear": size//2-1, "indices": [2**21-1, 2**14-1], "bit": 15})
        self.check(header, "truncated", "--remote-size", str(total-1))
        self.check(header, "trailing", "--remote-size", str(total+1))
        self.check(header+b"x", "capture_length", "--remote-size", str(total))
        self.check(header[:-1], "capture_length", "--remote-size", str(total))
        self.check(header, "short_header", "--remote-size", str(len(header)-1))
        self.path.write_bytes(header)
        with self.path.open("r+b") as handle:
            handle.truncate(total)
        actual = json.loads(invoke("--json", "--list", self.path).stdout)
        self.assertEqual(actual, {**row, "source": "file"})

    def test_invalid_arguments_and_batch(self):
        self.assertIn("Usage", invoke("--help").stdout)
        self.assertIn("safetensors-check", invoke("--version").stdout)
        for args in [(), ("--unknown",), ("--tensor",), ("--list", "--tensor", "x", "file"),
                     ("--byte", "-1", "file"), ("--index", "--byte", "20", "file"),
                     ("--list", "--byte", "5", "file"), ("--tensor", "x", "--byte", "7", "file"),
                     ("--remote-size", str(2**64), "x"), ("--remote-size", "42", "x", "y")]:
            invoke(*args, status=2)
        self.path.write_bytes(frame({}))
        run = invoke("--json", "--", self.root, self.path, self.root / "missing", status=1)
        rows = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual([r.get("code") for r in rows], ["not_regular", None, "io"])

    def test_large_header(self):
        # Catch recursion and allocation regressions on realistic tensor counts.
        header = {f"layer.{i}": tensor(offsets=(i, i+1)) for i in reversed(range(20000))}
        row = self.check(frame(header, bytes(len(header))))
        self.assertEqual(row["tensor_count"], 20000)
        self.assertNotIn("tensors", row)
        deep = frame({"wide": tensor("U8", [1]*100_000, [0, 1])}, b"x")
        row = self.check(deep, None, "--byte", str(len(deep)-1))
        self.assertEqual(row["byte_lookup"]["last"]["indices"], [0]*100_000)
        self.check(frame(b'{"__metadata__":{"notes":"' + b'a' * 300000 + b'"}}' + b' ' * 200000))


if __name__ == "__main__":
    unittest.main()
