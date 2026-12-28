"""Cross-check the native Lean executable against the pinned Rust Python wheel."""

from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
from random import Random
import subprocess
import tempfile

import numpy as np
import safetensors as rust
from safetensors.numpy import save

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/safetensors-check"
WIDTH = {name: width for width, tags in [
    (4, "F4"), (6, "F6_E2M3 F6_E3M2"),
    (8, "BOOL U8 I8 F8_E5M2 F8_E4M3 F8_E8M0 F8_E4M3FNUZ F8_E5M2FNUZ"),
    (16, "I16 U16 F16 BF16"), (32, "I32 U32 F32"), (64, "C64 F64 I64 U64"),
] for name in tags.split()}
SEED = 0x5AFE


def wrap(header, payload=b""):
    if isinstance(header, dict):
        header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    return len(header).to_bytes(8, "little") + header + payload


def entry(tag, shape, lo, hi):
    return {"dtype": tag, "shape": shape, "data_offsets": [lo, hi]}


def layout_cases():
    """All pairs of tiny byte intervals in either physical order."""
    for a, b, c, d, n in product(range(4), repeat=5):
        yield "intervals", wrap({
            "x": entry("U8", [max(0, b-a)], a, b),
            "y": entry("I8", [max(0, d-c)], c, d),
        }, bytes(range(n)))
    for name, width in WIDTH.items():
        for count in range(9):  # all residues for sub-byte alignment, including zero
            length = count * width // 8
            yield "dtypes", wrap({"t": entry(name, [count], 0, length)}, bytes(range(length)))
    for shape, dtype in [
        ([0, 2**64-1, 8], "I8"), ([2**63, 2, 0], "I8"),
        ([2**63, 0, 2], "F32"), ([2**58], "F64"), ([2**64], "U8"),
    ]:
        yield "overflow", wrap({"t": entry(dtype, shape, 0, 0)})
    for data in [b"", bytes(7), (10**8+1).to_bytes(8, "little"), wrap(b"{"),
                 wrap(b'{"t":null}'), wrap(b'{"__metadata__":{"x":true}}'),
                 wrap(b'{"t":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}}', bytes(4)),
                 wrap(b'{"t":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}', bytes(1)),
                 wrap(b'{"t":{"dtype":"U8","shape":[0],"data_offsets":[0,0,0]}}'),
                 wrap(b'{"t":{"dtype":"F1024","shape":[0],"data_offsets":[0,0]}}'),
                 wrap(b'{"\xff":null}'), wrap(b"{}")]:
        yield "framing", data


def random_cases():
    rng = Random(SEED)
    for _ in range(128):
        spans = []
        data = bytearray()
        for i in range(rng.randint(1, 12)):
            tag = rng.choice(sorted(WIDTH))
            width = WIDTH[tag]
            shape = [rng.randint(0, 5) for _ in range(rng.randint(0, 4))]
            if math.prod(shape) * width % 8:
                shape.append(8 // math.gcd(width, 8))
            begin = len(data)
            data.extend(rng.randbytes(math.prod(shape) * width // 8))
            spans.append((f"层{i}", entry(tag, shape, begin, len(data))))
        rng.shuffle(spans)
        table = {"__metadata__": {"origin": "synthetic"}, **dict(spans)}
        good = wrap(table, data)
        yield "shuffled", good
        yield "truncated", good[:-1]
        yield "extra", good + b"!"
        spans[0][1]["data_offsets"][1] += 1
        yield "mutated", wrap(table, data)


def upstream_cases():
    # Real files produced by the official NumPy writer, including scalar,
    # non-ASCII and empty arrays. The raw reader is independent of NumPy.
    for i in range(32):
        yield "writer", save({
            "α.weight": np.arange(i*4, dtype=np.float32).reshape((i, 4)),
            "bias": np.array(i, dtype=np.int16),
            "empty": np.empty((0, i), dtype=np.float16),
            "mask": np.arange(i+1) % 2 == 0,
            "flip": np.arange(i, dtype=np.uint8),
        }, metadata={"format": "np", "case": str(i)})


def strict_cases():
    # Deliberate policy differences. Keep these outside the agreement count.
    empty = b'{"dtype":"U8","shape":[0],"data_offsets":[0,0]}'
    for header in [
        b" {}", b"{}\n", b'{"__metadata__":null}', b'{"__metadata__":{"k":"a","k":"b"}}',
        b'{"x":' + empty + b',"x":' + empty + b'}',
        b'{"x":' + empty[:-1] + b',"extra":true}}',
    ]:
        yield "strict", wrap(header)


def compare_accepted(data, row, tensors):
    """Use reported file ranges to reconstruct each Rust tensor byte-for-byte."""
    table = {t["name"]: t for t in row["tensors"]}
    assert len(tensors) == row["tensor_count"] == len(table) == len(row["tensors"])
    header_size = int.from_bytes(data[:8], "little")
    assert row["file_bytes"] == len(data)
    assert row["header_bytes"] == header_size
    assert row["requested_bytes"] == 8 + header_size
    assert row["data_bytes"] == len(data) - 8 - header_size
    declared = json.loads(data[8:8+header_size])
    for name, tensor in tensors:
        descriptor = table[name]
        assert descriptor["dtype"] == tensor["dtype"]
        assert descriptor["shape"] == tensor["shape"]
        assert descriptor["data_offsets"] == declared[name]["data_offsets"]
        lo, hi = descriptor["file_offsets"]
        assert [lo, hi] == [8+header_size+x for x in descriptor["data_offsets"]]
        assert descriptor["byte_count"] == len(tensor["data"])
        assert data[lo:hi] == tensor["data"]
        assert descriptor["http_range"] == (f"bytes={lo}-{hi-1}" if lo < hi else None)


def compare(batch, directory, totals):
    paths = []
    for i, (_, data) in enumerate(batch):
        path = directory / f"{i}.safetensors"
        path.write_bytes(data)
        paths.append(path)
    run = subprocess.run([BIN, "--json", "--list", *paths], text=True, capture_output=True,
                         timeout=45, check=False)
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    assert not run.stderr and len(rows) == len(batch), run
    assert run.returncode == int(any(not row["ok"] for row in rows)), run
    for path, (kind, data), row in zip(paths, batch, rows, strict=True):
        assert str(path) == row["path"]
        try:
            ref = rust.deserialize(data)
        except rust.SafetensorError:
            ref = None
        try:
            if kind == "strict":
                assert ref is not None and row.get("code") == "header"
                totals["strict"] += 1
                continue
            assert row["ok"] == (ref is not None)
            if ref is not None:
                compare_accepted(data, row, ref)
                totals["accepted"] += 1
                totals["tensors"] += len(ref)
            else:
                totals["rejected"] += 1
        except AssertionError as exc:
            raise AssertionError(f"{kind} mismatch for {data[:500]!r}, Lean {row!r}, Rust {ref!r}") from exc


def main():
    if not __debug__:
        raise RuntimeError("run without Python -O to keep assertions active")
    if rust.__version__ != "0.8.0":
        raise RuntimeError("install the pinned dependencies in tests/requirements.txt")
    jobs = [*layout_cases(), *random_cases(), *upstream_cases(), *strict_cases()]
    counts = Counter(kind for kind, _ in jobs)
    totals = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for start in range(0, len(jobs), 100):
            compare(jobs[start:start+100], Path(tmp), totals)
    print(f"Rust safetensors {rust.__version__} | NumPy {np.__version__} | seed {SEED}")
    print(", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"{totals['accepted']+totals['rejected']} shared-profile decisions agree "
          f"({totals['accepted']} accepted, {totals['rejected']} rejected)")
    print(f"{totals['tensors']} tensor ranges match Rust bytes")
    print(f"{totals['strict']} expected strict-reader differences checked separately")


if __name__ == "__main__":
    main()
