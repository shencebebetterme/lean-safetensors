"""Check exact byte covers against Rust buffers and official NumPy row slices."""

from collections import Counter
from itertools import chain, islice, product
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import safetensors as rust
from safetensors.numpy import save

from cli import frame, invoke, tensor
from differential import WIDTH


def tiny(directory):
    """Give each bit in the Rust buffer a position, without interpreting its value."""
    cases = {}
    suffixes = [(), *((n,) for n in range(5)), (2, 3), (2, 0)]
    for (tag, width), rows, suffix in product(WIDTH.items(), range(5), suffixes):
        shape = [rows, *suffix]
        size, remainder = divmod(math.prod(shape) * width, 8)
        if remainder:
            continue  # The archive itself must have a whole number of bytes per tensor.
        payload = bytes(range(size))
        raw = frame({
            "t": tensor(tag, shape, [1, 1+size]),
            "after": tensor(offsets=[1+size, 2+size]),
            "before": tensor(),
        }, b"A" + payload + b"B")
        item = dict(rust.deserialize(raw))["t"]
        assert (item["shape"], item["dtype"], item["data"]) == (shape, tag, payload)
        symbols = product(range(len(item["data"])), range(8))
        groups = [[] for _ in range(rows)]
        for coords in product(*(range(d) for d in item["shape"])):
            groups[coords[0]].extend(islice(symbols, width))
        assert next(symbols, None) is None
        path = directory / f"tiny-{len(cases)}.safetensors"
        path.write_bytes(raw)
        cases[path] = (raw, item, groups)
    return cases


def expected(base, groups, start, count):
    # Enumerate the requested bits and collect exactly the bytes they touch.
    wanted = list(chain.from_iterable(groups[start:start+count]))
    first = sum(map(len, groups[:start]))
    plan = dict(start=start, count=count, bit_count=len(wanted),
                bit_offsets=[first, first+len(wanted)], byte_count=0, file_offsets=None,
                http_range=None, leading_bits=0, trailing_bits=0)
    if wanted:
        touched = {i for i, bit in wanted}
        lo, stop = min(touched), max(touched)+1
        assert set(range(lo, stop)) == touched
        plan.update(file_offsets=[base+lo, base+stop], byte_count=len(touched),
                    http_range=f"bytes={base+lo}-{base+stop-1}",
                    leading_bits=wanted[0][1], trailing_bits=7-wanted[-1][1])
    return plan


def plans(paths, start, count, status):
    run = invoke("--json", "--tensor", "t", "--rows", str(start), str(count), *paths, status=status)
    assert not run.stderr
    for path, line in zip(paths, run.stdout.splitlines(), strict=True):
        result = json.loads(line)
        assert result["path"] == str(path)
        yield path, result


def exhaustive(directory):
    cases = tiny(directory)
    totals = Counter()
    for start, count in product(range(6), repeat=2):
        # At least one case has zero rows, so only [0, 0) succeeds for every input.
        for path, result in plans(cases, start, count, int(start + count != 0)):
            raw, item, groups = cases[path]
            if start + count > len(groups):
                assert not result["ok"] and result["code"] == "rows_out_of_bounds", result
                assert result["axis_size"] == len(groups)
                totals["out_of_bounds"] += 1
                continue
            assert result["ok"], result
            base = len(raw) - len(item["data"]) - 1
            got = result["tensors"][0]["rows"]
            want = expected(base, groups, start, count)
            assert got == want, (item, got, want)
            if got["byte_count"]:
                lo, stop = got["file_offsets"]
                assert raw[lo:stop] == item["data"][lo-base:stop-base]
                extra = got["leading_bits"] + got["trailing_bits"]
                assert got["byte_count"] * 8 == got["bit_count"] + extra
                totals["packed_edges" if extra else "aligned"] += 1
            else:
                totals["empty"] += 1
    print(f"{len(cases)} Rust-deserialized layouts, {sum(totals.values())} row requests | " +
          ", ".join(f"{k}={n}" for k, n in sorted(totals.items())))


def official_slices(directory):
    """Direct Rust slicing is separate from the oracle for packed positions."""
    files = {}
    for dtype, shape in product([np.uint8, np.int16, np.float32, np.float64, np.bool_],
                                [(0, 3), (4,), (4, 0), (4, 3), (4, 2, 3)]):
        arr = np.arange(math.prod(shape)).astype(dtype).reshape(shape)
        path = directory / f"writer-{len(files)}.safetensors"
        path.write_bytes(save({"t": arr, "bias": np.array(0, dtype=np.int64)}))
        files[path] = arr
    compared = boundary = 0
    for start in range(5):
        for count in range(5-start):
            paths = [path for path, arr in files.items() if start + count <= len(arr)]
            for path, result in plans(paths, start, count, 0):
                plan = result["tensors"][0]["rows"]
                offsets = plan["file_offsets"]
                data = path.read_bytes()[slice(*offsets)] if offsets else b""
                expected_rows = files[path][start:start+count]
                assert data == expected_rows.tobytes()
                with rust.safe_open(str(path), framework="np") as reader:
                    view = reader.get_slice("t")
                    if start == len(files[path]):
                        # A range planner can skip the empty request at the end.
                        # The 0.8.0 Rust slicing API rejects that start index.
                        assert count == 0 and plan["http_range"] is None
                        try:
                            view[start:start]
                        except rust.SafetensorError as e:
                            assert "out of bounds" in str(e)
                            boundary += 1
                        else:
                            raise AssertionError("unexpected Rust empty-at-end policy")
                    else:
                        actual = view[start:start+count]
                        assert actual.shape == expected_rows.shape and data == actual.tobytes()
                        compared += 1
    print(f"{compared} Rust get_slice results match NumPy and the planned file bytes")
    print(f"{boundary} empty-at-end policy differences checked separately")


if __name__ == "__main__":
    if not __debug__ or rust.__version__ != "0.8.0":
        raise RuntimeError("use the pinned Rust wheel and run without Python -O")
    with tempfile.TemporaryDirectory() as tmp:
        exhaustive(Path(tmp))
        official_slices(Path(tmp))
