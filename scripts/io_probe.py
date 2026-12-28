#!/usr/bin/env python3
"""Measure file reads on Linux, including any C-library read-ahead."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/safetensors-check"


def measure(folder, gib, count):
    path = folder / "sparse.safetensors"
    trace = folder / "trace.log"
    payload = gib * 1024**3
    width = payload // count
    table = {f"layer.{i}.weight": {
        "dtype": "BF16", "shape": [width // 2], "data_offsets": [i*width, (i+1)*width]
    } for i in range(count)}
    header = json.dumps(table, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    with path.open("wb") as out:
        out.write(len(header).to_bytes(8, "little"))
        out.write(header)
        out.truncate(8 + len(header) + payload)
    cmd = ["strace", "-qq", "-f", "-P", path, "-o", trace,
           "-e", "trace=read,pread64,readv,mmap", BIN, "--json", path]
    row = json.loads(subprocess.check_output(cmd, text=True))
    if not row["ok"] or row["data_bytes"] != payload:
        raise RuntimeError(row)
    lines = trace.read_text().splitlines()
    reads = [int(m.group(1)) for line in lines
             if (m := re.search(r"\b(?:read|pread64|readv)\(.*\) += (\d+)$", line))]
    if not reads or len(reads) != len(lines):
        raise RuntimeError(f"Unexpected strace output or mapping: {lines[:4]}")
    if not 8 + len(header) <= sum(reads) < 8 + len(header) + 1024**2:
        raise RuntimeError(f"Unexpected read volume: {sum(reads)}")
    print(f"{gib:>8}  {count:>8}  {row['requested_bytes']:>16}  {sum(reads):>16}")


if __name__ == "__main__":
    if not shutil.which("strace"):
        raise SystemExit("This optional measurement requires Linux with strace.")
    print("     GiB   tensors   requested_bytes      syscall_bytes")
    with tempfile.TemporaryDirectory() as tmp:
        for count in (1, 16384):
            for gib in (8, 64):
                measure(Path(tmp).resolve(), gib, count)
