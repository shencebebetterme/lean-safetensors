#!/usr/bin/env python3
"""Generate a small checkpoint, two broken versions and a remote header capture."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/safetensors-check"


def frame(header, payload=b""):
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return len(encoded).to_bytes(8, "little") + encoded + payload


def fixtures(directory):
    # Intentionally use different JSON and physical orders.
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [4, 16]},
        "bias": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
        "empty": {"dtype": "F16", "shape": [0, 3], "data_offsets": [4, 4]},
    }
    valid = frame(header, bytes(range(16)))
    header["weight"]["data_offsets"] = [3, 15]
    huge = 64 * 1024**3
    capture = frame({"embed": {
        "dtype": "BF16", "shape": [2**21, 2**14], "data_offsets": [0, huge]
    }})
    for name, data in [
        ("valid.safetensors", valid),
        ("truncated.safetensors", valid[:-1]),
        ("overlap.safetensors", frame(header, bytes(16))),
        ("remote.header", capture),
    ]:
        with (directory / name).open("xb") as handle:
            handle.write(data)
    return len(capture) + huge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="keep fixtures in a new directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = args.output or Path(tmp)
        if args.output:
            directory.mkdir(parents=True)
        size = fixtures(directory)
        print("Inspect a small checkpoint and plan byte ranges", flush=True)
        subprocess.run([BIN, "--list", "valid.safetensors"], cwd=directory, check=True)
        print("\nInspect a captured header for a simulated 64 GiB payload", flush=True)
        subprocess.run([BIN, "--remote-size", str(size), "--tensor", "embed",
                        "remote.header"], cwd=directory, check=True)
        print("\nReject a truncated download and overlapping weights", flush=True)
        result = subprocess.run([BIN, "--json", "truncated.safetensors", "overlap.safetensors"],
                                cwd=directory, text=True, capture_output=True, check=False)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        if result.returncode != 1 or [row["code"] for row in rows] != ["truncated", "overlap"]:
            raise SystemExit(f"unexpected rejection report: {result}")
        for row in rows:
            print(f'{row["path"]} [{row["code"]}] {row["message"]}')
        if args.output:
            print(f"\nKept fixtures in {directory}. Full remote size: {size} bytes.")


if __name__ == "__main__":
    main()
