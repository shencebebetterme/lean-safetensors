#!/usr/bin/env python3
"""Inspect a checkpoint, a two-shard index, malformed examples and a remote header."""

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
    packed = frame({"packed": {"dtype": "F6_E2M3", "shape": [2, 2],
                               "data_offsets": [0, 3]}}, bytes(3))
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    shard_one = frame({"bias": header["bias"], "empty": header["empty"]}, bytes(range(4)))
    shard_two = frame({"weight": {**header["weight"], "data_offsets": [0, 12]}}, bytes(range(4, 16)))
    index = {"metadata": {"total_size": 16},
             "weight_map": {"weight": second, "bias": first, "empty": first}}
    wrong = {**index, "weight_map": {**index["weight_map"], "bias": second}}
    header["weight"]["data_offsets"] = [3, 15]
    huge = 64 * 1024**3
    capture = frame({"embed": {
        "dtype": "BF16", "shape": [2**21, 2**14], "data_offsets": [0, huge]
    }})
    for name, data in [
        ("valid.safetensors", valid),
        ("packed.safetensors", packed),
        ("truncated.safetensors", valid[:-1]),
        ("overlap.safetensors", frame(header, bytes(16))),
        ("remote.header", capture),
        (first, shard_one),
        (second, shard_two),
        ("model.safetensors.index.json", json.dumps(index, indent=2).encode()),
        ("misplaced.index.json", json.dumps(wrong, indent=2).encode()),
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
        print("\nResolve a packed byte shared by two F6 elements", flush=True)
        subprocess.run([BIN, "--byte", "81", "packed.safetensors"], cwd=directory, check=True)
        print("\nPlan the second packed row and account for the neighboring bits", flush=True)
        subprocess.run([BIN, "--tensor", "packed", "--rows", "1", "1", "packed.safetensors"],
                       cwd=directory, check=True)
        print("\nLocate a weight after checking both local shards and their index", flush=True)
        subprocess.run([BIN, "--index", "--tensor", "weight", "model.safetensors.index.json"],
                       cwd=directory, check=True)
        wrong = subprocess.run([BIN, "--index", "--json", "misplaced.index.json"],
                               cwd=directory, text=True, capture_output=True, check=False)
        if wrong.returncode != 1 or json.loads(wrong.stdout)["code"] != "wrong_shard":
            raise SystemExit(f"unexpected index rejection: {wrong}")
        print(f'misplaced.index.json [wrong_shard] {json.loads(wrong.stdout)["message"]}')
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
