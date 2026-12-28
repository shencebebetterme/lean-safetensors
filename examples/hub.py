#!/usr/bin/env python3
"""Validate a pinned public Hugging Face Safetensors layout using two ranges per file."""

import argparse
import http.client
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

CHECKER = Path(__file__).resolve().parents[1] / ".lake/build/bin/safetensors-check"
# Pin a commit, not a branch, across the two independent requests.
MODELS = {
    "qwen7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2",
               "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "smollm": ("HuggingFaceTB/SmolLM2-1.7B", "effd688a12921b4cc83e3312b6feb579f70f9c71"),
}
LIMIT = 100_000_000


def url_for(repo, revision, filename):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repo):
        raise ValueError("expected a public owner/model identifier")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected a full, lowercase commit ID")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.safetensors", filename):
        raise ValueError("expected a single .safetensors filename")
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def open_remote(request, *, timeout):
    """Retry transient failures while connecting. Never retry malformed data."""
    for attempt in range(3):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if attempt == 2 or exc.code not in (408, 500, 502, 503, 504):
                raise
            exc.close()
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


def byte_range(url, lo, hi, opener=open_remote):
    """Reject full-object fallback, shifted ranges, compression and short bodies."""
    request = urllib.request.Request(url, headers={
        "Range": f"bytes={lo}-{hi}", "Accept-Encoding": "identity",
    })
    with opener(request, timeout=30) as response:
        if response.status != 206:
            raise ValueError(f"expected HTTP 206, got {response.status}")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("encoded range response")
        value = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value, re.ASCII)
        if not match:
            raise ValueError("missing or invalid Content-Range")
        start, end, size = map(int, match.groups())
        if (start, end) != (lo, hi) or not hi < size < 2**64:
            raise ValueError(f"unexpected Content-Range {value}")
        n = hi - lo + 1
        if int(response.headers.get("Content-Length", n)) != n:
            raise ValueError("range length disagrees with Content-Length")
        data = response.read(n + 1)
        if len(data) != n:
            raise ValueError("range body has wrong length")
        return data, size


def capture(url, fetch=byte_range):
    prefix, size = fetch(url, 0, 7)
    n = int.from_bytes(prefix, "little")
    if n < 2 or n > LIMIT or n + 8 > size:
        raise ValueError(f"invalid header size {n} for {size} bytes")
    header, confirmed = fetch(url, 8, n + 7)
    if size != confirmed:
        raise ValueError("object size changed between requests")
    return prefix + header, size


def run_check(path, options, tensor, list_all, rows=None):
    cmd = [CHECKER, "--json", *options]
    if list_all:
        cmd.append("--list")
    if tensor is not None:
        cmd.extend(["--tensor", tensor])
    if rows is not None:
        cmd.extend(["--rows", str(rows[0]), str(rows[1])])
    p = subprocess.run([*cmd, path], text=True, capture_output=True, timeout=60)
    if p.returncode not in (0, 1):
        raise RuntimeError(f"checker failed ({p.returncode}): {p.stderr[:300]}")
    return json.loads(p.stdout)


def inspect(url, tensor=None, *, list_all=False, rows=None):
    data, size = capture(url)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "header.bin"
        path.write_bytes(data)
        report = run_check(path, ["--remote-size", str(size)], tensor, list_all, rows)
    report["path"] = url
    report["range_body_bytes"] = len(data)
    return report


def sharded_example(tensor=None, *, list_all=False, rows=None):
    """Fixed four-shard example. Never follow arbitrary URLs from an index."""
    repo, rev = MODELS["qwen7b"]
    index_url = f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json"
    with open_remote(index_url, timeout=30) as response:
        payload = response.read(1_000_001)
        if response.status != 200 or len(payload) > 1_000_000:
            raise ValueError("unexpected response for the pinned index")
    # The index is decoded once, by the Lean checker. Construct the four
    # allowed paths independently so even an invalid index cannot redirect I/O.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / "model.safetensors.index.json"
        path.write_bytes(payload)
        options = ["--index"]
        ranges = {}
        for i in range(1, 5):
            name = f"model-{i:05d}-of-00004.safetensors"
            data, size = capture(url_for(repo, rev, name))
            (folder / name).write_bytes(data)
            options.extend(["--shard-size", name, str(size)])
            ranges[name] = len(data)
        result = run_check(path, options, tensor, list_all, rows)
    result["path"] = result["index"] = index_url
    result["range_body_bytes"] = sum(ranges.values())
    if result["ok"]:
        if result["declared_size"] is None:
            raise ValueError("expected total_size for this pinned checkpoint")
        if not list_all:
            result["selected"] = result.pop("tensors", [None])[0]
        result["file_bytes"] = sum(r["file_bytes"] for r in result["shards"])
        for row in result["shards"]:
            row["path"] = url_for(repo, rev, row["shard"])
            row["range_body_bytes"] = ranges[row["shard"]]
        if result["requested_bytes"] != len(payload) + result["range_body_bytes"]:
            raise ValueError("requested and captured metadata lengths differ")
    return result


def row_number(value):
    if not re.fullmatch(r"[0-9]{1,20}", value) or int(value) >= 2**64:
        raise argparse.ArgumentTypeError("expected 1 to 20 decimal digits within uint64")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="minilm, qwen, qwen7b, smollm, or owner/model with --revision")
    parser.add_argument("--revision", help="40-character commit ID for a custom model")
    parser.add_argument("--filename", help="individual file instead of the preset default")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="return every tensor and its file-local range")
    mode.add_argument("--tensor", help="look up a tensor after checking the full layout")
    parser.add_argument("--rows", nargs=2, action="append", type=row_number, metavar=("START", "COUNT"),
                        help="plan a first-axis range for --tensor without fetching its bytes")
    args = parser.parse_args()
    if args.rows and (args.tensor is None or len(args.rows) != 1):
        parser.error("use --rows once with --tensor NAME")
    rows = args.rows[0] if args.rows else None
    if args.model in MODELS:
        if args.revision:
            parser.error("presets already pin the revision")
        repo, revision = MODELS[args.model]
    elif args.revision:
        repo, revision = args.model, args.revision
    else:
        parser.error("pass --revision for a custom model")
    if not CHECKER.is_file():
        parser.error("run lake build safetensors-check first")
    try:
        if args.model == "qwen7b" and args.filename is None:
            report = sharded_example(args.tensor, list_all=args.list, rows=rows)
        else:
            url = url_for(repo, revision, args.filename or "model.safetensors")
            report = inspect(url, args.tensor, list_all=args.list, rows=rows)
    except (ValueError, OSError, RuntimeError, http.client.HTTPException,
            subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Hub inspection failed: {exc}") from None
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
