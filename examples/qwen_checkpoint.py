#!/usr/bin/env python3
"""Acquire or verify one complete, immutable public Qwen AWQ release."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import urllib.error

import awq_capture as cap
import hub
import qwen_data as layer

# Immutable revision from awq_capture. The two large digests are the release's
# Hugging Face LFS SHA-256 values. No network filename is taken from the index.
PINS = {
    "LICENSE": (11_343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
    "config.json": (841, "ec0c1f5f875ad8bc1f78c5140c22dbdde1b55478442ad358e7a4d9ecf947a327"),
    cap.INDEX: (62_662, "559b6859f37625080bf49eea80806ecc2f859a13b316b7fae2ff4432b6308e36"),
    "generation_config.json": (243, "9df8ac8558514924f3481a609f1e5590ab4416efc600b12ad805155d79581c59"),
    "tokenizer_config.json": (7_305, "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"),
    "tokenizer.json": layer.PIN["tokenizer.json"],
    cap.SHARDS[0]: (cap.SIZES[cap.SHARDS[0]][0],
                    "4ad6e70f93823a9228931615e04b5e9293854c236fb4bd5f85e27f3b600605ad"),
    cap.SHARDS[1]: (cap.SIZES[cap.SHARDS[1]][0],
                    "920a8cc9d3c81668f18014a69bb041ab8bab22a31640a713f90f5e7580e2f126"),
}
CHUNK = 16 * 1024 * 1024


def verify_file(path, name):
    size, digest = PINS[name]
    meta = path.lstat()
    if not stat.S_ISREG(meta.st_mode) or meta.st_size != size:
        raise ValueError(f"{name}: expected a regular file of {size} bytes")
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"{path}: SHA-256 mismatch, expected {digest}")
    return size


def verify(folder):
    """Check release consistency against the pinned digests, then inspect every tensor."""
    total = sum(verify_file(folder / name, name) for name in PINS)
    info = hub.run_check(folder / cap.INDEX, ["--index"], None, True)
    if not info["ok"]:
        raise ValueError(f'{info["code"]}: {info["message"]}')
    if (info["tensor_count"], info["shard_count"], info["data_bytes"]) != (731, 2, 5_570_747_392):
        raise ValueError("unexpected Qwen shard inventory")
    return info, total


def reuse(folder):
    """Use only the checked ranges in the original layer recording."""
    loaded = layer.load(folder)
    record = json.loads(loaded.capture.archive)
    saved = {name: [(0, base64.b64decode(record["shards"][name]["prefix_header_base64"]))]
             for name in cap.SHARDS}
    spans = saved[cap.SHARDS[0]]
    for name, (start, _) in layer.SPANS.items():
        spans.append((start, layer._read(folder, name)))
    rows = layer._read(folder, "embedding.bin")
    for i, offset in enumerate(loaded.offsets):
        spans.append((offset, rows[i*7168:(i+1)*7168]))
    spans.sort()
    saved[cap.INDEX] = [(0, base64.b64decode(record["index_base64"]))]
    saved["config.json"] = [(0, base64.b64decode(record["config_base64"]))]
    saved["tokenizer.json"] = [(0, layer._read(folder, "tokenizer.json"))]
    return saved


def chunks(pos, end, saved, block=CHUNK):
    """Yield disjoint [start,stop) intervals covering exactly the remaining file."""
    for start, body in saved:
        if start + len(body) <= pos:
            continue
        while pos < start:
            stop = min(start, pos + block)
            yield pos, stop, None
            pos = stop
        stop = start + len(body)
        if stop > end:
            raise ValueError("invalid cached span")
        yield pos, stop, memoryview(body)[pos-start:]
        pos = stop
    while pos < end:
        stop = min(end, pos + block)
        yield pos, stop, None
        pos = stop


def request(name, start, stop):
    for attempt in range(5):
        try:
            if name in cap.SHARDS:
                return cap._read(name, start, stop - 1)
            if start != 0 or stop != PINS[name][0]:
                raise ValueError("metadata must be fetched as a whole")
            return cap._metadata(name, stop)
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 4:
                raise
            print(f"{name} at {start:,}: retry {attempt+1}", file=sys.stderr, flush=True)
            time.sleep(2 ** (attempt + 1))


def acquire(folder, name, saved):
    path, part = folder / name, folder / (name + ".partial")
    if path.is_symlink() or path.exists():
        verify_file(path, name)
        return 0
    size = PINS[name][0]
    count = 0
    if part.is_symlink():
        raise ValueError(f"refusing temporary symlink {part}")
    pos = 0
    resume = part.exists()
    if resume:
        meta = part.lstat()
        if (not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or
                (name not in cap.SHARDS and meta.st_size not in (0, size)) or meta.st_size > size):
            raise ValueError(f"unexpected partial file {part}")
        pos = meta.st_size
    with part.open("ab" if resume else "xb") as f:
        for i, (start, stop, body) in enumerate(chunks(pos, size, saved)):
            if body is None:
                body = request(name, start, stop)
                count += len(body)
            if len(body) != stop - start or f.tell() != start:
                raise ValueError(f"{name}: inconsistent chunk at {start}")
            f.write(body)
            f.flush()
            if name in cap.SHARDS and (i % 8 == 0 or stop == size):
                print(f"{name}: {stop:,} / {size:,}", file=sys.stderr, flush=True)
    verify_file(part, name)
    # Link only after the whole digest agrees. A pre-existing destination fails.
    os.link(part, path)
    part.unlink()
    return count


def fetch(folder, *, reuse_layer=None):
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    saved = reuse(reuse_layer) if reuse_layer else {}
    small = sum(acquire(folder, name, saved.get(name, [])) for name in PINS if name not in cap.SHARDS)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(acquire, folder, name, saved.get(name, [])) for name in cap.SHARDS]
        return small + sum(f.result() for f in futures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", type=Path, help="download about 5.58 GB, resume partial shards")
    mode.add_argument("--local", type=Path, help="verify the eight pinned local files offline")
    parser.add_argument("--reuse-layer", type=Path, help="reuse bytes from awq_layer.py's capture directory")
    args = parser.parse_args()
    if args.reuse_layer and not args.fetch:
        parser.error("--reuse-layer is only available with --fetch")
    try:
        amount = fetch(args.fetch, reuse_layer=args.reuse_layer) if args.fetch else 0
        inspected, total = verify(args.fetch or args.local)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Checkpoint validation failed: {exc}") from None
    print(json.dumps({"ok": True, "model": cap.MODEL, "revision": cap.REVISION,
                      "bytes_on_disk": total, "new_response_bytes": amount,
                      "tensor_count": inspected["tensor_count"], "data_bytes": inspected["data_bytes"]}))


if __name__ == "__main__":
    main()
