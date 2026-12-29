#!/usr/bin/env python3
"""Optional CPU differential test, including a second optimizer as a write counter."""
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import capture_ties as capture
import ties


def counter(checkpoint, run):
    """Reload the same file, give *each optimizer parameter* a gradient of -1."""
    rows, cols = run[ties.BASE]["shape"]
    head_rows, offset = run[ties.HEAD]["shape"][0], run[ties.HEAD]["offset"]
    start = None if ties.tied(run) else offset // cols
    model = capture.Model(rows, cols, head_rows, start)
    load_model(model, checkpoint, strict=True)
    opt = torch.optim.SGD(model.parameters(), lr=1, foreach=False, fused=False)
    for p in model.parameters():
        p.grad = -torch.ones_like(p)
    opt.step()
    return model.embedding.weight.detach()


def trials():
    rng = Random(0xA11A5)

    def vector(n):
        return [rng.randint(-4, 4) for _ in range(n)]

    def draw(rows, cols, heads, start, restore, count):
        probe = dict(tokens=[rng.randrange(rows) for _ in range(count)],
                     upstream=[vector(cols) for _ in range(count)],
                     x=vector(cols), dy=vector(heads))
        weights = [vector(cols) for _ in range(rows)]
        error = ("parameter_identity" if (start is None) != (restore is None) else
                 "view_offset" if start != restore else None)
        return error, capture.record(weights, start, restore, probe)

    for rows, cols in ((1, 1), (3, 5), (4, 4)):
        for start in (None, 0):
            for restore in (None, 0):
                yield draw(rows, cols, rows, start, restore, 2 * rows + 1)
    for rows, cols, heads in ((5, 3, 2), (6, 1, 1), (8, 2, 5)):
        for start in (0, rows - heads):
            for restore in (0, rows - heads):
                yield draw(rows, cols, heads, start, restore, rows)
    yield draw(1, 64, 1, None, None, 64)
    yield draw(64, 1, 64, 0, None, 64)
    yield draw(8, 8, 5, 1, 2, 64)
    yield draw(4, 3, 2, 1, 1, 0)


def verify(directory, record, expected):
    source = directory / "model.safetensors"
    source.write_bytes(bytes.fromhex(record["checkpoint"]))
    original, loaded = (counter(source, record[key]) for key in ("source", "loaded"))
    difference = torch.count_nonzero(original != loaded).item()
    if (difference == 0) != (expected is None):
        raise AssertionError(f"counter disagrees with construction: {difference}, {expected}")
    case = directory / "record.json"
    case.write_text(json.dumps(record, separators=(",", ":")))
    p = subprocess.run([sys.executable, "-S", ROOT / "scripts/ties.py", case],
                       capture_output=True, text=True, timeout=150)
    if p.returncode != int(expected is not None):
        raise AssertionError(p.stdout + p.stderr)
    report = json.loads(p.stdout)
    if not report["observed"] or report["error"] != expected or report["counter_differences"] != difference:
        raise AssertionError(report)
    return difference


def main():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        fresh = work / "captured"
        subprocess.run([sys.executable, ROOT / "scripts/capture_ties.py", "--out", fresh], check=True)
        fixtures = ROOT / "examples" / "ties"
        errors = dict(tied=None, view=None, split="parameter_identity",
                      shifted="view_offset", silent="view_offset")
        if set(p.stem for p in fresh.glob("*.json")) != errors.keys():
            raise AssertionError("unexpected captures")
        counts = {}
        for name, error in errors.items():
            raw = (fresh / f"{name}.json").read_bytes()
            if raw != (fixtures / f"{name}.json").read_bytes():
                raise AssertionError(f"changed bytes in {name}")
            counts[name] = verify(work, json.loads(raw), error)
        print("Recaptured byte for byte. Physical differences under a unit step", counts)
        count = 0
        for expected, record in trials():
            verify(work, record, expected)
            count += 1
        print(f"Verified {count} additional strict loads, exact SGD steps and CPU write counts")


if __name__ == "__main__":
    main()
