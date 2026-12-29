#!/usr/bin/env python3
"""Check a complete Qwen BF16 row against the original transposed ONNX I8 column."""
import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

import certify
from int8_pins import PINS
from qwen_int8_excerpt import DOCS, InputError, parse, read

TITLE = "QwenBlock"
SCHEMA = "lean-safetensors/qwen-int8-block-v1"
WIDTH, OUTPUTS = 896, 4864
OCTETS = {"bf16_le": WIDTH * 2, "onnx_i8": WIDTH, "scale_le": 4, "zero_i8": 1}


@dataclass(frozen=True)
class Row:
    layer: int
    output: int
    tensor_start: int
    initializer: str
    initializer_start: int
    filename: str
    digest: str

    @property
    def name(self):
        return f"model.layers.{self.layer}.mlp.gate_proj.weight"

    def metadata(self):
        def release(name):
            repo, revision, path, size, sha = PINS[name]
            return dict(repo=repo, revision=revision, path=path, bytes=size, sha256=sha)

        return dict(schema=SCHEMA, tensor=self.name, shape=[OUTPUTS, WIDTH], output=self.output,
                    source=release("model.safetensors"), source_byte=self.tensor_start + 2 * self.output * WIDTH,
                    export=release("model_int8.onnx"), initializer=self.initializer, stride=OUTPUTS,
                    graph_byte=self.initializer_start + self.output)


# Digests pin only the concatenated byte fields in OCTETS order. No counts,
# indices, peaks or quantization results from the matrix reports are read.
ROWS = (
    Row(21, 567, 698566432, "onnx::MatMul_8844_quantized", 468966291, "qwen-int8-block.json",
        "19167af1a4ac04c04792a7252a5fcc00b7682a5fead18531380d6172c1cbbb91"),
    Row(0, 1486, 281019680, "onnx::MatMul_8067_quantized", 155850726, "qwen-int8-block-wide.json",
        "e3fb0b2999baf607dc07eb19053c9ed8c0b853cf806ce889b1ab3b9457598ac2"),
)


def digest(packed):
    return hashlib.sha256(b"".join(packed[k] for k in OCTETS)).hexdigest()


def unpack(report):
    if type(report) is not dict or not OCTETS.keys() <= report.keys():
        raise InputError("missing byte field")
    fields = {k: v for k, v in report.items() if k not in OCTETS}
    row = next((r for r in ROWS if r.name == fields.get("tensor")), None)
    if row is None or json.dumps(fields, sort_keys=True) != json.dumps(row.metadata(), sort_keys=True):
        raise InputError("unexpected block schema, identity or layout")
    packed = {}
    for key, size in OCTETS.items():
        s = report[key]
        if type(s) is not str or not re.fullmatch(rf"[0-9a-f]{{{2*size}}}", s):
            raise InputError(f"expected {size} bytes of lowercase hex in {key}")
        packed[key] = bytes.fromhex(s)
    if digest(packed) != row.digest:
        raise ValueError("block mismatch: byte fields differ from the pinned model row")
    return row, packed


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def signed(byte):
    return byte if byte < 128 else byte - 256


def measure(packed):
    """Propose counts for independent kernel verification from source and target bytes."""
    source = packed["bf16_le"]
    codes = packed["onnx_i8"]
    words = [u for u, in struct.iter_unpack("<H", source)]
    values = [struct.unpack("<f", b"\0\0" + struct.pack("<H", w))[0] for w in words]
    peak = max(abs(v) for v in values)
    scale = struct.unpack("<f", packed["scale_le"])[0]
    inv = f32(1.0 / scale)
    halves, changed = [], [0, 0, 0]
    for i, (v, byte) in enumerate(zip(values, codes, strict=True)):
        observed = signed(byte)
        alternatives = [round(Fraction(v) * 127 / Fraction(peak)), round(v / scale), round(f32(v * inv))]
        for j, other in enumerate(alternatives):
            changed[j] += int(observed != other)
        if 2 * abs(v) == peak:
            halves.append([i, words[i], observed, *alternatives])
    return dict(peak=max(w & 32767 for w in words), half_peaks=len(halves), sites=halves,
                ideal_differences=changed[0], division64_differences=changed[1],
                reciprocal32_differences=changed[2])


def sources(row, packed, stats):
    """Generate only numeric literals and fixed Lean syntax. Triples hold low, high, observed."""
    base = packed["bf16_le"]
    cells = [f"⟨{lo},{hi},{v}⟩" for lo, hi, v in
             zip(base[::2], base[1::2], packed["onnx_i8"], strict=True)]
    blocks = ",\n".join("  [" + ",".join(cells[i:i+32]) + "]" for i in range(0, WIDTH, 32))
    scale = ",".join(str(b) for b in packed["scale_le"])
    witnesses = " ∧\n    ".join(f"(row.cells[{i}]?).map point = some ({w}, {a}, {x}, {y}, {z})"
                               for i, w, a, x, y, z in stats["sites"])
    meta = row.metadata()
    code = f"""import SafeTensors.BF16Block
namespace {TITLE}
open SafeTensors.BF16
set_option maxRecDepth 8192
set_option maxHeartbeats 80000000

def samples : List Cell := ([
{blocks}
] : List (List Cell)).flatten

def row : Block := ⟨{stats["peak"]}, ⟨{scale}⟩, {packed["zero_i8"][0]}, samples⟩

theorem size : row.cells.length = {WIDTH} := by decide +kernel

-- Absolute file addresses of cell i at the recorded tensor and initializer starts.
theorem addresses (i : Nat) (h : i < row.cells.length) :
    {meta["source_byte"]} + 2*i = {row.tensor_start} + 2*({row.output}*{WIDTH} + i) ∧
    {meta["graph_byte"]} + {OUTPUTS}*i = {row.initializer_start} + (i*{OUTPUTS} + {row.output}) ∧
    {meta["source_byte"]} + 2*i + 1 < {row.tensor_start + WIDTH * OUTPUTS * 2} ∧
    {meta["graph_byte"]} + {OUTPUTS}*i < {row.initializer_start + WIDTH * OUTPUTS} := by
  rw [size] at h
  omega

theorem checked : row.check = true := by decide +kernel
theorem validated : row.Valid := row.valid checked

theorem precision : ∀ w ∈ row.words, row.model.Accurate w := row.precise validated

theorem bounded : ∀ c ∈ row.cells, c.word < 65536 ∧ absolute c.word ≤ row.peak ∧
    c.observed = row.model.division32.byte c.word := by
  intro c m
  have h := row.cell validated c m
  exact ⟨h.1, h.2.1, h.2.2.1⟩

theorem frequency : row.frequency = {stats["half_peaks"]} := by decide +kernel

theorem changes :
    row.changes row.model.direct = {stats["ideal_differences"]} ∧
    row.changes row.model.wide = {stats["division64_differences"]} ∧
    row.changes row.model.reciprocal32 = {stats["reciprocal32_differences"]} := by
  obtain ⟨direct,wide,reciprocal⟩ := row.count validated
  rw [direct,wide,reciprocal]
  simp only [Block.predicted, frequency]
  decide +kernel

def point (c : Cell) : Nat × Int × Int × Int × Int :=
  (c.word, decode c.observed, decode (row.model.direct.byte c.word),
    decode (row.model.wide.byte c.word), decode (row.model.reciprocal32.byte c.word))

theorem sites :
    {witnesses} := by decide +kernel

#print axioms changes
end {TITLE}
"""
    roots = ["size", "addresses", "checked", "validated", "precision", "bounded", "frequency", "changes", "sites"]
    return code, [TITLE + "." + name for name in roots]


def run(path, output=None, verify_lean=None):
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    raw = read(path)
    binding = "-- block utf8-hex " + raw.hex() + "\n"
    supplied = None
    if verify_lean is not None:
        with verify_lean.open("rb") as f:
            supplied = f.read(len(binding) + 64 * 1024 + 1)
        if not supplied.startswith(binding.encode()):
            raise ValueError("certificate mismatch: different block bytes")
    row, packed = unpack(parse(raw))
    stats = measure(packed)
    code, roots = sources(row, packed, stats)
    generated = (binding + code).encode("utf-8")
    if supplied is not None and supplied != generated:
        raise ValueError("certificate mismatch: expected exact regeneration")
    with redirect_stdout(sys.stderr):
        count = certify.verify({TITLE: binding + code}, roots)
    result = dict(schema=SCHEMA, valid=True, tensor=row.name, output=row.output, values=WIDTH, **stats,
                  roots=len(roots), declarations=count, input_sha256=hashlib.sha256(raw).hexdigest(),
                  source_sha256=hashlib.sha256(generated).hexdigest(),
                  scope="One complete BF16 output row and the matching ONNX I8 column.")
    if output is not None:
        output.mkdir(parents=True)
        (output / f"{TITLE}.lean").write_bytes(generated)
        (output / "block.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DOCS / ROWS[0].filename, help="published row JSON")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="new directory for the checked source and report")
    mode.add_argument("--verify-lean", type=Path, help="compare as inert bytes and replay regenerated source")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    def fail(exc, code):
        if args.json:
            print(json.dumps(dict(valid=False, detail=str(exc))))
        else:
            print(f"Block check failed: {exc}", file=sys.stderr)
        return code

    try:
        result = run(args.input, args.output, args.verify_lean)
    except (InputError, OSError, SystemExit, OverflowError, RecursionError) as exc:
        return fail(exc, 2)
    except ValueError as exc:
        return fail(exc, 1)
    except RuntimeError as exc:
        if "Tactic `decide` proved that the proposition" in str(exc) and "is false" in str(exc):
            return fail("kernel rejected the block or a computed result", 1)
        return fail(exc, 2)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f'{result["tensor"]} row {result["output"]} has {result["half_peaks"]} half peaks '
              f'in {result["values"]} values.')
        print(f'Changed I8 bytes for the exact ratio, F64 division and F32 reciprocal multiplication '
              f'are {result["ideal_differences"]}, {result["division64_differences"]} and '
              f'{result["reciprocal32_differences"]}.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
