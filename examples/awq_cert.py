"""Bind a tile of raw Qwen words to serialized initializer and runtime observations."""
from pathlib import Path

import numpy as np

from awq_capture import LAYER, ROWS
from awq_ort import K, bits
import certify

# Physical input group 1, output pack 63. This pack contains the largest
# observed coefficient error in the pinned group.
START = 128
COL = 504
WIDTH = 8
CHANNELS = slice(COL, COL + WIDTH)
ROOTS = (["CertifiedCheckpoint." + name for name in
          ("checked", "layout1", "layout2", "inventory", "total", "statistics")] +
         ["CertifiedAwq." + name for name in
          ("weight_range", "zero_range", "scale_range", "params_ok", "rows_ok",
           "addresses", "observed_count", "counterexample", "locations", "bytes",
           "exact", "runtime", "bitwise", "error_iff", "error_count")])


def _record(b):
    return "⟨" + ", ".join(str(int(x)) for x in b) + "⟩"


def _eight(values):
    if len(values) != WIDTH:
        raise ValueError("expected eight columns")
    return "(eight " + " ".join(map(str, values)) + ")"


def _projection(capture):
    positions = {item["name"]: i for i, item in enumerate(capture.report["tensors"])}
    fields = ["def proj : Projection shard1.file 28 448 where"]
    ranges = []
    for key, field in zip(ROWS, ("weight", "zero", "scale"), strict=True):
        i = positions[f"{LAYER}.{key}"]
        desc = certify.descriptor(capture.report["tensors"][i])
        fields += [f"  {field} := {desc}",
                   f"  {field}_mem := List.mem_of_getElem (l := shard1.file.tensors) (i := {i}) (h := by decide +kernel) rfl",
                   f"  {field}_dtype := rfl", f"  {field}_shape := rfl"]
        plan = capture.plans[key]
        start, count = plan["start"], plan["count"]
        lo, end = plan["file_offsets"]
        a, b = plan["bit_offsets"]
        ranges += [f"theorem {field}_range :",
                   f"    (proj.{field}.name, shard1.filename) ∈ manifest.weights ∧",
                   f"    ∀ pos, {lo:d} ≤ pos → pos ≤ {end - 1:d} →",
                   f"      shard1.file.owner? pos = some proj.{field} :=",
                   f"  Shards.row_owners checked (.head _) proj.{field}_mem",
                   f"    (s := ⟨{a:d},{b:d}⟩) (start := {start:d}) (count := {count:d}) rfl rfl", ""]
    return "\n".join(fields + [""] + ranges)


def _samples(run, i):
    even, odd = run.basis[2 * i:2 * i + 2, CHANNELS]
    return (f"⟨{_eight(run.packed[CHANNELS, 0, i])},\n"
            f"     {_eight(bits(even))},\n     {_eight(bits(odd))}⟩")


def inputs(capture, good, bad, failures, counter):
    """Generate a self-contained witness from observed fields and planned physical reads."""
    if not np.array_equal(bits(good.scales), bits(bad.scales)):
        raise ValueError("the two graphs must use identical scale bits")
    start = {key: capture.plans[key]["file_offsets"][0] for key in ROWS}
    stride = len(capture.data["qweight"]) // K
    at = COL // 2  # Byte within a qweight or qzeros row.
    z = capture.data["qzeros"][at:at + 4]
    h = capture.data["scales"][2 * COL:2 * (COL + WIDTH)]
    scales = [_record(h[i:i + 2]) for i in range(0, len(h), 2)]
    params = (f"⟨{start['qzeros'] + at}, {start['scales'] + 2 * COL}, {_record(z)},\n"
              f"   {_eight(scales)},\n   {_eight(good.zeros[CHANNELS, 0])},\n"
              f"   {_eight(bad.zeros[CHANNELS, 0])},\n   {_eight(bits(good.scales[CHANNELS, 0]))}⟩")
    packets = []
    for i in range(K // 2):
        a = 2 * i * stride + at
        b = a + stride
        offset = int(np.ravel_multi_index((COL, 0, i), good.packed.shape))
        q = capture.data["qweight"]
        packets.append(f"  ⟨{start['qweight'] + a}, {start['qweight'] + b}, {offset}, "
                       f"{_record(q[a:a+4])}, {_record(q[b:b+4])},\n"
                       f"    {_samples(good, i)},\n    {_samples(bad, i)}⟩")
    rows = ",\n".join(packets)
    k, j = counter["input"] - START, counter["output"] - COL
    if not (0 <= k < K and 0 <= j < WIDTH):
        raise ValueError("counterexample lies outside the certified tile")
    actual = int(counter["correct_bits"], 16)
    wrong = int(counter["naive_bits"], 16)
    return f"""import Checkpoint

/-! Generated from an inspected shard, two serialized graphs and two CPU runs. -/
open SafeTensors SafeTensors.AWQ CertifiedCheckpoint
namespace CertifiedAwq
set_option maxRecDepth 8192
set_option maxHeartbeats 80000000

{_projection(capture)}
def params : Params :=
  {params}

def rows : List Packet := [
{rows}]

theorem params_ok : params.check = true := by decide +kernel
theorem rows_ok : rows.all (Packet.check params) = true := by decide +kernel
def tile : Witness := ⟨params, rows, rfl, params_ok, rows_ok⟩

theorem addresses : proj.placed 1 63 tile = true := by decide +kernel

def failures : Nat := {failures:d}
theorem observed_count : differences rows = failures := by decide +kernel

theorem counterexample :
    input 1 {k:d} = {counter["input"]:d} ∧ output 63 {j:d} = {counter["output"]:d} ∧
    tile.fileOffset {k:d} = {counter["weight_offset"]:d} ∧
    tile.params.zeroAt = {counter["zero_offset"]:d} ∧
    tile.params.scaleAt + 2 * {j:d} = {counter["scale_offset"]:d} ∧
    tile.source.code {k:d} {j:d} = {counter["correct_code"]:d} ∧
    tile.source.code {k:d} (channel {j:d}) = {counter["naive_code"]:d} ∧
    tile.observed false {k:d} {j:d} = 0x{actual:08x} ∧
    tile.observed true {k:d} {j:d} = 0x{wrong:08x} ∧
    tile.observed false {k:d} {j:d} ≠ tile.observed true {k:d} {j:d} := by decide +kernel

end CertifiedAwq
"""


def sources(capture, good, bad, failures, counter):
    return {
        "Checkpoint": certify.source(capture.report),
        "AwqInputs": inputs(capture, good, bad, failures, counter),
        "AwqTile": Path(__file__).with_name("AwqTile.lean").read_text(encoding="utf-8"),
    }
