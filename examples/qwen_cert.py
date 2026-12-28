"""Emit a kernel-replayable exact 3584-term projection on recorded RMSNorm bits."""
import math
import numpy as np

from qwen_data import IDS, QUERY

COLUMN = 509
POSITION = 0
DOT_ROOTS = ["MeasuredQuery." + key for key in
             ("inputs", "buffers", "correct_dot", "naive_dot", "transport", "error_bound", "flip")]


def record(a):
    return "⟨" + ", ".join(map(str, np.ascontiguousarray(a).tobytes())) + "⟩"


def units(v):
    """An integer in units of 2^-149. All inputs are exact binary32 or binary16 values."""
    return int(math.ldexp(float(v), 149))


def exact(tensors, x, col, bad):
    total = units(tensors[QUERY + ".bias"][col]) * (1 << 149)
    slot = col % 8 if bad else (col % 8 // 2) + 4 * (col % 2)
    weights, zeros, scales = [tensors[QUERY + "." + key] for key in ("qweight", "qzeros", "scales")]
    for i, value in enumerate(x):
        q = (int(weights[i, col // 8]) >> (slot * 4)) & 15
        zero = (int(zeros[i // 128, col // 8]) >> (slot * 4)) & 15
        total += units(value) * (q - zero) * units(scales[i // 128, col])
    return total


def query(layer, good, bad, q, wrong, bias):
    """Extract actual raw input words, serialized target bytes and observed CPU results."""
    col, pos = COLUMN, POSITION
    if not np.array_equal(good["input_norm"].view("<u4"), bad["input_norm"].view("<u4")):
        raise ValueError("the two graphs did not receive the same measured RMSNorm activation")
    if not np.array_equal(q["scales"].view("<u4"), wrong["scales"].view("<u4")):
        raise ValueError("the negative control changed a scale")
    t = layer.tensors
    x = good["input_norm"][pos]
    xbits = x.view("<u4")
    w = t[QUERY + ".qweight"][:, col // 8]
    z = t[QUERY + ".qzeros"][:, col // 8]
    s = t[QUERY + ".scales"][:, col]
    qb = q["scales"][col].view("<u4")
    y, y_bad = good["q"][pos, col], bad["q"][pos, col]
    correct = exact(t, x, col, False)
    naive = exact(t, x, col, True)
    metrics = {"token_position": pos, "token_id": IDS[pos], "output": col, "terms": len(x),
               "correct": float(y), "naive": float(y_bad),
               "exact_correct_rounded_to_f64": correct / 2**298,
               "exact_naive_rounded_to_f64": naive / 2**298,
               "correct_abs_error": abs(units(y) * 2**149 - correct) / 2**298,
               "naive_abs_error": abs(units(y_bad) * 2**149 - naive) / 2**298}
    lines = ["import SafeTensors.AWQActivation", "", "open SafeTensors.AWQ SafeTensors.AWQ.Activation",
             "namespace MeasuredQuery", "set_option maxRecDepth 8192",
             "set_option maxHeartbeats 80000000", ""]
    for g in range(len(z)):
        rows = []
        for i in range(64):
            a = 128 * g + 2 * i
            rows.append(f"    ⟨{xbits[a]}, {xbits[a+1]}, {record(w[a])}, {record(w[a+1])}, "
                        f"{q['B'][col, g, i]}, {wrong['B'][col, g, i]}⟩")
        lines += [f"def group{g} : Batch :=", f"  ⟨{record(z[g])}, {record(s[g])}, {qb[g]}, "
                  f"{q['zeros'][col,g//2]}, {wrong['zeros'][col,g//2]}, [",
                  ",\n".join(rows) + "]⟩", ""]
    groups = ", ".join(f"group{i}" for i in range(len(z)))
    lines += [f"def probe : Probe := ⟨{col % 8}, {bias[col].view('<u4')}, [{groups}],",
              f"  {y.view('<u4')}, {y_bad.view('<u4')}⟩", "",
              "theorem inputs : probe.batches.length * 128 = 3584 ∧",
              "    8 * 63 + probe.lane.val = 509 ∧",
              f"    Half.normal {record(t[QUERY + '.bias'][col])} = true ∧",
              f"    Half.widen {record(t[QUERY + '.bias'][col])} = probe.bias := by decide +kernel", "",
              "theorem buffers : probe.check = true := by decide +kernel", "",
              "-- Exact dot products including bias, in units of 2^-298.",
              f"theorem correct_dot : probe.source false = {correct} := by decide +kernel",
              f"theorem naive_dot : probe.source true = {naive} := by decide +kernel", "",
              "theorem transport (bad : Bool) : probe.converted bad = probe.source bad :=",
              "  Probe.preserved buffers bad", "",
              "theorem error_bound : close probe.actual (probe.converted false) ∧",
              "    close probe.naive (probe.converted true) := by",
              "  rw [transport, transport, correct_dot, naive_dot]",
              "  decide +kernel", "",
              "theorem flip :",
              "    20 * 2^298 < probe.converted false ∧ probe.converted true < -19 * 2^298 ∧",
              "    20 * 2^149 < units32 probe.actual ∧ units32 probe.naive < -19 * 2^149 := by",
              "  rw [transport, transport, correct_dot, naive_dot]",
              "  decide +kernel", "",
              "#print axioms buffers", "#print axioms error_bound", "#print axioms flip",
              "end MeasuredQuery", ""]
    return "\n".join(lines), metrics


def layout(layer):
    """Bind every decoder tensor and each embedding request to the original shard."""
    from certify import descriptor
    from qwen_data import EMBED, PREFIX, SPANS
    items = layer.capture.report["tensors"]
    positions = {t["name"]: i for i, t in enumerate(items)}
    active = [items[positions[EMBED]], *layer.descriptors.values()]
    names, spans, roots = {}, {"I32": [], "F16": []}, []
    code = ["import Checkpoint", "", "open SafeTensors SafeTensors.AWQ CertifiedCheckpoint",
            "namespace Decoder", "set_option maxRecDepth 8192", ""]
    for i, item in enumerate(active):
        name = f"tensor{i}"
        key = item["name"]
        names[key.removeprefix(PREFIX)] = name
        code += [f"def {name} : Tensor := {descriptor(item)}",
                 f"theorem member{i} : {name} ∈ shard1.file.tensors :=",
                 f"  List.mem_of_getElem (l := shard1.file.tensors) (i := {positions[key]})"
                 " (h := by decide +kernel) rfl", ""]
        if key == EMBED:
            requests = [(f"token{n}", token, 1, lo, lo + 7168)
                        for n, (token, lo) in enumerate(zip(IDS, layer.offsets, strict=True))]
        else:
            spans[item["dtype"]].append(name)
            requests = [(f"read{i}", 0, item["shape"][0], *item["file_offsets"])]
        for root, start, count, lo, end in requests:
            base = item["file_offsets"][0]
            code += [f"theorem {root} :",
                     f"    ({name}.name, shard1.filename) ∈ manifest.weights ∧",
                     f"    ∀ pos, {lo} ≤ pos → pos ≤ {end-1} → shard1.file.owner? pos = some {name} :=",
                     f"  Shards.row_owners checked (.head _) member{i}",
                     f"    (s := ⟨{(lo-base)*8},{(end-base)*8}⟩) (start := {start}) (count := {count}) rfl rfl",
                     ""]
            roots.append(root)
    base = layer.capture.report["shards"][0]["header_bytes"] + 8
    for name, endpoints in SPANS.items():
        tag = name.split(".")[0]
        lo, end = endpoints
        code += [f"theorem {tag}_run :",
                 f"    scan {lo-base} {end-base} [{', '.join(spans[tag.upper()])}] = none := by",
                 "  decide +kernel", ""]
        roots.append(tag + "_run")
    code += ["def projection : Projection shard1.file 28 448 where"]
    for field, suffix in (("weight", "qweight"), ("zero", "qzeros"), ("scale", "scales")):
        tag = names[QUERY + "." + suffix]
        code += [f"  {field} := {tag}", f"  {field}_mem := member{tag[6:]}",
                 f"  {field}_dtype := rfl", f"  {field}_shape := rfl"]
    code += ["", "end Decoder", ""]
    return "\n".join(code), ["Decoder." + name for name in roots]


def sources(layer, probe):
    import certify
    layout_source, roots = layout(layer)
    bridge = """
open SafeTensors SafeTensors.AWQ CertifiedCheckpoint Decoder

namespace MeasuredQuery
theorem addresses (g : Fin 28) (k : K) :
    Cell shard1.file projection.weight (input g.val k) 63 4
      (110106432 + (input g.val k * 448 + 63) * 4) ∧
    Cell shard1.file projection.zero g.val 63 4
      (116528960 + (g.val * 448 + 63) * 4) ∧
    Cell shard1.file projection.scale g.val 509 2
      (3911899968 + (g.val * 3584 + 509) * 2) := by
  have hz := projection.zero_cell g 63 k
  have hs := projection.scale_cell g 63 k probe.lane
  rw [group_input] at hz hs
  exact ⟨projection.weight_cell g 63 k, hz, hs⟩

#print axioms addresses
end MeasuredQuery
"""
    files = {"Checkpoint": certify.source(layer.capture.report), "LayerLayout": layout_source,
             "MeasuredQuery": "import LayerLayout\n" + probe + bridge}
    inventory = ["CertifiedCheckpoint." + n for n in
                 ("checked", "layout1", "layout2", "inventory", "total", "statistics")]
    return files, inventory + roots + DOT_ROOTS + ["MeasuredQuery.addresses"]
