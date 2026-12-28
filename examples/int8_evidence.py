"""Emit fixed Lean declarations using only bounded numeric evidence."""
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(x):
    require(type(x) in (float, int) and abs(x) <= 3.4028234663852886e38, "expected a binary32 value")
    v = struct.pack("<f", x)
    require(struct.unpack("<f", v)[0] == x, "expected a binary32 value")
    return int.from_bytes(v, "little")


def activation_source(bridge):
    scale = numeric(bridge["down_scale"])
    zero = bridge["down_zero"]
    before, after = map(numeric, bridge["down_inputs"])
    require(type(zero) is int and 0 <= zero < 256 and bridge["down_location"] == [0, 19, 4679] and
            bridge["down_codes"] == [110, 109] and bridge["up_zero"] == 154,
            "expected the recorded two-projection example")
    return f"""def before : Activation := ⟨{before}, {scale}, {zero}, 110⟩
def after : Activation := ⟨{after}, {scale}, {zero}, 109⟩

theorem codes : before.Correct ∧ after.Correct :=
  ⟨before.correct (by decide +kernel), after.correct (by decide +kernel)⟩
"""


def natural(value, limit):
    require(type(value) is int and 0 <= value < limit, f"expected integer below {limit}")
    return value


def profiles(report):
    columns = ["name", "peak", "scale", "values", "unsafe_pairs", "ties", "half_peaks",
               "ideal", "division64", "reciprocal32", "ties_away"]
    require(report["schema"] == "lean-safetensors/qwen-int8-v1" and
            report["matrix_columns"] == columns and len(report["matrices"]) == 168,
            "expected the Qwen INT8 projection inventory")
    widths = {"self_attn.q": 896 * 896, "self_attn.k": 896 * 128, "self_attn.v": 896 * 128,
              "self_attn.o": 896 * 896, "mlp.up": 896 * 4864, "mlp.down": 896 * 4864,
              "mlp.gate": 896 * 4864}
    names = {f"model.layers.{i}.{projection}_proj.weight": size
             for i in range(24) for projection, size in widths.items()}
    rows = {}
    for fields in report["matrices"]:
        r = dict(zip(columns, fields, strict=True))
        name = r["name"]
        require(name in names and name not in rows and natural(r["values"], 4_400_000) == names[name],
                "unexpected matrix or length")
        natural(r["peak"], 32640)
        natural(r["scale"], 0x7F800000)
        for key in columns[4:]:
            natural(r[key], r["values"] + 1)
        rows[name] = r
    for field in ("half_peaks", "ties", "unsafe_pairs"):
        require(sum(r[field] for r in rows.values()) == report["summary"][field], "total differs")
    for key in ("ideal", "division64", "reciprocal32", "ties_away"):
        require(report["counterfactuals"][key] ==
                {"bytes": sum(r[key] for r in rows.values()),
                 "matrices": sum(r[key] != 0 for r in rows.values())}, "inconsistent alternatives")
    return rows


def render_row(r):
    keys = ("peak", "scale", "half_peaks", "ties", "ideal", "division64", "reciprocal32")
    return "⟨" + ", ".join(str(natural(r[k], 2**31)) for k in keys) + "⟩"


def declarations(rows):
    rendered = ",\n  ".join(render_row(r) for r in rows.values())
    return f"""def projections : List Summary := [
  {rendered}]

theorem valid : projections.all Summary.check = true := by decide +kernel

theorem scales : ∀ s ∈ projections, s.Correct :=
  fun s h => s.correct (List.all_eq_true.mp valid s h)

theorem away (s : Summary) (mem : s ∈ projections) (w a b c d i j : Nat)
    (order : absolute w ≤ absolute s.peak)
    (x : Boundary.Close (magnitude w) (magnitude s.peak) a b)
    (y : Boundary.Close (magnitude w) (magnitude s.peak) c d)
    (left : inside id a b i = true) (right : inside id c d j = true)
    (low : i ≤ 127) (high : j ≤ 127) (other : 2 * magnitude w ≠ magnitude s.peak) :
    i = j :=
  s.outside (List.all_eq_true.mp valid s mem) order x y left right low high other

theorem totals :
    projections.length = 168 ∧ (projections.map Summary.frequency).sum = 1075 ∧
    (projections.map Summary.ties).sum = 826 ∧
    (projections.map Summary.ideal).sum = 130 ∧
    (projections.map Summary.division64).sum = 316 ∧
    (projections.map Summary.reciprocal).sum = 102 := by decide +kernel
"""
