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
    require(type(report["matrices"]) is list, "expected a list of matrices")
    for fields in report["matrices"]:
        require(type(fields) is list and len(fields) == len(columns), "invalid matrix row")
        r = dict(zip(columns, fields, strict=True))
        name = r["name"]
        require(name in names and name not in rows and natural(r["values"], 4_400_000) == names[name],
                "unexpected matrix or length")
        natural(r["peak"], 32640)
        natural(r["scale"], 0x7F800000)
        for key in columns[4:]:
            natural(r[key], r["values"] + 1)
        rows[name] = r
    return rows


def render_row(r):
    keys = ("peak", "scale", "half_peaks", "ties", "ideal", "division64", "reciprocal32")
    return "⟨" + ", ".join(str(natural(r[k], 2**31)) for k in keys) + "⟩"


def declarations(rows):
    rendered = ",\n  ".join(render_row(r) for r in rows.values())
    totals = {k: sum(r[k] for r in rows.values()) for k in
              ["half_peaks", "ties", "ideal", "division64", "reciprocal32"]}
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

theorem sampled_precision :
    projections.all (fun s => decide (s.denominator64 s.v = unit64 ∧
      s.Accurate s.half ∧ s.Accurate (s.half + 32768))) = true := by decide +kernel

theorem changes (s : Summary) (mem : s ∈ projections) (words : List Nat)
    (frequency : Policy.frequency s.peak words = s.frequency)
    (good : ∀ w ∈ words, s.Accurate w) :
    s.division32.differences s.direct words = s.ideal ∧
    s.division32.differences s.wide words = s.division64 ∧
    s.division32.differences s.reciprocal32 words = s.reciprocal :=
  s.changes (List.all_eq_true.mp valid s mem)
    (of_decide_eq_true (List.all_eq_true.mp sampled_precision s mem)).1 words frequency good

theorem changes_if_covered (s : Summary) (mem : s ∈ projections)
    (coverage : Summary.covers s.peak s.scale = true) (words : List Nat)
    (frequency : Policy.frequency s.peak words = s.frequency)
    (bounds : ∀ w ∈ words, w < 65536 ∧ absolute w ≤ s.peak) :
    s.division32.differences s.direct words = s.ideal ∧
    s.division32.differences s.wide words = s.division64 ∧
    s.division32.differences s.reciprocal32 words = s.reciprocal :=
  s.changes_of_coverage (List.all_eq_true.mp valid s mem)
    (of_decide_eq_true (List.all_eq_true.mp sampled_precision s mem)).1 coverage words frequency bounds

theorem totals :
    projections.length = 168 ∧ (projections.map Summary.frequency).sum = {totals["half_peaks"]} ∧
    (projections.map Summary.ties).sum = {totals["ties"]} ∧
    (projections.map Summary.ideal).sum = {totals["ideal"]} ∧
    (projections.map Summary.division64).sum = {totals["division64"]} ∧
    (projections.map Summary.reciprocal).sum = {totals["reciprocal32"]} := by decide +kernel
"""


def selected_source(rows, event, bridge):
    """Use only already validated numeric fields in the generated Lean terms."""
    index = list(rows).index(event["name"])
    sample = render_row(rows[event["name"]])
    w, channel = event["bf16"], event["input"]
    moved, output = event["reordered_input"], event["output"]
    value, (old, new) = bridge["position_19"]["activation"], bridge["position_19"]["up"]
    return f"""def focus : Summary := {sample}
def bits : Nat := {w}
def observed : Observation := ⟨{value}, ({old}), ({new})⟩

theorem indexed : projections[{index}]? = some focus := rfl

theorem location :
    {event["peak"][0]} < (4864 : Nat) ∧ {event["peak"][1]} < (896 : Nat) ∧
    32288 + 289703680 + 2 * ({output} * 896 + {channel}) = ({event["source_byte"]} : Nat) ∧
    {event["initializer_start"]} + {channel} * 4864 + {output} = ({event["graph_byte"]} : Nat) ∧
    {event["reordered_start"]} + {moved} * 4864 + {output} = ({event["reordered_byte"]} : Nat) :=
  by decide +kernel

theorem selected :
    focus.Accurate bits ∧ 2 * magnitude bits = magnitude focus.peak ∧
    focus.scale = {event["scale"]} ∧ focus.p.quotient bits = {event["abs_quotient"]} ∧
    decode (focus.division32.byte bits) = ({event["export"]} : Int) ∧
    decode (focus.direct.byte bits) = ({event["ideal"]} : Int) ∧
    focus.division32.byte bits ^^^ focus.direct.byte bits = 1 ∧ observed.up = true :=
  by decide +kernel

theorem observed_delta (x a b : Fin 896 → Int)
    (seen : x {channel} = observed.value)
    (old : a {channel} = decode (focus.division32.byte bits))
    (new : b {channel} = decode (focus.direct.byte bits))
    (same : ∀ j, j ≠ {channel} → b j = a j) :
    dot x b {bridge["up_zero"]} - dot x a {bridge["up_zero"]} = observed.after - observed.before := by
  rw [change_weight _ _ _ _ {channel} same, seen, old, new]
  decide +kernel
"""
