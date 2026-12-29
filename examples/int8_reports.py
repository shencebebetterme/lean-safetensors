"""Cross-check the two public INT8 records without loading model data."""
import json
import math
import re
import struct

from int8_evidence import natural, numeric, profiles, require
from int8_pins import ORDERS, PINS, REORDERED

MODES = ("export", "one_bit", "ideal")
VOCAB = 151936
CHOICES = (785, 1, 2304)


def keys(obj, expected, name):
    require(type(obj) is dict and set(obj) == set(expected.split()), f"wrong fields in {name}")


def same(obj, expected, name):
    """Keep booleans and floats distinct from integers in structural comparisons."""
    require(json.dumps(obj, sort_keys=True) == json.dumps(expected, sort_keys=True),
            f"inconsistent {name}")


def digest(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256 field")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def half_peak(row):
    """Independent host replay for diagnostics. Lean checks exact midpoint arithmetic."""
    peak = row["peak"]
    name = row["name"]
    require(256 <= peak < 32640, f"{name}: unsupported peak")
    value = struct.unpack("<f", struct.pack("<I", peak << 16))[0]
    scale = f32(value / 127)
    require(numeric(scale) == row["scale"], f"{name}: scale mismatch")
    half = value / 2
    q = f32(half / scale)
    deployed = round(q)
    alternatives = {"ideal": 64, "division64": round(half / scale),
                    "reciprocal32": round(f32(half * f32(1 / scale))),
                    "ties_away": math.floor(q + 0.5)}
    count = row["half_peaks"]
    require(row["ties"] == (count if q == 63.5 else 0), f"{name}: tie count mismatch")
    for key, alternative in alternatives.items():
        require(row[key] == (count if deployed != alternative else 0), f"{name}: {key} count mismatch")


def inventory(report):
    keys(report, "schema source export quantizer reordered summary counterfactuals focus "
         "matrix_columns matrices", "inventory")
    for key, filename in (("source", "model.safetensors"), ("export", "model_int8.onnx")):
        model, revision, _, size, sha = PINS[filename]
        same(report[key], dict(model=model, revision=revision, bytes=size, sha256=sha), key)
    require(report["quantizer"] == "onnxruntime 1.24.4", "unexpected quantizer")
    orders = [dict(width=w, gathers=n, moved=m, sha256=ORDERS[w])
              for w, n, m in [(896, 72, 335), (4864, 24, 19)]]
    same(report["reordered"], dict(gathers=96, orders=orders, sha256=REORDERED), "reordered layout")
    rows = profiles(report)
    for row in rows.values():
        half_peak(row)
    targets = dict(I8=sum(r["values"] for r in rows.values()), U8=VOCAB * 896,
                   F32=24 * (3 * 896 + 2 * 128) + 896)
    stats = report["summary"]
    errors = stats["relative_error_ceiling_2pow32"]
    keys(errors, "division32 division64 reciprocal32", "error bounds")
    for bound in errors.values():
        natural(bound, 2**16 + 1)
    distinct = natural(stats["distinct_per_matrix"], len(rows) * 65536 + 1)
    require(distinct >= len(rows), "missing per-matrix observations")
    totals = {k: sum(r[k] for r in rows.values()) for k in ("half_peaks", "ties", "unsafe_pairs")}
    same(stats, dict(tensors=290, values=sum(targets.values()), by_target=targets, projections=len(rows),
                     reordered_projections=len(rows), reordered_unsafe_pairs=0, distinct_per_matrix=distinct,
                     relative_error_ceiling_2pow32=errors, ideal_ties=totals["half_peaks"], **totals),
         "projection totals")
    same(report["counterfactuals"], {
        k: dict(bytes=sum(r[k] for r in rows.values()), matrices=sum(r[k] != 0 for r in rows.values()))
        for k in ("ideal", "division64", "reciprocal32", "ties_away")}, "counterfactual counts")

    event = report["focus"]
    focus = rows["model.layers.0.mlp.up_proj.weight"]
    require(focus["peak"] == 0x3e8f and focus["ideal"] > 0, "missing selected half peak")
    same(event, dict(name=focus["name"], output=4679, input=485, source_byte=298121706, bf16=0xbe0f,
                     peak=[2751, 601], scale=focus["scale"], abs_quotient=0x427dffff,
                     export=-63, ideal=-64, initializer_start=160208989, graph_byte=162572708,
                     reordered_input=517, reordered_start=160235514, reordered_byte=162754881),
         "selected rounding event")
    return rows


def decode(report, manifest):
    keys(report, "schema prompt input_ids system runtime threads provider optimization vocabulary "
         "modes bridge both_interventions compared_steps", "decode")
    require(report["schema"] == "lean-safetensors/qwen-int8-decode-v1" and
            report["runtime"] == "1.24.4" and report["provider"] == "CPUExecutionProvider"
            and report["optimization"] == "ORT_DISABLE_ALL" and report["both_interventions"] is True,
            "unexpected recording or intervention")
    same(report["threads"], 4, "CPU thread count")
    same(report["vocabulary"], VOCAB, "vocabulary")
    ids = report["input_ids"]
    require(type(ids) is list and len(ids) == 39 and
            all(type(i) is int and 0 <= i < VOCAB for i in ids), "invalid prompt IDs")
    require(type(report["prompt"]) is str and report["prompt"] and type(report["system"]) is str,
            "invalid prompt")
    keys(report["modes"], " ".join(MODES), "modes")
    modes = [report["modes"][key] for key in MODES]
    require(modes[0]["graph_sha256"] == manifest["export"]["sha256"] and
            modes[0]["reordered_sha256"] == manifest["reordered"]["sha256"], "wrong export layout")
    edits = [0, 1, manifest["counterfactuals"]["ideal"]["bytes"]]
    for i, mode in enumerate(modes):
        name = MODES[i]
        keys(mode, "tokens minimum_gap outputs_sha256 scores_sha256 prefill_sha256 text changed_bytes "
             "graph_sha256 reordered_sha256 first_scores", name)
        for k in ("graph", "reordered", "outputs", "scores", "prefill"):
            digest(mode[k + "_sha256"])
        same(mode["changed_bytes"], edits[i], f"{name} edit count")
        tokens, scores = mode["tokens"], mode["first_scores"]
        require(type(tokens) is list and 1 <= len(tokens) <= 32 and type(mode["text"]) is str and
                type(scores) is list and len(scores) == 3, f"{name}: invalid trace")
        for token in tokens:
            natural(token, VOCAB)
        require(tokens[0] == CHOICES[i] and tokens[-1] == 151645 and
                all(t not in (151643, 151645) for t in tokens[:-1]), f"{name}: invalid token path")
        for score in scores:
            numeric(score)
        gap = mode["minimum_gap"]
        require(type(gap) in (int, float) and 0 < gap <= min(scores[i] - s for j, s in enumerate(scores)
                                                          if i != j), f"{name}: wrong first scores or gap")
    for field in ("graph_sha256", "reordered_sha256", "scores_sha256"):
        require(len({m[field] for m in modes}) == 3, f"conflicting {field}")
    same(report["compared_steps"], sum(len(m["tokens"]) for m in modes), "step count")

    bridge = report["bridge"]
    keys(bridge, "up_zero up_changed up_max_delta down_location down_inputs down_scale down_zero "
         "down_codes down_changed position_19 changed_prefill_logits prefill_logits activation_checks "
         "hidden_size hidden evidence_sha256", "activation bridge")
    digest(bridge["evidence_sha256"])
    same(bridge["position_19"], dict(activation=143, up=[-1746, -1735]), "up projection")
    same(bridge["down_location"], [0, 19, manifest["focus"]["output"]], "down location")
    same(bridge["down_codes"], [110, 109], "down codes")
    for key, expected in [("up_zero", 154), ("up_changed", len(ids)), ("up_max_delta", 22),
                          ("activation_checks", len(ids) * 4864), ("hidden_size", len(ids) * 896),
                          ("prefill_logits", len(ids) * VOCAB)]:
        same(bridge[key], expected, key)
    require(0 < natural(bridge["down_changed"], 897) and
            0 < natural(bridge["changed_prefill_logits"], bridge["prefill_logits"] + 1),
            "invalid downstream counts")
    require(type(bridge["hidden"]) is list and len(bridge["hidden"]) == 24, "missing hidden states")
    for i, hidden in enumerate(bridge["hidden"]):
        keys(hidden, "layer changed max_abs", "hidden layer")
        same(hidden["layer"], i, "layer order")
        natural(hidden["changed"], bridge["hidden_size"] + 1)
        require(type(hidden["max_abs"]) in (int, float) and 0 <= hidden["max_abs"] < math.inf,
                "invalid hidden delta")
    return modes
