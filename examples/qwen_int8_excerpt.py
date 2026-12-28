#!/usr/bin/env python3
"""Recheck all 168 exported scales and the published INT8 rounding examples without any weights."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import certify
from int8_evidence import activation_source, declarations, natural, numeric, profiles, require

DOCS = Path(__file__).resolve().parents[1] / "docs"
TITLE = "PublishedINT8"


def unique(pairs):
    values = dict(pairs)
    require(len(values) == len(pairs), "duplicate report field")
    return values


def load_reports():
    return [json.loads((DOCS / name).read_bytes(), object_pairs_hook=unique)
            for name in ("qwen-int8.json", "qwen-rounding.json")]


def path_source(record, index):
    tokens = record["tokens"]
    require(1 <= len(tokens) <= 32 and len(record["first_scores"]) == 3, "expected a bounded trace")
    ids = [natural(t, 151936) for t in tokens]
    words = [numeric(x) for x in record["first_scores"]]
    require(ids[0] == [785, 1, 2304][index], "unexpected first choice")
    name = f"branch{index}"
    return f"""def {name} : List Nat := {ids}
theorem {name}_checked :
    {name}.head? = some {ids[0]} ∧ {name}.getLast? = some 151645 ∧
    {name}.dropLast.all (fun t => !stop t) = true ∧
    {words}.all finite32 = true ∧
    units32 {words[(index+1)%3]} < units32 {words[index]} ∧
    units32 {words[(index+2)%3]} < units32 {words[index]} := by decide +kernel
"""


def sources(inventory, decode):
    rows = profiles(inventory)
    event = inventory["focus"]
    require((inventory["source"]["sha256"], inventory["export"]["sha256"], inventory["reordered"]["sha256"]) ==
            ("fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
             "41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100",
             "f61d60c24759a3e10e814e873fc44601f9364bf41fc06cec486ac2285a127ef6"),
            "expected the three pinned fingerprints")
    require(decode["schema"] == "lean-safetensors/qwen-int8-decode-v1" and
            decode["modes"]["export"]["graph_sha256"] == inventory["export"]["sha256"] and
            decode["modes"]["export"]["reordered_sha256"] == inventory["reordered"]["sha256"],
            "inconsistent graph fingerprints")
    require((event["name"], event["output"], event["input"], event["reordered_input"], event["bf16"],
             rows[event["name"]]["peak"], event["scale"], event["abs_quotient"], event["ideal"],
             event["export"], event["source_byte"], event["graph_byte"], event["reordered_byte"]) ==
            ("model.layers.0.mlp.up_proj.weight", 4679, 485, 517, 0xBE0F, 0x3E8F, 0x3B102041,
             0x427DFFFF, -64, -63, 298121706, 162572708, 162754881), "unexpected rounding event")
    modes = [decode["modes"][k] for k in ("export", "one_bit", "ideal")]
    require(sum(len(v["tokens"]) for v in modes) == decode["compared_steps"] == 50,
            "unexpected example lengths")
    bridge = decode["bridge"]
    require(bridge["position_19"] == {"activation": 143, "up": [-1746, -1735]}, "wrong up projection")
    paths = "\n".join(path_source(m, i) for i, m in enumerate(modes))
    source = f"""import SafeTensors.BF16Half
import SafeTensors.BF16Evidence
import SafeTensors.AWQGeneration
namespace {TITLE}
open SafeTensors.BF16 SafeTensors.BF16.Train SafeTensors.AWQ SafeTensors.AWQ.Greedy
set_option maxRecDepth 8192
set_option maxHeartbeats 80000000

{declarations(rows)}
{activation_source(bridge)}
theorem selected : (Observation.mk 143 (-1746) (-1735)).up = true := by decide +kernel

{paths}
#print axioms away
#print axioms codes
end {TITLE}
"""
    names = ["valid", "scales", "away", "totals", "codes", "selected",
             "branch0_checked", "branch1_checked", "branch2_checked"]
    roots = [TITLE + "." + name for name in names]
    roots += ["SafeTensors.BF16.Train." + name for name in
              ("rounding", "positions", "repaired", "up_delta", "down_delta")]
    return {TITLE: source}, roots


def run(output=None):
    if output is not None and output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    files, roots = sources(*load_reports())
    with redirect_stdout(sys.stderr):
        count = certify.verify(files, roots)
    result = {"schema": "lean-safetensors/int8-excerpt-v1", "matrices": 168, "half_peaks": 1075,
              "binary32_ties": 826, "ideal_differences": 130, "division64_differences": 316,
              "reciprocal32_differences": 102, "choices": [785, 1, 2304], "activation": [110, 109],
              "roots": len(roots), "declarations": count, "source_sha256": hashlib.sha256(
                  files[TITLE].encode()).hexdigest(),
              "scope": "Recorded peaks, frequencies and selected scalars. Full matrix and logit checks run separately."}
    if output is not None:
        output.mkdir(parents=True)
        (output / f"{TITLE}.lean").write_text(files[TITLE], encoding="utf-8")
        (output / "excerpt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="new directory for the checked public source")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    try:
        summary = run(args.output)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        raise SystemExit(f"Excerpt check failed: {exc}") from None
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("Checked 168 scales and 1,075 supplied half-peak positions.")
        print("Removing both binary32 roundings changes 130 codes. F64 division changes 316.")
        print("F32 reciprocal multiplication changes 102. The recorded activation changes from 110 to 109.")
        print(summary["scope"])


if __name__ == "__main__":
    main()
