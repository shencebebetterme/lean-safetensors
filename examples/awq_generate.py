#!/usr/bin/env python3
"""Verify every AWQ matrix of the pinned 7B checkpoint and greedily decode real chat requests."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import save_file

import awq_capture as cap
import qwen_checkpoint as checkpoint
import qwen_model as model
import qwen_trace as trace


def generate(engine, tokenizer, modes, ids, i, limit, folder):
    results = {mode: [] for mode in modes}
    selected = {mode: [] for mode in modes}
    for logits, choices, active in engine.stream(ids, limit):
        for j, mode in enumerate(modes):
            if active[j]:
                results[mode].append(logits[j].copy())
                selected[mode].append(int(choices[j]))
    summaries = {}
    for mode in modes:
        scores = np.stack(results[mode])
        tokens, runners, gap = trace.top(scores)
        values = selected[mode]
        if values != tokens.tolist() or any(token in trace.STOP for token in values[:-1]):
            raise ValueError("inconsistent token trace")
        target = folder / trace.filename(i, mode)
        save_file({"runtime": scores, "tokens": tokens.astype("<u4")[:, None],
                   "runners": runners.astype("<u4")[:, None]}, target)
        summaries[mode] = {"token_ids": values,
                           "text": tokenizer.decode(values, skip_special_tokens=True),
                           "complete": values[-1] in trace.STOP,
                           "min_top1_gap": float(gap.min()), "sha256": trace.sha256(target)}
    return summaries


def run(folder, output, prompts, modes, limit, threads):
    if not 1 <= len(prompts) <= trace.MAX_PROMPTS or not 1 <= limit <= trace.MAX_STEPS:
        raise ValueError(f"expected 1–{trace.MAX_PROMPTS} requests and 1–{trace.MAX_STEPS} new tokens")
    if not 1 <= threads <= 8 or not 1 <= len(modes) <= trace.MAX_MODES:
        raise ValueError("expected 1–8 CPU threads and up to four controls")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    weights = model.Weights(folder)
    requests = [{"prompt": p, "input_ids": weights.ids(p)} for p in prompts]
    start = time.monotonic()
    engine, plan = model.build(weights, modes, threads)
    if plan["projection_count"] != 196 or plan["checked_coefficients"] != 6_525_288_448:
        raise ValueError("expected every matrix in 28 complete decoder layers")
    print(f"All 196 matrices checked in {time.monotonic()-start:.1f} s", file=sys.stderr, flush=True)
    output.mkdir(parents=True, mode=0o700)
    manifest = output / "matrices.json"
    manifest.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    for i, req in enumerate(requests):
        req["modes"] = generate(engine, weights.tokenizer, modes, req["input_ids"], i, limit, output)
        if engine.probe:
            path = output / f"prefill-{i}.safetensors"
            save_file({mode + "." + key: a for mode, fields in zip(modes, engine.probe, strict=True)
                       for key, a in fields.items()}, path)
            req["probe_sha256"] = trace.sha256(path)
        for mode, case in req["modes"].items():
            why = "EOS" if case["complete"] else "LIMIT"
            print(f"Request {i}, {mode}, {why}: {case['text']!r}", flush=True)
    info = {"schema": "lean-safetensors/qwen-generation-v1",
            "model": cap.MODEL, "revision": cap.REVISION, "file_bytes": weights.nbytes,
            "checkpoint_sha256": {name: v[1] for name, v in checkpoint.PINS.items()},
            "matrices_sha256": trace.sha256(manifest),
            "projection_count": plan["projection_count"],
            "checked_coefficients": plan["checked_coefficients"],
            "runtime": {"provider": "CPUExecutionProvider", "onnxruntime": ort.__version__,
                        "onnx": onnx.__version__, "dtype": "F32", "threads": threads,
                        "operator": "com.microsoft::MatMulNBits", "bits": 4, "block_size": 128},
            "max_new_tokens": limit, "decoding": "greedy", "stop_ids": sorted(trace.STOP),
            "modes": modes, "requests": requests}
    (output / "generation.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True, help="pinned folder from qwen_checkpoint.py")
    parser.add_argument("--output", type=Path, required=True, help="new directory for logits and reports")
    messages = parser.add_mutually_exclusive_group()
    messages.add_argument("--prompt", action="append", help="one user message, repeat up to four times")
    messages.add_argument("--demo", action="store_true", help="four example requests and four packing controls")
    messages.add_argument("--bit-demo", action="store_true", help="two one-bit controls and three prompts")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--no-control", action="store_true", help="only run the validated conversion")
    controls.add_argument("--control", action="append", choices=list(trace.FAULTS),
                          help="inject one local packing error per control, default q_order and o_order")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if (args.demo or args.bit_demo) and (args.no_control or args.control):
        parser.error("the selected demo already specifies the controls")
    if args.bit_demo:
        modes, prompts = list(trace.BIT_MODES), list(trace.BIT_PROMPTS)
    elif args.demo:
        modes, prompts = list(trace.EXAMPLE_MODES), list(trace.EXAMPLE_PROMPTS)
    else:
        modes = ["correct"] if args.no_control else ["correct", *(args.control or ["q_order", "o_order"])]
        prompts = args.prompt or [trace.DEFAULT_PROMPT]
    try:
        run(args.local, args.output, prompts, modes, args.max_new_tokens, args.threads)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Generation failed: {exc}") from None


if __name__ == "__main__":
    main()
