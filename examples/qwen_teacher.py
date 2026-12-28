#!/usr/bin/env python3
"""Recompute complete greedy histories in Transformers and verify every vocabulary score."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file
import torch
import transformers
from transformers import AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import (Qwen2Config, Qwen2DecoderLayer, Qwen2RMSNorm,
                                                     Qwen2RotaryEmbedding)

import awq_capture as cap
import qwen_checkpoint as checkpoint
import qwen_data as data
import qwen_trace as trace
from qwen_records import CHECKER, inspect, read_json, read_scores
from qwen_transformers import dense


class Source:
    """Read the same immutable shards with Rust. The reference does not load an ONNX file."""
    def __init__(self, folder, opened):
        self.config = Qwen2Config(**read_json(folder / "config.json"))
        if not self.config.use_sliding_window:
            self.config.sliding_window = None
        self.config._attn_implementation = "eager"
        self.mapping = read_json(folder / cap.INDEX)["weight_map"]
        self.shards = {name: opened.enter_context(safe_open(folder / name, framework="np"))
                       for name in cap.SHARDS}
        for name, file in self.shards.items():
            if set(file.keys()) != {k for k, v in self.mapping.items() if v == name}:
                raise ValueError("Rust and the pinned index disagree")

    def tensor(self, name):
        return self.shards[self.mapping[name]].get_tensor(name)

    def rows(self, name, start, end):
        return self.shards[self.mapping[name]].get_slice(name)[start:end]

    def layer(self, i):
        prefix = f"model.layers.{i}."
        fields = {key[len(prefix):]: self.tensor(key) for key in self.mapping if key.startswith(prefix)}
        with torch.device("meta"):
            layer = Qwen2DecoderLayer(self.config, layer_idx=i)
        state = {key: torch.tensor(a, dtype=torch.float32) for key, a in fields.items()
                 if key.endswith((".bias", ".weight"))}
        for name in data.PROJECTIONS:
            state[name + ".weight"] = dense(fields, name)
        layer.load_state_dict(state, strict=True, assign=True)
        layer.eval()
        return layer, fields


def override_digit(op, fields, mode):
    """Independently change one dense coefficient or one group zero from signed source words."""
    key, row, col = trace.BIT_CONTROLS[mode]
    name = trace.FAULTS[mode]
    group = row // 128 if key == "qweight" else row
    rows = slice(row, row + 1) if key == "qweight" else slice(group * 128, (group + 1) * 128)
    lane = col % 8
    shift = 4 * [0, 4, 1, 5, 2, 6, 3, 7][lane]
    physical = 4 * lane
    words = torch.tensor(fields[name + ".qweight"][rows, col // 8])
    zp = int(fields[name + ".qzeros"][group, col // 8])
    scale = float(fields[name + ".scales"][group, col])
    original = op.weight[col, rows].clone()
    expected = (((words >> shift) & 15) - ((zp >> shift) & 15)) * scale
    if not torch.equal(original, expected):
        raise ValueError("dense and direct scale reconstruction differ")
    a = physical if key == "qweight" else shift
    b = physical if key == "qzeros" else shift
    op.weight[col, rows] = (((words >> a) & 15) - ((zp >> b) & 15)) * scale
    return col, rows, original


@torch.inference_mode()
def evaluate(source, cases):
    """Teacher force the complete prefixes using no KV cache and one dense block at a time."""
    cfg = source.config
    histories = [case.prompt + case.tokens[:-1] for case in cases]
    count = max(map(len, histories))
    distinct = {i for ids in histories for i in ids}
    embedding = {i: torch.tensor(source.rows(data.EMBED, i, i+1)[0], dtype=torch.float32)
                 for i in distinct}
    x = torch.zeros((len(cases), count, cfg.hidden_size))
    for row, ids in enumerate(histories):
        x[row, :len(ids)] = torch.stack([embedding[i] for i in ids])
    positions = torch.arange(count).reshape(1, count)
    rotary = Qwen2RotaryEmbedding(cfg)(x, positions)
    # Right-hand padding is invisible to every active query under this mask.
    mask = torch.full((1, 1, count, count), -torch.inf, dtype=torch.float32).triu(1)

    def run(layer, activations):
        return layer(activations, attention_mask=mask, position_ids=positions,
                     position_embeddings=rotary, use_cache=False)[0]

    for i in range(cfg.num_hidden_layers):
        layer, fields = source.layer(i)
        if i == 0 or (i == 27 and any(case.mode in trace.BIT_CONTROLS for case in cases)):
            result = torch.empty_like(x)
            for mode in dict.fromkeys(case.mode for case in cases):
                take = [k for k, case in enumerate(cases) if case.mode == mode]
                bit = mode in trace.BIT_CONTROLS
                if mode == "correct" or (bit and i == 0) or (not bit and i == 27):
                    result[take] = run(layer, x[take])
                elif bit:
                    op = layer.get_submodule(trace.FAULTS[mode])
                    col, rows, original = override_digit(op, fields, mode)
                    result[take] = run(layer, x[take])
                    op.weight[col, rows] = original
                    del op, original
                else:
                    name = trace.FAULTS[mode]
                    op = layer.get_submodule(name)
                    original = op.weight
                    op.weight = torch.nn.Parameter(dense(fields, name, naive=True), requires_grad=False)
                    result[take] = run(layer, x[take])
                    op.weight = original
                    del original, op
            x = result
            del result
        else:
            x = run(layer, x)
        del layer, fields
        if not torch.isfinite(x).all():
            raise ValueError(f"nonfinite hidden value in reference layer {i}")
        print(f"Transformers layer {i+1}/{cfg.num_hidden_layers}", file=sys.stderr, flush=True)
    norm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.load_state_dict({"weight": torch.tensor(source.tensor("model.norm.weight"), dtype=torch.float32)})
    last = torch.cat([x[i, len(c.prompt)-1:len(histories[i])] for i, c in enumerate(cases)])
    state = norm(last)
    logits = torch.empty((len(state), cfg.vocab_size), dtype=torch.float32)
    for start in range(0, cfg.vocab_size, 4096):
        stop = min(cfg.vocab_size, start + 4096)
        w = torch.tensor(source.rows("lm_head.weight", start, stop), dtype=torch.float32)
        logits[:, start:stop] = torch.nn.functional.linear(state, w)
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite reference logits")
    return np.split(logits.numpy(), np.cumsum([len(c.tokens) for c in cases[:-1]]))


def compare(case, reference, target):
    """The Lean checker verifies the complete logit arrays, not just the top-k log."""
    observed = read_scores(case)
    actual = observed["runtime"]
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError("invalid runtime or reference score shapes")
    diff = actual.astype(np.float64) - reference
    absolute = np.abs(diff).max()
    relative = np.linalg.norm(diff) / max(np.linalg.norm(reference.astype(np.float64)), 1e-20)
    top = np.argmax(reference, axis=-1)
    mismatch, = np.nonzero(top != np.array(case.tokens))
    path = target / case.file.name
    save_file(dict(observed, reference=reference), path)
    result = subprocess.run([CHECKER, "--trace", "--", path], capture_output=True,
                            encoding="utf-8", timeout=240)
    if result.returncode not in (0, 1) or result.stderr:
        raise RuntimeError(f"trace checker failed: {(result.stderr or result.stdout)[:300]}")
    report = json.loads(result.stdout)
    if report["ok"]:
        if (mismatch.size or not np.array_equal(top, [r["token"] for r in report["records"]])
                or report["checked_pairs"] != len(case.tokens) * trace.VOCAB
                or report["complete"] != (case.tokens[-1] in trace.STOP)):
            raise ValueError("trace checker and reference disagree on the winner or coverage")
    return {"request": case.request, "mode": case.mode, "sha256": trace.sha256(path),
            "max_abs": float(absolute), "relative_l2": float(relative),
            "mismatched_steps": mismatch.tolist(), "native": report}


def verify(folder, run, output, threads):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not 1 <= threads <= 8:
        raise ValueError("expected 1–8 CPU threads")
    if not CHECKER.is_file():
        raise ValueError("run lake build first")
    checkpoint.verify(folder)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    # AutoTokenizer also recognizes optional, unpinned files in its directory.
    with tempfile.TemporaryDirectory() as temp:
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(folder / name, Path(temp) / name)
        tokenizer = AutoTokenizer.from_pretrained(temp, local_files_only=True, trust_remote_code=False)
    info, cases = inspect(run, tokenizer)
    with ExitStack() as opened:
        source = Source(folder, opened)
        scores = evaluate(source, cases)
    output.mkdir(parents=True, mode=0o700)
    rows = []
    for case, ref in zip(cases, scores, strict=True):
        result = compare(case, ref, output)
        rows.append(result)
        print(f"Request {case.request}, {case.mode}: {len(case.tokens)} steps, "
              f"relative L2 {result['relative_l2']:.4e}, "
              f"mismatches {result['mismatched_steps']}, accepted {result['native']['ok']}", flush=True)
    checks = [row["native"] for row in rows]
    report = {"schema": "lean-safetensors/qwen-teacher-v1", "model": cap.MODEL, "revision": cap.REVISION,
              "torch": torch.__version__, "transformers": transformers.__version__, "threads": threads,
              "generation_sha256": trace.sha256(run / "generation.json"),
              "requests": len(info["requests"]), "variants": len(info["modes"]),
              "ok": all(x["ok"] for x in checks),
              "checked_pairs": sum(x.get("checked_pairs", 0) for x in checks),
              "steps": sum(len(c.tokens) for c in cases),
              "stable_steps": sum(x.get("stable_steps", 0) for x in checks),
              "completed": sum(x.get("complete", False) for x in checks), "rows": rows}
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True, help="pinned checkpoint directory")
    parser.add_argument("--run", type=Path, required=True, help="awq_generate.py result folder")
    parser.add_argument("--output", type=Path, required=True, help="new score witness folder")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        report = verify(args.local, args.run, args.output, args.threads)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Reference failed: {exc}") from None
    if not report["ok"]:
        raise SystemExit("A strict winner comparison failed. See verification.json for the rejected traces.")


if __name__ == "__main__":
    main()
