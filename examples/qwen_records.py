"""Bounded shared readers for the generated local traces and their reports."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load

import awq_capture as cap
import qwen_checkpoint as checkpoint
import qwen_data as data
import qwen_trace as trace

CHECKER = Path(__file__).resolve().parents[1] / ".lake/build/bin/awq-check"


@dataclass(frozen=True)
class Case:
    request: int
    mode: str
    prompt: list
    tokens: list
    file: Path
    digest: str


UNBOUND = object()
SHAPES = dict(zip(data.PROJECTIONS, ((3584, 3584), (3584, 512), (3584, 512), (3584, 3584),
                                      (3584, 18944), (3584, 18944), (18944, 3584)), strict=True))


def unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate report key")
    return out


def read_raw(path, limit, digest=UNBOUND):
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"oversized report or witness {path}")
    if digest is not UNBOUND and cap.digest(raw) != digest:
        raise ValueError(f"digest differs in {path}")
    return raw


def read_json(path, digest=UNBOUND):
    return json.loads(read_raw(path, 2_000_000, digest), object_pairs_hook=unique)


def matrices(plan, modes):
    """Check report consistency. This does not regenerate or execute the source graphs."""
    if (len(plan["layers"]) != 28 or set(plan["controls"]) != set(modes[1:]) or
            plan["projection_count"] != 196 or plan["checked_coefficients"] != 6_525_288_448 or
            plan["scales"] != 50_978_816 or plan["subnormals"] != 14):
        raise ValueError("missing complete matrix report")
    for i, layer in enumerate(plan["layers"]):
        if layer["index"] != i or set(layer["projections"]) != set(SHAPES):
            raise ValueError(f"unexpected projection set in layer {i}")
        for name, (k, n) in SHAPES.items():
            t = layer["projections"][name]
            sub = {(1, "mlp.gate_proj"): 2, (1, "mlp.up_proj"): 12}.get((i, name), 0)
            if (t["ok"] is not True or t["shape"] != [k, n] or t["checked_coefficients"] != k*n or
                    t["groups"] != k//128 or t["scales"] != (k//128)*n or
                    t["subnormals"] != sub or len(t["examples"]) != sub):
                raise ValueError(f"inconsistent matrix record {i} {name}")
    for mode, fault in plan["controls"].items():
        bit = mode in trace.BIT_CONTROLS
        zeros = mode == "zero_bit"
        message = "scale or zero-point mismatch" if zeros else "B mismatch"
        diff = fault["first_difference"]
        if (fault["changed_layer"] != (27 if bit else 0) or fault["projection"] != trace.FAULTS[mode] or
                fault["native"]["ok"] is not False or message not in fault["native"]["message"] or
                diff["initializer"] != ("zeros" if zeros else "B")):
            raise ValueError(f"unverified fault in {mode}")
        if bit:
            detail = fault["bit"]
            key, row, col = trace.BIT_CONTROLS[mode]
            if (diff["source"] != key or diff["group" if zeros else "input"] != row or
                    diff["output"] != col or diff["expected"] != detail["correct"] or
                    diff["actual"] != detail["sequential"] or diff["byte"] != detail["initializer_byte"] or
                    not 0 <= detail["bit"] < 8 or diff["expected"] ^ diff["actual"] != 1 << detail["bit"] or
                    not 0 <= detail["file_byte"] < detail["graph_bytes"]):
                raise ValueError(f"inconsistent single-bit report in {mode}")


def inspect(run, tokenizer=None, digest=UNBOUND):
    """Use the official chat template independently. Only use fixed local trace paths."""
    info = read_json(run / "generation.json", digest)
    if (info["schema"] != "lean-safetensors/qwen-generation-v1" or info["model"] != cap.MODEL
            or info["revision"] != cap.REVISION or info["decoding"] != "greedy"
            or info["checkpoint_sha256"] != {name: v[1] for name, v in checkpoint.PINS.items()}
            or info["stop_ids"] != sorted(trace.STOP)):
        raise ValueError("unexpected generation release or decoding policy")
    plan = run / "matrices.json"
    if info["projection_count"] != 196 or info["checked_coefficients"] != 6_525_288_448:
        raise ValueError("missing complete matrix run")
    requests, modes, length = info["requests"], info["modes"], info["max_new_tokens"]
    if (type(requests) is not list or type(modes) is not list
            or not 1 <= len(requests) <= trace.MAX_PROMPTS or not 1 <= len(modes) <= trace.MAX_MODES
            or modes[0] != "correct" or len(set(modes)) != len(modes)
            or any(mode not in trace.FAULTS for mode in modes[1:])
            or type(length) is not int or not 1 <= length <= trace.MAX_STEPS):
        raise ValueError("invalid requests, controls or token limit")
    matrices(read_json(plan, info["matrices_sha256"]), modes)
    for req in requests:
        text = req["prompt"]
        if not isinstance(text, str) or not 0 < len(text) <= 1024 or "<|" in text:
            raise ValueError("unexpected prompt")
        ids = req["input_ids"]
        if (type(ids) is not list or not 1 <= len(ids) <= 128 or set(req["modes"]) != set(modes) or
                any(type(v) is not int or not 0 <= v < trace.VOCAB for v in ids)):
            raise ValueError("invalid prompt tokens or generation modes")
        if tokenizer is not None:
            expected = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                                     add_generation_prompt=True, tokenize=True)
            if expected != ids:
                raise ValueError("official chat template differs")
    cases = []
    for mode in modes:
        for i, req in enumerate(requests):
            observed = req["modes"][mode]
            values = observed["token_ids"]
            if (type(values) is not list or not 1 <= len(values) <= length or
                    any(type(v) is not int or not 0 <= v < trace.VOCAB for v in values)
                    or any(v in trace.STOP for v in values[:-1])
                    or observed["complete"] is not (values[-1] in trace.STOP)
                    or (not observed["complete"] and len(values) != length)
                    or (tokenizer is not None and
                        tokenizer.decode(values, skip_special_tokens=True) != observed["text"])):
                raise ValueError(f"invalid generated token history in request {i}, {mode}")
            cases.append(Case(i, mode, req["input_ids"], values, run / trace.filename(i, mode),
                              observed["sha256"]))
    return info, cases


def read_scores(case):
    arrays = load(read_raw(case.file, 32_000_000, case.digest))
    k = len(case.tokens)
    if set(arrays) != {"runtime", "tokens", "runners"}:
        raise ValueError("unexpected runtime score fields")
    for name, a in arrays.items():
        shape = (k, trace.VOCAB) if name == "runtime" else (k, 1)
        dtype = np.float32 if name == "runtime" else np.uint32
        if a.shape != shape or a.dtype != dtype:
            raise ValueError(f"unexpected {name} dimensions or dtype")
    if arrays["tokens"][:, 0].tolist() != case.tokens:
        raise ValueError("score file and generation record contain different tokens")
    return arrays
