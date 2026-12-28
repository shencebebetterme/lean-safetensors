"""Bounded capture of a single Qwen AWQ decoder layer and four actual token rows."""
import base64
from dataclasses import dataclass
import json

import numpy as np
from tokenizers import Tokenizer

import awq_capture as cap

TEXT = "Lean verifies AI."
IDS = [48762, 87856, 15235, 13]
PREFIX = "model.layers.0."
EMBED = "model.embed_tokens.weight"
# Contiguous runs of exactly the 26 decoder descriptors in shard 1.
SPANS = {"i32.bin": (70_464, 117_503_808), "f16.bin": (3_908_465_472, 3_912_130_368)}
PIN = {
    "tokenizer.json": (7_031_645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    "i32.bin": (117_433_344, "d0ab2fddd5177b40b971632aa7296ebc036a5a01cb54b10c27728de74537ba1f"),
    "f16.bin": (3_664_896, "92b237119561729ec8c176c7c118973de74dd50f982c70e8a014d9a8e9c99cba"),
    "embedding.bin": (28_672, "6473d4be517cb65ba98714f8e701c9e38ad5ea96d3d8c2fabce7e227a651c782"),
    "capture.json": (513_228, cap.SHA256),
}
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
QUERY = PROJECTIONS[0]
CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class Layer:
    capture: cap.Capture
    config: dict
    tensors: dict
    descriptors: dict
    embeddings: np.ndarray
    offsets: list


def _check(name, raw):
    expected, digest = PIN[name]
    if len(raw) != expected or cap.digest(raw) != digest:
        raise ValueError(f"expected the pinned {name} from {cap.MODEL}")
    return raw


def _read(folder, name):
    with (folder / name).open("rb") as f:
        return _check(name, f.read(PIN[name][0] + 1))


def _tokens(raw):
    tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
    ids = tokenizer.encode(TEXT, add_special_tokens=False).ids
    if ids != IDS or tokenizer.decode(ids) != TEXT:
        raise ValueError("unexpected tokenization of the pinned prompt")
    return ids


def descriptors(report, ids):
    selected = {t["name"]: t for t in report["tensors"]
                if t["name"].startswith(PREFIX) or t["name"] == EMBED}
    if len(selected) != 27 or any(t["shard"] != cap.SHARDS[0] for t in selected.values()):
        raise ValueError("expected the first layer and the embeddings in shard 1")
    embed = selected.pop(EMBED)
    if embed["dtype"] != "F16" or embed["shape"] != [152064, 3584]:
        raise ValueError("unexpected embedding format")
    offsets = []
    for token in ids:
        lo = embed["file_offsets"][0] + token * 7168
        if token < 0 or lo + 7168 > embed["file_offsets"][1]:
            raise ValueError("embedding outside the tensor")
        offsets.append(lo)
    for name, (start, end) in SPANS.items():
        dtype = name.split(".")[0].upper()
        position = start
        for t in selected.values():
            if t["dtype"] == dtype:
                lo, hi = t["file_offsets"]
                if lo != position or not lo < hi <= end:
                    raise ValueError(f"unexpected {dtype} run for layer 0")
                position = hi
        if position != end:
            raise ValueError(f"incomplete {dtype} run for layer 0")
    return selected, offsets


def fetch(folder):
    """Only constant, pinned filenames are requested. No model code is loaded."""
    config = cap._metadata("config.json", 841)
    index = cap._metadata(cap.INDEX, 62_662)
    shards = cap._headers()
    report, plans = cap.inspect(index, shards)
    tokenizer = _check("tokenizer.json", cap._metadata("tokenizer.json", PIN["tokenizer.json"][0]))
    _, offsets = descriptors(report, _tokens(tokenizer))
    raw = {"tokenizer.json": tokenizer}
    for name, (start, end) in SPANS.items():
        body = bytearray()
        for pos in range(start, end, CHUNK):
            body.extend(cap._read(cap.SHARDS[0], pos, min(pos + CHUNK, end) - 1))
        raw[name] = _check(name, body)
    raw["embedding.bin"] = _check("embedding.bin", b"".join(
        cap._read(cap.SHARDS[0], lo, lo + 7167) for lo in offsets))
    # The three group ranges are already inside the two layer spans.
    parts = {}
    for key, plan in plans.items():
        name = cap.ROWS[key][0].lower() + ".bin"
        base = SPANS[name][0]
        lo, end = plan["file_offsets"]
        parts[key] = raw[name][lo - base:end - base]
    raw["capture.json"] = _check("capture.json", cap.encode(config, index, shards, plans, parts))
    folder.mkdir(parents=True)
    for name, body in raw.items():
        (folder / name).write_bytes(body)


def load(folder):
    cap_file = folder / "capture.json"
    checkpoint = cap.load(cap_file)
    config = json.loads(base64.b64decode(json.loads(_read(folder, "capture.json"))["config_base64"]))
    ids = _tokens(_read(folder, "tokenizer.json"))
    selected, offsets = descriptors(checkpoint.report, ids)
    raw = {name: _read(folder, name) for name in SPANS}
    tensors = {}
    for full_name, t in selected.items():
        name = t["dtype"].lower() + ".bin"
        start = t["file_offsets"][0] - SPANS[name][0]
        dtype = "<i4" if t["dtype"] == "I32" else "<f2"
        a = np.frombuffer(raw[name], dtype, count=int(np.prod(t["shape"])), offset=start)
        tensors[full_name.removeprefix(PREFIX)] = a.reshape(t["shape"])
    x = np.frombuffer(_read(folder, "embedding.bin"), "<f2").reshape(len(ids), 3584)
    for key, plan in checkpoint.plans.items():
        i, count = plan["start"], plan["count"]
        if tensors[QUERY + "." + key][i:i+count].tobytes() != checkpoint.data[key]:
            raise ValueError(f"the layer and group recordings disagree for {key}")
    return Layer(checkpoint, config, tensors, selected, x, offsets)
