"""A bounded, pinned Qwen AWQ capture and its offline replay."""
import base64
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import hub

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"
LAYER = "model.layers.0.self_attn.q_proj"
INDEX = "model.safetensors.index.json"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
# Complete file bytes and prefix + JSON bytes. The live demo never issues
# a request whose length is derived from an unchecked header.
SIZES = {SHARDS[0]: (3_996_422_976, 70_464), SHARDS[1]: (1_574_406_784, 11_904)}
# dtype, shape, first-axis start, row count and expected response length.
ROWS = {
    "qweight": ("I32", [3584, 448], 128, 128, 229_376),
    "qzeros": ("I32", [28, 448], 1, 1, 1_792),
    "scales": ("F16", [28, 3584], 1, 1, 7_168),
}
LIMIT = 600_000
SHA256 = "10fd14e2fd8bbcb29824c3e09fafcbe55239ae2c1213213297a2ce6fe0544529"


@dataclass(frozen=True)
class Capture:
    archive: bytes
    report: dict
    plans: dict
    data: dict
    config_bytes: int


def digest(b):
    return hashlib.sha256(b).hexdigest()


def _metadata(name, length):
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    with hub.open_remote(url, timeout=30) as response:
        if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError(f"expected an uncompressed HTTP 200 for {name}")
        body = response.read(length + 1)
        if len(body) != length:
            raise ValueError(f"unexpected length of {name}")
        return body


def _read(name, start, end):
    url = hub.url_for(MODEL, REVISION, name)
    data, n = hub.byte_range(url, start, end)
    if n != SIZES[name][0] or len(data) != end - start + 1:
        raise ValueError(f"{name} size or range length changed")
    return data


def _headers():
    shards = {}
    for name, (size, length) in SIZES.items():
        prefix = _read(name, 0, 7)
        if int.from_bytes(prefix, "little") + 8 != length:
            raise ValueError(f"{name} header length changed")
        shards[name] = prefix + _read(name, 8, length - 1), size
    return shards


def _profile(config):
    cfg = json.loads(config)
    q = cfg["quantization_config"]
    if not (q["quant_method"] == "awq" and q["version"] == "gemm" and
            q["bits"] == 4 and q["group_size"] == 128 and q["zero_point"] is True and
            cfg["hidden_size"] == 3584 and cfg["torch_dtype"] == "float16"):
        raise ValueError("expected the pinned AWQ GEMM profile")


def inspect(index, shards):
    """Recheck the full inventory and use Lean to plan each range."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        path = folder / INDEX
        path.write_bytes(index)
        options = ["--index"]
        for name in SHARDS:
            header, size = shards[name]
            (folder / name).write_bytes(header)
            options.extend(["--shard-size", name, str(size)])

        def check(tensor=None, rows=None):
            result = hub.run_check(path, options, tensor, tensor is None, rows=rows)
            if not result["ok"]:
                raise ValueError(f'{result["code"]}: {result["message"]}')
            return result

        report = check()
        if report["declared_size"] is None:
            raise ValueError("expected a declared payload size")
        plans = {}
        for key, (dtype, shape, start, count, length) in ROWS.items():
            name = f"{LAYER}.{key}"
            item, = check(name, (start, count))["tensors"]
            if (item["name"], item["dtype"], item["shape"], item["shard"]) != (
                    name, dtype, shape, SHARDS[0]):
                raise ValueError(f"unexpected descriptor for {name}")
            plan = item["rows"]
            lo, end = plan["file_offsets"]
            if (end - lo != length or plan["byte_count"] != length or plan["leading_bits"] or
                    plan["trailing_bits"] or plan["start"] != start or plan["count"] != count):
                raise ValueError(f"unexpected row range for {name}")
            plans[key] = plan
    return report, plans


def encode(config, index, shards, plans, data):
    """Deterministically bind the raw metadata, the three responses and their positions."""
    def b64(b):
        return base64.b64encode(b).decode("ascii")

    record = {
        "format": "lean-safetensors/awq-v1", "model": MODEL, "revision": REVISION,
        "layer": LAYER, "config_base64": b64(config), "index_base64": b64(index),
        "shards": {name: {"prefix_header_base64": b64(shards[name][0]),
                          "file_bytes": shards[name][1]} for name in SHARDS},
        "rows": {k: {"http_range": plans[k]["http_range"], "shard": SHARDS[0],
                     "body_base64": b64(data[k])} for k in ROWS},
    }
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("ascii")


def load(path=None):
    if path is None:
        config, index = _metadata("config.json", 841), _metadata(INDEX, 62_662)
        shards = _headers()
    else:
        with path.open("rb") as f:
            raw = f.read(LIMIT + 1)
        # Compare with the public example's committed digest before
        # parsing anything. No URL or filesystem path comes from a recording.
        if digest(raw) != SHA256:
            raise ValueError("expected the pinned, unmodified AWQ recording")
        doc = json.loads(raw)
        config = base64.b64decode(doc["config_base64"], validate=True)
        index = base64.b64decode(doc["index_base64"], validate=True)
        shards = {name: (base64.b64decode(doc["shards"][name]["prefix_header_base64"], validate=True),
                         doc["shards"][name]["file_bytes"]) for name in SHARDS}
    _profile(config)
    report, plans = inspect(index, shards)
    data = {}
    for key, plan in plans.items():
        lo, end = plan["file_offsets"]
        if path is None:
            data[key] = _read(SHARDS[0], lo, end - 1)
        else:
            data[key] = base64.b64decode(doc["rows"][key]["body_base64"], validate=True)
    archive = encode(config, index, shards, plans, data)
    if len(archive) > LIMIT or digest(archive) != SHA256:
        raise ValueError("capture or computed ranges differ from the pinned AWQ example")
    return Capture(archive, report, plans, data, len(config))
