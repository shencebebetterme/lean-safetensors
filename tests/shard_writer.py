"""Build a real Hugging Face shard plan and verify every reported byte range."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import split_state_dict_into_shards_factory
import numpy as np
from safetensors.numpy import save_file

from cli import invoke

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from certify import certify


def exercise(folder, limit):
    state = {f"block.{i}.weight": np.arange(i+1, dtype=np.float16) for i in range(32)}
    state["bias"] = np.array(1.5, dtype=np.float32)
    state["empty"] = np.empty((0, 32), dtype=np.int32)
    return check_export(folder, limit, state, check_certificate=limit == 256)


def check_export(folder, limit, state, *, check_certificate):
    parts = split_state_dict_into_shards_factory(
        state, get_storage_size=lambda array: array.nbytes,
        filename_pattern="model{suffix}.safetensors", max_shard_size=limit)
    assert parts.is_sharded
    for filename, names in parts.filename_to_tensors.items():
        save_file({key: state[key] for key in names}, folder / filename, metadata={"format": "np"})
    manifest = {"metadata": parts.metadata, "weight_map": parts.tensor_to_filename}
    path = folder / "model.safetensors.index.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    row = json.loads(invoke("--json", "--index", "--list", path).stdout)
    assert row["data_bytes"] == sum(a.nbytes for a in state.values())
    assert row["declared_size"] == row["data_bytes"]
    assert row["tensor_count"] == len(state)
    assert row["shard_count"] == len(parts.filename_to_tensors)
    for entry in row["tensors"]:
        name = entry["name"]
        assert entry["shard"] == parts.tensor_to_filename[name]
        lo, hi = entry["file_offsets"]
        assert (folder / entry["shard"]).read_bytes()[lo:hi] == state[name].tobytes()
    if check_certificate:
        audited = certify(folder / "certificate", index=path)
        assert audited["shard_count"] == len(parts.filename_to_tensors)
        assert audited["tensor_count"] == len(state)
        assert audited["declared_size"] == audited["data_bytes"] == row["data_bytes"]
    return row["shard_count"], len(row["tensors"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without Python -O to keep assertions active")
    plans = []
    for limit in (32, 128, 256, 512, 1024):
        with TemporaryDirectory() as tmp:
            plans.append(exercise(Path(tmp), limit))
    # Physical and lexical order disagree. With expanded String.ofList terms
    # in the inventory, Nanoda previously exhausted its stack on this tiny export.
    interleaved = {f"模型.权重.{key:02d}": np.arange(i+1, dtype=np.uint8)
                   for i, key in enumerate([0, 2, 4, 6, 1, 3, 5, 7])}
    with TemporaryDirectory() as tmp:
        result = check_export(Path(tmp), 10, interleaved, check_certificate=True)
        assert result == (5, 8)
    print(f"Hugging Face writer verified {len(plans)} plans, "
          f"{sum(p[0] for p in plans)} shards, {sum(p[1] for p in plans)} tensor ranges")
