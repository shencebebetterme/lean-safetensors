#!/usr/bin/env python3
"""Record strict safetensors.torch loads and CPU SGD steps on complete tiny models."""
import argparse
import json
from pathlib import Path
import tempfile

import safetensors
from safetensors.torch import load_model, save_model
import torch
from torch import nn


SCHEMA = "lean-safetensors/tied-step-v1"
VERSIONS = {"safetensors": "0.8.0", "torch": "2.10.0+cpu"}
OPTIMIZER = dict(name="SGD", learning_rate="1/8", weight_decay="1/16", momentum=0,
                 foreach=False, fused=False)
NAMES = ("embedding.weight", "lm_head.weight")


class Model(nn.Module):
    def __init__(self, rows, cols, head_rows, start):
        super().__init__()
        self.embedding = nn.Embedding(rows, cols)
        self.lm_head = nn.Linear(cols, head_rows, bias=False)
        owner = self.embedding.weight
        if start is None:
            if rows != head_rows:
                raise ValueError("a tied Parameter must have the same shape")
            self.lm_head.weight = owner
        else:
            # A distinct leaf Parameter, even when this view covers the whole storage.
            self.lm_head.weight = nn.Parameter(owner.narrow(0, start, head_rows))

    def forward(self, probe):
        tokens = torch.tensor(probe["tokens"], dtype=torch.long)
        upstream, x, dy = (torch.tensor(probe[k], dtype=torch.float32)
                           for k in ("upstream", "x", "dy"))
        lookup = (self.embedding(tokens) * upstream.reshape(-1, x.numel())).sum()
        return lookup + (self.lm_head(x) * dy).sum()


def words(t):
    if t.dtype != torch.float32 or t.device.type != "cpu" or not t.is_contiguous():
        raise ValueError("expected contiguous CPU F32")
    return t.detach().view(torch.uint32).flatten().tolist()


def location(p):
    storage = p.untyped_storage()
    return (storage.data_ptr(), storage.nbytes(), p.storage_offset(), tuple(p.shape), p.stride())


def run(model, probe):
    params = dict(model.named_parameters(remove_duplicate=False))
    if tuple(params) != NAMES or tuple(model.state_dict()) != NAMES:
        raise ValueError("unexpected model keys")
    locations = {name: location(p) for name, p in params.items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=1/8, weight_decay=1/16, momentum=0,
                                foreach=False, fused=False)
    ordered = optimizer.param_groups[0]["params"]
    storage_ids, object_ids = {}, {}
    obs = {"parameters": len(ordered)}
    for name, p in params.items():
        pointer, capacity, offset, shape, stride = locations[name]
        obs[name] = dict(shape=list(shape), stride=list(stride), offset=offset,
                         storage=storage_ids.setdefault(pointer, len(storage_ids)),
                         capacity=capacity, parameter=object_ids.setdefault(id(p), len(object_ids)),
                         slot=next(i for i, q in enumerate(ordered) if q is p), before=words(p))
    loss = model(probe)
    obs["loss"] = words(loss)[0]
    loss.backward()
    for name, p in params.items():
        obs[name]["grad"] = words(p.grad)
    optimizer.step()
    for name, p in params.items():
        if model.get_parameter(name) is not p or location(p) != locations[name]:
            raise ValueError("parameter or storage changed during the step")
        obs[name]["after"] = words(p)
    return obs


def record(weights, original_start, loaded_start, probe):
    """Use None for an identical Parameter. A row number creates a new leaf view."""
    rows, cols, head_rows = len(weights), len(probe["x"]), len(probe["dy"])
    original, loaded = (Model(rows, cols, head_rows, start)
                        for start in (original_start, loaded_start))
    with torch.no_grad():
        original.embedding.weight.copy_(torch.tensor(weights, dtype=torch.float32))
        loaded.embedding.weight.fill_(float("nan"))  # a missed copy cannot pass accidentally
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.safetensors"
        save_model(original, str(path))
        missing, unexpected = load_model(loaded, path, strict=True, device="cpu", backend="mmap")
        checkpoint = path.read_bytes().hex()
    return dict(schema=SCHEMA, versions=VERSIONS, optimizer=OPTIMIZER,
                strict=True, missing=sorted(missing), unexpected=sorted(unexpected),
                checkpoint=checkpoint, probe=probe,
                source=run(original, probe), loaded=run(loaded, probe))


def cases():
    # Row 0 is used twice and row 3 is absent. The two backwards are independent.
    batch = dict(tokens=[1, 0, 2, 0], upstream=[[1, 5], [0, 1], [2, -3], [1, -2]], x=[2, -1])
    full = [[1, 2], [-3, 4], [5, -6], [7, -8]]
    repeated = [[1, 3], [2, -2], [2, -2], [2, -2]]
    for name, weights, start, restore, dy in (
            ("tied", full, None, None, [1, 2, -1, 3]),
            ("view", repeated, 1, 1, [1, 2]),
            ("split", full, None, 0, [1, 2, -1, 3]),
            ("shifted", repeated, 1, 2, [1, 2])):
        yield name, record(weights, start, restore, dict(batch, dy=dy))

    # Each gradient on the overlapping rows cancels decay. Row zero
    # still changes, but both runs produce equal losses, gradients and weights.
    fixed = dict(tokens=[0, 1, 2, 3], upstream=[[1, 2], [-1, 2], [-1, 2], [-1, 2]],
                 x=[-1, 2], dy=[1, 1])
    yield "silent", record([[3, 7], [16, -32], [16, -32], [16, -32]], 1, 2, fixed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="fresh directory")
    out = p.parse_args().out
    if VERSIONS != {"torch": torch.__version__, "safetensors": safetensors.__version__}:
        p.error(f"expected {VERSIONS}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error("--out must be empty or absent")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    for name, trace in cases():
        with (out / f"{name}.json").open("x", encoding="utf-8") as f:
            json.dump(trace, f, indent=2, sort_keys=True)
            f.write("\n")
        print(name)


if __name__ == "__main__":
    main()
