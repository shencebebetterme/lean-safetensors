#!/usr/bin/env python3
"""Offline cross-check with the Hugging Face Qwen2DecoderLayer and CPU PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import torch
import transformers
from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2DecoderLayer, Qwen2RotaryEmbedding

from qwen_data import IDS, PROJECTIONS, QUERY, load


def dense(tensors, name, *, naive=False):
    """Direct arithmetic right shifts on signed I32, keeping at most one group expanded."""
    w = torch.tensor(tensors[name + ".qweight"])
    z = torch.tensor(tensors[name + ".qzeros"])
    scales = torch.tensor(tensors[name + ".scales"], dtype=torch.float32)
    k, packs = w.shape
    n = 8 * packs
    order = list(range(8)) if naive else [0, 4, 1, 5, 2, 6, 3, 7]
    shifts = 4 * torch.tensor(order, dtype=torch.int32)
    result = torch.empty((n, k), dtype=torch.float32)
    for i in range(k // 128):
        rows = slice(128 * i, 128 * (i + 1))
        values = ((w[rows, :, None] >> shifts) & 15).reshape(128, n)
        zero = ((z[i, :, None] >> shifts) & 15).reshape(1, n)
        result[:, rows] = ((values - zero) * scales[i]).T
    return result


@torch.inference_mode()
def compare(layer, expected):
    torch.set_num_threads(1)
    cfg = Qwen2Config(**layer.config)
    if not cfg.use_sliding_window:
        cfg.sliding_window = None
    cfg._attn_implementation = "eager"
    # No from_pretrained, trust_remote_code or model downloads.
    with torch.device("meta"):
        block = Qwen2DecoderLayer(cfg, layer_idx=0)
    state = {name: torch.tensor(a, dtype=torch.float32) for name, a in layer.tensors.items()
             if name.endswith((".bias", ".weight"))}
    for name in PROJECTIONS:
        state[name + ".weight"] = dense(layer.tensors, name)
    block.load_state_dict(state, strict=True, assign=True)
    block.eval()
    n = len(IDS)
    x = torch.tensor(layer.embeddings, dtype=torch.float32).unsqueeze(0)
    positions = torch.arange(n).reshape(1, n)
    rotary = Qwen2RotaryEmbedding(cfg)(x, positions)
    mask = torch.full((1, 1, n, n), -torch.inf, dtype=torch.float32).triu(1)
    observed = {}

    def hook(name):
        def store(module, args, out):
            observed[name] = out.squeeze(0).numpy()
        return store

    for label, module in (("input_norm", block.input_layernorm), ("q", block.self_attn.q_proj),
                          ("k", block.self_attn.k_proj), ("v", block.self_attn.v_proj),
                          ("post_norm", block.post_attention_layernorm), ("down", block.mlp.down_proj)):
        module.register_forward_hook(hook(label))

    report = {"torch": torch.__version__, "transformers": transformers.__version__}
    for mode in ("correct", "naive"):
        if mode == "naive":
            block.self_attn.q_proj.weight.copy_(dense(layer.tensors, QUERY, naive=True))
        y, probs = block(x, attention_mask=mask, position_ids=positions, position_embeddings=rotary,
                         output_attentions=True, use_cache=False)
        observed.update(hidden=y.squeeze(0).numpy(), attention=probs.squeeze(0).numpy())
        summary = {}
        for key, value in observed.items():
            ref = expected[f"{mode}.{key}"]
            if value.shape != ref.shape or not np.isfinite(value).all() or not np.isfinite(ref).all():
                raise ValueError(f"invalid {mode}.{key} reference")
            delta = value.astype(np.float64) - ref
            rel = np.linalg.norm(delta) / max(np.linalg.norm(value.astype(np.float64)), 1e-20)
            peak = np.abs(delta).max()
            if rel > 2e-4 or peak > 1e-3:
                raise ValueError(f"{mode}.{key} disagreement, relative L2 {rel}, maximum error {peak}")
            summary[key] = {"relative_l2": float(rel), "max_abs": float(peak)}
        report[mode] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-capture", type=Path, required=True)
    parser.add_argument("--states", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.from_capture), load_file(args.states)), indent=2))


if __name__ == "__main__":
    main()
