#!/usr/bin/env python3
"""Render the 128 × 8 mismatch map or a measured decoder attention comparison."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import awq_capture


green, red, ink, muted = "#09675D", "#B14122", "#112F32", "#466267"


def drawing(height, title, desc):
    canvas = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="{height}" '
              f'viewBox="0 0 1056 {height}" role="img" aria-labelledby="title desc">',
              f'<title id="title">{title}</title>', f'<desc id="desc">{desc}</desc>']

    def label(x, y, message, size=14, color=ink, weight=400, align="start", mono=False):
        font = "DejaVu Sans Mono,monospace" if mono else "DejaVu Sans,Arial,sans-serif"
        canvas.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                      f'font-weight="{weight}" text-anchor="{align}" font-family="{font}">{message}</text>')

    def rect(x, y, w, h, color, r=0):
        canvas.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    rect(0, 0, 1056, height, "#F4F7F6", 16)
    return canvas, rect, label


def draw(folder):
    report = json.loads((folder / "audit.json").read_bytes())
    if report["capture_sha256"] != awq_capture.SHA256:
        raise ValueError("expected the pinned Qwen AWQ experiment")
    data = (folder / "observations.safetensors").read_bytes()
    if hashlib.sha256(data).hexdigest() != report["native"]["sha256"]:
        raise ValueError("observations do not match this audit")
    fields = load(data)
    y, z = fields["correct.basis"], fields["naive.basis"]
    changed = y.view(np.uint32) != z.view(np.uint32)
    start, col = report["input_start"], report["output_start"]
    tile = changed[:, col:col + 8].T
    peak = report["counterexample"]
    k, j = peak["input"] - start, peak["output"] - col
    if (tile.shape != (8, 128) or not tile[j, k] or
            changed.sum() != report["group"]["naive_mismatches"] or
            tile.sum() != report["naive_mismatches"]):
        raise ValueError("unexpected probe results")
    canvas, rect, label = drawing(376, "Qwen AWQ output differences measured on CPU",
        f"The incorrect graph changes {tile.sum()} of 1024 values here. "
        f"Output {col + j} flips sign for input {start + k}.")
    label(28, 34, "QWEN2.5-7B-INSTRUCT-AWQ   /   LAYER 0   /   QUERY PROJECTION", 14, green, 700, mono=True)
    label(28, 70, f"Skipping AWQ order changes {int(changed.sum()):,} of {changed.size:,} coefficients", 24, ink, 700)
    label(28, 104, f"Output channels {col}–{col + 7}     ·     One-hot inputs {start}–{start + 127}", 15, muted)
    x, y0 = 74, 120
    for i, row in enumerate(tile):
        y0i = y0 + 20 * i
        label(62, y0i + 13, str(col + i), 13, muted, 600, "end", True)
        rect(x, y0i, 640, 17, "#8AC4B8")
        # Merge adjacent changed cells. Each input still spans exactly five pixels.
        edges, = np.nonzero(np.diff(np.r_[False, row, False]))
        path = "".join(f"M{x + 5 * a} {y0i}h{5 * (b - a)}v17h-{5 * (b - a)}Z"
                       for a, b in edges.reshape(-1, 2))
        if path:
            canvas.append(f'<path fill="{red}" d="{path}"/>')
    for step in (0, 32, 64, 96, 127):
        label(x + step * 5 + 2, 299, str(start + step), 13, muted, 400, "middle", True)
    mark_x, mark_y = x + 5 * k + 2.5, y0 + 20 * j + 8.5
    canvas.append(f'<circle cx="{mark_x}" cy="{mark_y}" r="7" fill="none" stroke="#fff" stroke-width="3"/>')
    canvas.append(f'<circle cx="{mark_x}" cy="{mark_y}" r="9" fill="none" stroke="{ink}" stroke-width="2"/>')
    rect(28, 331, 16, 16, "#8AC4B8", 3)
    label(52, 345, "Same bits", 14, ink)
    rect(150, 331, 16, 16, red, 3)
    label(174, 345, "Different bits", 14, ink)
    label(714, 345, f"{int(tile.sum()):,} / {tile.size:,} changed in this tile", 15, ink, 700, "end")
    rect(744, 90, 284, 266, "#FFFFFF", 12)
    label(763, 120, f"INPUT {start+k}    OUTPUT {col+j}", 15, ink, 700, mono=True)
    for i, (key, name, color) in enumerate((("correct", "AWQ", green), ("naive", "Sequential", red))):
        ybase = 153 + i * 101
        label(763, ybase, f"{name} slot {int(peak[key + '_slot'])}", 15, color, 700)
        value = float((z if i else y)[k, j + col])
        label(763, ybase + 32, f"{value:+.11f}", 23, color, 700, mono=True)
        label(763, ybase + 56, f"0x{int(np.float32(value).view(np.uint32)):08x}", 15, muted, mono=True)
    return "\n".join(canvas + ["</svg>"])


def decoder(report):
    """Draw a numeric summary only. The checked-in JSON omits the raw weights and activation arrays."""
    if (report["schema"] != "lean-safetensors/awq-layer-v1" or report["model"] != awq_capture.MODEL or
            report["revision"] != awq_capture.REVISION or report["text"] != "Lean verifies AI." or
            report["token_ids"] != [48762, 87856, 15235, 13]):
        raise ValueError("expected the pinned layer experiment")
    a = report["attention"]
    q = report["query"]
    h = report["hidden"]
    if (a["token"] != 3 or a["key"] != 3 or q["token_position"] != 0 or q["output"] != 509 or
            not 0 <= int(a["head"]) < 28 or h["different_per_token"] != [0, 3584, 3584, 3584]):
        raise ValueError("unexpected layer observations")
    rows = np.array([a["correct_row"], a["naive_row"]])
    if (rows.shape != (2, 4) or np.any(rows < 0) or np.any(rows > 1) or
            not np.allclose(rows.sum(-1), 1, atol=1e-6)):
        raise ValueError("unexpected attention probabilities")
    canvas, rect, label = drawing(440, "Qwen attention after a query packing error",
        f"The last token attends to itself with probability {rows[0, 3]:.2%} in the AWQ graph "
        f"and {rows[1, 3]:.2%} in the sequential graph. First token hidden states agree.")
    label(28, 35, "QWEN2.5-7B-INSTRUCT-AWQ   /   LAYER 0   /   ONNX RUNTIME CPU", 14, green, 700, mono=True)
    label(28, 72, "Changing only the query packing shifts the last token’s attention", 24, ink, 700)
    label(28, 106, f'Head {int(a["head"])}   ·   final period attending to each token', 15, muted)
    for i, (name, color) in enumerate((("AWQ", green), ("Sequential", red))):
        x = 468 + 99 * i
        rect(x, 93, 17, 14, color, 3)
        label(x + 25, 106, name, 14, ink, 600)
    x0, span = 150, 520
    for i in range(5):
        x = x0 + span * i // 4
        label(x, 141, f"{i*25}%", 13, muted, 400, "middle", True)
        rect(x, 149, 1, 239, "#CEDBD7")
    for i, text in enumerate(("Lean", "verifies", "AI", ".")):
        top = 154 + i * 61
        label(27, top + 26, str(i), 13, muted, 400, "start", True)
        label(126, top + 27, text, 15, ink, 700, "end", True)
        for j, color in enumerate((green, red)):
            value = rows[j, i]
            width = round(span * value, 2)
            y = top + j * 22
            rect(x0, y, width, 17, color, 3)
            label(x0 + width + 8, y + 14, f"{value:.2%}", 13, color, 700, mono=True)
    label(28, 418, "Prompt     “Lean verifies AI.”", 15, ink, 700)
    label(706, 418, "Token and head indices start at zero", 14, muted, 400, "end")
    rect(742, 88, 286, 332, "#FFFFFF", 12)
    label(760, 121, "First token  ·  Q[0,509]", 16, ink, 700)
    for i, (key, name, color) in enumerate((("correct", "AWQ", green), ("naive", "Sequential", red))):
        label(760, 157 + i * 34, name, 14, color, 700)
        label(1006, 157 + i * 34, f"{float(q[key]):+.5f}", 18, color, 700, "end", True)
    rect(761, 212, 244, 1, "#CEDBD7")
    label(760, 241, "Changed hidden values", 16, ink, 700)
    for i, (who, count) in enumerate((("Token 0", 0), ("Tokens 1–3", 3584))):
        label(760, 273 + 26 * i, who, 14, muted)
        label(1006, 273 + 26 * i, f"{count:,} / 3,584", 14, ink, 700, "end", True)
    label(1006, 321, "per token", 12, muted, 400, "end")
    rect(761, 339, 244, 1, "#CEDBD7")
    label(760, 368, "Relative L2 difference", 14, muted)
    label(760, 401, f'{float(h["relative_l2"]):.2%}', 25, red, 700, mono=True)
    return "\n".join(canvas + ["</svg>"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 scripts/awq_chart.py GROUP_FOLDER_OR_LAYER_AUDIT_JSON")
    path = Path(sys.argv[1])
    print(draw(path) if path.is_dir() else decoder(json.loads(path.read_bytes())))
