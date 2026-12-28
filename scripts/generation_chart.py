#!/usr/bin/env python3
"""Render either measured Qwen generation summary as an accessible SVG."""
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape

INK = "#132335"
MUTE = "#506176"
PAPER = "#f6f8fa"
GREEN = "#00705c"
ORANGE = "#a24111"
MONO = "DejaVu Sans Mono,monospace"


class Page:
    def __init__(self, title, description, height):
        self.rows = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" '
                     f'width="1200" height="{height}" role="img" aria-labelledby="title desc">',
                     f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
                     '<g font-family="DejaVu Sans,sans-serif">']
        self.box(0, 0, 1200, height, PAPER, 20)
        self.txt(48, 50, "QWEN2.5-7B-INSTRUCT-AWQ   /   ONNX RUNTIME CPU", 17, MUTE, 700)
        self.txt(1152, 50, "28 layers   ·   196 projections", 17, MUTE, 400, anchor="end")
        self.txt(48, 113, title, 40, INK, 700)

    def box(self, x, y, w, h, color, radius=0):
        self.rows.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')

    def txt(self, x, y, value, size, color=INK, weight=400, *, mono=False, anchor="start"):
        face = f' font-family="{MONO}"' if mono else ""
        self.rows.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                         f'font-weight="{weight}" text-anchor="{anchor}"{face}>{escape(str(value))}</text>')

    def result(self):
        return "\n".join([*self.rows, "</g>", "</svg>"])


def translation(report):
    request = report["requests"][3]
    base, fault = (request["modes"][mode] for mode in ("correct", "q_order"))
    if not (base["complete"] and fault["complete"] and fault["first_change"] == 0):
        raise ValueError("expected a complete pair diverging at the first token")
    data = fault["comparison"]
    a, b = data["correct_ort"], data["control_ort"]
    if ([a["winner"], b["winner"]] != [2304, 785] or
            base["text"] != "Le train part à 7h30." or fault["text"] != "The train leaves at 7:31." or
            [q["modes"]["q_order"]["first_change"] for q in report["requests"]] != [None, None, None, 0]):
        raise ValueError("unexpected translation or control results")
    page = Page("A packing error changed 7:30 to 7:31",
                f'Prompt: {request["prompt"]} Correct answer: {base["text"]} '
                f'Mispacked query projection: {fault["text"]}', 640)
    page.txt(48, 158, request["prompt"], 22)
    for x, ink, label, case, info in ((48, GREEN, "CORRECT CONVERSION", base, a),
                                      (610, ORANGE, "LAYER 0 QUERY · PERMUTATION SKIPPED", fault, b)):
        page.box(x, 194, 542, 279, "#ffffff", 14)
        page.box(x, 216, 5, 53, ink, 2)
        page.txt(x+25, 235, label, 17, ink, 700)
        page.txt(x+25, 286, case["text"], 28, INK, 700)
        page.txt(x+25, 332, "First-token logits", 17, MUTE)
        for i, (word, token) in enumerate((("Le", 2304), ("The", 785))):
            wins = token == info["winner"]
            score = info["winner_logit" if wins else "alternative_logit"]
            y = 381 + 47*i
            page.txt(x+25, y, word, 20, INK, 700 if wins else 400, mono=True)
            page.box(x+95, y-17, 314, 18, "#e6ebef", 4)
            page.box(x+95, y-17, round(314*score/40, 2), 18, ink if wins else "#98abba", 4)
            page.txt(x+510, y, f"{score:.3f}", 20, ink if wins else MUTE, 700, mono=True, anchor="end")
    page.txt(48, 520, "Other prompts missed this same packing error", 23, INK, 700)
    for i, label in enumerate(("Capital of France", "One-word answer", "37 × 19", "Translation")):
        mode = report["requests"][i]["modes"]["q_order"]
        same = mode["first_change"] is None
        x = 48 + 281*i
        page.txt(x, 562, label, 18, MUTE)
        page.txt(x, 597, "Same tokens" if same else "Changed at token 1",
                 20, GREEN if same else ORANGE, 700)
    return page.result()


def bit(report):
    event = report["impact"]["events"][0]
    req = report["requests"][event["request"]]
    base = req["modes"]["correct"]
    fault = req["modes"][event["mode"]]
    if (event["mode"] != "weight_bit" or event["before"] ^ event["after"] != 1 << event["bit"] or
            event["affected_coefficients"] != 1 or event["changed_hidden_values"] != 1 or
            (event["from_token"], event["to_token"]) != (32, 39814) or
            (base["token_ids"][0], fault["token_ids"][0]) != (32, 39814) or
            not base["text"].startswith("A ") or not fault["text"].startswith("Sure!")):
        raise ValueError("expected a one-bit weight comparison")
    norm = event.get("normalization")
    if norm:
        before, after = norm["correct"]["normalized_gap"], norm["control"]["normalized_gap"]
        if not (before > 0 > after and norm["tolerance"] == 1e-4 and all(
                abs(norm[side][impl + "_gap"] - norm[side]["normalized_gap"]) < 1e-4
                for side in ("correct", "control") for impl in ("ort", "transformers"))):
            raise ValueError("unexpected normalized score gaps")
    page = Page("One bit changed the first word",
                f'The final down projection differs at one weight. {req["prompt"]} '
                f'Original answer: {base["text"]} Control answer: {fault["text"]}', 732 if norm else 686)
    page.txt(48, 158, req["prompt"], 22)
    labels = [(48, "Packed byte", 408), (475, "Hidden value", 312), (808, "Score difference", 344)]
    for x, label, width in labels:
        page.box(x, 196, width, 252, "#ffffff", 14)
        page.txt(x+24, 241, label, 22, INK, 700)
    page.txt(72, 277, f'B[{event["initializer_byte"]:,}]  ·  layer 27', 17, MUTE)
    page.txt(499, 277, f'Channel {event["output"]:,}', 17, MUTE)
    page.txt(832, 277, '“A” minus “Sure” before RMS division', 15, MUTE)
    for i, field in enumerate(("before", "after")):
        ink, y = (GREEN, 335) if i == 0 else (ORANGE, 407)
        word = event[field]
        page.txt(72, y, f"0x{word:02X}", 20, ink, 700, mono=True)
        for j, ch in enumerate(f"{word:08b}"):
            x = 149 + j*35
            changed = 7 - j == event["bit"]
            page.box(x, y-29, 30, 40, ink if changed else "#e6ebef", 5)
            page.txt(x+15, y, ch, 21, "#ffffff" if changed else INK, 700, mono=True, anchor="middle")
        hidden = event["correct_hidden" if i == 0 else "control_hidden"]
        margin = event["original_margin" if i == 0 else "control_margin"]
        page.txt(499, y, f"{hidden:+.4f}", 31, ink, 700, mono=True)
        page.txt(832, y, f"{margin:+.5f}", 31, ink, 700, mono=True)
    for i, (ink, name, case) in enumerate(((GREEN, "Original", base), (ORANGE, "One-bit control", fault))):
        y = 508 + i*52
        page.txt(48, y, name, 20, ink, 700)
        page.txt(278, y, case["text"], 23, INK, 400)
    page.box(48, 595, 1104, 1, "#d5dee5")
    if norm:
        page.txt(48, 644, "Gap after RMSNorm", 21, INK, 700)
        page.txt(315, 644, f"{before:+.5f}", 23, GREEN, 700, mono=True)
        page.txt(456, 644, "→", 24, MUTE)
        page.txt(510, 644, f"{after:+.5f}", 23, ORANGE, 700, mono=True)
        page.txt(1152, 644, "Both CPU results within 0.0001", 20, INK, 400, anchor="end")
    page.txt(48, 691 if norm else 644,
             "Both outputs remain plausible. The byte-level check catches the changed coefficient.", 20, MUTE)
    return page.result()


def render(report):
    return bit(report) if "impact" in report else translation(report)


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_bytes())))
