"""Synthetic last-token evidence. No checkpoint files or network required."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import qwen_impact as impact
import qwen_trace as trace


class LastLayer(unittest.TestCase):
    def test_only_one_changed_output(self):
        for mode, (_, _, column) in trace.BIT_CONTROLS.items():
            capture = {}
            for key in ("activated", "down", "attn_residual", "hidden"):
                n = 18944 if key == "activated" else 3584
                capture["correct." + key] = np.zeros(n, np.float32)
                control = np.zeros(n, np.float32)
                if key in ("down", "hidden"):
                    control[column] = 1
                capture[mode + "." + key] = control
            impact.diagnose(0, mode, capture)
            for key in ("activated", "down", "attn_residual", "hidden"):
                field = capture[mode + "." + key]
                field[0] = -0.0
                with self.subTest(mode=mode, key=key), self.assertRaisesRegex(ValueError, "unexpected"):
                    impact.diagnose(0, mode, capture)
                field[0] = 0

    def test_source_projection_certificate(self):
        lines = ["import SafeTensors.AWQBitMatrix",
                 "open SafeTensors SafeTensors.AWQ SafeTensors.AWQ.Single",
                 "set_option maxRecDepth 8192"]
        for label, (field, row, col) in trace.BIT_CONTROLS.items():
            # Synthetic source words. Both cases replace a 14 by a 6.
            zero = field == "qzeros"
            group = row if zero else row // 128
            stride = 74 if zero else 9472
            byte = col * stride + row // 2
            word = "0,14,6,0" if zero else "0xe0,6,0,0"
            amount = (128 * 8 if zero else -8) * 2**298
            lines += [f"namespace {label}",
                      f"def digit : Digit := ⟨⟨{word}⟩, {col % 8}, {str(zero).lower()}, true,",
                      "    0xed, 0x6d, 7, ⟨0,60⟩⟩",
                      f"def probe : Probe := ⟨digit, List.replicate {128 if zero else 1} 0x3f800000, 0, 0⟩",
                      "theorem digit_ok : digit.check = true := by decide +kernel",
                      f"theorem exact_delta : probe.predicted = {amount} := by decide +kernel",
                      *impact.full_projection(col, stride, row, group, zero, byte, amount),
                      *impact.matrix_projection(col, row, group, zero, byte, amount),
                      f"end {label}"]
        source = "\n".join(lines)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Synthetic.lean"

            def check(terms):
                path.write_text(terms, encoding="utf-8")
                return subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", path],
                                      cwd=ROOT, text=True, capture_output=True, timeout=90)

            ok = check(source)
            self.assertEqual(ok.returncode, 0, (ok.stdout, ok.stderr))
            wrong = source.replace(f"a.field digit.zero {byte}", f"a.field digit.zero {byte+1}", 1)
            self.assertNotEqual(wrong, source)
            self.assertNotEqual(check(wrong).returncode, 0)

    def test_normalized_score_certificate(self):
        # With one hidden coordinate, h = ±1, g = 1, and readout rows 1 and -1,
        # normalization changes the gap from ±2 to ±2/sqrt(1 + 1e-6).
        top = np.zeros(trace.VOCAB, np.float32)
        top[32], top[39814] = 1, -1
        x = np.ones(1, np.float32)
        pairs = {"correct": (top, top.copy()), "weight_bit": (-top, -top)}
        lines, summary = impact.normalized_scores("weight_bit", 32, 39814, x, -x,
                                                  2**198, -(2**198), pairs)
        self.assertAlmostEqual(summary["correct"]["normalized_gap"], 2 / np.sqrt(1 + 1e-6))
        self.assertAlmostEqual(summary["correct"]["max_abs"], 1e-6)
        self.assertEqual(summary["control"]["ort_gap"], -2)
        base = """import SafeTensors.AWQRMS
open SafeTensors SafeTensors.AWQ SafeTensors.AWQ.Single
def readout : Readout :=
  ⟨[], ⟨0x3f800000, ⟨0,60⟩, ⟨0,60⟩, ⟨0,188⟩⟩, 0xbf800000, []⟩
theorem readout_inputs : readout.check = true ∧ readout.size = 1 ∧ readout.position = 0 :=
  by decide +kernel
theorem clean : readout.margin false = 2^198 := by decide +kernel
theorem patched : readout.margin true = -(2^198) := by decide +kernel
"""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "Normalized.lean"
            file.write_text(base + "\n".join(lines), encoding="utf-8")
            p = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", file], cwd=ROOT,
                               text=True, capture_output=True, timeout=90)
            self.assertEqual(p.returncode, 0, (p.stdout, p.stderr))
        pairs["correct"][1][32] = np.float32(1.0001)
        with self.assertRaisesRegex(ValueError, "outside"):
            impact.normalized_scores("weight_bit", 32, 39814, x, -x, 2**198, -(2**198), pairs)

    def test_signed_readout(self):
        x = np.zeros(3584, np.float32)
        y = x.copy()
        x[7], y[7] = 1, -2
        norm = np.ones(3584, np.float16)
        head = np.full(3584, np.nextafter(np.float16(0), np.float16(1)), np.float16)
        _, old, new, slope = impact.readout(x, y, 7, norm, head, -head)
        self.assertEqual((old, new, slope), (1 << 174, -(1 << 175), 1 << 25))
        with self.assertRaisesRegex(ValueError, "reverse"):
            impact.readout(x, x, 7, norm, head, -head)
        norm[-1] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            impact.readout(x, y, 7, norm, head, -head)


if __name__ == "__main__":
    unittest.main()
