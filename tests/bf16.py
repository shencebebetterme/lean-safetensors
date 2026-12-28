"""Raw source and initializer tests for the standalone BF16 translation validator."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import ml_dtypes
import numpy as np
from safetensors.numpy import save_file

BIN = Path(__file__).resolve().parents[1] / ".lake/build/bin/bf16-check"
NAME = "模型.0.up_proj.weight"


def weight(words):
    return np.asarray(words, dtype="<u2").view(ml_dtypes.bfloat16)


def expected(values, *, signed=True, order=None):
    x = values.astype("<f4")
    peak = int(np.argmax(abs(x)))
    scale = np.asarray(float(abs(x).max()) * 2 / (254 if signed else 255), dtype="<f4")
    zero = np.array(0 if signed else 128, dtype="i1" if signed else "u1")
    with np.errstate(under="ignore"):
        rounded = np.rint(x / scale)
    b = rounded.T.astype("i1") if signed else (rounded + 128).clip(0, 255).astype("u1")
    tensors = {".scale": scale, ".zero": zero, ".B": np.ascontiguousarray(b),
               ".peak": np.asarray(np.unravel_index(peak, x.shape), dtype="<u4")}
    if order is not None:
        tensors.update({".order": np.asarray(order, dtype="<i8"), ".reordered": b[order].copy()})
    return {NAME + name: t for name, t in tensors.items()}


class BF16(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.x = weight([[0x3E8F, 0xBE0F, 0x8000, 0x0000], [0xBE8F, 0x3E0F, 1, 0x8001]])

    def check(self, source, obs, *, repair=False, error=None):
        save_file(source, self.folder / "--source.safetensors")
        save_file(obs, self.folder / "-observed.safetensors")
        flags = ["--repair"] if repair else []
        r = subprocess.run([BIN, *flags, "--", "--source.safetensors", "-observed.safetensors"],
                           cwd=self.folder, text=True, capture_output=True, timeout=45)
        self.assertEqual(r.returncode, 0 if error is None else 1, r.stdout + r.stderr)
        result = json.loads(r.stdout)
        self.assertIs(result["ok"], error is None)
        if error is not None:
            self.assertIn(error, result["message"])
        return result

    def test_rounding_and_gather(self):
        tensors = expected(self.x, order=[2, 3, 1, 0])
        result = self.check({NAME: self.x}, tensors, repair=True)
        self.assertEqual(result["rows"], [dict(name=NAME, kind="I8", peak=0x3E8F,
                                                scale=0x3B102041, zero=0, values=8, ideal_differences=2, half_peaks=2)])
        self.assertEqual(int(tensors[NAME + ".B"][1, 0]), -63)
        tensors[NAME + ".B"][1, 0] = -64
        self.check({NAME: self.x}, tensors, repair=True, error="input 1, output 0, expected byte 193, got 192")

    def test_gather_permutation_and_binding(self):
        for tweak in ("duplicate", "negative", "high", "swapped", "moved"):
            t = expected(self.x, order=[2, 3, 1, 0])
            if tweak == "moved":
                t[NAME + ".reordered"][2, 1] -= 1
            elif tweak == "swapped":
                t[NAME + ".order"][[2, 3]] = [0, 1]
            else:
                t[NAME + ".order"][1] = {"duplicate": 2, "negative": -1, "high": 1 << 32}[tweak]
            self.check({NAME: self.x}, t, repair=True, error="invalid Gather")

    def test_saturation_independent_of_permutation(self):
        x = weight([[0x3E8F, 0x3E0F, 0xBE8F, 0xBE0F]])
        self.check({NAME: x}, expected(x, order=[0, 1, 2, 3]), repair=True, error="can saturate")
        self.check({NAME: x}, expected(x, order=[0, 2, 1, 3]), repair=True)

    def test_shapes_zero_scale_peak(self):
        for suffix, value, error in [
            (".scale", np.array(0x3B102040, dtype="u4").view("f4"), "invalid scale"),
            (".zero", np.array(1, dtype="i1"), "zero point"),
            (".zero", np.array(0, dtype="u1"), "dtype"),
            (".B", np.zeros(self.x.shape, dtype="i1"), "shape"),
            (".peak", np.array([2, 0], dtype="u4"), "out of range"),
            (".peak", np.array([0, 1], dtype="u4"), "invalid scale"),
            (".peak", np.array([0, 2], dtype="u4"), "invalid scale"),
            (".scale", np.array(-0.0, dtype="f4"), "invalid scale"),
            (".scale", np.array(np.inf, dtype="f4"), "invalid scale")]:
            t = expected(self.x)
            t[NAME + suffix] = value
            self.check({NAME: self.x}, t, error=error)
        forged = self.x.copy()
        forged[1, 2] = 3
        self.check({NAME: forged}, expected(self.x), error="understated peak")
        forged[1, 2] = np.nan
        self.check({NAME: forged}, expected(self.x), error="invalid BF16")

    def test_every_finite_word_in_each_profile(self):
        words = np.arange(65536, dtype="u2")
        x = weight(words[(words % 32768) < 0x7F80].reshape(255, 256))
        self.assertEqual(x.size, 65280)
        for signed in (False, True):
            t = expected(x, signed=signed)
            t["bias.F32"] = x.ravel().astype("f4")
            result = self.check({NAME: x, "bias": x.ravel()}, t)
            self.assertEqual(sum(row["values"] for row in result["rows"]), 130560)
        t["bias.F32"].view("u4")[32640] ^= 0x80000000
        self.check({NAME: x, "bias": x.ravel()}, t, error="widening")

    def test_extremal_coverage(self):
        x = weight([[1, 0x8001]])
        self.check({NAME: x}, expected(x))
        t = expected(self.x)
        del t[NAME + ".scale"]
        self.check({NAME: self.x}, t, error="missing")
        self.check({}, {}, error="source tensors")
        self.check({"bad": self.x.astype("f4")}, {}, error="expected BF16")
        t = {"bias.F32": np.zeros(1, "f4"), "junk": np.zeros(1, "i4")}
        self.check({"bias": weight([0])}, t, error="extra")
        self.check({"bias": weight([0])}, t, repair=True, error="requires")
        self.check({"bias": weight([0x7F80])}, {"bias.F32": np.asarray([np.inf], "f4")}, error="widening")
        self.check({NAME: weight([[1]])}, {}, error="missing")


if __name__ == "__main__":
    unittest.main()
