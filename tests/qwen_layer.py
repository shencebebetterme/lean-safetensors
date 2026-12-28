"""Small network-free exercises of the complete seven-projection decoder path."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import awq_layer
import certify
import qwen_cert as proof
import qwen_data as data
import qwen_ort as runtime
import qwen_reference as reference


def tiny():
    rng = np.random.default_rng(205509)
    h, mid, kv = 256, 512, 128
    cfg = dict(hidden_size=h, intermediate_size=mid, num_attention_heads=4,
               num_key_value_heads=2, hidden_act="silu", rms_norm_eps=1e-6,
               use_sliding_window=False, rope_theta=1_000_000)
    t = {}
    sizes = [(h, h), (h, kv), (h, kv), (h, h), (h, mid), (h, mid), (mid, h)]
    for index, (name, (k, n)) in enumerate(zip(data.PROJECTIONS, sizes, strict=True)):
        def words(m):
            return rng.integers(0, 2**32, (m, n // 8), dtype=np.uint32).view(np.int32)

        t[name + ".qweight"] = words(k)
        t[name + ".qzeros"] = words(k // 128)
        t[name + ".scales"] = rng.uniform(0.001, 0.01, (k // 128, n)).astype(np.float16)
        if index < 3:
            t[name + ".bias"] = rng.normal(0, 0.1, n).astype(np.float16)
    for key in ("input_layernorm.weight", "post_attention_layernorm.weight"):
        t[key] = rng.uniform(0.5, 1.5, h).astype(np.float16)
    x = rng.normal(size=(4, h)).astype(np.float16)
    return data.Layer(None, cfg, t, {}, x, [])


class Decoder(unittest.TestCase):
    def test_complete_graph(self):
        layer = tiny()
        raw = runtime.graph(layer.tensors, layer.config, 4)
        model = onnx.load_from_string(raw)
        self.assertEqual(sum(node.op_type == "MatMulNBits" for node in model.graph.node), 7)
        for name in data.PROJECTIONS:
            buffers = runtime.buffers(model, name)
            checked = runtime.verify(layer.tensors, name, buffers)
            self.assertEqual(checked["checked_coefficients"], layer.tensors[name + ".qweight"].size * 8)
        bad = runtime.wrong_query(raw, layer.tensors)
        with self.assertRaisesRegex(ValueError, "B mismatch"):
            runtime.verify(layer.tensors, data.QUERY, runtime.buffers(onnx.load_from_string(bad), data.QUERY))
        good_states, bad_states = [runtime.run(graph, layer.embeddings) for graph in (raw, bad)]
        for states, wrong in ((good_states, False), (bad_states, True)):
            comparisons = reference.compare(layer, states, naive=wrong)
            self.assertEqual(set(comparisons), set(states))
        attn, hidden = awq_layer.effects(good_states, bad_states)
        self.assertGreater(attn["token"], 0)
        self.assertEqual(hidden["different_per_token"][0], 0)
        self.assertGreater(hidden["different_values"], 0)

    def test_separate_prefix_runs(self):
        report = awq_layer.prefixes(tiny(), column=13)
        self.assertEqual([row["length"] for row in report["prefixes"]], [1, 2, 3, 4])
        for row in report["prefixes"]:
            self.assertGreater(row["query_changes"][0], 0)
            self.assertEqual(row["hidden_changes"][0], 0)
            self.assertEqual(len(row["hidden_changes"]), row["length"])
            self.assertTrue(all(count > 0 for count in row["hidden_changes"][1:]))

    def test_partial_group_and_invalid_scales(self):
        t, name = tiny().tensors, data.QUERY
        invalid = t[name + ".qweight"][:128]
        with self.assertRaisesRegex(ValueError, "pairs"):
            runtime.convert(dict(t, **{name + ".qweight": invalid}), name)
        t[name + ".scales"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "positive finite"):
            runtime.convert(t, name)

    def test_every_positive_f16_scale(self):
        # Exercise all 1,023 positive subnormals and 30,720 positive normals.
        # One repeated value keeps the group count even and N divisible by 8.
        bits = np.arange(1, 31_745, dtype=np.uint16)
        bits[-1] = 1
        a = bits.view("<f2").reshape(2, -1)
        name = data.QUERY
        t = {name + ".qweight": np.zeros((256, a.shape[1] // 8), np.int32),
             name + ".qzeros": np.zeros((2, a.shape[1] // 8), np.int32),
             name + ".scales": a}
        converted = runtime.convert(t, name)
        report = runtime.verify(t, name, converted)
        self.assertEqual(report["checked_coefficients"], 256 * a.shape[1])
        np.testing.assert_array_equal(converted["scales"].T, a.astype("<f4"))
        # Flushing even one valid subnormal to zero is a conversion error.
        converted["scales"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "mismatch"):
            runtime.verify(t, name, converted)
        for invalid in (0, 0x8000, 0x8001, 0xBC00, 0x7C00, 0x7E00, 0xFFFF):
            bits[0] = invalid
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "positive finite"):
                    runtime.convert(t, name)
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    runtime.verify(t, name, converted)

    def test_mutations_in_every_matrix_field(self):
        t, name = tiny().tensors, data.QUERY
        packed = runtime.convert(t, name)
        # Check both zero slots, including the second group of a byte.
        for key, mask in (("B", 1), ("B", 16), ("zeros", 1), ("zeros", 16), ("scales", 1)):
            changed = packed[key].copy()
            changed.view(np.uint8).flat[-1] ^= mask
            with self.subTest(key=key, mask=mask), self.assertRaisesRegex(ValueError, "mismatch"):
                runtime.verify(t, name, dict(packed, **{key: changed}))
        for suffix in ("qweight", "qzeros", "scales"):
            key = name + "." + suffix
            changed = t[key].copy()
            changed.view(np.uint8).flat[-1] ^= 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                runtime.verify(dict(t, **{key: changed}), name, packed)

    def test_complete_query_certificate(self):
        # Known dyadic result, independent of NumPy dot and CPU reduction order.
        # The selected column has 3584 copies of (+8 or -8) * 2^-10 plus bias 1.
        name, n = data.QUERY, 512
        tensors = {name + ".qweight": np.full((3584, n // 8), 0x0F000000, np.int32),
                   name + ".qzeros": np.full((28, n // 8), 0x07800000, np.int32),
                   name + ".scales": np.full((28, n), 2**-10, np.float16),
                   name + ".bias": np.ones(n, np.float16)}
        x = np.ones((1, 3584), np.float32)
        bias = tensors[name + ".bias"].astype(np.float32)
        layer = data.Layer(None, {}, tensors, {}, x, [])
        good, bad = ({"input_norm": x, "q": np.full((1, n), y, np.float32)} for y in (29, -27))
        source, point = proof.query(layer, good, bad, runtime.convert(tensors, name),
                                    runtime.convert(tensors, name, sequential=True), bias)
        self.assertEqual((point["correct_abs_error"], point["naive_abs_error"]), (0, 0))
        # Reporting +30 instead would preserve the sign claim but break the error bound.
        source += """
namespace MeasuredQuery
theorem changed_value : ¬ close 0x41f00000 (probe.converted false) := by
  rw [transport, correct_dot]
  decide +kernel
end MeasuredQuery
"""
        roots = proof.DOT_ROOTS + ["MeasuredQuery.changed_value"]
        count = certify.verify({"MeasuredQuery": source}, roots)
        self.assertGreater(count, len(roots))

    def test_capture_limits(self):
        for name in data.PIN:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "pinned"):
                data._check(name, b"{}")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "capture.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "pinned"):
                data.load(path)
            with self.assertRaises(FileExistsError):
                awq_layer.audit(path)


if __name__ == "__main__":
    unittest.main()
