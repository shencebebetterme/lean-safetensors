"""Small network-free exercises of the complete seven-projection decoder path."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import awq_layer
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

    def test_partial_group_and_invalid_scales(self):
        t, name = tiny().tensors, data.QUERY
        invalid = t[name + ".qweight"][:128]
        with self.assertRaisesRegex(ValueError, "pairs"):
            runtime.convert(dict(t, **{name + ".qweight": invalid}), name)
        t[name + ".scales"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "positive normal"):
            runtime.convert(t, name)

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
