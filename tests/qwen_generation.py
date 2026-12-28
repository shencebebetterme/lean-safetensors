"""Offline acquisition, grouped attention, cache isolation, greedy replay and stopping."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from safetensors.numpy import load_file

from qwen_layer import tiny
import awq_generate
import qwen_checkpoint as checkpoint
import qwen_data as data
import qwen_decode as decode
import qwen_model as model
import qwen_ort as runtime
import qwen_reference as reference
import qwen_trace as trace


class SmallWeights:
    """Two decoder blocks and a tiny vocabulary. Every projection still uses 4 × 128 AWQ."""

    def __init__(self):
        self.source = tiny()
        self.cfg = dict(self.source.config, vocab_size=33, num_hidden_layers=2)
        self.fields = {data.PREFIX + key: {"shard": "synthetic", "file_offsets": [0, v.nbytes]}
                       for key, v in self.source.tensors.items()}
        rng = np.random.default_rng(151645)
        self.arrays = {key: rng.normal(0, 0.02, size).astype(np.float16)
                       for key, size in ((data.EMBED, (33, 256)), ("lm_head.weight", (33, 256)))}
        self.arrays["model.norm.weight"] = np.ones(256, np.float16)

    def layer(self, _):
        return self.source.tensors

    def array(self, name):
        return self.arrays[name]

    def logits(self, tokens, wrong):
        values = self.array(data.EMBED)[tokens]
        for i in range(2):
            layer = replace(self.source, embeddings=values)
            values = reference.evaluate(layer, naive=(i == 0 and wrong))["hidden"]
        x = values[-1]
        unit = x / np.sqrt(np.mean(x**2) + self.cfg["rms_norm_eps"])
        return self.array("lm_head.weight").astype(np.float64) @ unit


class Generation(unittest.TestCase):
    def test_cache_against_uncached_double(self):
        weights = SmallWeights()
        engine, plan = model.build(weights, ["correct", "q_order"], 2)
        self.assertEqual(plan["projection_count"], 14)
        self.assertFalse(plan["controls"]["q_order"]["native"]["ok"])
        prompt = [5, 17, 2, 24]
        inputs = [prompt.copy(), prompt.copy()]
        for scores, choice, active in engine.stream(prompt, 5):
            self.assertTrue(active.all())
            for j in range(2):
                expected = weights.logits(inputs[j], bool(j))
                np.testing.assert_allclose(scores[j], expected, atol=1e-5, rtol=2e-4)
                self.assertEqual(int(choice[j]), int(np.argmax(expected)))
                inputs[j].append(int(choice[j]))
        self.assertEqual([len(x) for x in inputs], [9, 9])
        # A new request starts from empty per-layer caches.
        scores, _, _ = next(engine.stream(prompt, 1))
        np.testing.assert_allclose(scores[0], weights.logits(prompt, False), atol=1e-5, rtol=2e-4)

    def test_wrong_wiring_in_same_shape_layer(self):
        weights = SmallWeights()
        block = weights.layer(0)
        graph = onnx.load_from_string(runtime.graph(block, weights.cfg, None))
        q = next(n for n in graph.graph.node if n.output[0] == "q_linear")
        q.input[1] = "self_attn.o_proj.B"
        with self.assertRaisesRegex(ValueError, "unexpected packed node"):
            model.verify_matrix(graph, block, data.QUERY)

    def test_one_bit_changes_only_one_projection_output(self):
        weights = SmallWeights()
        block, name = weights.source.tensors, "mlp.down_proj"
        # Odd rows target the high nibble, leaving the low one intact.
        block[name + ".qweight"][1, 0] = 0x6E0
        block[name + ".qzeros"][1, 0] = 0x60400
        raw = runtime.graph(block, weights.cfg, None, expose=True)
        decode.configure(2)

        def run(graph):
            runner = decode.session(graph)
            probe = {}
            embed = weights.source.embeddings.astype(np.float32)[None]
            decode.Cache(weights.cfg, 1).step(runner, embed, decode.positions(weights.cfg, 0, 4), probe)
            return probe

        baseline = run(raw)
        for field, col, bit in [("qweight", 2, 7), ("qzeros", 4, 5)]:
            wrong, detail = model.wrong_digit(raw, block, name, field, 1, col)
            self.assertEqual(detail["bit"], bit)
            self.assertEqual(detail["graph_bytes"], len(raw))
            self.assertEqual(len(wrong), len(raw))
            self.assertEqual(sum((x ^ y).bit_count() for x, y in zip(raw, wrong, strict=True)), 1)
            data = model.verify_control(wrong, block, name, weights.fields, source=field)
            self.assertEqual(data["first_difference"]["source"], field)
            self.assertEqual(data["first_difference"]["output"], col)
            changed = run(wrong)
            for key in ("activated", "attn_residual", "down", "hidden"):
                at = np.flatnonzero(baseline[key] != changed[key])
                self.assertEqual(at.tolist(), [col] if key in ("down", "hidden") else [])
        for field, row, col in (("unknown", 1, 2), ("qweight", 512, 1), ("qzeros", 1, 0)):
            with self.assertRaises(ValueError):
                model.wrong_digit(raw, block, name, field, row, col)

    def test_stopping_and_strict_winners(self):
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            trace.top(np.ones((1, 3), np.float32))
        with self.assertRaises(ValueError):
            trace.top(np.array([[1.0, np.nan]]))
        for value in ("../elsewhere", "unregistered"):
            with self.assertRaises(ValueError):
                trace.filename(0, value)

        class Input:
            def stream(self, *_):
                for step, ids in enumerate(((151645, 7), (8, 151643))):
                    scores = np.zeros((2, trace.VOCAB), np.float32)
                    scores[[0, 1], ids] = 3
                    yield scores, np.array(ids), [step == 0, True]

            def decode(self, ids, **kwargs):
                return repr(ids)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            result = awq_generate.generate(Input(), Input(), ["correct", "q_order"], [1], 0, 2, directory)
            self.assertEqual(result["correct"]["token_ids"], [151645])
            self.assertEqual(result["q_order"]["token_ids"], [7, 151643])
            for mode, case in result.items():
                saved = load_file(directory / trace.filename(0, mode))
                self.assertEqual(saved["runtime"].shape[0], len(case["token_ids"]))
                self.assertTrue(case["complete"])


class Download(unittest.TestCase):
    def test_resume_past_and_inside_saved_intervals(self):
        body = bytes(range(28))
        saved = [(0, body[:8]), (11, body[11:14]), (17, body[17:20])]
        for offset in range(29):
            chunks = list(checkpoint.chunks(offset, len(body), saved, block=3))
            out = bytearray(body[:offset])
            for a, b, cached in chunks:
                self.assertEqual(a, len(out))
                self.assertTrue(a < b <= len(body))
                if cached is None:
                    self.assertLessEqual(b - a, 3)
                    self.assertFalse(any(max(a, start) < min(b, start+len(v)) for start, v in saved))
                out.extend(body[a:b] if cached is None else cached)
            self.assertEqual(bytes(out), body)

    def test_verified_download_and_resume(self):
        name = checkpoint.cap.SHARDS[0]
        content = bytes(range(64))
        pin = len(content), hashlib.sha256(content).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(checkpoint.PINS, {name: pin}):
            folder = Path(tmp)
            dest, part = folder / name, folder / (name + ".partial")
            for offset in (0, 25, 64):
                part.write_bytes(content[:offset])
                with patch.object(checkpoint, "request", side_effect=lambda _, a, b: content[a:b]):
                    size = checkpoint.acquire(folder, name, [(4, content[4:38])])
                self.assertEqual(size, {0: 30, 25: 26, 64: 0}[offset])
                self.assertEqual(dest.read_bytes(), content)
                self.assertFalse(part.exists())
                self.assertEqual(checkpoint.acquire(folder, name, []), 0)
                dest.unlink()
            with patch.object(checkpoint, "request", return_value=bytes(len(content))):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    checkpoint.acquire(folder, name, [])
            self.assertFalse(dest.exists())
            part.unlink()
            part.symlink_to(folder / "missing")
            with self.assertRaisesRegex(ValueError, "symlink"):
                checkpoint.acquire(folder, name, [])


if __name__ == "__main__":
    unittest.main()
