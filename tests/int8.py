"""Offline graph, compiler-record and rounding checks. No checkpoint or backend required."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import onnx
from onnx import helper
from onnx.numpy_helper import from_array

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import int8_decode as decode
import int8_graph as g
import qwen_int8 as q
import qwen_int8_compiler as compiler
import qwen_int8_repair as repair


def fixture():
    matrix = from_array(np.asarray([[12, 6], [-63, 4], [5, 8], [-31, 9]], "i1"), "b")
    node = helper.make_node("MatMulInteger", ["x", "b", "z", "zb"], ["y"], name="projection")
    z = from_array(np.asarray(0, "i1"), "zb")
    return helper.make_model(helper.make_graph([node], "mini", [], [], [matrix, z]))


class INT8(unittest.TestCase):
    def test_graph(self):
        order = repair.permutation(4, [[1, 3]])
        for bad in ([[1]], [[1, 1]], [[3, 1], [2, 3]], [[4, 2]], [[1, False]]):
            with self.assertRaises(ValueError):
                repair.permutation(4, bad)
        self.assertEqual(list(repair.orders()), [896, 4864])
        altered = repair.apply(fixture(), {4: order})
        p, info = g.check_rewrite(fixture(), altered)
        self.assertEqual(info["orders"][0]["moved"], 2)
        self.assertEqual(p["b"].rows[3, 0], -63)
        for mutation in ("axis", "src", "unused", "alias", "row", "zero", "missing", "meta"):
            test = repair.apply(fixture(), {4: order})
            graph = test.graph
            if mutation == "axis":
                graph.node[0].attribute[0].i = 0
            elif mutation == "src":
                graph.node[0].input[0] = "other"
            elif mutation == "unused":
                graph.node.append(graph.node[0])
            elif mutation == "alias":
                graph.node[1].input[1] = "b"
            elif mutation == "row":
                graph.initializer[-1].raw_data = bytes(8)
            elif mutation == "zero":
                graph.initializer[0].raw_data = bytes([1])
            elif mutation == "missing":
                del graph.node[0]
            else:
                graph.name = "other"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                g.check_rewrite(fixture(), test)

    def test_single_edit(self):
        raw = fixture().SerializeToString()
        event = q.Change("x", 0, 1, 3, 0xBE0F, 0x427DFFFF, -63, -64, "b", None)
        new = decode.patch(raw, [event], False)
        self.assertEqual(sum(a != b for a, b in zip(new, raw, strict=True)), 1)
        self.assertEqual(g.array(g.initializers(onnx.load_from_string(new))["b"], "i1")[1, 0], -64)
        for events in ([event, event], [replace(event, alternate=-60)], [replace(event, channel=4)]):
            with self.assertRaises(ValueError):
                decode.patch(raw, events, False)

    def test_rounding(self):
        words = np.asarray([[0x3e8f, 0xbe0f, 0, 0x8000, 0x3e0f]], "<u2")
        peak, scale, zero, table, changed, stats = q.classify(words, True)
        self.assertEqual((peak, q.u32(scale), zero), (0x3e8f, 0x3b102041, 0))
        self.assertEqual(table[words].tolist(), [[127, -63, 0, 0, 63]])
        self.assertEqual(changed[0xbe0f], (0x427dffff, -63, -64))
        self.assertEqual((stats["ideal"], stats["half_peaks"]), (2, 2))
        with self.assertRaises(ValueError):
            q.error_ceil([1.0], 254.0, [[0.6]])

    def test_compiler_edits(self):
        record = dict(input=1, output=0, bf16=0xbe0f, source_offset=42, scale=0x3b102041,
                      original=-63, alternate=-64)
        raw = np.asarray([[0x3e8f, 0xbe0f]], "<u2")
        weight = np.asarray([[127], [-63]], "i1")

        def edits(*entries):
            return compiler.verify_edits(entries, "x", raw, 40, 0x3b102041, 0x3e8f, weight, [])

        self.assertEqual(edits(record).tolist(), [[127], [-64]])
        for key, value in (("scale", 42), ("source_offset", 40), ("bf16", 0xbe10),
                           ("alternate", 64), ("input", False)):
            with self.assertRaises(ValueError):
                edits({**record, key: value})
        with self.assertRaises(ValueError):
            edits(record, dict(record, original=-64, alternate=-63))


if __name__ == "__main__":
    unittest.main()
