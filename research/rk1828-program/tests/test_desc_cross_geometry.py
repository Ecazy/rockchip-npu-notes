"""Composition rules must hold on a geometry Layer 0 never had.

The three descriptor bodies below were measured by emulating
results/2026-12-10-operator-lowering/MatMul-128x64/model.rknn (M=128, N=64, K=64).
SmolLM Layer 0 has no 128x64 GEMM, so reproducing them is a cross-geometry check of the
body formulas rather than a round trip of the layer profile.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_desc_compose as DC  # noqa: E402

LANE1_READ = 0xF8000000
LANE1_WRITE = 0x18339CE7
TAIL = [0x1, 0x0, 0x0, 0x0, 0x90001F, 0x1F, 0x0, 0x301F, 0x1, 0x80000000, 0x80000000,
        0x70500, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0]
READ_BODY = [0x40804411, LANE1_READ, 0x0, 0x0, 0x7F0000, 0x1F001F, 0x7F, 0x0, 0x0, 0x0,
             0x80, 0x0]
GEMM_BODY = [0x40802290, LANE1_READ, 0xFBFFFBFF, 0x0, 0x7F, 0x3F003F, 0x7F, 0x0, 0x0, 0x0,
             0x80, 0x0]
WRITE_BODY = [0x40804411, LANE1_WRITE, 0x0, 0x0, 0x30007, 0x7007F, 0xF0003, 0x0, 0x0, 0x1C,
              0x4, 0x0]


class CrossGeometryComposeTest(unittest.TestCase):
    def assert_body(self, got, expected, ignore=()):
        self.assertIsNotNone(got)
        for index in range(12):
            if index in ignore:
                continue
            self.assertEqual(got[index], expected[index],
                             "word %d: composed 0x%x, measured 0x%x"
                             % (index, got[index], expected[index]))

    def test_read_body_matches_128x64(self):
        got = DC.compose(0x40804411, {"R": 128, "S": 32, "padded": True}, LANE1_READ, TAIL)
        self.assert_body(got[:12], READ_BODY)

    def test_gemm_body_matches_128x64(self):
        got = DC.compose(0x40802290, {"R": 128, "S": 64, "rows": 128}, LANE1_READ, TAIL)
        self.assert_body(got[:12], GEMM_BODY)

    def test_write_body_matches_128x64(self):
        got = DC.compose(0x40804411, {"R": 4, "S": 128, "variant": "b"}, LANE1_WRITE, TAIL)
        self.assert_body(got[:12], WRITE_BODY)

    def test_write_word9_is_seven_times_the_block_count(self):
        for block_count, expected in ((4, 28), (18, 126), (36, 252)):
            got = DC.compose(0x40804411, {"R": block_count, "S": 128, "variant": "b"},
                             LANE1_WRITE, TAIL)
            self.assertEqual(got[9], expected, "block count %d" % block_count)

    def test_layer_gemm_formula_is_unchanged(self):
        got = DC.compose(0x40802290, {"R": 280, "S": 576}, LANE1_READ, TAIL)
        self.assertEqual(got[10], 280)
        self.assertEqual(got[11], 0)
        self.assertEqual(got[4], 279)


if __name__ == "__main__":
    unittest.main()
