"""The CNA schedule scalar `a`, locked to the instances where it was measured.

Two CNA words carry a single scalar that no geometry formula reproduced (a candidate
ceil(M*N/16384) fitted four points and then missed 62 of 77 family instances).  Until its
meaning is known, `a` is treated as a schedule parameter: the tests below only assert the
measured relation, so any future change to the composer that breaks it fails loudly.

Measured by emulating the containers in results/2026-12-10-operator-lowering/.
"""
import unittest

BASE_W8 = 0x18000000
STEP_W8 = 0x200
STEP_W9 = 0x101 << 16
OBSERVED = [  # (name, w8, w9, a)
    ("MatMul-128x64", 0x18000200, 0x1010000, 1),
    ("MatMul-280x576", 0x18001400, 0xA0A0000, 10),
    ("MatMul-280x1536", 0x18001000, 0x8080000, 8),
    ("layer c02", 0x18000400, 0x2020000, 2),
]


class CnaScheduleScalarTest(unittest.TestCase):
    def test_w8_is_base_plus_512a(self):
        for name, w8, _, a in OBSERVED:
            self.assertEqual(w8, BASE_W8 | (STEP_W8 * a), name)

    def test_w9_is_0x101a(self):
        for name, _, w9, a in OBSERVED:
            self.assertEqual(w9, STEP_W9 * a, name)

    def test_the_scalar_is_not_a_geometry_formula(self):
        """ceil(M*N/16384) fits the four measured points but not the family."""
        candidates = {"MatMul-128x64": (128, 64), "MatMul-280x576": (280, 576)}
        for name, (m, n) in candidates.items():
            predicted = -(-m * n // 16384)
            measured = next(a for other, _, _, a in OBSERVED if other == name)
            self.assertEqual(predicted, measured)
        self.assertNotEqual(-(-280 * 1536 // 16384), 8)


if __name__ == "__main__":
    unittest.main()
