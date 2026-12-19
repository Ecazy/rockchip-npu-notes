import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
from rk1828_gemm_tiling import max_rows, row_tiles


class EmpiricalRowTiling(unittest.TestCase):
    def test_compiler_boundaries(self):
        measured = {64: 2560, 128: 1280, 256: 640, 512: 320, 576: 284,
                    640: 256, 768: 213, 896: 182, 1008: 162, 1024: 160,
                    1040: 126, 1280: 102, 1536: 85, 1792: 73, 2048: 64,
                    3072: 32, 3584: 18, 4096: 16, 5120: 6}
        for inner, expected in measured.items():
            self.assertEqual(max_rows(inner), expected)

    def test_boundary_split_and_aligned_alternative(self):
        self.assertEqual(row_tiles(85, 1536), [85])
        self.assertEqual(row_tiles(86, 1536), [85, 1])
        self.assertEqual(row_tiles(280, 1536), [85, 85, 85, 25])
        self.assertEqual(row_tiles(280, 1536, 16), [80, 80, 80, 40])

    def test_full_coverage_and_budget(self):
        for rows in (1, 84, 85, 86, 280, 512, 700):
            for inner in (256, 576, 1040, 1536, 3072):
                for alignment in (1, 16):
                    tiles = row_tiles(rows, inner, alignment)
                    self.assertEqual(sum(tiles), rows)
                    self.assertTrue(all(0 < tile <= max_rows(inner) for tile in tiles))
                    self.assertTrue(all(tile % alignment == 0 for tile in tiles[:-1]))

    def test_rejects_unsupported_policy_domain(self):
        for inner in (0, -16, 577, 6144, 1.5):
            with self.assertRaises(ValueError):
                max_rows(inner)
        for rows, alignment in ((0, 1), (280, 0), (280, 1.5)):
            with self.assertRaises(ValueError):
                row_tiles(rows, 1536, alignment)
        with self.assertRaisesRegex(ValueError, 'budget'):
            row_tiles(64, 5120, 16)
