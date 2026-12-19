"""Pin the measured layout formulas (CLAIMS C-1674/C-1675/C-1685/C-1693)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import rk1828_layout as L


class PackTransform(unittest.TestCase):
    """Single-point probes from C-1674 and C-1675."""

    def test_pack1_samples(self):
        for (r, c), out in {
            (0, 0): 0, (0, 1): 16, (0, 2): 32, (0, 16): 256, (0, 32): 512,
            (1, 0): 1, (1, 16): 257, (8, 0): 8, (16, 0): 9216, (279, 0): 156679,
        }.items():
            self.assertEqual(L.pack1_pos(r, c), out, (r, c))

    def test_three_pack_samples(self):
        for (r, c), out in {
            (0, 0): 0, (0, 1): 1, (1, 0): 16, (0, 16): 4608, (16, 0): 256, (279, 0): 4464,
        }.items():
            self.assertEqual(L.three_pack_pos(r, c), out, (r, c))

    def test_three_pack_is_a_bijection(self):
        seen = set()
        for r in range(0, L.ROWS, 7):
            for c in range(L.COLS):
                seen.add(L.three_pack_pos(r, c))
        self.assertEqual(len(seen), len(range(0, L.ROWS, 7)) * L.COLS)

    def test_fourth_stage_covers_every_gemm_input(self):
        positions = set()
        for row in range(L.ROWS):
            for column in range(L.COLS):
                position = L.compact_padded_pos(L.three_pack_pos(row, column))
                self.assertEqual(position, L.gemm_read_pos(row, column))
                positions.add(position)
        self.assertEqual(positions, set(range(L.ROWS * L.COLS)))

    def test_compaction_rejects_padding_and_outside_addresses(self):
        for panel in range(L.PANELS):
            with self.assertRaises(ValueError):
                L.compact_padded_pos(panel * L.PADDED + L.PANEL)
        for position in (-1, L.PANELS * L.PADDED, 0.5):
            with self.assertRaises(ValueError):
                L.compact_padded_pos(position)


class GemmRows(unittest.TestCase):
    """Single-point probes from C-1685 and C-1693."""

    def test_row_samples(self):
        for (r, c), out in {
            (0, 0): 0, (8, 0): 8, (0, 16): 8, (1, 16): 9, (0, 32): 16, (8, 16): 16,
        }.items():
            self.assertEqual(L.gemm_output_row(r, c), out, (r, c))

    def test_overflow_row_is_unbounded(self):
        self.assertEqual(L.gemm_output_row(279, 16), 287)
        self.assertEqual(L.gemm_output_row(272, 16), 280)

    def test_overflow_writes_spill_into_the_next_panel(self):
        """(279,16) spills: j in panel 1 lands at 9072 (panel 2, row 7)."""
        self.assertEqual(L.gemm_output_pos(279, 16, 16), L.PANEL + 287 * 16)
        self.assertEqual(L.gemm_output_pos(279, 16, 32), 2 * L.PANEL + 287 * 16)
        self.assertEqual(L.gemm_output_pos(0, 16, 0), 8 * 16)
    def test_read_stride_is_4480_not_4608(self):
        """C-1707: write stride 4608, read stride 4480."""
        self.assertEqual(L.gemm_read_pos(0, 16), L.PANEL)
        self.assertNotEqual(L.gemm_read_pos(0, 16), L.PADDED)
        self.assertEqual(L.three_pack_pos(0, 16), L.PADDED)


if __name__ == "__main__":
    unittest.main()
