"""Tests for the composed-program readback convention (C-688)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rk1828_io_view as io_view


class IoViewTest(unittest.TestCase):
    def test_roundtrip(self):
        rs = np.random.RandomState(1)
        mat = rs.rand(32, 5).astype(np.float32)
        flat = io_view.to_blocked(mat)
        back = io_view.to_planar(flat, 32, 5)
        np.testing.assert_array_equal(back, mat)

    def test_block_order(self):
        mat = np.arange(32 * 3, dtype=np.float32).reshape(32, 3)
        flat = io_view.to_blocked(mat)
        # first block = channels 0..15, token-major, channel fastest
        self.assertEqual(flat[0], mat[0, 0])
        self.assertEqual(flat[1], mat[1, 0])
        self.assertEqual(flat[16], mat[0, 1])
        self.assertEqual(flat[16 * 3], mat[16, 0])

    def test_compose_expect_matches_the_device_identity(self):
        rs = np.random.RandomState(2)
        conv = rs.rand(32, 4).astype(np.float32)
        fac = rs.rand(32, 4).astype(np.float32)
        expect = io_view.compose_expect(conv, fac)
        a16 = np.float16(conv).astype(np.float32)
        b16 = np.float16(fac).astype(np.float32)
        manual = io_view.to_planar(np.float16(a16.reshape(-1) * io_view.to_blocked(b16)).astype(np.float32), 32, 4)
        np.testing.assert_array_equal(expect, manual)


    def test_add_op(self):
        rs = np.random.RandomState(3)
        conv = rs.rand(32, 4).astype(np.float32)
        fac = rs.rand(32, 4).astype(np.float32)
        a16 = np.float16(conv).astype(np.float32)
        b16 = np.float16(fac).astype(np.float32)
        manual = io_view.to_planar(np.float16(a16.reshape(-1) + io_view.to_blocked(b16)).astype(np.float32), 32, 4)
        np.testing.assert_array_equal(io_view.compose_expect(conv, fac, op="add"), manual)
        with self.assertRaises(ValueError):
            io_view.compose_expect(conv, fac, op="sub")

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            io_view.to_blocked(np.zeros((10, 4)))
        with self.assertRaises(ValueError):
            io_view.to_planar(np.zeros(7), 32, 4)


if __name__ == "__main__":
    unittest.main()
