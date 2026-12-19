"""Regression anchor for C-688: the composed Conv->Mul result is bit-exact under the convention."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_io_view as io_view

EVIDENCE = ROOT / "results" / "2026-12-05-numeric-convention" / "m17" / "c688.npz"


@unittest.skipUnless(EVIDENCE.exists(), "C-688 device evidence not archived")
class ComposedConvMulTest(unittest.TestCase):
    def test_blocked_factor_reproduces_the_device_exactly(self):
        d = np.load(EVIDENCE)
        conv = d["conv_readback"].astype(np.float32)
        factor = d["c"].astype(np.float32)
        got = d["composed_blocked_b"].astype(np.float32)
        expect = io_view.compose_expect(conv, factor)
        np.testing.assert_array_equal(got, expect)

    def test_planar_factor_does_not(self):
        d = np.load(EVIDENCE)
        conv = d["conv_readback"].astype(np.float32)
        factor = d["c"].astype(np.float32)
        got = d["composed_blocked_b"].astype(np.float32)
        wrong = io_view.to_planar(conv.reshape(-1) * factor.reshape(-1), 576, 280)
        self.assertGreater(float(np.abs(got - wrong).max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
