from pathlib import Path
import struct
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rk1828_pipeline_prepare import pack_input


class PipelinePrepareTests(unittest.TestCase):
    def test_native_pack_has_correct_channels_padding_and_injection(self):
        value = np.arange(8 * 280, dtype=np.float32).reshape(1, 8, 20, 14) / 64
        raw, rounded = pack_input(value, 3, 3)
        native = np.frombuffer(raw[:8960], dtype="<f2").reshape(20, 14, 16)
        self.assertTrue(np.array_equal(native[:, :, :8].transpose(2, 0, 1)[None], rounded))
        self.assertFalse(native[:, :, 8:].any())
        self.assertEqual(len(raw), 9216)
        self.assertEqual(struct.unpack_from("<I", raw, 8968)[0], 3)
        self.assertEqual(raw[8972:], bytes(244))

    def test_nonfinite_and_native_overflow_input_are_rejected(self):
        for value in (float("nan"), float("inf"), 100000.):
            with self.assertRaises(ValueError):
                pack_input(np.full((1, 8, 20, 14), value), 0, 3)

    def test_wrong_shape_and_failure_index_are_rejected(self):
        with self.assertRaises(ValueError):
            pack_input(np.zeros((1, 7, 20, 14)), 0, 3)
        with self.assertRaises(ValueError):
            pack_input(np.zeros((1, 8, 20, 14)), 4, 3)


if __name__ == "__main__":
    unittest.main()
