"""P2-E RoPE NBUF host/event layout offline tests (no device access)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import rk1828_raw_device as RD  # noqa: E402
import rk1828_rope_nbuf_host as R  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402


class RopeNbufHostTests(unittest.TestCase):
    def test_layout_matches_p2c_same_domain_design(self):
        self.assertEqual(R.NBUF_INPUT_OFF, 0)
        self.assertEqual(R.NBUF_COS_OFF, 35840)
        self.assertEqual(R.NBUF_SIN_OFF, 71680)
        self.assertEqual(R.NBUF_ROPE_END, 107520)
        self.assertEqual(R.NBUF_ROPE_END, 105 * 1024)
        self.assertTrue(R.COPY_OFF < 0x8000 < R.COPY_END)
        self.assertEqual(R.COPY_OFF + R.ROPE_ACT_BYTES, R.COPY_END)
        self.assertEqual(R.GUARD_OFF_AFTER, R.COPY_END)
        self.assertEqual(R.GUARD_BYTES, 256)

    def test_rope_data_finite_and_packed_sizes(self):
        xh, cos, sin, rot = R.make_rope_data()
        self.assertEqual(xh.shape, (280, 64))
        self.assertEqual(rot.shape, (64, 64))
        for arr in (xh, cos, sin, rot):
            self.assertTrue(np.isfinite(arr.astype(np.float32)).all())
        self.assertEqual(WP.pack_act(xh, 16).astype("<f2").tobytes().__len__(), 35840)
        self.assertEqual(WP.pack_act(cos, 16).astype("<f2").tobytes().__len__(), 35840)
        self.assertEqual(WP.pack_matrix(rot).astype("<f2").tobytes().__len__(), 8192)
        copy_b = R.make_copy_data()
        self.assertEqual(len(copy_b), 35840)
        self.assertTrue(np.isfinite(np.frombuffer(copy_b, dtype="<f2").astype(np.float32)).all())

    def test_full_events_compile_to_l1_without_device(self):
        T = R._load_templates()
        events = (
            [R._poll()]
            + R._set_path(R.AXI_N1_DRAM_TO_NBUF, R.ADDRSEL_N1, R.ADDR7_NBUF)
            + R._copy_kick(0x82000, R.NBUF_INPUT_OFF, 35840)
            + R._copy_kick(0x8A000, R.NBUF_COS_OFF, 35840)
            + R._copy_kick(0x92000, R.NBUF_SIN_OFF, 35840)
            + R._set_path(R.AXI_N3_NBUF_TO_DRAM, R.ADDRSEL_N3, R.ADDR7_NBUF)
            + R._template_kick(T["multiply"], {"input": R.NBUF_INPUT_OFF, "table": R.NBUF_COS_OFF, "output": 0x9A000})
            + R._template_kick(T["multiply"], {"input": R.NBUF_INPUT_OFF, "table": R.NBUF_SIN_OFF, "output": 0xA2000})
            + R._set_path(R.AXI_DEFAULT, 0, R.ADDR7_DEFAULT)
            + R._template_kick(T["rotation_add"], {"input": 0xA2000, "residual": 0x9A000, "weight": 0xAA000, "output": 0xB2000})
        )
        img = RD.compile_events_to_l1(events, prepend_init_prefix=True)
        self.assertEqual(img[:4], b"RV32")
        hdr = RD.parse_l1_descriptor_header(img)
        self.assertEqual(hdr["magic_hex"], f"0x{RD.L1_MAGIC:08x}")
        self.assertGreater(hdr["op_count"], 40)
        self.assertGreater(hdr["poll_limit"], 0)


if __name__ == "__main__":
    unittest.main()
