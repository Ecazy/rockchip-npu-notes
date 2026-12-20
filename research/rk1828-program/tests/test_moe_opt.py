#!/usr/bin/env python3
"""Offline checks for completion-opt, dynamic-reduction and exchange-bench helpers."""
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dynreduce as DR  # noqa: E402
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_moe_exchange_bench as EB  # noqa: E402


class TokenAndDynamicReduceOfflineTests(unittest.TestCase):
    def test_token_source_is_monotonic_and_above_normal_limit(self):
        s = MC.SubmissionTokenSource()
        a, b = s.next(), s.next()
        self.assertGreater(a, 25_000_000)
        self.assertEqual(b, a + 1)
        t = MC.SubmissionTokenSource(25_000_000)
        self.assertEqual(t.next(), 25_000_001)
        with self.assertRaises(ValueError):
            MC.SubmissionTokenSource(24_999_999)

    def test_dynamic_reduce_descriptor_and_rowmap(self):
        scratch = {"x_row": 0x69CD00, "xnative": 0x6A4F00, "S": 0x6AD100,
                   "Z": 0x6AF200, "F": 0x6B1400, "P": 0x6B9600, "rowmap": 0x739800}
        w = {"Wg": 0x739C00, "Wu": 0x939C00, "Wd": 0xB39C00}
        img, meta = DR.compile_reduced(scratch, w, scratch["P"], scratch["rowmap"])
        self.assertEqual(meta["op_count"], 1094)
        self.assertEqual(meta["expected_polls"], 8)
        for base in (0x126A2A00, 0x126A2B00):
            rep = DR.branch_audit(img, base)
            self.assertTrue(rep["ok"], rep)
            self.assertEqual(rep["control_count"], 58)
        post = DR.build_reduce_asm(scratch["F"], scratch["P"], scratch["rowmap"])
        self.assertIn("e16, m8", post)
        self.assertNotIn("a2", post)
        task = {"rows": [{"group_row": 0, "token": 21, "alpha": 0.25},
                         {"group_row": 2, "token": 7, "alpha": 1.0}]}
        rm = DR.build_rowmap(task)
        self.assertEqual(len(rm), 512)
        self.assertEqual(list(struct.unpack_from("<4e", rm, 0)), [0.25, 0.25, 0.25, 0.25])
        self.assertEqual(struct.unpack_from("<II", rm, 32), (21 * 2048 * 2, 1))
        self.assertEqual(list(struct.unpack_from("<4e", rm, 2 * 64)), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(struct.unpack_from("<II", rm, 2 * 64 + 32), (7 * 2048 * 2, 1))
        # Unused group rows keep flag=0 so device skips them.
        self.assertEqual(struct.unpack_from("<I", rm, 1 * 64 + 36)[0], 0)


class ExchangeBenchOfflineTests(unittest.TestCase):
    def test_corrected_one_port_modes(self):
        self.assertEqual(EX.cross_axi_values(0, 1, "read")["axi_sel"], 0x2ABA4)
        self.assertEqual(EX.cross_axi_values(0, 1, "write")["axi_sel"], 0x2EAA4)
        # simultaneous both mode is the explicit failure-control value, never used by bench
        self.assertEqual(EX.cross_axi_values(0, 1, "both")["axi_sel"], 0x2EBA4)

    def test_single_and_pattern_descriptors(self):
        src_local = 0x100000 + EB.OFF
        dst_local = 0x200000 + EB.OFF
        for mode in ("read", "write"):
            img = EB._build_single(src_local, dst_local, 4096, src_core=0, dst_core=1,
                                   ext_mode=mode)
            meta = MC.descriptor_meta_from_image(img)
            self.assertEqual(meta["op_count"], 27)
            self.assertEqual(meta["expected_polls"], 2)
            self.assertEqual(meta["action_count"], 1)
            self.assertTrue(EB._branch_audit(img, 0x126A2A00)["ok"])
        fan = EB._build_write_fanout(src_local, [(1, 0x200000 + EB.OFF),
                                                 (2, 0x300000 + EB.OFF),
                                                 (3, 0x400000 + EB.OFF)], 4096, 0)
        meta = MC.descriptor_meta_from_image(fan)
        self.assertEqual(meta["action_count"], 3)
        self.assertEqual(meta["expected_polls"], 6)
        self.assertTrue(EB._branch_audit(fan, 0x126A2B00)["ok"])
        gat = EB._build_read_gather([(1, 0x200000 + EB.OFF), (2, 0x300000 + EB.OFF),
                                     (3, 0x400000 + EB.OFF)], 0x100000 + EB.OFF, 8192, 0)
        meta = MC.descriptor_meta_from_image(gat)
        self.assertEqual(meta["action_count"], 3)
        self.assertEqual(meta["expected_polls"], 6)
        self.assertTrue(EB._branch_audit(gat, 0x126A2A00)["ok"])


if __name__ == "__main__":
    unittest.main()
