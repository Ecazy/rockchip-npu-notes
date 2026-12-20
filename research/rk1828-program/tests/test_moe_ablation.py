#!/usr/bin/env python3
"""Offline checks for complete-sublayer ablation setup/descriptors."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_ablation as AB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_layout as ML  # noqa: E402

ABL = ROOT / "results/2026-12-20-moe-ablation"
SCRATCH = {"x_row": 0x100000, "xnative": 0x200000, "S": 0x300000, "Z": 0x400000, "F": 0x500000}
W = {"Wg": 0x600000, "Wu": 0x800000, "Wd": 0xA00000}


class AblationOfflineTests(unittest.TestCase):
    def test_frozen_budget_and_prepare(self):
        b = json.loads((ABL / "ablation_budget.json").read_text())
        self.assertTrue(b["frozen_before_device_run"])
        self.assertEqual(b["baseline_routed"]["atol"], 0.01)
        self.assertEqual(b["reduced_routed"]["atol"], 0.02)
        self.assertIn("m4_bucket", b["arms"])
        self.assertIn("dynreduce", b["arms"])
        self.assertIn("chain2", b["arms"])
        self.assertIn("unbatched", b["arms"])
        prep = json.loads((ABL / "ablation_prepare.json").read_text())
        for rn in ("R_T1_sample", "R_T32_calibration", "R_T128_seed2026121910"):
            self.assertIn(rn, prep["routes"])
            p = ROOT / "results/2026-12-19-moe-baseline2/routes" / rn
            self.assertTrue((p / "X.npy").exists())

    def test_m4_descriptor_uses_distinct_xrow_and_audits(self):
        img, meta = AB._compile_m4(SCRATCH, W, 0x110000, SCRATCH["F"])
        self.assertEqual(meta["op_count"], 1094)
        self.assertEqual(meta["expected_polls"], 8)
        self.assertTrue(ML._branch_audit(img, 0x126A2A00)["ok"])

    def test_reduced_descriptor_audits_with_tail_t2(self):
        img, meta = AB._compile_reduced(SCRATCH, W, 0x120000, SCRATCH["F"], 0x700000, 0x780000)
        self.assertEqual(meta["op_count"], 1094)
        self.assertTrue(ML._branch_audit(img, 0x126A2B00)["ok"])


if __name__ == "__main__":
    unittest.main()
