#!/usr/bin/env python3
"""Offline tests for P0-P3 deep-study helpers and archived model artifacts."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_layout as ML  # noqa: E402
import rk1828_moe_output_return as OR  # noqa: E402
import rk1828_moe_small_m as P0  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402

DEEP = ROOT / "results/2026-12-20-moe-deep"
BASE = {"x_row": 0x100000, "xnative": 0x200000, "S": 0x300000, "Z": 0x400000,
        "F": 0x500000, "Wg": 0x600000, "Wu": 0x800000, "Wd": 0xA00000}


class SmallMOfflineTests(unittest.TestCase):
    def test_supported_small_m_descriptors_compile_and_audit(self):
        for M in (4, 8, 16, 32):
            events, outputs = ME.plan_buffers_and_events("full", BASE, M=M)
            img = ME.compile_plan(events)
            meta = MC.descriptor_meta_from_image(img)
            self.assertEqual(meta["op_count"], 1094)
            self.assertEqual(meta["expected_polls"], 8)
            self.assertTrue(ML._branch_audit(img, 0x126A2A00)["ok"])
            self.assertEqual(outputs["F"], (M, 2048))
            sizes = ME.required_buffer_sizes("full", M=M)
            self.assertEqual(sizes["x_row"], M * 2048 * 2)
            self.assertEqual(sizes["F"], M * 2048 * 2)

    def test_p0_prepare_frozen_artifacts(self):
        prep = json.loads((DEEP / "p0_prepare.json").read_text())
        self.assertTrue(prep["frozen_before_device_run"])
        self.assertEqual(prep["m_list"], [1, 2, 3, 4, 5, 6, 7, 8, 16, 32])
        for key in ("G", "U", "Z", "F"):
            p = DEEP / prep["reference"]["files"][key]["path"]
            self.assertTrue(p.exists())
        self.assertEqual(prep["input"]["shape"], [32, 2048])


class OutputReturnOfflineTests(unittest.TestCase):
    def test_compact_asm_compiles_with_tail_t2(self):
        events, _ = ME.plan_buffers_and_events("full", BASE, M=8)
        for k in (1, 2, 4, 7):
            post = OR.build_compact_asm(BASE["F"], 0x900000, k)
            img = RD.compile_events_to_l1(events, prepend_init_prefix=True,
                                          append_final_poll=False, poll_limit=25_000_000,
                                          avoid_branch_512b_end=True, post_asm=post,
                                          enable_zvfh=True, tail_core_reg="t2")
            meta = MC.descriptor_meta_from_image(img)
            self.assertEqual(meta["op_count"], 1094)
            self.assertTrue(ML._branch_audit(img, 0x126A2B00)["ok"])

    def test_route_d2h_budget_stats(self):
        stats = OR.route_output_budget_stats()
        t32 = stats["R_T32_calibration"]
        self.assertEqual(t32["current_full8_d2h_bytes"], 4227072)
        self.assertEqual(t32["theoretical_valid_bytes"], 1048576)
        self.assertEqual(t32["bucket_M4_or_M8_d2h_bytes"], 2277376)
        t128 = stats["R_T128_seed2026121910"]
        self.assertEqual(t128["current_full8_d2h_bytes"], 8683520)
        self.assertEqual(t128["theoretical_valid_bytes"], 4194304)
        self.assertEqual(t128["bucket_M4_or_M8_d2h_bytes"], 5931008)


class SubmitBatchAndModelOfflineTests(unittest.TestCase):
    def test_chain_descriptor_offline(self):
        events, _ = ME.plan_buffers_and_events("full", BASE, M=8)
        # second F output buffer
        base2 = dict(BASE); base2["F"] = 0xB00000
        ev2, _ = ME.plan_buffers_and_events("full", base2, M=8)
        img = ME.compile_plan(events + ev2)
        meta = MC.descriptor_meta_from_image(img)
        self.assertEqual(meta["op_count"], 2175)
        self.assertEqual(meta["expected_polls"], 16)
        self.assertTrue(ML._branch_audit(img, 0x126A2A00)["ok"])

    def test_p3_model_validation_artifacts(self):
        model = json.loads((DEEP / "p3_model.json").read_text())
        val = json.loads((DEEP / "p3_validation.json").read_text())
        self.assertEqual(model["schema"], "rk1828-moe-cost-model-v1")
        for rn, f in model["route_features"].items():
            self.assertTrue(f["N_task_formula_matches_plan"], rn)
            self.assertEqual(f["rounds"], f["max_core_tasks"], rn)
        m = val["validation"]["token_eval_full_all_routes"]
        self.assertLess(m["metrics_alt"]["mape_pct"], 5.0)
        self.assertLessEqual(m["metrics_alt"]["max_ape_pct"], 5.0)
        self.assertLess(val["validation"]["heldout_p3_session"]["metrics_T_gt1"]["mape_pct"], 5.0)


if __name__ == "__main__":
    unittest.main()
