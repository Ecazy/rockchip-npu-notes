#!/usr/bin/env python3
"""Offline and archive regression tests for the W4A16 follow-up (Q1/Q2/Q3)."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_w4a16_param as W4P  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-w4a16-followup"
RUNS = ARCH / "runs"
SCRATCH = {"x_row": 0x100000, "xnative": 0x110000, "S": 0x120000,
           "Z": 0x130000, "F": 0x140000}


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class FollowupParamTests(unittest.TestCase):
    def test_fp16_chain_descriptor_and_params(self):
        for ma, mb in ((4, 4), (4, 8), (8, 4), (8, 8)):
            img, meta = W4P.compile_fp16_chain_descriptor(
                SCRATCH, f0_local=SCRATCH["F"], f1_local=0x150000,
                marker_local=0x160000, param_table_local=0x170000, M0=ma, M1=mb)
            self.assertEqual(len(img), 39744)
            self.assertEqual(meta["op_count"], 2175)
            self.assertEqual(meta["expected_polls"], 16)
            self.assertEqual(meta["param_table_words"], 8)
            self.assertEqual(meta["param_table_bytes"], 32)
            exp = meta["marker_expected"]
            self.assertEqual([x["completed_ops"] for x in exp], [1094, 2175])
            self.assertEqual([x["polls_done"] for x in exp], [8, 16])
            self.assertTrue(W4.branch_tail_audit(
                img, 0x180000, tail_bytes=4, extra_residues_mod256=(0xF0,))["ok"])
        addrs = {"Wg": 0x10000, "Wu": 0x20000, "Wd": 0x30000}
        vals, blob = W4P.pack_fp16_chain_params(addrs, addrs, 0x40000, 0x50000)
        self.assertEqual(len(vals), 8)
        self.assertEqual(len(blob), 32)
        self.assertEqual(vals, [0x10000, 0x20000, 0x30000, 0x40000,
                                0x10000, 0x20000, 0x30000, 0x50000])


@unittest.skipUnless((RUNS / "chain3_dev/result.json").exists(),
                     "W4A16 follow-up archive not present")
class FollowupArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q1 = _load("analysis/perf_differential.json")
        cls.q2 = _load("analysis/chain3_summary.json")
        cls.q3 = _load("analysis/chain_combo_summary.json")
        cls.cons = _load("analysis/followup_summary.json")

    def test_q1_performance_differential(self):
        q1 = self.q1
        self.assertEqual(len(q1["by_condition"]), 26)
        agg = q1["aggregate_mixed_cpu_shared"]
        self.assertEqual(agg["n"], 13)
        self.assertAlmostEqual(agg["total_ms"]["fp16_mean"], 19.358, places=2)
        self.assertAlmostEqual(agg["total_ms"]["g32_mean"], 17.476, places=2)
        self.assertAlmostEqual(agg["total_ms"]["delta_mean"], -1.882, places=2)
        self.assertLess(agg["routed_card_compute"]["delta_mean"], -1.5)
        self.assertLess(abs(agg["routed_h2d"]["delta_mean"]), 0.1)
        self.assertLess(abs(agg["routed_d2h"]["delta_mean"]), 0.1)
        self.assertLess(abs(agg["routed_combine_reduce"]["delta_mean"]), 0.05)
        self.assertLess(abs(agg["shared_expert_ffn"]["delta_mean"]), 0.1)
        cons = self.cons["q1_performance"]
        self.assertAlmostEqual(cons["card_share_of_mean_wall_saving"], 0.874, places=2)
        detailed = q1["chain_combo_L1_detailed_split"]["aggregate_by_arm"]
        self.assertAlmostEqual(detailed["fp16_single"]["total_ms"]["mean"], 17.928, places=2)
        self.assertAlmostEqual(detailed["g32_chain2"]["total_ms"]["mean"], 14.030, places=2)
        self.assertLess(detailed["g32_chain2"]["routed_submit_call"]["mean"],
                        detailed["fp16_single"]["routed_submit_call"]["mean"])
        self.assertLess(detailed["g32_single"]["routed_card_compute"]["mean"],
                        detailed["fp16_single"]["routed_card_compute"]["mean"])

    def test_q2_three_layer_propagation(self):
        r = _load("runs/chain3_dev/result.json")
        self.assertTrue(r["ok"] and r["leak_ok"] and r["err_event_zero"])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(len(r["stages"]), 6)
        self.assertTrue(all(s["ok"] and s["completion_validation_ok"] for s in r["stages"]))
        glue = r["glue_baseline_check"]
        self.assertTrue(glue["layer1_input_exact"] and glue["layer2_input_exact"])
        self.assertEqual(glue["layer2_max_abs"], 0.0)
        q2 = self.q2
        self.assertTrue(q2["ok"] and q2["all_stage_verification_ok"])
        self.assertTrue(all(v["router_alignment"]["router_ok"]
                            for v in q2["stages"].values()))
        self.assertTrue(all(all(v["router_recompute_exact"].values())
                            for v in q2["stages"].values()))
        self.assertLess(q2["hidden_deviation"]["X1_g32_vs_fp16"]["rel_l2"], 0.05)
        self.assertLess(q2["hidden_deviation"]["X2_g32_vs_fp16"]["rel_l2"], 0.07)
        self.assertGreater(q2["output_deviation"]["Y2_g32_vs_fp16"]["rel_l2"], 0.13)
        self.assertLess(q2["output_deviation"]["Y2_g32_vs_fp16"]["rel_l2"], 0.15)
        rp = q2["router_propagation"]
        self.assertEqual(rp["L0_g32_vs_fp16"]["tokens_changed_set"], 0)
        self.assertEqual(rp["L1_g32_vs_fp16"]["tokens_changed_set"], 15)
        self.assertEqual(rp["L2_g32_vs_fp16"]["tokens_changed_set"], 10)
        self.assertEqual(rp["L1_g32_vs_fp16"]["same_slot_count"], 442)
        self.assertEqual(rp["L2_g32_vs_fp16"]["same_slot_count"], 412)
        final = q2["final_output_error"]
        self.assertEqual(final["L2_router_changed_tokens"]["count"], 10)
        self.assertGreater(final["L2_router_changed_tokens"]["Y2_rel_l2_mean_changed"],
                           2.0 * final["L2_router_changed_tokens"]["Y2_rel_l2_mean_unchanged"])

    def test_q3_chain2_stacking(self):
        r = _load("runs/chain_combo_L1/result.json")
        self.assertTrue(r["ok"] and r["leak_ok"] and r["err_event_zero"])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(len(r["records"]), 100)
        for c in r["records"]:
            self.assertTrue(c["ok"] and c["verification"]["ok"], c["request_id"])
            self.assertTrue(c["router_alignment"]["ids_exact"])
            if c["chain_mode"]:
                self.assertTrue(c["completion"]["marker_validation_all_ok"])
        q3 = self.q3
        self.assertTrue(q3["all_requests_verified"])
        self.assertTrue(q3["all_single_chain_Y_sha_equal"])
        self.assertTrue(q3["chain_branch_audit_all_ok"])
        self.assertEqual(q3["chain_setup"]["fp16"]["chain_descriptor_count"], 16)
        self.assertEqual(q3["chain_setup"]["w4a16_g32"]["chain_descriptor_count"], 16)
        self.assertEqual(q3["chain_setup"]["fp16"]["chain_descriptor_bytes"], 635904)
        self.assertEqual(q3["chain_setup"]["w4a16_g32"]["chain_descriptor_bytes"], 640000)
        gains = q3["aggregate_gains"]
        self.assertAlmostEqual(gains["combined_g32_chain2_vs_fp16_single"]["mean"], 1.263, places=3)
        self.assertAlmostEqual(gains["combined_g32_chain2_vs_fp16_single"]["median"], 1.273, places=3)
        self.assertGreater(gains["combined_g32_chain2_vs_fp16_single"]["min"], 1.1)
        self.assertGreater(gains["chain2_on_g32_single_vs_chain2"]["mean"], 1.15)
        self.assertGreater(gains["quantization_g32_single_vs_fp16_single"]["mean"], 1.05)
        # Per-route Y equality and descriptor/job reduction.
        by_route = {x["route"]: x for x in q3["route_records"]}
        self.assertEqual(by_route["encyclopedia_dev_T32"]["descriptor_submissions_single"], 76)
        self.assertEqual(by_route["encyclopedia_dev_T32"]["descriptor_submissions_chain2"], 39)
        self.assertEqual(by_route["encyclopedia_dev_T32"]["jobs_single"], 21)
        self.assertEqual(by_route["encyclopedia_dev_T32"]["jobs_chain2"], 11)
        for route, rec in by_route.items():
            self.assertTrue(all(v["single_chain_Y_sha_equal"]
                                for v in rec["Y_sha_checks"].values()), route)

    def test_failure_preserved_and_manifest(self):
        failed = _load("runs/chain_combo_smoke_failed_missing_meta/result.json")
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["failure_class"], "exception")
        self.assertIn("meta", failed["exception"]["message"])
        smoke = _load("runs/chain_combo_smoke/result.json")
        self.assertTrue(smoke["ok"])
        for name in ("README.md", "DECISION.md", "analysis/perf_differential.json",
                     "analysis/chain3_summary.json", "analysis/chain_combo_summary.json",
                     "analysis/followup_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertEqual(man["claims"], ["C-1975", "C-1976", "C-1977"])
        self.assertGreater(man["file_count"], 40)
        for rel in ("README.md", "DECISION.md", "analysis/perf_differential.json",
                    "analysis/chain3_summary.json", "analysis/chain_combo_summary.json",
                    "analysis/followup_summary.json",
                    "runs/chain3_dev/result.json",
                    "runs/chain_combo_L1/result.json",
                    "runs/chain_combo_smoke/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)
        self.assertEqual(man["file_count"], len(man["files"]))
        self.assertEqual(man["total_bytes"], sum(v["bytes"] for v in man["files"].values()))


if __name__ == "__main__":
    unittest.main()
