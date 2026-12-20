#!/usr/bin/env python3
"""Offline validation for the 2026-12-20 eight-bank two-layer archive."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_eight_bank_report as RPT  # noqa: E402
import rk1828_two_layer_ext_bank as TLE  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-eight-bank-two-layer"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "runs/two_layer_full/result.json").exists(), "eight-bank archive not present")
class EightBankTwoLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tlf = _load("runs/two_layer_full/result.json")
        cls.failed = _load("runs/two_layer_full_failed_manifest_key/result.json")
        cls.cont = _load("runs/contention_scan/result.json")
        cls.cont_init = _load("runs/contention_scan_initial/result.json")
        cls.summary = _load("analysis/eight_bank_summary.json")

    def test_offline_descriptor_plan(self):
        plan = TLE.plan_only()
        self.assertEqual(plan["layer1_weight_banks"], {"0": 4, "1": 5, "2": 6, "3": 7})
        for key in ("M8_ext_bank4", "M4_ext_bank4"):
            d = plan["descriptors"][key]
            self.assertEqual(d["op_count"], 1100)
            self.assertTrue(d["branch_audit_at_slot_local"])

    def test_two_layer_full_residency_and_integrity(self):
        self.assertTrue(self.tlf["ok"])
        self.assertIsNone(self.tlf.get("failure_class"))
        self.assertEqual(self.tlf["placement"]["L0_weight_banks"], {"0": 0, "1": 1, "2": 2, "3": 3})
        self.assertEqual(self.tlf["placement"]["L1_weight_banks"], {"0": 4, "1": 5, "2": 6, "3": 7})
        rex = self.tlf["resident_experts"]
        self.assertEqual(rex["L0_count"], 256)
        self.assertEqual(rex["L1_count"], 256)
        self.assertEqual(rex["total"], 512)
        self.assertEqual(rex["unique_weight_blocks"], 512)
        self.assertTrue(rex["all_256_each"])
        self.assertEqual(rex["L0_weight_banks"], {"0": 0, "1": 1, "2": 2, "3": 3})
        self.assertEqual(rex["L1_weight_banks"], {"0": 4, "1": 5, "2": 6, "3": 7})
        wi = self.tlf["weight_integrity"]
        self.assertTrue(wi["L0_readback"]["ok"])
        self.assertTrue(wi["L1_ext_readback"]["ok"])
        self.assertEqual(wi["L0_readback"]["experts_match"], 256)
        self.assertEqual(wi["L1_ext_readback"]["experts_match"], 256)
        self.assertEqual(wi["L0_readback"]["matrices_match"], 768)
        self.assertEqual(wi["L1_ext_readback"]["matrices_match"], 768)
        self.assertEqual(wi["L0_readback"]["bytes_read"], 1610612736)
        self.assertEqual(wi["L1_ext_readback"]["bytes_read"], 1610612736)
        self.assertTrue(wi["L1_ext_readback"]["shared_readback"]["ok"])
        self.assertEqual(wi["total_routed_experts_verified"], 512)
        self.assertEqual(wi["total_routed_matrices_verified"], 1536)
        self.assertEqual(wi["total_routed_weight_bytes_verified"], 3221225472)
        self.assertTrue(self.tlf["combined_intervals"]["ok"])
        banks = self.tlf["combined_intervals"]["banks"]
        for b in map(str, range(8)):
            self.assertEqual(banks[b]["overlap_count"], 0, b)
            self.assertLessEqual(int(banks[b]["max_local_end"], 16), 0x28000000, b)
            self.assertGreaterEqual(banks[b]["headroom_to_heap_end"], 0, b)
            self.assertEqual(banks[b]["kind_counts"].get("weights"), 64, b)
            if b in "0123":
                self.assertGreater(banks[b]["layer_counts"]["L0"], 64, b)
                self.assertGreater(banks[b]["layer_counts"]["L1"], 0, b)
            else:
                self.assertEqual(banks[b]["layer_counts"]["L0"], 0, b)
                self.assertEqual(banks[b]["layer_counts"]["L1"], 64 + (1 if b == "4" else 0), b)
        for b, expected in {0: 414623504, 1: 408290112, 2: 408290112, 3: 408290112,
                            4: 408976880, 5: 402684928, 6: 402684928, 7: 402684928}.items():
            self.assertEqual(self.tlf["used_delta_bytes_bank"][str(b)], expected, b)
        self.assertTrue(self.tlf["leak_ok"])
        self.assertTrue(self.tlf["err_event_zero"])
        self.assertLess(self.tlf["health_timing"]["ratio_post_over_pre"], 2.0)

    def test_requests_weight_dma_zero_and_numeric_checks(self):
        rs = self.tlf["request_summary"]
        self.assertEqual(rs["total_requests"], 22)
        self.assertTrue(rs["all_ok"])
        self.assertTrue(rs["all_verification_ok"])
        self.assertTrue(rs["all_weight_dma_zero"])
        self.assertEqual(rs["weight_dma_write_overlap_bytes_total"], 0)
        self.assertEqual(rs["weight_dma_read_overlap_bytes_total"], 0)
        self.assertEqual(rs["by_layer"]["L0"]["count"], 11)
        self.assertEqual(rs["by_layer"]["L1"]["count"], 11)
        self.assertEqual(rs["variants"], ["device_shared", "mixed_cpu_shared"])
        self.assertEqual(rs["routes"], [
            "encyclopedia_dev_T1", "encyclopedia_dev_T128", "encyclopedia_dev_T16",
            "encyclopedia_dev_T32", "encyclopedia_dev_T8"])
        reqs = self.tlf["requests"]
        self.assertEqual(len(reqs), 22)
        for q in reqs:
            self.assertTrue(q["ok"], q["request_id"])
            self.assertTrue(q["verification_ok"], q["request_id"])
            self.assertTrue(q["weight_dma_zero_verified"], q["request_id"])
            self.assertEqual(q["weight_dma_monitor"]["write_overlap_weight_bytes"], 0)
            self.assertEqual(q["weight_dma_monitor"]["read_overlap_weight_bytes"], 0)
            self.assertTrue(q["verification"]["ok"])
        # Repeat identical route/layer/variant requests have identical Y hashes.
        groups = {}
        for q in reqs:
            key = (q["layer_label"], q["route"], q["variant"])
            groups.setdefault(key, set()).add(q["Y_sha256"])
        repeated = [k for k in groups if sum(1 for q in reqs
                    if (q["layer_label"], q["route"], q["variant"]) == k) > 1]
        self.assertTrue(repeated)
        for k in repeated:
            self.assertEqual(len(groups[k]), 1, k)
        self.assertGreater((ARCH / "runs/two_layer_full/task_records.jsonl").stat().st_size, 100000)
        by_layer = self.summary["two_layer_full"]["request_by_layer"]
        for lay in ("L0", "L1"):
            self.assertTrue(by_layer[lay]["all_verification_ok"])
            self.assertTrue(by_layer[lay]["all_weight_dma_zero"])
            self.assertLess(by_layer[lay]["max_verification_ratios"]["final_Y"]["max_ratio"], 0.1)
            self.assertLess(by_layer[lay]["max_verification_ratios"]["routed_unfused"]["max_ratio"], 0.2)
        self.assertEqual(self.summary["two_layer_full"]["executed_routed_experts"]["L0"], 184)
        self.assertEqual(self.summary["two_layer_full"]["executed_routed_experts"]["L1"], 159)
        self.assertEqual(self.summary["two_layer_full"]["executed_routed_experts"]["union"], 230)

    def test_failed_manifest_attempt_preserved(self):
        self.assertFalse(self.failed["ok"])
        self.assertEqual(self.failed["failure_class"], "exception")
        self.assertIn("experts", self.failed["exception"]["message"])
        self.assertTrue(self.failed["leak_ok"])
        self.assertTrue(self.failed["err_event_zero"])
        self.assertLess(self.failed["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertFalse(self.summary["failure_history"]["two_layer_full_failed_manifest_key"]["ok"])

    def test_contention_scan(self):
        self.assertTrue(self.cont["ok"])
        self.assertTrue(self.cont["leak_ok"])
        self.assertTrue(self.cont["err_event_zero"])
        self.assertLess(self.cont["health_timing"]["ratio_post_over_pre"], 2.0)
        expected_modes = {
            "one_core_bank4", "one_core_local_0", "two_cores_same_bank4",
            "two_cores_distinct_4_5", "four_cores_same_bank4",
            "four_cores_split_2x2_4_5", "four_cores_distinct_4_7",
            "four_cores_local_0_3", "one_core_bank4_repeat_after_4core",
        }
        self.assertEqual(set(self.cont["modes"]), expected_modes)
        for name, v in self.cont["modes"].items():
            self.assertTrue(v["all_ok"], name)
            self.assertTrue(v["cross_core_bitwise_equal"], name)
            self.assertEqual(len(v["samples"]), 6, name)
            for c, out in v["outputs"].items():
                self.assertTrue(out["descriptor_complete"], (name, c))
                for key in ("S", "Z", "F"):
                    self.assertTrue(out["outputs"][key]["budget_ok_0p01_0p01"], (name, c, key))
        self.assertEqual(self.cont["modes"]["four_cores_distinct_4_7"]["weight_banks"],
                         {"0": 4, "1": 5, "2": 6, "3": 7})
        cs = self.cont["contention_summary"]
        med = cs["median_card_elapsed_us"]
        self.assertLess(abs(med["one_core_bank4"] - med["one_core_local_0"]), 2.0)
        self.assertLess(cs["two_same_over_distinct"], 1.1)
        self.assertGreater(cs["four_same_over_distinct"], 2.0)
        self.assertGreater(cs["four_split_over_distinct"], 1.1)
        self.assertLess(cs["four_split_over_distinct"], 1.4)
        self.assertLess(abs(cs["four_distinct_over_one_bank4"] - 1.0), 0.1)
        self.assertLess(abs(cs["four_local_over_distinct"] - 1.0), 0.05)
        self.assertLess(abs(med["one_core_bank4_repeat_after_4core"] - med["one_core_bank4"]), 2.0)
        # Preserved initial contention run (anomalous bimodal low-state) still valid health-wise.
        self.assertTrue(self.cont_init["ok"])
        self.assertTrue(self.cont_init["leak_ok"])
        self.assertIn("one_core_bank4", self.cont_init["modes"])
        self.assertGreater(self.summary["contention"]["initial_run_preserved"]["median_card_elapsed_us"]
                           ["one_core_bank4"], 500.0)

    def test_report_manifest_and_docs(self):
        rebuilt = RPT.build(ARCH)
        self.assertEqual(rebuilt["two_layer_full"]["ok"], self.tlf["ok"])
        self.assertEqual(rebuilt["contention"]["ok"], self.cont["ok"])
        self.assertEqual(rebuilt["placement"], self.tlf["placement"])
        for name in ("README.md", "DECISION.md", "analysis/eight_bank_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreater(man["file_count"], 70)
        for rel in ("README.md", "DECISION.md", "analysis/eight_bank_summary.json",
                    "runs/two_layer_full/result.json", "runs/contention_scan/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)


if __name__ == "__main__":
    unittest.main()
