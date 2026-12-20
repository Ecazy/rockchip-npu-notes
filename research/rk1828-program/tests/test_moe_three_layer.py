#!/usr/bin/env python3
"""Offline validation for the 2026-12-20 real three-layer residency archive."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_three_layer_report as RPT  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-three-layer"
L2 = ROOT / "results/2026-12-20-moe-layer2-validation"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _load2(rel: str) -> dict:
    return json.loads((L2 / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "runs/three_layer_full/result.json").exists(),
                     "three-layer archive not present")
class ThreeLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = _load("runs/three_layer_full/result.json")
        cls.summary = _load("analysis/three_layer_summary.json")
        cls.l2summary = _load2("analysis/layer2_prep_summary.json")

    def test_three_layer_residency_and_integrity(self):
        r = self.r
        self.assertTrue(r["ok"])
        self.assertIsNone(r.get("failure_class"))
        self.assertTrue(r["leak_ok"])
        self.assertTrue(r["err_event_zero"])
        self.assertEqual(r["free_errors"], [])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(r["leak_bytes_banks_decoded"], {str(b): 0 for b in range(8)})
        rex = r["resident_experts"]
        self.assertEqual(rex, {**rex, "L0_count": 256, "L1_count": 256, "L2_count": 256,
                               "total": 768, "all_256_each": True, "unique_weight_blocks": 768,
                               "L2_local_experts_per_core": 32, "L2_ext_experts_per_core": 32})
        wi = r["weight_integrity"]
        for lay in ("L0_readback", "L1_readback", "L2_readback"):
            self.assertTrue(wi[lay]["ok"], lay)
            self.assertEqual(wi[lay]["experts_match"], 256, lay)
            self.assertEqual(wi[lay]["matrices_match"], 768, lay)
            self.assertEqual(wi[lay]["bytes_read"], 1610612736, lay)
            if lay != "L0_readback":
                self.assertTrue(wi[lay]["shared_readback"]["ok"], lay)
        self.assertEqual(wi["total_routed_experts_verified"], 768)
        self.assertEqual(wi["total_routed_matrices_verified"], 2304)
        self.assertEqual(wi["total_routed_weight_bytes_verified"], 4831838208)
        self.assertTrue(r["combined_intervals"]["ok"])
        banks = r["combined_intervals"]["banks"]
        exp_head = {0: 51674112, 1: 58129408, 2: 37574912, 3: 58129408,
                    4: 33398784, 5: 40322816, 6: 66537216, 7: 66537216}
        for b in map(str, range(8)):
            v = banks[b]
            self.assertEqual(v["overlap_count"], 0, b)
            self.assertLessEqual(int(v["max_local_end"], 16), 0x28000000, b)
            self.assertEqual(v["headroom_to_heap_end"], exp_head[int(b)], b)
            self.assertEqual(v["layer_counts"]["L0"] + v["layer_counts"]["L1"] +
                             v["layer_counts"]["L2"], v["buffer_count"], b)
        self.assertEqual(banks["4"]["layer_counts"], {"L0": 0, "L1": 65, "L2": 33})
        self.assertEqual(banks["0"]["kind_counts"]["weights"], 96)
        self.assertEqual(r["setup_layer0_ms_wall"], 49911.881)
        self.assertEqual(r["setup_layer1_ms_wall"], 47973.499)
        self.assertEqual(r["setup_layer2_ms_wall"], 49322.356)

    def test_requests_and_l2_coverage(self):
        r = self.r
        rs = r["request_summary"]
        self.assertTrue(rs["all_ok"])
        self.assertTrue(rs["all_verification_ok"])
        self.assertTrue(rs["all_weight_dma_zero"])
        self.assertEqual(rs["weight_dma_write_overlap_bytes_total"], 0)
        self.assertEqual(rs["weight_dma_read_overlap_bytes_total"], 0)
        self.assertEqual(rs["total_requests"], 31)
        self.assertEqual(rs["by_layer"]["L0"]["count"], 11)
        self.assertEqual(rs["by_layer"]["L1"]["count"], 11)
        self.assertEqual(rs["by_layer"]["L2"]["count"], 9)  # 8 sublayer + coverage
        self.assertEqual(rs["by_layer"]["L2"]["all_verification_ok"], True)
        for q in r["requests"]:
            self.assertTrue(q["verification_ok"], q.get("request_id", q.get("route")))
            self.assertTrue(q["weight_dma_zero_verified"], q.get("route"))
            self.assertEqual(q["weight_dma_monitor"]["write_overlap_weight_bytes"], 0)
            self.assertEqual(q["weight_dma_monitor"]["read_overlap_weight_bytes"], 0)
        cov = rs["coverage_L2"]
        self.assertTrue(cov["ok"])
        self.assertEqual(cov["task_count"], 256)
        self.assertEqual(cov["used_experts"], 256)
        self.assertEqual(cov["exceeds_count"], 0)
        self.assertAlmostEqual(cov["max_abs_vs_ref"], 5.6101009249687195e-05, places=10)
        self.assertAlmostEqual(cov["max_tolerance_ratio"], 0.005530952475965023, places=9)
        self.assertTrue(cov["weight_dma_zero_verified"])
        self.assertEqual(r["request_summary"]["routes"], [
            "encyclopedia_dev_T1", "encyclopedia_dev_T128", "encyclopedia_dev_T16",
            "encyclopedia_dev_T32", "encyclopedia_dev_T8", "layer2_coverage_T32"])
        self.assertEqual(self.summary["request_summary"]["repeat_same_route_Y_sha_consistent"], True)
        by = self.summary["request_summary"]["by_layer"]
        self.assertLess(by["L0"]["max_final_Y_ratio"], 0.05)
        self.assertLess(by["L1"]["max_final_Y_ratio"], 0.03)
        self.assertLess(by["L2"]["max_final_Y_ratio"], 0.03)
        tr = self.summary["task_records"]
        self.assertEqual(tr["total"], 2288)
        self.assertEqual(tr["by_layer"], {"L0": 888, "L1": 691, "L2": 709})
        self.assertEqual(tr["executed_routed_experts_by_layer"], {"L0": 184, "L1": 159, "L2": 256})
        self.assertTrue(tr["L2_executed_all_256"])

    def test_layer2_prepared_weights_and_routes(self):
        s = self.l2summary
        self.assertEqual(s["layer"], 2)
        self.assertEqual(s["experts"], 256)
        self.assertEqual(s["packed_experts_verified"], 256)
        self.assertEqual(s["non_expert_tensors"], 22)
        self.assertEqual(s["non_expert_bytes"], 91722112)
        self.assertEqual(s["raw_routed_expert_bytes"], 1610612736)
        self.assertEqual(s["packed_routed_expert_bytes"], 1610612736)
        self.assertEqual(s["shared_meta_layer"], 2)
        self.assertEqual(s["router_meta"]["shape"], [256, 2048])
        hm = s["hidden_meta"]
        self.assertEqual(hm["shape"], [1, 64, 2048])
        self.assertEqual(hm["prefix_tokens"], 64)
        self.assertTrue(hm["computation"]["layer1_input_matches_archived_route"])
        self.assertEqual(set(s["routes_manifest"]["routes"]),
                         {"encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32"})
        for rel in ("experts/expert0/raw/layer2_expert0_gate_up_proj.bf16.bin",
                    "experts/expert255/weights/packed/Wd.packed.bin",
                    "source/hidden/encyclopedia_dev/layer2_mlp_input_bf16.bin",
                    "routes/encyclopedia_dev_T32/reference/Y_full_fp32.npy",
                    "stage_e_prepare_manifest.json"):
            self.assertTrue((L2 / rel).exists(), rel)

    def test_report_manifest_and_docs(self):
        rebuilt = RPT.build(ARCH, L2)
        self.assertTrue(rebuilt["ok"])
        self.assertEqual(rebuilt["resident_experts"]["total"], 768)
        self.assertEqual(rebuilt["combined_intervals"]["min_headroom_bytes"], 33398784)
        self.assertEqual(rebuilt["task_records"]["executed_routed_experts_by_layer"]["L2"], 256)
        rebuilt2 = RPT.build_layer2_prep(L2)
        self.assertEqual(rebuilt2["packed_experts_verified"], 256)
        for name in ("README.md", "DECISION.md", "analysis/three_layer_summary.json",
                     "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        for name in ("README.md", "analysis/layer2_prep_summary.json", "manifest.json"):
            self.assertTrue((L2 / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreaterEqual(man["file_count"], 12)
        for rel in ("README.md", "DECISION.md", "analysis/three_layer_summary.json",
                    "runs/three_layer_full/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)
        man2 = _load2("manifest.json")
        self.assertGreater(man2["file_count"], 50)
        self.assertEqual(_sha(L2 / "README.md"), man2["files"]["README.md"]["sha256"])


if __name__ == "__main__":
    unittest.main()
