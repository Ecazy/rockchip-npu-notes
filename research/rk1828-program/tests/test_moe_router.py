#!/usr/bin/env python3
"""Offline checks for real Qwen4 router alignment, load/placement simulation and resident maps."""
import hashlib, json, sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402

R = ROOT / "results/2026-12-19-moe-router"
HAS_ROUTER = (R / "router_manifest.json").exists() and (R / "router_compare.json").exists()


@unittest.skipUnless(HAS_ROUTER, "router archive not prepared")
class RouterArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((R / "router_manifest.json").read_text())
        cls.compare = json.loads((R / "router_compare.json").read_text())
        cls.placement = json.loads((R / "placement_simulation.json").read_text())

    def test_weight_provenance(self):
        wm = self.manifest["router_weight"]
        self.assertEqual(wm["key"], "model.language_model.layers.0.mlp.gate.weight")
        self.assertEqual(wm["shape"], [256, 2048])
        self.assertEqual(wm["dtype"], "BF16")
        self.assertTrue(wm["pinned_local_vs_hf_mirror_byte_identical"])
        self.assertEqual(wm["frozen_hf_revision"], "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        p = R / wm["path"]
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), wm["sha256"])
        self.assertEqual(len(p.read_bytes()), 256 * 2048 * 2)

    def test_fp32_upstream_alignment_and_budget(self):
        for name, c in self.compare.items():
            fp = c["fp32_upstream_reference"]
            self.assertTrue(fp["ids_exact"], name)
            self.assertEqual(fp["ids_slot_mismatches"], 0, name)
            for k in ("logits", "probs", "top8_weights"):
                self.assertTrue(fp[k]["ok"], f"{name} {k}")
            self.assertEqual(fp["logits"]["exceeds"], 0)
            det = c["independent_fp32_detail"]
            self.assertLessEqual(det["alpha_row_sum_max_abs_err"], 1e-5)
            b = c["bf16_upstream_dtype_check"]
            self.assertEqual(b["set_mismatch_tokens"] + b["set_exact_tokens"], b["tokens_total"])
            self.assertLessEqual(b["order_only_mismatch_tokens"] + b["set_mismatch_tokens"],
                                 len(b["ordered_mismatch_tokens"]))

    def test_dynamic_routes_valid_for_stage_e(self):
        for name in ("router_T8_sample", "router_T16_validation", "router_T32_calibration"):
            d = R / "routes" / name
            X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
            v = MD.validate_route(X, ids, alpha, resident_experts=list(range(256)))
            self.assertEqual(v["rows"], X.shape[0] * 8)
            self.assertTrue((d / "reference/slot_F.npy").exists())
            self.assertTrue((d / "reference/fused_fp32.npy").exists())

    def test_bf16_near_tie_differences_are_small(self):
        # Any BF16 set mismatch token should have a small rank8-rank9 margin relative to logits precision.
        for name, c in self.compare.items():
            b = c["bf16_upstream_dtype_check"]
            for rec in b["set_mismatch_details"]:
                self.assertLess(rec["fp32_margin_prob"], 5e-4, f"{name} token {rec['token']}")

    def test_placement_balanced_beats_contiguous(self):
        for name in ("router_T32_calibration", "router_T128_seed2026121910", "router_T1024_seed2026121911"):
            pol = self.placement[name]["policies"]
            cont = pol["contiguous_e64_current"]; bal = pol["balanced_greedy_count"]
            self.assertEqual(sum(cont["resident_counts"].values()), 256)
            self.assertEqual(sum(bal["resident_counts"].values()), 256)
            for c in ("0", "1", "2", "3"):
                self.assertEqual(bal["resident_counts"][c], 64)
            self.assertLess(bal["rounds_max_core_tasks"], cont["rounds_max_core_tasks"], name)
        for name, pol in self.placement.items():
            for p, rec in pol["policies"].items():
                self.assertEqual(sum(rec["resident_counts"].values()), 256, f"{name} {p}")
                self.assertEqual(len(rec["resident_by_core"]["0"]), 64)

    def test_resident_maps_dispatch_match_simulation(self):
        d = R / "routes/router_T32_calibration"
        X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
        for pol in ("contiguous_e64_current", "balanced_greedy_count"):
            mp = json.loads((R / "placement" / f"router_T32_calibration__{pol}.json").read_text())
            resident = {int(k): v for k, v in mp["resident_by_core"].items()}
            plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=resident)
            sim = self.placement["router_T32_calibration"]["policies"][pol]
            self.assertEqual(len(plan["rounds"]), sim["rounds_max_core_tasks"])
            self.assertEqual(len(plan["tasks"]), sim["total_tasks"])
        cont = self.placement["router_T32_calibration"]["policies"]["contiguous_e64_current"]
        bal = self.placement["router_T32_calibration"]["policies"]["balanced_greedy_count"]
        self.assertEqual((cont["rounds_max_core_tasks"], bal["rounds_max_core_tasks"]), (40, 33))


class RouterMathToyTests(unittest.TestCase):
    def test_independent_matches_torch_fp32_on_toy(self):
        rng = np.random.default_rng(7)
        X = rng.standard_normal((3, RT.HIDDEN)).astype(np.float16)
        W = (rng.standard_normal((RT.NUM_EXPERTS, RT.HIDDEN)) * 0.02).astype(np.float32)
        ind = RT.independent_router_fp32(X, W)
        ref = RT.torch_router_reference(X, W, bf16=False)
        self.assertTrue(np.array_equal(ind["ids"], ref["ids"]))
        self.assertLess(float(np.max(np.abs(ind["logits"] - ref["logits"]))), 5e-4)
        self.assertLess(float(np.max(np.abs(ind["alpha"] - ref["alpha"]))), 1e-5)
        self.assertLess(float(np.max(np.abs(ind["alpha"].sum(axis=1) - 1.0))), 1e-5)


if __name__ == "__main__":
    unittest.main()
