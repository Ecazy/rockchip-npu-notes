#!/usr/bin/env python3
"""Offline archive tests for the non-quant followup: expanded corpus/length,
precision decomposition, three-layer resident continuous performance and
end-to-end overhead breakdown."""
from __future__ import annotations
import hashlib, json, sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_nonquant_followup_plan as FP

ARCH = ROOT / "results/2026-12-21-moe-nonquant-followup"
BASE_SHA = "7ecbc659a9592d5d82be2e340ba2a01892a7bfc8a07714f6cf622faaac43f934"

def _load(rel: str):
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))

def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

class FollowupPlanTests(unittest.TestCase):
    def test_plan_shape(self):
        self.assertEqual(len(FP.PLAN), 17)
        self.assertEqual(sum(T for _d, T in FP.PLAN), 2688)
        self.assertEqual(len(FP.DOCS_64), 12)
        self.assertEqual({FP.domain_of(d) for d in FP.DOCS_64},
                         {"encyclopedia", "code", "dialogue"})
        self.assertIn(("encyclopedia_dev", 512), FP.PLAN)
        self.assertIn(("code_dev", 512), FP.PLAN)
        self.assertIn(("dialogue_dev", 512), FP.PLAN)

@unittest.skipUnless((ARCH / "analysis/summary.json").exists(), "followup archive not present")
class NonQuantFollowupArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = _load("analysis/summary.json")
        cls.dev = _load("runs/device_C_resident_fp16/result.json")

    def test_summary_and_cpu_runs(self):
        s = self.s
        self.assertTrue(s["ok"])
        self.assertTrue(s["device_verification_all_ok"])
        self.assertEqual(len(s["chains"]), 17)
        self.assertEqual(s["cpu_thread_contract"]["OPENBLAS_NUM_THREADS"], "1")
        for path in ("A", "A16", "B"):
            self.assertEqual(len(s["cpu_runs"][path]), 17)
            for key, meta in s["cpu_runs"][path].items():
                self.assertTrue(meta["ok"], (path, key, meta))
                self.assertIsNotNone(meta["wall_ms"])
                res = _load(f"runs/cpu/{path}/{key}/result.json")
                self.assertTrue(res["ok"], (path, key))
                self.assertEqual(res["path"], path)
                self.assertEqual(res["doc_id"], meta["doc_id"])
                self.assertEqual(res["tokens"], meta["tokens"])
                self.assertEqual(res["token_ids_sha256"], meta["token_ids_sha256"])
        base = _load("runs/cpu/A/encyclopedia_dev_T64/result.json")
        self.assertEqual(base["token_ids_sha256"], BASE_SHA)
        self.assertEqual(base["dtype"], "bfloat16")
        self.assertEqual(_load("runs/cpu/A16/encyclopedia_dev_T64/result.json")["dtype"], "float16")
        self.assertEqual(_load("runs/cpu/B/encyclopedia_dev_T64/result.json")["dtype"], "float16")
        self.assertEqual(sum(1 for p in (ARCH / "runs/cpu").rglob("result.json")), 51)
        rt = _load("analysis/runtime_manifest.json")
        self.assertEqual(rt["transformers_version"], "5.27.1")
        self.assertTrue(all(v["overlay_match"] for v in rt["pinned_modeling_files"].values()))

    def test_precision_decomposition_and_expanded_metrics(self):
        s = self.s
        # Base 64-token encyclopedia_dev path-relative final hidden streams.
        base = s["chains"]["encyclopedia_dev_T64"]["pairwise"]
        self.assertAlmostEqual(base["A16_vs_A"]["L2"]["hidden_out"]["rel_l2"], 0.02411245, places=6)
        self.assertAlmostEqual(base["B_vs_A16"]["L2"]["hidden_out"]["rel_l2"], 0.01132447, places=6)
        self.assertAlmostEqual(base["B_vs_A"]["L2"]["hidden_out"]["rel_l2"], 0.02416677, places=6)
        self.assertAlmostEqual(base["C_vs_B"]["L2"]["hidden_out"]["rel_l2"], 0.00266512, places=6)
        self.assertAlmostEqual(base["C_vs_A"]["L2"]["hidden_out"]["rel_l2"], 0.02410062, places=6)
        # Conversion-only error dominates reimplementation-only error across corpus.
        agg = s["aggregates"]["by_domain_T64"]
        conv = agg["A16_vs_A"]
        reimpl = agg["B_vs_A16"]
        dev = agg["C_vs_B"]
        for dom in ("encyclopedia", "code", "dialogue"):
            self.assertGreater(conv[dom]["hidden_rel_l2"]["mean"], 2.0 * reimpl[dom]["hidden_rel_l2"]["mean"])
            self.assertGreater(conv[dom]["hidden_rel_l2"]["mean"], 5.0 * dev[dom]["hidden_rel_l2"]["mean"])
        self.assertGreater(conv["encyclopedia"]["hidden_rel_l2"]["mean"],
                           3.0 * reimpl["encyclopedia"]["hidden_rel_l2"]["mean"])
        self.assertAlmostEqual(conv["encyclopedia"]["hidden_rel_l2"]["mean"], 0.027456, places=5)
        self.assertAlmostEqual(reimpl["encyclopedia"]["hidden_rel_l2"]["mean"], 0.008725, places=5)
        self.assertAlmostEqual(dev["encyclopedia"]["hidden_rel_l2"]["mean"], 0.003201, places=5)
        # Length sweep: errors remain bounded / slightly improve from 64 to 512.
        by_len = s["aggregates"]["by_length"]
        for cname in ("A16_vs_A", "B_vs_A16", "B_vs_A", "C_vs_B", "C_vs_A"):
            for T in (64, 128, 256, 512):
                v = by_len[cname][f"T{T}"]["hidden_rel_l2"]["mean"]
                self.assertGreater(v, 0.0)
                self.assertLess(v, 0.04)
        self.assertLess(by_len["C_vs_B"]["T512"]["hidden_rel_l2"]["mean"], 0.0025)
        self.assertLess(by_len["B_vs_A16"]["T512"]["hidden_rel_l2"]["mean"], 0.008)
        self.assertAlmostEqual(s["chains"]["encyclopedia_dev_T512"]["pairwise"]["A16_vs_A"]["L2"]["hidden_out"]["rel_l2"],
                               0.018445, places=6)
        self.assertAlmostEqual(s["chains"]["encyclopedia_dev_T512"]["pairwise"]["C_vs_B"]["L2"]["hidden_out"]["rel_l2"],
                               0.002072, places=6)
        # All 51 layer comparisons have finite metrics and route diffs.
        for key, c in s["chains"].items():
            self.assertTrue(c["device_ok"], key)
            for cname in ("A16_vs_A", "B_vs_A16", "B_vs_A", "C_vs_B", "C_vs_A"):
                self.assertEqual(set(c["pairwise"][cname]), {"L0", "L1", "L2"})
                for l in range(3):
                    self.assertTrue(np.isfinite(c["pairwise"][cname][f"L{l}"]["hidden_out"]["rel_l2"]))
                    self.assertEqual(c["pairwise"][cname][f"L{l}"]["route"]["slots"], c["tokens"] * 8)

    def test_resident_device_run_and_verification(self):
        s = self.s; d = self.dev
        self.assertTrue(d["ok"] and d["all_chains_ok"])
        self.assertEqual(d["chain_count"], 17)
        self.assertEqual(len(d["chains"]), 17)
        self.assertEqual(d["resident_experts"]["total"], 768)
        self.assertEqual(d["resident_experts"]["unique_weight_blocks"], 768)
        self.assertTrue(d["resident_experts"]["all_256_each"])
        self.assertEqual(d["weight_integrity"]["total_routed_experts_verified"], 768)
        self.assertEqual(d["weight_integrity"]["total_routed_matrices_verified"], 2304)
        for k in ("L0_readback", "L1_readback", "L2_readback"):
            self.assertTrue(d["weight_integrity"][k]["ok"], k)
            self.assertEqual(d["weight_integrity"][k]["experts_match"], 256)
            self.assertEqual(d["weight_integrity"][k]["matrices_match"], 768)
        self.assertTrue(d["combined_intervals"]["ok"])
        self.assertEqual(d["combined_intervals"]["banks"]["4"]["headroom_to_heap_end"], 33398784)
        self.assertTrue(d["leak_ok"] and d["err_event_zero"])
        self.assertEqual(d["free_errors"], [])
        self.assertEqual(d["err_event_hex_after_final"], "00" * 32)
        self.assertLess(d["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(d["layer_types"], ["linear_attention"] * 3)
        self.assertAlmostEqual(d["setup_total_wall_ms"], 147886.183, places=3)
        self.assertEqual([round(v) for v in (d["setup_layer0_ms_wall"], d["setup_layer1_ms_wall"],
                                             d["setup_layer2_ms_wall"])], [50133, 47776, 49977])
        self.assertTrue(d["weight_ranges"]["unique_ep_paddr_count"] >= 768)
        # Every chain/layer: ok, zero weight DMA, finite output shape, records present.
        self.assertEqual(sum(len(c["layers"]) for c in d["chains"]), 51)
        total_records = 0
        for c in d["chains"]:
            key = f"{c['doc_id']}_T{c['tokens']}"
            self.assertTrue(c["ok"], key)
            for lrec in c["layers"]:
                l = lrec["layer"]
                self.assertTrue(lrec["ok"])
                self.assertTrue(lrec["weight_dma_zero_verified"])
                self.assertEqual(lrec["weight_dma_monitor"]["write_overlap_weight_bytes"], 0)
                self.assertEqual(lrec["weight_dma_monitor"]["read_overlap_weight_bytes"], 0)
                self.assertEqual(lrec["routed"]["err_event_hex"], "00" * 32)
                self.assertTrue(lrec["routed"]["completion_validation"]["ok"])
                n = lrec["completion_record_count"]
                total_records += n
                rec_path = ARCH / "runs/device_C_resident_fp16/chains" / key / "stages" / lrec["completion_records_file"]
                self.assertTrue(rec_path.exists(), rec_path)
                self.assertEqual(_sha_file(rec_path), lrec["completion_records_sha256"])
                with rec_path.open(encoding="utf-8") as fh:
                    self.assertEqual(sum(1 for _ in fh), n)
                npz = ARCH / "runs/device_C_resident_fp16/chains" / key / "stages" / f"router_L{l}.npz"
                self.assertTrue(npz.exists(), npz)
                z = np.load(npz)
                self.assertEqual(z["ids"].shape, (c["tokens"], 8))
                self.assertEqual(z["alpha"].shape, (c["tokens"], 8))
                self.assertEqual(_sha_bytes(z["ids"].astype("<i4").tobytes()), lrec["router_ids_sha256"])
                self.assertEqual(_sha_bytes(z["alpha"].astype("<f4").tobytes()), lrec["router_alpha_sha256"])
        self.assertEqual(total_records, 12108)
        # All 51 layers pass exact CPU reference checks with frozen tolerance ratios.
        checked = 0
        for key, layers in s["device_verification"].items():
            self.assertEqual(set(layers), {"L0", "L1", "L2"})
            for l, v in layers.items():
                self.assertTrue(v["ok"], (key, l))
                self.assertTrue(v["routedY_vs_cpu_ref"]["ok"])
                self.assertTrue(v["sharedF_vs_cpu_ref"]["ok"])
                self.assertTrue(v["moe_out_vs_cpu_ref"]["ok"])
                self.assertLess(v["routedY_vs_cpu_ref"]["max_tolerance_ratio"], 0.07)
                self.assertLess(v["moe_out_vs_cpu_ref"]["max_tolerance_ratio"], 0.09)
                self.assertLess(v["sharedF_vs_cpu_ref"]["max_tolerance_ratio"], 1e-4)
                checked += 1
        self.assertEqual(checked, 51)
        # Base 64-token arrays archived and finite.
        base_st = ARCH / "runs/device_C_resident_fp16/chains/encyclopedia_dev_T64/stages"
        for l in range(3):
            for k in ("hidden_in", "hidden_out"):
                a = np.load(base_st / f"{k}_L{l}.npy")
                self.assertEqual(a.shape, (64, 8192))
                self.assertEqual(a.dtype, np.float16)
                self.assertTrue(np.isfinite(a).all())
            for k in ("moe_in", "moe_out"):
                a = np.load(base_st / f"{k}_L{l}.npy")
                self.assertEqual(a.shape, (64, 2048))
                self.assertTrue(np.isfinite(a).all())
            for k in ("routedY", "sharedF"):
                a = np.load(base_st / f"{k}_L{l}.npy")
                self.assertEqual(a.shape, (64, 2048))
                self.assertEqual(a.dtype, np.float32)
                self.assertTrue(np.isfinite(a).all())

    def test_baseline_equivalence_and_throughput(self):
        s = self.s
        be = s["baseline_equivalence"]
        for l in range(3):
            v = be["resident_vs_prior_layer_by_layer_C"][f"L{l}"]
            self.assertTrue(v["hidden_out"]["exact_equal"])
            self.assertEqual(v["hidden_out"]["rel_l2"], 0.0)
            self.assertEqual(v["hidden_out"]["max_abs"], 0.0)
            self.assertTrue(v["route"]["tokens_changed_set"] == 0)
        self.assertTrue(all(v["exact_equal"] for v in be["cpu_A_reproduction_vs_prior"].values()))
        self.assertIn("single-thread", be["cpu_B_reproduction_vs_prior_note"])
        self.assertFalse(be["cpu_B_reproduction_vs_prior"]["hidden_out_L2"]["exact_equal"])
        self.assertLess(be["cpu_B_reproduction_vs_prior"]["hidden_out_L2"]["rel_l2"], 0.003)
        ov = s["overhead_breakdown"]
        self.assertAlmostEqual(ov["setup_amortization"]["setup_total_wall_ms"], 147886.183, places=3)
        self.assertEqual(ov["setup_amortization"]["chain_count"], 17)
        self.assertAlmostEqual(ov["setup_amortization"]["setup_ms_per_chain"], 8699.187, places=2)
        self.assertAlmostEqual(ov["setup_amortization"]["prior_layer_by_layer_setup_ms_per_chain"], 42590.915, places=2)
        st = ov["steady_state_by_length"]
        self.assertEqual(st["T64"]["chains"], 12)
        self.assertEqual(st["T512"]["chains"], 3)
        self.assertGreater(st["T64"]["tokens_per_s"]["mean"], 65.0)
        self.assertLess(st["T64"]["tokens_per_s"]["mean"], 68.0)
        self.assertGreater(st["T512"]["tokens_per_s"]["mean"], 70.0)

    def test_overhead_breakdown(self):
        ov = self.s["overhead_breakdown"]
        comp = {c["component"]: c for c in ov["components"]}
        required = [
            "CPU full attention", "CPU GDN linear attention", "CPU PLE",
            "CPU Router", "CPU Shared Expert FFN", "CPU Shared Expert gate",
            "RK1828 Routed Expert (device total)",
        ]
        for name in required:
            self.assertIn(name, comp)
        self.assertEqual(comp["CPU full attention"]["mean_ms"], 0.0)
        self.assertGreater(comp["CPU GDN linear attention"]["percent_of_layer_total"], 50.0)
        self.assertGreater(comp["CPU GDN linear attention"]["percent_of_layer_total"], 3.0 *
                           comp["RK1828 Routed Expert (device total)"]["percent_of_layer_total"])
        self.assertAlmostEqual(comp["RK1828 Routed Expert (device total)"]["mean_ms"], 107.44788, places=3)
        means = ov["component_means_ms"]
        self.assertAlmostEqual(means["cpu_total_components"], 636.29767, places=2)
        self.assertAlmostEqual(means["layer_total_wall"], 744.42775, places=2)
        # L1 carries PLE, L0/L2 do not; all layers have GDN and device routed.
        tl = ov["timing_ms_by_layer"]
        self.assertLess(tl["L0"]["cpu_ple_forward"]["mean"], 0.01)
        self.assertLess(tl["L2"]["cpu_ple_forward"]["mean"], 0.01)
        self.assertGreater(tl["L1"]["cpu_ple_forward"]["mean"], 200.0)
        for l in range(3):
            self.assertGreater(tl[f"L{l}"]["cpu_gdn_linear_attention"]["mean"], 300.0)
            self.assertGreater(tl[f"L{l}"]["device_routed_total"]["mean"], 50.0)
            self.assertAlmostEqual(tl[f"L{l}"]["layer_total_wall"]["mean"],
                                   sum(v["mean"] for k, v in tl[f"L{l}"].items()
                                       if k not in ("layer_total_wall", "cpu_non_moe_total",
                                                    "device_routed_call_wall")), delta=10.0)
        internal = ov["routed_internal_ms_by_layer"]
        for l in range(3):
            for k in ("h2d_ms", "compute_wall_ms", "compute_card_us_sum",
                      "completion_reset_ms", "completion_postcheck_ms", "d2h_ms",
                      "reorder_ms", "combine_ms"):
                self.assertIsNotNone(internal[f"L{l}"][k])
                self.assertGreater(internal[f"L{l}"][k]["mean"], 0.0)

    def test_archive_files_and_manifest(self):
        for rel in ("README.md", "DECISION.md", "analysis/summary.json",
                    "analysis/runtime_manifest.json", "runs/device_C_resident_fp16/result.json",
                    "runs/device_C_resident_fp16/setup_details.json",
                    "runs/device_C_resident_fp16/health_before.json",
                    "runs/device_C_resident_fp16/health_after.json",
                    "runs/device_C_resident_fp16/container_run.log",
                    "runs/device_C_resident_fp16/host_run.json"):
            self.assertTrue((ARCH / rel).exists(), rel)
        self.assertIn("C-1980", (ROOT / "CLAIMS.md").read_text(encoding="utf-8"))
        man = _load("manifest.json")
        self.assertEqual(man["claims"], ["C-1980"])
        self.assertEqual(man["file_count"], len(man["files"]))
        self.assertEqual(man["total_bytes"], sum(v["bytes"] for v in man["files"].values()))
        self.assertGreater(man["file_count"], 180)
        for rel, meta in man["files"].items():
            p = ARCH / rel
            self.assertTrue(p.exists(), rel)
            self.assertEqual(p.stat().st_size, meta["bytes"], rel)
            self.assertEqual(_sha_file(p), meta["sha256"], rel)

if __name__ == "__main__":
    unittest.main()
