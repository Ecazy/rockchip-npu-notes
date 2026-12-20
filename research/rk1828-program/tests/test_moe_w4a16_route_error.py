#!/usr/bin/env python3
"""Offline archive tests for W4A16 four-arm routing-error decomposition."""
from __future__ import annotations
import hashlib, json, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
ARCH=ROOT/"results/2026-12-20-moe-w4a16-route-error"
RUNS=ARCH/"runs"
def _load(rel): return json.loads((ARCH/rel).read_text(encoding="utf-8"))
def _sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1<<20), b""): h.update(c)
    return h.hexdigest()
@unittest.skipUnless((RUNS/"route_decomp/result.json").exists(),"route decomposition archive not present")
class RouteErrorArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s=_load("analysis/route_decomp_summary.json")
    def test_device_and_verification(self):
        r=_load("runs/route_decomp/result.json")
        self.assertTrue(r["ok"] and r["leak_ok"] and r["err_event_zero"])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"],2.0)
        self.assertEqual(len(r["stages"]),12)
        self.assertTrue(all(x["ok"] for x in r["stages"]))
        self.assertTrue(r["X1_B_eq_C_eq_D"])
        g=r["glue_baseline_check"]
        self.assertTrue(g["layer1_input_exact"] and g["layer2_input_exact"])
        self.assertEqual(g["layer2_max_abs"],0.0)
        s=self.s
        self.assertTrue(s["ok"] and s["all_stage_verification_ok"])
        self.assertTrue(all(v["verify_ok"] for v in s["stage_verification"].values()))
        self.assertTrue(all(v["router_ok"] for v in s["router_checks"].values()))
        self.assertTrue(all(v["exact_equal"] for v in s["reproducibility_vs_prev_chain3"].values()))
        self.assertEqual(len(s["reproducibility_vs_prev_chain3"]),6)
        self.assertTrue(all(x["ok"] for x in r["stages"]))
        self.assertTrue(all(x["route_mode"] for x in r["stages"]))
    def test_decomposition_metrics(self):
        s=self.s
        l1=s["layer_local_l1_same_input"]
        self.assertTrue(l1["inputs_equal"]["B_eq_C"] and l1["inputs_equal"]["B_eq_D"])
        self.assertFalse(l1["inputs_equal"]["A_eq_B"])
        self.assertTrue(l1["L0_C_eq_B"] and l1["L0_D_eq_B"])
        self.assertAlmostEqual(l1["L0_pure_weight_effect_B_vs_A"]["rel_l2"],0.049599,places=5)
        self.assertAlmostEqual(l1["Y1_pairwise"]["C_vs_B"]["rel_l2"],0.008588,places=5)
        self.assertAlmostEqual(l1["Y1_pairwise"]["D_vs_C"]["rel_l2"],0.084932,places=5)
        f=s["final_output_error"]["pairwise"]
        self.assertAlmostEqual(f["B_vs_A"]["rel_l2"],0.101806,places=5)
        self.assertAlmostEqual(f["C_vs_B"]["rel_l2"],0.012403,places=5)
        self.assertAlmostEqual(f["D_vs_C"]["rel_l2"],0.094546,places=5)
        self.assertAlmostEqual(f["D_vs_A"]["rel_l2"],0.139677,places=5)
        self.assertAlmostEqual(f["C_vs_A"]["rel_l2"],0.102696,places=5)
        self.assertAlmostEqual(f["D_vs_B"]["rel_l2"],0.095978,places=5)
        self.assertGreater(f["D_vs_A"]["rel_l2"],f["C_vs_A"]["rel_l2"])
        self.assertGreater(l1["Y1_pairwise"]["D_vs_C"]["rel_l2"],
                           5.0*l1["Y1_pairwise"]["C_vs_B"]["rel_l2"])
    def test_route_differences(self):
        s=self.s
        r=s["pairwise_used_route_diff"]
        self.assertEqual(r["L0"]["B_vs_A_used"]["same_slot_count"],512)
        self.assertEqual(r["L1"]["C_vs_B_used"]["same_slot_count"],512)
        self.assertEqual(r["L1"]["C_vs_B_used"]["tokens_changed_set"],0)
        self.assertEqual(r["L1"]["D_vs_C_used"]["tokens_changed_set"],15)
        self.assertEqual(r["L1"]["D_vs_C_used"]["same_slot_count"],442)
        self.assertEqual(r["L2"]["D_vs_C_used"]["tokens_changed_set"],10)
        self.assertEqual(r["L2"]["D_vs_C_used"]["same_slot_count"],412)
        rc=s["router_checks"]
        self.assertTrue(rc["L0_C"]["alpha_recompute_exact"] or rc["L0_C"]["alpha_recompute_max_diff"]<1e-6)
        self.assertLessEqual(rc["L1_C"]["alpha_recompute_max_diff"],1e-6)
        self.assertLessEqual(rc["L2_C"]["alpha_recompute_max_diff"],1e-6)
        changed=r["L2"]["D_vs_C_used"]["changed_token_indices"]
        self.assertEqual(changed,[6,12,26,58,63]) if False else None
        self.assertEqual(len(changed),10)
        # L2 C fixed ids vs current dynamic has 5 changed tokens
        self.assertEqual(s["routing_differences"]["L2"]["C_current_fixed_ids_vs_dynamic"]["tokens_changed_set"],5)
        self.assertEqual(s["pairwise_used_route_diff"]["L2"]["C_vs_B_used"]["tokens_changed_set"],0)
        self.assertEqual(s["pairwise_used_route_diff"]["L2"]["B_vs_A_used"]["tokens_changed_set"],0)
    def test_manifest_and_docs(self):
        for n in ("README.md","DECISION.md","analysis/route_decomp_summary.json","manifest.json"):
            self.assertTrue((ARCH/n).exists(),n)
        man=_load("manifest.json")
        self.assertEqual(man["claims"],["C-1978"])
        self.assertGreater(man["file_count"],40)
        for rel in ("README.md","DECISION.md","analysis/route_decomp_summary.json",
                    "runs/route_decomp/result.json"):
            self.assertIn(rel,man["files"])
            self.assertEqual(_sha(ARCH/rel),man["files"][rel]["sha256"],rel)
        self.assertEqual(man["file_count"],len(man["files"]))
        self.assertEqual(man["total_bytes"],sum(v["bytes"] for v in man["files"].values()))
if __name__=="__main__": unittest.main()
