#!/usr/bin/env python3
"""Offline archive tests for non-quant four-path continuous 3-layer chains."""
from __future__ import annotations
import hashlib, json, sys, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import rk1828_w4a16_param as W4P
ARCH=ROOT/"results/2026-12-21-moe-nonquant-full-chain"
RUNS=ARCH/"runs"
SCRATCH={"x_row":0x100000,"xnative":0x110000,"S":0x120000,"Z":0x130000,"F":0x140000}
def _load(rel): return json.loads((ARCH/rel).read_text(encoding="utf-8"))
def _sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()
class ParamSmokeTests(unittest.TestCase):
    def test_w4_m4_chain_descriptor_still_compiles(self):
        img,meta=W4P.compile_w4_chain_descriptor(SCRATCH,f0_local=SCRATCH["F"],f1_local=0x150000,
            marker_local=0x160000,param_table_local=0x170000,M0=4,M1=8,group=32)
        self.assertEqual(meta["op_count"],2187)
        self.assertEqual(meta["marker_expected"][0]["completed_ops"],1100)
@unittest.skipUnless((RUNS/"official_A_bf16/result.json").exists(),"full-chain archive not present")
class NonQuantFullChainArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.s=_load("analysis/full_chain_summary.json")
    def test_paths_runs_and_tokens(self):
        s=self.s
        self.assertTrue(s["ok"])
        self.assertEqual(s["initial_tokens"]["count"],64)
        self.assertEqual(s["initial_tokens"]["sha256"],"7ecbc659a9592d5d82be2e340ba2a01892a7bfc8a07714f6cf622faaac43f934")
        for p,rel in (("A","official_A_bf16"),("B","independent_B_fp16"),("C","device_C_fp16"),("D","device_D_w4a16_g32")):
            r=_load(f"runs/{rel}/result.json")
            self.assertTrue(r["ok"],p)
            self.assertEqual(s["stage_data"][p]["token_ids_sha256"],s["initial_tokens"]["sha256"]) if s["stage_data"][p].get("token_ids_sha256") else None
            st=RUNS/rel/"stages"
            for l in range(3):
                self.assertTrue((st/f"hidden_out_L{l}.npy").exists())
                arr=np.load(st/f"hidden_out_L{l}.npy")
                self.assertEqual(arr.shape,(64,8192))
                self.assertTrue(np.isfinite(arr).all())
        for rel in ("device_C_fp16","device_D_w4a16_g32"):
            r=_load(f"runs/{rel}/result.json")
            self.assertTrue(r["leak_ok"] and r["err_event_zero"])
            self.assertLess(r["health_timing"]["ratio_post_over_pre"],2.0)
            self.assertEqual(len(r["stages"]),3)
        self.assertTrue(s["official_A_vs_archived_bf16_prefix"]["moe_in"]["exact_equal"])
        self.assertTrue(s["official_A_vs_archived_bf16_prefix"]["hidden_out"]["exact_equal"])
    def test_device_verification_and_errors(self):
        s=self.s
        for p in ("C","D"):
            for l in range(3):
                v=s["device_verification"][p][f"L{l}"]
                for key in ("routedY_vs_cpu_ref","sharedF_vs_cpu_ref","moe_out_vs_cpu_ref"):
                    self.assertTrue(v[key]["ok"],(p,l,key))
                    self.assertLess(v[key]["max_tolerance_ratio"],0.06)
        f=s["final_layer2_vs_A"]
        self.assertAlmostEqual(f["B"]["hidden_out"]["rel_l2"],0.0240967,places=6)
        self.assertAlmostEqual(f["C"]["hidden_out"]["rel_l2"],0.0241006,places=6)
        self.assertAlmostEqual(f["D"]["hidden_out"]["rel_l2"],0.0476365,places=6)
        p=s["pairwise"]
        self.assertAlmostEqual(p["C_vs_B"]["L2"]["hidden_out"]["rel_l2"],0.0008927,places=6)
        self.assertLess(p["C_vs_B"]["L2"]["hidden_out"]["rel_l2"],0.001)
        self.assertAlmostEqual(p["D_vs_C"]["L2"]["hidden_out"]["rel_l2"],0.0417477,places=6)
        self.assertEqual(p["C_vs_B"]["L0"]["route"]["tokens_changed_set"],0)
        self.assertEqual(p["C_vs_B"]["L1"]["route"]["tokens_changed_set"],1)
        self.assertEqual(p["C_vs_B"]["L1"]["route"]["changed_token_indices"],[55])
        self.assertEqual(p["C_vs_B"]["L2"]["route"]["tokens_changed_set"],0)
        self.assertEqual(p["B_vs_A"]["L2"]["route"]["tokens_changed_set"],12)
        self.assertEqual(p["D_vs_C"]["L2"]["route"]["tokens_changed_set"],10)
        self.assertEqual(p["C_vs_B"]["L2"]["route"]["same_slot_count"],512)
    def test_failures_recovery_and_manifest(self):
        for rel in ("device_C_fp16_failed_raw_ping","device_C_fp16_failed_raw_ping_retry",
                    "device_C_fp16_failed_shared_bytes","device_D_w4a16_g32_failed_missing_cache"):
            r=_load(f"runs/{rel}/result.json")
            self.assertFalse(r["ok"])
        br=_load("boot_prepare_after_host_reboot/boot_prepare_result.json")
        self.assertFalse(br["ok"])
        self.assertTrue(br["already_loaded"])
        self.assertEqual(br["failure_class"],"raw2_service_unavailable")
        bp=_load("boot_prepare_after_user_power_cycle/boot_prepare_result.json")
        self.assertTrue(bp["ok"] and not bp["already_loaded"] and bp["ping_ok"] and bp["health_ok"])
        for n in ("README.md","DECISION.md","analysis/full_chain_summary.json",
                  "analysis/runtime_manifest.json","manifest.json"):
            self.assertTrue((ARCH/n).exists(),n)
        man=_load("manifest.json")
        self.assertEqual(man["claims"],["C-1979"])
        self.assertGreater(man["file_count"],80)
        for rel in ("README.md","DECISION.md","analysis/full_chain_summary.json",
                    "analysis/runtime_manifest.json","runs/official_A_bf16/result.json",
                    "runs/independent_B_fp16/result.json","runs/device_C_fp16/result.json",
                    "runs/device_D_w4a16_g32/result.json"):
            self.assertIn(rel,man["files"])
            self.assertEqual(_sha(ARCH/rel),man["files"][rel]["sha256"],rel)
        self.assertEqual(man["file_count"],len(man["files"]))
        self.assertEqual(man["total_bytes"],sum(v["bytes"] for v in man["files"].values()))
if __name__=="__main__": unittest.main()
