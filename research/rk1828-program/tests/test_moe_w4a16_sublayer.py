#!/usr/bin/env python3
"""Offline regression tests for W4A16 MoE sublayer archive (priorities 1-6)."""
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

ARCH = ROOT / "results/2026-12-20-moe-w4a16-sublayer"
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


class W4A16ParamOfflineTests(unittest.TestCase):
    def test_parameter_table_packing(self):
        addrs = {"Wg": 0x10000, "Wu": 0x20000, "Wd": 0x30000}
        vals, blob = W4P.pack_w4_single_params(addrs, 0x40000)
        self.assertEqual(len(vals), 10)
        self.assertEqual(len(blob), 40)
        self.assertEqual(vals[0:3], [0x10000, 0x10100, 0x90000])
        self.assertEqual(vals[3:6], [0x20000, 0x20100, 0xA0000])
        self.assertEqual(vals[6:9], [0x30000, 0x30100, 0xB0000])
        self.assertEqual(vals[9], 0x40000)
        self.assertEqual(list(np.frombuffer(blob, dtype="<u4")), vals)
        cvals, cblob = W4P.pack_w4_chain_params(addrs, addrs, 0x40000, 0x50000)
        self.assertEqual(len(cvals), 20)
        self.assertEqual(len(cblob), 80)
        self.assertEqual(cvals[:10], vals)
        self.assertEqual(cvals[19], 0x50000)
        fvals, fblob = W4P.pack_fp16_single_params(addrs, 0x40000)
        self.assertEqual(fvals, [0x10000, 0x20000, 0x30000, 0x40000])
        self.assertEqual(len(fblob), 16)

    def test_parameterized_w4_single_compile(self):
        for group in (32, 128):
            for M in (4, 8):
                img, meta = W4P.compile_w4_single_descriptor(
                    SCRATCH, f_local=SCRATCH["F"], param_table_local=0x150000,
                    M=M, group=group)
                self.assertEqual(len(img), 20288)
                self.assertEqual(meta["op_count"], 1100)
                self.assertEqual(meta["expected_polls"], 8)
                self.assertEqual(meta["descriptor_kind"], "w4_single_param")
                self.assertEqual(meta["param_table_words"], 10)
                self.assertEqual(meta["param_table_bytes"], 40)
                self.assertEqual(meta["M"], M)
                audit = W4.branch_tail_audit(img, 0x160000, tail_bytes=20)
                self.assertTrue(audit["ok"], audit)
        # Verify every one of the 10 sentinel pointers becomes a table load.
        ev = W4P._w4_stage_events(SCRATCH, SCRATCH["F"], 8, 32)
        pev = W4P._parameterize_w4_stage(ev, stage_idx=0, param_table_local=0x150000)
        wt = [e for e in pev if e.get("kind") == "w_table"]
        self.assertEqual(len(wt), 10)
        self.assertEqual(sorted(e["offset"] for e in wt), [0, 4, 8, 12, 16, 20, 24, 28, 32, 36])
        self.assertTrue(all(e["table_local"] == 0x150000 for e in wt))

    def test_parameterized_chain_and_fp16_single_compile(self):
        for group in (32, 128):
            for M0, M1 in ((4, 4), (4, 8), (8, 4), (8, 8)):
                img, meta = W4P.compile_w4_chain_descriptor(
                    SCRATCH, f0_local=SCRATCH["F"], f1_local=0x150000,
                    marker_local=0x160000, param_table_local=0x170000,
                    M0=M0, M1=M1, group=group)
                self.assertEqual(len(img), 40000)
                self.assertEqual(meta["op_count"], 2187)
                self.assertEqual(meta["expected_polls"], 16)
                self.assertEqual(meta["param_table_words"], 20)
                self.assertEqual(meta["param_table_bytes"], 80)
                self.assertEqual(meta["M_pair"], [M0, M1])
                exp = meta["marker_expected"]
                self.assertEqual([x["completed_ops"] for x in exp], [1100, 2187])
                self.assertEqual([x["polls_done"] for x in exp], [8, 16])
                self.assertTrue(W4.branch_tail_audit(img, 0x180000, tail_bytes=20)["ok"])
        for M in (4, 8):
            img, meta = W4P.compile_fp16_single_descriptor(
                SCRATCH, f_local=SCRATCH["F"], param_table_local=0x150000, M=M)
            self.assertEqual(len(img), 20160)
            self.assertEqual(meta["op_count"], 1094)
            self.assertEqual(meta["expected_polls"], 8)
            self.assertEqual(meta["param_table_words"], 4)
            self.assertTrue(W4.branch_tail_audit(
                img, 0x160000, tail_bytes=4, extra_residues_mod256=(0xF0,))["ok"])


@unittest.skipUnless((RUNS / "coverage_256/result.json").exists(),
                     "W4A16 sublayer archive not present")
class W4A16SublayerArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = _load("analysis/sublayer_summary.json")

    def test_priority1_extended_bank(self):
        s = _load("runs/bank4_7_selector/result.json")
        self.assertTrue(s["ok"])
        self.assertEqual(s["passing_ports"], ["kdma0_kdma1_pdma"])
        self.assertTrue(s["leak_ok"] and s["err_event_zero"])
        self.assertEqual(s["err_event_hex_after"], "00" * 32)
        self.assertLess(s["health_timing"]["ratio_post_over_pre"], 2.0)
        pass_case = [c for c in s["cases"] if c["ok"]]
        self.assertEqual(len(pass_case), 1)
        self.assertEqual(pass_case[0]["name"], "kdma0_kdma1_pdma")
        self.assertLess(pass_case[0]["max_tolerance_ratio"], 0.03)
        e = _load("runs/bank4_7_ext/result.json")
        self.assertTrue(e["ok"] and e["all_g_ok"] and e["full_ok"])
        self.assertTrue(e["leak_ok"] and e["err_event_zero"])
        self.assertLess(e["health_timing"]["ratio_post_over_pre"], 2.0)
        for g in e["g_bank_scan"]:
            self.assertTrue(g["ok"] and g["bitwise_equal_bank0"], g.get("name"))
        for b in ("0", "4"):
            self.assertTrue(e["full_scan"][b]["F_ref_ok"])
            self.assertLess(e["full_scan"][b]["F_max_ratio_vs_ref"], 0.01)
        self.assertTrue(all(e["full_scan"]["bitwise_equal_bank4_vs_bank0"].values()))
        self.assertEqual(e["full_scan"]["4"]["descriptor"]["op_count"], 1106)
        for name in ("bank4_7_ext_failed_ref_key", "bank4_7_ext_failed_kdma0_only"):
            self.assertFalse(_load(f"runs/{name}/result.json")["ok"])

    def test_priority2_param_chain_and_failures(self):
        r = _load("runs/chain_bucket/result.json")
        self.assertTrue(r["ok"] and r["single_ok"] and r["chain_ok"])
        self.assertTrue(r["leak_ok"] and r["err_event_zero"])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(len(r["single_records"]), 8)
        self.assertTrue(all(x["ok"] for x in r["single_records"]))
        self.assertEqual(len(r["chain_records"]), 10)
        self.assertTrue(all(x["ok"] and x["marker_all_ok"]
                            for x in r["chain_records"]))
        self.assertTrue(r["single_determinism_repeat_ok"])
        self.assertTrue(r["single_determinism_repeat_sha_equal"])
        self.assertTrue(r["chain_repeat_ok"])
        self.assertTrue(r["chain_repeat_sha_equal"])
        for g in ("32", "128"):
            self.assertEqual(r["descriptors"]["single"][g]["4"]["bytes"], 20288)
            self.assertEqual(r["descriptors"]["single"][g]["4"]["meta"]["op_count"], 1100)
            for pair in ("M4M4", "M4M8", "M8M4", "M8M8"):
                d = r["descriptors"]["chain"][g][pair]
                self.assertEqual(d["bytes"], 40000)
                self.assertEqual(d["meta"]["op_count"], 2187)
                self.assertTrue(d["branch_tail_audit"]["ok"])

    def test_priority3_coverage_256(self):
        cov = self.summary["priority3_coverage"]
        self.assertEqual(len(cov), 6)
        for layer in (1, 2):
            for variant in ("fp16", "w4a16_g32", "w4a16_g128"):
                c = cov[f"L{layer}_{variant}"]
                self.assertTrue(c["ok"], (layer, variant))
                self.assertEqual(c["experts"], 256)
                self.assertEqual(c["missing_experts"], [])
                self.assertEqual(c["duplicates"], [])
                self.assertEqual(c["unique_output_sha256"], 256)
                self.assertEqual(c["descriptor_m_histogram"], {"M4": 256, "M8": 0})
                self.assertLess(c["max_ratio_vs_ref"], 0.05)
                self.assertEqual(c["completion_record_count"], 256)
        r = _load("runs/coverage_256/result.json")
        self.assertTrue(r["ok"] and r["leak_ok"] and r["err_event_zero"])
        self.assertEqual(r["free_errors"], [])
        for c in r["coverage"]:
            self.assertEqual(c["completion_record_count"], 256)
            self.assertTrue((RUNS / "coverage_256" / c["completion_records_file"]).exists())
        failed = _load("runs/coverage_256_failed_closed_fh/result.json")
        self.assertFalse(failed["ok"])
        self.assertEqual(failed["failure_class"], "exception")

    def test_priority4_5_full_sublayer_and_summary(self):
        for layer, count in ((0, 150), (1, 150), (2, 90)):
            r = _load(f"runs/bench_L{layer}/result.json")
            self.assertTrue(r["ok"], layer)
            self.assertTrue(r["leak_ok"] and r["err_event_zero"])
            self.assertEqual(r["free_errors"], [])
            self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
            self.assertEqual(len(r["sublayer"]), count)
            for c in r["sublayer"]:
                self.assertTrue(c["ok"] and c["verification"]["ok"], c["request_id"])
                self.assertTrue(c["router_alignment"]["ids_exact"])
                self.assertTrue(c["router_alignment"]["router_ok"])
                expected_loc = ("host_cpu" if c["shared_variant"] == "mixed_cpu_shared"
                                else "device_core0")
                self.assertEqual(c["shared"]["execution_location"], expected_loc)
            self.assertTrue(all(r["setup"]["weight_verified"][v]["blocks"] == 256
                                and not r["setup"]["weight_verified"][v]["mismatches"]
                                for v in ("fp16", "w4a16_g32", "w4a16_g128")))
        r2 = _load("runs/bench_L2/result.json")
        self.assertTrue(r2["coverage"] and all(c["ok"] for c in r2["coverage"]))
        smoke = _load("runs/sublayer_smoke_L1_T8/result.json")
        self.assertTrue(smoke["ok"] and all(c["verification"]["ok"]
                                            for c in smoke["sublayer"]))
        self.assertFalse(_load("runs/sublayer_smoke_L1_T8_failed_w32/result.json")["ok"])
        conds = self.summary["priority4_5_sublayer"]["route_conditions"]
        self.assertEqual(len(conds), 78)
        agg = self.summary["priority4_5_sublayer"]["aggregate_accuracy_vs_fp16"]
        self.assertAlmostEqual(agg["w4a16_g32__mixed_cpu_shared"]["Y_rel_l2"]["mean"],
                               0.0691, places=3)
        self.assertAlmostEqual(agg["w4a16_g128__mixed_cpu_shared"]["Y_rel_l2"]["mean"],
                               0.0925, places=3)
        self.assertGreater(agg["w4a16_g128__mixed_cpu_shared"]["Y_rel_l2"]["mean"],
                           agg["w4a16_g32__mixed_cpu_shared"]["Y_rel_l2"]["mean"])
        sp = self.summary["priority4_5_sublayer"]["aggregate_speedups_vs_fp16"]
        for k in ("w4a16_g32__mixed_cpu_shared", "w4a16_g32__device_shared"):
            self.assertGreater(sp[k]["card_speedup"]["mean"], 1.6)
            self.assertLess(sp[k]["card_speedup"]["mean"], 1.9)
        # g32 must be better than g128 for every matching route/condition.
        for c in conds:
            if c["variant"] != "w4a16_g32":
                continue
            peer = [x for x in conds if x["layer"] == c["layer"] and x["route"] == c["route"]
                    and x["shared_variant"] == c["shared_variant"]
                    and x["variant"] == "w4a16_g128"]
            self.assertEqual(len(peer), 1)
            self.assertLess(c["accuracy_vs_fp16"]["Y"]["rel_l2"],
                            peer[0]["accuracy_vs_fp16"]["Y"]["rel_l2"])
        # Per-layer trend for encyclopedia T8 g32 mixed.
        trend = [x for x in self.summary["priority4_5_sublayer"]["encyclopedia_layer_trend"]
                 if x["T"] == 8 and x["variant"] == "w4a16_g32"
                 and x["shared_variant"] == "mixed_cpu_shared"]
        self.assertEqual([x["layer"] for x in trend], [0, 1, 2])
        self.assertLess(trend[0]["Y_rel_l2"], trend[1]["Y_rel_l2"])
        self.assertLess(trend[1]["Y_rel_l2"], trend[2]["Y_rel_l2"])

    def test_refs_manifest_and_archive_manifest(self):
        rm = _load("refs/refs_manifest.json")
        self.assertEqual(rm["schema"], "rk1828-w4a16-sublayer-refs-v1")
        self.assertEqual(sorted(rm["layers"]["0"]["routes"]),
                         sorted(["encyclopedia_dev_T1", "encyclopedia_dev_T8",
                                 "encyclopedia_dev_T32", "code_dev_T8", "dialogue_dev_T8"]))
        self.assertIn("layer1_coverage_T32", rm["layers"]["1"]["routes"])
        self.assertIn("layer2_coverage_T32", rm["layers"]["2"]["routes"])
        z = np.load(ARCH / "refs/layer1/encyclopedia_dev_T8__w4a16_g32.npz")
        self.assertEqual(z["slot_F"].shape, (8, 8, 2048))
        self.assertEqual(z["Y_full"].shape, (8, 2048))
        for g in ("32", "128"):
            cm = _load(f"refs/cache_manifests/w4_residency_cache_g{g}_manifest.json")
            self.assertEqual(cm["group"], int(g))
            self.assertEqual(len(cm["entries"]), 768)
            self.assertEqual(cm["experts_per_layer"], 256)
        for name in ("README.md", "DECISION.md", "analysis/sublayer_summary.json",
                     "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertEqual(man["claims"], ["C-1972", "C-1973", "C-1974"])
        self.assertGreater(man["file_count"], 100)
        for rel in ("README.md", "DECISION.md", "analysis/sublayer_summary.json",
                    "runs/bank4_7_selector/result.json",
                    "runs/bank4_7_ext/result.json",
                    "runs/chain_bucket/result.json",
                    "runs/coverage_256/result.json",
                    "runs/bench_L0/result.json", "runs/bench_L1/result.json",
                    "runs/bench_L2/result.json",
                    "runs/sublayer_smoke_L1_T8/result.json",
                    "refs/refs_manifest.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)
        self.assertEqual(man["file_count"], len(man["files"]))
        self.assertEqual(man["total_bytes"], sum(v["bytes"] for v in man["files"].values()))


if __name__ == "__main__":
    unittest.main()
