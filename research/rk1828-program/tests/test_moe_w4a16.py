#!/usr/bin/env python3
"""Offline validation for W4A16 layout/descriptors, archive results, and tests."""
from __future__ import annotations

import hashlib
import json
import sys
import struct
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_w4a16_report as RPT  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-w4a16"
RUNS = ARCH / "runs"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class W4A16OfflineTests(unittest.TestCase):
    def test_pack_unpack_layout_sizes_and_formula(self):
        rs = np.random.RandomState(20261220)
        for group in (32, 64, 128):
            for k, n in ((256, 96), (512, 128)):
                w = rs.normal(0.0, 0.05, (k, n)).astype(np.float32)
                payload, info = W4.pack_w4a16(w, group, include_zero_points=True)
                self.assertEqual(info["group"], group)
                self.assertTrue(info["has_zero_points"])
                self.assertEqual(info["weight_bytes"], (n // 32) * (k // 32) * 512)
                self.assertEqual(info["metadata_bytes"], (n // 32) * ((k // group) // 2) * 160)
                dec = W4.unpack_w4a16(payload, k, n, group)
                self.assertEqual(dec["q"].shape, (k, n))
                self.assertEqual(dec["scales"].shape, (k // group, n))
                self.assertEqual(dec["zps"].shape, (k // group, n))
                sc = np.repeat(dec["scales"].astype(np.float32), group, axis=0)
                zp = np.repeat(dec["zps"].astype(np.float32), group, axis=0)
                expect = (dec["q"].astype(np.float32) + zp) * sc
                self.assertTrue(np.array_equal(dec["W"], expect))
                self.assertLess(float(np.max(np.abs(dec["W"] - w))), 0.05)

    def test_packer_matches_archived_device_payloads(self):
        for rel, tag, name, group in (
            ("payload_w4a16_g32_Wg.bin", "w4a16_g32", "Wg", 32),
            ("payload_w4a16_g128_Wg.bin", "w4a16_g128", "Wg", 128),
        ):
            p = RUNS / "full_ffn_tail32_t60" / rel
            if not p.exists():
                self.skipTest("archive payload not present")
            import rk1828_moe_full as MF
            wg, _wu, _wd = MF._load_expert_weight_fp16(
                ROOT / "results/2026-12-20-moe-layer1-validation", 0, layer=1)
            rebuilt, info = W4.pack_w4a16(np.ascontiguousarray(wg, dtype=np.float32), group,
                                          include_zero_points=True)
            self.assertEqual(rebuilt, p.read_bytes(), f"{tag}/{name}")
            self.assertEqual(hashlib.sha256(rebuilt).hexdigest(), info["payload_sha256"])

    def test_descriptor_field_formulas(self):
        cna32 = W4.cna_w4a16_words(8, 512, 2048, 32, has_zp=True)
        self.assertEqual(cna32[0], 0x7622)
        self.assertEqual(cna32[12], 0xB6011FC5)
        self.assertEqual(cna32[17], 0x10000000)
        self.assertEqual(cna32[23], 0x100A02)
        self.assertEqual(cna32[24], 1)
        cna128 = W4.cna_w4a16_words(8, 512, 2048, 128, has_zp=True)
        self.assertEqual(cna128[12], 0xB6031FC5)
        self.assertEqual(cna128[23], 0x100282)
        down32 = W4.cna_w4a16_words(8, 2048, 512, 32, has_zp=True)
        self.assertEqual(down32[12], 0xB6011FC5)
        self.assertEqual(down32[23], 0x400282)
        down128 = W4.cna_w4a16_words(8, 2048, 512, 128, has_zp=True)
        self.assertEqual(down128[12], 0xB6031FC5)
        self.assertEqual(down128[23], 0x4000A2)
        nozp = W4.cna_w4a16_words(8, 512, 2048, 32, has_zp=False)
        self.assertEqual(nozp[12], 0xB0011C45)
        self.assertEqual(nozp[23], 0x100802)
        self.assertEqual(W4.core_w4a16_words(8, 512, 2048)[0], 0x10760200)
        dpu_plain = W4.dpu_w4a16_words(8, 512, 2048)
        self.assertEqual((dpu_plain[0], dpu_plain[1], dpu_plain[10], dpu_plain[11], dpu_plain[29]),
                         (0x40802790, 0x78008421, 8, 8, 0xFFFFFFFF))
        dpu_silu = W4.dpu_w4a16_words(8, 512, 2048, fused_silu=True)
        self.assertEqual((dpu_silu[0], dpu_silu[1], dpu_silu[10], dpu_silu[11], dpu_silu[29]),
                         (0x408027D0, 0x78008421, 8, 8, 0xFFFFFFFF))
        dpu_mul = W4.dpu_w4a16_words(8, 512, 2048, fused_mul=True)
        self.assertEqual((dpu_mul[0], dpu_mul[1], dpu_mul[10], dpu_mul[11], dpu_mul[20], dpu_mul[21]),
                         (0x40802790, 0x78008421, 8, 8, 0x325A, 0x801))
        rdma_silu = W4.rdma_w4a16_words(8, 512, fused_mul=False)
        self.assertEqual((rdma_silu[0], rdma_silu[10]), (0x77000E, 8))
        rdma_mul = W4.rdma_w4a16_words(8, 512, fused_mul=True)
        self.assertEqual((rdma_mul[0], rdma_mul[2], rdma_mul[10], rdma_mul[11]),
                         (0x77000E, 0x50000008, 8, 8))

    def test_full_plan_events_and_tail32_compile(self):
        base = {"x_row": 0x98D00, "xnative": 0xA0F00, "S": 0xA9100, "Z": 0xAB200,
                "F": 0xAD400, "Wg": 0xB5600, "Wu": 0x149800, "Wd": 0x1DDA00}
        events, outputs = W4.w4a16_plan_full_events(base, 8, 2048, 512, 32, has_zp=True)
        self.assertEqual(len(events), 1087)
        self.assertEqual(outputs["F"], (8, 2048))
        rdma = [e for e in events if e["kind"] == "v" and e["addr"] == 0xFFF05020]
        self.assertEqual(len(rdma), 3)  # load + silu + mul
        self.assertEqual((rdma[1]["words"][0], rdma[1]["words"][10]), (0x77000E, 8))
        self.assertEqual((rdma[2]["words"][0], rdma[2]["words"][2], rdma[2]["words"][10]),
                         (0x77000E, 0x50000008, 8))
        img = W4.compile_w4a16_l1(events)
        meta = RD.parse_l1_descriptor_header(img[:0x60])
        self.assertEqual(meta["op_count"], 1100)
        self.assertEqual(meta["poll_limit"], 25_000_000)
        audit = W4.branch_tail_audit(img, 0xA06900)
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["tail_bytes"], 32)
        # Wider tail avoidance changes branch placement relative to historical 4-byte tail.
        img4 = RD.compile_events_to_l1(
            events, prepend_init_prefix=True, append_final_poll=False,
            poll_limit=25_000_000, avoid_branch_512b_end=True,
            avoid_branch_tail_bytes=4, tail_core_reg="a4")
        self.assertNotEqual(img, img4)

    def test_failure_history_preserved(self):
        for name in ("full_ffn_failed_serialize", "full_ffn_failed_rdma_missing",
                     "full_ffn_failed_w23_field", "full_ffn_failed_intermittent_timeout",
                     "full_ffn_failed_header_t60_align", "full_ffn_failed_imm_t60_align",
                     "projection_g32_failed_header_hazard", "poll_diag_minimal"):
            self.assertTrue((RUNS / name).is_dir(), name)
        self.assertTrue((RUNS / "full_ffn_failed_serialize/container_run.log").exists())
        for name in ("full_ffn_failed_intermittent_timeout",
                     "full_ffn_failed_header_t60_align", "full_ffn_failed_imm_t60_align"):
            r = _load(f"runs/{name}/result.json")
            self.assertFalse(r["ok"])
            self.assertEqual(r["failure_class"], "verification")
        d = _load("runs/poll_diag_minimal/result.json")
        ex = d["failure_examples"][0]
        self.assertEqual(ex["trial"], 26)
        self.assertEqual(ex["descriptor_header"]["status"], 2)
        self.assertEqual(ex["descriptor_header"]["completed_ops"], 1087)
        self.assertEqual(ex["descriptor_header"]["polls_done"], 5)
        self.assertEqual(ex["polls"][0]["d5_a4"], 25_000_000)
        self.assertEqual(ex["polls"][0]["d5_a1_iters"], 16)


@unittest.skipUnless((RUNS / "residency_parallel/result.json").exists(),
                     "W4A16 device archive not present")
class W4A16ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = _load("analysis/w4a16_summary.json")
        cls.p32 = _load("runs/projection_g32_tail32/result.json")
        cls.p128 = _load("runs/projection_g128_tail32/result.json")
        cls.full = _load("runs/full_ffn_tail32_t60/result.json")
        cls.resid = _load("runs/residency_parallel/result.json")

    def test_single_projection_archive(self):
        for r, group, payload_bytes in ((self.p32, 32, 606208), (self.p128, 128, 544768)):
            self.assertTrue(r["ok"])
            self.assertIsNone(r.get("failure_class"))
            self.assertEqual(r["weights"]["pack"]["group"], group)
            self.assertEqual(r["weights"]["pack"]["payload_bytes"], payload_bytes)
            self.assertEqual(r["descriptor"]["op_count"], 33)
            self.assertTrue(r["determinism_A1_eq_A2_sha256"])
            self.assertTrue(r["leak_ok"] and r["err_event_zero"])
            self.assertEqual(r["free_errors"], [])
            for tag in ("A1", "A2", "B1", "Z1"):
                s = r["samples"][tag]
                self.assertTrue(s["ok"] and s["descriptor_completion_ok"], (group, tag))
                self.assertLess(s["max_tolerance_ratio_vs_w4a16_ref"], 0.05)
            self.assertTrue(r["fp16_control_A"]["ok"])
            self.assertTrue(r["fp16_control_A"]["descriptor_completion_ok"])
            self.assertLess(r["fp16_control_A"]["max_abs_vs_fp16w_ref"], 0.01)

    def test_full_ffn_accuracy_and_runtime(self):
        r = self.full
        self.assertTrue(r["ok"])
        self.assertTrue(r["verification_ok"] and r["runtime_ok"] and r["determinism_ok"])
        self.assertTrue(r["leak_ok"] and r["err_event_zero"])
        self.assertEqual(r["free_errors"], [])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        for var in ("fp16", "w4a16_g32", "w4a16_g128"):
            self.assertEqual(len(r["runtime_trials"][var]), 60)
            self.assertTrue(r["runtime_summary"][var]["all_completions_ok"], var)
            self.assertTrue(r["runtime_summary"][var]["deterministic_F_raw_sha256"], var)
            for tag in ("A", "B", "Z"):
                self.assertTrue(r["samples"][var][tag]["ok"], (var, tag))
        g32 = r["runtime_summary"]["w4a16_g32"]
        g128 = r["runtime_summary"]["w4a16_g128"]
        fp16 = r["runtime_summary"]["fp16"]
        self.assertAlmostEqual(g32["card_elapsed_us"]["p50"], 174.417, places=3)
        self.assertAlmostEqual(g128["card_elapsed_us"]["p50"], 174.417, places=3)
        self.assertAlmostEqual(fp16["card_elapsed_us"]["p50"], 295.75, places=3)
        self.assertAlmostEqual(g32["card_speedup_vs_fp16_median"], 1.6956, places=3)
        self.assertAlmostEqual(g128["card_speedup_vs_fp16_median"], 1.6956, places=3)
        self.assertAlmostEqual(g32["wall_speedup_vs_fp16_median"], 1.3278, places=3)
        self.assertAlmostEqual(g128["wall_speedup_vs_fp16_median"], 1.3356, places=3)
        for var in ("w4a16_g32", "w4a16_g128"):
            audit = r["descriptors"][var]["branch_tail_audit"]
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["tail_bytes"], 32)
            self.assertEqual(r["descriptors"][var]["op_count"], 1100)
            self.assertEqual(r["weight_payloads"][var]["Wg"]["bytes"], 606208 if "g32" in var else 544768)
        a32 = r["samples"]["w4a16_g32"]["A"]["vs_variant_reference"]
        a128 = r["samples"]["w4a16_g128"]["A"]["vs_variant_reference"]
        self.assertLess(a32["F"]["max_tolerance_ratio"], 0.02)
        self.assertLess(a128["F"]["max_tolerance_ratio"], 0.02)
        q32 = r["samples"]["w4a16_g32"]["A"]["vs_fp16_weight_reference"]["F"]
        q128 = r["samples"]["w4a16_g128"]["A"]["vs_fp16_weight_reference"]["F"]
        self.assertAlmostEqual(q32["max_abs"], 0.016354339197278023, places=9)
        self.assertAlmostEqual(q128["max_abs"], 0.0198886226862669, places=9)
        self.assertLess(q32["rel_l2"], q128["rel_l2"])
        self.assertGreater(q32["cosine"], q128["cosine"])

    def test_residency_and_four_core_parallel(self):
        r = self.resid
        self.assertTrue(r["ok"])
        self.assertTrue(r["residency_ok"] and r["parallel_ok"] and r["timing_ok"])
        self.assertTrue(r["leak_ok"] and r["err_event_zero"])
        self.assertEqual(r["free_errors"], [])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        res = r["residency"]
        self.assertEqual(res["layers"], 3)
        self.assertEqual(res["experts_per_layer"], 256)
        self.assertEqual(res["total_experts"], 768)
        self.assertEqual(res["blocks_verified"], 768)
        self.assertEqual(res["matrices_verified"], 2304)
        self.assertEqual(res["verified_bytes"], 1396703232)
        self.assertEqual(res["readback_mismatch_count"], 0)
        self.assertEqual(res["unique_block_sha256"], 768)
        self.assertEqual(res["blocks_per_bank"], {str(b): 96 for b in range(8)})
        self.assertEqual(res["blocks_per_layer"], {"L0": 256, "L1": 256, "L2": 256})
        self.assertTrue(all(v == 174587904 for v in res["allocated_bytes_per_bank"].values()))
        self.assertTrue(all(v > 0 for v in res["headroom_to_heap_end_per_bank"].values()))
        for name in ("single_core0", "parallel_A", "parallel_B"):
            for c, out in r["samples"][name]["outputs"].items():
                self.assertTrue(out["ok"], (name, c))
        self.assertTrue(all(r["determinism"][str(c)]["parallel_A_eq_parallel_B_F_sha256"]
                            for c in range(4)))
        self.assertTrue(r["determinism"]["0"]["parallel_A_eq_single_core0_F_sha256"])
        rt = r["runtime"]
        self.assertAlmostEqual(rt["parallel_summary"]["card_elapsed_us"]["p50"], 171.208, places=3)
        self.assertAlmostEqual(rt["sequential_single_sum_card_us_p50"], 707.583, places=3)
        self.assertGreater(rt["parallel_card_speedup_vs_sequential_sum"], 4.0)
        self.assertAlmostEqual(rt["parallel_wall_speedup_vs_sequential_sum"], 3.9937, places=3)
        self.assertAlmostEqual(rt["parallel_card_p50_over_single_core0_p50"], 0.9816, places=3)
        for c in range(4):
            self.assertTrue(rt["single_summary"][str(c)]["all_completions_ok"])
            self.assertTrue(rt["single_summary"][str(c)]["all_F_match_baseline"])

    def test_report_and_manifest(self):
        rebuilt = RPT.build(ARCH)
        self.assertEqual(rebuilt, self.summary)
        self.assertEqual(rebuilt["claims"], ["C-1970", "C-1971"])
        self.assertTrue(rebuilt["step3_4_full_expert_ffn"]["ok"])
        self.assertTrue(rebuilt["step5_residency_parallel"]["ok"])
        for name in ("README.md", "DECISION.md", "analysis/w4a16_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreaterEqual(man["file_count"], 20)
        for rel in ("README.md", "DECISION.md", "analysis/w4a16_summary.json",
                    "runs/full_ffn_tail32_t60/result.json",
                    "runs/residency_parallel/result.json",
                    "runs/projection_g32_tail32/result.json",
                    "runs/projection_g128_tail32/result.json",
                    "runs/poll_diag_minimal/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)
        self.assertTrue((ROOT / "tools/rk1828_w4a16.py").exists())
        self.assertTrue((ROOT / "tests/test_moe_w4a16.py").exists())


if __name__ == "__main__":
    unittest.main()
