#!/usr/bin/env python3
"""Offline validation for the 2026-12-20 extended-bank archive."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_ext_bank_report as RPT  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-extended-banks"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "runs/alloc_probe/result.json").exists(), "extended-bank archive not present")
class ExtendedBankArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = _load("analysis/extended_banks_summary.json")
        cls.alloc = _load("runs/alloc_probe/result.json")
        cls.copy = _load("runs/dpu_copy_probe/result.json")
        cls.scan = _load("runs/cna_selector_scan/result.json")
        cls.confirm = _load("runs/cna_confirm/result.json")
        cls.confirm_failed = _load("runs/cna_confirm_failed_wg_bug/result.json")
        cls.perf = _load("runs/perf_swap/result.json")
        cls.perf_fail1 = _load("runs/perf_swap_failed_cleanup_timeout/result.json")
        cls.perf_fail2 = _load("runs/perf_swap_failed_f_size_overflow/result.json")
        cls.multi = _load("runs/multicore/result.json")
        cls.boot = _load("runs/boot_prepare_after_perf_reset/boot_prepare_result.json")
        cls.p3 = _load(ARCH.parent / "2026-12-20-moe-layer1-validation/runs/p3_capacity_probe/result.json")

    def test_heap_capacity_and_ping_decode(self):
        hc = self.summary["heap_capacity"]
        self.assertEqual(hc["heap_end_local"], "0x28000000")
        self.assertEqual(hc["heap_end_MiB"], 640.0)
        self.assertIn(">> 32", hc["decoded_ping_semantics"])
        expected_total = {
            "0": 0x27F80000, "1": 0x27F80000, "2": 0x26BE5D40, "3": 0x27F80000,
            "4": 0x26BE5D40, "5": 0x26680000, "6": 0x27F80000, "7": 0x27F80000,
        }
        expected_origin = {"0": "0x80000", "1": "0x80000", "2": "0x141a2c0", "3": "0x80000",
                           "4": "0x141a2c0", "5": "0x1980000", "6": "0x80000", "7": "0x80000"}
        for b in map(str, range(8)):
            v = hc["banks"][b]
            self.assertEqual(v["total_bytes_decoded"], expected_total[b], b)
            self.assertEqual(v["heap_origin_derived"], expected_origin[b], b)
            self.assertEqual(v["raw_total_bytes"] >> 32, expected_total[b], b)
            self.assertEqual(v["raw_total_bytes"] & 0xFFFFFFFF, int(b), b)
            self.assertLess(v["used_bytes_decoded"], 1 << 20, b)
        # alloc probe capacity and host DMA for banks 0/4/5/6/7
        self.assertTrue(self.alloc["ok"])
        self.assertTrue(self.alloc["all_probes_complete"])
        self.assertTrue(self.alloc["leak_ok"])
        self.assertTrue(self.alloc["err_event_zero"])
        expected_blocks = {"0": 106, "4": 103, "5": 102, "6": 106, "7": 106}
        for b, blocks in expected_blocks.items():
            pb = self.alloc["per_bank"][b]
            self.assertEqual(pb["blocks_allocated"], blocks, b)
            self.assertTrue(pb["host_dma_roundtrip_ok"], b)
            self.assertLess(pb["max_local_end"], 0x28000000, b)
            self.assertGreater(pb["max_local_end"] + self.alloc["block_bytes"], 0x28000000, b)
        # core banks 0-3 from earlier safe capacity probe
        for b, blocks in {"0": 106, "1": 106, "2": 103, "3": 106}.items():
            self.assertEqual(self.p3["per_bank_6mib_blocks"][b]["blocks_allocated"], blocks)
            self.assertLess(self.p3["per_bank_6mib_blocks"][b]["max_local_end"], 0x28000000)
        # decoded sum of eight banks exceeds the 3072 MiB two-layer routed weight requirement
        total_mib = sum(v["total_MiB_decoded"] for v in hc["banks"].values())
        self.assertAlmostEqual(total_mib, 5051.795532, places=4)
        self.assertGreater(total_mib, 4096.0)

    def test_dpu_copy_and_cna_direct_access(self):
        self.assertTrue(self.copy["ok"])
        self.assertTrue(self.copy["all_cases_match"])
        self.assertEqual(len(self.copy["cases"]), 8)
        for c in self.copy["cases"]:
            self.assertIn(c["bank"], (4, 5, 6, 7))
            self.assertIn(c["direction"], ("ext_read", "ext_write"))
            self.assertTrue(c["all_bytes_match"] and c["payload_ok"] and c["guards_ok"] and c["src_unchanged"])
        self.assertTrue(self.copy["leak_ok"])
        self.assertTrue(self.copy["err_event_zero"])
        # Selector scan: only RD_KDMA0 path3 reads bank4 weights.
        self.assertTrue(self.scan["ok"])
        self.assertTrue(self.scan["baseline_ok"])
        by_name = {c["name"]: c for c in self.scan["cases"]}
        self.assertTrue(by_name["baseline_local"]["budget_ok_0p01_0p01"])
        self.assertTrue(by_name["bank4_kdma0"]["budget_ok_0p01_0p01"])
        for name in ("bank4_default_path", "bank4_kdma1", "bank4_fdma", "bank4_pdma"):
            self.assertFalse(by_name[name]["budget_ok_0p01_0p01"], name)
        # Confirmation: G bank4-7 and full bank4 match local baseline bitwise.
        self.assertTrue(self.confirm["ok"])
        self.assertTrue(self.confirm["expectations_all_ok"])
        self.assertTrue(self.confirm["leak_ok"])
        self.assertTrue(self.confirm["err_event_zero"])
        cby = {c["name"]: c for c in self.confirm["cases"]}
        for name in ("G_bank4_kdma0_addr7", "G_bank5_kdma0_addr7",
                     "G_bank6_kdma0_addr7", "G_bank7_kdma0_addr7",
                     "G_bank4_kdma0_addr5", "full_bank4_kdma0_addr7"):
            self.assertTrue(cby[name]["bitwise_equal_baseline"], name)
            self.assertTrue(cby[name]["expectation_ok"], name)
            self.assertTrue(all(v["budget_ok_0p01_0p01"] for v in cby[name]["outputs"].values()), name)
        for name in ("G_bank4_wrong_addr_bank5", "G_bank4_default_path"):
            self.assertFalse(cby[name]["bitwise_equal_baseline"], name)
        # Failed confirmation attempt preserved.
        self.assertFalse(self.confirm_failed["ok"])
        self.assertEqual(self.confirm_failed["failure_class"], "expectation_mismatch")

    def test_perf_swap_descriptor_relocation_and_failures(self):
        self.assertTrue(self.perf["ok"])
        self.assertTrue(self.perf["baseline_correctness_ok"])
        self.assertTrue(self.perf["swap_ok"])
        self.assertTrue(self.perf["leak_ok"])
        self.assertTrue(self.perf["err_event_zero"])
        self.assertLess(self.perf["health_timing"]["ratio_post_over_pre"], 2.0)
        lat = self.perf["compute_latency"]
        self.assertLess(lat["full_bank4"]["card_elapsed_us"]["median"] /
                        lat["full_bank0"]["card_elapsed_us"]["median"], 1.05)
        self.assertLess(lat["G_bank4"]["card_elapsed_us"]["median"] /
                        lat["G_bank0"]["card_elapsed_us"]["median"], 1.05)
        up = self.perf["host_upload_6mib"]
        self.assertEqual(up["bank0"]["bytes"], 6 * 1024 * 1024)
        self.assertEqual(up["bank4"]["bytes"], 6 * 1024 * 1024)
        self.assertLess(up["bank4"]["median_ms"] / up["bank0"]["median_ms"], 1.2)
        self.assertTrue(all(v["ok"] for v in self.perf["host_upload_readback"].values()))
        # Correctness and swap chain.
        for name in ("G_bank0", "G_bank4", "full_bank0", "full_bank4", "full_slot0", "full_slot1"):
            self.assertTrue(self.perf["correctness"][name]["all_budget_ok"], name)
            self.assertEqual(self.perf["correctness"][name]["descriptor_header"]["status"], 4, name)
        self.assertEqual(self.perf["correctness"]["G_bank0"]["outputs"]["G"]["raw_sha256"],
                         self.perf["correctness"]["G_bank4"]["outputs"]["G"]["raw_sha256"])
        for k in ("S", "Z", "F"):
            self.assertEqual(self.perf["correctness"]["full_bank0"]["outputs"][k]["raw_sha256"],
                             self.perf["correctness"]["full_bank4"]["outputs"][k]["raw_sha256"], k)
        diff = self.perf["slot_descriptor_diff"]
        self.assertTrue(diff["same_length"])
        self.assertGreater(diff["differing_byte_count"], 0)
        self.assertLessEqual(diff["differing_byte_count"], 32)
        self.assertEqual(len(self.perf["swap"]), 2)
        sw1, sw2 = self.perf["swap"]
        self.assertTrue(sw1["descriptor_sha256_unchanged"])
        self.assertTrue(sw1["all_budget_ok_vs_expert1"])
        self.assertTrue(all(sw1["bitwise_equal_slot1_outputs"].values()))
        self.assertTrue(all(sw1["differs_from_initial_expert0"].values()))
        self.assertTrue(sw2["descriptor_sha256_unchanged"])
        self.assertTrue(sw2["all_budget_ok_vs_expert0"])
        self.assertTrue(all(sw2["bitwise_equal_initial_slot0"].values()))
        self.assertTrue(all(v["budget_ok_0p01_0p01"] for v in self.perf["final_outputs"].values()))
        # Failed perf attempts are preserved with distinct causes.
        self.assertFalse(self.perf_fail1["ok"])
        self.assertEqual(self.perf_fail1["failure_class"], "health_after_error")
        self.assertFalse(self.perf_fail2["ok"])
        self.assertEqual(self.perf_fail2["failure_class"], "cleanup")
        self.assertEqual(self.perf_fail2["leak_bytes_banks_decoded"]["0"], 8736)
        self.assertEqual(self.perf_fail2["bank_stats_after_free_decoded"]["0"]["used_bytes"], 8832)
        # Recovery reload metadata.
        self.assertTrue(self.boot["ok"])
        self.assertFalse(self.boot["already_loaded"])
        self.assertTrue(self.boot["ping_ok"])
        self.assertTrue(self.boot["health_ok"])
        self.assertEqual(self.boot["patch_version_hex"], "0x00020001")
        self.assertEqual(self.boot["boot_patch_sha256"],
                         "c69fb622cffa3cd2814396e6066b42090c3b51899518d71b0c73019282a43d43")

    def test_multicore_and_summary_consistency(self):
        self.assertTrue(self.multi["ok"])
        self.assertTrue(self.multi["leak_ok"])
        self.assertTrue(self.multi["err_event_zero"])
        self.assertLess(self.multi["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(set(self.multi["modes"]), {"same_bank4", "distinct_banks_4_7"})
        for mode, expected_banks in (("same_bank4", [4, 4, 4, 4]),
                                     ("distinct_banks_4_7", [4, 5, 6, 7])):
            mv = self.multi["modes"][mode]
            self.assertTrue(mv["all_trials_ok"], mode)
            self.assertGreaterEqual(mv["median_card_elapsed_us"], 0.0)
            self.assertEqual(len(mv["trials"]), 3)
            for t in mv["trials"]:
                self.assertTrue(t["all_ok"], (mode, t["trial"]))
                self.assertTrue(t["cross_core_bitwise_equal"], (mode, t["trial"]))
                self.assertTrue(t["bitwise_stable_vs_first_trial"], (mode, t["trial"]))
                self.assertEqual([t["cores"][str(c)]["weight_bank"] for c in range(4)], expected_banks)
                for c in range(4):
                    core = t["cores"][str(c)]
                    self.assertTrue(core["descriptor_complete"])
                    for name in ("S", "Z", "F"):
                        self.assertTrue(core["outputs"][name]["budget_ok_0p01_0p01"])
        # Report builder reproduces key summary values from raw result files.
        rebuilt = RPT.build(ARCH)
        self.assertEqual(rebuilt["perf_swap"]["ok"], self.perf["ok"])
        self.assertEqual(rebuilt["multicore"]["ok"], self.multi["ok"])
        self.assertEqual(rebuilt["heap_capacity"]["heap_end_local"], "0x28000000")
        self.assertEqual(rebuilt["cna_access"]["confirm"]["ok"], self.confirm["ok"])
        # Archive docs and manifest.
        for name in ("README.md", "DECISION.md", "analysis/extended_banks_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreater(man["file_count"], 100)
        for rel in ("README.md", "DECISION.md", "analysis/extended_banks_summary.json",
                    "runs/perf_swap/result.json", "runs/multicore/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)


if __name__ == "__main__":
    unittest.main()
