#!/usr/bin/env python3
"""Offline validation for the 2026-12-20 multilayer follow-up archive."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_multilayer_report as RPT  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-multilayer-followup"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "runs/dependency_capacity/result.json").exists(),
                     "multilayer follow-up archive not present")
class MultilayerFollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dep = _load("runs/dependency_capacity/result.json")
        cls.fail_key = _load("runs/dependency_capacity_failed_router_ratio_key/result.json")
        cls.fail_flag = _load("runs/dependency_capacity_failed_verification_flag/result.json")
        cls.ov = _load("runs/upload_compute_overlap/result.json")
        cls.summary = _load("analysis/multilayer_summary.json")

    def test_dependency_chain_hybrid(self):
        self.assertTrue(self.dep["ok"])
        self.assertIsNone(self.dep.get("failure_class"))
        self.assertTrue(self.dep["setup_layer0_readback_ok"])
        self.assertTrue(self.dep["setup_layer1_readback_ok"])
        self.assertTrue(self.dep["leak_ok"])
        self.assertTrue(self.dep["err_event_zero"])
        self.assertLess(self.dep["health_timing"]["ratio_post_over_pre"], 2.0)
        idep = self.dep["interlayer_dependency"]
        self.assertTrue(idep["ok"])
        self.assertEqual(set(idep["windows"]), {"8", "32"})
        expected_x = {
            "8": {"max_abs": 0.0234375, "changed": 11417, "elements": 16384, "used": 27},
            "32": {"max_abs": 0.0625, "changed": 47708, "elements": 65536, "used": 67},
        }
        for T, exp in expected_x.items():
            w = idep["windows"][T]
            self.assertTrue(w["layer0_request"]["ok"], T)
            self.assertTrue(w["layer0_request"]["verification"]["ok"], T)
            self.assertTrue(w["layer1_derived_request"]["ok"], T)
            self.assertTrue(w["layer1_derived_request"]["verification"]["ok"], T)
            self.assertLess(w["layer0_request"]["verification"]["final_Y"]["max_tolerance_ratio"], 0.05)
            self.assertLess(w["layer1_derived_request"]["verification"]["final_Y"]["max_tolerance_ratio"], 0.05)
            for side in ("layer0_request", "layer1_derived_request"):
                mon = w[side]["weight_dma_monitor"]
                self.assertEqual(mon["write_overlap_weight_bytes"], 0, (T, side))
                self.assertEqual(mon["read_overlap_weight_bytes"], 0, (T, side))
            xd = w["X1_from_device_L0_vs_frozen_X1"]
            self.assertFalse(xd["bitwise_equal"], T)
            self.assertAlmostEqual(xd["max_abs"], exp["max_abs"], places=6)
            self.assertEqual(xd["changed_elements"], exp["changed"])
            self.assertEqual(xd["elements"], exp["elements"])
        neg = idep["negative_control_zero_T8"]
        self.assertTrue(neg["layer1_zero_ok"])
        self.assertGreater(neg["max_abs_zero_minus_device_chain"], 0.05)
        self.assertEqual(neg["changed_elements"], neg["elements"])
        self.assertNotEqual(neg["zero_X1_sha256"], neg["dev_X1_sha256"])
        meta = idep["derived_route_meta"]
        self.assertEqual({k for k in meta if not k.startswith("_")}, {"T8_dev", "T8_zero", "T32_dev"})
        for tag, exp in {"T8_dev": 27, "T8_zero": 25, "T32_dev": 67}.items():
            m = meta[tag]
            self.assertTrue(m["router_ok"], tag)
            self.assertTrue(m["ids_exact_torch"], tag)
            self.assertEqual(m["used_experts"], exp, tag)
            self.assertLess(m["router_alpha_max_ratio"], 0.1, tag)
        self.assertGreater(meta["_build_ms"], 0.0)
        for rel in ("runs/dependency_capacity/dependency/Y0_T8_device.npy",
                    "runs/dependency_capacity/dependency/Y0_T32_device.npy",
                    "runs/dependency_capacity/dependency/Y1_T8_dev_device.npy",
                    "runs/dependency_capacity/dependency/Y1_T8_zero_device.npy",
                    "runs/dependency_capacity/dependency/Y1_T32_dev_device.npy",
                    "runs/dependency_capacity/dependency/X1_T8_from_device_L0.npy",
                    "runs/dependency_capacity/dependency/X1_T8_zero_L0_moe.npy",
                    "runs/dependency_capacity/dependency/X1_T32_from_device_L0.npy"):
            self.assertTrue((ARCH / rel).exists(), rel)

    def test_three_layer_capacity_placeholders(self):
        cap = self.dep["three_layer_capacity_placeholders"]
        self.assertTrue(cap["ok"])
        self.assertTrue(cap["allocation_ok"])
        self.assertTrue(cap["freed_clean"])
        self.assertTrue(cap["placeholder_only_no_layer2_weights_downloaded"])
        self.assertEqual(cap["free_errors"], [])
        self.assertEqual(cap["placeholder_counts"], {
            "routed_weight_blocks": 256, "shared_weight_blocks": 1,
            "descriptor_blocks": 513, "scratch_blocks": 4, "total_allocations": 774})
        self.assertEqual(sum(cap["planned_bytes"].values()), 1627852544)
        self.assertEqual(cap["planned_bytes"], {
            "routed_weights": 1610612736, "shared_weights": 6291456,
            "descriptors": 10358528, "scratch": 589824})
        self.assertEqual(cap["used_after_free"], cap["used_before"])
        self.assertEqual(set(cap["per_bank"]), set(map(str, range(8))))
        exp_headroom = {0: 51680512, 1: 58136064, 2: 37581568, 3: 58136064,
                        4: 33398784, 5: 40322816, 6: 66537216, 7: 66537216}
        for b in map(str, range(8)):
            v = cap["per_bank"][b]
            self.assertEqual(v["combined_overlap_count"], 0, b)
            self.assertLessEqual(int(v["combined_max_local_end"], 16), 0x28000000, b)
            self.assertEqual(v["combined_headroom_to_heap_end"], exp_headroom[int(b)], b)
            self.assertGreater(v["placeholder_bytes"], 0, b)
            self.assertGreater(v["placeholder_count"], 0, b)
            # allocator used increase must cover planned placeholder bytes.
            delta = cap["used_after_alloc"][b] - cap["used_before"][b]
            self.assertGreaterEqual(delta, v["placeholder_bytes"], b)
        self.assertEqual(min(exp_headroom.values()), 33398784)
        self.assertEqual(sum(exp_headroom.values()), 412330240)
        self.assertEqual(cap["placeholder_counts"]["total_allocations"],
                         sum(v["placeholder_count"] for v in cap["per_bank"].values()))

    def test_upload_compute_overlap(self):
        ov = self.ov
        self.assertTrue(ov["ok"])
        self.assertIsNone(ov.get("failure_class"))
        self.assertTrue(ov["leak_ok"])
        self.assertTrue(ov["err_event_zero"])
        self.assertEqual(ov["free_errors"], [])
        self.assertLess(ov["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(ov["descriptor_bytes"], 78848)
        self.assertEqual(ov["descriptor_op_count"], 4337)
        iso = ov["isolated"]
        self.assertEqual(iso["compute_only_card_us"]["n"], 6)
        self.assertAlmostEqual(iso["compute_only_card_us"]["median"], 1160.25, places=1)
        self.assertAlmostEqual(iso["compute_only_ms"]["median"], 1.386, places=2)
        self.assertAlmostEqual(iso["upload_only_6mib_ms"]["median"], 19.133, places=2)
        self.assertAlmostEqual(iso["upload_only_2mib_ms"]["median"], 6.441, places=2)
        s = ov["single_6mib"]
        self.assertEqual(len(s["serial"]), 8)
        self.assertEqual(len(s["overlap"]), 8)
        self.assertAlmostEqual(s["serial_total_ms"]["median"], 20.587, places=2)
        self.assertAlmostEqual(s["overlap_total_ms"]["median"], 20.098, places=2)
        self.assertAlmostEqual(s["paired_saving_ms"]["median"], 0.728, places=2)
        self.assertAlmostEqual(s["saving_pct_of_serial"], 3.54, places=1)
        self.assertGreater(s["overlap"][0]["card_elapsed_us"], 10000.0)
        c = ov["chunked_3x2mib"]
        self.assertEqual(len(c["serial"]), 6)
        self.assertEqual(len(c["overlap"]), 6)
        self.assertAlmostEqual(c["serial_total_ms"]["median"], 23.694, places=2)
        self.assertAlmostEqual(c["overlap_total_ms"]["median"], 22.154, places=2)
        self.assertAlmostEqual(c["paired_saving_ms"]["median"], 1.562, places=2)
        self.assertAlmostEqual(c["saving_pct_of_serial"], 6.59, places=1)
        self.assertTrue(all(x > 0 for x in c["paired_saving_ms"]["samples"]))
        for label in ("compute_verify", "final"):
            outs = ov["final_compute_outputs"] if label == "final" else ov["compute_verify"]["outputs"]
            for key in ("S", "Z", "F"):
                self.assertTrue(outs[key]["budget_ok_0p01_0p01"], (label, key))
                self.assertTrue(outs[key]["finite"], (label, key))
                self.assertLess(outs[key]["max_tolerance_ratio"], 0.05, (label, key))
        for key in ("S", "Z", "F"):
            self.assertEqual(ov["compute_verify"]["outputs"][key]["raw_sha256"],
                             ov["final_compute_outputs"][key]["raw_sha256"], key)
        tr = ov["target_readback"]
        self.assertTrue(tr["ok"])
        self.assertEqual(tr["bytes"], 6291456)
        self.assertEqual(tr["sha256"], tr["expected_sha256"])
        self.assertEqual(tr["sha256"],
                         "2e1072493fb0e9329fdcc9e0cec3d39f9e854fc80f184f5b70e6b48944d919bd")

    def test_failed_attempts_preserved(self):
        for name, rec, exc in (
            ("dependency_capacity_failed_router_ratio_key", self.fail_key, "max_tolerance_ratio"),
            ("dependency_capacity_failed_verification_flag", self.fail_flag, None),
        ):
            self.assertFalse(rec["ok"], name)
            self.assertEqual(rec["failure_class"], "exception" if exc else "verification", name)
            if exc:
                self.assertIn(exc, rec["exception"]["message"])
            self.assertTrue(rec["leak_ok"], name)
            self.assertTrue(rec["err_event_zero"], name)
            self.assertLess(rec["health_timing"]["ratio_post_over_pre"], 2.0, name)
            self.assertIn(name, self.summary["failure_history"])

    def test_report_manifest_and_docs(self):
        rebuilt = RPT.build(ARCH)
        self.assertTrue(rebuilt["interlayer_dependency"]["ok"])
        self.assertTrue(rebuilt["three_layer_capacity_placeholders"]["ok"])
        self.assertTrue(rebuilt["upload_compute_overlap"]["ok"])
        self.assertEqual(rebuilt["interlayer_dependency"]["windows"]["8"]["layer0_request"]["Y_sha256"],
                         self.dep["interlayer_dependency"]["windows"]["8"]["layer0_request"]["Y_sha256"])
        self.assertEqual(rebuilt["three_layer_capacity_placeholders"]["planned_total_bytes"], 1627852544)
        self.assertEqual(rebuilt["upload_compute_overlap"]["single_6mib"]["saving_pct_of_serial"],
                         self.ov["single_6mib"]["saving_pct_of_serial"])
        for name in ("README.md", "DECISION.md", "analysis/multilayer_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreater(man["file_count"], 380)
        for rel in ("README.md", "DECISION.md", "analysis/multilayer_summary.json",
                    "runs/dependency_capacity/result.json", "runs/upload_compute_overlap/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)


if __name__ == "__main__":
    unittest.main()
