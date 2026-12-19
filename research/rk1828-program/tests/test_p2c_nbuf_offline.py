"""P2-C3 offline NBUF acceptance models / RoPE layout tests (no device access)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_offline as off  # noqa: E402
import rk1828_nbuf_contract as C  # noqa: E402
from rk1828_nbuf_contract import KickSpec, OFFLINE_P2C_POLICY, Operand, Port, check_kick  # noqa: E402
from rk1828_nbuf_offline import OfflineNbufSimulator, OfflineSimError  # noqa: E402
from rk1828_storage_planner import Domain  # noqa: E402


class OfflineCapabilityTests(unittest.TestCase):
    def test_capability_report_distinguishes_evidence_levels(self):
        rep = off.capability_report()
        self.assertIn("Offline models only", rep["warning"])
        self.assertIn("hardware", rep["warning"].lower())
        self.assertEqual(rep["N0"]["status"], "verified_device_existing")
        self.assertTrue(rep["N0"]["hardware_verified"])
        self.assertEqual(rep["N1"]["status"], "vendor_static")
        self.assertFalse(rep["N1"]["hardware_verified"])
        self.assertTrue(rep["N1"]["requires_hardware_validation"])
        self.assertEqual(rep["N2"]["status"], "vendor_static")
        self.assertFalse(rep["N2"]["hardware_verified"])
        self.assertEqual(rep["N3"]["status"], "provisional_assumed")
        self.assertFalse(rep["N3"]["hardware_verified"])
        self.assertTrue(rep["N3"]["requires_hardware_validation"])
        self.assertEqual(rep["N4"]["status"], "rejected_by_contract")
        self.assertFalse(rep["N4"]["modeled"])
        self.assertEqual(rep["N5"]["status"], "unsupported")
        self.assertEqual(rep["N6"]["status"], "unsupported")

    def test_n0_n1_n2_n3_models_and_assumption_tags(self):
        n0 = off.case_n0_dram_copy()
        self.assertTrue(n0["model_pass"])
        self.assertFalse(n0["this_run_is_hardware_proof"])
        n1 = off.case_n1_wr_dpu_nbuf()
        self.assertTrue(n1["model_pass"])
        self.assertEqual(n1["evidence_level"], "vendor_static")
        self.assertFalse(n1["hardware_verified"])
        self.assertTrue(n1["requires_hardware_validation"])
        n2 = off.case_n2_lsu_nbuf()
        self.assertTrue(n2["model_pass"])
        self.assertEqual(n2["evidence_level"], "vendor_static")
        self.assertFalse(n2["hardware_verified"])
        n3 = off.case_n3_rd_dpu_nbuf()
        self.assertTrue(n3["model_pass"])
        self.assertEqual(n3["evidence_level"], "provisional_assumed")
        self.assertFalse(n3["hardware_verified"])
        self.assertTrue(n3["requires_hardware_validation"])
        self.assertTrue(any("N3" in a for a in n3["assumptions"]))

    def test_n4_rejected_and_n5_n6_unsupported_are_guard_results_not_capability_passes(self):
        n4 = off.case_n4_mixed_rejected()
        self.assertEqual(n4["capability_status"], "rejected_by_default")
        self.assertTrue(n4["contract_guard_pass"])
        self.assertFalse(n4["modeled"])
        self.assertFalse(n4["hardware_verified"])
        self.assertNotIn("model_pass", n4)
        n56 = off.case_n5_n6_unsupported()
        self.assertEqual(n56["capability_status"], "unsupported")
        self.assertTrue(n56["contract_guard_pass"])
        self.assertFalse(n56["modeled"])
        self.assertNotIn("model_pass", n56)

    def test_rope_105k_layout_and_numeric_reference(self):
        r = off.case_rope_105k_reference()
        self.assertTrue(r["model_pass"])
        self.assertFalse(r["hardware_verified"])
        self.assertFalse(r["this_run_is_hardware_proof"])
        self.assertTrue(r["requires_hardware_validation"])
        self.assertEqual(r["layout"]["nbuf_data_bytes"], 105 * 1024)
        self.assertEqual(r["layout"]["nbuf_data_KiB"], 105.0)
        self.assertLessEqual(r["layout"]["nbuf_data_bytes"], r["layout"]["nbuf_planner_limit_bytes"])
        self.assertTrue(r["layout_fits_105KiB_planner_cap"])
        self.assertLess(r["numeric"]["max_abs_vs_fp32_reference"], r["numeric"]["tolerance"])
        self.assertTrue(r["numeric"]["finite"])
        self.assertTrue(any("N3" in a for a in r["assumptions"]))
        self.assertTrue(any("N2" in a for a in r["assumptions"]))
        # New NBUF layout must not read/write DRAM in the same DPU multiply kick.
        for ev in r["multiply_decisions"]:
            self.assertEqual(ev["input"], "N3:provisional_assumed")
            self.assertEqual(ev["table"], "N3:provisional_assumed")
            self.assertEqual(ev["output"], "N0:verified_device")
        # Rotation Add remains baseline DRAM path.
        for port, ev in r["rotation_add_decision"].items():
            self.assertEqual(ev, "N0:verified_device")

    def test_simulator_blocks_host_nbuf_and_path_mismatch(self):
        sim = OfflineNbufSimulator()
        sim.allocate("nb", Domain.NBUF, 64, align=64)
        with self.assertRaises(OfflineSimError) as ctx:
            sim.host_write("nb", b"\x00" * 64)
        self.assertEqual(ctx.exception.code, "HOST_CANNOT_WRITE_NBUF")
        with self.assertRaises(OfflineSimError) as ctx2:
            sim.lsu_read("nb", 0, 64)
        self.assertEqual(ctx2.exception.code, "PATH_DOMAIN_MISMATCH")

    def test_run_all_cases_contains_all_targets(self):
        allr = off.run_all_cases()
        for key in ("N0", "N1", "N2", "N3", "N4", "N5_N6", "RoPE"):
            self.assertIn(key, allr["cases"])
        self.assertIn("not hardware proof", allr["simulation_warning"].lower())


if __name__ == "__main__":
    unittest.main()
