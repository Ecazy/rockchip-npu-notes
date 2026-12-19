import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_dual_command_provenance as dp

M1 = ROOT / "results" / "2026-11-27-m1-dualcore"
E43 = ROOT / "results" / "2026-11-24-minconv" / "e43-blind20x14"


@unittest.skipUnless(
    (M1 / "m1-dualcore-r3.rknn").exists() and (E43 / "ours-20x14.rknn").exists(),
    "dual-core provenance archives absent")
class DualProvenanceTest(unittest.TestCase):
    def kwargs(self):
        return dict(
            model=str(M1 / "m1-dualcore-r3.rknn"),
            plan=str(E43 / "trace-20x14-predicted.json"),
            emitter_build=str(E43 / "ours-20x14-build.json"),
            source_model=str(E43 / "ours-20x14.rknn"),
            vendor_model=str(E43 / "target/model.rknn"),
            plan_origin="rule_table_predicted_before_target",
        )

    def test_two_segments_exact_reemission_and_no_vendor_copy(self):
        rec = dp.audit(**self.kwargs())
        self.assertEqual(rec["status"], "PASS", rec["problems"])
        self.assertEqual(len(rec["segments"]), 2)
        for seg in rec["segments"]:
            self.assertEqual(seg["exact_reemission"]["status"], "pass")
            self.assertTrue(seg["source_program_match"])
            self.assertFalse(seg["vendor_program_copy"])
            self.assertEqual(seg["probe_free"]["status"], "pass")
            self.assertEqual(seg["cave_free"]["status"], "pass")

    def test_target_vendor_read_is_blocked(self):
        rec = dp.audit(**self.kwargs(), target_vendor_read=True)
        self.assertEqual(rec["status"], "FAIL")
        self.assertTrue(any("target vendor command" in p for p in rec["problems"]))

    def test_direct_vendor_trace_plan_origin_is_blocked(self):
        kwargs = self.kwargs()
        kwargs["plan_origin"] = "vendor_trace_direct"
        rec = dp.audit(**kwargs)
        self.assertEqual(rec["status"], "FAIL")
        self.assertTrue(any("direct vendor trace" in p for p in rec["problems"]))

    def test_audit_json_is_serializable(self):
        rec = dp.audit(**self.kwargs())
        json.dumps(rec)


if __name__ == "__main__":
    unittest.main()
