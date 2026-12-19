"""P2-F decoupled-shadow variant tests (offline only)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_host_validation as H  # noqa: E402
import rk1828_nbuf_validation_audit as A  # noqa: E402
import rk1828_nbuf_validation_diagnostics as D  # noqa: E402
import rk1828_nbuf_validation_programs as P  # noqa: E402


class P2FShadowVariantTests(unittest.TestCase):
    def test_variant_programs_keep_r3_unchanged_and_audit_passes(self):
        r3 = P.generate_all()
        # R3 hashes remain the published offline closure values.
        self.assertEqual(r3["N0"].metadata["code_bytes"], 2588)
        self.assertEqual(r3["N1"].metadata["code_bytes"], 3116)
        self.assertEqual(r3["N2"].metadata["code_bytes"], 2148)
        self.assertEqual(r3["N3"].metadata["code_bytes"], 3104)
        variants = P.generate_all_shadow_variants()
        self.assertEqual(set(variants), {"N1-D", "N2-D", "N3-D"})
        for case, prog in variants.items():
            self.assertEqual(prog.metadata["protocol_revision"], "P2-F")
            self.assertTrue(prog.metadata["shadow_variant"])
            self.assertEqual(prog.metadata["shadow_mode"], "independent_dram")
            self.assertEqual(prog.metadata["same_offset_alias_isolation"], "unverified")
            self.assertEqual(prog.metadata["flags"] & D.SHADOW_VARIANT_FLAGS,
                             D.SHADOW_VARIANT_FLAGS)
            self.assertFalse(prog.metadata["hardware_verified"])
            rec = A.audit_case(prog)
            self.assertTrue(rec["offline_audit_ok"], (case, rec["static_audit"]["errors"]))
            self.assertEqual(rec["same_offset_alias_isolation"], "unverified")
            normal = rec["scenario_audits"]["normal"]
            self.assertTrue(normal["audit_ok"], (case, normal["external_checks"]))
            self.assertTrue(normal["diagnostic_verdict"]["passed"])
            self.assertIn("ALIAS_UNVERIFIED", normal["diagnostic_verdict"]["code"])
            parsed = D.parse_diagnostic(bytes.fromhex(normal["diagnostic_bytes_hex"]))
            self.assertEqual(parsed["test_offset"], 0x10000)
            # Shadow is decoupled at a distinct DRAM local address.
            self.assertNotEqual(parsed["test_offset"], 0x28000)
            # R3 evaluator must reject variant flags unless shadow_variant=True.
            base_case = prog.metadata["base_case"]
            raw = bytes.fromhex(normal["diagnostic_bytes_hex"])
            self.assertFalse(D.evaluate_diagnostic(raw, case=base_case).passed)
            self.assertTrue(D.evaluate_diagnostic(raw, case=base_case, shadow_variant=True).passed)

    def test_variant_offline_host_entry_keeps_unverified_boundary(self):
        with tempfile.TemporaryDirectory(prefix="p2f_host_") as td:
            for case in ("N2-D", "N1-D", "N3-D"):
                dev = H.OfflineValidationDevice()
                out = Path(td) / case
                res = H.run_validation(
                    dev, case=case, seed=0x12345678, test_size=256,
                    poll_limit=H.DEFAULT_POLL_LIMIT, out_dir=out,
                )
                self.assertTrue(res["ok"], (case, res["reason"]))
                self.assertEqual(res["base_case"], case[:2])
                self.assertEqual(res["shadow_mode"], "independent_dram")
                self.assertEqual(res["same_offset_alias_isolation"], "unverified")
                self.assertFalse(res["hardware_verified"])
                self.assertEqual(res["resource_state"], "released")
                req = res["request"]
                self.assertEqual(req["test_offset"], 0x10000)
                self.assertNotEqual(req["addresses"]["shadow_local"], req["test_offset"])
                self.assertEqual(req["same_offset_alias_isolation"], "unverified")
                doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(doc["same_offset_alias_isolation"], "unverified")

    def test_variant_manifest_boundary_tamper_rejected(self):
        with tempfile.TemporaryDirectory(prefix="p2f_tamper_") as td:
            import shutil
            root = Path(td) / "p2f"
            shutil.copytree(H.DEFAULT_P2F_ARCHIVE, root)
            man_p = root / "manifest.json"
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["same_offset_alias_isolation"] = "pass"
            man_p.write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaises(H.HostValidationPrepError) as ctx:
                H.load_r3_program("N2-D", root)
            self.assertEqual(ctx.exception.code, "VARIANT_BOUNDARY_MISSING")


if __name__ == "__main__":
    unittest.main()
