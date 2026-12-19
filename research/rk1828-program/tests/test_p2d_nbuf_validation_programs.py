"""P2-D1 offline generator tests for N0..N3 minimal NBUF validation RV32 programs."""
import hashlib
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_validation_programs as P  # noqa: E402
from rk1828_nbuf_validation_diagnostics import CASE_FLAGS, CASE_IDS  # noqa: E402


class ValidationProgramGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.progs = P.generate_all()

    def test_all_cases_generated_separately_and_deterministically(self):
        self.assertEqual(set(self.progs), {"N0", "N1", "N2", "N3"})
        again = P.generate_all()
        hashes = set()
        for case, prog in self.progs.items():
            self.assertEqual(prog.metadata["case"], case)
            self.assertEqual(prog.metadata["case_id"], CASE_IDS[case])
            self.assertFalse(prog.metadata["hardware_verified"])
            self.assertEqual(prog.metadata["submission_path"], "independent_offline_only")
            self.assertFalse(prog.metadata["official_gate"])
            self.assertEqual(prog.image[:4], b"RV32")
            ver, entry = struct.unpack_from("<II", prog.image, 4)
            self.assertEqual((ver, entry), (1, 0x100))
            self.assertEqual(len(prog.code) % 4, 0)
            self.assertEqual(prog.image[entry:entry + len(prog.code)], prog.code)
            self.assertEqual(prog.code_sha256, again[case].code_sha256)
            self.assertEqual(prog.image_sha256, again[case].image_sha256)
            hashes.add(prog.code_sha256)
        self.assertEqual(len(hashes), 4, "each case must have a distinct machine-code image")

    def test_case_evidence_flags_and_prerequisites(self):
        self.assertEqual(self.progs["N0"].metadata["evidence_level"], "verified_device_existing")
        self.assertEqual(self.progs["N1"].metadata["evidence_level"], "vendor_static")
        self.assertEqual(self.progs["N2"].metadata["evidence_level"], "vendor_static")
        self.assertEqual(self.progs["N3"].metadata["evidence_level"], "provisional_assumed")
        self.assertFalse(self.progs["N0"].metadata["assumes_unverified_capability"])
        self.assertTrue(self.progs["N3"].metadata["assumes_unverified_capability"])
        self.assertEqual(self.progs["N0"].metadata["prerequisites"], [])
        self.assertEqual(self.progs["N1"].metadata["prerequisites"], ["N2"])
        self.assertEqual(self.progs["N2"].metadata["prerequisites"], [])
        self.assertEqual(self.progs["N3"].metadata["prerequisites"], ["N2"])
        self.assertTrue(self.progs["N3"].metadata["requires_hardware_validation"])
        self.assertEqual(self.progs["N1"].metadata["flags"], CASE_FLAGS["N1"])
        self.assertEqual(self.progs["N0"].metadata["flags"], CASE_FLAGS["N0"])

    def test_generated_code_uses_allowed_register_names_and_cleanup(self):
        # Assembly is saved for disassembly audit; basic structural checks here.
        for case, prog in self.progs.items():
            text = prog.assembly
            self.assertIn("cleanup_safe_completed:", text)
            self.assertIn("cleanup_timeout_unknown:", text)
            self.assertIn("cleanup_prestart:", text)
            self.assertIn("cleanup_readiness_timeout_unknown:", text)
            self.assertIn("fatal_no_diag:", text)
            self.assertIn("readiness_loop:", text)
            if case in ("N0", "N1", "N3"):
                self.assertIn("post_poll_loop:", text)
            self.assertIn("fence iorw, iorw", text)
            # R3: pre-readiness address-safety failure must not touch DDMA or write result.
            fatal_block = text.split("fatal_no_diag:", 1)[1].split("abnormal:", 1)[0]
            self.assertNotIn("sw ", fatal_block)
            self.assertNotIn("FFF024", fatal_block.upper())
            self.assertIn("j finish_signal_spin", fatal_block)
            self.assertEqual(prog.metadata["protocol_revision"], "P2-D-R3")
            self.assertEqual(prog.metadata["diagnostic_version"], 2)
            # Header arg contract: program reads +0x10 from header.
            self.assertIn("lw a1, 16(a0)", text)
            for forbidden in (" sp,", " gp,", " tp,", " s0,", " s1,", " s2,", " s11,"):
                self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main()
