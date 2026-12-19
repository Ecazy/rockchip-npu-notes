"""P2-D3 offline diagnostic format / acceptance criteria tests."""
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_validation_diagnostics as D  # noqa: E402


class DiagnosticFormatTests(unittest.TestCase):
    def test_pattern_and_checksum_are_deterministic_and_shared_contract(self):
        seed = 0x12345678
        size = 256
        blob = D.pattern_bytes(seed, size)
        self.assertEqual(len(blob), size)
        words = list(struct.unpack("<64I", blob))
        self.assertEqual(words[0], seed)
        self.assertEqual(words[1], (seed + D.PATTERN_STEP) & 0xFFFFFFFF)
        self.assertEqual(D.checksum_words(words), D.checksum_words(words))
        self.assertNotEqual(D.checksum_words(words), D.checksum_words(words[::-1]))
        self.assertEqual(
            blob,
            D.pattern_bytes(seed, size),
        )
        shadow = D.repeated_word_bytes(D.SHADOW_SENTINEL, size)
        sw = list(struct.unpack("<64I", shadow))
        self.assertTrue(all(w == D.SHADOW_SENTINEL for w in sw))

    def test_arg_block_layout(self):
        blob = D.pack_arg_block(
            case="N3",
            result_addr=0x0031000,
            test_offset=0x0010000,
            test_size=256,
            src_addr=0x0020000,
            dst_addr=0x0021000,
            seed=123,
            poll_limit=7,
        )
        words = struct.unpack("<16I", blob)
        self.assertEqual(words[D.ARG_OFF_MAGIC // 4], D.ARG_MAGIC)
        self.assertEqual(words[D.ARG_OFF_CASE // 4], D.CASE_IDS["N3"])
        self.assertEqual(words[D.ARG_OFF_RESULT // 4], 0x0031000)
        self.assertEqual(words[D.ARG_OFF_OFFSET // 4], 0x0010000)
        self.assertEqual(words[D.ARG_OFF_SIZE // 4], 256)
        self.assertEqual(words[D.ARG_OFF_POLL_LIMIT // 4], 7)
        self.assertEqual(words[D.ARG_OFF_GUARD // 4], D.GUARD_BYTES)

    def test_short_or_bad_magic_diagnostic_rejected(self):
        v = D.evaluate_diagnostic(b"", case="N0")
        self.assertFalse(v.passed)
        self.assertEqual(v.code, "SHORT_BLOCK")
        self.assertFalse(v.hardware_verified)
        blob = bytearray(D.DIAG_BYTES)
        struct.pack_into("<I", blob, D.D_OFF_MAGIC, D.DIAG_MAGIC)
        struct.pack_into("<I", blob, D.D_OFF_VERSION, D.DIAG_VERSION)
        struct.pack_into("<I", blob, D.D_OFF_CASE, D.CASE_IDS["N0"])
        # Leave cleanup/restore fields invalid -> must be rejected.
        v2 = D.evaluate_diagnostic(bytes(blob), case="N0")
        self.assertFalse(v2.passed)
        self.assertFalse(v2.hardware_verified)
        self.assertIn(v2.code, ("COMMON_CHECK_FAILED", "NORMAL_CHECK_FAILED"))

    def test_artifact_independence_rules(self):
        records = {
            case: {
                "case": case,
                "claims_only_case": case,
                "prerequisites": list(D.ARTIFACT_DEPENDENCIES[case]),
                "hardware_verified": False,
            }
            for case in ("N0", "N1", "N2", "N3")
        }
        ok, errors = D.check_artifact_independence(records)
        self.assertTrue(ok, errors)
        # N2 must not depend on N1 (no mutual proof cycle).
        bad = {k: dict(v) for k, v in records.items()}
        bad["N2"]["prerequisites"] = ["N1"]
        ok2, errors2 = D.check_artifact_independence(bad)
        self.assertFalse(ok2)
        self.assertTrue(any("prerequisites" in e for e in errors2))
        # Offline artifact must never claim hardware verification.
        bad2 = {k: dict(v) for k, v in records.items()}
        bad2["N1"]["hardware_verified"] = True
        ok3, errors3 = D.check_artifact_independence(bad2)
        self.assertFalse(ok3)
        self.assertTrue(any("hardware_verified" in e for e in errors3))
        # N1 claiming N2's capability in one archive is rejected.
        bad3 = {k: dict(v) for k, v in records.items()}
        bad3["N1"]["claims_only_case"] = "N2"
        ok4, errors4 = D.check_artifact_independence(bad3)
        self.assertFalse(ok4)


if __name__ == "__main__":
    unittest.main()
