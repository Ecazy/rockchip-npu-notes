#!/usr/bin/env python3
"""Judge the recorded device experiments instead of trusting their labels.

`tools/rk1828_experiment_audit.py` decodes, from every `patched.rknn` actually used, the
value the `lui/addi` pair leaves in `a4` (the value written to `PC+0x40`).  This test
pins the *outcome* of that audit as a judgment:

  * every usable run must satisfy  oracle ⟺ (value & 0x300) == 0x300  -- the field
    conclusion the report now makes, checked against the real bytes rather than labels;
  * the set of label/value mismatches must stay the known historical one (the first round
    wrote four runs under wrong labels); a new mismatch means a new mislabelled sample;
  * the `ret` self-loop record must really differ from the vendor `ret`.

Pinning the mismatch list is deliberate: it keeps the bad samples in the record (they are
evidence of what *not* to quote) while failing loudly if anyone adds another one.

Run: python3 -m unittest discover -s research/rk1828-program/tests -p 'test_*.py'
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import rk1828_experiment_audit as audit  # noqa: E402

RESULTS = os.path.normpath(os.path.join(HERE, "..", "results", "2026-11-24-pc40-device"))
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "rk182x-re", "refs", "models",
                                      "mobilenet_v2_v120.rknn"))
ORACLE = "0x15ad8318e64ce586"
REQUIRED_MASK = 0x300          # bits 8 and 9

# Labels whose bytes do not say what the label says (first round, hand-written encodings)
# or that never produced a usable record.  Kept, never re-labelled.
KNOWN_BAD_LABELS = {
    "02-pc40-0fff": "wrote 0x000fffff (lui imm off by one literal)",
    "07-pc40-0xff": "wrote 0x7 (wrong addi immediate)",
    "06-pc40-bit11": "label says bit11 (0x800) but the bytes write 0x8",
    "25-pc40-ffffffff": "wrote 0xffffefff and the run was interrupted (no record)",
    "33-pc40-ffffffff": "wrote 0xffffefff",
    "08-pc40-0xf00": "patched bytes are not a lui/addi pair",
    "09-pc40-0xc00": "patched bytes are not a lui/addi pair",
    "10-pc40-0xa00": "patched bytes are not a lui/addi pair",
    "11-pc40-0x900": "patched bytes are not a lui/addi pair",
}


class ExperimentAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(RESULTS):
            raise unittest.SkipTest("no recorded experiment directory")
        cls.doc = audit.audit(RESULTS, MODEL)
        cls.usable = [r for r in cls.doc["rows"] if r["checksum"]]
        cls.decoded = [r for r in cls.usable if r["pc40_value"] is not None]

    def test_oracle_iff_required_mask(self):
        """The whole field claim, checked against decoded bytes."""
        for r in self.decoded:
            got_oracle = r["checksum"].lower() == ORACLE
            has_mask = (r["pc40_value"] & REQUIRED_MASK) == REQUIRED_MASK
            self.assertEqual(got_oracle, has_mask,
                             "%s: value 0x%x, checksum %s" %
                             (r["label"], r["pc40_value"], r["checksum"]))

    def test_both_required_bits_are_needed_together(self):
        """0x100 and 0x200 alone fail; 0x300 succeeds (bits 8,9 jointly necessary)."""
        by_value = {}
        for r in self.decoded:
            by_value.setdefault(r["pc40_value"], r["checksum"])
        self.assertEqual(by_value[0x100], "0xc8a6259ce7a13383")
        self.assertEqual(by_value[0x200], "0xc8a6259ce7a13383")
        self.assertEqual(by_value[0x300], ORACLE)

    def test_no_new_mislabelled_sample(self):
        bad = {r["label"] for r in self.doc["rows"]
               if r["value_matches_label"] is False
               or (r["pc40_value"] is None and r["has_patched_image"])}
        self.assertEqual(bad, set(KNOWN_BAD_LABELS),
                         "a new experiment's label does not match its bytes")

    def test_self_loop_record_is_the_ack_fail_control(self):
        row = next(r for r in self.doc["rows"] if r["label"] == "40-no-return-selfloop")
        self.assertTrue(row["ret_is_selfloop"])
        self.assertIsNone(row["checksum"])          # no output: the program never returned
        self.assertTrue(row["health_ok"])           # this run left the device healthy
        self.assertIn("ACK_FAIL", open(os.path.join(RESULTS, row["label"], "run.log")).read())

    def test_counts_separate_output_from_decodability(self):
        """`with_checksum` != `decodable`: the void 08-11 group has checksums but no value."""
        self.assertEqual(self.doc["n_with_checksum"], 26)
        self.assertEqual(self.doc["n_decodable_pc40_samples"], 22)
        self.assertEqual(self.doc["n_no_output"], 3)

    def test_timeout_is_not_merged_with_wrong_output(self):
        by_label = {r["label"]: r for r in self.doc["rows"]}
        self.assertEqual(by_label["24-pc40-0x10000"]["outcome"], "no_output_timeout")
        self.assertIsNone(by_label["24-pc40-0x10000"]["checksum"])
        self.assertEqual(by_label["23-pc40-0x2000"]["outcome"], "wrong_checksum")
        self.assertFalse(by_label["23-pc40-0x2000"]["health_ok"])

    def test_no_field_claims_to_be_a_value(self):
        for r in self.doc["rows"]:
            self.assertNotIn("intended_value", r)
            if "patched_sha256_prefix" in r and r["patched_sha256_prefix"]:
                self.assertRegex(r["patched_sha256_prefix"], r"^[0-9a-f]{8}$")

    def test_audit_decoder_rejects_non_lui_addi(self):
        val, why = audit.decode_lui_addi(bytes.fromhex("80000f00"), bytes.fromhex("1307f7ff"))
        self.assertIsNone(val)
        self.assertIn("not lui", why)


if __name__ == "__main__":
    unittest.main()
