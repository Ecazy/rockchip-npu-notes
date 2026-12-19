from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
import rk1828_layer0_audit as auditor

ARCHIVE = BASE / "results/2026-12-08-layer0-shared-output"


@unittest.skipUnless((ARCHIVE / "acceptance-repeat-summary.json").exists(),
                     "local complete Layer 0 archive unavailable")
class Layer0ArchiveAuditTests(unittest.TestCase):
    def test_all_five_complete_cases_and_repeats_recompute(self):
        result = auditor.audit(ARCHIVE)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(len(result["cases"]), 5)
        self.assertEqual(result["numeric_calls"], 10)

    def test_shortened_output_is_rejected_even_with_valid_record(self):
        original_load = np.load
        target = ARCHIVE / "run0/device-out.npy"

        def shortened(path, *arguments, **keywords):
            value = original_load(path, *arguments, **keywords)
            return value[:, :-1, :] if Path(path) == target else value

        with mock.patch.object(auditor.np, "load", side_effect=shortened):
            with self.assertRaisesRegex(ValueError, "full numerical acceptance failed"):
                auditor.audit(ARCHIVE)

    def test_changed_output_hash_is_rejected(self):
        original_hash = auditor.onboard.sha256_file
        target = ARCHIVE / "run0/device-out.npy"

        def changed(path):
            return "changed" if Path(path) == target else original_hash(path)

        with mock.patch.object(auditor.onboard, "sha256_file", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "device attempt binding failed"):
                auditor.audit(ARCHIVE)


if __name__ == "__main__":
    unittest.main()
