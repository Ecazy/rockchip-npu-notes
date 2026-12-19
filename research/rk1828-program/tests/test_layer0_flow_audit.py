import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_layer0_flow_audit as auditor

ARCHIVE = ROOT / "results/2026-12-08-layer0-output-forward"


@unittest.skipUnless((ARCHIVE / "benchmark/timing.json").exists(), "local completed flow experiment unavailable")
class FlowAuditTests(unittest.TestCase):
    def test_complete_raw_evidence_recomputes(self):
        result = auditor.audit(ARCHIVE)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["candidate_numeric_calls"], 10)
        self.assertEqual(result["benchmark_invocations"], 24)
        self.assertEqual(result["health_logs"], 70)
        self.assertEqual(result["program"]["cpu_stores_to_numeric_output"], 0)

    def test_short_output_is_rejected_without_trusting_recorded_pass(self):
        load = np.load
        target = ARCHIVE / "acceptance/original/ours/device-out.npy"

        def shortened(path, *args, **kwargs):
            array = load(path, *args, **kwargs)
            return array[:, :-1, :] if Path(path) == target else array

        with mock.patch.object(auditor.np, "load", side_effect=shortened):
            with self.assertRaisesRegex(ValueError, "full numerical"):
                auditor.audit(ARCHIVE)

    def test_modified_raw_log_is_rejected(self):
        hash_file = auditor.onboard.sha256_file
        target = ARCHIVE / "benchmark/pair00-candidate/device.log"

        def changed(path):
            return "changed" if Path(path) == target else hash_file(path)

        with mock.patch.object(auditor.onboard, "sha256_file", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "benchmark invocation binding"):
                auditor.audit(ARCHIVE)

    def test_schedule_change_is_rejected(self):
        read_text = Path.read_text
        target = ARCHIVE / "plan.json"

        def changed(path, *args, **kwargs):
            text = read_text(path, *args, **kwargs)
            if path == target:
                record = json.loads(text)
                record["trace"][2341]["src"]["addend"] = 4
                return json.dumps(record)
            return text

        with mock.patch.object(Path, "read_text", changed):
            with self.assertRaisesRegex(ValueError, "single certified flow decision"):
                auditor.audit(ARCHIVE)


if __name__ == "__main__":
    unittest.main()
