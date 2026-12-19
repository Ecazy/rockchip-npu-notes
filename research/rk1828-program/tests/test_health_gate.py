#!/usr/bin/env python3
"""Regression: the vendor baseline gate must require BOTH a zero exit code and the checksum.

Reviewer R13 P2: a process that prints the correct checksum and then exits non-zero was
being accepted, which let the caller start another device call on an unhealthy device.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_onboard as ob   # noqa: E402


class HealthGateTests(unittest.TestCase):
    def test_correct_checksum_and_zero_exit_passes(self):
        self.assertTrue(ob.health_ok(0, [ob.HEALTH_ORACLE]))

    def test_correct_checksum_with_failure_exit_is_rejected(self):
        self.assertFalse(ob.health_ok(7, [ob.HEALTH_ORACLE]),
                         "a failing process must not be treated as healthy")

    def test_wrong_checksum_is_rejected(self):
        self.assertFalse(ob.health_ok(0, ["0xdeadbeef"]))

    def test_missing_checksum_is_rejected(self):
        self.assertFalse(ob.health_ok(0, []))

    def test_negative_returncode_is_rejected(self):
        self.assertFalse(ob.health_ok(-9, [ob.HEALTH_ORACLE]), "killed processes are not ok")


if __name__ == "__main__":
    unittest.main()
