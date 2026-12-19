#!/usr/bin/env python3
"""Short-circuit regression for the serial calibration driver (reviewer R33 P2-2).

The 2026-11-25 wedge happened because a shell loop issued another device call after the
first one's post-run health check had failed.  The driver must refuse to start input N+1
when input N did not PASS or when either health record is missing/not ok.
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_serial_calib as sc   # noqa: E402


def _rec(verdict="PASS", before=True, after=True):
    return {"verdict": verdict,
            "health_before": {"ok": before}, "health_after": {"ok": after},
            "checksum": "0xabc"}


class SerialShortCircuitTests(unittest.TestCase):
    def test_is_ok_requires_pass_and_both_health_records(self):
        self.assertTrue(sc.is_ok(_rec()))
        self.assertFalse(sc.is_ok(_rec(verdict="FAIL")))
        self.assertFalse(sc.is_ok(_rec(after=False)), "post-run health must gate")
        self.assertFalse(sc.is_ok(_rec(before=False)), "pre-run health must gate")
        self.assertFalse(sc.is_ok({}), "a missing record must never be ok")

    def test_second_input_is_not_run_when_the_first_fails(self):
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return 0

        seq = [(0, _rec(verdict="FAIL"), True), (0, _rec(), True)]
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(sc.subprocess, "run", fake_run), \
             mock.patch.object(sc, "run_one", side_effect=lambda *a, **k: seq.pop(0)), \
             mock.patch.object(sys, "argv",
                               ["x", "--rknn", "m", "--weight", "w",
                                "--inputs", "i1.npy", "i2.npy", "--out-root", d]):
            rc = sc.main()
        self.assertEqual(rc, 3, "a failed first input must stop the sequence")
        self.assertEqual(seq, [(0, _rec(), True)],
                         "the second input must not have been consumed")

    def test_failed_child_with_a_stale_pass_record_stops_the_sequence(self):
        """Real run_one path: child exits 1 but an old PASS record is on disk."""
        calls = []

        class _P:
            returncode = 1

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return _P()

        with tempfile.TemporaryDirectory() as d:
            tag_dir = os.path.join(d, "run0")
            os.makedirs(tag_dir)
            import json as _j
            _j.dump(_rec(), open(os.path.join(tag_dir, "ours-run0.json"), "w"))
            with mock.patch.object(sc.subprocess, "run", fake_run):
                rc, rec, fresh = sc.run_one("m", "w", "i.npy", tag_dir, "run0")
            self.assertEqual(rc, 1)
            self.assertFalse(fresh, "the old record must not count as this run's")
            self.assertEqual(rec, {})

        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(sc, "run_one", side_effect=[(1, {}, False), (0, _rec(), True)]), \
                 mock.patch.object(sys, "argv",
                                   ["x", "--rknn", "m", "--weight", "w",
                                    "--inputs", "i1.npy", "i2.npy", "--out-root", d]):
                self.assertEqual(sc.main(), 3, "child failure must stop the sequence")

    def test_success_exit_but_no_new_record_stops_the_sequence(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(sc, "run_one", side_effect=[(0, {}, False), (0, _rec(), True)]), \
                 mock.patch.object(sys, "argv",
                                   ["x", "--rknn", "m", "--weight", "w",
                                    "--inputs", "i1.npy", "i2.npy", "--out-root", d]):
                self.assertEqual(sc.main(), 3, "a missing fresh record must stop the sequence")

    def test_health_failure_stops_the_sequence(self):
        seq = [(0, _rec(after=False), True)]
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(sc, "run_one", side_effect=lambda *a, **k: seq.pop(0)), \
             mock.patch.object(sys, "argv",
                               ["x", "--rknn", "m", "--weight", "w",
                                "--inputs", "i1.npy", "i2.npy", "--out-root", d]):
            rc = sc.main()
        self.assertEqual(rc, 3, "a failed post-run health check must stop the sequence")


if __name__ == "__main__":
    unittest.main()
