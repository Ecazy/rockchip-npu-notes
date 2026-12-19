#!/usr/bin/env python3
"""Regression for the self-written-model run gate (reviewer R31 P2-1/P2-2).

Two failure modes were reproduced by the reviewer with in-memory simulation:
  * a device call whose aftermath raised (missing rknn -> sha() raised) skipped the
    post-run health check, because it sat after the output copy/hashing;
  * success was decided by the completion text alone, so exit code 7 with no output
    still returned 0, and a stale out-<tag>.npy could be reported as this run's output.

The gate now: validates inputs and hashes BEFORE any device call, clears stale outputs,
runs the health check in a `finally`, and requires exit 0 + completion + checksum + a
fresh output.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_onboard as ob          # noqa: E402
import rk1828_run_ours as ro         # noqa: E402


class RunOursGateTests(unittest.TestCase):
    def _args(self, d, missing=False):
        rknn = os.path.join(d, "m.rknn")
        w = os.path.join(d, "m.weight")
        i = os.path.join(d, "i.npy")
        if not missing:
            for p in (rknn, w, i):
                open(p, "wb").write(b"x")
        return ["--rknn", rknn, "--weight", w, "--input", i, "--out-dir", d, "--tag", "t"]

    def test_missing_input_file_is_rejected_before_any_device_call(self):
        with tempfile.TemporaryDirectory() as d:
            argv = self._args(d, missing=True)
            with mock.patch.object(ro, "subprocess") as sp, \
                 mock.patch.object(ob, "health_check") as hc:
                with mock.patch.object(sys, "argv", ["x"] + argv):
                    with self.assertRaises(SystemExit):
                        ro.main()
                sp.call.assert_not_called()
                hc.assert_not_called()

    def test_health_check_runs_after_even_when_the_call_raises(self):
        with tempfile.TemporaryDirectory() as d:
            argv = self._args(d)
            calls = []

            def fake_health(_dir, tag, timeout=90):
                calls.append(tag)
                return {"tag": tag, "ok": True}

            def boom(*_a, **_k):
                raise RuntimeError("device call exploded")

            with mock.patch.object(ro.subprocess, "call", boom), \
                 mock.patch.object(ob, "health_check", fake_health), \
                 mock.patch.object(sys, "argv", ["x"] + argv):
                with self.assertRaises(RuntimeError):
                    ro.main()
            self.assertIn("before-t", calls)
            self.assertIn("after-t", calls, "post-run baseline must run in the finally path")

    def test_nonzero_exit_with_no_output_is_a_failure(self):
        with tempfile.TemporaryDirectory() as d:
            argv = self._args(d)
            log = os.path.join(d, "ours-t.log")

            def fake_call(cmd, **kw):
                open(log, "w").write("All 1 loops completed successfully\n"
                                     "baseline checksum: 0xdead\n")
                return 7

            with mock.patch.object(ro.subprocess, "call", fake_call), \
                 mock.patch.object(ob, "health_check", lambda *_a, **_k: {"ok": True}), \
                 mock.patch.object(sys, "argv", ["x"] + argv):
                self.assertEqual(ro.main(), 1, "exit code 7 must not be a success")

    def test_stale_output_is_not_reported(self):
        with tempfile.TemporaryDirectory() as d:
            argv = self._args(d)
            stale = os.path.join(d, "out-t.npy")
            open(stale, "wb").write(b"stale")
            log = os.path.join(d, "ours-t.log")

            def fake_call(cmd, **kw):
                open(log, "w").write("All 1 loops completed successfully\n"
                                     "baseline checksum: 0xabc\n")
                return 0

            with mock.patch.object(ro.subprocess, "call", fake_call), \
                 mock.patch.object(ob, "health_check", lambda *_a, **_k: {"ok": True}), \
                 mock.patch.object(sys, "argv", ["x"] + argv):
                self.assertEqual(ro.main(), 1, "no fresh output => not a success")
            self.assertFalse(os.path.exists(stale), "stale output must be cleared first")


if __name__ == "__main__":
    unittest.main()
