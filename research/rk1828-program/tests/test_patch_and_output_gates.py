#!/usr/bin/env python3
"""Regression tests for the two gates that caught real bugs (offline, no device).

1. `rk1828_patch_check` must reject an address patch whose *bytes* do not write the
   declared register.  History: `0x37020000` was used as "lui t0, 0" but is `lui tp, 0`,
   which made the pointer under test unresolved and produced a fake "collision changed the
   output" observation.
2. `rk1828_devrun.accept_output` must refuse a stale `rt_output0.npy` left by a previous
   run, and must refuse output from a run that never logged a checksum.
"""

import json
import os
import subprocess
import sys
import time
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
TOOLS = os.path.normpath(os.path.join(HERE, "..", "tools"))
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "rk182x-re", "refs", "models",
                                      "mobilenet_v2_v120.rknn"))

import rk1828_devrun as devrun  # noqa: E402


class PatchCheckTests(unittest.TestCase):
    def run_check(self, patch, expect):
        return subprocess.run(
            [sys.executable, os.path.join(TOOLS, "rk1828_patch_check.py"),
             "--model", MODEL, "--patch", json.dumps(patch), "--expect", json.dumps(expect)],
            capture_output=True, text=True)

    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_wrong_register_encoding_is_rejected(self):
        r = self.run_check(
            {"offset": 48344, "expect": "b7a20b00", "new": "37020000",
             "mnemonic": "lui", "rd": "t0"},
            [{"pc": 48356, "name": "DPU+0x30", "old": "*0x2cfe0+0xb9800",
              "new": "*0x2cfe0+0x800"}])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("write x4", r.stdout)

    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_correct_encoding_passes_with_full_mapping(self):
        r = self.run_check(
            {"offset": 48344, "expect": "b7a20b00", "new": "b7125100",
             "mnemonic": "lui", "rd": "t0"},
            [{"pc": 48356, "name": "DPU+0x30", "old": "*0x2cfe0+0xb9800",
              "new": "*0x2cfe0+0x510800"},
             {"pc": 48828, "name": "CNA+0x6c", "old": "*0x2cfe0+0xb9800",
              "new": "*0x2cfe0+0x510800"}])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_wrong_declared_mapping_is_rejected(self):
        r = self.run_check(
            {"offset": 48344, "expect": "b7a20b00", "new": "b7125100",
             "mnemonic": "lui", "rd": "t0"},
            [{"pc": 48356, "name": "DPU+0x30", "old": "*0x2cfe0+0xb9800",
              "new": "*0x2cfe0+0x510800"}])       # misses the CNA+0x6c change
        self.assertNotEqual(r.returncode, 0)


class VerdictClassificationTests(unittest.TestCase):
    """The *downstream* verdict must not turn a failed run into evidence.

    History: `run_model` was fixed to refuse snapshots from failing runs, but `main`
    still classified "non-zero exit + checksum==oracle + healthy check" as
    "the patched field reaches execution" -- with both checksums identical.
    """

    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_nonzero_exit_patched_run_is_a_failure_not_evidence(self):
        import shutil
        import tempfile
        work = tempfile.mkdtemp()
        stub_dir = tempfile.mkdtemp()
        try:
            model = os.path.join(work, "vendor.rknn")
            shutil.copyfile(MODEL, model)
            for name in ("w.bin", "i.npy"):        # devrun hashes these; content is unused
                with open(os.path.join(work, name), "wb") as f:
                    f.write(b"x")
            stub = os.path.join(stub_dir, "rknn3_model_test")
            with open(stub, "w") as f:
                f.write('#!/bin/sh\n'
                        'case "$1" in\n'
                        '  *patched.rknn) echo "baseline checksum: 0x15ad8318e64ce586";'
                        ' echo x > rt_output0.npy; exit 1 ;;\n'
                        '  *) echo "baseline checksum: 0x15ad8318e64ce586";'
                        ' echo x > rt_output0.npy; exit 0 ;;\n'
                        'esac\n')
            os.chmod(stub, 0o755)
            out = os.path.join(work, "exp")
            env = dict(os.environ)
            env["PATH"] = stub_dir + os.pathsep + env.get("PATH", "")
            r = subprocess.run(
                [sys.executable, os.path.join(TOOLS, "rk1828_devrun.py"),
                 "--model", model,
                 "--weight", os.path.join(work, "w.bin"),
                 "--input", os.path.join(work, "i.npy"),
                 "--label", "stub", "--patch",
                 # a *valid* patch on the copied vendor model: 0xdcec lui t4,53 -> 54
                 '{"offset": 56556, "expect": "b75e0300", "new": "b76e0300"}',
                 "--out", out],
                capture_output=True, text=True, env=env, cwd=work)
            rec_path = os.path.join(out, "record.json")
            self.assertTrue(os.path.exists(rec_path), r.stdout + r.stderr)
            rec = json.load(open(rec_path))
            verdict = rec["verdict"]
            # the stub exits 1 while printing the oracle checksum, and the health run passes
            self.assertEqual(rec["run"]["exit_code"], 1)
            self.assertFalse(rec["run"]["matches_oracle"])
            self.assertTrue(rec["health"]["matches_oracle"])
            self.assertNotIn("reaches execution", verdict)
            self.assertNotIn("changed the result", verdict)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(stub_dir, ignore_errors=True)


class OutputFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join("/tmp", "gate_test_out.npy")
        if os.path.exists(self.path):
            os.remove(self.path)

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def test_stale_file_from_previous_run_is_refused(self):
        open(self.path, "wb").write(b"old")
        old = time.time() - 3600
        os.utime(self.path, (old, old))
        self.assertFalse(devrun.accept_output(
            self.path, time.time() - 10, "baseline checksum: 0x1"))

    def test_missing_file_is_refused(self):
        self.assertFalse(devrun.accept_output(self.path, time.time(), "checksum: 0x1"))

    def test_fresh_file_without_checksum_is_refused(self):
        open(self.path, "wb").write(b"new")
        self.assertFalse(devrun.accept_output(self.path, time.time() - 1,
                                              "rknn3_run failed! ret=-1"))

    def test_nonzero_exit_is_refused_even_with_fresh_file_and_checksum(self):
        open(self.path, "wb").write(b"new")
        self.assertFalse(devrun.accept_output(
            self.path, time.time() - 1, "baseline checksum: 0x15ad8318e64ce586",
            status="exited", rc=1))

    def test_timeout_is_refused_even_with_fresh_file_and_checksum(self):
        open(self.path, "wb").write(b"new")
        self.assertFalse(devrun.accept_output(
            self.path, time.time() - 1, "baseline checksum: 0x15ad8318e64ce586",
            status="timeout", rc=-9))

    def test_run_model_rejects_failed_child(self):
        """Drive run_model itself: a child that prints a checksum, writes the npy and
        exits non-zero must not yield an accepted snapshot."""
        import shutil
        import tempfile
        stub_dir = tempfile.mkdtemp()
        try:
            stub = os.path.join(stub_dir, "rknn3_model_test")
            with open(stub, "w") as f:
                f.write("#!/bin/sh\necho 'baseline checksum: 0x15ad8318e64ce586'\n"
                        "echo x > rt_output0.npy\nexit 1\n")
            os.chmod(stub, 0o755)
            cwd = os.getcwd()
            work = tempfile.mkdtemp()
            os.chdir(work)
            os.environ["PATH"] = stub_dir + os.pathsep + os.environ.get("PATH", "")
            try:
                r = devrun.run_model("m", "w", "i", "0x1", os.path.join(work, "run.log"),
                                     10, os.path.join(work, "out.npy"))
            finally:
                os.chdir(cwd)
            self.assertEqual(r["exit_code"], 1)
            self.assertFalse(r["output_fresh"])
            self.assertIsNone(r["out_npy_sha256"])
            # the run printed the oracle checksum but must NOT be reported as a pass
            self.assertTrue(r["oracle_checksum_seen"])
            self.assertFalse(r["matches_oracle"])
        finally:
            shutil.rmtree(stub_dir, ignore_errors=True)

    def test_timeout_run_is_not_a_pass(self):
        import tempfile
        stub_dir = tempfile.mkdtemp()
        try:
            stub = os.path.join(stub_dir, "rknn3_model_test")
            with open(stub, "w") as f:
                f.write("#!/bin/sh\necho 'baseline checksum: 0x15ad8318e64ce586'\n"
                        "echo x > rt_output0.npy\nsleep 30\n")
            os.chmod(stub, 0o755)
            cwd = os.getcwd()
            work = tempfile.mkdtemp()
            os.chdir(work)
            os.environ["PATH"] = stub_dir + os.pathsep + os.environ.get("PATH", "")
            try:
                r = devrun.run_model("m", "w", "i", "0x1", os.path.join(work, "run.log"),
                                     1, os.path.join(work, "out.npy"))
            finally:
                os.chdir(cwd)
            self.assertEqual(r["status"], "timeout")
            self.assertTrue(r["oracle_checksum_seen"])
            self.assertFalse(r["matches_oracle"])
            self.assertFalse(r["output_fresh"])
        finally:
            import shutil
            shutil.rmtree(stub_dir, ignore_errors=True)

    def test_fresh_file_with_checksum_is_accepted(self):
        open(self.path, "wb").write(b"new")
        self.assertTrue(devrun.accept_output(
            self.path, time.time() - 1, "baseline checksum: 0x15ad8318e64ce586"))


if __name__ == "__main__":
    unittest.main()
