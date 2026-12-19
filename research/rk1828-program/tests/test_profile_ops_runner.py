import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "tools" / "rknn3_profile_ops_runner.cpp"
BUILD = ROOT / "tools" / "build_profile_ops_runner.sh"
LIB = Path("/usr/lib/librknn3_api.so")


class ProfileOpsRunnerSourceTest(unittest.TestCase):
    def test_source_calls_profile_ops_and_not_normal_run(self):
        text = SRC.read_text()
        self.assertIn("rknn3_profile_ops", text)
        self.assertNotIn("rknn3_run(ctx", text)
        self.assertIn("layer-by-layer", text)
        self.assertIn("--dry-run", text)

    def test_dry_run_branch_precedes_device_setup(self):
        text = SRC.read_text()
        dry = text.index("if (cfg.dry_run)")
        device = text.index("run_profile(cfg)")
        self.assertLess(dry, device)

    @unittest.skipUnless(shutil.which("g++") and LIB.exists(),
                         "g++ or host RKNN3 library absent")
    def test_offline_build_and_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "runner"
            r = subprocess.run([str(BUILD), str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(out.exists())
            h = subprocess.run([str(out), "--help"], capture_output=True, text=True)
            self.assertEqual(h.returncode, 0, h.stderr)
            self.assertIn("rknn3_profile_ops", h.stdout)
            d = subprocess.run([
                str(out), "--model", "model.rknn", "--weight", "model.weight",
                "--core-mask", "0x3", "--log-level", "2", "--dry-run"
            ], capture_output=True, text=True)
            self.assertEqual(d.returncode, 0, d.stderr)
            self.assertIn('"dry_run": true', d.stdout)
            self.assertIn('"api": "rknn3_profile_ops"', d.stdout)
            bad = subprocess.run([
                str(out), "--model", "model.rknn", "--weight", "model.weight",
                "--core-mask", "0x3", "--shape-id", "1", "--dry-run"
            ], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("only static shape 0", bad.stderr)


if __name__ == "__main__":
    unittest.main()
