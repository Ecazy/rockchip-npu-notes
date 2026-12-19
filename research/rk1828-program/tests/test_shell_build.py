"""Offline guard: the container shell is reproducible from parsed values (C-1624/C-1625)."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools/rk1828_shell_build.py")
LAYER = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/model.rknn")


@unittest.skipUnless(os.path.exists(LAYER), "layer-0 container not present")
class ShellBuild(unittest.TestCase):
    def test_shell_round_trips(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "shell.rknn")
            r = subprocess.run([sys.executable, TOOL, "--model", LAYER, "--out", out],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("parsed values round-trip: True", r.stdout)
            self.assertIn("header round-trip: True", r.stdout)


if __name__ == "__main__":
    unittest.main()
