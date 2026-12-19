"""Offline guards for tools/rk1828_io_contract.py (CLAIMS C-1610..C-1615).

The tool needs the toolkit FlatBuffer bindings, which live in a separate venv on this
machine; the tests skip when that interpreter is absent so the repo suite stays green.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools/rk1828_io_contract.py")
TOOLKIT_PY = os.environ.get("RKNN_TOOLKIT_PY", sys.executable)
VENDOR = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")


@unittest.skipUnless(os.path.exists(TOOLKIT_PY) and os.path.exists(VENDOR),
                     "toolkit venv or reference container not present")
class Contract(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([TOOLKIT_PY, TOOL, "--model", VENDOR] + list(args),
                              capture_output=True, text=True)

    def test_show_lists_tensors_and_io_lists(self):
        r = self._run("--show")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("plan_size=", r.stdout)
        self.assertIn("io field 1:", r.stdout)
        self.assertIn("io field 2:", r.stdout)

    def test_plan_size_edit_touches_four_bytes(self):
        d = tempfile.mkdtemp()
        out = os.path.join(d, "edited.rknn")
        show = self._run("--show").stdout
        name = show.split()[0]
        r = self._run("--out", out, "--plan-size", "%s=0x2000" % name)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        a = open(VENDOR, "rb").read()
        b = open(out, "rb").read()
        self.assertEqual(len(a), len(b))
        diff = sum(1 for x, y in zip(a, b) if x != y)
        self.assertTrue(1 <= diff <= 4, "a scalar edit changes at most one 32-bit field")
        shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
