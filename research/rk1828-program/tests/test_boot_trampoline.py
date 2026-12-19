"""Offline guard: the 16-byte boot trampoline can be ours (CLAIMS C-1635)."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMIT = os.path.join(ROOT, "tools/rk1828_emit_minconv.py")
VENDOR = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")
PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")


@unittest.skipUnless(os.path.exists(VENDOR) and os.path.exists(PLAN),
                     "layer-0 archive not present")
class BootTrampoline(unittest.TestCase):
    def _build(self, extra):
        d = tempfile.mkdtemp()
        out = os.path.join(d, "m.rknn")
        cmd = [sys.executable, EMIT, "--trace", PLAN, "--model", VENDOR, "--out", out,
               "--vector", "--code-sub", "0xaa40", "--scratch-sub", "0x1ca40",
               "--replace-code-region", "--no-verify"] + extra
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return open(out, "rb").read()

    def test_flag_writes_our_own_boot_bytes(self):
        vendor = open(VENDOR, "rb").read()
        ours = self._build(["--own-boot-trampoline"])
        self.assertNotEqual(vendor[0xb360:0xb370], ours[0xb360:0xb370])
        self.assertEqual(ours[0xb360:0xb370], bytes.fromhex("13000000" * 4))

    def test_default_keeps_the_vendor_bytes(self):
        vendor = open(VENDOR, "rb").read()
        ours = self._build([])
        self.assertEqual(vendor[0xb360:0xb370], ours[0xb360:0xb370])


if __name__ == "__main__":
    unittest.main()
