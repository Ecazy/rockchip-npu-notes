"""Offline guards for tools/rk1828_layer0_replay_guard.py.

The guard encodes a measured fact: the official layer-0 container's vendor program reads
image bytes in [0x20b40, 0x2545a), so a replay program placed over that image must keep
those bytes.  The unit checks below exercise the byte arithmetic without a device and skip
when the reference container is absent.
"""
import os
import json
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_layer0_replay_guard as G


class TableBudget(unittest.TestCase):
    def test_table_starts_after_code_base(self):
        self.assertGreater(G.TABLE[0], G.CODE[0])
        self.assertEqual(G.TABLE[0] - G.CODE[0], 90368)

    @unittest.skipUnless(os.path.exists(G.VENDOR), "reference container not present")
    def test_guard_rejects_a_table_damaging_build_and_accepts_an_intact_one(self):
        vendor = open(G.VENDOR, "rb").read()
        lo, hi = G.TABLE
        damaged = bytearray(vendor)
        # zero one vendor-nonzero byte inside the data range: this is the failure mode that
        # invalidated the 2026-12-08 whole-layer builds
        victim = next(i for i in range(lo, hi) if vendor[i])
        damaged[victim] = 0
        good = bytearray(vendor)
        for path, blob, want in (("damaged", damaged, 1), ("intact", good, 0)):
            p = "/tmp/rk1828-l0guard-unit-%s.rknn" % path
            open(p, "wb").write(bytes(blob))
            r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/rk1828_layer0_replay_guard.py"),
                                "check", p], capture_output=True, text=True)
            rec = json.loads(r.stdout)
            self.assertEqual(rec["vendor_nonzero_destroyed"], want, path)
            self.assertEqual(r.returncode, 0 if want == 0 else 1, path)


if __name__ == "__main__":
    unittest.main()
