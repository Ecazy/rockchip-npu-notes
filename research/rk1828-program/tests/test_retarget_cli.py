#!/usr/bin/env python3
"""Entry-point regression tests for tools/rk1828_retarget.py (no device, no model writes).

A previous revision of that tool shipped a `describe()` path calling an undefined
`find_const_chain()`, so the documented command raised NameError while the README
advertised the tool as a gate.  These tests pin the entry points: the description path
works, the unimplemented patch-building paths refuse loudly, and the unsound scan says so.
"""

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(__file__)
TOOL = os.path.normpath(os.path.join(HERE, "..", "tools", "rk1828_retarget.py"))
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "rk182x-re", "refs", "models",
                                      "mobilenet_v2_v120.rknn"))


def run(*args):
    return subprocess.run([sys.executable, TOOL, "--model", MODEL] + list(args),
                          capture_output=True, text=True)


class RetargetCliTests(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_describe_layer_reports_its_constant_sites(self):
        r = run("--layer", "0x29200")
        self.assertEqual(r.returncode, 0, r.stderr)
        # the two `lui` sites that build 0x29200 and 0x2f200 (found by hand earlier)
        self.assertIn("0xdbc8", r.stdout)
        self.assertIn("0xdbec", r.stdout)
        self.assertIn("DPU_RDMA+0x58", r.stdout)

    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_patch_building_paths_refuse_instead_of_pretending(self):
        r = run("--swap", "0x29200", "0x48200")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("NOT IMPLEMENTED", r.stderr + r.stdout)

    @unittest.skipUnless(os.path.exists(MODEL), "vendor model not present")
    def test_scan_warns_that_it_is_unsound(self):
        r = run("--scan")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("UNSOUND", r.stdout)


if __name__ == "__main__":
    unittest.main()
