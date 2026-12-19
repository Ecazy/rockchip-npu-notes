"""Offline guards for tools/verify_rv32_ops.py.

The device results themselves need hardware, but the shape of the three programs can be checked
offline.  This matters: the abs operator first failed because the builder emitted the abs loop
AND the chain loops (a missing elif), which produced a program that still assembled and ran.
A byte comparison between the three operators catches that class of bug without a device.
"""
import hashlib
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import verify_rv32_ops as V


class OperatorShapes(unittest.TestCase):
    def test_three_operators_differ(self):
        progs = {m: V.build(m) for m in ("neg", "abs", "chain")}
        digests = {m: hashlib.sha256(p).hexdigest() for m, p in progs.items()}
        self.assertEqual(len(set(digests.values())), 3, "operators must not share identical code")
        for m, p in progs.items():
            self.assertGreater(len(p), 0, m)

    def test_abs_is_shorter_than_chain(self):
        # the chain program writes the buffer twice; abs must not fall through into it
        self.assertLess(len(V.build("abs")), len(V.build("chain")))
        self.assertLess(len(V.build("neg")), len(V.build("chain")))

    def test_container_entry_points_at_our_code(self):
        base = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "results/2026-12-01-official-layer/vendor/model_full.rknn")
        if not os.path.exists(base):
            self.skipTest("reference container not present")
        prog = V.build("neg")
        out = os.path.join("/tmp", "verify-ops-unit.rknn")
        V.make_container(base, prog, out)
        d = open(out, "rb").read()
        i = d.find(b"NNRV")
        self.assertEqual(struct.unpack_from("<I", d, i + 8)[0], V.CODE, "entry must be our code")
        self.assertEqual(bytes(d[0x940 + V.CODE:0x940 + V.CODE + len(prog)]), prog,
                         "program must sit exactly at the entry")

    def test_scratch_buffer_is_a_separate_io_buffer(self):
        # io buffers are 0x50000 apart (C-1247); the intermediate must not overlap the input
        self.assertEqual(V.SCRATCH % 0x50000, 0)
        self.assertGreaterEqual(V.SCRATCH, 2 * 0x50000)


if __name__ == "__main__":
    unittest.main()
