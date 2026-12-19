#!/usr/bin/env python3
"""Regression for the XLEN probe and the byte-level XLEN scan (claim U-25).

The project calls the task engine "RV32" on the strength of the vendor toolkit's makefile
template alone.  XLEN decides pointer width and sign extension, and three main-line
conclusions here already died on a wrong coordinate/width premise, so it is registered as an
unverified premise and measured instead.

These tests pin down:
  * the probe's build-time self-check (byte-exact per instruction, one anchor, dump words
    through the tensor pointer, both discriminators present exactly once);
  * the two hypotheses the probe can certify, and that a broken control/aliveness word makes
    the verdict "invalid" rather than "RV32";
  * the encoder-level scan: `addiw`/`ld`/`sd`/`slli 32` are RV64-only evidence, while a
    region without them is reported as *no* hard evidence -- not as RV32 evidence.
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_xlen_probe as xp      # noqa: E402
import rk1828_xlen_scan as xs       # noqa: E402

CODE, EP, IO = 0x1502C, 0x70, 0x90


class ProbeBuildTests(unittest.TestCase):
    def test_selfcheck_passes(self):
        prog, pl, _ = xp.build(CODE, EP, IO)
        v = xp.check(prog, CODE, pl)
        self.assertEqual(v["bytes"], len(prog))
        self.assertEqual(v["words"], 9)
        self.assertEqual(v["store_offsets"], [0, 4, 8, 12, 16, 20, 24, 28, 32])

    def test_discriminators_present(self):
        prog, pl, _ = xp.build(CODE, EP, IO)
        by = {w["name"]: w for w in xp.expected(CODE, pl)}
        self.assertEqual((by["srli31"]["rv32"], by["srli31"]["rv64"]), (0x01, 0xFF))
        # signed multiply-high of (-1)*(-1) is 0 in BOTH widths -> a control, not a test
        self.assertEqual((by["mulh"]["rv32"], by["mulh"]["rv64"]), (0x00, 0x00))
        self.assertEqual(by["control"]["rv32"], by["control"]["rv64"])   # cannot discriminate
        self.assertEqual(by["alive"]["rv32"], xp.ALIVE)

    def test_mfree_variant_has_sequential_word_indices(self):
        prog, pl, _ = xp.build(CODE, EP, IO, "mfree")
        v = xp.check(prog, CODE, pl, "mfree")
        self.assertEqual(v["word_names"],
                         ["control", "srli31", "sltu", "sltiu", "anchor_pc", "base",
                          "alive", "pad0", "pad1", "pad2"])
        self.assertEqual(v["store_offsets"], [4 * i for i in range(10)])
        self.assertNotIn("mulh", v["word_names"])

    def test_shifted_anchor_is_rejected(self):
        """U-23 class: an anchor that is not the first instruction must never be accepted."""
        prog, pl, _ = xp.build(CODE, EP, IO)
        bad = xp.eop._assemble(
            xp.eop.HEADER.format(code=hex(CODE)) + "    addi  t5, zero, 0\n"
            + "".join(l + "\n" for l, _ in pl), CODE)
        with self.assertRaises(xp.SelfCheckError):
            xp.check(bad, CODE, pl)

    def _npy(self, vals, variant="mul"):
        import numpy as np
        arr = np.zeros(2 * len(vals), dtype=np.uint16)
        for i, v in enumerate(vals):
            arr[2 * i] = v & 0xFFFF
            arr[2 * i + 1] = (v >> 16) & 0xFFFF
        d = tempfile.mkdtemp()
        npy = os.path.join(d, "o.npy")
        np.save(npy, arr.view(np.float16).astype(np.float32).reshape(1, len(arr)))
        prog, pl, _ = xp.build(CODE, EP, IO, variant)
        bj = os.path.join(d, "b.json")
        json.dump({"dump_words": xp.expected(CODE, pl), "variant": variant}, open(bj, "w"))
        return npy, bj, os.path.join(d, "a.json")

    def _npy_mfree(self, vals):
        return self._npy(vals, "mfree")

    def test_mul_variant_cannot_certify_xlen(self):
        """mulh is signed multiply-high: identical on both widths, so no verdict is possible
        (U-26 was retracted because an earlier revision used the unsigned value here)."""
        vals = [xp.CONTROL, 0x01, 0x00, 0x15A0C, 0x9E0, xp.ALIVE, 0, 0, 0]
        npy, bj, aj = self._npy(vals)
        self.assertEqual(xp.analyze(npy, bj, aj), 1)
        v = json.load(open(aj))["verdict"]
        self.assertIsNone(v["xl_certified"])
        self.assertIn("cannot certify", v["why"])

    def test_analyze_mfree_rv32_and_rv64(self):
        vals32 = [xp.CONTROL, 0x01, 0x00, 0x01, 0x15A0C, 0x9E0, xp.ALIVE, 0, 0, 0]
        npy, bj, aj = self._npy_mfree(vals32)
        self.assertEqual(xp.analyze(npy, bj, aj), 0)
        self.assertEqual(json.load(open(aj))["verdict"]["xl_certified"], "RV32")
        vals64 = [xp.CONTROL, 0xFF, 0x01, 0x00, 0x15A0C, 0x9E0, xp.ALIVE, 0, 0, 0]
        npy, bj, aj = self._npy_mfree(vals64)
        self.assertEqual(xp.analyze(npy, bj, aj), 0)
        self.assertEqual(json.load(open(aj))["verdict"]["xl_certified"], "RV64")

    def test_mfree_rv64_is_still_detected(self):
        vals = [xp.CONTROL, 0xFF, 0x01, 0x00, 0x15A0C, 0x9E0, xp.ALIVE, 0, 0, 0]
        npy, bj, aj = self._npy_mfree(vals)
        self.assertEqual(xp.analyze(npy, bj, aj), 0)
        self.assertEqual(json.load(open(aj))["verdict"]["xl_certified"], "RV64")

    def test_broken_control_invalidates_run(self):
        vals = [0xDEADBEEF, 0x01, 0x00, 0, 0, xp.ALIVE, 0, 0, 0]
        npy, bj, aj = self._npy(vals)
        self.assertEqual(xp.analyze(npy, bj, aj), 1)
        v = json.load(open(aj))["verdict"]
        self.assertIsNone(v["xl_certified"])
        self.assertIn("invalid", v["why"])

    def test_mul_variant_values_never_certify(self):
        vals = [xp.CONTROL, 0x01, 0x00, 0, 0, xp.ALIVE, 0, 0, 0]
        npy, bj, aj = self._npy(vals)
        self.assertEqual(xp.analyze(npy, bj, aj), 1)
        self.assertIsNone(json.load(open(aj))["verdict"]["xl_certified"])


class ScanTests(unittest.TestCase):
    def test_rv64_only_encodings_are_flagged(self):
        # addiw a0, a0, 1 ; ld a0, 0(a0) ; sd a0, 0(a0) ; slli a0, a0, 32
        words = [0x0015051B, 0x00053503, 0x00A53023, 0x02051513]
        for w in words:
            self.assertIn("rv64-only", xs.classify(w), hex(w))
        # a plain addi / lw / sw / slli 3 must not be flagged
        for w in (0x00150513, 0x00052503, 0x00A52023, 0x00351513):
            self.assertEqual(xs.classify(w), "", hex(w))

    def test_clean_region_reports_no_hard_evidence(self):
        blob = b"".join(w.to_bytes(4, "little") for w in (0x00150513, 0x00052503, 0x00A52023))
        res = xs.scan(blob, 0x1000, [])
        self.assertEqual(res["rv64_only_32"], [])
        self.assertTrue(res["coverage_ok"])
        self.assertEqual(res["covered_bytes"], len(blob))

    def test_region_with_rv64_only_word_reports_evidence(self):
        blob = b"".join(w.to_bytes(4, "little") for w in (0x00150513, 0x0015051B))
        res = xs.scan(blob, 0x1000, [])
        self.assertEqual(len(res["rv64_only_32"]), 1)
        self.assertEqual(res["rv64_only_32"][0]["pc"], 0x1004)

    def test_padding_is_not_counted_as_evidence(self):
        res = xs.scan(b"\x00\x00" * 8, 0, [])
        self.assertEqual(res["rv64_only_32"], [])
        self.assertEqual(res["zero_16"], 8)


if __name__ == "__main__":
    unittest.main()
