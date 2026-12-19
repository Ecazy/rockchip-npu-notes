#!/usr/bin/env python3
"""Regression tests for the device-ablation patch sites.

The device experiments in `results/2026-11-24-pc40-device/` are only reproducible if the
*bytes they patch* stay what they were when the runs were made.  A silent shift in the
vendor image (or a wrong hand-written encoding) would turn a real ablation into a no-op
and the recorded checksums would look like results when they are not.

So this file pins, against the actual vendor model shipped in the repo:

  * the `lui/addi` pair that builds `PC+0x40`'s written value (one site, shared by all
    80 acknowledge writes -- that is why a single patch ablates every task);
  * the byte pattern of the `sw a4, 0(a2)` acknowledge store and how many sites use it;
  * the final `ret` of the program (the site of the "program never returns -> ACK_FAIL"
    negative control);
  * that `llvm-mc-16` is available and that the encodings used in the experiments are
    what the assembler produces (no hand-rolled instruction words).

Run: python3 -m unittest discover -s research/rk1828-program/tests -p 'test_*.py'
"""

import os
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(__file__)
MODEL = os.path.normpath(os.path.join(HERE, "..", "..", "rk182x-re", "refs", "models",
                                      "mobilenet_v2_v120.rknn"))
MODEL_SHA256 = "4b1170d3cadb82533f4e1b000ea065a754d5c0e97b5baec294c579ba8a9ffb09"

PC40_LUI = 0xAF9C          # lui a4, 2048   -> 0x800000
PC40_ADDI = 0xAFA0         # addi a4,a4,-1  -> 0x7FFFFF (80 acknowledge writes use it)
ACK_STORE = bytes.fromhex("2320e600")      # sw a4, 0(a2)  -> PC+0x40
PROGRAM_RET = 0xFAB8       # ret of the command program


def load():
    with open(MODEL, "rb") as f:
        return f.read()


def asm(src):
    """Assemble a few RV32 instructions with the repo's toolchain; return raw words."""
    exe = shutil.which("llvm-mc-16")
    if exe is None:
        raise unittest.SkipTest("llvm-mc-16 not available")
    out = subprocess.run([exe, "--triple=riscv32", "--mattr=+m,+a,+f,+v", "-show-encoding"],
                         input=src, capture_output=True, text=True, check=True).stdout
    words = []
    for line in out.splitlines():
        if "encoding:" in line:
            bs = line.split("encoding: [")[1].rstrip("]").split(",")
            words.append(bytes(int(b, 16) for b in bs))
    return words


class PatchSiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hashlib
        cls.blob = load()
        cls.sha = hashlib.sha256(cls.blob).hexdigest()

    def test_model_is_the_one_the_experiments_used(self):
        self.assertEqual(self.sha, MODEL_SHA256)

    def test_pc40_value_builder_is_where_the_experiments_patched(self):
        self.assertEqual(self.blob[PC40_LUI:PC40_LUI + 4], bytes.fromhex("37078000"))
        self.assertEqual(self.blob[PC40_ADDI:PC40_ADDI + 4], bytes.fromhex("1307f7ff"))

    def test_ack_store_pattern_and_site_count(self):
        n, i = 0, 0xABE0
        while True:
            i = self.blob.find(ACK_STORE, i, 0xFABC)
            if i < 0:
                break
            n += 1
            i += 1
        # 80 acknowledge writes: one per completed task / one per poll.
        self.assertEqual(n, 80)

    def test_program_final_ret_is_the_negative_control_site(self):
        self.assertEqual(self.blob[PROGRAM_RET:PROGRAM_RET + 4], bytes.fromhex("67800000"))

    def test_encodings_are_produced_by_the_assembler_not_by_hand(self):
        # The first device round had four runs wasted on hand-written `addi` immediates:
        # `addi` takes a 12-bit *signed* immediate, so 0x800..0xFFF silently become
        # negative.  These assertions are the ones that would have caught it.
        lui0, addi0 = asm(".option norvc\nlui a4, 0\naddi a4, a4, 0x7ff\n")
        self.assertEqual(lui0.hex(), "37070000")
        self.assertEqual(addi0.hex(), "1307f77f")          # 0x7FF stays positive
        lui1, addi1 = asm(".option norvc\nlui a4, 1\naddi a4, a4, -1\n")
        self.assertEqual(lui1.hex(), "37170000")           # 0x1000
        self.assertEqual(addi1.hex(), "1307f7ff")          # -1
        (j0,) = asm(".option norvc\njal zero, 0\n")
        self.assertEqual(j0.hex(), "6f000000")             # self-loop used as `ret` patch
        (ret,) = asm(".option norvc\nret\n")
        self.assertEqual(ret.hex(), "67800000")


if __name__ == "__main__":
    unittest.main()
