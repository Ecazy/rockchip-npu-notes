#!/usr/bin/env python3
"""Regression for the pc-relative anchor certification (reviewer R41 P2-3, claims U-23/U-25).

`rk1828_emit_minconv.pcrel_anchors` re-derives every register's value as
`coef*image_base + constant` from the EMITTED BYTES, and the build refuses to write a model
unless the mailbox register really lands on `image_base + 0x10`.  A checker like this can
certify a wrong pointer in three ways, and all three are pinned here:

1. keeping an address through an operation with an UNKNOWN operand (`add a6, a6, a1` where a1
   was never set must destroy a6, not preserve it);
2. decoding only a prefix -- capstone silently stops at the first word it cannot decode, so a
   later `addi a6, a6, 4` would never be seen (a stale address must not be reported);
3. trusting `regs_access()` for instructions it cannot decode at all.

The anchor pc is located in the bytes (`find_pcrel_anchor`), never by counting source lines:
counting is what produced U-23 and the +4 mailbox bias.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_emit_minconv as em      # noqa: E402

CODE = 0x1502C
MB = 0x10          # the vendor mailbox base: image_base + 0x10
EP = 0x70


def _asm(lines, code=CODE):
    return em.assemble("    .option norvc\n"
                       '    .section .text,"ax",@progbits\n'
                       "    .org %d\n    .globl _prog\n_prog:\n" % code
                       + "".join(l + "\n" for l in lines), code)


def _anchor_lines(at_pc, reg="a6", want=MB):
    d = (want - at_pc) & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - ((hi << 12) & 0xFFFFFFFF)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    return ["    auipc %s, 0" % reg,
            "    lui   t0, %d" % hi,
            "    addi  t0, t0, %d" % lo,
            "    add   %s, %s, t0" % (reg, reg)]


class AnchorCertificationTests(unittest.TestCase):
    def test_good_anchor_is_certified(self):
        prog = _asm(_anchor_lines(CODE) + ["    sw    t0, 12(a6)", "1:  j     1b"])
        got = em.pcrel_anchors(prog, CODE, CODE + len(prog),
                              em.find_pcrel_anchor(prog, CODE, CODE + len(prog), "a6"))
        self.assertEqual(got.get("a6"), (1, MB))
        self.assertEqual(em.find_pcrel_anchor(prog, CODE, CODE + len(prog), "a6"), CODE)

    def test_unknown_operand_destroys_the_address(self):
        """R41 P2-3a: `add a6, a6, a1` with a1 unknown must invalidate a6."""
        prog = _asm(_anchor_lines(CODE)
                    + ["    add   a6, a6, a1", "    sw    t0, 12(a6)", "1:  j     1b"])
        got = em.pcrel_anchors(prog, CODE, CODE + len(prog),
                              em.find_pcrel_anchor(prog, CODE, CODE + len(prog), "a6"))
        self.assertIsNone(got.get("a6"),
                          "an address must never survive an unknown operand")

    def test_later_rewrite_is_seen(self):
        """The last write wins: a +4 bias after a correct anchor must not certify."""
        prog = _asm(_anchor_lines(CODE)
                    + ["    addi  a6, a6, 4", "    sw    t0, 12(a6)", "1:  j     1b"])
        got = em.pcrel_anchors(prog, CODE, CODE + len(prog),
                              em.find_pcrel_anchor(prog, CODE, CODE + len(prog), "a6"))
        self.assertEqual(got.get("a6"), (1, MB + 4))

    def test_undecodable_word_stops_certification(self):
        """R41 P2-3b: an undecodable word must make the walk fail, not silently stop."""
        prog = _asm(_anchor_lines(CODE) + ["1:  j     1b"])
        # splice a word no decoder accepts right after the anchor, then bias a6 by +4
        tail = _asm(["    addi  a6, a6, 8", "1:  j     1b"], code=CODE + len(prog) + 4)
        blob = prog + (0xFFFFFFFF).to_bytes(4, "little") + tail
        got = em.pcrel_anchors(blob, CODE, CODE + len(blob),
                              em.find_pcrel_anchor(blob, CODE, CODE + len(blob), "a6"))
        self.assertEqual(got, {}, "truncated/unknown stream must certify nothing")

    def test_truncated_tail_stops_certification(self):
        """A code_end that promises more bytes than exist must certify nothing."""
        prog = _asm(_anchor_lines(CODE) + ["1:  j     1b"])
        self.assertEqual(em.pcrel_anchors(prog, CODE, CODE + len(prog) + 4, CODE), {})
        # and a region whose length is not a whole number of instructions
        self.assertEqual(em.pcrel_anchors(prog, CODE, CODE + len(prog) - 2, CODE), {})

    def _splice(self, extra_words, code=CODE):
        """Anchor block, then raw 4-byte words (llvm-mc cannot assemble vsetvli here)."""
        head = _asm(_anchor_lines(code) + ["1:  j     1b"], code)[:-4]
        blob = head + b"".join(w.to_bytes(4, "little") for w in extra_words)
        return blob + (0x0FF0006F).to_bytes(4, "little")      # `j .`

    def test_opv_instruction_does_not_kill_a_non_destination(self):
        """capstone cannot decode the V extension; the walk must account for it instead of
        stopping, and a vset* writing another register must not invalidate a6."""
        prog = self._splice([0x0D337057])            # vsetvli x0, ... (rd = 0)
        got = em.pcrel_anchors(prog, CODE, CODE + len(prog), CODE)
        self.assertEqual(got.get("a6"), (1, MB))

    def test_opv_writing_the_target_invalidates_it(self):
        prog = self._splice([0x00007857])            # vsetvli a6, ... (rd = 16)
        got = em.pcrel_anchors(prog, CODE, CODE + len(prog), CODE)
        self.assertIsNone(got.get("a6"))

    def test_anchor_must_be_unique(self):
        prog = _asm(_anchor_lines(CODE) + _anchor_lines(CODE + 16)
                    + ["1:  j     1b"])
        self.assertEqual(em.find_pcrel_anchor(prog, CODE, CODE + len(prog), "a6"), 0,
                         "two candidate anchors must not be resolved silently")


class OpvClassificationTests(unittest.TestCase):
    def test_vsetvli_writes_an_integer_register(self):
        # 0x0d337057 from the real build: vsetvli x0, ... (rd = 0)
        self.assertEqual(em._opv_int_writes(0x0D337057), {0})

    def test_vector_load_writes_no_integer_register(self):
        # OP-V with funct3 = 110 (vector loads) writes vector registers only
        self.assertEqual(em._opv_int_writes(0x00006057), set())

    def test_vsetvli_with_rd_16_is_reported(self):
        self.assertEqual(em._opv_int_writes(0x00007857), {16})

    def test_non_opv_word_is_not_claimed(self):
        self.assertIsNone(em._opv_int_writes(0x00150513))


if __name__ == "__main__":
    unittest.main()
