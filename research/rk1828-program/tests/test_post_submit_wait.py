#!/usr/bin/env python3
"""Regression: the post-submit wait contract (--post-submit-wait) in the emitted program.

Where the rules come from
-------------------------
Not from prose.  results/2026-11-30-post-submit-device/normal.S is the hand-written program
that was accepted on device (C-240/C-241), and this test pins the behaviour visible in *its*
bytes:

  * poll0 runs before anything is submitted, so a zero sample is readiness and may exit;
  * poll1..N run after at least one submission, so a zero sample means "never observed to
    start" -- NOT "completed" -- and the poll keeps waiting;
  * the only completion predicate is (raw != 0) and ((raw & 0x80000300) != 0x80000000);
  * input padding words 9000 / 9004 / 9008 are the idle budget (0 = unbounded), a CPU delay
    before the first post-submit poll, and the snapshot threshold;
  * a bounded budget terminates the task only while EVERY sample was zero, and it commits a
    diagnostic report (status 6, kind = the poll index) instead of submitting the rest;
  * the verdict is a 52-word block at io_addr1 + logical output bytes, followed by 48 B of
    0x7e00 poison.

What this does NOT show
-----------------------
The emulator's CSR 0x7d0 and device reads are models (see rk1828_emulate.py), so these tests
prove the program logic and the record layout, never that real hardware reports these
values.  The emulator is also given a mapped segment for the I/O padding and for the
diagnostic block, because a real image maps those addresses and the emulator does not.
"""
import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_command_scan as base          # noqa: E402
import rk1828_emulate as emu                # noqa: E402
import rk1828_emit_minconv as mc            # noqa: E402

TRACE = os.path.join(ROOT, "results", "2026-11-24-minconv", "trace-sub.json")
MODEL = os.path.join(ROOT, "results", "2026-11-23-onboard", "02-conv3x3-relu", "model.rknn")
CODE_SUB = 0x1502C
SCRATCH_SUB = CODE_SUB + 0x3000
OUT_BYTES = 8960        # this geometry's logical output; the trace carries no tensor sizes
IO0, IO1 = 0x02220000, 0x03330000    # the exec_params sentinels this test injects
BUSY, DONE = 0x80000000, 0x01000000
# the default (no flag) program for this trace: it must never change under this feature
DEFAULT_SHA256 = "f166316a85321cf2f1a37a5852e4a81098c0c333f2d6c2f8e51b91f324e471d2"
MUL_DIV = ("mul", "mulh", "mulhu", "mulhsu", "mulw", "div", "divu", "divuw",
           "rem", "remu", "remuw")


@unittest.skipUnless(os.path.exists(TRACE) and os.path.exists(MODEL),
                     "archived trace/model not present on this checkout")
class PostSubmitWaitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = json.load(open(TRACE))
        cls.blob = open(MODEL, "rb").read()
        cls.sub = cls.trace["header"]["sub_base"]
        cls.ep = cls.trace["header"]["exec_params_sub"]
        cls.npoll = sum(1 for ev in cls.trace["trace"] if ev["kind"] == "poll")

    # ---- build ------------------------------------------------------------
    def _build(self, post_wait=True, **kw):
        if post_wait:
            kw.setdefault("diag_out_bytes", OUT_BYTES)
        asm, nwrites, _, _ = mc.build(self.trace, CODE_SUB, gate=True,
                                      scratch_sub=SCRATCH_SUB, post_wait=post_wait, **kw)
        return mc.assemble(asm, CODE_SUB)

    # ---- run --------------------------------------------------------------
    def _run(self, prog, csr_seq, budget=0, delay=0, thresh=0, steps=300_000):
        image = bytearray(self.blob[self.sub:]) + bytearray(0x40000)
        image[CODE_SUB:CODE_SUB + len(prog)] = prog
        td = tempfile.mkdtemp()
        text = base.disassemble_llvm(bytes(image[CODE_SUB:CODE_SUB + len(prog)]),
                                     CODE_SUB, td)
        insns, _ = base.parse_llvm(text)
        e = emu.Emu(bytes(image), CODE_SUB, steps, {i["pc"]: i for i in insns})
        e.csr_done_seq = list(csr_seq)
        padding = bytearray(mc.PSW_IN_BUDGET + 16)
        struct.pack_into("<I", padding, mc.PSW_IN_BUDGET, budget)
        struct.pack_into("<I", padding, mc.PSW_IN_DELAY, delay)
        struct.pack_into("<I", padding, mc.PSW_IN_SNAPSHOT, thresh)
        block = bytearray(mc.DIAG_BYTES + mc.DIAG_POISON_BYTES)
        e.mem_segments = [(IO0, padding), (IO1 + OUT_BYTES, block)]
        e.dev.update({0x4: 0x00030067, self.ep + 0x00: 0x45584D44, self.ep + 0x04: 0,
                      self.ep + 0x08: 0x01110000, self.ep + 0x50: 1,
                      self.ep + 0x88: IO0, self.ep + 0x90: IO1,
                      self.ep + 0x10: 0x04440000})
        prev = same = 0
        while e.steps < steps:
            if not e.step():
                break
            if e.pc == prev:
                same += 1
                if same > 3:
                    break
            else:
                same = 0
            prev = e.pc
        words = list(struct.unpack("<%dI" % (len(block) // 4), bytes(block)))
        flat = []
        for t in e.trace:
            if t["kind"] == "w":
                flat.append((t["addr"], t["value"]))
            elif t["kind"] == "v":
                flat.extend((t["addr"] + 4 * k, w) for k, w in enumerate(t["words"]))
        return e, words, flat

    def _scratch(self, e, word_off):
        return struct.unpack_from("<I", bytes(e.mem), SCRATCH_SUB + word_off)[0]

    def _slot(self, e, p, field):
        """Scratch slot of the 1-based poll index p; field 0=first, 1=last, 2=iters, 3=exit."""
        return self._scratch(e, mc.PSW_SLOTS + 16 * (p - 1) + 4 * field)

    def _reported(self, flat):
        return any(a == 0xFFF00060 and v == 1 for a, v in flat)

    # ---- 1: the three branches of the completion predicate -----------------
    def test_zero_sample_never_completes_a_submitted_poll(self):
        """poll0 may exit on zero; the first post-submit poll must NOT (normal.S poll1)."""
        prog = self._build()
        e, block, flat = self._run(prog, [0], budget=0)
        self.assertEqual(block[mc.DIAG_W["status"] // 4], 0, "no commit may be written")
        self.assertFalse(self._reported(flat), "an all-zero status stream must not report")
        self.assertEqual(e.steps, 300_000, "the wait must be unbounded, not bounded")
        self.assertEqual(self._slot(e, 1, 3), 1, "poll0 legitimately exits on its zero sample")
        self.assertEqual(self._slot(e, 2, 3), 0, "the post-submit poll must not exit")
        self.assertEqual(self._slot(e, 2, 0), 0, "no non-zero sample was ever seen")
        self.assertGreater(self._slot(e, 2, 2), 1000, "it must keep sampling")

    def test_busy_sample_keeps_waiting(self):
        """A busy sample is not completion either -- only a non-busy non-zero one is."""
        prog = self._build()
        e, block, flat = self._run(prog, [0, BUSY], budget=0)
        self.assertEqual(block[mc.DIAG_W["status"] // 4], 0)
        self.assertFalse(self._reported(flat))
        self.assertEqual(self._slot(e, 2, 0), BUSY, "first non-zero sample is recorded")
        self.assertEqual(self._slot(e, 2, 3), 0, "busy must not exit the poll")
        self.assertGreater(self._slot(e, 2, 2), 1000)

    def test_non_busy_sample_completes_and_reports(self):
        """busy -> non-busy is the accepted path: every segment exits and the block says 4."""
        prog = self._build()
        e, block, flat = self._run(prog, [0, BUSY, DONE], budget=0)
        self.assertEqual(block[mc.DIAG_W["status"] // 4], mc.DIAG_STATUS_OK)
        self.assertEqual(block[mc.DIAG_W["commit"] // 4], 2, "final commit kind")
        for p in range(1, self.npoll + 1):
            self.assertEqual(self._slot(e, p, 3), 1, "poll %d never reported normal_exit" % p)
        self.assertEqual(self._slot(e, 2, 2), 2, "one busy sample then one completion")
        self.assertEqual(self._slot(e, 2, 1), DONE, "the completing sample is kept raw")
        self.assertTrue(self._reported(flat), "the diagnostic carrier must report")

    # ---- 2: bounded budget -> diagnostic termination, no further submission -
    def test_bounded_budget_terminates_diagnostically_and_stops_submitting(self):
        prog = self._build()
        e0, block0, flat0 = self._run(prog, [0, DONE], budget=0)
        e, block, flat = self._run(prog, [0], budget=32)
        self.assertEqual(block[mc.DIAG_W["status"] // 4], mc.DIAG_STATUS_IDLE)
        self.assertEqual(block[mc.DIAG_W["abort_kind"] // 4], 2,
                         "normal.S writes the 1-based poll index into the kind word")
        self.assertEqual(block[mc.DIAG_W["cur_poll"] // 4], 2)
        self.assertEqual(block[mc.DIAG_W["idle_budget"] // 4], 32)
        self.assertEqual(self._slot(e, 1, 3), 1, "poll0 still exited on its zero sample")
        self.assertEqual(self._slot(e, 2, 3), 0, "normal_exit must stay 0 on termination")
        self.assertEqual(self._slot(e, 2, 2), 32, "exactly the budget was sampled")
        for p in range(3, self.npoll + 1):
            self.assertEqual(self._slot(e, p, 2), 0,
                             "poll %d must never be reached after the termination" % p)
        self.assertLess(len(flat), len(flat0) // 2,
                        "submission must stop: far fewer device writes than a full run")
        self.assertTrue(self._reported(flat),
                        "the block is the carrier: it reports even on a diagnostic stop")

    # ---- 3: the 52-word block layout --------------------------------------
    def test_diagnostic_block_layout_and_poison(self):
        prog = self._build()
        e, block, flat = self._run(prog, [0, DONE], budget=0)
        w = block[:mc.DIAG_NWORDS]
        self.assertEqual(w[0], mc.DIAG_TAG)
        self.assertEqual(w[1:3], [1, 1])
        self.assertEqual(w[3], mc.DIAG_STATUS_OK)
        self.assertEqual(w[16:20], [mc.DIAG_WAIT_TAG, self.npoll, self.npoll - 1, 1])
        self.assertEqual(w[20 + 4 * self.npoll:44], [0] * (4 * (6 - self.npoll)),
                         "unused poll slots stay zero")
        self.assertEqual([w[44], w[46], w[47], w[48], w[15], w[12]],
                         [0, mc.DIAG_STRICT, mc.DIAG_PROTOCOL, 2, 0, 0])
        self.assertEqual([w[8], w[9], w[10], w[11]], [IO0, IO1, 0x01110000, 0x04440000],
                         "the block carries the runtime addresses it ran with")
        self.assertEqual(w[14], mc.MAILBOX_SUB, "mailbox base is image-relative")
        self.assertEqual(block[mc.DIAG_NWORDS:], [mc.DIAG_POISON] * 12,
                         "the tail 48 B are 0x7e00 poison")

    # ---- 4: the input padding control words -------------------------------
    def test_snapshot_threshold_and_first_delay_control_words(self):
        prog = self._build()
        e, block, flat = self._run(prog, [0], budget=0, thresh=8)
        self.assertEqual(block[mc.DIAG_W["status"] // 4], mc.DIAG_STATUS_WAIT)
        self.assertEqual(block[mc.DIAG_W["commit"] // 4], 1, "still-waiting commit kind")
        self.assertEqual(block[mc.DIAG_W["snapshot_seen"] // 4], 1)
        self.assertEqual(block[mc.DIAG_W["captured"] // 4], 8)
        self.assertFalse(self._reported(flat), "a snapshot is not a completion")
        # 9004 is a CPU delay: 1000 iterations of a 3-instruction loop, same outcome
        e0, _, _ = self._run(prog, [0, DONE], budget=0, delay=0)
        e1, block1, _ = self._run(prog, [0, DONE], budget=0, delay=1000)
        self.assertEqual(block1[mc.DIAG_W["status"] // 4], mc.DIAG_STATUS_OK)
        self.assertEqual(e1.steps - e0.steps, 3000, "the delay loop must run once per tick")

    # ---- 5: the default build is untouched --------------------------------
    def test_default_build_is_byte_identical(self):
        import hashlib
        prog = self._build(post_wait=False, diag_out_bytes=0)
        self.assertEqual(hashlib.sha256(prog).hexdigest(), DEFAULT_SHA256,
                         "the default program must not change when the flag is absent")
        self.assertNotEqual(hashlib.sha256(self._build()).hexdigest(), DEFAULT_SHA256)

    # ---- 6: no multiply/divide anywhere (mulh returns 0 on this engine) ---
    def test_emitted_program_has_no_mul_or_div(self):
        prog = self._build()
        td = tempfile.mkdtemp()
        text = base.disassemble_llvm(prog, CODE_SUB, td)
        insns, _ = base.parse_llvm(text)
        self.assertGreater(len(insns), 100)
        used = [i["mnemonic"] for i in insns]
        bad = sorted(set(m for m in used if m in MUL_DIV or m.startswith("mul")
                         or m.startswith("div") or m.startswith("rem")))
        self.assertEqual(bad, [], "U-26: no mul/div/rem may be emitted")
        self.assertIn("csrr", used, "the completion poll must still read CSR 0x7d0")


if __name__ == "__main__":
    unittest.main()
