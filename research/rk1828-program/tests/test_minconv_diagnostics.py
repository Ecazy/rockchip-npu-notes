#!/usr/bin/env python3
"""Regression: the diagnostic build's stage / raw-CSR / iteration / exit-reason record.

Why this test exists: reviewer rounds R2-R4 kept finding that the diagnostic *code* promised
things the emitted bytes did not do --
  * an error branch writing to an uninitialised pointer (R3 P2-2),
  * re-reading the CSR instead of keeping the sample that tripped the branch (R3 P2-2),
  * the segment iteration count never stored when a segment faults or hits the poll limit
    (R4 P2-3),
  * a fault or limit exit that never reported, so the host could not read anything back
    (R4 P2-2).

So the checks here are behavioural: build the real diagnostic program, drive it with an
injected CSR 0x7d0 return sequence, and read the scratch block back out of emulated memory.
Every exit path must leave a self-describing record.

Note what this does NOT show: the emulator's CSR and device reads are models (see
`rk1828_emulate.py`), so this proves the *program logic and record layout*, never that the
real hardware reports these values.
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
SCRATCH_OFF = 0x3000

CPSR_IDLE, CPSR_BUSY = 0, 0x80000000
CPSR_FAULT = 0x400                        # non-zero and not busy-only


@unittest.skipUnless(os.path.exists(TRACE) and os.path.exists(MODEL),
                     "archived trace/model not present on this checkout")
class DiagnosticRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = json.load(open(TRACE))
        cls.blob = open(MODEL, "rb").read()
        cls.sub = cls.trace["header"]["sub_base"]
        cls.ep = cls.trace["header"]["exec_params_sub"]

    def _build(self, poll_limit):
        saved = mc.POLL_LIMIT
        mc.POLL_LIMIT = poll_limit
        try:
            asm, _, _, _ = mc.build(self.trace, CODE_SUB, gate=False,
                                    scratch_sub=CODE_SUB + SCRATCH_OFF, diagnose=True)
        finally:
            mc.POLL_LIMIT = saved
        return mc.assemble(asm, CODE_SUB)

    def _run(self, prog, csr_seq, budget=8_000_000):
        image = bytearray(self.blob[self.sub:]) + bytearray(0x40000)
        image[CODE_SUB:CODE_SUB + len(prog)] = prog
        td = tempfile.mkdtemp()
        text = base.disassemble_llvm(bytes(image[CODE_SUB:CODE_SUB + len(prog)]),
                                     CODE_SUB, td)
        insns, _ = base.parse_llvm(text)
        e = emu.Emu(bytes(image), CODE_SUB, budget, {i["pc"]: i for i in insns})
        e.csr_done_seq = list(csr_seq)
        e.dev.update({0x4: 0x00030067, self.ep + 0x00: 0x45584D44, self.ep + 0x04: 0,
                      self.ep + 0x08: 0x01110000, self.ep + 0x50: 1,
                      self.ep + 0x88: 0x02220000, self.ep + 0x90: 0x03330000,
                      self.ep + 0x10: 0x04440000})
        prev = same = 0
        while e.steps < budget:
            if not e.step():
                break
            if e.pc == prev:
                same += 1
                if same > 3:
                    break
            else:
                same = 0
            prev = e.pc
        scr = CODE_SUB + SCRATCH_OFF
        rec = {k: struct.unpack_from("<I", bytes(e.mem), scr + off)[0]
               for k, off in mc.SC.items()}
        writes = [t for t in e.trace if t["kind"] in ("w", "v")]
        return rec, e, writes

    def _assert(self, rec, **exp):
        for k, v in exp.items():
            self.assertEqual(rec[k], v, "%s: 0x%08x != 0x%08x" % (k, rec[k], v))

    def test_idle_path_reaches_report_with_full_config(self):
        rec, e, writes = self._run(self._build(200_000), [CPSR_IDLE])
        self._assert(rec, reason=4, polls=6, stage=6, iters=0,
                     io0=0x02220000, io1=0x03330000, const=0x01110000,
                     internal=0x04440000, mark=mc.SCR_MARK)
        self.assertGreater(len(writes), 380, "all segments must have been submitted")

    def test_fault_is_recorded_and_submission_continues_like_the_vendor(self):
        """A fault status must be preserved per poll AND must not stop submission.

        The vendor program writes PC+0x40 / PC+0x808 on a fault status and then carries on
        (0xa494/0xa49c).  C-47 showed real hardware takes that branch at almost every poll,
        so stopping there was our own deviation and hid the rest of the run.
        """
        rec, e, writes = self._run(self._build(200_000), [CPSR_FAULT])
        self._assert(rec, reason=4, polls=6, stage=6, raw_first=CPSR_FAULT)
        scr = CODE_SUB + SCRATCH_OFF
        poll0 = struct.unpack_from("<I", bytes(e.mem), scr + mc.SC_POLL_RAW)[0]
        self.assertEqual(poll0, CPSR_FAULT, "the fault sample must survive per-poll")
        self.assertGreater(len(writes), 380, "submission must continue past the fault")

    def test_busy_samples_are_counted_and_last_sample_is_recorded(self):
        rec, e, writes = self._run(self._build(200_000), [CPSR_BUSY, CPSR_BUSY, CPSR_IDLE])
        self._assert(rec, reason=4, polls=6, stage=6, iters=2,
                     raw_first=CPSR_BUSY, csr_last=CPSR_IDLE)
        self.assertGreater(len(writes), 380)

    def test_poll_limit_is_bounded_and_recorded(self):
        """The limit bounds each poll; the hit is preserved in the per-poll array.

        `reason` reports the *final* outcome (4 = the report path was reached) because the
        replay keeps submitting afterwards, like the vendor does after its fault path.  The
        authoritative record of a limit hit is poll_iters[k] == the limit.
        """
        rec, e, writes = self._run(self._build(50), [CPSR_BUSY])
        self._assert(rec, reason=2, polls=1, stage=1, raw_first=CPSR_BUSY,
                     csr_last=CPSR_BUSY)
        scr = CODE_SUB + SCRATCH_OFF
        it0 = struct.unpack_from("<I", bytes(e.mem), scr + mc.SC_POLL_IT)[0]
        self.assertEqual(it0, 50, "the poll must stop at the limit and record it")
        self.assertLess(len(writes), 200,
                        "a poll that is still busy after the limit must stop submission")

    def test_branch_writes_come_from_the_trace_only_once(self):
        """The trace owns the fault-path writes; the poll must not emit them again.

        trace-sub-real.json already contains 5 x (PC+0x40, PC+0x804).  Emitting the branch
        action in the poll as well would double every one of them (reviewer R9 P2-1).
        """
        import json as _json
        tr_path = os.path.join(ROOT, "results", "2026-11-24-minconv", "trace-sub-real.json")
        if not os.path.exists(tr_path):
            self.skipTest("real-status trace not archived")
        trace = _json.load(open(tr_path))
        blob = open(os.path.join(ROOT, "results", "2026-11-23-onboard", "02-conv3x3-relu",
                                 "model.rknn"), "rb").read()
        asm, _, _, _ = mc.build(trace, CODE_SUB, gate=False, vector=False, diagnose=True,
                                scratch_sub=CODE_SUB + SCRATCH_OFF)
        prog = mc.assemble(asm, CODE_SUB)
        sub = trace["header"]["sub_base"]
        image = bytearray(blob[sub:]) + bytearray(0x40000)
        image[CODE_SUB:CODE_SUB + len(prog)] = prog
        td = tempfile.mkdtemp()
        text = base.disassemble_llvm(bytes(image[CODE_SUB:CODE_SUB + len(prog)]), CODE_SUB, td)
        insns, _ = base.parse_llvm(text)
        e = emu.Emu(bytes(image), CODE_SUB, 8_000_000, {i["pc"]: i for i in insns})
        e.csr_done_seq = [0]
        ep = trace["header"]["exec_params_sub"]
        e.dev.update({0x4: 0x00030067, ep + 0x0: 0x45584D44, ep + 0x4: 0,
                      ep + 0x8: 0x01110000, ep + 0x50: 1,
                      ep + 0x88: 0x02220000, ep + 0x90: 0x03330000, ep + 0x10: 0x04440000})
        prev = same = 0
        while e.steps < 8_000_000:
            if not e.step():
                break
            if e.pc == prev:
                same += 1
                if same > 3:
                    break
            else:
                same = 0
            prev = e.pc
        flat = []
        for t in e.trace:
            if t["kind"] == "w":
                flat.append((t["addr"], t["value"]))
            elif t["kind"] == "v":
                for k, w in enumerate(t["words"]):
                    flat.append((t["addr"] + 4 * k, w))
        self.assertEqual(sum(1 for a, v in flat if a == 0xFFF00040), 5,
                         "PC+0x40 must appear exactly as often as the trace has it")
        self.assertEqual(sum(1 for a, v in flat if a == 0xFFF00804), 5,
                         "PC+0x804 must appear exactly as often as the trace has it")

    def test_scratch_is_explicitly_zeroed_before_use(self):
        """No field may depend on whatever the runtime left in memory."""
        prog = self._build(200_000)
        rec, e, writes = self._run(prog, [CPSR_IDLE])
        # raw_gate / ep78 / ep80 / zero are untouched by the injected environment
        self._assert(rec, ep78=0, ep80=0, zero=0)


if __name__ == "__main__":
    unittest.main()
