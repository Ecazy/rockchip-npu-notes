#!/usr/bin/env python3
"""Regression: the 16-bit element ("LUT") events (--lutext) and same-address replay.

What this pins
--------------
RK1828's SiLU runs a second LUT program whose table is written as 16-bit elements: the vendor
emits one `vse16.v` burst per group into a constant MMIO window (40 halfwords per burst, always
the same address) and rewrites the neighbouring register thousands of times.  Two opt-in trace
kinds carry that write stream (see rk1828_emit_minconv.emit_body):

  * `v16` -- one `vle16.v` + `vse16.v` burst; element k lands at addr + 2k;
  * `w16` -- one scalar halfword store (`sh`).

Three properties are checked against the *emulated program*, not against prose:

  1. repeated writes to the SAME address are replayed in trace order, one event at a time --
     nothing is coalesced, reordered or dropped;
  2. a `v16` group reaches the device window as one instruction and as N halfwords in order;
  3. a trace write that follows the mailbox pair (0x1C / 0x20) is still emitted *after* that
     pair: those two writes belong to the epilogue, and owning them at the end of the program
     used to shift the whole tail of the write stream by two words ("#399 value 7 vs 5").

The default build (no --lutext) must not change by a single byte; that is pinned by sha256.

What this does NOT show
-----------------------
The emulator's device/CSR model is a model (see rk1828_emulate.py): a passing run proves the
emitted order and the halfword packing, never that the hardware programmed a real LUT.
"""
import hashlib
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

TRACE = os.path.join(ROOT, "results", "2026-11-24-minconv", "e43-blind20x14",
                     "trace-20x14-predicted.json")
MODEL = os.path.join(ROOT, "results", "2026-11-24-minconv", "e43-blind20x14",
                     "target", "model.rknn")
CODE_SUB = 0xA7F4
SCRATCH_SUB = CODE_SUB + 0x3000
# the default (no flag) program for this trace: it must never change under this feature
DEFAULT_SHA256 = "da5a843c122c932b3420c51b1a33de9a60b82dc14b18db9dd81a84813bcd0325"
LUT0, LUT_COL, LUT_AUX = 0xFFF04100, 0xFFF04104, 0xFFF04108


def _flat(events):
    """(addr, value) device-write stream, vector groups expanded element by element."""
    out = []
    for t in events:
        k = t["kind"]
        if k == "v":
            out += [(t["addr"] + 4 * i, w & 0xFFFFFFFF) for i, w in enumerate(t["words"])]
        elif k == "v16":
            out += [(t["addr"] + 2 * i, w & 0xFFFF) for i, w in enumerate(t["words"])]
        elif k == "w16":
            out.append((t["addr"], t["value"] & 0xFFFF))
        elif k == "w":
            out.append((t["addr"], t["value"] & 0xFFFFFFFF))
    return out


@unittest.skipUnless(os.path.exists(TRACE) and os.path.exists(MODEL),
                     "archived trace/model not present on this checkout")
class LuTextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = json.load(open(TRACE))
        cls.blob = open(MODEL, "rb").read()
        cls.sub = cls.trace["header"]["sub_base"]
        cls.ep = cls.trace["header"]["exec_params_sub"]

    # ---- trace fixture ----------------------------------------------------
    BURST40 = {"kind": "v16", "addr": LUT0, "words": [(i * 3 + 1) & 0xFFFF for i in range(40)]}
    BURST7 = {"kind": "v16", "addr": LUT0, "words": [i & 0xFFFF for i in range(7)]}
    COLUMN = [{"kind": "w", "addr": LUT_COL, "value": (i * 7 + 3) & 0xFFFF} for i in range(256)]
    AUX = {"kind": "w16", "addr": LUT_AUX, "value": 0xBEEF}

    def _lut_block(self, parts):
        """The LUT loading sequence of the vendor's SiLU program, piece by piece.

        COLUMN is 256 writes to ONE address -- the register the vendor rewrites for every
        table entry -- which is exactly what a coalescing replay would silently collapse.
        """
        out = []
        for p in parts:
            out += list({"burst40": [self.BURST40], "burst7": [self.BURST7],
                         "column": self.COLUMN, "aux": [self.AUX]}[p])
        return out

    def _trace(self, parts=("burst40", "column", "aux", "burst7"), where="before-epilogue"):
        """The archived trace with the LUT block spliced in, or appended to the very tail."""
        t = json.loads(json.dumps(self.trace))
        ev = list(t["trace"])
        block = self._lut_block(parts)
        if where == "tail":
            t["trace"] = ev + block
        else:
            # the vendor programs the LUT while it submits, i.e. BEFORE its mailbox pair
            i = next(i for i, e in enumerate(ev)
                     if e["kind"] == "w" and e["addr"] in (0x1C, 0x20))
            t["trace"] = ev[:i] + block + ev[i:]
        return t

    def _one_event(self, ev, lutext=True):
        t = json.loads(json.dumps(self.trace))
        i = next(i for i, e in enumerate(t["trace"])
                 if e["kind"] == "w" and e["addr"] in (0x1C, 0x20))
        t["trace"] = t["trace"][:i] + [ev] + t["trace"][i:]
        return t

    # ---- build / run ------------------------------------------------------
    def _build(self, trace, lutext=True):
        """Two passes: the payload must start after the real code (like main())."""
        kw = dict(gate=True, vector=False, scratch_sub=SCRATCH_SUB, lutext=lutext)
        asm, _, _, _ = mc.build(trace, CODE_SUB, emit_payload=False, **kw)
        code_len = len(mc.assemble(asm, CODE_SUB))
        payload_sub = (CODE_SUB + code_len + 7) & ~7
        self.assertLess(payload_sub, SCRATCH_SUB, "payload would run into the scratch block")
        asm, nw, plen, anchor = mc.build(trace, CODE_SUB, payload_sub=payload_sub, **kw)
        return asm, mc.assemble(asm, CODE_SUB), code_len, nw, plen, anchor

    def _run(self, prog, steps=2_000_000):
        image = bytearray(self.blob[self.sub:]) + bytearray(0x40000)
        image[CODE_SUB:CODE_SUB + len(prog)] = prog
        td = tempfile.mkdtemp()
        text = base.disassemble_llvm(bytes(image[CODE_SUB:CODE_SUB + len(prog)]),
                                     CODE_SUB, td)
        insns, _ = base.parse_llvm(text)
        e = emu.Emu(bytes(image), CODE_SUB, steps, {i["pc"]: i for i in insns})
        # the same runtime slot sentinels the trace was recorded with (rk1828_emit_minconv
        # .verify injects exactly these)
        e.dev.update({0x0004: 0x00030067, self.ep + 0x00: 0x45584D44, self.ep + 0x04: 0,
                      self.ep + 0x08: 0x01110000, self.ep + 0x50: 1,
                      self.ep + 0x88: 0x02220000, self.ep + 0x90: 0x03330000,
                      self.ep + 0x10: 0x04440000})
        prev, same = None, 0
        while e.steps < steps:
            if not e.step():
                break
            if e.pc == prev:
                same += 1
                if same > 3:            # the terminal self-loop
                    break
            else:
                same = 0
            prev = e.pc
        return e

    def _patched(self, prog):
        """The .rknn main() writes: program bytes at code_sub, entry retargeted."""
        blob = bytearray(self.blob)
        off = self.sub + CODE_SUB
        blob[off:off + len(prog)] = prog
        magic = bytes(blob).find(b"NNRV")
        ent_base = magic - self.sub
        struct.pack_into("<I", blob, magic + 0x08, CODE_SUB - ent_base)
        return bytes(blob)

    def _problems(self, prog, trace, code_len):
        return mc.verify(prog, self.blob, trace, CODE_SUB,
                         code_end=CODE_SUB + code_len,
                         expect_tail=CODE_SUB + code_len - 4)

    # ---- 1: same address, written many times -------------------------------
    def test_repeated_same_address_writes_replay_in_order(self):
        """256 writes to ONE address must reach the device 256 times, in trace order."""
        trace = self._trace(parts=("column",))
        asm, prog, code_len, _, _, _ = self._build(trace)
        problems = self._problems(prog, trace, code_len)
        self.assertEqual(problems, [], "self-check must accept repeated writes")

        e = self._run(prog)
        self.assertEqual(e.status, "ok", "the program must reach its terminal self-loop")
        ours, theirs = _flat(e.trace), _flat(trace["trace"])
        self.assertEqual(len(ours), len(theirs), "one device write per trace write")
        diffs = [(i, a, b) for i, (a, b) in enumerate(zip(ours, theirs)) if a != b]
        self.assertEqual(diffs, [], "the emulated write stream must match event by event")
        run = [v for a, v in ours if a == LUT_COL]
        self.assertEqual(run, [(i * 7 + 3) & 0xFFFF for i in range(256)],
                         "256 repeats, replayed in order, none coalesced or dropped")

    # ---- 2: writes that follow the mailbox pair ---------------------------
    def test_writes_after_the_mailbox_pair_keep_trace_order(self):
        """0x1C / 0x20 belong to the epilogue; a trace write after them stays after them.

        Before the fix the epilogue emitted that pair at the END of the program, so every
        trailing trace write moved in front of it and the whole tail shifted by two words
        (the observed "#399 value 7 vs 5").
        """
        trace = self._trace(where="tail")
        asm, prog, code_len, _, _, _ = self._build(trace)
        problems = self._problems(prog, trace, code_len)
        self.assertEqual(problems, [], "a tail-append must not shift the write stream")
        e = self._run(prog)
        ours, theirs = _flat(e.trace), _flat(trace["trace"])
        self.assertEqual(ours, theirs, "the epilogue pair must stay where the trace puts it")
        # the pair must still be followed by the LUT block, not preceded by it
        i_pair = [i for i, (a, v) in enumerate(ours) if a == 0x1C and v == 0]
        self.assertTrue(i_pair, "the epilogue still reports through 0x1C")
        self.assertGreater(len(ours) - i_pair[-1], 260,
                           "the trailing LUT writes must sit after the mailbox pair")

    # ---- 3: the 16-bit vector burst --------------------------------------
    def test_v16_burst_writes_each_halfword_in_order(self):
        """One vse16.v per group; element k lands at addr + 2k."""
        trace = self._trace(parts=("burst40", "burst7"))
        asm, prog, code_len, nw, plen, _ = self._build(trace)
        n16 = [e for e in trace["trace"] if e["kind"] == "v16"]
        self.assertEqual(asm.count("vse16.v"), len(n16), "one burst instruction per group")
        self.assertEqual(asm.count("vle16.v"), len(n16), "each burst is loaded from the payload")
        self.assertNotIn("sw    t1, 256(t5)", asm, "the burst must not expand into stores")
        self.assertEqual(plen, sum(4 * ((len(e["words"]) + 1) // 2) for e in n16),
                         "payload = whole words, an odd group padded by one halfword")

        ours = _flat(self._run(prog).trace)
        win = [(a, v) for a, v in ours if LUT0 <= a < LUT0 + 2 * 40]
        expect = [(ev["addr"] + 2 * k, w)
                  for ev in n16 for k, w in enumerate(ev["words"])]
        self.assertEqual(win, expect,
                         "every halfword must reach its own address, in group order")
        self.assertEqual(len(win), 40 + 7,
                         "the odd group writes exactly 7 elements, never a padded 8")

    def test_w16_is_one_scalar_halfword_store(self):
        trace = self._one_event({"kind": "w16", "addr": LUT_AUX, "value": 0xBEEF})
        asm, prog, code_len, _, _, _ = self._build(trace)
        self.assertEqual(self._problems(prog, trace, code_len), [])
        self.assertIn("sh    t1, 264(t5)", asm, "DPU+0x108 via the block base register")
        ours = [(a, v) for a, v in _flat(self._run(prog).trace) if a == LUT_AUX]
        self.assertEqual(ours, [(LUT_AUX, 0xBEEF)])

    # ---- 4: the default path is untouched --------------------------------
    def test_default_build_is_byte_identical(self):
        asm, prog, _, _, _, _ = self._build(self.trace, lutext=False)
        self.assertNotIn("v16", asm)
        self.assertEqual(hashlib.sha256(self._patched(prog)).hexdigest(), DEFAULT_SHA256,
                         "the default (no --lutext) program must stay byte-identical")

    # ---- 5: explicit rejection, never a silent truncation ----------------
    def test_16_bit_events_need_the_flag(self):
        for ev in ({"kind": "v16", "addr": LUT0, "words": [1, 2]},
                   {"kind": "w16", "addr": LUT_COL, "value": 1}):
            with self.assertRaises(SystemExit) as cm:
                self._build(self._one_event(ev), lutext=False)
            self.assertIn("--lutext", str(cm.exception))

    def test_out_of_model_16_bit_events_are_refused(self):
        bad = [
            {"kind": "v16", "addr": LUT0, "words": [1] * (mc.V16_VLMAX + 1)},   # > VLMAX
            {"kind": "v16", "addr": LUT0, "words": []},                          # empty
            {"kind": "v16", "addr": LUT0 + 2, "words": [1, 2]},                  # 2-aligned
            {"kind": "w16", "addr": LUT_COL + 2, "value": 1},                    # 2-aligned
            {"kind": "v16", "addr": 0x10000, "words": [1]},                      # not MMIO
            {"kind": "v16", "addr": LUT0, "words": [0x10000]},                    # > 16 bits
            {"kind": "w16", "addr": LUT_COL, "value": -1},                        # > 16 bits
        ]
        for ev in bad:
            with self.assertRaises(SystemExit, msg=repr(ev)):
                self._build(self._one_event(ev))

    # ---- 6: the self-check is not vacuous -------------------------------
    def test_verify_notices_a_wrong_halfword(self):
        trace = self._trace()
        asm, prog, code_len, _, _, _ = self._build(trace)
        self.assertEqual(self._problems(prog, trace, code_len), [])
        for e in trace["trace"]:
            if e["kind"] == "v16":
                e["words"][1] = (e["words"][1] + 1) & 0xFFFF
                break
        self.assertNotEqual(self._problems(prog, trace, code_len), [],
                            "a changed halfword must fail the self-check")


class InputControlWordTests(unittest.TestCase):
    """--input-capacity / --input-logical: the post-submit wait control words.

    The three control words (idle budget, first-poll delay, snapshot threshold) are the last
    12 bytes of the padded input tensor.  Hardcoding 9000/9004/9008 only works while the input
    carries <= 9000 B of data: with a 35840 B input the "budget" is read out of the middle of
    the tensor, the wait predicate stops terminating and the device reports ACK_FAIL.  These
    tests plant distinguishable values at BOTH placements and prove which one is read.
    """
    IO0, IO1 = 0x02220000, 0x03330000
    OUT_BYTES = 1120

    @classmethod
    def setUpClass(cls):
        cls.trace = json.load(open(TRACE))
        cls.blob = open(MODEL, "rb").read()
        cls.sub = cls.trace["header"]["sub_base"]
        cls.ep = cls.trace["header"]["exec_params_sub"]

    def _build(self, capacity=None, logical=None, code_sub=CODE_SUB):
        asm, nw, _, _ = mc.build(self.trace, code_sub, gate=True, vector=False,
                                 post_wait=True, diag_out_bytes=self.OUT_BYTES,
                                 scratch_sub=code_sub + 0x3000,
                                 input_capacity=capacity or 0, input_logical=logical or 0)
        return asm, mc.assemble(asm, code_sub)

    def _run(self, prog, capacity, ctl_values, steps=200_000, code_sub=CODE_SUB):
        image = bytearray(self.blob[self.sub:]) + bytearray(0x40000)
        image[code_sub:code_sub + len(prog)] = prog
        td = tempfile.mkdtemp()
        text = base.disassemble_llvm(bytes(image[code_sub:code_sub + len(prog)]),
                                     code_sub, td)
        insns, _ = base.parse_llvm(text)
        e = emu.Emu(bytes(image), code_sub, steps, {i["pc"]: i for i in insns})
        pad = bytearray(max(capacity, 9216) + 16)
        for off, val in ctl_values.items():
            struct.pack_into("<I", pad, off, val)
        e.mem_segments = [(self.IO0, pad)]
        e.dev.update({0x0004: 0x00030067, self.ep + 0x00: 0x45584D44, self.ep + 0x04: 0,
                      self.ep + 0x08: 0x01110000, self.ep + 0x50: 1,
                      self.ep + 0x88: self.IO0, self.ep + 0x90: self.IO1,
                      self.ep + 0x10: 0x04440000})
        prev, same = None, 0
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
        return e

    def _scratch(self, e, off, code_sub=CODE_SUB):
        return struct.unpack_from("<I", bytes(e.mem), code_sub + 0x3000 + off)[0]

    def test_control_words_follow_the_input_capacity(self):
        """K=64 geometry: 36096 B capacity, 35840 B of data -> 35880/35884/35888."""
        cap, logical = 36096, 35840
        ctl = mc.psw_ctl_offsets(cap)
        self.assertEqual(ctl, (35880, 35884, 35888))
        asm, prog = self._build(cap, logical)
        self.assertIn("    li    %s, %d" % (mc.R_T0, ctl[2]), asm)
        self.assertNotIn("    li    %s, %d" % (mc.R_T0, mc.PSW_IN_SNAPSHOT), asm,
                         "the fixed 9216 offsets must not be emitted any more")

        ts, tb = mc.PSW_IN_SNAPSHOT, mc.PSW_IN_BUDGET
        # distinguishable values in both placements: only the capacity-derived one may be used
        e = self._run(prog, cap, {ctl[2]: 7, ctl[0]: 5, ctl[1]: 0, ts: 9, tb: 99})
        self.assertEqual(self._scratch(e, mc.PSW_THRESH), 7,
                         "the snapshot threshold must be read at capacity-208")
        self.assertEqual(self._scratch(e, mc.PSW_BUDGET), 5,
                         "the idle budget must be read at capacity-216, never 9000")
        self.assertEqual(self._scratch(e, mc.PSW_STATUS), mc.DIAG_STATUS_IDLE,
                         "a bounded budget with only zero samples commits the idle verdict")
        self.assertEqual(e.status, "ok", "the program must reach its terminal self-loop")

    def test_first_poll_delay_is_read_at_the_new_offset(self):
        """The delay word only burns instructions, so measure them, both ways round."""
        cap, logical = 36096, 35840
        ctl = mc.psw_ctl_offsets(cap)
        asm, prog = self._build(cap, logical)
        self.assertIn("    li    %s, %d" % (mc.R_T0, ctl[1]), asm)
        # a small idle budget keeps the run finite: every sample is zero, so the wait commits
        # the idle verdict after a handful of poll iterations instead of spinning to the cap
        short = self._run(prog, cap, {ctl[1]: 0, mc.PSW_IN_DELAY: 600, ctl[0]: 30})
        long = self._run(prog, cap, {ctl[1]: 600, mc.PSW_IN_DELAY: 0, ctl[0]: 30})
        self.assertIn(short.status, emu.OK_STATUSES)
        self.assertIn(long.status, emu.OK_STATUSES)
        self.assertGreater(long.steps - short.steps, 500,
                           "600 must be re-read from the capacity-derived offset, not 9004")

    def test_control_words_may_not_overlap_the_data(self):
        """The placement is refused, not silently emitted, when it lands inside the data."""
        for cap, logical in ((36096, 36000), (9216, 9212), (36096, 35881)):
            with self.assertRaises(SystemExit, msg="%d/%d" % (cap, logical)) as cm:
                self._build(cap, logical)
            self.assertIn("overlap", str(cm.exception))
        # and the accepted geometry must not raise
        self._build(36096, 35840)

    def test_default_control_words_are_unchanged(self):
        """No flag -> 9000/9004/9008 and the same program as before this option existed."""
        asm, prog = self._build()
        self.assertEqual(mc.psw_ctl_offsets(mc.DEFAULT_INPUT_CAPACITY),
                         (mc.PSW_IN_BUDGET, mc.PSW_IN_DELAY, mc.PSW_IN_SNAPSHOT))
        self.assertEqual((mc.PSW_IN_BUDGET, mc.PSW_IN_DELAY, mc.PSW_IN_SNAPSHOT),
                         (9000, 9004, 9008))
        asm_explicit, prog_explicit = self._build(9216, 0)
        self.assertEqual(prog, prog_explicit,
                         "--input-capacity 9216 must be byte-identical to the default")


if __name__ == "__main__":
    unittest.main()
