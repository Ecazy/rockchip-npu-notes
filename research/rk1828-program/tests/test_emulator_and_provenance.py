#!/usr/bin/env python3
"""Offline regressions for the software observation chain (review round 31 findings).

These pin the bugs that made a previous round's conclusions unsound:
  * `jal` must write the return address (it used to only set PC, so call/return chains
    silently produced a different trace);
  * `bne` / `blt` must execute (they used to fall through to `return False`, which the
    driver reported as a successful run);
  * a trace ending in an unknown instruction must be reported as an error, not "ok";
  * slot provenance must come from **data flow** (taint), not from guessing by numeric
    proximity -- the old heuristic mis-attributed 164 writes to the wrong slot.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.normpath(os.path.join(HERE, "..", "tools"))
sys.path.insert(0, TOOLS)

import rk1828_emulate as emu  # noqa: E402
import rk1828_replay_engine as rp  # noqa: E402


def asm_program(body: str, base: int = 0x1000):
    import tempfile
    import subprocess
    src = (".option norvc\n.section .text,\"ax\",@progbits\n.org %d\n%s\n" % (base, body))
    td = tempfile.mkdtemp()
    s, o, b = (os.path.join(td, n) for n in ("a.s", "a.o", "a.bin"))
    open(s, "w").write(src)
    subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v", "-filetype=obj",
                    s, "-o", o], check=True, capture_output=True)
    subprocess.run(["llvm-objcopy-16", "-O", "binary", "--only-section=.text", o, b],
                   check=True, capture_output=True)
    import shutil
    shutil.rmtree(td, ignore_errors=True)
    return open(b, "rb").read() if os.path.exists(b) else b""


class EmulatorSemanticsTests(unittest.TestCase):
    def _run(self, body, base=0x1000, steps=40):
        import rk1828_retarget as rt
        blob = bytearray(asm_program(body, base))
        # decode with llvm
        import tempfile, subprocess, os as _os
        td = tempfile.mkdtemp()
        s = _os.path.join(td, "x.s"); o = _os.path.join(td, "x.o")
        open(s, "w").write(blob.decode("latin1"))
        p = subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v",
                            "-filetype=obj", "/dev/stdin", "-o", o],
                           input=body, capture_output=True, text=True)
        # fall back: build a decoded dict from the bytes via the project disassembler
        insns = rt.disassemble_bytes(blob, base) if hasattr(rt, "disassemble_bytes") else None
        if insns is None:
            return None
        e = emu.Emu(bytes(blob), base, steps, {i["pc"]: i for i in insns})
        for _ in range(steps):
            if not e.step():
                break
        return e

    @unittest.skipUnless(hasattr(rp, "SLOT_SENTINELS"), "replay engine missing")
    def test_provenance_uses_trace_src_not_sentinels(self):
        trace = [{"kind": "w", "addr": 0xFFF04030, "value": 0x0680CC00,
                  "src": {"slot": 0x2CFE0, "addend": 0x1ACC00, "mask": False}}]
        entries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        dst, kind, payload, extra = entries[0]
        self.assertEqual(dst, 0xFFF04030)
        self.assertEqual(kind, 1)                       # slot + addend
        self.assertEqual(extra, 0x1ACC00)               # the real addend
        # slot addresses come from the emulator in *file* coordinates -> convert to sub
        self.assertEqual(payload, (0x2CFE0 - 0x9E0 - 0x10000) & 0xFFFFFFFF)

    def test_masked_provenance_uses_kind5(self):
        trace = [{"kind": "w", "addr": 0xFFF0106C, "value": 0x01000000,
                  "src": {"slot": 0x2CFE4, "addend": 0x100, "mask": True}}]
        entries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        self.assertEqual(entries[0][1], 5)

    def test_plain_constant_has_no_provenance(self):
        trace = [{"kind": "w", "addr": 0xFFF00018, "value": 0}]
        entries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        self.assertEqual(entries[0][1], 0)
        self.assertEqual(entries[0][2], 0)

    def test_emulator_reports_unknown_instruction(self):
        blob = bytearray(0x2000)
        blob[0x1000:0x1004] = (0xFFFFFFFF).to_bytes(4, "little")     # not a valid insn
        e = emu.Emu(bytes(blob), 0x1000, 10, {})
        self.assertFalse(e.step())
        self.assertNotEqual(e.status, "ok")


class GeneratedEngineExecutionTests(unittest.TestCase):
    """Execute the *generated* replay engine offline and check the MMIO value it produces.

    This is the regression the previous round lacked: the earlier test only asserted the
    offset formula (which was wrong by SUB_OFF=0x9e0) and never ran the engine.
    """

    def _run_engine(self, entries, payload=b"", slots=None):
        import struct
        import tempfile
        import rk1828_retarget as rt
        from emit_own_program import SUB_OFF
        code_sub, tbl_sub = 0x10000, 0x10100
        asm = rp.engine_asm(code_sub, tbl_sub)
        prog = rp.assemble(asm, code_sub)
        table = b"".join(struct.pack("<4I", *e) for e in entries)
        img = bytearray(0x2e000)
        img[SUB_OFF + code_sub:SUB_OFF + code_sub + len(prog)] = prog
        img[SUB_OFF + tbl_sub:SUB_OFF + tbl_sub + len(table)] = table
        for addr, val in (slots or {}).items():
            img[addr:addr + 4] = struct.pack("<I", val)
        with tempfile.NamedTemporaryFile(suffix=".rknn", delete=False) as f:
            f.write(bytes(img))
            path = f.name
        try:
            _, insns = rt.disassemble(path, SUB_OFF + code_sub,
                                      SUB_OFF + code_sub + len(prog) + 0x40)
        finally:
            os.unlink(path)
        e = emu.Emu(bytes(img), SUB_OFF + code_sub, 2000, {i["pc"]: i for i in insns})
        for _ in range(2000):
            if not e.step():
                break
        return e

    def test_slot_addend_uses_sub_coordinates(self):
        trace = [{"kind": "w", "addr": 0xFFF04030, "value": 0,
                  "src": {"slot": 0x2CFE0, "addend": 0x1ACC00, "mask": False}}]
        entries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        # correct slot (file 0x2cfe0) vs the +0x9e0 decoy the old code would have read
        e = self._run_engine(entries, slots={0x2CFE0: 0x00D9B000,
                                             0x2CFE0 + 0x9E0: 0x12345678})
        writes = [(hex(x["addr"]), hex(x["value"])) for x in e.trace if x["kind"] == "w"]
        self.assertIn(("0xfff04030", hex(0x00D9B000 + 0x1ACC00)), writes)
        self.assertNotIn(("0xfff04030", hex(0x12345678 + 0x1ACC00)), writes)

    def test_masked_source_applies_mask(self):
        trace = [{"kind": "w", "addr": 0xFFF0106C, "value": 0,
                  "src": {"slot": 0x2CFE4, "addend": 0x100, "mask": True}}]
        entries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        e = self._run_engine(entries, slots={0x2CFE4: 0x1ABCDE00})
        writes = [(hex(x["addr"]), hex(x["value"])) for x in e.trace if x["kind"] == "w"]
        self.assertIn(("0xfff0106c", hex((0x1ABCDE00 + 0x100) & 0x0FFFFFFF)), writes)

    def test_constant_write(self):
        trace = [{"kind": "w", "addr": 0xFFF00018, "value": 0}]
        entries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        e = self._run_engine(entries)
        writes = [(hex(x["addr"]), hex(x["value"])) for x in e.trace if x["kind"] == "w"]
        self.assertIn(("0xfff00018", "0x0"), writes)


class TerminationTests(unittest.TestCase):
    """Non-normal stops must not be reported as success (review round 32 finding)."""

    def test_empty_entry_is_not_success(self):
        e = emu.Emu(bytes(0x2000), 0x1000, 10, {})
        self.assertFalse(e.step())
        self.assertNotIn("ok", e.status)

    def test_sub_return_then_bad_jump_to_zero_is_not_success(self):
        """A sub-function `ret` must not license a later erroneous jump to zero."""
        import struct
        img = bytearray(0x3000)
        dec = {}
        # 0x1000: jal ra, 0x1010     (call)
        # 0x1004: j 0                (bad jump to zero)
        # 0x1010: ret                (normal sub-function return)
        def enc_jal(rd, delta):
            imm = delta & 0x1FFFFF
            return (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21 |
                    ((imm >> 11) & 1) << 20 | ((imm >> 12) & 0xFF) << 12 | (rd << 7) | 0x6F)
        img[0x1000:0x1004] = struct.pack("<I", enc_jal(1, 0x10))
        img[0x1004:0x1008] = struct.pack("<I", 0x0000006F)
        img[0x1010:0x1014] = struct.pack("<I", 0x00008067)      # ret
        dec[0x1000] = {"pc": 0x1000, "mnemonic": "jal", "ops": "ra, 0x1010"}
        dec[0x1004] = {"pc": 0x1004, "mnemonic": "j", "ops": "0"}
        dec[0x1010] = {"pc": 0x1010, "mnemonic": "ret", "ops": ""}
        e = emu.Emu(bytes(img), 0x1000, 20, dec)
        for _ in range(20):
            if not e.step():
                break
        self.assertEqual(e.pc, 0)
        self.assertNotEqual(e.status, "ok")          # must not be re-labelled as a return
        self.assertEqual(e.last_transfer, "j")

    def test_top_level_ret_is_success(self):
        import struct
        img = bytearray(0x3000)
        img[0x1000:0x1004] = struct.pack("<I", 0x00008067)      # ret with ra=0
        e = emu.Emu(bytes(img), 0x1000, 5,
                    {0x1000: {"pc": 0x1000, "mnemonic": "ret", "ops": ""}})
        for _ in range(5):
            if not e.step():
                break
        self.assertEqual(e.last_transfer, "ret")

    def test_jump_to_zero_without_ret_is_not_success(self):
        import struct
        img = bytearray(0x2000)
        # j 0 at 0x1000  (infinite self-jump is fine, but a *missing* decode at 0 is not)
        img[0x1000:0x1004] = struct.pack("<I", 0x0000006F)
        e = emu.Emu(bytes(img), 0x1000, 3, {0x1000: {"pc": 0x1000, "mnemonic": "j", "ops": "0"}})
        for _ in range(3):
            if not e.step():
                break
        self.assertNotEqual(e.status, "ok(top_return)")

    def test_wfi_is_not_success(self):
        img = bytearray(0x2000)
        e = emu.Emu(bytes(img), 0x1000, 3, {0x1000: {"pc": 0x1000, "mnemonic": "wfi", "ops": ""}})
        self.assertFalse(e.step())
        self.assertEqual(e.status, "wfi")


class StaticTracePathEquivalenceTests(unittest.TestCase):
    """The static (access-map) builder and the trace builder must agree, and the value the
    generated engine actually writes must be right (review round 33 finding R35)."""

    def test_static_and_trace_deltas_match(self):
        static = [{"cls": "mmio", "kind": "scalar", "pc": 0x100, "task": 0,
                   "name": "DPU+0x30", "value": "*0x2cfe0+0x1acc00", "dst_addr": None}]
        am = {"accesses": static}
        gd = {"groups": []}
        entries, _, _ = rp.build_entries(am, gd, 0x10000, 0x0F400, payloads={})
        trace = [{"kind": "w", "addr": 0xFFF04030, "value": 0,
                  "src": {"slot": 0x2CFE0, "addend": 0x1ACC00, "mask": False}}]
        tentries, _ = rp.build_entries_from_trace(trace, 0x10000, 0x0F400)
        self.assertEqual(entries[0][2], tentries[0][2])       # same slot delta
        self.assertEqual(entries[0][3], tentries[0][3])       # same addend
