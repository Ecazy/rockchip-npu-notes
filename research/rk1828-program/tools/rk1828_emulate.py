#!/usr/bin/env python3
"""Emulate the vendor command program to recover its *dynamic* MMIO write sequence.

Why this exists: the static access map groups writes by pc, but the program's control flow
does not follow address order (its completion tail sits elsewhere than its boot prologue).
Replaying a pc-sorted list hangs the hardware, which is exactly what happened.

The emulator runs the vendor RV32 program with a simplified device model:
  * image bytes are mapped at their **file** offsets (index == file offset), so a program
    built for that layout computes the addresses it expects;
  * MMIO writes (0xFFF00000..0xFFF20000) are recorded and dropped;
  * a read of CSR 0x7D0 (the completion poll) returns 0, i.e. "idle" -- we want the *order*
    of configuration writes, not the timing;
  * vector loads/stores are modelled with the length set by the last vset(v)li;
  * addresses below 0x1000 are answered from a fixed table: that is where the runtime's
    pre-filled `exec_params` block lands, and its contents are not in the file at all.

Every one of those simplifications is written into the output record (`assumptions`), and
the count of words the decoder could not decode is reported (`undecodable`).  Execution
never continues past an undecodable or unknown instruction, and no constant/taint is carried
across such a point.

Geometry (entry, code range, exec_params slots) is **derived from the container** (V1.2.0
boot_params: `NNRV` at `network_offset`, entry at +0x08, exec_params at +0x18), so any
container works, not just the one the constants were frozen on:

    entry        = network_offset + u32(network_offset + 0x08)
    command span = [network_offset + entry, network_offset + command_size)
    exec_params  = network_offset + u32(network_offset + 0x18)

`--geometry legacy` forces the frozen 2026-11-24 mobilenet_v2 numbers that used to be
hardcoded; `--geometry explicit` uses only what the command line says.  `--entry`,
`--code-start`, `--code-end` and `--slots` override individual pieces.

The output trace is what `rk1828_replay_engine.py` should replay: an ordered list of
(address, words) writes plus poll markers.

Usage:
  python3 rk1828_emulate.py --model m.rknn --out trace.json [--budget 20000000]
  python3 rk1828_emulate.py --model m.rknn --out trace.json --geometry legacy
  python3 rk1828_emulate.py --model m.rknn --out trace.json --entry 0xabe0 \\
      --code-start 0xabe0 --code-end 0xfabc --slots 0xa54=0x0,0xa58=0x2220000
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_command_scan as scan  # noqa: E402
from rk1828_io_slots import io_counts, io_slot_values

VLMAX_E32M8 = 32
MMIO_LO, MMIO_HI = 0xFFF00000, 0xFFF20000
CSR_DONE = 0x7D0
BOOT_MAGIC = b"NNRV"
ENTRY_FIELD = 0x08       # boot_params: entry_point, relative to the NNRV header
EXEC_PARAMS_FIELD = 0x18  # boot_params: exec_params block, relative to the NNRV header

# The exec_params fields the runtime fills in before the program starts (the file holds
# zeros).  Values are distinguishable sentinels -- the program only adds them -- and the
# offsets are the boot_params layout frozen in C-22.  core id stays 0 because the program
# indexes the per-core internal_addr table with it.
EXEC_PARAMS_SENTINELS = ((0x04, 0x00000000),    # core id (indexes internal_addr[])
                         (0x08, 0x02220000),    # const_addr
                         (0x10, 0x06660000),    # internal_addr[core 0]
                         (0x18, 0x06660000),    # internal_addr[core 1]
                         (0x50, 0x03330000),    # core_mask
                         (0x88, 0x04440000),    # io_addr[0]
                         (0x90, 0x05550000))    # io_addr[1]

# Frozen geometry of the 2026-11-24 mobilenet_v2 V1.2.0 image, kept for the archived traces
# and for containers that carry no boot_params header.  It is *not* a default assumption for
# a derivable container: 0x9e0 + 0xa200 = 0xabe0 and 0x9e0 + 0x80 = 0xa60 are exactly what
# `container_geometry` derives for that image.
LEGACY_ENTRY = 0xABE0
LEGACY_CODE = (0xABE0, 0xFABC)
LEGACY_EXEC_PARAMS = 0xA60

OK_STATUSES = ("ok", "self_loop", "ok(top_return)")


def sx32(v):
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


class VectorRegisters:
    def __init__(self, machine):
        self.machine = machine
        self.register_bytes = VLMAX_E32M8 * 4 // 8
        self.data = bytearray(32 * self.register_bytes)

    def region(self, name, count, element_bits):
        index = int(name.removeprefix("v"))
        start = index * self.register_bytes
        end = start + count * (element_bits // 8)
        if not 0 <= index < 32 or count < 0 or end > len(self.data):
            raise ValueError("vector register group out of bounds")
        return start, end

    def read(self, name, count=None, element_bits=None):
        count = self.machine.vl if count is None else count
        bits = self.machine.element_bits if element_bits is None else element_bits
        start, end = self.region(name, count, bits)
        width = bits // 8
        return [int.from_bytes(self.data[offset:offset + width], "little")
                for offset in range(start, end, width)]

    def write(self, name, values, element_bits=None):
        bits = self.machine.element_bits if element_bits is None else element_bits
        start, _ = self.region(name, len(values), bits)
        width = bits // 8
        mask = (1 << bits) - 1
        for index, value in enumerate(values):
            offset = start + index * width
            self.data[offset:offset + width] = (value & mask).to_bytes(width, "little")

    def get(self, name, default=None):
        return self.read(name)

    def __setitem__(self, name, values):
        self.write(name, values)

    def copy_register(self, destination, source):
        start, end = self.region(source, self.register_bytes, 8)
        target, target_end = self.region(destination, self.register_bytes, 8)
        self.data[target:target_end] = self.data[start:end]


class Emu:
    def __init__(self, image: bytes, entry: int, budget: int, decoded: dict):
        self.dec = decoded
        self.mem = bytearray(image)
        self.x = [0] * 32
        self.pc = entry
        self.budget = budget
        self.vl = 0
        self.element_bits = 32
        self.mask = []
        self.vregs = VectorRegisters(self)
        # provenance: reg index -> (slot_addr, addend, mask_flag).  Set when a register
        # receives a value loaded from the runtime slot area, so a later store can be
        # replayed as "slot + addend" instead of guessing from the numeric value.
        self.taint = {}
        self.runtime_slots = set()
        self.memory_taint = {}
        # modelled device/RAM window values: exec_params fields are runtime-filled, so we
        # substitute distinguishable sentinels to recover slot provenance downstream
        # exec_params is runtime-filled; sentinels let us recover "slot + addend" provenance.
        # 0xa70/0xa78 are the per-core internal_addr table entries (indexed by core id, see
        # the init's `slli a3,3; add a0,a0,a3; lw a0,16(a0)`).
        self.dev = {0x4: 0, 0x9FC: 0,
                    0xA64: 0x00000000, 0xA68: 0x02220000, 0xAB0: 0x03330000,
                    0xAE8: 0x04440000, 0xAF0: 0x05550000,
                    0xA70: 0x06660000, 0xA78: 0x06660000}
        # CSR 0x7d0 (the completion poll) reads 0 = "idle" by default.  A caller may inject
        # a return sequence to exercise the busy / fault branches; the last value repeats
        # once the sequence is exhausted.  Keep the default at 0 so existing traces and
        # tests are unchanged.
        self.csr_done_val = 0
        self.csr_done_seq = []
        self.trace = []
        self.steps = 0
        self.polls = 0
        self.status = "ok"          # ok | self_loop | missing_decode | unknown_insn | budget | wfi
        # what produced the *current* pc: "ret" / "j" / "jal" / "jalr" / a taken branch.
        # Only a jump to zero that came from a `ret` may be treated as a top-level return --
        # a sticky "saw a ret at some point" flag is not enough (a sub-function return
        # followed by a bad `j 0` would then look like success).
        self.last_transfer = None
        self.bad_pc = None
        # For a two-core diagnostic, low-window writes are shared state, not trace-only.
        # Single-core trace_sub keeps this False so existing traces are byte-identical.
        self.persist_low = False
        # Optional shared low-window state for a multi-core diagnostic (addresses 0/4 are
        # the inter-core barrier/id word; exec_params fields stay per-core).
        self.shared_dev = None
        self.shared_low_addr = frozenset((0, 4))
        # Sparse mapped segments for const/weight/internal memory diagnostics.
        self.mem_segments = []   # [(base, bytearray)]

    # --- memory -------------------------------------------------------------
    def load(self, addr: int, size=4, signed=False):
        addr &= 0xFFFFFFFF
        if addr < 0x1000:                     # low device window (image mapped at 0)
            self.trace.append({"kind": "r", "addr": addr})
            if self.shared_dev is not None and addr in self.shared_low_addr:
                return self.shared_dev.get(addr, 0)
            return self.dev.get(addr, 0)
        if MMIO_LO <= addr < MMIO_HI:
            return 0
        for b, buf in self.mem_segments:
            if b <= addr and addr + size <= b + len(buf):
                return int.from_bytes(buf[addr - b:addr - b + size], "little", signed=signed)
        if addr + size > len(self.mem):
            return 0
        return int.from_bytes(self.mem[addr:addr + size], "little", signed=signed)

    def store(self, addr: int, value: int, size=4, taint=None):
        addr &= 0xFFFFFFFF
        value &= (1 << (8 * size)) - 1
        if addr < 0x1000:                     # low device window (absolute, not image)
            self.trace.append({"kind": "w", "addr": addr, "value": value})
            if self.shared_dev is not None and addr in self.shared_low_addr:
                self.shared_dev[addr] = value
            elif self.persist_low:
                self.dev[addr] = value
            return
        if MMIO_LO <= addr < MMIO_HI:
            ev = {"kind": "w", "addr": addr, "value": value}
            if taint is not None:
                ev["src"] = {"slot": taint[0], "addend": taint[1], "mask": taint[2]}
            self.trace.append(ev)
            return
        for slot in range(addr - 3, addr + size):
            self.memory_taint.pop(slot, None)
        if size == 4 and taint is not None:
            self.memory_taint[addr] = taint
        for b, buf in self.mem_segments:
            if b <= addr and addr + size <= b + len(buf):
                buf[addr - b:addr - b + size] = value.to_bytes(size, "little")
                return
        if addr + size <= len(self.mem):
            self.mem[addr:addr + size] = value.to_bytes(size, "little")

    # --- helpers ------------------------------------------------------------
    def reg(self, name: str) -> int:
        name = name.strip()
        if name == "zero":
            return 0
        aliases = {"ra": 1, "sp": 2, "gp": 3, "tp": 4, "s0": 8, "fp": 8,
                   "s1": 9, "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15,
                   "a6": 16, "a7": 17, "s2": 18, "s3": 19, "s4": 20, "s5": 21,
                   "s6": 22, "s7": 23, "s8": 24, "s9": 25, "s10": 26, "s11": 27,
                   "t0": 5, "t1": 6, "t2": 7, "t3": 28, "t4": 29, "t5": 30, "t6": 31}
        if name in aliases:
            return aliases[name]
        raise KeyError(name)

    SLOT_LO, SLOT_HI = 0x2CFE0, 0x2CFF8
    MASK28 = 0x0FFFFFFF

    def load16(self, addr):
        word = self.load(addr & ~3)
        return (word >> (8 * (addr & 3))) & 0xFFFF

    def store16(self, addr, value):
        base = addr & ~3
        shift = 8 * (addr & 3)
        word = self.load(base)
        word = (word & ~(0xFFFF << shift)) | ((value & 0xFFFF) << shift)
        self.store(base, word)

    def setreg(self, name, value, taint=None):
        r = self.reg(name)
        if r:
            self.x[r] = value & 0xFFFFFFFF
            if taint is None:
                self.taint.pop(r, None)
            else:
                self.taint[r] = taint

    def get(self, name):
        return self.x[self.reg(name)]

    def set_vector_length(self, operands, immediate=False):
        element_bits = int(operands[2].removeprefix("e"))
        groups = {"mf8": (1, 8), "mf4": (1, 4), "mf2": (1, 2),
                  "m1": (1, 1), "m2": (2, 1), "m4": (4, 1), "m8": (8, 1)}
        numerator, denominator = groups[operands[3]]
        if element_bits not in (8, 16, 32, 64):
            raise ValueError("unsupported vector element width")
        maximum = VLMAX_E32M8 * 32 * numerator // (8 * element_bits * denominator)
        if maximum == 0:
            raise ValueError("unsupported vector type")
        if immediate:
            requested = int(operands[1], 0)
        elif operands[1] != "zero":
            requested = self.get(operands[1])
        else:
            requested = maximum if operands[0] != "zero" else self.vl
        self.vl = min(requested, maximum)
        self.element_bits = element_bits
        self.setreg(operands[0], self.vl)

    # --- execution ----------------------------------------------------------
    def step(self) -> bool:
        pc = self.pc
        dec = self.dec.get(pc)
        if dec is None:
            self.status, self.bad_pc = "missing_decode", pc
            return False
        if dec.get("unknown"):
            # the decoder produced no instruction for this word: stop, never guess
            self.status, self.bad_pc = "undecodable", pc
            return False
        mn, ops = dec["mnemonic"], [o.strip() for o in (dec["ops"] or "").split(",") if o.strip()]
        self.steps += 1
        nxt = pc + 4
        try:
            if mn == "lui":
                self.setreg(ops[0], int(ops[1], 0) << 12)
            elif mn == "auipc":
                self.setreg(ops[0], pc + (int(ops[1], 0) << 12))
            elif mn == "li":
                self.setreg(ops[0], int(ops[1], 0))
            elif mn == "mv":
                self.setreg(ops[0], self.get(ops[1]), self.taint.get(self.reg(ops[1])))
            elif mn == "nop":
                pass
            elif mn == "addi":
                t = self.taint.get(self.reg(ops[1]))
                self.setreg(ops[0], self.get(ops[1]) + int(ops[2], 0),
                            (t[0], t[1] + int(ops[2], 0), t[2]) if t else None)
            elif mn == "add":
                t1, t2 = self.taint.get(self.reg(ops[1])), self.taint.get(self.reg(ops[2]))
                if t1 and not t2:
                    tt = (t1[0], t1[1] + self.get(ops[2]), t1[2])
                elif t2 and not t1:
                    tt = (t2[0], t2[1] + self.get(ops[1]), t2[2])
                else:
                    tt = None
                self.setreg(ops[0], self.get(ops[1]) + self.get(ops[2]), tt)
            elif mn in ("mul", "mulh", "mulhu", "mulhsu", "div", "divu", "rem", "remu"):
                a = self.get(ops[1])
                b = self.get(ops[2])
                sa, sb = sx32(a), sx32(b)
                if mn == "mul":
                    v = (a * b) & 0xFFFFFFFF
                elif mn == "mulh":
                    v = ((sa * sb) >> 32) & 0xFFFFFFFF
                elif mn == "mulhu":
                    v = ((a * b) >> 32) & 0xFFFFFFFF
                elif mn == "mulhsu":
                    v = ((sa * b) >> 32) & 0xFFFFFFFF
                elif mn == "divu":
                    v = (a // b) & 0xFFFFFFFF if b else 0xFFFFFFFF
                elif mn == "remu":
                    v = (a % b) if b else a
                elif mn == "div":
                    if b == 0:
                        v = 0xFFFFFFFF
                    elif sa == -2 ** 31 and sb == -1:
                        v = a
                    else:
                        q = abs(sa) // abs(sb)
                        v = (-q if (sa < 0) != (sb < 0) else q) & 0xFFFFFFFF
                else:
                    if b == 0:
                        v = a
                    elif sa == -2 ** 31 and sb == -1:
                        v = 0
                    else:
                        r = abs(sa) % abs(sb)
                        v = (-r if sa < 0 else r) & 0xFFFFFFFF
                self.setreg(ops[0], v, None)
            elif mn == "and":
                t = self.taint.get(self.reg(ops[1]))
                mask = self.get(ops[2])
                if t and mask in (self.MASK28, 0x3FFFFFFF):
                    tt = (t[0], t[1], True)          # address masking, provenance kept
                else:
                    tt = None
                self.setreg(ops[0], self.get(ops[1]) & mask, tt)
            elif mn == "andi":
                self.setreg(ops[0], self.get(ops[1]) & int(ops[2], 0))
            elif mn == "ori":
                self.setreg(ops[0], self.get(ops[1]) | int(ops[2], 0))
            elif mn == "xori":
                self.setreg(ops[0], self.get(ops[1]) ^ int(ops[2], 0))
            elif mn == "slti":
                self.setreg(ops[0], 1 if sx32(self.get(ops[1])) < int(ops[2], 0) else 0)
            elif mn == "sltiu":
                self.setreg(ops[0], 1 if self.get(ops[1]) < (int(ops[2], 0) & 0xFFFFFFFF) else 0)
            elif mn == "srai":
                self.setreg(ops[0], sx32(self.get(ops[1])) >> int(ops[2], 0))
            elif mn == "slli":
                self.setreg(ops[0], self.get(ops[1]) << int(ops[2], 0))
            elif mn == "srli":
                self.setreg(ops[0], self.get(ops[1]) >> int(ops[2], 0))
            elif mn == "srl":
                self.setreg(ops[0], self.get(ops[1]) >> (self.get(ops[2]) & 31))
            elif mn == "sll":
                self.setreg(ops[0], (self.get(ops[1]) << (self.get(ops[2]) & 31)) & 0xFFFFFFFF)
            elif mn == "sra":
                self.setreg(ops[0], sx32(self.get(ops[1])) >> (self.get(ops[2]) & 31))
            elif mn == "xor":
                self.setreg(ops[0], self.get(ops[1]) ^ self.get(ops[2]))
            elif mn == "slt":
                self.setreg(ops[0], 1 if sx32(self.get(ops[1])) < sx32(self.get(ops[2])) else 0)
            elif mn == "sltu":
                self.setreg(ops[0], 1 if self.get(ops[1]) < self.get(ops[2]) else 0)
            elif mn == "or":
                self.setreg(ops[0], self.get(ops[1]) | self.get(ops[2]))
            elif mn == "sub":
                self.setreg(ops[0], self.get(ops[1]) - self.get(ops[2]))
            elif mn == "seqz":
                self.setreg(ops[0], 1 if self.get(ops[1]) == 0 else 0)
            elif mn == "lw":
                rd = ops[0]
                off, base = split_mem(ops[1])
                addr = (self.get(base) + off) & 0xFFFFFFFF
                taint = ((addr, 0, False) if addr in self.runtime_slots or
                         self.SLOT_LO <= addr <= self.SLOT_HI else self.memory_taint.get(addr))
                self.setreg(rd, self.load(addr), taint)
            elif mn in ("lh", "lhu"):
                rd = ops[0]
                off, base = split_mem(ops[1])
                addr = (self.get(base) + off) & 0xFFFFFFFF
                self.setreg(rd, self.load(addr, size=2, signed=(mn == "lh")))
            elif mn == "lbu":
                rd = ops[0]
                off, base = split_mem(ops[1])
                addr = (self.get(base) + off) & 0xFFFFFFFF
                self.setreg(rd, self.load(addr, size=1, signed=False))
            elif mn == "sw":
                rs = ops[0]
                off, base = split_mem(ops[1])
                addr = (self.get(base) + off) & 0xFFFFFFFF
                self.store(addr, self.get(rs), taint=self.taint.get(self.reg(rs)))
            elif mn == "sh":
                rs = ops[0]
                off, base = split_mem(ops[1])
                addr = (self.get(base) + off) & 0xFFFFFFFF
                self.store(addr, self.get(rs), size=2)
            elif mn == "sb":
                rs = ops[0]
                off, base = split_mem(ops[1])
                addr = (self.get(base) + off) & 0xFFFFFFFF
                self.store(addr, self.get(rs), size=1)
            elif mn in ("beqz", "bnez", "beq", "bne", "blt", "bge", "bltu", "bgeu", "blez", "bgtz", "bltz", "bgez"):
                if mn == "beqz":
                    take = self.get(ops[0]) == 0
                elif mn == "bnez":
                    take = self.get(ops[0]) != 0
                elif mn == "beq":
                    take = self.get(ops[0]) == self.get(ops[1])
                elif mn == "bne":
                    take = self.get(ops[0]) != self.get(ops[1])
                elif mn == "blt":
                    take = sx32(self.get(ops[0])) < sx32(self.get(ops[1]))
                elif mn == "bge":
                    take = sx32(self.get(ops[0])) >= sx32(self.get(ops[1]))
                elif mn == "bltu":
                    take = self.get(ops[0]) < self.get(ops[1])
                elif mn == "blez":
                    take = sx32(self.get(ops[0])) <= 0
                elif mn == "bgtz":
                    take = sx32(self.get(ops[0])) > 0
                elif mn == "bltz":
                    take = sx32(self.get(ops[0])) < 0
                elif mn == "bgez":
                    take = sx32(self.get(ops[0])) >= 0
                else:
                    take = self.get(ops[0]) >= self.get(ops[1])
                target = int(ops[-1].split()[0], 0)
                if take:
                    self.last_transfer = mn
                    nxt = target
            elif mn == "j":
                self.last_transfer = "j"
                nxt = int(ops[0].split()[0], 0)
            elif mn == "jal":
                self.last_transfer = "jal"
                if len(ops) == 1:                      # jal target  (rd = ra)
                    self.setreg("ra", pc + 4)
                    nxt = int(ops[0].split()[0], 0)
                else:                                  # jal rd, target
                    self.setreg(ops[0], pc + 4)
                    nxt = int(ops[1].split()[0], 0)
            elif mn == "ret":
                self.last_transfer = "ret"
                nxt = self.x[1]                     # jalr x0, 0(ra)
            elif mn == "jalr":
                if len(ops) == 1:                   # jalr off(rs)
                    off, base = split_mem(ops[0]); rd = "ra"
                elif len(ops) == 2:                 # jalr rd, off(rs)
                    rd = ops[0]; off, base = split_mem(ops[1])
                else:                               # jalr rd, rs, imm
                    rd, base, off = ops[0], ops[1], int(ops[2], 0)
                target = (self.get(base) + off) & ~1
                self.setreg(rd, pc + 4)
                self.last_transfer = "jalr"
                nxt = target
            elif mn == "csrr":
                self.polls += 1
                self.trace.append({"kind": "poll", "addr": CSR_DONE})
                if self.csr_done_seq:
                    v = self.csr_done_seq[min(self.polls - 1, len(self.csr_done_seq) - 1)]
                else:
                    v = self.csr_done_val
                self.setreg(ops[0], v)
            elif mn == "wfi":
                self.status = "wfi"
                return False
            elif mn == "vsetvli":
                self.set_vector_length(ops)
            elif mn == "vsetivli":
                self.set_vector_length(ops, immediate=True)
            elif mn == "vle32.v":
                addr = self.get(ops[1].strip("()"))
                self.vregs.write(ops[0], [self.load(addr + 4 * i) for i in range(self.vl)], 32)
            elif mn == "vse32.v":
                addr = self.get(ops[1].strip("()"))
                words = self.vregs.read(ops[0], element_bits=32)
                if MMIO_LO <= addr < MMIO_HI:
                    self.trace.append({"kind": "v", "addr": addr, "words": words})
                else:
                    for i, w in enumerate(words):
                        self.store(addr + 4 * i, w)
            elif mn in ("vmseq.vx", "vmsne.vx", "vmslt.vx", "vmsle.vx", "vmsgt.vx", "vmsge.vx"):
                src = self.vregs.get(ops[1], [0] * self.vl)
                k = self.get(ops[2])
                fn = {"vmseq.vx": lambda a: a == k, "vmsne.vx": lambda a: a != k,
                      "vmslt.vx": lambda a: a < k, "vmsle.vx": lambda a: a <= k,
                      "vmsgt.vx": lambda a: a > k, "vmsge.vx": lambda a: a >= k}[mn]
                self.mask = [1 if fn(a) else 0 for a in src]
                self.vregs[ops[0]] = list(self.mask)
            elif mn == "vfirst.m":
                self.setreg(ops[0], next((i for i, m in enumerate(self.mask or []) if m), -1) & 0xFFFFFFFF)
            elif mn == "vcpop.m":
                self.setreg(ops[0], sum(1 for m in (self.mask or []) if m))
            elif mn == "vmv.v.i":
                v = int(ops[1], 0)
                self.vregs[ops[0]] = [v] * max(self.vl, 1)
            elif mn == "vmv.v.v":
                self.vregs[ops[0]] = list(self.vregs.get(ops[1], [0] * self.vl))
            elif mn == "vrgather.vv":
                idx = self.vregs.get(ops[2], [0] * self.vl)
                src = self.vregs.get(ops[1], [0] * self.vl)
                self.vregs[ops[0]] = [(src[i] if i < len(src) else 0) for i in idx]
            elif mn == "vslide1down.vx":
                src = self.vregs.get(ops[1], [0] * self.vl)
                k = self.get(ops[2])
                self.vregs[ops[0]] = (src[1:] + [k])[:max(self.vl, 1)]
            elif mn == "vslide1up.vx":
                src = self.vregs.get(ops[1], [0] * self.vl)
                k = self.get(ops[2])
                self.vregs[ops[0]] = ([k] + src)[:max(self.vl, 1)]
            elif mn == "vmv1r.v":
                self.vregs.copy_register(ops[0], ops[1])
            elif mn == "vmv.x.s":
                value = self.vregs.read(ops[1], count=1)[0]
                sign = 1 << (self.element_bits - 1)
                self.setreg(ops[0], (value ^ sign) - sign)
            elif mn == "vmv.s.x":
                if self.vl:
                    self.vregs.write(ops[0], [self.get(ops[1])])
            elif mn in ("vadd.vx", "vsub.vx", "vmul.vx", "vand.vx", "vor.vx", "vxor.vx",
                        "vsll.vx", "vsrl.vx", "vsra.vx", "vmin.vx", "vmax.vx"):
                src = self.vregs.get(ops[1], [0] * self.vl)
                k = self.get(ops[2])
                fn = {"vadd.vx": lambda a, b: a + b, "vsub.vx": lambda a, b: a - b,
                      "vmul.vx": lambda a, b: a * b, "vand.vx": lambda a, b: a & b,
                      "vor.vx": lambda a, b: a | b, "vxor.vx": lambda a, b: a ^ b,
                      "vsll.vx": lambda a, b: a << (b & 31), "vsrl.vx": lambda a, b: a >> (b & 31),
                      "vsra.vx": lambda a, b: a >> (b & 31), "vmin.vx": min, "vmax.vx": max}[mn]
                self.vregs[ops[0]] = [fn(a, k) & 0xFFFFFFFF for a in src]
            elif mn in ("vsll.vi", "vsrl.vi", "vsra.vi"):
                src = self.vregs.get(ops[1], [0] * self.vl)
                k = int(ops[2], 0) & 31
                fn = {"vsll.vi": lambda a: a << k, "vsrl.vi": lambda a: a >> k,
                      "vsra.vi": lambda a: a >> k}[mn]
                self.vregs[ops[0]] = [fn(a) & 0xFFFFFFFF for a in src]
            elif mn in ("vle8.v",):
                addr = self.get(ops[1].strip("()"))
                words = []
                for i in range(self.vl):
                    words.append(self.load(addr + i) & 0xFF)
                self.vregs.write(ops[0], words, 8)
            elif mn in ("vse8.v",):
                addr = self.get(ops[1].strip("()"))
                words = self.vregs.read(ops[0], element_bits=8)
                if MMIO_LO <= addr < MMIO_HI:
                    self.trace.append({"kind": "v8", "addr": addr, "words": words})
                else:
                    for i, w in enumerate(words):
                        base = (addr + i) & ~3
                        shift = 8 * ((addr + i) & 3)
                        word = self.load(base)
                        self.store(base, (word & ~(0xFF << shift)) | ((w & 0xFF) << shift))
            elif mn == "vle16.v":
                # 16-bit element load: the SiLU/LUT path uses it to read a 256-entry table.
                addr = self.get(ops[1].strip("()"))
                self.vregs.write(ops[0], [self.load16(addr + 2 * i) for i in range(self.vl)], 16)
            elif mn == "vse16.v":
                addr = self.get(ops[1].strip("()"))
                words = self.vregs.read(ops[0], element_bits=16)
                if MMIO_LO <= addr < MMIO_HI:
                    self.trace.append({"kind": "v16", "addr": addr, "words": words})
                else:
                    for i, w in enumerate(words):
                        self.store16(addr + 2 * i, w)
            else:
                raise KeyError(mn)
        except KeyError:
            self.status, self.bad_pc = "unknown_insn:%s" % mn, pc
            return False
        except Exception:
            self.status, self.bad_pc = "error", pc
            return False
        self.pc = nxt & 0xFFFFFFFF
        return True


def split_mem(operand: str):
    """'12(sp)' -> (12, 'sp');  '(a0)' -> (0, 'a0')."""
    operand = operand.strip()
    if "(" not in operand:
        return 0, operand
    off, rest = operand.split("(", 1)
    return (int(off.strip(), 0) if off.strip() else 0), rest.rstrip(")").strip()


# --- container geometry ---------------------------------------------------------------
def boot_params(blob: bytes):
    """Decode the `NNRV` boot_params header, or None when the container carries none.

    All returned offsets are **file** offsets.  The NNRV position is the container's
    `network_offset`, so entry and exec_params are relative to it; the frozen 0xABE0 /
    0xA60 pair is exactly this derivation applied to the mobilenet_v2 image
    (0x9e0 + 0xa200 and 0x9e0 + 0x80).
    """
    pos = blob.find(BOOT_MAGIC)
    if pos < 0 or pos + 0x1C > len(blob):
        return None
    w = struct.unpack_from("<7I", blob, pos)
    return {"offset": pos, "version": w[1], "entry": w[2], "exec_type": w[5],
            "exec_params": w[6],
            "entry_file": pos + w[2], "exec_params_file": pos + w[6]}


def exec_params_slots(exec_params: int, io_count=2) -> dict:
    """The runtime-prefilled slots as file offsets -> sentinel value."""
    slots = {exec_params + off: val for off, val in EXEC_PARAMS_SENTINELS}
    for index, value in io_slot_values(io_count).items():
        if index >= 2:
            slots[exec_params + 0x88 + index * 8] = value
    return slots


def container_geometry(blob: bytes) -> dict:
    """Derive entry / command span / exec_params from a V1.2.0 container.

    Raises ValueError when the container cannot supply a coherent geometry -- the caller
    then falls back to the frozen numbers instead of guessing.
    """
    try:
        import rk1828_min_container as mc     # local import: the builder module is heavy
        layout = mc.top_layout_parse(blob)
    except (Exception, SystemExit) as exc:
        raise ValueError("container layout unreadable (%s)" % exc)
    hdr = boot_params(blob)
    if hdr is None:
        raise ValueError("no NNRV boot header")
    net, cmd = layout["network_offset"], layout["command_size"]
    if hdr["offset"] != net:
        raise ValueError("NNRV at file 0x%x but network_offset=0x%x"
                         % (hdr["offset"], net))
    entry, ep = hdr["entry_file"], hdr["exec_params_file"]
    end = min(net + cmd, len(blob))
    if entry < net or entry >= end or entry % 4:
        raise ValueError("boot entry 0x%x outside the command image [0x%x,0x%x)"
                         % (entry, net, end))
    input_count, output_count = io_counts(blob)
    slots = exec_params_slots(ep, input_count + output_count)
    if max(slots) + 4 > len(blob):
        raise ValueError("exec_params 0x%x runs past the file" % ep)
    return {"source": "container", "reason": None,
            "network_offset": net, "command_size": cmd,
            "header_offset": hdr["offset"], "version": hdr["version"],
            "exec_type": hdr["exec_type"], "entry": entry,
            "code": [entry, end], "exec_params": ep,
            "slots": slots, "io_count": input_count + output_count}


FROZEN_SLOTS = exec_params_slots(LEGACY_EXEC_PARAMS)


def legacy_geometry() -> dict:
    """The frozen 2026-11-24 mobilenet_v2 geometry this tool used to hardcode."""
    return {"source": "legacy", "reason": "frozen 2026-11-24 mobilenet_v2 geometry",
            "network_offset": None, "command_size": None, "header_offset": None,
            "version": None, "exec_type": None,
            "entry": LEGACY_ENTRY, "code": list(LEGACY_CODE),
            "exec_params": LEGACY_EXEC_PARAMS,
            "slots": exec_params_slots(LEGACY_EXEC_PARAMS)}


def resolve_geometry(blob: bytes, mode: str = "auto") -> dict:
    """auto: derive, falling back to the frozen numbers; legacy: frozen; explicit: none."""
    if mode == "legacy":
        geo = legacy_geometry()
        geo["reason"] = "forced by --geometry legacy"
        return geo
    if mode == "explicit":
        return {"source": "explicit", "reason": "--geometry explicit, geometry from args",
                "network_offset": None, "command_size": None, "header_offset": None,
                "version": None, "exec_type": None, "entry": None, "code": None,
                "exec_params": None, "slots": {}}
    try:
        return container_geometry(blob)
    except ValueError as exc:
        geo = legacy_geometry()
        geo["reason"] = "%s; fell back to the frozen 2026-11-24 geometry" % exc
        return geo


def disassemble_window(blob: bytes, start: int, end: int):
    """Linear-sweep decode of blob[start:end); pcs stay in file coordinates."""
    if end <= start:
        raise ValueError("empty code window [0x%x,0x%x)" % (start, end))
    with tempfile.TemporaryDirectory() as td:
        text = scan.disassemble_llvm(blob[start:end], start, td)
    return scan.parse_llvm(text)


def run_program(image: bytes, entry: int, decoded: dict, budget: int,
                slots=None, csr_seq=None, dev0x04=None) -> "Emu":
    """Run until the program stops, the budget runs out, or it self-loops."""
    e = Emu(image, entry, budget, decoded)
    if slots:
        e.dev.update(slots)        # reads below 0x1000 are answered from here
    if dev0x04 is not None:
        # device register 0x04 is a MODEL constant.  The default 0 is what the elementwise
        # traces were taken with; rk1828_emit_minconv's self-check and the 2026-11-24 conv
        # traces assume 0x00030067, because the vendor stores 0x04 >> 16 into the
        # low-window word 0x70.  --dev-0x04 makes that choice explicit instead of implicit.
        e.dev[0x4] = dev0x04
    if csr_seq:
        e.csr_done_seq = list(csr_seq)
    prev, same = None, 0
    while e.steps < budget:
        if not e.step():
            break
        if e.pc == prev:
            same += 1
            if same > 3:            # self-loop = program finished
                break
        else:
            same = 0
        prev = e.pc
    # A jump to address 0 only counts as a normal end if a `ret` actually produced it;
    # an entry point of 0 or a bare `j 0` must NOT be reported as success.
    if e.status == "missing_decode" and e.bad_pc == 0:
        e.status = ("ok(top_return)" if e.last_transfer == "ret"
                    else "error(zero_pc_without_ret:%s)" % e.last_transfer)
    if e.steps >= budget and e.status == "ok":
        e.status = "budget"
    return e


def assumptions(slots: dict, csr_seq, undecodable: int, image_pad: int) -> dict:
    """What the model leaves out -- recorded in every record, never implied."""
    return {
        "scope": "offline model of the vendor RV32 program; a clean run proves the record "
                 "layout and the write order only, never that hardware executed or that the "
                 "numbers are right",
        "coordinates": "image mapped at file offsets (index == file offset)",
        "csr_0x7d0": ("injected returns %s, last value repeats"
                      % [hex(v) for v in csr_seq]) if csr_seq
                     else "returns 0 (idle) on every poll; no timing is modelled",
        "low_window_lt_0x1000": "answered from the fixed table below plus Emu's built-in "
                                "defaults; the image bytes are not consulted there",
        "exec_params_sentinels": {hex(a): hex(v) for a, v in sorted(slots.items())},
        "builtin_low_window_defaults": (
            "identical to the exec_params sentinels above"
            if set(slots) == set(FROZEN_SLOTS) else
            {hex(a): hex(v) for a, v in sorted(FROZEN_SLOTS.items())}),
        "vectors": "vset(v)li uses measured e32/m8 VLMAX=32, scaled by SEW/LMUL; "
                   "groups alias a shared 32-register byte array; loads/stores use the selected "
                   "length; timing and alignment faults unmodelled",
        "mmio": "writes in 0xFFF00000..0xFFF20000 are recorded then dropped; MMIO reads "
                "return 0",
        "past_image_end": ("stores dropped, loads return 0 (no runtime arena modelled)"
                           if not image_pad else
                           "image padded with %d zero bytes before the run" % image_pad),
        "unknown_flow": "execution stops at an undecodable or unknown instruction and no "
                        "constant/slot taint is propagated across it",
        "undecodable_words_in_window": undecodable,
    }


def build_trace(model, *, geometry="auto", entry=None, code_start=None, code_end=None,
                slots=None, image_pad=0, budget=5_000_000, csr_seq=None,
                dev0x04=None) -> dict:
    """Emulate one container and return its trace record."""
    with open(model, "rb") as f:
        blob = f.read()
    geo = resolve_geometry(blob, geometry)
    ent = geo["entry"] if entry is None else int(entry, 0) if isinstance(entry, str) else entry
    if ent is None:
        raise SystemExit("--geometry explicit needs --entry")
    start = code_start if code_start is not None else ent
    if isinstance(start, str):
        start = int(start, 0)
    if code_end is not None:
        end = int(code_end, 0) if isinstance(code_end, str) else code_end
    else:
        end = geo["code"][1] if geo["code"] else len(blob)
    end = min(end, len(blob))
    if not 0 <= start < end:
        raise SystemExit("code window [0x%x,0x%x) is empty" % (start, end))
    sentinel = geo["slots"] if slots is None else slots
    insns, undecodable = disassemble_window(blob, start, end)
    decoded = {i["pc"]: i for i in insns}
    image = bytearray(blob) + bytearray(image_pad)
    for addr, val in sentinel.items():            # inert below 0x1000, used above it
        if addr >= 0 and addr + 4 <= len(image):
            image[addr:addr + 4] = val.to_bytes(4, "little")
    e = run_program(bytes(image), ent, decoded, budget, sentinel, csr_seq, dev0x04)
    return {"model": os.path.abspath(model), "entry": "0x%x" % ent,
            "steps": e.steps, "polls": e.polls, "writes": len(e.trace),
            "stopped_at": hex(e.pc), "status": e.status,
            "bad_pc": hex(e.bad_pc) if e.bad_pc is not None else None,
            "geometry": {"source": geo["source"], "reason": geo["reason"],
                         "network_offset": _hex_or_none(geo["network_offset"]),
                         "command_size": geo["command_size"],
                         "header_offset": _hex_or_none(geo["header_offset"]),
                         "version": geo["version"], "exec_type": geo["exec_type"],
                         "code": [hex(start), hex(end)],
                         "exec_params": _hex_or_none(geo["exec_params"]),
                         "exec_params_overridden": slots is not None,
                         "image_base": "file offset (index == file offset)",
                         "image_pad": image_pad},
            "insns": len(insns), "undecodable": undecodable,
            "assumptions": _with_dev_model(
                assumptions(sentinel, csr_seq, undecodable, image_pad), dev0x04),
            "trace": e.trace}


def _with_dev_model(assumptions: dict, dev0x04) -> dict:
    """Record the device-model override, and nothing when there is none: a default run must
    stay byte-identical to the archived traces."""
    if dev0x04 is None:
        return assumptions
    out = dict(assumptions)
    out["device_0x04"] = ("modelled as %#x (overridden; the vendor stores 0x04 >> 16 into "
                          "the low-window word 0x70, and the default model reads 0)" % dev0x04)
    return out


def _hex_or_none(v):
    return None if v is None else hex(v)


def parse_slots(text: str) -> dict:
    """'0xa54=0x0,0xa58=0x2220000' -> {0xa54: 0, 0xa58: 0x2220000}; 'none' -> {}."""
    if not text or text.strip().lower() == "none":
        return {}
    out = {}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit("--slots item %r is not addr=value" % item)
        addr, val = item.split("=", 1)
        out[int(addr, 0)] = int(val, 0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--geometry", default="auto", choices=("auto", "legacy", "explicit"),
                    help="auto: derive from the container (falling back to the frozen "
                         "2026-11-24 geometry); legacy: frozen numbers only; explicit: only "
                         "what --entry/--code-*/--slots say")
    ap.add_argument("--entry", default=None, help="override the boot entry (file offset)")
    ap.add_argument("--code-start", default=None, help="override the decoded window start")
    ap.add_argument("--code-end", default=None, help="override the decoded window end")
    ap.add_argument("--slots", default=None,
                    help="comma list addr=value overriding the derived exec_params slots "
                         "('none' disables them)")
    ap.add_argument("--image-pad", default="0",
                    help="zero bytes appended past EOF (a runtime arena is larger than the "
                         "file; the frozen default models no arena)")
    ap.add_argument("--budget", type=int, default=5_000_000)
    ap.add_argument("--dev-0x04", dest="dev0x04", default=None,
                    help="model device register 0x04 as this value (default unchanged: 0).  "
                         "rk1828_emit_minconv's self-check and the 2026-11-24 conv traces "
                         "model it as 0x00030067, and the vendor stores 0x04 >> 16 into the "
                         "low-window word 0x70, so a trace and a program can only be "
                         "compared under the same model")
    ap.add_argument("--csr-seq", default=None,
                    help="comma list of CSR 0x7d0 returns to inject; default idle (0)")
    a = ap.parse_args()
    num = lambda s: None if s is None else int(s, 0)          # noqa: E731
    rec = build_trace(a.model, geometry=a.geometry, entry=num(a.entry),
                      code_start=num(a.code_start), code_end=num(a.code_end),
                      slots=None if a.slots is None else parse_slots(a.slots),
                      image_pad=num(a.image_pad), budget=a.budget,
                      csr_seq=[int(x, 0) for x in a.csr_seq.split(",")] if a.csr_seq else None,
                      dev0x04=None if a.dev0x04 is None else int(a.dev0x04, 0))
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    g = rec["geometry"]
    print("steps=%d polls=%d writes=%d stopped_at=%s status=%s"
          % (rec["steps"], rec["polls"], rec["writes"], rec["stopped_at"], rec["status"]))
    print("geometry=%s entry=%s code=[%s,%s) exec_params=%s undecodable=%d"
          % (g["source"], rec["entry"], g["code"][0], g["code"][1], g["exec_params"],
             rec["undecodable"]))
    # an abnormal termination must never look like success
    return 0 if rec["status"] in OK_STATUSES else 1


if __name__ == "__main__":
    raise SystemExit(main())
