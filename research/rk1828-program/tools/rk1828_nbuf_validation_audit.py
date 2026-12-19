#!/usr/bin/env python3
"""P2-D2/D3 disassembly, machine-code static audit, and offline execution audit.

Independent of `rk1828_raw_device.py` / `SimulatedRawBackend`: this module decodes
and executes the small RV32I subset used by the generated N0..N3 validation
images in a sparse DRAM + 384 KiB NBUF + minimal DDMA/DPU model.  It reports
separate per-case, per-scenario audit records and always marks
`hardware_verified=False`.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from rk1828_nbuf_validation_diagnostics import (
    ARG_BYTES,
    ARG_OFF_MAGIC,
    ARG_OFF_POLL_LIMIT,
    ARG_OFF_RESULT,
    ARG_OFF_SEED,
    ARG_OFF_SIZE,
    ARG_OFF_SRC,
    ARG_OFF_DST,
    ARG_OFF_SHADOW,
    ARG_OFF_OFFSET,
    CASE_CONFIG,
    CASE_IDS,
    DIAG_BYTES,
    GUARD_BYTES,
    GUARD_SENTINEL,
    NBUF_ADDR7_VALUE,
    NBUF_TOTAL_BYTES,
    NBUF_USABLE_BYTES,
    SHADOW_SENTINEL,
    DEFAULT_ADDR_SEL,
    DEFAULT_ADDR7,
    DEFAULT_AXI_SEL,
    check_artifact_independence,
    checksum_words,
    evaluate_diagnostic,
    pack_arg_block,
    pattern_bytes,
    repeated_word_bytes,
)
from rk1828_nbuf_validation_programs import (
    DDMA_ADDR7,
    DDMA_ADDR_SEL,
    DDMA_AXI_SEL,
    DDMA_BASE,
    DPU_DST,
    DPU_RDMA_SRC,
    ENTRY_OFF,
    GeneratedProgram,
    PC_COMPLETION,
    PC_KICK,
    generate_all,
    generate_case,
)

ALLOWED_GPRS = frozenset({0, 1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31})
GPR_NAMES = {
    0: "zero", 1: "ra", 5: "t0", 6: "t1", 7: "t2", 8: "s0", 9: "s1",
    10: "a0", 11: "a1", 12: "a2", 13: "a3", 14: "a4", 15: "a5", 16: "a6", 17: "a7",
    18: "s2", 19: "s3", 20: "s4", 21: "s5", 22: "s6", 23: "s7", 24: "s8", 25: "s9",
    26: "s10", 27: "s11", 28: "t3", 29: "t4", 30: "t5", 31: "t6",
}


def _find_tool(base: str) -> str:
    for name in (f"{base}-16", base, f"{base}-17", f"{base}-18"):
        p = shutil.which(name)
        if p:
            return p
    raise RuntimeError(f"required LLVM tool {base!r} not found")


def _sext(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def decode_insn(word: int, pc: int) -> dict[str, Any]:
    """Minimal independent RV32I(+Zicsr) decoder for the generated subset."""
    w = word & 0xFFFFFFFF
    if (w & 3) != 3:
        raise ValueError(f"compressed instruction 0x{w:08x} at 0x{pc:x}")
    op = w & 0x7F
    rd = (w >> 7) & 0x1F
    rs1 = (w >> 15) & 0x1F
    rs2 = (w >> 20) & 0x1F
    funct3 = (w >> 12) & 0x7
    funct7 = (w >> 25) & 0x7F
    ins = {
        "pc": pc, "word": w, "opcode": op, "rd": rd, "rs1": rs1, "rs2": rs2,
        "funct3": funct3, "funct7": funct7, "gprs": set(),
    }
    if op == 0x37:
        ins.update(mnem="lui", imm=w & 0xFFFFF000)
        ins["gprs"] = {rd}
    elif op == 0x17:
        ins.update(mnem="auipc", imm=w & 0xFFFFF000)
        ins["gprs"] = {rd}
    elif op == 0x13:
        imm = _sext(w >> 20, 12)
        if funct3 == 0:
            mnem = "addi"
        elif funct3 == 7:
            mnem = "andi"
        elif funct3 == 6:
            mnem = "ori"
        elif funct3 == 4:
            mnem = "xori"
        elif funct3 == 1 and funct7 == 0:
            mnem = "slli"; imm &= 0x1F
        elif funct3 == 5 and funct7 == 0:
            mnem = "srli"; imm &= 0x1F
        else:
            raise ValueError(f"unsupported OP-IMM 0x{w:08x} at 0x{pc:x}")
        ins.update(mnem=mnem, imm=imm)
        ins["gprs"] = {rd, rs1}
    elif op == 0x33:
        if funct7 == 0 and funct3 == 0:
            mnem = "add"
        elif funct7 == 0x20 and funct3 == 0:
            mnem = "sub"
        elif funct7 == 0 and funct3 == 4:
            mnem = "xor"
        elif funct7 == 0 and funct3 == 6:
            mnem = "or"
        elif funct7 == 0 and funct3 == 7:
            mnem = "and"
        else:
            raise ValueError(f"unsupported OP 0x{w:08x} at 0x{pc:x}")
        ins.update(mnem=mnem, imm=0)
        ins["gprs"] = {rd, rs1, rs2}
    elif op == 0x03:
        if funct3 != 2:
            raise ValueError(f"unsupported LOAD funct3={funct3} at 0x{pc:x}")
        ins.update(mnem="lw", imm=_sext(w >> 20, 12))
        ins["gprs"] = {rd, rs1}
    elif op == 0x23:
        if funct3 != 2:
            raise ValueError(f"unsupported STORE funct3={funct3} at 0x{pc:x}")
        imm = ((w >> 25) << 5) | ((w >> 7) & 0x1F)
        ins.update(mnem="sw", imm=_sext(imm, 12))
        ins["gprs"] = {rs1, rs2}
    elif op == 0x63:
        imm = (
            ((w >> 31) & 1) << 12
            | ((w >> 7) & 1) << 11
            | ((w >> 25) & 0x3F) << 5
            | ((w >> 8) & 0xF) << 1
        )
        imm = _sext(imm, 13)
        if funct3 == 0:
            mnem = "beq"
        elif funct3 == 1:
            mnem = "bne"
        elif funct3 == 6:
            mnem = "bltu"
        elif funct3 == 7:
            mnem = "bgeu"
        else:
            raise ValueError(f"unsupported BRANCH funct3={funct3} at 0x{pc:x}")
        ins.update(mnem=mnem, imm=imm, target=pc + imm)
        ins["gprs"] = {rs1, rs2}
    elif op == 0x6F:
        imm = (
            ((w >> 31) & 1) << 20
            | ((w >> 12) & 0xFF) << 12
            | ((w >> 20) & 1) << 11
            | ((w >> 21) & 0x3FF) << 1
        )
        imm = _sext(imm, 21)
        ins.update(mnem="jal", imm=imm, target=pc + imm)
        ins["gprs"] = {rd}
    elif op == 0x73:
        if funct3 == 2 and rs1 == 0:
            csr = (w >> 20) & 0xFFF
            ins.update(mnem="csrr", csr=csr, imm=0)
            ins["gprs"] = {rd}
        else:
            raise ValueError(f"unsupported SYSTEM 0x{w:08x} at 0x{pc:x}")
    elif op == 0x0F:
        ins.update(mnem="fence", imm=0)
        ins["gprs"] = set()
    else:
        raise ValueError(f"unsupported opcode 0x{op:02x} at 0x{pc:x} (0x{w:08x})")
    ins["gpr_list"] = sorted(ins.pop("gprs"))
    return ins


def disassemble_code(code: bytes, vma: int = 0) -> tuple[str, list[dict[str, Any]]]:
    objdump = _find_tool("llvm-objdump")
    objcopy = _find_tool("llvm-objcopy")
    with tempfile.TemporaryDirectory(prefix="rk1828_nbuf_dis_") as td:
        raw = Path(td) / "code.bin"
        obj = Path(td) / "code.o"
        raw.write_bytes(code)
        subprocess.run(
            [objcopy, "-I", "binary", "-O", "elf32-littleriscv",
             "--rename-section", ".data=.text,alloc,load,readonly,code",
             str(raw), str(obj)], check=True, capture_output=True, text=True
        )
        proc = subprocess.run(
            [objdump, "-d", "--triple=riscv32", "--mattr=+m,+a,+f,+v,+zicsr",
             "--no-show-raw-insn", f"--adjust-vma=0x{vma:x}", str(obj)],
            check=True, capture_output=True, text=True
        )
    text = proc.stdout
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        import re
        m = re.match(r"^\s*([0-9a-fA-F]+):\s*(.*)$", line)
        if not m:
            continue
        body = m.group(2).split("#")[0].strip()
        if not body:
            continue
        parts = body.split(None, 1)
        records.append({
            "pc": int(m.group(1), 16),
            "mnemonic": parts[0],
            "ops": parts[1].strip() if len(parts) > 1 else "",
        })
    return text, records


def static_machine_audit(program: GeneratedProgram) -> dict[str, Any]:
    code = program.code
    disasm_text, disasm = disassemble_code(code, 0)
    errors: list[str] = []
    insns: list[dict[str, Any]] = []
    if len(code) % 4:
        errors.append("code length not multiple of 4")
    for off in range(0, len(code), 4):
        w = struct.unpack_from("<I", code, off)[0]
        try:
            ins = decode_insn(w, off)
        except Exception as exc:
            errors.append(f"+0x{off:x}: {exc}")
            continue
        insns.append(ins)
        for reg in ins["gpr_list"]:
            if reg not in ALLOWED_GPRS:
                errors.append(f"+0x{off:x}: forbidden GPR {GPR_NAMES.get(reg, reg)} as {ins['mnem']}")
        if ins["mnem"] in ("beq", "bne", "bltu", "bgeu", "jal"):
            tgt = ins["target"]
            if tgt < 0 or tgt >= len(code) or tgt % 4 != 0:
                errors.append(f"+0x{off:x}: bad control-flow target 0x{tgt:x}")
    if len(disasm) != len(code) // 4:
        errors.append(f"disassembly line count {len(disasm)} != {len(code) // 4}")
    if any("<unknown>" in r["mnemonic"] for r in disasm):
        errors.append("disassembly contains <unknown>")
    # Header contract
    if program.image[:4] != b"RV32":
        errors.append("missing RV32 header magic")
    ver, entry = struct.unpack_from("<II", program.image, 4)
    if ver != 1 or entry != ENTRY_OFF:
        errors.append(f"bad header version/entry {ver}/{entry}")
    # Control-flow / safety feature checks
    mnems = [i["mnem"] for i in insns]
    has_poll = any(i["mnem"] == "csrr" and i.get("csr") == 0x7D0 for i in insns)
    # Every program now has the entry readiness gate on CSR 0x7d0; N0/N1/N3 also
    # have the post-kick wait (with ACK), while N2 has len/readiness only.
    if not has_poll:
        errors.append("missing CSR 0x7d0 readiness/post poll")
    if mnems.count("fence") < 2:
        errors.append("expected cleanup fences in machine code")
    if any(i["mnem"] == "jal" and i["rd"] != 0 for i in insns):
        errors.append("unexpected non-zero-rd jal")
    # Check entry image code matches generated bytes.
    if program.image[ENTRY_OFF:ENTRY_OFF + len(code)] != code:
        errors.append("image code slice differs from code bytes")
    return {
        "ok": not errors,
        "errors": errors,
        "code_bytes": len(code),
        "instruction_count": len(insns),
        "disassembly_count": len(disasm),
        "has_poll_csr_7d0": has_poll,
        "fence_count": mnems.count("fence"),
        "gpr_whitelist_ok": not any("forbidden GPR" in e for e in errors),
        "uncompressed_ok": (len(code) % 4 == 0) and all((struct.unpack_from("<I", code, o)[0] & 3) == 3 for o in range(0, len(code), 4)),
        "disassembly": disasm,
    }


class SimFault(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


class SparseDram:
    def __init__(self) -> None:
        self.segments: list[tuple[int, bytearray]] = []

    def add_segment(self, base: int, data: bytes | bytearray) -> None:
        size = len(data)
        for b, buf in self.segments:
            if base < b + len(buf) and b < base + size:
                raise ValueError(f"overlapping DRAM segment 0x{base:x}+0x{size:x} with 0x{b:x}+0x{len(buf):x}")
        self.segments.append((base, bytearray(data)))

    def _find(self, addr: int, size: int):
        for base, buf in self.segments:
            if base <= addr and addr + size <= base + len(buf):
                return buf, addr - base
        raise SimFault("UNMAPPED_DRAM", f"addr=0x{addr:x} size=0x{size:x}")

    def read(self, addr: int, size: int) -> bytes:
        buf, off = self._find(addr, size)
        return bytes(buf[off:off + size])

    def write(self, addr: int, data: bytes) -> None:
        buf, off = self._find(addr, len(data))
        buf[off:off + len(data)] = data

    def read_u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read(addr, 4))[0]

    def write_u32(self, addr: int, val: int) -> None:
        self.write(addr, struct.pack("<I", val & 0xFFFFFFFF))


class Rv32ValidationSimulator:
    def __init__(
        self,
        *,
        image: bytes,
        entry_off: int,
        dram: SparseDram,
        nbuf: bytearray,
        image_base: int,
        arg_addr: int,
        result_addr: int,
        pre_kick_csr_sequence: Sequence[int] = (0,),
        post_kick_csr_sequence: Sequence[int] = (0, 0x80000000, 0x80000100),
        repeat_last: bool = True,
        existing_task_active: bool = False,
        max_steps: int = 40000,
    ) -> None:
        self.image = image
        self.entry_off = entry_off
        self.dram = dram
        self.nbuf = nbuf
        self.image_base = image_base
        self.arg_addr = arg_addr
        self.result_addr = result_addr
        self.pre_seq = [int(v) & 0xFFFFFFFF for v in pre_kick_csr_sequence] or [0]
        self.post_seq = [int(v) & 0xFFFFFFFF for v in post_kick_csr_sequence] or [0]
        self.repeat_last = bool(repeat_last)
        self.pre_idx = 0
        self.post_idx = 0
        self.existing_task_active = bool(existing_task_active)
        self.max_steps = max_steps
        self.regs = [0] * 32
        self.pc = image_base + entry_off
        self.axi_sel = DEFAULT_AXI_SEL
        self.addr_sel = DEFAULT_ADDR_SEL
        self.addr_regs: dict[int, int] = {
            0x44: 0, 0x48: 0, 0x4C: 0, 0xA0: 0, 0xA4: 0, 0xA8: 0, 0xAC: 0,
        }
        self.mmio: dict[int, int] = {}
        self.low: dict[int, int] = {}
        self.writes: list[tuple[int, int, int]] = []
        self.ack_writes: list[tuple[int, int, int]] = []
        self.csr_7d0 = 0
        self.pending_task: dict[str, int] | None = None
        self.path_change_while_active = False
        self.kicks = 0
        self.engine_commits = 0
        self.completion_csr_value: int | None = None
        self.completion_seen = False
        self.steps = 0
        self.fault: SimFault | None = None

    def _reg(self, idx: int) -> int:
        return self.regs[idx]

    def _setreg(self, idx: int, value: int) -> None:
        if idx != 0:
            self.regs[idx] = value & 0xFFFFFFFF

    def _read_mmio(self, addr: int) -> int:
        if addr == 0xFFF02404:
            return self.axi_sel
        if addr == 0xFFF02408:
            return self.addr_sel
        if DDMA_BASE <= addr < DDMA_BASE + 0xB0:
            return self.addr_regs.get(addr - DDMA_BASE, self.mmio.get(addr, 0))
        return self.mmio.get(addr, 0)

    @staticmethod
    def _next_seq_value(seq: list[int], idx: int, repeat_last: bool) -> tuple[int, int]:
        if idx < len(seq):
            return seq[idx], idx + 1
        if repeat_last:
            return seq[-1], idx + 1
        return 0, idx

    def _csr_read(self, csr: int) -> int:
        if csr != 0x7D0:
            return 0
        if self.pending_task is not None:
            val, self.post_idx = self._next_seq_value(
                self.post_seq, self.post_idx, self.repeat_last
            )
            self.csr_7d0 = val
            # Post-kick contract: zero AND busy wait; only nonzero non-busy completes.
            if val != 0 and (val & 0x80000300) != 0x80000000:
                self.completion_csr_value = val
                self._commit_pending_task()
                self.pending_task = None
            return val
        val, self.pre_idx = self._next_seq_value(
            self.pre_seq, self.pre_idx, self.repeat_last
        )
        self.csr_7d0 = val
        return val

    def _resolve_engine_addr(self, *, is_read: bool, local_addr: int, nbytes: int):
        if is_read:
            path = (self.axi_sel >> 8) & 3
            sel = (self.addr_sel >> 12) & 7
        else:
            path = (self.axi_sel >> 14) & 3
            sel = (self.addr_sel >> 24) & 7
        if path == 2:
            return ("dram", local_addr)
        if path == 3:
            if sel == 7 and self.addr_regs.get(0xAC, 0) == NBUF_ADDR7_VALUE:
                if local_addr < 0 or local_addr + nbytes > len(self.nbuf):
                    raise SimFault("NBUF_OUT_OF_RANGE", f"local=0x{local_addr:x} len=0x{nbytes:x}")
                return ("nbuf", local_addr)
            raise SimFault(
                "UNSUPPORTED_ENGINE_BASE",
                f"path3 sel={sel} addr7=0x{self.addr_regs.get(0xAC, 0):08x}",
            )
        raise SimFault("UNSUPPORTED_ENGINE_PATH", f"path={path} is_read={is_read}")

    def _commit_pending_task(self) -> None:
        if self.pending_task is None:
            return
        task = self.pending_task
        src, dst, nbytes = task["src"], task["dst"], task["nbytes"]
        skind, soff = self._resolve_engine_addr(is_read=True, local_addr=src, nbytes=nbytes)
        dkind, doff = self._resolve_engine_addr(is_read=False, local_addr=dst, nbytes=nbytes)
        if skind == "dram":
            data = self.dram.read(soff, nbytes)
        else:
            data = bytes(self.nbuf[soff:soff + nbytes])
        if dkind == "dram":
            self.dram.write(doff, data)
        else:
            self.nbuf[doff:doff + nbytes] = data
        self.engine_commits += 1

    def _is_ddma_path_reg(self, addr: int) -> bool:
        if addr in (DDMA_AXI_SEL, DDMA_ADDR_SEL):
            return True
        if DDMA_BASE <= addr < DDMA_BASE + 0xB0:
            return (addr - DDMA_BASE) in self.addr_regs
        return False

    def _mmio_write(self, addr: int, val: int) -> None:
        val &= 0xFFFFFFFF
        self.writes.append((self.pc, addr, val))
        if addr in (0xFFF00040, 0xFFF00804):
            self.ack_writes.append((self.pc, addr, val))
        if self._is_ddma_path_reg(addr) and (
            self.pending_task is not None or self.existing_task_active
        ):
            self.path_change_while_active = True
            why = "existing task" if self.existing_task_active and self.pending_task is None else "kick task"
            raise SimFault(
                "PATH_CHANGE_WHILE_ACTIVE",
                f"write addr=0x{addr:08x} val=0x{val:08x} while {why} is active",
            )
        if addr == DDMA_AXI_SEL:
            self.axi_sel = val
        elif addr == DDMA_ADDR_SEL:
            self.addr_sel = val
        elif DDMA_BASE <= addr < DDMA_BASE + 0xB0:
            off = addr - DDMA_BASE
            if off in self.addr_regs:
                self.addr_regs[off] = val
            else:
                self.mmio[addr] = val
        else:
            self.mmio[addr] = val
        if addr == PC_KICK and val == 24:
            if self.pending_task is not None:
                raise SimFault("KICK_WHILE_ACTIVE", "kick issued while previous task pending")
            src = self.mmio.get(DPU_RDMA_SRC, 0) & 0xFFFFFFFF
            dst = self.mmio.get(DPU_DST, 0) & 0xFFFFFFFF
            em1 = self.mmio.get(0xFFF04024, 0) & 0xFFFF
            nbytes = (em1 + 1) * 2
            # Deferred commit: model the hardware task completing on a later poll.
            self.pending_task = {"src": src, "dst": dst, "nbytes": nbytes}
            self.kicks += 1
            self.post_idx = 0
        if addr == PC_COMPLETION and val == 1:
            self.completion_seen = True

    def _data_read(self, addr: int) -> int:
        addr &= 0xFFFFFFFF
        if addr < 0x1000:
            if addr == 4:
                return 0x00030067
            return self.low.get(addr, 0)
        if addr >= 0xFFF00000:
            return self._read_mmio(addr)
        path = (self.axi_sel >> 12) & 3
        sel = (self.addr_sel >> 16) & 7
        if path == 2:
            return self.dram.read_u32(addr)
        if path == 3 and sel == 7 and self.addr_regs.get(0xAC, 0) == NBUF_ADDR7_VALUE:
            if addr + 4 > len(self.nbuf):
                raise SimFault("NBUF_OUT_OF_RANGE", f"read 0x{addr:x}")
            return struct.unpack_from("<I", self.nbuf, addr)[0]
        raise SimFault("UNSUPPORTED_LSU_READ_PATH", f"axi=0x{self.axi_sel:x} addr_sel=0x{self.addr_sel:x} addr=0x{addr:x}")

    def _data_write(self, addr: int, val: int) -> None:
        addr &= 0xFFFFFFFF
        val &= 0xFFFFFFFF
        if addr < 0x1000:
            self.low[addr] = val
            return
        if addr >= 0xFFF00000:
            self._mmio_write(addr, val)
            return
        path = (self.axi_sel >> 16) & 3
        sel = (self.addr_sel >> 28) & 7
        if path == 2:
            self.dram.write_u32(addr, val)
            return
        if path == 3 and sel == 7 and self.addr_regs.get(0xAC, 0) == NBUF_ADDR7_VALUE:
            if addr + 4 > len(self.nbuf):
                raise SimFault("NBUF_OUT_OF_RANGE", f"write 0x{addr:x}")
            struct.pack_into("<I", self.nbuf, addr, val)
            return
        raise SimFault("UNSUPPORTED_LSU_WRITE_PATH", f"axi=0x{self.axi_sel:x} addr_sel=0x{self.addr_sel:x} addr=0x{addr:x}")

    def run(self) -> dict[str, Any]:
        try:
            while self.steps < self.max_steps and not self.completion_seen:
                if self.pc % 4 != 0:
                    raise SimFault("PC_UNALIGNED", f"pc=0x{self.pc:x}")
                word = struct.unpack(
                    "<I", self.dram.read(self.pc, 4)
                )[0]
                ins = decode_insn(word, self.pc)
                m = ins["mnem"]
                next_pc = self.pc + 4
                if m == "lui":
                    self._setreg(ins["rd"], ins["imm"])
                elif m == "auipc":
                    self._setreg(ins["rd"], (self.pc + ins["imm"]) & 0xFFFFFFFF)
                elif m == "addi":
                    self._setreg(ins["rd"], (self._reg(ins["rs1"]) + ins["imm"]) & 0xFFFFFFFF)
                elif m == "andi":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) & (ins["imm"] & 0xFFFFFFFF))
                elif m == "ori":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) | (ins["imm"] & 0xFFFFFFFF))
                elif m == "xori":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) ^ (ins["imm"] & 0xFFFFFFFF))
                elif m == "slli":
                    self._setreg(ins["rd"], (self._reg(ins["rs1"]) << (ins["imm"] & 31)) & 0xFFFFFFFF)
                elif m == "srli":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) >> (ins["imm"] & 31))
                elif m == "add":
                    self._setreg(ins["rd"], (self._reg(ins["rs1"]) + self._reg(ins["rs2"])) & 0xFFFFFFFF)
                elif m == "sub":
                    self._setreg(ins["rd"], (self._reg(ins["rs1"]) - self._reg(ins["rs2"])) & 0xFFFFFFFF)
                elif m == "and":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) & self._reg(ins["rs2"]))
                elif m == "or":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) | self._reg(ins["rs2"]))
                elif m == "xor":
                    self._setreg(ins["rd"], self._reg(ins["rs1"]) ^ self._reg(ins["rs2"]))
                elif m == "lw":
                    addr = (self._reg(ins["rs1"]) + ins["imm"]) & 0xFFFFFFFF
                    self._setreg(ins["rd"], self._data_read(addr))
                elif m == "sw":
                    addr = (self._reg(ins["rs1"]) + ins["imm"]) & 0xFFFFFFFF
                    self._data_write(addr, self._reg(ins["rs2"]))
                elif m == "beq":
                    if self._reg(ins["rs1"]) == self._reg(ins["rs2"]):
                        next_pc = self.pc + ins["imm"]
                elif m == "bne":
                    if self._reg(ins["rs1"]) != self._reg(ins["rs2"]):
                        next_pc = self.pc + ins["imm"]
                elif m == "bltu":
                    if self._reg(ins["rs1"]) < self._reg(ins["rs2"]):
                        next_pc = self.pc + ins["imm"]
                elif m == "bgeu":
                    if self._reg(ins["rs1"]) >= self._reg(ins["rs2"]):
                        next_pc = self.pc + ins["imm"]
                elif m == "jal":
                    self._setreg(ins["rd"], self.pc + 4)
                    next_pc = self.pc + ins["imm"]
                elif m == "csrr":
                    self._setreg(ins["rd"], self._csr_read(ins["csr"]))
                elif m == "fence":
                    pass
                else:
                    raise SimFault("UNSUPPORTED_INSN", f"{m} at 0x{self.pc:x}")
                self.pc = next_pc & 0xFFFFFFFF
                self.steps += 1
            if not self.completion_seen:
                raise SimFault("NO_COMPLETION", f"step budget {self.max_steps} exhausted pc=0x{self.pc:x}")
            return {
                "steps": self.steps,
                "completion_seen": self.completion_seen,
                "kicks": self.kicks,
                "final_axi_sel": self.axi_sel,
                "final_addr_sel": self.addr_sel,
                "final_addr7": self.addr_regs.get(0xAC, 0),
                "restored_defaults": (
                    self.axi_sel == DEFAULT_AXI_SEL
                    and self.addr_sel == DEFAULT_ADDR_SEL
                    and self.addr_regs.get(0xAC, 0) == DEFAULT_ADDR7
                ),
                "mmio_write_count": len(self.writes),
                "mmio_writes": [[addr, val] for _pc, addr, val in self.writes if addr >= 0xFFF00000],
                "ack_writes": [list(w) for w in self.ack_writes],
                "pending_task_at_exit": self.pending_task is not None,
                "existing_task_at_exit": self.existing_task_active,
                "path_change_while_active": self.path_change_while_active,
                "engine_commits": self.engine_commits,
                "completion_csr_value": self.completion_csr_value,
            }
        except SimFault as exc:
            self.fault = exc
            return {
                "steps": self.steps,
                "completion_seen": self.completion_seen,
                "kicks": self.kicks,
                "final_axi_sel": self.axi_sel,
                "final_addr_sel": self.addr_sel,
                "final_addr7": self.addr_regs.get(0xAC, 0),
                "restored_defaults": (
                    self.axi_sel == DEFAULT_AXI_SEL
                    and self.addr_sel == DEFAULT_ADDR_SEL
                    and self.addr_regs.get(0xAC, 0) == DEFAULT_ADDR7
                ),
                "mmio_write_count": len(self.writes),
                "mmio_writes": [[addr, val] for _pc, addr, val in self.writes if addr >= 0xFFF00000],
                "ack_writes": [list(w) for w in self.ack_writes],
                "pending_task_at_exit": self.pending_task is not None,
                "existing_task_at_exit": self.existing_task_active,
                "path_change_while_active": self.path_change_while_active,
                "engine_commits": self.engine_commits,
                "completion_csr_value": self.completion_csr_value,
                "fault": {"code": exc.code, "message": str(exc)},
            }


def _ack_writes_ok(simres: dict[str, Any], *, expected: bool) -> bool:
    ack = simres.get("ack_writes", [])
    if not expected:
        return ack == []
    # Exact L1 ACK contract: PC+0x40=0x007fffff then PC+0x804=1.
    vals = [(int(addr), int(val)) for _pc, addr, val in ack]
    return vals == [(0xFFF00040, 0x007FFFFF), (0xFFF00804, 1)]


def simulate_case(
    program: GeneratedProgram,
    scenario: str = "normal",
    *,
    seed: int = 0x12345678,
    size: int = 256,
    test_offset: int = 0x10000,
    poll_limit: int | None = None,
) -> dict[str, Any]:
    """Run one offline scenario against the independent simulator.

    Scenario names:
      normal, normal_busy_busy,
      poll_timeout_zero, poll_timeout_busy,
      abnormal, param_invalid_result, param_overflow, param_overlap_result_src.
    """
    scenario_cfg = {
        "normal": dict(eval="normal", pre=[0], post=[0, 0x80000000, 0x80000100], kind="normal"),
        "normal_busy_busy": dict(eval="normal", pre=[0], post=[0x80000000, 0x80000000, 0x80000100], kind="normal"),
        "poll_timeout_zero": dict(eval="poll_timeout", pre=[0], post=[0], kind="timeout"),
        "poll_timeout_busy": dict(eval="poll_timeout", pre=[0], post=[0x80000000], kind="timeout"),
        "abnormal": dict(eval="abnormal", pre=[0], post=[0, 0x80000000, 0x80000100], kind="abnormal"),
        "param_invalid_result": dict(eval="fatal", pre=[0], post=[0], kind="fatal"),
        "param_overflow": dict(eval="fatal", pre=[0], post=[0], kind="fatal"),
        "param_overlap_result_src": dict(eval="fatal", pre=[0], post=[0], kind="fatal"),
        "param_unaligned_offset": dict(eval="fatal", pre=[0], post=[0], kind="fatal"),
        "readiness_timeout_busy": dict(eval="readiness_timeout", pre=[0x80000000], post=[0], kind="readiness_timeout"),
        "boundary_edge_normal": dict(eval="normal", pre=[0], post=[0, 0x80000000, 0x80000100], kind="normal"),
        "param_boundary_underflow": dict(eval="fatal", pre=[0], post=[0], kind="fatal"),
        "param_invalid_result_existing_busy": dict(
            eval="fatal", pre=[0x80000000], post=[0], kind="fatal", existing_active=True
        ),
        "abnormal_existing_busy": dict(
            eval="readiness_timeout", pre=[0x80000000], post=[0],
            kind="readiness_timeout", existing_active=True
        ),
    }
    if scenario not in scenario_cfg:
        raise ValueError(f"unknown scenario {scenario!r}")
    cfg = scenario_cfg[scenario]
    kind = cfg["kind"]
    base_case = str(program.metadata.get("base_case", program.case))
    shadow_variant = bool(program.metadata.get("shadow_variant", False))
    if kind == "timeout" and base_case not in ("N0", "N1", "N3"):
        raise ValueError(f"{program.case} has no poll/timeout path")

    image_base = 0x01000000
    arg_addr = 0x00030000
    result_addr = 0x00031000
    src_addr = 0x00020000
    dst_addr = 0x00021000
    local_size = size
    local_offset = test_offset
    shadow_addr = local_offset if not shadow_variant else 0x00028000
    corrupt_magic = False
    allocate_result = True
    allocate_shadow = True
    if scenario == "normal_busy_busy":
        pass
    elif scenario in ("poll_timeout_zero", "poll_timeout_busy"):
        poll_limit = 3 if poll_limit is None else poll_limit
    elif scenario in ("abnormal", "abnormal_existing_busy"):
        corrupt_magic = True
        if scenario == "abnormal_existing_busy":
            poll_limit = 3 if poll_limit is None else poll_limit
    elif scenario in ("param_invalid_result", "param_invalid_result_existing_busy"):
        result_addr = 0x3FFFFFFF
        allocate_result = False
    elif scenario == "param_overflow":
        local_offset = 0xFFFFFF00
        allocate_shadow = False
    elif scenario == "param_overlap_result_src":
        result_addr = src_addr
        allocate_result = False
    elif scenario == "param_unaligned_offset":
        local_offset = 0x10002
        allocate_shadow = False
    elif scenario == "readiness_timeout_busy":
        poll_limit = 3 if poll_limit is None else poll_limit
    elif scenario == "boundary_edge_normal":
        local_offset = 0x47E00
        local_size = 0x100
    elif scenario == "param_boundary_underflow":
        # offset > 0x48000 - 256; old subtraction underflow would accept it.
        local_offset = 0x47F80
        local_size = 0x100
        allocate_shadow = False
    # Shadow segment follows the final scenario offset (R3 same-offset) or stays
    # at a distinct allocated DRAM address for the P2-F decoupled variant.
    shadow_addr = local_offset if not shadow_variant else 0x00028000
    if poll_limit is None:
        poll_limit = 10
    existing_active = bool(cfg.get("existing_active", cfg["kind"] == "readiness_timeout"))

    # DRAM image with patched raw header arg_local (+0x10).
    image = bytearray(program.image)
    struct.pack_into("<I", image, 0x10, arg_addr)
    dram = SparseDram()
    dram.add_segment(image_base, bytes(image))
    arg = bytearray(pack_arg_block(
        case=base_case,
        result_addr=result_addr,
        test_offset=local_offset,
        test_size=local_size,
        src_addr=src_addr,
        dst_addr=dst_addr,
        seed=seed,
        poll_limit=poll_limit,
        guard_bytes=GUARD_BYTES,
        sentinel=SHADOW_SENTINEL,
    ))
    if shadow_variant:
        struct.pack_into("<I", arg, ARG_OFF_SHADOW, shadow_addr & 0xFFFFFFFF)
    if corrupt_magic:
        struct.pack_into("<I", arg, ARG_OFF_MAGIC, 0)
    dram.add_segment(arg_addr, bytes(arg))
    if allocate_result:
        dram.add_segment(result_addr, b"\x00" * DIAG_BYTES)
    sqrt_pattern = pattern_bytes(seed, local_size)
    dram.add_segment(src_addr, sqrt_pattern)
    dst_guard = bytes([0x6B]) * GUARD_BYTES
    dram.add_segment(dst_addr - GUARD_BYTES, dst_guard + bytes([0xDD]) * local_size + dst_guard)
    shadow_initial = repeated_word_bytes(SHADOW_SENTINEL, local_size)
    if allocate_shadow:
        dram.add_segment(shadow_addr, shadow_initial)
    nbuf = bytearray([0xCC]) * NBUF_TOTAL_BYTES
    sim = Rv32ValidationSimulator(
        image=program.image,
        entry_off=program.entry_off,
        dram=dram,
        nbuf=nbuf,
        image_base=image_base,
        arg_addr=arg_addr,
        result_addr=result_addr,
        pre_kick_csr_sequence=cfg["pre"],
        post_kick_csr_sequence=cfg["post"],
        existing_task_active=existing_active,
    )
    simres = sim.run()
    if allocate_result:
        result_bytes = dram.read(result_addr, DIAG_BYTES)
    else:
        result_bytes = None

    words_for_cksum = list(struct.unpack(f"<{local_size // 4}I", sqrt_pattern))
    expected_checksum = checksum_words(words_for_cksum)
    shadow_words = [SHADOW_SENTINEL] * (local_size // 4)
    expected_shadow_checksum = checksum_words(shadow_words)

    verdict = None
    if kind != "fatal":
        verdict = evaluate_diagnostic(
            result_bytes,
            case=base_case,
            scenario=cfg["eval"],
            seed=seed,
            size=local_size,
            test_offset=local_offset,
            expected_source_checksum=expected_checksum if kind == "normal" else None,
            expected_readback_checksum=expected_checksum if kind == "normal" else None,
            expected_shadow_checksum=expected_shadow_checksum if kind == "normal" else None,
            shadow_variant=shadow_variant,
        )

    # External resource / isolation audit.
    allowed_start = local_offset - GUARD_BYTES
    allowed_end = local_offset + local_size + GUARD_BYTES
    nbuf_reserved_unchanged = (
        nbuf[NBUF_USABLE_BYTES:] == bytearray([0xCC]) * (NBUF_TOTAL_BYTES - NBUF_USABLE_BYTES)
    )
    nbuf_full_unchanged = bytes(nbuf) == bytes([0xCC]) * NBUF_TOTAL_BYTES
    if local_offset < NBUF_TOTAL_BYTES:
        nbuf_outside_unchanged = all(
            nbuf[i] == 0xCC for i in range(0, NBUF_TOTAL_BYTES)
            if not (allowed_start <= i < allowed_end)
        )
    else:
        nbuf_outside_unchanged = bytes(nbuf) == bytes([0xCC]) * NBUF_TOTAL_BYTES
    if base_case in ("N1", "N2", "N3") and kind in ("normal", "timeout"):
        guard_expected = struct.pack("<I", GUARD_SENTINEL) * (GUARD_BYTES // 4)
        guards_ok = (
            bytes(nbuf[allowed_start:local_offset]) == guard_expected
            and bytes(nbuf[local_offset + local_size:allowed_end]) == guard_expected
        )
        target_ok = bytes(nbuf[local_offset:local_offset + local_size]) == sqrt_pattern
    elif kind == "timeout":
        guards_ok = True
        target_ok = True
    else:
        guards_ok = True
        target_ok = nbuf_full_unchanged
    shadow_after = dram.read(shadow_addr, local_size) if allocate_shadow else shadow_initial
    shadow_ok = shadow_after == shadow_initial
    source_after = dram.read(src_addr, local_size)
    source_unchanged = source_after == sqrt_pattern
    dst_full = dram.read(dst_addr - GUARD_BYTES, local_size + 2 * GUARD_BYTES)
    dst_guard_unchanged = (
        dst_full[:GUARD_BYTES] == dst_guard and dst_full[GUARD_BYTES + local_size:] == dst_guard
    )
    dst_data = dst_full[GUARD_BYTES:GUARD_BYTES + local_size]
    if kind == "normal" and base_case in ("N0", "N3"):
        dst_data_ok = dst_data == sqrt_pattern
    else:
        dst_data_ok = all(b == 0xDD for b in dst_data)

    result_unchanged = True
    if allocate_result:
        result_unchanged = result_bytes == b"\x00" * DIAG_BYTES
    # For fatal scenarios, also confirm no write to result/source/arg occupied by an invalid result.
    no_fatal_write = result_unchanged and source_unchanged and dst_data_ok and dst_guard_unchanged

    expect_ack = kind == "normal" and base_case in ("N0", "N1", "N3")
    ack_ok = _ack_writes_ok(simres, expected=expect_ack)
    final_cfg = CASE_CONFIG[base_case]
    if kind == "timeout":
        expected_state_ok = (
            simres.get("final_axi_sel") == final_cfg["axi_sel"]
            and simres.get("final_addr_sel") == final_cfg["addr_sel"]
            and simres.get("final_addr7") == final_cfg["addr7"]
            and simres.get("pending_task_at_exit") is True
            and simres.get("existing_task_at_exit") is False
            and simres.get("engine_commits") == 0
        )
    elif kind == "readiness_timeout":
        expected_state_ok = (
            simres.get("final_axi_sel") == DEFAULT_AXI_SEL
            and simres.get("final_addr_sel") == DEFAULT_ADDR_SEL
            and simres.get("final_addr7") == DEFAULT_ADDR7
            and simres.get("pending_task_at_exit") is False
            and simres.get("existing_task_at_exit") is True
            and simres.get("engine_commits") == 0
        )
    elif kind == "normal":
        expected_state_ok = (
            simres.get("final_axi_sel") == DEFAULT_AXI_SEL
            and simres.get("final_addr_sel") == DEFAULT_ADDR_SEL
            and simres.get("final_addr7") == DEFAULT_ADDR7
            and simres.get("pending_task_at_exit") is False
            and simres.get("engine_commits") == (1 if base_case in ("N0", "N1", "N3") else 0)
        )
    elif kind == "abnormal":
        expected_state_ok = (
            simres.get("final_axi_sel") == DEFAULT_AXI_SEL
            and simres.get("final_addr_sel") == DEFAULT_ADDR_SEL
            and simres.get("final_addr7") == DEFAULT_ADDR7
            and simres.get("pending_task_at_exit") is False
            and simres.get("engine_commits") == 0
        )
    else:  # fatal address-safety failure
        expected_state_ok = (
            simres.get("final_axi_sel") == DEFAULT_AXI_SEL
            and simres.get("final_addr_sel") == DEFAULT_ADDR_SEL
            and simres.get("final_addr7") == DEFAULT_ADDR7
            and simres.get("pending_task_at_exit") is False
            and simres.get("engine_commits") == 0
        )
    expected_state_ok = (
        expected_state_ok
        and simres.get("existing_task_at_exit") is existing_active
    )

    if kind == "normal":
        resources_ok = (
            nbuf_reserved_unchanged
            and nbuf_outside_unchanged
            and target_ok
            and guards_ok
            and shadow_ok
            and source_unchanged
            and dst_guard_unchanged
            and dst_data_ok
        )
        diag_ok = bool(verdict and verdict.passed)
    elif kind == "timeout":
        # Task may still be in flight; no DDMA restore and no path change allowed.
        resources_ok = (
            nbuf_reserved_unchanged
            and nbuf_outside_unchanged
            and guards_ok
            and shadow_ok
            and source_unchanged
            and dst_guard_unchanged
            and dst_data_ok
            and not simres.get("path_change_while_active", False)
        )
        diag_ok = bool(verdict and verdict.passed)
    elif kind == "readiness_timeout":
        # Entry gate failed before init/NBUF prep: nothing in NBUF/DRAM was touched.
        resources_ok = (
            nbuf_reserved_unchanged
            and nbuf_full_unchanged
            and shadow_ok
            and source_unchanged
            and dst_guard_unchanged
            and dst_data_ok
            and not simres.get("path_change_while_active", False)
        )
        diag_ok = bool(verdict and verdict.passed)
    elif kind == "abnormal":
        resources_ok = (
            nbuf_reserved_unchanged
            and nbuf_full_unchanged
            and shadow_ok
            and source_unchanged
            and dst_guard_unchanged
            and dst_data_ok
        )
        diag_ok = bool(verdict and verdict.passed)
    else:  # fatal: no diag write via unvalidated result address
        resources_ok = (
            nbuf_reserved_unchanged
            and nbuf_full_unchanged
            and no_fatal_write
            and shadow_ok
        )
        diag_ok = simres.get("fault") is None and result_unchanged

    external_checks = {
        "nbuf_reserved_uncouched": nbuf_reserved_unchanged,
        "nbuf_full_unchanged": (
            nbuf_full_unchanged if kind in ("readiness_timeout", "abnormal", "fatal") else None
        ),
        "nbuf_outside_target_unchanged": nbuf_outside_unchanged,
        "nbuf_target_ok": target_ok if kind == "normal" else None,
        "nbuf_guards_ok": guards_ok,
        "dram_shadow_unchanged": shadow_ok,
        "dram_source_unchanged": source_unchanged,
        "dram_dest_guard_unchanged": dst_guard_unchanged,
        "dram_dest_data_ok": dst_data_ok,
        "fatal_no_result_write": no_fatal_write if kind == "fatal" else None,
        "ack_writes_ok": ack_ok,
        "expected_state_ok": expected_state_ok,
        "path_change_while_active": bool(simres.get("path_change_while_active", False)),
        "existing_task_state_ok": (
            simres.get("existing_task_at_exit") is True if existing_active else None
        ),
    }
    audit_ok = (
        simres.get("completion_seen", False)
        and "fault" not in simres
        and not simres.get("path_change_while_active", False)
        and diag_ok
        and resources_ok
        and ack_ok
        and expected_state_ok
    )
    return {
        "case": program.case,
        "base_case": base_case,
        "shadow_variant": shadow_variant,
        "shadow_mode": program.metadata.get("shadow_mode", "same_offset"),
        "same_offset_alias_isolation": program.metadata.get(
            "same_offset_alias_isolation", "present_r3"
        ),
        "scenario": scenario,
        "audit_ok": bool(audit_ok),
        "hardware_verified": False,
        "simulation_only": True,
        "simulator": simres,
        "diagnostic_verdict": verdict.to_dict() if verdict else None,
        "diagnostic_bytes_hex": result_bytes.hex() if result_bytes is not None else None,
        "result_segment_unchanged": result_unchanged if allocate_result else None,
        "external_checks": external_checks,
        "expected_checksum": expected_checksum,
        "expected_shadow_checksum": expected_shadow_checksum,
    }


def audit_case(program: GeneratedProgram) -> dict[str, Any]:
    static = static_machine_audit(program)
    base_case = str(program.metadata.get("base_case", program.case))
    scenarios = ["normal", "normal_busy_busy", "boundary_edge_normal", "abnormal", "readiness_timeout_busy"]
    if base_case in ("N0", "N1", "N3"):
        scenarios += ["poll_timeout_zero", "poll_timeout_busy"]
    # Address-safety fatal scenarios are part of every case's R1/R2 archive.
    scenarios += [
        "param_invalid_result", "param_overflow",
        "param_overlap_result_src", "param_unaligned_offset",
        "param_boundary_underflow",
        "param_invalid_result_existing_busy", "abnormal_existing_busy",
    ]
    sims = {sc: simulate_case(program, sc) for sc in scenarios}
    ok = static["ok"] and all(s["audit_ok"] for s in sims.values())
    return {
        "case": program.case,
        "base_case": base_case,
        "archive_key": program.case,
        "case_id": CASE_IDS[base_case],
        "hardware_verified": False,
        "offline_audit_ok": bool(ok),
        "protocol_revision": program.metadata.get("protocol_revision", "P2-D-R3"),
        "shadow_variant": bool(program.metadata.get("shadow_variant", False)),
        "shadow_mode": program.metadata.get("shadow_mode", "same_offset"),
        "same_offset_alias_isolation": program.metadata.get(
            "same_offset_alias_isolation", "present_r3"
        ),
        "evidence_level": program.metadata["evidence_level"],
        "assumes_unverified_capability": program.metadata["assumes_unverified_capability"],
        "requires_hardware_validation": program.metadata["requires_hardware_validation"],
        "prerequisites": program.metadata["prerequisites"],
        "claims_only_case": program.case,
        "metadata": program.metadata,
        "static_audit": static,
        "scenario_audits": sims,
        "scenarios_covered": scenarios,
    }


def audit_all() -> dict[str, dict[str, Any]]:
    progs = generate_all()
    results = {case: audit_case(prog) for case, prog in progs.items()}
    records = {case: {
        "case": case,
        "claims_only_case": case,
        "prerequisites": results[case]["prerequisites"],
        "hardware_verified": False,
    } for case in results}
    indep_ok, indep_errors = check_artifact_independence(records)
    for case in results:
        results[case]["bundle_independence_ok"] = indep_ok
        results[case]["bundle_independence_errors"] = indep_errors
    return results


def write_artifacts(out_dir: str | Path, *, shadow_variant: bool = False) -> dict[str, Any]:
    """Write separate per-case artifact archives (never one merged verdict)."""
    import hashlib
    from rk1828_nbuf_validation_programs import generate_all_shadow_variants

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progs = generate_all_shadow_variants() if shadow_variant else generate_all()
    if shadow_variant:
        audits = {case: audit_case(prog) for case, prog in progs.items()}
        bundle_independence_ok = all(
            audits[c]["hardware_verified"] is False and audits[c]["offline_audit_ok"]
            for c in audits
        )
        manifest: dict[str, Any] = {
            "format": "rk1828-p2f-shadow-offline-validation-v1",
            "protocol_revision": "P2-F",
            "diagnostic_version": 2,
            "hardware_verified": False,
            "same_offset_alias_isolation": "unverified",
            "bundle_independence_ok": bundle_independence_ok,
            "note": "offline P2-F decoupled-shadow machine-code audit only; same_offset_alias_isolation=unverified",
            "cases": {},
        }
    else:
        audits = audit_all()
        manifest = {
            "format": "rk1828-p2d-r3-offline-validation-v2",
            "protocol_revision": "P2-D-R3",
            "diagnostic_version": 2,
            "hardware_verified": False,
            "note": "offline R3 machine-code audit only; not a device result and not a Gate 4B pass",
            "cases": {},
        }
    for case, prog in progs.items():
        cdir = out / case
        cdir.mkdir(exist_ok=True)
        dis_text, _ = disassemble_code(prog.code)
        (cdir / f"{case}.image.bin").write_bytes(prog.image)
        (cdir / f"{case}.code.bin").write_bytes(prog.code)
        (cdir / f"{case}.asm").write_text(prog.assembly, encoding="utf-8")
        (cdir / f"{case}.disasm.txt").write_text(dis_text, encoding="utf-8")
        (cdir / "metadata.json").write_text(
            json.dumps(prog.metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (cdir / "audit.json").write_text(
            json.dumps(audits[case], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        files = {}
        for fn in sorted(cdir.iterdir()):
            if fn.is_file():
                files[fn.name] = hashlib.sha256(fn.read_bytes()).hexdigest()
        manifest["cases"][case] = {
            "archive": case,
            "archive_dir": case,
            "hardware_verified": False,
            "offline_audit_ok": audits[case]["offline_audit_ok"],
            "prerequisites": audits[case]["prerequisites"],
            "files": files,
        }
    if not shadow_variant:
        manifest["bundle_independence_ok"] = all(
            audits[c]["bundle_independence_ok"] for c in audits
        )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="write separate per-case offline archives")
    args = ap.parse_args()
    if args.out:
        m = write_artifacts(args.out)
        print(json.dumps(m, indent=2, ensure_ascii=False))
    else:
        print(json.dumps(audit_all(), indent=2, ensure_ascii=False))
