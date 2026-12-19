#!/usr/bin/env python3
"""P2-D-R3 independent generator for minimal N0..N3 NBUF validation RV32 programs (v2).

R3 corrections over the preserved P2-D-R2 artifact:
  * all failure exits before entry readiness confirmation are classified as not
    qualified for any path modification: no DDMA config/restore writes, no
    diagnostic claim of engine-idle (address-safety fatal writes no diagnostic;
    functional param checks run only after readiness is confirmed);
  * invalid result/arg addresses continue to suppress diagnostic writes;

R2 corrections retained:
  * NBUF boundary rejects offset > usable-guard before subtracting, eliminating
    unsigned subtraction underflow near the reserved bank 9..11 boundary;
  * entry readiness gate runs before any DDMA/NBUF prep; persistent busy means a
    pre-existing engine task is unknown, so no restore/DDMA write is allowed and
    task_state=existing_unknown is reported;

R1 corrections retained:
  * post-kick CSR 0x7d0 semantics match Gate 1 L1 code: zero and busy wait,
    only non-zero non-busy completes and performs the PC+0x40/PC+0x804 ACK;
  * readiness poll before kick matches L1 pre-submit semantics (zero passes);
  * post-kick timeout is classified as task_state=timeout_unknown and MUST NOT
    write DDMA restore registers or claim safe restore; no path change while a
    task is in flight; normal and pre-start abnormal paths restore explicitly;
  * result address, arg/image/src/dst/shadow ranges, alignment, 32-bit overflow
    and pairwise overlap are validated before any result-block write; address
    safety failure writes no diagnostic at all;
  * DPU/DPU_RDMA descriptor register write order matches Gate 1 Copy sequence.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from rk1828_nbuf_validation_diagnostics import (
    ARG_BYTES,
    ARG_MAGIC,
    ARG_OFF_CASE,
    ARG_OFF_DST,
    ARG_OFF_GUARD,
    ARG_OFF_MAGIC,
    ARG_OFF_OFFSET,
    ARG_OFF_POLL_LIMIT,
    ARG_OFF_RESULT,
    ARG_OFF_SEED,
    ARG_OFF_SHADOW,
    ARG_OFF_SIZE,
    ARG_OFF_SRC,
    CASE_CONFIG,
    CASE_FLAGS,
    CASE_EVIDENCE,
    CASE_IDS,
    CLEANUP_MAGIC,
    D_OFF_ACK_PERFORMED,
    D_OFF_AUX0,
    D_OFF_BOUNDS_OK,
    D_OFF_CLEANUP_MAGIC,
    D_OFF_CASE,
    D_OFF_EVIDENCE,
    D_OFF_EXIT_PATH,
    D_OFF_FLAGS,
    D_OFF_GUARD_AFTER_WORD,
    D_OFF_GUARD_BEFORE_WORD,
    D_OFF_GUARD_BYTES,
    D_OFF_GUARD_OK,
    D_OFF_LAST_CSR,
    D_OFF_MAGIC,
    D_OFF_POLL_ITERS,
    D_OFF_POLL_LIMIT,
    D_OFF_READBACK_CKSUM,
    D_OFF_READBACK_OK,
    D_OFF_RESERVED,
    D_OFF_RESTORE_ADDR7,
    D_OFF_RESTORE_ADDR_SEL,
    D_OFF_RESTORE_AXI,
    D_OFF_RESTORE_PERFORMED,
    D_OFF_SHADOW_CKSUM,
    D_OFF_SHADOW_OK,
    D_OFF_SOURCE_CKSUM,
    D_OFF_STATUS,
    D_OFF_STAGE,
    D_OFF_TASK_STATE,
    D_OFF_TEST_OFFSET,
    D_OFF_TEST_SIZE,
    D_OFF_VERSION,
    DEFAULT_ADDR7,
    DEFAULT_ADDR_SEL,
    DEFAULT_AXI_SEL,
    DIAG_BYTES,
    DIAG_MAGIC,
    DIAG_VERSION,
    EXIT_ABNORMAL,
    EXIT_NORMAL,
    EXIT_POLL_TIMEOUT,
    EXIT_READINESS_TIMEOUT,
    GUARD_BYTES,
    GUARD_SENTINEL,
    NBUF_USABLE_BYTES,
    PATTERN_STEP,
    SHADOW_SENTINEL,
    SHADOW_VARIANT_FLAGS,
    STAGE_ABNORMAL,
    STAGE_CHECK,
    STAGE_CONFIG,
    STAGE_DATA_FAIL,
    STAGE_DONE,
    STAGE_GUARD_FAIL,
    STAGE_INIT,
    STAGE_POLL,
    STAGE_PREP,
    STAGE_READINESS_TIMEOUT,
    STAGE_TIMEOUT,
    STAGE_VALIDATE,
    STATUS_ABNORMAL_ARG,
    STATUS_DATA_MISMATCH,
    STATUS_GUARD_FAIL,
    STATUS_ISOLATION_FAIL,
    STATUS_PASS,
    STATUS_POLL_TIMEOUT,
    STATUS_READINESS_TIMEOUT,
    TASK_COMPLETED,
    TASK_EXISTING_UNKNOWN,
    TASK_NOT_STARTED,
    TASK_TIMEOUT_UNKNOWN,
    TIMEOUT_FINAL_MAGIC,
)

ENTRY_OFF = 0x100
RV32_VERSION = 1
DEFAULT_IMAGE_BASE = 0x01000000
DRAM_LOCAL_LIMIT = 0x40000000
IMAGE_WINDOW_BYTES = 0x2000
MAX_COPY_SIZE = 65536
ARG_ALIGN = 64
RESULT_ALIGN = 64

DPU_COPY_WORDS = [
    0x40802211, 0xF8000000, 0, 0,
    0, 0, 0, 0,
    0, 0, 1, 0,
    1, 0, 0, 0,
    0x0090001F, 0x1F, 0, 0,
    0x301F, 1, 1, 0,
    0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF,
    0x000F0500, 0, 0, 0,
]
DPU_TAIL_WORDS = [0, 0, 0, 0]
RDMA_COPY_WORDS = [
    0x00220005, 0x800, 1, 0x800,
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
]
DDMA_BASE = 0xFFF02400
DDMA_AXI_SEL = 0xFFF02404
DDMA_ADDR_SEL = 0xFFF02408
DDMA_ADDR3 = 0xFFF0244C
DDMA_ADDR7 = 0xFFF024AC
DPU_WORDS_BASE = 0xFFF04010
DPU_TAIL_BASE = 0xFFF04090
DPU_DST = 0xFFF04030
DPU_RDMA_BASE = 0xFFF05020
DPU_RDMA_SRC = 0xFFF05054
PC_KICK = 0xFFF00808
PC_ACK_40 = 0xFFF00040
PC_ACK_804 = 0xFFF00804
PC_COMPLETION = 0xFFF00060


@dataclass
class GeneratedProgram:
    case: str
    image: bytes
    code: bytes
    assembly: str
    entry_off: int
    metadata: dict

    @property
    def code_sha256(self) -> str:
        return hashlib.sha256(self.code).hexdigest()

    @property
    def image_sha256(self) -> str:
        return hashlib.sha256(self.image).hexdigest()


class _Asm:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self._lbl = 0

    def emit(self, text: str) -> None:
        self.lines.append(text.rstrip("\n"))

    def label(self, prefix: str) -> str:
        self._lbl += 1
        name = f"{prefix}_{self._lbl}"
        self.lines.append(f"{name}:")
        return name

    def li(self, reg: str, value: int) -> None:
        self.lines.append(f"    li {reg}, {int(value) & 0xFFFFFFFF}")

    def w32(self, addr: int, value: int, base: str = "t0", val: str = "t1") -> None:
        self.li(base, addr)
        self.li(val, value)
        self.lines.append(f"    sw {val}, 0({base})")

    def w32_reg(self, addr: int, reg: str, base: str = "t0") -> None:
        self.li(base, addr)
        self.lines.append(f"    sw {reg}, 0({base})")

    def checksum_update(self, ck: str, word: str, tmp: str = "ra") -> None:
        self.lines.extend([
            f"    add {ck}, {ck}, {word}",
            f"    slli {tmp}, {ck}, 5",
            f"    xor {ck}, {ck}, {tmp}",
            f"    srli {tmp}, {ck}, 3",
            f"    xor {ck}, {ck}, {tmp}",
        ])

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _find_tool(base: str) -> str:
    for name in (f"{base}-16", base, f"{base}-17", f"{base}-18"):
        p = shutil.which(name)
        if p:
            return p
    raise RuntimeError(f"required LLVM tool {base!r} not found")


def assemble_code(asm_body: str) -> bytes:
    mc = _find_tool("llvm-mc")
    objcopy = _find_tool("llvm-objcopy")
    full = (
        "    .option norvc\n"
        '    .section .text,"ax",@progbits\n'
        "    .globl _entry\n"
        "_entry:\n"
        + asm_body
    )
    with tempfile.TemporaryDirectory(prefix="rk1828_nbuf_val_") as td:
        s = Path(td) / "p.s"
        o = Path(td) / "p.o"
        b = Path(td) / "p.bin"
        s.write_text(full, encoding="utf-8")
        proc = subprocess.run(
            [mc, "-triple=riscv32", "-mattr=+m,+a,+f,+v", "-filetype=obj", str(s), "-o", str(o)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"llvm-mc failed:\n{proc.stdout}\n{proc.stderr}")
        subprocess.run([objcopy, "-O", "binary", "--only-section=.text", str(o), str(b)], check=True)
        code = b.read_bytes()
    if not code or len(code) % 4 != 0:
        raise RuntimeError(f"assembled code length {len(code)} is not a positive multiple of 4")
    for off in range(0, len(code), 4):
        w = struct.unpack_from("<I", code, off)[0]
        if (w & 3) != 3:
            raise RuntimeError(f"compressed instruction at +0x{off:x}: 0x{w:08x}")
    return code


def wrap_image(code: bytes) -> bytes:
    hdr = bytearray(ENTRY_OFF)
    hdr[0:4] = b"RV32"
    struct.pack_into("<II", hdr, 0x04, RV32_VERSION, ENTRY_OFF)
    raw = bytes(hdr) + code
    pad = (-len(raw)) % 64
    return raw + b"\x00" * pad


def _emit_init_prefix(a: _Asm) -> None:
    """Gate 1 L1 NPU_INIT_PREFIX_EVENTS scalar equivalent."""
    a.li("t0", DDMA_BASE)
    a.li("t1", 0x3BAA4)
    a.emit("    sw t1, 4(t0)")
    a.li("t1", 0x30030000)
    a.emit("    sw t1, 8(t0)")
    a.li("t1", 0x0801C000)
    a.emit("    sw t1, 76(t0)")       # ADDR3 +0x4c
    # collapsed ddma handshake pair (r low4 -> w low0x70)
    a.emit("    lw t1, 4(zero)")
    a.emit("    srli t1, t1, 16")
    a.emit("    sw t1, 112(zero)")
    a.li("t1", 0x2AAA4)
    a.emit("    sw t1, 4(t0)")
    a.emit("    sw zero, 8(t0)")
    a.w32(0xFFF01010, 0x7007)
    a.w32(0xFFF05010, 0x700)
    a.w32(0xFFF00018, 0)
    a.w32(0xFFF01004, 0x3E)
    a.w32(0xFFF03004, 0x3E)
    a.w32(0xFFF04004, 0x3E)
    a.w32(0xFFF05004, 0x3E)


def _emit_overlap_check(a: _Asm, a_base: str, a_size, b_base: str, b_size, fail_label: str) -> None:
    """Reject if [a_base,a_base+a_size) and [b_base,b_base+b_size) overlap."""
    a._lbl += 1
    ok = f"noov_{a._lbl}"

    def add_size(dst: str, base: str, size) -> None:
        if isinstance(size, str):
            a.emit(f"    add {dst}, {base}, {size}")
        elif -2048 <= size <= 2047:
            a.emit(f"    addi {dst}, {base}, {size}")
        else:
            a.li("t2", size)
            a.emit(f"    add {dst}, {base}, t2")

    add_size("t0", b_base, b_size)
    a.emit(f"    bgeu {a_base}, t0, {ok}")
    add_size("t1", a_base, a_size)
    a.emit(f"    bltu {b_base}, t1, {fail_label}")
    a.emit(f"{ok}:")


def _emit_diag_write(
    a: _Asm,
    case: str,
    *,
    task_state: int,
    cleanup_magic: int,
    restore_performed: int,
    do_restore: bool,
    write_ack_zero: bool,
    finish_label: str = "finish_signal_spin",
    extra_flags: int = 0,
) -> None:
    if do_restore:
        a.li("t0", DDMA_BASE)
        a.li("t1", DEFAULT_AXI_SEL)
        a.emit("    sw t1, 4(t0)")
        a.emit("    sw zero, 8(t0)")
        a.emit("    sw zero, 172(t0)")
        a.emit("    fence iorw, iorw")
    a.li("t1", DIAG_MAGIC)
    a.emit(f"    sw t1, {D_OFF_MAGIC}(a7)")
    a.li("t1", DIAG_VERSION)
    a.emit(f"    sw t1, {D_OFF_VERSION}(a7)")
    a.li("t1", CASE_IDS[case])
    a.emit(f"    sw t1, {D_OFF_CASE}(a7)")
    a.emit(f"    sw a3, {D_OFF_STATUS}(a7)")
    a.emit(f"    sw a2, {D_OFF_STAGE}(a7)")
    a.li("t1", CASE_EVIDENCE[case])
    a.emit(f"    sw t1, {D_OFF_EVIDENCE}(a7)")
    a.li("t1", CASE_FLAGS[case] | extra_flags)
    a.emit(f"    sw t1, {D_OFF_FLAGS}(a7)")
    a.emit(f"    sw a4, {D_OFF_TEST_OFFSET}(a7)")
    a.emit(f"    sw a5, {D_OFF_TEST_SIZE}(a7)")
    a.li("t1", GUARD_BYTES)
    a.emit(f"    sw t1, {D_OFF_GUARD_BYTES}(a7)")
    a.emit(f"    sw a6, {D_OFF_POLL_LIMIT}(a7)")
    a.emit(f"    sw t3, {D_OFF_POLL_ITERS}(a7)")
    a.emit(f"    sw t5, {D_OFF_LAST_CSR}(a7)")
    a.emit(f"    sw t6, {D_OFF_EXIT_PATH}(a7)")
    if restore_performed:
        a.li("t1", DEFAULT_AXI_SEL)
        a.emit(f"    sw t1, {D_OFF_RESTORE_AXI}(a7)")
        a.emit(f"    sw zero, {D_OFF_RESTORE_ADDR_SEL}(a7)")
        a.emit(f"    sw zero, {D_OFF_RESTORE_ADDR7}(a7)")
    else:
        a.emit(f"    sw zero, {D_OFF_RESTORE_AXI}(a7)")
        a.emit(f"    sw zero, {D_OFF_RESTORE_ADDR_SEL}(a7)")
        a.emit(f"    sw zero, {D_OFF_RESTORE_ADDR7}(a7)")
    a.li("t1", cleanup_magic)
    a.emit(f"    sw t1, {D_OFF_CLEANUP_MAGIC}(a7)")
    a.li("t1", 0)
    a.emit(f"    sw t1, {D_OFF_RESERVED}(a7)")
    a.emit(f"    lw t1, {ARG_OFF_SEED}(a1)")
    a.emit(f"    sw t1, {D_OFF_AUX0}(a7)")
    a.li("t1", task_state)
    a.emit(f"    sw t1, {D_OFF_TASK_STATE}(a7)")
    a.li("t1", restore_performed)
    a.emit(f"    sw t1, {D_OFF_RESTORE_PERFORMED}(a7)")
    if write_ack_zero:
        a.emit(f"    sw zero, {D_OFF_ACK_PERFORMED}(a7)")
    a.emit(f"    j {finish_label}")


def _emit_cleanup_and_tails(a: _Asm, case: str, extra_flags: int = 0) -> None:
    # Pre-readiness address-safety failure: path modification is NOT qualified.
    # Do not touch DDMA (no config, no restore), do not write result/arg memory,
    # and do not claim the engine is idle; only signal completion and stop.
    a.emit("fatal_no_diag:")
    a.emit("    j finish_signal_spin")

    a.emit("abnormal:")
    a.li("a3", STATUS_ABNORMAL_ARG)
    a.li("a2", STAGE_ABNORMAL)
    a.li("t6", EXIT_ABNORMAL)
    a.emit("    j cleanup_prestart")

    for label, status, stage in (
        ("guard_fail", STATUS_GUARD_FAIL, STAGE_GUARD_FAIL),
        ("isolation_fail", STATUS_ISOLATION_FAIL, STAGE_DATA_FAIL),
        ("data_fail", STATUS_DATA_MISMATCH, STAGE_DATA_FAIL),
    ):
        a.emit(f"{label}:")
        a.li("a3", status)
        a.li("a2", stage)
        a.li("t6", EXIT_ABNORMAL)
        a.emit("    j cleanup_safe_completed")

    # Normal / post-task error safe cleanup: task completed or synchronous test done.
    a.emit("cleanup_safe_completed:")
    _emit_diag_write(
        a, case,
        task_state=TASK_COMPLETED,
        cleanup_magic=CLEANUP_MAGIC,
        restore_performed=1,
        do_restore=True,
        write_ack_zero=(case == "N2"),
        extra_flags=extra_flags,
    )

    # Pre-start functional abnormal (address safety already passed): no task launched; safe restore allowed.
    a.emit("cleanup_prestart:")
    _emit_diag_write(
        a, case,
        task_state=TASK_NOT_STARTED,
        cleanup_magic=CLEANUP_MAGIC,
        restore_performed=1,
        do_restore=True,
        write_ack_zero=True,
        extra_flags=extra_flags,
    )

    # Post-kick timeout: task state UNKNOWN, MUST NOT touch DDMA path registers.
    a.emit("cleanup_timeout_unknown:")
    _emit_diag_write(
        a, case,
        task_state=TASK_TIMEOUT_UNKNOWN,
        cleanup_magic=TIMEOUT_FINAL_MAGIC,
        restore_performed=0,
        do_restore=False,
        write_ack_zero=True,
        extra_flags=extra_flags,
    )

    # Entry readiness timeout: pre-existing engine state unknown; no task of ours
    # was launched and no DDMA writes/restore are allowed.
    a.emit("cleanup_readiness_timeout_unknown:")
    _emit_diag_write(
        a, case,
        task_state=TASK_EXISTING_UNKNOWN,
        cleanup_magic=TIMEOUT_FINAL_MAGIC,
        restore_performed=0,
        do_restore=False,
        write_ack_zero=True,
        extra_flags=extra_flags,
    )

    a.emit("finish_signal_spin:")
    a.emit("    fence iorw, iorw")
    a.li("t0", 0xFFF00000)
    a.li("t1", 1)
    a.emit("    sw t1, 96(t0)")   # PC+0x60 completion IRQ
    a.emit("spin_forever:")
    a.emit("    jal zero, spin_forever")


def _emit_prologue(a: _Asm, case: str, *, shadow_variant: bool = False) -> None:
    a.emit("    auipc a0, 0")
    a.emit(f"    addi a0, a0, -{ENTRY_OFF}")
    a.emit("    lw a1, 16(a0)")
    for reg in ("a2", "a3", "a4", "a5", "a6", "a7", "t3", "t5", "t6"):
        a.emit(f"    addi {reg}, zero, 0")
    # Validate image base and arg pointer BEFORE reading arg memory.
    a.li("t0", DRAM_LOCAL_LIMIT - IMAGE_WINDOW_BYTES)
    a.emit("    bltu t0, a0, fatal_no_diag")
    a.emit("    beq a1, zero, fatal_no_diag")
    a.emit(f"    andi t0, a1, {ARG_ALIGN - 1}")
    a.emit("    bne t0, zero, fatal_no_diag")
    a.li("t0", DRAM_LOCAL_LIMIT - ARG_BYTES)
    a.emit("    bltu t0, a1, fatal_no_diag")
    _emit_overlap_check(a, "a1", ARG_BYTES, "a0", IMAGE_WINDOW_BYTES, "fatal_no_diag")

    # Read fields only after arg pointer passes structural checks.
    a.emit(f"    lw a7, {ARG_OFF_RESULT}(a1)")
    a.emit(f"    lw a4, {ARG_OFF_OFFSET}(a1)")
    a.emit(f"    lw a5, {ARG_OFF_SIZE}(a1)")
    a.emit(f"    lw a6, {ARG_OFF_POLL_LIMIT}(a1)")
    if shadow_variant:
        # P2-F decoupled DRAM shadow address (arg +0x28); validated below after size.
        a.emit(f"    lw t3, {ARG_OFF_SHADOW}(a1)")

    # Result address structural validation + non-overlap with arg/image.
    a.emit("    beq a7, zero, fatal_no_diag")
    a.emit(f"    andi t0, a7, {RESULT_ALIGN - 1}")
    a.emit("    bne t0, zero, fatal_no_diag")
    a.li("t0", DRAM_LOCAL_LIMIT - DIAG_BYTES)
    a.emit("    bltu t0, a7, fatal_no_diag")
    _emit_overlap_check(a, "a7", DIAG_BYTES, "a0", IMAGE_WINDOW_BYTES, "fatal_no_diag")
    _emit_overlap_check(a, "a7", DIAG_BYTES, "a1", ARG_BYTES, "fatal_no_diag")

    # Size / alignment / overflow-safe NBUF range checks.
    a.li("t0", 4)
    a.emit("    bltu a5, t0, fatal_no_diag")
    a.li("t0", MAX_COPY_SIZE)
    a.emit("    bltu t0, a5, fatal_no_diag")
    a.emit("    andi t0, a5, 3")
    a.emit("    bne t0, zero, fatal_no_diag")
    a.emit("    andi t0, a4, 3")
    a.emit("    bne t0, zero, fatal_no_diag")
    a.li("t0", GUARD_BYTES)
    a.emit("    bltu a4, t0, fatal_no_diag")
    a.li("t0", NBUF_USABLE_BYTES)
    a.emit("    bgeu a4, t0, fatal_no_diag")
    # R2-1: reject offset > usable - guard first, then compare size against the
    # guaranteed non-negative remainder; no unsigned subtraction underflow.
    a.li("t0", NBUF_USABLE_BYTES - GUARD_BYTES)
    a.emit("    bltu t0, a4, fatal_no_diag")
    a.emit("    sub t0, t0, a4")
    a.emit("    bltu t0, a5, fatal_no_diag")

    if shadow_variant:
        # Independent DRAM shadow pointer: 4-byte aligned and [shadow, shadow+size)
        # within DRAM local window using subtraction (no 32-bit overflow).
        a.emit("    andi t0, t3, 3")
        a.emit("    bne t0, zero, fatal_no_diag")
        a.li("t0", DRAM_LOCAL_LIMIT)
        a.emit("    sub t0, t0, a5")
        a.emit("    bltu t0, t3, fatal_no_diag")

    # Source/destination structural checks and pairwise overlap with all ranges.
    a.emit(f"    lw t4, {ARG_OFF_SRC}(a1)")
    a.emit("    andi t0, t4, 3")
    a.emit("    bne t0, zero, fatal_no_diag")
    a.li("t0", DRAM_LOCAL_LIMIT)
    a.emit("    sub t0, t0, a5")
    a.emit("    bltu t0, t4, fatal_no_diag")
    a.emit(f"    lw ra, {ARG_OFF_DST}(a1)")
    a.emit("    andi t0, ra, 3")
    a.emit("    bne t0, zero, fatal_no_diag")
    a.li("t0", DRAM_LOCAL_LIMIT)
    a.emit("    sub t0, t0, a5")
    a.emit("    bltu t0, ra, fatal_no_diag")

    # Pairwise non-overlap among IMG/ARG/RES/SRC(t4)/DST(ra)/SHADOW(reg,a5).
    shadow_base = "t3" if shadow_variant else "a4"
    pairs = [
        ("a0", IMAGE_WINDOW_BYTES, "a1", ARG_BYTES),
        ("a0", IMAGE_WINDOW_BYTES, "a7", DIAG_BYTES),
        ("a0", IMAGE_WINDOW_BYTES, "t4", "a5"),
        ("a0", IMAGE_WINDOW_BYTES, "ra", "a5"),
        ("a0", IMAGE_WINDOW_BYTES, shadow_base, "a5"),
        ("a1", ARG_BYTES, "a7", DIAG_BYTES),
        ("a1", ARG_BYTES, "t4", "a5"),
        ("a1", ARG_BYTES, "ra", "a5"),
        ("a1", ARG_BYTES, shadow_base, "a5"),
        ("a7", DIAG_BYTES, "t4", "a5"),
        ("a7", DIAG_BYTES, "ra", "a5"),
        ("a7", DIAG_BYTES, shadow_base, "a5"),
        ("t4", "a5", "ra", "a5"),
        ("t4", "a5", shadow_base, "a5"),
        ("ra", "a5", shadow_base, "a5"),
    ]
    for abase, asize, bbase, bsize in pairs:
        _emit_overlap_check(a, abase, asize, bbase, bsize, "fatal_no_diag")

    a.li("a2", STAGE_VALIDATE)


def _emit_functional_param_checks(a: _Asm, case: str) -> None:
    """Functional parameter checks AFTER entry readiness is confirmed.

    Address safety (including result-write eligibility) is already validated in the
    prologue.  Running these checks after readiness ensures a busy pre-existing task
    takes the existing_unknown/no-restore path rather than an abnormal restore path.
    """
    a.emit(f"    lw t0, {ARG_OFF_MAGIC}(a1)")
    a.li("t1", ARG_MAGIC)
    a.emit("    bne t0, t1, abnormal")
    a.emit(f"    lw t0, {ARG_OFF_CASE}(a1)")
    a.li("t1", CASE_IDS[case])
    a.emit("    bne t0, t1, abnormal")
    a.emit(f"    lw t0, {ARG_OFF_GUARD}(a1)")
    a.li("t1", GUARD_BYTES)
    a.emit("    bne t0, t1, abnormal")
    a.emit("    beq a6, zero, abnormal")
    a.li("a2", STAGE_VALIDATE)


def _emit_descriptor(a: _Asm) -> None:
    # Gate 1 Copy order: DPU group (32 words incl dynamic word5), DPU tail (4),
    # RDMA group (28 words incl dynamic word6). Dynamic words are written in place.
    a.emit(f"    lw t1, {ARG_OFF_SIZE}(a1)")
    a.emit("    srli t1, t1, 1")
    a.emit("    addi t2, t1, -1")          # em1
    a.emit("    slli ra, t2, 16")
    a.emit("    or ra, ra, t2")            # (em1<<16)|em1
    a.li("t0", DPU_WORDS_BASE)
    for i, w in enumerate(DPU_COPY_WORDS):
        if i == 5:
            a.emit(f"    sw ra, {4 * i}(t0)")
        else:
            a.li("t1", w)
            a.emit(f"    sw t1, {4 * i}(t0)")
    a.li("t0", DPU_TAIL_BASE)
    for i, w in enumerate(DPU_TAIL_WORDS):
        a.li("t1", w)
        a.emit(f"    sw t1, {4 * i}(t0)")
    a.li("t0", DPU_RDMA_BASE)
    for i, w in enumerate(RDMA_COPY_WORDS):
        if i == 6:
            a.emit(f"    sw t2, {4 * i}(t0)")
        else:
            a.li("t1", w)
            a.emit(f"    sw t1, {4 * i}(t0)")


def _emit_ddma_config(a: _Asm, case: str) -> None:
    cfg = CASE_CONFIG[case]
    a.li("t0", DDMA_AXI_SEL)
    a.li("t1", cfg["axi_sel"])
    a.emit("    sw t1, 0(t0)")
    a.li("t0", DDMA_ADDR_SEL)
    a.li("t1", cfg["addr_sel"])
    a.emit("    sw t1, 0(t0)")
    a.li("t0", DDMA_ADDR7)
    a.li("t1", cfg["addr7"])
    a.emit("    sw t1, 0(t0)")


def _emit_restore_defaults(a: _Asm) -> None:
    a.li("t0", DDMA_AXI_SEL)
    a.li("t1", DEFAULT_AXI_SEL)
    a.emit("    sw t1, 0(t0)")
    a.li("t0", DDMA_ADDR_SEL)
    a.emit("    sw zero, 0(t0)")
    a.li("t0", DDMA_ADDR7)
    a.emit("    sw zero, 0(t0)")


def _emit_ack(a: _Asm) -> None:
    a.li("t0", PC_ACK_40)
    a.li("t1", 0x007FFFFF)
    a.emit("    sw t1, 0(t0)")
    a.li("t0", PC_ACK_804)
    a.li("t1", 1)
    a.emit("    sw t1, 0(t0)")


def _emit_ack_field_one(a: _Asm) -> None:
    a.li("t0", D_OFF_ACK_PERFORMED)
    a.emit("    add t0, a7, t0")
    a.li("t1", 1)
    a.emit("    sw t1, 0(t0)")


def _emit_entry_readiness_gate(a: _Asm) -> None:
    """Entry idle gate BEFORE any DDMA/NBUF prep or descriptor writes.

    Pre-submit L1 semantics: zero passes; busy waits; non-busy non-zero ACKs.
    Persistent busy means a pre-existing engine task is not confirmed idle:
    no DDMA restore is allowed and task_state=existing_unknown.
    """
    a.li("t3", 0)
    a.li("t5", 0)
    a.emit("readiness_loop:")
    a.emit("    csrr t5, 0x7d0")
    a.emit("    beq t5, zero, readiness_done")
    a.li("t1", 0x80000300)
    a.emit("    and t0, t5, t1")
    a.li("t2", 0x80000000)
    a.emit("    beq t0, t2, readiness_wait")
    _emit_ack(a)
    a.emit("    j readiness_done")
    a.emit("readiness_wait:")
    a.emit("    addi t3, t3, 1")
    a.emit("    bltu t3, a6, readiness_loop")
    a.li("a3", STATUS_READINESS_TIMEOUT)
    a.li("a2", STAGE_READINESS_TIMEOUT)
    a.li("t6", EXIT_READINESS_TIMEOUT)
    a.emit("    j cleanup_readiness_timeout_unknown")
    a.emit("readiness_done:")
    a.li("t3", 0)
    a.li("t5", 0)
    a.li("t6", 0)


def _emit_kick_and_post_poll(a: _Asm) -> None:
    # Post-submit wait: zero AND busy both wait; only nonzero non-busy completes+ACKs.
    a.li("t3", 0)
    a.li("t5", 0)
    a.li("t6", 0)
    a.li("t0", PC_KICK)
    a.li("t1", 24)
    a.emit("    sw t1, 0(t0)")
    a.li("a2", STAGE_POLL)
    a.emit("post_poll_loop:")
    a.emit("    csrr t5, 0x7d0")
    a.emit("    beq t5, zero, post_poll_wait")
    a.li("t1", 0x80000300)
    a.emit("    and t0, t5, t1")
    a.li("t2", 0x80000000)
    a.emit("    beq t0, t2, post_poll_wait")
    _emit_ack(a)
    _emit_ack_field_one(a)
    a.emit("    j post_poll_done")
    a.emit("post_poll_wait:")
    a.emit("    addi t3, t3, 1")
    a.emit("    bltu t3, a6, post_poll_loop")
    a.li("a3", STATUS_POLL_TIMEOUT)
    a.li("a2", STAGE_TIMEOUT)
    a.li("t6", EXIT_POLL_TIMEOUT)
    a.emit("    j cleanup_timeout_unknown")
    a.emit("post_poll_done:")


def _emit_ptr_checksum_loop(a: _Asm, prefix: str, src_arg_off: int) -> None:
    a.emit(f"    lw t0, {src_arg_off}(a1)")
    a.emit(f"    lw t4, {ARG_OFF_SIZE}(a1)")
    a.emit("    srli t4, t4, 2")
    a.li("t2", 0)
    a.emit(f"{prefix}_loop:")
    a.emit("    lw t1, 0(t0)")
    a.checksum_update("t2", "t1")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_loop")


def _emit_nbuf_path_config(a: _Asm) -> None:
    _emit_ddma_config(a, "N2")


def _emit_guard_init(a: _Asm, prefix: str) -> None:
    a.emit("    addi t0, a4, -256")
    a.li("t1", GUARD_SENTINEL)
    a.li("t4", GUARD_BYTES // 4)
    a.emit(f"{prefix}_before_init:")
    a.emit("    sw t1, 0(t0)")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_before_init")
    a.emit("    add t0, a4, a5")
    a.li("t1", GUARD_SENTINEL)
    a.li("t4", GUARD_BYTES // 4)
    a.emit(f"{prefix}_after_init:")
    a.emit("    sw t1, 0(t0)")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_after_init")


def _emit_guard_check(a: _Asm, prefix: str) -> None:
    a.emit("    addi t0, a4, -256")
    a.li("t4", GUARD_BYTES // 4)
    a.emit(f"{prefix}_before_check:")
    a.emit("    lw t1, 0(t0)")
    a.li("ra", GUARD_SENTINEL)
    a.emit("    bne t1, ra, guard_fail")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_before_check")
    a.emit("    add t0, a4, a5")
    a.li("t4", GUARD_BYTES // 4)
    a.emit(f"{prefix}_after_check:")
    a.emit("    lw t1, 0(t0)")
    a.li("ra", GUARD_SENTINEL)
    a.emit("    bne t1, ra, guard_fail")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_after_check")


def _emit_pattern_write_nbuf(a: _Asm, prefix: str) -> None:
    a.emit("    addi t0, a4, 0")
    a.emit("    srli t4, a5, 2")
    a.li("t1", PATTERN_STEP)
    a.li("t2", 0)
    a.emit(f"{prefix}_write_loop:")
    a.emit("    sw a0, 0(t0)")
    a.checksum_update("t2", "a0")
    a.emit("    add a0, a0, t1")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_write_loop")


def _emit_pattern_read_nbuf(a: _Asm, prefix: str) -> None:
    a.emit("    addi t0, a4, 0")
    a.emit("    srli t4, a5, 2")
    a.li("t2", 0)
    a.emit(f"{prefix}_read_loop:")
    a.emit("    lw t1, 0(t0)")
    a.checksum_update("t2", "t1")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_read_loop")


def _emit_shadow_check_dram(a: _Asm, prefix: str, bad_label: str = "isolation_fail",
                            *, shadow_variant: bool = False) -> None:
    if shadow_variant:
        a.emit(f"    lw t0, {ARG_OFF_SHADOW}(a1)")
    else:
        a.emit("    addi t0, a4, 0")
    a.emit(f"    lw t4, {ARG_OFF_SIZE}(a1)")
    a.emit("    srli t4, t4, 2")
    a.li("t2", 0)
    a.emit(f"{prefix}_loop:")
    a.emit("    lw t1, 0(t0)")
    a.li("ra", SHADOW_SENTINEL)
    a.emit(f"    bne t1, ra, {bad_label}")
    a.checksum_update("t2", "t1", tmp="a0")
    a.emit("    addi t0, t0, 4")
    a.emit("    addi t4, t4, -1")
    a.emit(f"    bne t4, zero, {prefix}_loop")


def _emit_normal_fields(a: _Asm, *, guard_required: bool, shadow_required: bool) -> None:
    a.li("t1", 1)
    a.emit(f"    sw t1, {D_OFF_BOUNDS_OK}(a7)")
    a.emit(f"    sw t1, {D_OFF_READBACK_OK}(a7)")
    if guard_required:
        a.emit(f"    sw t1, {D_OFF_GUARD_OK}(a7)")
        a.li("t1", GUARD_SENTINEL)
        a.emit(f"    sw t1, {D_OFF_GUARD_BEFORE_WORD}(a7)")
        a.emit(f"    sw t1, {D_OFF_GUARD_AFTER_WORD}(a7)")
    if shadow_required:
        a.li("t1", 1)
        a.emit(f"    sw t1, {D_OFF_SHADOW_OK}(a7)")
    else:
        a.li("t1", 2)
        a.emit(f"    sw t1, {D_OFF_SHADOW_OK}(a7)")
        a.emit(f"    sw t1, {D_OFF_GUARD_OK}(a7)")
        a.emit(f"    sw zero, {D_OFF_GUARD_BEFORE_WORD}(a7)")
        a.emit(f"    sw zero, {D_OFF_GUARD_AFTER_WORD}(a7)")


def _set_normal_done(a: _Asm) -> None:
    a.li("a3", STATUS_PASS)
    a.li("a2", STAGE_DONE)
    a.li("t6", EXIT_NORMAL)
    a.emit("    j cleanup_safe_completed")


def generate_case(case: str, *, shadow_variant: bool = False) -> GeneratedProgram:
    if case not in ("N0", "N1", "N2", "N3"):
        raise ValueError(f"unknown case {case!r}")
    if shadow_variant and case == "N0":
        raise ValueError("N0 has no DRAM shadow; P2-F variant is only for N1/N2/N3")
    out_case = f"{case}-D" if shadow_variant else case
    variant_flags = SHADOW_VARIANT_FLAGS if shadow_variant else 0
    a = _Asm()
    _emit_prologue(a, case, shadow_variant=shadow_variant)
    _emit_entry_readiness_gate(a)
    _emit_functional_param_checks(a, case)
    a.li("a2", STAGE_INIT)
    _emit_init_prefix(a)

    if case == "N0":
        a.li("a2", STAGE_CONFIG)
        _emit_descriptor(a)
        # Gate 1 Copy order: destination pointer first, then DPU_RDMA source pointer.
        a.emit(f"    lw t1, {ARG_OFF_DST}(a1)")
        a.w32_reg(DPU_DST, "t1")
        a.emit(f"    lw t1, {ARG_OFF_SRC}(a1)")
        a.w32_reg(DPU_RDMA_SRC, "t1")
        # N0 uses init-prefix defaults (no extra DDMA config writes) to match Gate 1 Copy.
        _emit_kick_and_post_poll(a)
        a.li("a2", STAGE_CHECK)
        _emit_ptr_checksum_loop(a, "n0_src", ARG_OFF_SRC)
        a.emit(f"    sw t2, {D_OFF_SOURCE_CKSUM}(a7)")
        _emit_ptr_checksum_loop(a, "n0_dst", ARG_OFF_DST)
        a.emit(f"    lw t1, {D_OFF_SOURCE_CKSUM}(a7)")
        a.emit("    bne t2, t1, data_fail")
        a.emit(f"    sw t2, {D_OFF_READBACK_CKSUM}(a7)")
        _emit_normal_fields(a, guard_required=False, shadow_required=False)
        _set_normal_done(a)

    elif case == "N2":
        a.emit(f"    lw a0, {ARG_OFF_SEED}(a1)")
        a.li("a2", STAGE_PREP)
        _emit_nbuf_path_config(a)
        _emit_guard_init(a, "n2")
        _emit_pattern_write_nbuf(a, "n2")
        a.emit("    addi a0, t2, 0")
        _emit_pattern_read_nbuf(a, "n2")
        a.emit("    bne t2, a0, isolation_fail")
        _emit_guard_check(a, "n2")
        _emit_restore_defaults(a)
        a.emit(f"    sw a0, {D_OFF_SOURCE_CKSUM}(a7)")
        a.emit(f"    sw t2, {D_OFF_READBACK_CKSUM}(a7)")
        _emit_shadow_check_dram(a, "n2_shadow", shadow_variant=shadow_variant)
        a.emit(f"    sw t2, {D_OFF_SHADOW_CKSUM}(a7)")
        _emit_normal_fields(a, guard_required=True, shadow_required=True)
        _set_normal_done(a)

    elif case == "N1":
        a.li("a2", STAGE_PREP)
        _emit_ptr_checksum_loop(a, "n1_src", ARG_OFF_SRC)
        a.emit(f"    sw t2, {D_OFF_SOURCE_CKSUM}(a7)")
        _emit_nbuf_path_config(a)
        _emit_guard_init(a, "n1")
        a.emit("    addi t0, a4, 0")
        a.emit("    srli t4, a5, 2")
        a.li("t1", SHADOW_SENTINEL)
        a.emit("n1_target_init:")
        a.emit("    sw t1, 0(t0)")
        a.emit("    addi t0, t0, 4")
        a.emit("    addi t4, t4, -1")
        a.emit("    bne t4, zero, n1_target_init")
        _emit_restore_defaults(a)
        a.li("a2", STAGE_CONFIG)
        _emit_descriptor(a)
        a.w32_reg(DPU_DST, "a4")
        a.emit(f"    lw t1, {ARG_OFF_SRC}(a1)")
        a.w32_reg(DPU_RDMA_SRC, "t1")
        _emit_ddma_config(a, "N1")
        _emit_kick_and_post_poll(a)
        a.li("a2", STAGE_CHECK)
        _emit_restore_defaults(a)
        _emit_nbuf_path_config(a)
        _emit_guard_check(a, "n1")
        a.emit("    addi t0, a4, 0")
        a.emit("    srli t4, a5, 2")
        a.li("t2", 0)
        a.emit("n1_readback:")
        a.emit("    lw t1, 0(t0)")
        a.checksum_update("t2", "t1")
        a.emit("    addi t0, t0, 4")
        a.emit("    addi t4, t4, -1")
        a.emit("    bne t4, zero, n1_readback")
        _emit_restore_defaults(a)
        a.emit(f"    lw t1, {D_OFF_SOURCE_CKSUM}(a7)")
        a.emit("    bne t2, t1, isolation_fail")
        a.emit(f"    sw t2, {D_OFF_READBACK_CKSUM}(a7)")
        _emit_shadow_check_dram(a, "n1_shadow", shadow_variant=shadow_variant)
        a.emit(f"    sw t2, {D_OFF_SHADOW_CKSUM}(a7)")
        _emit_normal_fields(a, guard_required=True, shadow_required=True)
        _set_normal_done(a)

    elif case == "N3":
        a.emit(f"    lw a0, {ARG_OFF_SEED}(a1)")
        a.li("a2", STAGE_PREP)
        _emit_nbuf_path_config(a)
        _emit_guard_init(a, "n3")
        _emit_pattern_write_nbuf(a, "n3")
        a.emit("    addi a0, t2, 0")
        _emit_restore_defaults(a)
        a.li("a2", STAGE_CONFIG)
        _emit_descriptor(a)
        a.emit(f"    lw t1, {ARG_OFF_DST}(a1)")
        a.w32_reg(DPU_DST, "t1")
        a.w32_reg(DPU_RDMA_SRC, "a4")
        _emit_ddma_config(a, "N3")
        _emit_kick_and_post_poll(a)
        a.li("a2", STAGE_CHECK)
        _emit_restore_defaults(a)
        a.emit(f"    sw a0, {D_OFF_SOURCE_CKSUM}(a7)")
        _emit_nbuf_path_config(a)
        _emit_guard_check(a, "n3")
        _emit_restore_defaults(a)
        _emit_ptr_checksum_loop(a, "n3_dst", ARG_OFF_DST)
        a.emit(f"    lw t1, {D_OFF_SOURCE_CKSUM}(a7)")
        a.emit("    bne t2, t1, isolation_fail")
        a.emit(f"    sw t2, {D_OFF_READBACK_CKSUM}(a7)")
        _emit_shadow_check_dram(a, "n3_shadow", shadow_variant=shadow_variant)
        a.emit(f"    sw t2, {D_OFF_SHADOW_CKSUM}(a7)")
        _emit_normal_fields(a, guard_required=True, shadow_required=True)
        _set_normal_done(a)

    _emit_cleanup_and_tails(a, case, extra_flags=variant_flags)
    asm_body = a.text()
    code = assemble_code(asm_body)
    image = wrap_image(code)
    if shadow_variant:
        prereq = {"N1": ["N2-D"], "N2": [], "N3": ["N2-D"]}[case]
    else:
        prereq = {"N0": [], "N1": ["N2"], "N2": [], "N3": ["N2"]}[case]
    metadata = {
        "case": out_case,
        "base_case": case,
        "case_id": CASE_IDS[case],
        "entry_off": ENTRY_OFF,
        "image_base_default": DEFAULT_IMAGE_BASE,
        "image_bytes": len(image),
        "code_bytes": len(code),
        "code_sha256": hashlib.sha256(code).hexdigest(),
        "image_sha256": hashlib.sha256(image).hexdigest(),
        "ddma_config": dict(CASE_CONFIG[case]),
        "evidence_level": {
            0: "verified_device_existing",
            1: "vendor_static",
            2: "provisional_assumed",
        }[CASE_EVIDENCE[case]],
        "flags": CASE_FLAGS[case] | variant_flags,
        "prerequisites": prereq,
        "assumes_unverified_capability": case == "N3",
        "requires_hardware_validation": case in ("N1", "N2", "N3"),
        "hardware_verified": False,
        "submission_path": "independent_offline_only",
        "official_gate": False,
        "diagnostic_version": DIAG_VERSION,
        "protocol_revision": "P2-F" if shadow_variant else "P2-D-R3",
        "shadow_variant": bool(shadow_variant),
        "shadow_mode": "independent_dram" if shadow_variant else "same_offset",
        "same_offset_alias_isolation": "unverified" if shadow_variant else "present_r3",
        "build": {
            "generator": "tools/rk1828_nbuf_validation_programs.py",
            "abi": "NBVA-v1",
            "rule_u10_gprs": "zero,ra,t0..t6,a0..a7",
            "uncompressed": True,
            "shadow_arg_offset": ARG_OFF_SHADOW if shadow_variant else None,
        },
    }
    return GeneratedProgram(out_case, image, code, asm_body, ENTRY_OFF, metadata)


def generate_all() -> dict[str, GeneratedProgram]:
    return {case: generate_case(case) for case in ("N0", "N1", "N2", "N3")}


def generate_all_shadow_variants() -> dict[str, GeneratedProgram]:
    return {
        "N1-D": generate_case("N1", shadow_variant=True),
        "N2-D": generate_case("N2", shadow_variant=True),
        "N3-D": generate_case("N3", shadow_variant=True),
    }


if __name__ == "__main__":
    import json

    progs = generate_all()
    print(json.dumps({k: v.metadata for k, v in progs.items()}, indent=2))
