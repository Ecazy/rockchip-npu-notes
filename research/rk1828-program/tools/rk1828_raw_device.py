#!/usr/bin/env python3
"""RK1828 `.rknn`-free Raw Direct Control Python SDK, L0/L1 RV32 executors, and NOC probe.

Wraps zero-dependency `tools/librk1828_raw.so` (`ctypes`) or `SimulatedRawBackend` (offline)
to provide:
  - Explicit physical DRAM (`n0_heap..n3_heap` 40-bit `ep_paddr` + 30-bit `local_addr`) and
    on-chip `CBUF` (`0x1040000000`) allocation & zero-copy `PCIE_EP_DMA_XFER_BLOCK` transfers;
  - L0 bare RV32 kernel submission (`raw_submit_rv32`) with static register-whitelist audit
    (`zero, ra, t0..t6, a0..a7` + RVV only; `s0..s11/sp/gp/tp` forbidden per hardware rule U-10);
  - L1 register-descriptor list micro-executor (`raw_submit_descriptors`, `"L1DS"` command
    stream driving `PC`, `CNA`, `CORE`, `DPU`, `DPU_RDMA`, `DDMA` with 16B-aligned RVV bursts
    and bounded `CSR 0x7d0` polling);
  - Multi-core async/sync submission across arbitrary cores `0..3` (including non-contiguous
    `[0, 2]` / `0x5` and `[1, 3]` / `0xa`) + non-power-cycle millisecond per-core soft reset
    returning exact halted RV32 `pc` & `raw_status`;
  - Hardware `FlexNoC PacketProbe` + per-core local NPU NOC DRAM/CBUF bandwidth telemetry.
"""
from __future__ import annotations

import ctypes
import dataclasses
import functools
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import traceback
from pathlib import Path
from typing import Sequence

DEFAULT_DEV = "/dev/pcie-rkep-0000:02:00.0"
DEFAULT_MUTEX = "/tmp/rk1828-host-client.lock"
DEFAULT_SO_PATH = Path(__file__).resolve().parent / "librk1828_raw.so"

RK1828_RAW_ABI_VERSION = 0x00010000
RK1828_RAW_SERVICE_MAGIC = 0x52415732  # "RAW2"
RK1828_RAW_PATCH_VERSION = 0x00020001  # RTOS event/mq wait build

POOL_DRAM = 0
POOL_CBUF = 1

ALLOC_ZERO = 0x1

SUBMIT_ASYNC = 0x0
SUBMIT_SYNC = 0x1

MMIO_DOMAIN_SUBSOC = 3
MMIO_DOMAIN_NODE2 = 4

ERR_CORE_TIMEOUT_RESET = -110
ERR_BRIDGE_TIMEOUT = -62
ERR_SESSION_TAINTED = -77
BRIDGE_ERR_MAGIC0 = 0x52415745  # "RAWE"
BRIDGE_ERR_MAGIC1 = 0x42524447  # "BRDG"


def normalize_npu_local_addr(addr: int) -> int:
    """Convert 64-bit ep_paddr or 32-bit local_addr to NPU core 32-bit local address.

    - DRAM banks (`0x400000000 + b * 0x40000000`, Window 0): `0x00000000..0x3fffffff`.
    - Shared on-chip CBUF (`0x1040000000..0x1040020000`, Window 1): `0x40000000..0x7fffffff`.
    """
    v = int(addr)
    if v > 0xFFFFFFFF:
        return (v & 0x7FFFFFFF) if ((v >> 32) == 0x10) else (v & 0x3FFFFFFF)
    return v & 0x7FFFFFFF

RV32_ENTRY_OFF = 0x100  # Separate 256-byte RV32 I-cache fetch line from 64-byte host/node2 header!
L0_HANG_REL_PC = 0x10  # infinite loop at entry_off + 0x10 == 0x110

L1_MAGIC = 0x4C314453  # "L1DS"
L1_META_MAGIC = 0x4C314D44  # "L1MD" metadata block at image +0x60 for offline simulator
L1_META_OFF = 0x60
L1_META_MAX_ACTIONS = 11
L1_OP_END = 0
L1_OP_NOP = 1
L1_OP_WRITE32 = 2
L1_OP_WRITE16 = 3
L1_OP_READ32_DISCARD = 4
L1_OP_DDMA_HANDSHAKE = 5
L1_OP_VEC32 = 6
L1_OP_VEC16 = 7
L1_OP_POLL_7D0 = 8

# Standard per-submit hardware engine initialization prefix (verified on S0 + Layer-0)
NPU_INIT_PREFIX_EVENTS: tuple[dict, ...] = (
    {"kind": "w", "addr": 0xFFF02404, "value": 0x3BAA4},
    {"kind": "w", "addr": 0xFFF02408, "value": 0x30030000},
    {"kind": "w", "addr": 0xFFF0244C, "value": 0x0801C000},
    {"kind": "r", "addr": 0x4},
    {"kind": "w", "addr": 0x70, "value": 0x0},
    {"kind": "w", "addr": 0xFFF02404, "value": 0x2AAA4},
    {"kind": "w", "addr": 0xFFF02408, "value": 0x0},
    {"kind": "r", "addr": 0x964},
    {"kind": "r", "addr": 0xA18},
    {"kind": "r", "addr": 0x9CC},
    {"kind": "r", "addr": 0x9D0},
    {"kind": "r", "addr": 0xA50},
    {"kind": "r", "addr": 0xA58},
    {"kind": "r", "addr": 0x9D8},
    {"kind": "w", "addr": 0xFFF01010, "value": 0x7007},
    {"kind": "w", "addr": 0xFFF05010, "value": 0x700},
    {"kind": "w", "addr": 0xFFF00018, "value": 0x0},
    {"kind": "w", "addr": 0xFFF01004, "value": 0x3E},
    {"kind": "w", "addr": 0xFFF03004, "value": 0x3E},
    {"kind": "w", "addr": 0xFFF04004, "value": 0x3E},
    {"kind": "w", "addr": 0xFFF05004, "value": 0x3E},
)

# Allowed scalar integer GPR numbers on NPU embedded RV32 (U-10: zero, ra, t0..t6, a0..a7 ONLY)
ALLOWED_RV32_GPRS = frozenset({0, 1, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31})
FORBIDDEN_RV32_GPR_NAMES = {
    2: "sp",
    3: "gp",
    4: "tp",
    8: "s0/fp",
    9: "s1",
    18: "s2",
    19: "s3",
    20: "s4",
    21: "s5",
    22: "s6",
    23: "s7",
    24: "s8",
    25: "s9",
    26: "s10",
    27: "s11",
}


# --- ctypes structures matching tools/rk1828_raw.h ---
class CRawInfo(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("abi_version", ctypes.c_uint32),
        ("service_magic", ctypes.c_uint32),
        ("active_core_count", ctypes.c_uint32),
        ("card_rdtime_24m", ctypes.c_uint64),
        ("cbuf_paddr_base", ctypes.c_uint64),
        ("cbuf_total_bytes", ctypes.c_uint64),
        ("cbuf_used_bytes", ctypes.c_uint64),
        ("dram_total_bytes", ctypes.c_uint64 * 8),
        ("dram_used_bytes", ctypes.c_uint64 * 8),
        ("active_jobs", ctypes.c_uint32),
        ("total_submits", ctypes.c_uint32),
        ("total_core_resets", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class CRawAlloc(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("local_addr", ctypes.c_uint32),
        ("ep_paddr", ctypes.c_uint64),
        ("aligned_size", ctypes.c_uint64),
        ("pool_free_after", ctypes.c_uint64),
        ("pool_kind", ctypes.c_uint32),
        ("bank_id", ctypes.c_uint32),
    ]


class CRawTaskSpec(ctypes.Structure):
    _fields_ = [
        ("core_id", ctypes.c_int32),
        ("entry_off", ctypes.c_uint32),
        ("bin_paddr", ctypes.c_uint64),
        ("arg_paddr", ctypes.c_uint64),
    ]


class CRawTaskFault(ctypes.Structure):
    _fields_ = [
        ("core_id", ctypes.c_int32),
        ("task_state", ctypes.c_uint32),
        ("entry_point", ctypes.c_uint32),
        ("pc", ctypes.c_uint32),
        ("reg44", ctypes.c_uint32),
        ("raw_status", ctypes.c_uint32),
        ("reg60", ctypes.c_uint32),
        ("was_reset", ctypes.c_uint32),
    ]


class CRawJobResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("job_id", ctypes.c_uint32),
        ("task_count", ctypes.c_uint32),
        ("done_mask", ctypes.c_uint32),
        ("submit_rdtime", ctypes.c_uint64),
        ("done_rdtime", ctypes.c_uint64),
        ("tasks", CRawTaskFault * 4),
    ]


class CRawMmio32Op(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint32),
        ("value", ctypes.c_uint32),
        ("addr", ctypes.c_uint64),
    ]


@dataclasses.dataclass(frozen=True)
class RawBuffer:
    pool_kind: int
    bank_id: int
    ep_paddr: int
    local_addr: int
    size: int
    pool_free_after: int


@dataclasses.dataclass(frozen=True)
class TaskFaultSnapshot:
    core_id: int
    task_state: int
    entry_point: int
    pc: int
    reg44: int
    raw_status: int
    reg60: int
    was_reset: bool


@dataclasses.dataclass(frozen=True)
class JobResult:
    status: int
    job_id: int
    task_count: int
    done_mask: int
    submit_rdtime: int
    done_rdtime: int
    tasks: tuple[TaskFaultSnapshot, ...]
    raw_rc: int = 0
    host_elapsed_ms: float = 0.0
    last_error: str = ""

    @property
    def card_elapsed_us(self) -> float:
        if self.done_rdtime >= self.submit_rdtime:
            return round((self.done_rdtime - self.submit_rdtime) / 24.0, 3)
        return 0.0

    @property
    def timed_out_and_reset(self) -> bool:
        return self.status == ERR_CORE_TIMEOUT_RESET

    def to_diagnostic_dict(self) -> dict:
        return {
            "status": self.status,
            "raw_rc": self.raw_rc,
            "job_id": self.job_id,
            "task_count": self.task_count,
            "done_mask": self.done_mask,
            "done_mask_hex": f"0x{self.done_mask:x}",
            "submit_rdtime": self.submit_rdtime,
            "done_rdtime": self.done_rdtime,
            "card_elapsed_us": self.card_elapsed_us,
            "host_elapsed_ms": self.host_elapsed_ms,
            "last_error": self.last_error,
            "tasks": [
                {
                    "core_id": t.core_id,
                    "task_state": t.task_state,
                    "entry_point_hex": f"0x{t.entry_point:08x}",
                    "pc_hex": f"0x{t.pc:08x}",
                    "reg44_hex": f"0x{t.reg44:08x}",
                    "raw_status_hex": f"0x{t.raw_status:08x}",
                    "reg60_hex": f"0x{t.reg60:08x}",
                    "was_reset": t.was_reset,
                }
                for t in self.tasks
            ],
        }


class RawRpcError(RuntimeError):
    """Explicit host/RPC/bridge/protocol transport error (distinct from device task status)."""

    def __init__(
        self,
        op: str,
        rc: int,
        last_error: str,
        *,
        host_elapsed_ms: float = 0.0,
        tainted: bool = False,
    ) -> None:
        self.op = op
        self.rc = int(rc)
        self.last_error = last_error
        self.host_elapsed_ms = float(host_elapsed_ms)
        self.tainted = bool(tainted)
        super().__init__(
            f"{op} transport/protocol failed (rc={self.rc}, elapsed_ms={self.host_elapsed_ms:.3f}, "
            f"tainted={self.tainted}): {last_error}"
        )

    def to_diagnostic_dict(self) -> dict:
        return {
            "error_type": "RawRpcError",
            "op": self.op,
            "raw_rc": self.rc,
            "host_elapsed_ms": self.host_elapsed_ms,
            "tainted": self.tainted,
            "last_error": self.last_error,
        }


class RawJobValidationError(RuntimeError):
    """Raised when a device JobResult fails structural completeness invariants (P1)."""

    def __init__(self, reason: str, job_result: JobResult) -> None:
        self.reason = reason
        self.job_result = job_result
        diag_txt = json.dumps(job_result.to_diagnostic_dict(), sort_keys=True)
        super().__init__(f"JobResult integrity check failed: {reason} | job={diag_txt}")


def validate_job_result(
    jr: JobResult,
    *,
    expected_cores: Sequence[int],
    expected_status: int = 0,
    allow_running: bool = False,
) -> JobResult:
    """Explicitly verify all structural invariants of a JobResult (never relies on assert)."""
    if not isinstance(jr, JobResult):
        raise TypeError(f"expected JobResult, got {type(jr)!r}")
    exp_cores = [int(c) for c in expected_cores]
    exp_n = len(exp_cores)
    if exp_n <= 0 or exp_n > 4:
        raise ValueError(f"expected_cores must contain 1..4 cores, got {exp_cores}")

    if jr.raw_rc != 0:
        raise RawJobValidationError(f"non-zero transport raw_rc={jr.raw_rc}", jr)

    if allow_running:
        if jr.status not in (0, 1):
            raise RawJobValidationError(f"expected async status in (0, 1), got {jr.status}", jr)
    else:
        if jr.status != expected_status:
            raise RawJobValidationError(
                f"expected status={expected_status}, got {jr.status}", jr
            )

    if jr.job_id <= 0:
        raise RawJobValidationError(f"invalid job_id={jr.job_id} (must be > 0)", jr)
    if jr.task_count != exp_n:
        raise RawJobValidationError(
            f"task_count={jr.task_count} != expected {exp_n}", jr
        )
    if len(jr.tasks) != exp_n:
        raise RawJobValidationError(
            f"len(tasks)={len(jr.tasks)} != expected {exp_n}", jr
        )
    if jr.submit_rdtime <= 0:
        raise RawJobValidationError(
            f"invalid submit_rdtime={jr.submit_rdtime} (must be > 0)", jr
        )
    if jr.done_rdtime < jr.submit_rdtime:
        raise RawJobValidationError(
            f"done_rdtime={jr.done_rdtime} < submit_rdtime={jr.submit_rdtime}", jr
        )

    for idx, exp_cid in enumerate(exp_cores):
        snap = jr.tasks[idx]
        if snap.core_id != exp_cid:
            raise RawJobValidationError(
                f"tasks[{idx}].core_id={snap.core_id} != expected {exp_cid}", jr
            )

    if jr.status == 0 and not allow_running:
        exp_mask = (1 << exp_n) - 1
        if jr.done_mask != exp_mask:
            raise RawJobValidationError(
                f"done_mask=0x{jr.done_mask:x} != expected 0x{exp_mask:x}", jr
            )
        for idx, snap in enumerate(jr.tasks):
            if snap.task_state != 3:
                raise RawJobValidationError(
                    f"tasks[{idx}].task_state={snap.task_state} != 3 (DONE)", jr
                )
            if snap.was_reset:
                raise RawJobValidationError(
                    f"tasks[{idx}].was_reset=True on status=0 completion", jr
                )
    elif jr.status == ERR_CORE_TIMEOUT_RESET:
        if not any(t.was_reset for t in jr.tasks):
            raise RawJobValidationError(
                "status=-110 (ERR_CORE_TIMEOUT_RESET) but no task marked was_reset=True", jr
            )
        for idx, snap in enumerate(jr.tasks):
            if snap.was_reset and snap.task_state == 3:
                raise RawJobValidationError(
                    f"tasks[{idx}] marked both task_state=3 and was_reset=True", jr
                )

    return jr


def _find_llvm_tool(base_name: str) -> str:
    for cand in (f"{base_name}-16", base_name, f"{base_name}-17", f"{base_name}-18"):
        p = shutil.which(cand)
        if p:
            return p
    raise RuntimeError(f"Required LLVM tool {base_name!r} not found")


def verify_rv32_allowed_registers(code_bytes: bytes) -> None:
    """Audit uncompressed 32-bit RV32+V instructions: forbid `sp, gp, tp, s0..s11` (Rule U-10)."""
    if len(code_bytes) == 0 or (len(code_bytes) % 4) != 0:
        raise ValueError(f"RV32 code length must be non-zero multiple of 4, got {len(code_bytes)}")
    for off in range(0, len(code_bytes), 4):
        w = struct.unpack_from("<I", code_bytes, off)[0]
        if (w & 0x3) != 0x3:
            raise ValueError(f"compressed 16-bit RV32 instruction at +0x{off:x} (0x{w:08x}); require .option norvc")
        opc = w & 0x7F
        gprs: list[tuple[str, int]] = []
        if opc in (0x37, 0x17, 0x6F):  # LUI, AUIPC, JAL
            gprs.append(("rd", (w >> 7) & 0x1F))
        elif opc in (0x67, 0x03, 0x13, 0x73):  # JALR, LOAD, OP-IMM, SYSTEM
            gprs.append(("rd", (w >> 7) & 0x1F))
            if not (opc == 0x73 and (((w >> 12) & 0x7) >= 5)):  # CSRRWI/SI/CI use uimm5 in rs1
                gprs.append(("rs1", (w >> 15) & 0x1F))
        elif opc in (0x63, 0x23):  # BRANCH, STORE
            gprs.append(("rs1", (w >> 15) & 0x1F))
            gprs.append(("rs2", (w >> 20) & 0x1F))
        elif opc in (0x33, 0x2F):  # OP, AMO
            gprs.append(("rd", (w >> 7) & 0x1F))
            gprs.append(("rs1", (w >> 15) & 0x1F))
            gprs.append(("rs2", (w >> 20) & 0x1F))
        elif opc == 0x07 or opc == 0x27:  # RVV VLE/VSE (vd/vs3 is vector reg, rs1 is base GPR!)
            gprs.append(("rs1", (w >> 15) & 0x1F))
            mop = (w >> 26) & 0x3
            if mop == 0x2:  # strided uses rs2 GPR
                gprs.append(("rs2", (w >> 20) & 0x1F))
        elif opc == 0x57:  # OP-V (vsetvli / vsetivli / vsetvl)
            funct3 = (w >> 12) & 0x7
            if funct3 == 0x7:
                gprs.append(("rd", (w >> 7) & 0x1F))
                if ((w >> 30) & 0x3) != 0x3:  # vsetvli / vsetvl use rs1 GPR; vsetivli uses uimm5
                    gprs.append(("rs1", (w >> 15) & 0x1F))
            elif funct3 in (0x4, 0x6):  # OPIVX / OPMVX scalar rs1
                gprs.append(("rs1", (w >> 15) & 0x1F))
        elif opc == 0x0F:  # FENCE
            pass
        else:
            raise ValueError(f"unsupported RV32 opcode 0x{opc:02x} at +0x{off:x} (0x{w:08x})")

        for role, reg_no in gprs:
            if reg_no not in ALLOWED_RV32_GPRS:
                rname = FORBIDDEN_RV32_GPR_NAMES.get(reg_no, f"x{reg_no}")
                raise ValueError(
                    f"forbidden RV32 GPR {rname} (x{reg_no}) as {role} at +0x{off:x} (insn=0x{w:08x}); "
                    "only zero, ra, t0..t6, a0..a7 are permitted on RK1828 embedded RV32 (Rule U-10)"
                )


def _assemble_raw_rv32_code(asm_body: str, *, mattr_extra: str = "") -> bytes:
    """Assemble an `.option norvc` RV32+V instruction stream and enforce Rule U-10."""
    mc = _find_llvm_tool("llvm-mc")
    objcopy = _find_llvm_tool("llvm-objcopy")
    full_asm = (
        "    .option norvc\n"
        '    .section .text,"ax",@progbits\n'
        "    .globl _raw_entry\n"
        "_raw_entry:\n"
        + asm_body
        + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="rk1828_rv32_") as td:
        s_path = Path(td) / "k.s"
        o_path = Path(td) / "k.o"
        b_path = Path(td) / "k.bin"
        s_path.write_text(full_asm, encoding="utf-8")
        proc = subprocess.run(
            [mc, "-triple=riscv32", "-mattr=+m,+a,+f,+v" + mattr_extra, "-filetype=obj", str(s_path), "-o", str(o_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"llvm-mc RV32 failed:\n{proc.stdout}\n{proc.stderr}")
        subprocess.check_call(
            [objcopy, "-O", "binary", "--only-section=.text", str(o_path), str(b_path)]
        )
        code = b_path.read_bytes()

    verify_rv32_allowed_registers(code)
    return code


def assemble_rv32_image(asm_body: str, *, entry_off: int = RV32_ENTRY_OFF) -> bytes:
    """Assemble bare RV32+V kernel placed at `entry_off` (`0x40`) with 64-byte raw boot header."""
    if entry_off < 0x40 or (entry_off % 4) != 0:
        raise ValueError(f"entry_off must be >= 0x40 and 4-byte aligned, got 0x{entry_off:x}")
    code = _assemble_raw_rv32_code(asm_body)
    hdr = bytearray(entry_off)
    hdr[0:4] = b"RV32"
    struct.pack_into("<II", hdr, 0x04, 1, entry_off)
    raw = bytes(hdr) + code
    pad = (-len(raw)) % 64
    return raw + (b"\x00" * pad)


_RV32_DDMA_CACHE_INIT_ASM = """
    lui     t0, 0xfff02
    addi    t0, t0, 0x400
    lui     t1, 0x3c
    addi    t1, t1, -0x55c
    lui     t2, 0x30030
    lui     t3, 0x801c
    sw      t1, 4(t0)
    sw      t2, 8(t0)
    sw      t3, 76(t0)
    lw      t1, 4(zero)
    srli    t1, t1, 16
    sw      t1, 112(zero)
    lui     t1, 0x2b
    addi    t1, t1, -0x55c
    sw      t1, 4(t0)
    sw      zero, 8(t0)
"""

@functools.lru_cache(maxsize=4)
def build_l0_affine_xor_kernel() -> bytes:
    """L0 bare RV32I compute kernel (`zero, t0..t6, a0..a7` only, M-free base RV32I):
    Writes `dst[i] = ((((src[i] << shift_k) + src[i]) + add_c) ^ xor_m) + core_id`.
    """
    asm = (
        f"""
    auipc   a0, 0
    addi    a0, a0, -{RV32_ENTRY_OFF}
"""
        + _RV32_DDMA_CACHE_INIT_ASM
        + """
    lw      a2, 12(a0)
    lw      a1, 16(a0)
    lw      a3, 0(a1)
    lw      a4, 4(a1)
    lw      a5, 8(a1)
    lw      a6, 12(a1)
    lw      a7, 16(a1)
    lw      t3, 20(a1)
    addi    t4, zero, 0
1:
    bgeu    t4, a5, 2f
    lw      t0, 0(a3)
    sll     t1, t0, a6
    add     t0, t1, t0
    add     t0, t0, a7
    xor     t0, t0, t3
    add     t0, t0, a2
    sw      t0, 0(a4)
    addi    a3, a3, 4
    addi    a4, a4, 4
    addi    t4, t4, 1
    jal     zero, 1b
2:
    lui     t0, 0x52415
    addi    t0, t0, 0x730
    sw      t0, 32(a1)
    sw      a2, 36(a1)
    sw      t4, 40(a1)
    sw      zero, 44(a1)
    fence   iorw, iorw
    lui     t0, 0xfff00
    addi    t1, zero, 1
    sw      t1, 96(t0)
3:
    jal     zero, 3b
"""
    )
    return assemble_rv32_image(asm)


@functools.lru_cache(maxsize=4)
def build_l0_hang_kernel() -> bytes:
    asm = f"""
    auipc   a0, 0
    addi    a0, a0, -{RV32_ENTRY_OFF}
    lw      a2, 12(a0)
    lw      a1, 16(a0)
1:
    jal     zero, 1b
"""
    return assemble_rv32_image(asm)


@functools.lru_cache(maxsize=4)
def build_l0_stamped_hang_kernel() -> tuple[bytes, int]:
    asm = (
        f"""
    auipc   a0, 0
    addi    a0, a0, -{RV32_ENTRY_OFF}
"""
        + _RV32_DDMA_CACHE_INIT_ASM
        + """
    lw      a2, 12(a0)
    lw      a1, 16(a0)
    lui     t0, 0xdead2
    addi    t0, t0, -0x7d8
    sw      t0, 0(a1)
    sw      a2, 4(a1)
    fence   iorw, iorw
1:
    jal     zero, 1b
"""
    )
    img = assemble_rv32_image(asm)
    spin_off = -1
    for off in range(RV32_ENTRY_OFF, len(img), 4):
        if struct.unpack_from("<I", img, off)[0] == 0x0000006F:
            spin_off = off
            break
    assert spin_off > RV32_ENTRY_OFF, "spin loop 0x0000006f not found"
    return img, spin_off


@functools.lru_cache(maxsize=2)
def build_l1_micro_executor() -> bytes:
    """Open-source RV32+V L1 register-descriptor micro-executor (`"L1DS"`).

    Uses ONLY `zero, t0..t6, a0..a7` + vector register group `v8` (100% Rule U-10 compliant).
    Interprets flat 32-bit `"L1DS"` descriptor stream at `a1 = *(u32*)(base + 0x10)`:
      Header (32 B, +0x00..+0x1f):
        +0x00: magic == 0x4C314453 ("L1DS")
        +0x04: op_count
        +0x08: status (1=running, 2=poll_timeout, 3=bad_stream, 4=completed)
        +0x0c: completed_ops
        +0x10: last_csr7d0
        +0x14: poll_limit
        +0x18: core_id_seen
        +0x1c: polls_done
      Commands starting at +0x20 (16-byte aligned):
        0: OP_END
        1: OP_NOP
        2: OP_WRITE32        (addr, val)
        3: OP_WRITE16        (addr, val)
        4: OP_READ32_DISCARD (addr)
        5: OP_DDMA_HANDSHAKE () -> lw t1, 4(zero); srli t1, t1, 16; sw t1, 0x70(zero)
        6: OP_VEC32          (addr, count, words[count])
        7: OP_VEC16          (addr, count, packed_words[(count+1)//2])
        8: OP_POLL_7D0       (flags: bit0 = ack PC+0x40 / PC+0x804 on non-busy non-zero)
    """
    asm = (
        f"""
    auipc   a0, 0
    addi    a0, a0, -{RV32_ENTRY_OFF}
"""
        + _RV32_DDMA_CACHE_INIT_ASM
        + """
    lw      a2, 12(a0)              # a2 = core_id
    lw      a1, 16(a0)              # a1 = desc_hdr_local
    sw      a2, 24(a1)              # hdr.core_id_seen = core_id

    lw      t0, 0(a1)               # hdr.magic
    lui     t1, 0x4c314
    addi    t1, t1, 0x453           # 0x4c314453 ("L1DS")
    bne     t0, t1, bad_stream

    addi    t0, zero, 1
    sw      t0, 8(a1)               # hdr.status = 1 (running)
    sw      zero, 12(a1)            # hdr.completed_ops = 0
    sw      zero, 28(a1)            # hdr.polls_done = 0
    lw      a6, 20(a1)              # a6 = poll_limit
    bnez    a6, 1f
    lui     a6, 0x1800              # default ~25,165,824 iterations
1:
    addi    a3, a1, 32              # a3 = cmd_ptr (+0x20, 16-byte aligned)
    addi    a4, zero, 0             # a4 = completed_ops
    lui     a5, 0x80000             # a5 = POLL_BUSY (0x80000000)
    addi    a7, a5, 0x300           # a7 = POLL_MASK (0x80000300)

next_cmd:
    lw      t0, 0(a3)
    addi    a3, a3, 4
    beqz    t0, op_end              # 0: OP_END
    addi    t1, zero, 1
    beq     t0, t1, op_nop          # 1: OP_NOP
    addi    t1, zero, 2
    beq     t0, t1, op_w32          # 2: OP_WRITE32
    addi    t1, zero, 3
    beq     t0, t1, op_w16          # 3: OP_WRITE16
    addi    t1, zero, 4
    beq     t0, t1, op_r32          # 4: OP_READ32_DISCARD
    addi    t1, zero, 5
    beq     t0, t1, op_ddma         # 5: OP_DDMA_HANDSHAKE
    addi    t1, zero, 6
    beq     t0, t1, op_vec32        # 6: OP_VEC32
    addi    t1, zero, 7
    beq     t0, t1, op_vec16        # 7: OP_VEC16
    addi    t1, zero, 8
    beq     t0, t1, op_poll         # 8: OP_POLL_7D0
    jal     zero, bad_stream

op_nop:
    jal     zero, cmd_done

op_w32:
    lw      t2, 0(a3)               # addr
    lw      t3, 4(a3)               # val
    addi    a3, a3, 8
    sw      t3, 0(t2)
    jal     zero, cmd_done

op_w16:
    lw      t2, 0(a3)
    lw      t3, 4(a3)
    addi    a3, a3, 8
    sh      t3, 0(t2)
    jal     zero, cmd_done

op_r32:
    lw      t2, 0(a3)
    addi    a3, a3, 4
    lw      t3, 0(t2)
    jal     zero, cmd_done

op_ddma:
    lw      t2, 4(zero)
    srli    t2, t2, 16
    sw      t2, 112(zero)
    jal     zero, cmd_done

op_vec32:
    lw      t2, 0(a3)               # MMIO dst addr
    lw      t3, 4(a3)               # word count (<= 64)
    addi    a3, a3, 8               # a3 is 16-byte aligned by compiler padding!
    vsetvli zero, t3, e32, m8, ta, ma
    vle32.v v8, (a3)
    vse32.v v8, (t2)
    slli    t4, t3, 2
    add     a3, a3, t4
    jal     zero, cmd_done

op_vec16:
    lw      t2, 0(a3)               # MMIO dst addr
    lw      t3, 4(a3)               # halfword count
    addi    a3, a3, 8
    vsetvli zero, t3, e16, m8, ta, ma
    vle16.v v8, (a3)
    vse16.v v8, (t2)
    addi    t4, t3, 1
    srli    t4, t4, 1
    slli    t4, t4, 2
    add     a3, a3, t4
    jal     zero, cmd_done

op_poll:
    lw      t5, 0(a3)               # flags
    addi    a3, a3, 4
    addi    t6, zero, 0             # iter = 0
    addi    zero, zero, 0
    addi    zero, zero, 0
    addi    zero, zero, 0
    addi    zero, zero, 0
    addi    zero, zero, 0
    addi    zero, zero, 0
    addi    zero, zero, 0
    addi    zero, zero, 0
poll_loop:
    csrr    t2, 0x7d0
    sw      t2, 16(a1)              # hdr.last_csr7d0 = t2
    beqz    t2, poll_ok
    and     t3, t2, a7              # t2 & 0x80000300
    bne     t3, a5, poll_nonbusy    # != 0x80000000
    addi    t6, t6, 1
    bltu    t6, a6, poll_loop
    addi    t0, zero, 2             # status = 2 (poll timeout)
    sw      t0, 8(a1)
    jal     zero, signal_and_spin

poll_nonbusy:
    andi    t4, t5, 1
    beqz    t4, poll_ok
    lui     t2, 0x800
    addi    t2, t2, -1              # 0x007fffff
    lui     t3, 0xfff00
    sw      t2, 64(t3)              # PC+0x40 = 0x007fffff
    lui     t3, 0xfff01
    addi    t3, t3, -0x7fc          # 0xfff00804
    addi    t2, zero, 1
    sw      t2, 0(t3)               # PC+0x804 = 1

poll_ok:
    lw      t2, 28(a1)
    addi    t2, t2, 1
    sw      t2, 28(a1)              # hdr.polls_done++

cmd_done:
    addi    a4, a4, 1
    sw      a4, 12(a1)              # hdr.completed_ops = a4
    jal     zero, next_cmd

bad_stream:
    addi    t0, zero, 3
    sw      t0, 8(a1)
    jal     zero, signal_and_spin

op_end:
    addi    t0, zero, 4
    sw      t0, 8(a1)               # hdr.status = 4 (completed)

signal_and_spin:
    fence   iorw, iorw
    lui     t0, 0xfff00
    addi    t1, zero, 1
    sw      t1, 96(t0)              # PC+0x60 = 1 completion IRQ
spin_forever:
    jal     zero, spin_forever
"""
    )
    return assemble_rv32_image(asm)


class L1DescriptorBuilder:
    """Builds 64-byte-aligned `"L1DS"` command streams with 16-byte-aligned RVV payloads."""

    def __init__(self, *, poll_limit: int = 25_000_000) -> None:
        self.poll_limit = poll_limit & 0xFFFFFFFF
        self.words: list[int] = []
        self.op_count: int = 0

    def _cur_byte_off(self) -> int:
        return 32 + 4 * len(self.words)

    def _align_payload_after_3_words(self) -> None:
        # After appending [OP_VEC*, addr, count] (3 words = 12 B), payload must be 16B-aligned
        while ((self._cur_byte_off() + 12) % 16) != 0:
            self.words.append(L1_OP_NOP)
            self.op_count += 1

    def write32(self, addr: int, val: int) -> None:
        self.words.extend([L1_OP_WRITE32, addr & 0xFFFFFFFF, val & 0xFFFFFFFF])
        self.op_count += 1

    def write16(self, addr: int, val: int) -> None:
        self.words.extend([L1_OP_WRITE16, addr & 0xFFFFFFFF, val & 0xFFFF])
        self.op_count += 1

    def read32_discard(self, addr: int) -> None:
        self.words.extend([L1_OP_READ32_DISCARD, addr & 0xFFFFFFFF])
        self.op_count += 1

    def ddma_handshake(self) -> None:
        self.words.append(L1_OP_DDMA_HANDSHAKE)
        self.op_count += 1

    def vec32(self, addr: int, group_words: Sequence[int]) -> None:
        n = len(group_words)
        if n <= 0 or n > 64:
            raise ValueError(f"OP_VEC32 count must be in 1..64, got {n}")
        self._align_payload_after_3_words()
        self.words.extend([L1_OP_VEC32, addr & 0xFFFFFFFF, n])
        self.words.extend(int(w) & 0xFFFFFFFF for w in group_words)
        self.op_count += 1

    def vec16(self, addr: int, halfwords: Sequence[int]) -> None:
        n = len(halfwords)
        if n <= 0 or n > 128:
            raise ValueError(f"OP_VEC16 count must be in 1..128, got {n}")
        self._align_payload_after_3_words()
        packed = [0] * ((n + 1) // 2)
        for i, h in enumerate(halfwords):
            packed[i // 2] |= (int(h) & 0xFFFF) << (16 * (i % 2))
        self.words.extend([L1_OP_VEC16, addr & 0xFFFFFFFF, n])
        self.words.extend(packed)
        self.op_count += 1

    def poll_7d0(self, *, ack_fault: bool = True) -> None:
        self.words.extend([L1_OP_POLL_7D0, 1 if ack_fault else 0])
        self.op_count += 1

    def build(self) -> bytes:
        stream = list(self.words) + [L1_OP_END]
        hdr = struct.pack(
            "<8I",
            L1_MAGIC,
            self.op_count,
            0,
            0,
            0,
            self.poll_limit,
            0,
            0,
        )
        body = struct.pack(f"<{len(stream)}I", *stream)
        raw = hdr + body
        pad = (-len(raw)) % 64
        return raw + (b"\x00" * pad)


def parse_l1_descriptor_header(blob: bytes) -> dict:
    if blob[:4] == b"RV32":
        if len(blob) < 0x60:
            raise ValueError("short self-contained RV32 L1DS image")
        if struct.unpack_from("<I", blob, 0x40)[0] != L1_MAGIC:
            raise ValueError(f"missing L1DS magic at +0x40 in RV32 image")
        off = 0x40
    else:
        if len(blob) < 32:
            raise ValueError("short L1DS header")
        off = 0
    magic, op_cnt, status, done_ops, csr_last, plim, cid, polls = struct.unpack_from("<8I", blob, off)
    return {
        "magic_hex": f"0x{magic:08x}",
        "op_count": op_cnt,
        "status": status,
        "completed_ops": done_ops,
        "last_csr7d0_hex": f"0x{csr_last:08x}",
        "poll_limit": plim,
        "core_id_seen": cid,
        "polls_done": polls,
    }


_MMIO_BASES: tuple[tuple[int, str], ...] = (
    (0xFFF00000, "t3"),
    (0xFFF01000, "t4"),
    (0xFFF02000, "a6"),
    (0xFFF03000, "a5"),
    (0xFFF04000, "t5"),
    (0xFFF05000, "t6"),
)


def _lui_addi_pair(value: int) -> tuple[int, int]:
    v = int(value) & 0xFFFFFFFF
    lo = v & 0xFFF
    if lo >= 0x800:
        lo -= 0x1000
    hi = ((v - lo) >> 12) & 0xFFFFF
    return hi, lo


def _emit_li(lines: list[str], reg: str, value: int) -> None:
    v = int(value) & 0xFFFFFFFF
    sv = v if v < 0x80000000 else v - 0x100000000
    if -2048 <= sv <= 2047:
        lines.append(f"    addi    {reg}, zero, {sv}")
    else:
        hi, lo = _lui_addi_pair(v)
        lines.append(f"    lui     {reg}, 0x{hi:x}")
        lines.append(f"    addi    {reg}, {reg}, {lo}")


def _mmio_base_for(addr: int) -> tuple[str, int] | None:
    for base, reg in _MMIO_BASES:
        off = int(addr) - base
        if -2048 <= off <= 2047:
            return reg, off
    return None


def _emit_store32(lines: list[str], addr: int, val: int) -> None:
    _emit_li(lines, "t0", val)
    hit = _mmio_base_for(addr)
    if hit is not None:
        reg, off = hit
        lines.append(f"    sw      t0, {off}({reg})")
    else:
        _emit_li(lines, "t1", addr)
        lines.append("    sw      t0, 0(t1)")


def _emit_store16(lines: list[str], addr: int, val: int) -> None:
    _emit_li(lines, "t0", int(val) & 0xFFFF)
    hit = _mmio_base_for(addr)
    if hit is not None:
        reg, off = hit
        lines.append(f"    sh      t0, {off}({reg})")
    else:
        _emit_li(lines, "t1", addr)
        lines.append("    sh      t0, 0(t1)")


def _emit_load_discard(lines: list[str], addr: int) -> None:
    hit = _mmio_base_for(addr)
    if hit is not None:
        reg, off = hit
        lines.append(f"    lw      zero, {off}({reg})")
    else:
        _emit_li(lines, "t1", addr)
        lines.append("    lw      zero, 0(t1)")


def _emit_vector(
    lines: list[str],
    *,
    is16: bool,
    addr: int,
    count: int,
    payload_off: int,
    scalar: bool = False,
) -> None:
    # Fixed three-instruction payload address calculation (t0 = a7 + payload_off)
    hi, lo = _lui_addi_pair(payload_off)
    lines.append(f"    lui     t0, 0x{hi:x}")
    lines.append(f"    addi    t0, t0, {lo}")
    lines.append("    add     t0, a7, t0")
    hit = _mmio_base_for(addr)
    if scalar:
        # Diagnostic scalar-expanded path: identical payload layout and MMIO target
        # calculation, but no RVV load/store/vsetvli instructions at all.
        if hit is not None:
            reg, off = hit
            lines.append(f"    addi    t2, {reg}, {off}")
        else:
            _emit_li(lines, "t2", addr)
        if is16:
            for widx in range((count + 1) // 2):
                off_b = 4 * widx
                lines.append(f"    lw      t1, {off_b}(t0)")
                lines.append(f"    sh      t1, {off_b}(t2)")
                if 2 * widx + 1 < count:
                    lines.append("    srli    t1, t1, 16")
                    lines.append(f"    sh      t1, {off_b + 2}(t2)")
        else:
            for widx in range(count):
                off_b = 4 * widx
                lines.append(f"    lw      t1, {off_b}(t0)")
                lines.append(f"    sw      t1, {off_b}(t2)")
        return
    _emit_li(lines, "t1", count)
    if hit is not None:
        reg, off = hit
        lines.append(f"    addi    t2, {reg}, {off}")
    else:
        _emit_li(lines, "t2", addr)
    if is16:
        lines.append("    vsetvli zero, t1, e16, m8, ta, ma")
        lines.append("    vle16.v v8, (t0)")
        lines.append("    vse16.v v8, (t2)")
    else:
        lines.append("    vsetvli zero, t1, e32, m8, ta, ma")
        lines.append("    vle32.v v8, (t0)")
        lines.append("    vse32.v v8, (t2)")


def _emit_poll(
    lines: list[str],
    *,
    pid: int,
    inflight: bool,
    emit_ack_pc: bool,
    emit_ack_804: bool,
    probe_record_addr: int | None = None,
    extra_nops: int = 0,
    loop_nops: int = 0,
) -> None:
    def _ack() -> None:
        if emit_ack_pc:
            _emit_li(lines, "t0", 0x7FFFFF)
            lines.append("    sw      t0, 64(t3)")       # PC+0x40 = 0x007fffff
        if emit_ack_804:
            _emit_li(lines, "t0", 1)
            lines.append("    sw      t0, -2044(t4)")    # PC+0x804 = 1

    def _probe_exit() -> None:
        # Diagnostic-only record (never emitted for production descriptors):
        # +0x20 + pid*16: {last_csr, iterations(a1), completed_ops_before(a2), 0}
        if probe_record_addr is None:
            return
        slot = int(probe_record_addr) + 0x20 + pid * 16
        _emit_li(lines, "t0", slot + 4)
        lines.append("    sw      t1, 0(t0)")
        lines.append("    sw      a1, 4(t0)")
        lines.append("    sw      a2, 8(t0)")

    for _ in range(int(extra_nops)):
        lines.append("    addi    zero, zero, 0")
    lines.append("    addi    a1, zero, 0")
    if probe_record_addr is not None:
        # Diagnostic-only first CSR sample of this poll (+0x20 + pid*16 + 0).
        lines.append("    csrr    t1, 0x7d0")
        _emit_li(lines, "t0", int(probe_record_addr) + 0x20 + pid * 16)
        lines.append("    sw      t1, 0(t0)")
    lines.append(f"poll_{pid}_loop:")
    for _ in range(int(loop_nops)):
        lines.append("    addi    zero, zero, 0")
    lines.append("    csrr    t1, 0x7d0")
    # Keep the poll loop free of per-iteration DRAM stores: only record the last
    # sample on exit (normal completion or timeout), matching the accepted
    # register-only vendor poll path and avoiding DRAM-store storms during DPU DMA.
    if not inflight:
        # Pre-submit readiness poll: zero passes immediately; busy waits; non-zero
        # non-busy performs the vendor fault ack and continues.
        lines.append(f"    beqz    t1, poll_{pid}_done")
        _emit_li(lines, "t0", 0x80000300)
        lines.append("    and     t0, t1, t0")
        _emit_li(lines, "t2", 0x80000000)
        lines.append(f"    beq     t0, t2, poll_{pid}_wait")
        _ack()
        lines.append(f"    jal     zero, poll_{pid}_done")
    else:
        # Post-submit wait contract (C-239/C-240): zero and busy both keep waiting;
        # only non-zero non-busy completes the in-flight kick.
        lines.append(f"    beqz    t1, poll_{pid}_wait")
        _emit_li(lines, "t0", 0x80000300)
        lines.append("    and     t0, t1, t0")
        _emit_li(lines, "t2", 0x80000000)
        lines.append(f"    beq     t0, t2, poll_{pid}_wait")
        _ack()
        lines.append(f"    jal     zero, poll_{pid}_done")
    lines.append(f"poll_{pid}_wait:")
    lines.append("    addi    a1, a1, 1")
    lines.append(f"    bltu    a1, a4, poll_{pid}_loop")
    lines.append("    sw      t1, 80(a0)")              # +0x50 last_csr7d0 (timeout sample)
    _probe_exit()
    lines.append("    jal     zero, timeout_tail")
    lines.append(f"poll_{pid}_done:")
    lines.append("    sw      t1, 80(a0)")              # +0x50 last_csr7d0 (exit sample)
    _probe_exit()
    lines.append("    addi    a3, a3, 1")              # polls_done++
    lines.append("    addi    a2, a2, 1")              # completed_ops++


def compile_events_to_l1(
    events: Sequence[dict],
    slot_locals: dict[str, int] | None = None,
    *,
    prepend_init_prefix: bool = False,
    append_final_poll: bool = True,
    ack_fault: bool = True,
    poll_limit: int = 25_000_000,
    scalar_vector: bool = False,
    poll_limit_immediate: int | None = None,
    probe_record_addr: int | None = None,
    prologue_nops: int = 0,
    poll_nops: dict[int, int] | None = None,
    poll_loop_nops: dict[int, int] | None = None,
    avoid_branch_512b_end: bool = False,
    avoid_branch_tail_bytes: int = 4,
    avoid_branch_residues_mod256: Sequence[int] = (),
    post_asm: str | None = None,
    enable_zvfh: bool = False,
    tail_core_reg: str = "a2",
    metadata_out: dict | None = None,
) -> bytes:
    """Compile repo trace/profile event list (`w`, `w16`, `r`, `v`, `v16`, `poll`) to a
    self-contained, unrolled RV32+V L1 image.

    Diagnostic-only options (defaults leave production bytes unchanged):
      * ``poll_limit_immediate``: emit ``li a4, <value>`` instead of ``lw a4, 84(a0)``.
      * ``probe_record_addr``: record a0/a4 and per-poll first/last CSR, iteration count and
        completed-op count into a caller-owned DRAM diagnostic buffer.
      * ``prologue_nops``: insert N no-op instructions after the poll-limit load to shift
        subsequent code alignment without changing poll semantics (diagnostic control).
      * ``poll_nops``: map poll pid -> number of no-op instructions emitted at that poll's
        start to shift only that poll loop and subsequent code (diagnostic control).
      * ``poll_loop_nops``: map poll pid -> number of no-op instructions emitted just after
        the poll loop label (inside the loop) to shift the branch target and extend the loop
        body without moving the loop entry label (diagnostic control).
      * ``avoid_branch_512b_end``: when true, add prologue NOPs until no branch/JAL/JALR
        instruction sits in the last ``avoid_branch_tail_bytes`` bytes of a 256-byte block
        (default 4 -> offset mod 256 == 0xfc, matching the historical {0xfc, 0x1fc} mod 512
        rule).  Descriptor bases are 256-byte aligned, so this keeps control-transfer
        instructions off the observed intermittent fall-through slots; W4A16 fused plans use
        a wider 32-byte tail because poll5 `bltu` at absolute low 8 bits 0xf0 also fell
        through on hardware.
      * ``post_asm``: optional extra assembly inserted after all events and before the
        normal/timeout tails (diagnostic/local-reduction experiments).  It must preserve
        a0/a2/a3/t3 used by the normal tail; ``enable_zvfh`` enables +zfh/+zhinx/+experimental-zvfh
        for FP16 vector instructions in post_asm.
      * ``tail_core_reg``: scalar register used by the normal/timeout tails to load the
        runtime core id from 12(a0) and store it to 88(a0).  Default ``a2`` keeps all
        existing descriptor bytes unchanged.  Post-asm experiments that precede the tail
        with branches may use a different temp register to avoid an observed store/load
        hazard on the same register before the completion store becomes visible.

    Image layout (Rule C-31/U-12: no table-driven interpreter loop; Rule U-10 GPR whitelist):
      +0x00..+0x3f: 64 B `"RV32"` boot header (`version=1`, `entry_off=0x100`)
      +0x40..+0x5f: 32 B `"L1DS"` telemetry header (status/completed_ops/polls_done/...)
      +0x60..+0xff: offline simulator metadata (`code_len`, poll count, DPU copy actions)
      +0x100..: padded straight-line `.option norvc` RV32+V code, then 16 B-aligned vector payloads
    """
    slots = {k: normalize_npu_local_addr(int(v)) for k, v in (slot_locals or {}).items()}
    full_events: list[dict] = []
    if prepend_init_prefix:
        full_events.extend(NPU_INIT_PREFIX_EVENTS)
    full_events.extend(events)
    if append_final_poll and (not full_events or full_events[-1].get("kind") != "poll"):
        full_events.append({"kind": "poll", "addr": 0x7D0})

    has_ddma_init_write = any(
        ev.get("kind") in ("w", "w16") and int(ev.get("addr", 0)) == 0xFFF02404
        for ev in full_events
    )

    ops: list[tuple] = []
    payload = bytearray()
    copy_actions: list[tuple[int, int, int]] = []
    poll_count = 0
    kick_in_flight = False
    last_dst_loc: int | None = None
    last_src_loc: int | None = None
    last_copy_elems = 0
    has_explicit_ack_pc = False
    has_explicit_ack_804 = False

    def _resolve_w_val(ev: dict) -> int:
        if "port" in ev:
            pname = str(ev["port"])
            if pname not in slots:
                raise KeyError(f"missing port {pname!r} in slot_locals {list(slots)}")
            val = normalize_npu_local_addr(slots[pname] + int(ev.get("offset", 0)))
        elif isinstance(ev.get("src"), dict):
            sname = str(ev["src"]["slot"])
            if sname not in slots:
                raise KeyError(f"missing slot {sname!r} in slot_locals {list(slots)}")
            val = normalize_npu_local_addr(slots[sname] + int(ev["src"].get("addend", 0)))
        else:
            val = int(ev["value"])
        return int(val) & 0xFFFFFFFF

    i = 0
    n = len(full_events)
    while i < n:
        ev = full_events[i]
        k = ev["kind"]
        # Collapse vendor DDMA boot handshake pair: ("r", 4) + ("w", 0x70, ...)
        if (
            k == "r"
            and int(ev["addr"]) == 0x4
            and (i + 1) < n
            and full_events[i + 1].get("kind") == "w"
            and int(full_events[i + 1]["addr"]) == 0x70
        ):
            ops.append(("ddma",))
            i += 2
            continue

        if k == "poll":
            ops.append(("poll", poll_count, kick_in_flight))
            poll_count += 1
            kick_in_flight = False
            i += 1
            continue

        if k == "r":
            raddr = int(ev["addr"])
            # Skip non-MMIO container `.rodata` read artifacts (0x2c, 0x964..0xa58, ...).
            if raddr >= 0xFFF00000:
                ops.append(("r32", raddr))
            i += 1
            continue

        if k == "w":
            addr = int(ev["addr"])
            val = _resolve_w_val(ev)
            if addr < 0xFFF00000:
                i += 1
                continue
            ops.append(("w32", addr, val))
            if addr == 0xFFF00040 and val == 0x7FFFFF:
                has_explicit_ack_pc = True
            if addr == 0xFFF00804 and val == 1:
                has_explicit_ack_804 = True
            if addr == 0xFFF04030:
                last_dst_loc = val
            elif addr == 0xFFF05054:
                last_src_loc = val
            elif addr == 0xFFF00808:
                kick_in_flight = True
                if val == 24 and last_copy_elems > 0 and last_src_loc is not None and last_dst_loc is not None:
                    copy_actions.append((last_src_loc, last_dst_loc, last_copy_elems * 2))
                    last_copy_elems = 0
            i += 1
            continue

        if k == "w16":
            addr = int(ev["addr"])
            val = int(ev["value"]) & 0xFFFF
            if addr >= 0xFFF00000:
                ops.append(("w16", addr, val))
            i += 1
            continue

        if k == "w_table":
            addr = int(ev["addr"])
            if addr < 0xFFF00000:
                raise ValueError(f"w_table target must be MMIO, got 0x{addr:x}")
            ops.append(("wtable", addr, int(ev["table_local"]), int(ev.get("offset", 0))))
            i += 1
            continue

        if k == "w_header":
            addr = int(ev["addr"])
            off = int(ev.get("offset", 0))
            if addr < 0xFFF00000:
                raise ValueError(f"w_header target must be MMIO, got 0x{addr:x}")
            if off < 0x1C or off > 0x3C or off % 4:
                raise ValueError(f"w_header offset must be 4-byte aligned within unused boot header +0x1c..+0x3c, got 0x{off:x}")
            ops.append(("wheader", addr, off))
            i += 1
            continue

        if k == "marker":
            ev_addr = int(ev["addr"])
            if ev_addr <= 0:
                raise ValueError("marker address must be positive local address")
            ops.append(("marker", ev_addr + int(ev.get("offset", 0))))
            i += 1
            continue

        if k == "v":
            addr = int(ev["addr"])
            words = [int(x) & 0xFFFFFFFF for x in ev["words"]]
            if len(words) <= 0 or len(words) > 64:
                raise ValueError(f"OP_VEC32 count must be in 1..64, got {len(words)}")
            if addr == 0xFFF04010 and len(words) >= 6 and words[0] == 0x40802211:
                last_copy_elems = (words[5] & 0xFFFF) + 1
            p_off = len(payload)
            if (p_off % 16) != 0:
                raise AssertionError(f"internal payload misalignment at +0x{p_off:x}")
            ops.append(("v32", addr, len(words), p_off))
            padded = words + ([0] * ((-len(words)) % 4))
            payload.extend(struct.pack(f"<{len(padded)}I", *padded))
            i += 1
            continue

        if k == "v16":
            addr = int(ev["addr"])
            halfwords = [int(x) & 0xFFFF for x in ev["words"]]
            cnt = len(halfwords)
            if cnt <= 0 or cnt > 128:
                raise ValueError(f"OP_VEC16 count must be in 1..128, got {cnt}")
            packed = [0] * ((cnt + 1) // 2)
            for idx, h in enumerate(halfwords):
                packed[idx // 2] |= h << (16 * (idx & 1))
            p_off = len(payload)
            if (p_off % 16) != 0:
                raise AssertionError(f"internal payload misalignment at +0x{p_off:x}")
            ops.append(("v16", addr, cnt, p_off))
            padded = packed + ([0] * ((-len(packed)) % 4))
            payload.extend(struct.pack(f"<{len(padded)}I", *padded))
            i += 1
            continue

        raise ValueError(f"unsupported trace event kind {k!r}: {ev}")

    if len(copy_actions) > L1_META_MAX_ACTIONS:
        raise ValueError(
            f"too many DPU copy actions for L1 metadata ({len(copy_actions)} > {L1_META_MAX_ACTIONS})"
        )

    plim = int(poll_limit) & 0xFFFFFFFF
    if plim == 0:
        plim = 0x01800000
    emit_ack_pc = bool(ack_fault) and not has_explicit_ack_pc
    emit_ack_804 = bool(ack_fault) and not has_explicit_ack_804

    counted_op_count = 0
    poll_count_so_far = 0
    marker_expected: list[dict] = []
    for op in ops:
        if op[0] == "marker":
            marker_expected.append({"addr": int(op[1]), "completed_ops": counted_op_count,
                                    "polls_done": poll_count_so_far})
        else:
            counted_op_count += 1
            if op[0] == "poll":
                poll_count_so_far += 1
    if metadata_out is not None:
        metadata_out.clear()
        metadata_out["marker_expected"] = marker_expected
        metadata_out["op_count"] = counted_op_count
        metadata_out["poll_count"] = poll_count_so_far
        metadata_out["marker_count"] = len(marker_expected)

    def _build_asm(rel_imm: int, nops: int) -> str:
        lines: list[str] = [
            "    auipc   a0, 0",
            f"    addi    a0, a0, -{RV32_ENTRY_OFF}",
            "    auipc   a7, 0",
        ]
        hi, lo = _lui_addi_pair(rel_imm)
        lines.append(f"    lui     t0, 0x{hi:x}")
        lines.append(f"    addi    t0, t0, {lo}")
        lines.append("    add     a7, a7, t0")
        if not has_ddma_init_write:
            lines.append(_RV32_DDMA_CACHE_INIT_ASM)
        lines.extend(
            [
                "    lui     t3, 0xfff00",
                "    lui     t4, 0xfff01",
                "    lui     a6, 0xfff02",
                "    lui     a5, 0xfff03",
                "    lui     t5, 0xfff04",
                "    lui     t6, 0xfff05",
                "    addi    a2, zero, 0",
                "    addi    a3, zero, 0",
            ]
        )
        if poll_limit_immediate is None:
            lines.append("    lw      a4, 84(a0)")
        else:
            _emit_li(lines, "a4", int(poll_limit_immediate))
        if probe_record_addr is not None:
            # Diagnostic-only global record: +0x00 = a0, +0x04 = a4.
            _emit_li(lines, "t0", int(probe_record_addr))
            lines.append("    sw      a0, 0(t0)")
            lines.append("    sw      a4, 4(t0)")
        for _ in range(int(nops)):
            lines.append("    addi    zero, zero, 0")
        for op in ops:
            tag = op[0]
            if tag == "ddma":
                lines.extend(
                    [
                        "    lw      t1, 4(zero)",
                        "    srli    t1, t1, 16",
                        "    sw      t1, 112(zero)",
                        "    addi    a2, a2, 1",
                    ]
                )
            elif tag == "w32":
                _emit_store32(lines, int(op[1]), int(op[2]))
                lines.append("    addi    a2, a2, 1")
            elif tag == "w16":
                _emit_store16(lines, int(op[1]), int(op[2]))
                lines.append("    addi    a2, a2, 1")
            elif tag == "r32":
                _emit_load_discard(lines, int(op[1]))
                lines.append("    addi    a2, a2, 1")
            elif tag == "v32":
                _emit_vector(
                    lines,
                    is16=False,
                    addr=int(op[1]),
                    count=int(op[2]),
                    payload_off=int(op[3]),
                    scalar=scalar_vector,
                )
                lines.append("    addi    a2, a2, 1")
            elif tag == "v16":
                _emit_vector(
                    lines,
                    is16=True,
                    addr=int(op[1]),
                    count=int(op[2]),
                    payload_off=int(op[3]),
                    scalar=scalar_vector,
                )
                lines.append("    addi    a2, a2, 1")
            elif tag == "wtable":
                addr = int(op[1]); table_local = int(op[2]); offset = int(op[3])
                _emit_li(lines, "t1", int(table_local) + int(offset))
                lines.append("    lw      t0, 0(t1)")
                hit = _mmio_base_for(addr)
                if hit is not None:
                    reg, off = hit
                    lines.append(f"    sw      t0, {off}({reg})")
                else:
                    _emit_li(lines, "t2", addr)
                    lines.append("    sw      t0, 0(t2)")
                lines.append("    addi    a2, a2, 1")
            elif tag == "wheader":
                addr = int(op[1]); off = int(op[2])
                lines.append(f"    lw      t0, {off}(a0)")
                hit = _mmio_base_for(addr)
                if hit is not None:
                    reg, mmio_off = hit
                    lines.append(f"    sw      t0, {mmio_off}({reg})")
                else:
                    _emit_li(lines, "t2", addr)
                    lines.append("    sw      t0, 0(t2)")
                lines.append("    addi    a2, a2, 1")
            elif tag == "marker":
                ev_addr = int(op[1])
                _emit_li(lines, "t1", ev_addr)
                lines.append("    sw      a2, 0(t1)")
                lines.append("    sw      a3, 4(t1)")
                lines.append("    sw      a4, 8(t1)")
                _emit_li(lines, "t0", 0x57415443)  # "WATC" stage evidence magic
                lines.append("    sw      t0, 12(t1)")
                lines.append("    lw      t0, 12(a0)")
                lines.append("    sw      t0, 16(t1)")
            elif tag == "poll":
                _emit_poll(
                    lines,
                    pid=int(op[1]),
                    inflight=bool(op[2]),
                    emit_ack_pc=emit_ack_pc,
                    emit_ack_804=emit_ack_804,
                    probe_record_addr=probe_record_addr,
                    extra_nops=int((poll_nops or {}).get(int(op[1]), 0)),
                    loop_nops=int((poll_loop_nops or {}).get(int(op[1]), 0)),
                )
            else:
                raise AssertionError(f"unknown compiled op {tag!r}")
        if post_asm is not None:
            lines.extend(str(post_asm).strip("\n").splitlines())
        lines.extend(
            [
                "normal_tail:",
                "    sw      a2, 76(a0)",          # +0x4c completed_ops
                f"    lw      {tail_core_reg}, 12(a0)",          # core_id
                f"    sw      {tail_core_reg}, 88(a0)",          # +0x58 core_id_seen
                "    addi    t0, zero, 4",
                "    sw      t0, 72(a0)",          # +0x48 status = 4
                "    sw      a3, 92(a0)",          # +0x5c polls_done
                "    fence   iorw, iorw",
                "    addi    t1, zero, 1",
                "    sw      t1, 96(t3)",          # 0xfff00060 = 1 completion IRQ
                "normal_spin:",
                "    jal     zero, normal_spin",
                "timeout_tail:",
                "    sw      a2, 76(a0)",          # +0x4c completed_ops
                f"    lw      {tail_core_reg}, 12(a0)",
                f"    sw      {tail_core_reg}, 88(a0)",          # +0x58 core_id_seen
                "    addi    t0, zero, 2",
                "    sw      t0, 72(a0)",          # +0x48 status = 2 (poll timeout)
                "    sw      a3, 92(a0)",          # +0x5c polls_done
                "    fence   iorw, iorw",
                "    addi    t1, zero, 1",
                "    sw      t1, 96(t3)",          # 0xfff00060 = 1 safe completion IRQ
                "timeout_spin:",
                "    jal     zero, timeout_spin",
            ]
        )
        return "\n".join(lines) + "\n"

    # Pass 1: determine exact `.text` length (all instructions fixed width regardless of immediates).
    base_prologue_nops = int(prologue_nops)
    extra_mattr = "+zfh,+zhinx,+experimental-zvfh" if enable_zvfh else ""
    code_probe = _assemble_raw_rv32_code(_build_asm(0, base_prologue_nops), mattr_extra=extra_mattr)
    extra_prologue_nops = 0
    if avoid_branch_512b_end:
        tail_bytes = int(avoid_branch_tail_bytes)
        if tail_bytes < 4 or tail_bytes > 256 or tail_bytes % 4:
            raise ValueError(f"avoid_branch_tail_bytes must be 4..256 multiple of 4, got {tail_bytes}")
        unsafe_residues = set(range(256 - tail_bytes, 256, 4))
        for r in avoid_branch_residues_mod256:
            if int(r) < 0 or int(r) >= 256 or int(r) % 4:
                raise ValueError(f"avoid_branch_residues_mod256 values must be 4-aligned in 0..252, got {r}")
            unsafe_residues.add(int(r))
        ctrl_offsets: list[int] = []
        for code_off in range(0, len(code_probe), 4):
            word = struct.unpack_from("<I", code_probe, code_off)[0]
            if (word & 0x7F) in (0x63, 0x67, 0x6F):  # BRANCH / JALR / JAL
                ctrl_offsets.append(RV32_ENTRY_OFF + code_off)

        def _hits_branch_tail(extra_nops: int) -> bool:
            for base_off in ctrl_offsets:
                residue = (base_off + 4 * extra_nops) % 256
                if residue in unsafe_residues:
                    return True
            return False

        for candidate in range(128):
            if not _hits_branch_tail(candidate):
                extra_prologue_nops = candidate
                break
        else:
            raise RuntimeError(
                "unable to find a prologue NOP shift that avoids control-transfer tail "
                f"(tail_bytes={tail_bytes}) for {len(ctrl_offsets)} control-transfer instructions"
            )
    effective_prologue_nops = base_prologue_nops + extra_prologue_nops
    code_len = len(code_probe) + 4 * extra_prologue_nops
    padded_code_len = ((code_len + 63) // 64) * 64
    # `auipc a7, 0` is the 3rd instruction (offset +8 from entry PC at image+0x100).
    a7_rel_imm = padded_code_len - 8
    code = _assemble_raw_rv32_code(_build_asm(a7_rel_imm, effective_prologue_nops), mattr_extra=extra_mattr)
    if len(code) != code_len:
        raise AssertionError(
            f"RV32 code length changed between assembly passes: {code_len} -> {len(code)}"
        )

    payload_abs_off = RV32_ENTRY_OFF + padded_code_len
    img = bytearray(payload_abs_off + len(payload))
    img[0:4] = b"RV32"
    struct.pack_into("<II", img, 0x04, 1, RV32_ENTRY_OFF)
    img[RV32_ENTRY_OFF : RV32_ENTRY_OFF + code_len] = code
    if payload:
        img[payload_abs_off : payload_abs_off + len(payload)] = payload
    struct.pack_into(
        "<8I",
        img,
        0x40,
        L1_MAGIC,
        counted_op_count,
        0,
        0,
        0,
        plim,
        0,
        0,
    )
    struct.pack_into(
        "<4I",
        img,
        L1_META_OFF,
        L1_META_MAGIC,
        code_len,
        poll_count,
        len(copy_actions),
    )
    for idx, (src_loc, dst_loc, nbytes) in enumerate(copy_actions):
        struct.pack_into(
            "<III",
            img,
            L1_META_OFF + 16 + idx * 12,
            int(src_loc) & 0xFFFFFFFF,
            int(dst_loc) & 0xFFFFFFFF,
            int(nbytes) & 0xFFFFFFFF,
        )
    raw = bytes(img)
    pad = (-len(raw)) % 64
    return raw + (b"\x00" * pad)


def build_hw_fp16_copy_l1(
    src_local: int,
    dst_local: int,
    num_bytes: int,
    *,
    prepend_init_prefix: bool = True,
    scalar_vector: bool = False,
    poll_limit: int = 25_000_000,
) -> bytes:
    """Build hardware `DPU + DPU_RDMA` memory-to-memory FP16 copy descriptor (`<= 65,536` B per kick)."""
    if num_bytes <= 0 or (num_bytes % 2) != 0:
        raise ValueError(f"hardware FP16 copy requires positive even byte length, got {num_bytes}")
    total_elems = num_bytes // 2
    max_chunk_elems = 32768  # 16-bit lane5 `(elems-1)<<16 | (elems-1)`
    events: list[dict] = []
    cur_src = normalize_npu_local_addr(src_local)
    cur_dst = normalize_npu_local_addr(dst_local)
    rem = total_elems
    while rem > 0:
        take = min(rem, max_chunk_elems)
        em1 = take - 1
        dpu_words = [
            0x40802211, 0xF8000000, 0, 0,
            0, ((em1 << 16) | em1) & 0xFFFFFFFF, 0, 0,
            0, 0, 1, 0,
            1, 0, 0, 0,
            0x0090001F, 0x1F, 0, 0,
            0x301F, 1, 1, 0,
            0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF,
            0x000F0500, 0, 0, 0,
        ]
        rdma_words = [
            0x00220005, 0x800, 1, 0x800,
            0, 0, em1, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]
        events.extend(
            [
                {"kind": "v", "addr": 0xFFF04010, "words": dpu_words},
                {"kind": "v", "addr": 0xFFF04090, "words": [0, 0, 0, 0]},
                {"kind": "v", "addr": 0xFFF05020, "words": rdma_words},
                {"kind": "w", "addr": 0xFFF04030, "value": cur_dst},
                {"kind": "w", "addr": 0xFFF05054, "value": cur_src},
                {"kind": "poll", "addr": 0x7D0},
                {"kind": "w", "addr": 0xFFF00808, "value": 24},
            ]
        )
        cur_src = normalize_npu_local_addr(cur_src + take * 2)
        cur_dst = normalize_npu_local_addr(cur_dst + take * 2)
        rem -= take
    events.append({"kind": "poll", "addr": 0x7D0})
    return compile_events_to_l1(
        events,
        prepend_init_prefix=prepend_init_prefix,
        scalar_vector=scalar_vector,
        poll_limit=poll_limit,
    )


# --- Pluggable Backends (Live C `librk1828_raw.so` + Offline `SimulatedRawBackend`) ---
MOCK_RPC_CFUNC = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32,
)


class CRawLibraryBackend:
    """Direct `ctypes` binding to `tools/librk1828_raw.so`."""

    is_simulated = False

    def __init__(
        self,
        *,
        dev_path: str = DEFAULT_DEV,
        mutex_path: str = DEFAULT_MUTEX,
        hold_on_unconfirmed_destroy: bool = True,
        so_path: Path = DEFAULT_SO_PATH,
    ) -> None:
        self.dev_path = dev_path
        self.mutex_path = mutex_path
        self.hold_on_unconfirmed_destroy = hold_on_unconfirmed_destroy
        self.lib = ctypes.CDLL(str(so_path))
        self._bind_signatures()
        self.ctx = ctypes.c_void_p(0)
        self._mock_cfunc_ref = None

    def _bind_signatures(self) -> None:
        L = self.lib
        L.rk1828_raw_abi_version.argtypes = []
        L.rk1828_raw_abi_version.restype = ctypes.c_uint32
        L.rk1828_raw_open.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
        ]
        L.rk1828_raw_open.restype = ctypes.c_int
        L.rk1828_raw_close.argtypes = [ctypes.c_void_p]
        L.rk1828_raw_close.restype = None
        L.rk1828_raw_last_error.argtypes = [ctypes.c_void_p]
        L.rk1828_raw_last_error.restype = ctypes.c_char_p
        L.rk1828_raw_virtual_id.argtypes = [ctypes.c_void_p]
        L.rk1828_raw_virtual_id.restype = ctypes.c_int
        L.rk1828_raw_is_tainted.argtypes = [ctypes.c_void_p]
        L.rk1828_raw_is_tainted.restype = ctypes.c_int
        L.rk1828_raw_rpc_seq.argtypes = [ctypes.c_void_p]
        L.rk1828_raw_rpc_seq.restype = ctypes.c_uint32
        L.rk1828_raw_open_mock.argtypes = [
            MOCK_RPC_CFUNC, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ]
        L.rk1828_raw_open_mock.restype = ctypes.c_int
        L.rk1828_raw_read_err_event.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.rk1828_raw_read_err_event.restype = ctypes.c_int
        L.rk1828_raw_ping.argtypes = [ctypes.c_void_p, ctypes.POINTER(CRawInfo)]
        L.rk1828_raw_ping.restype = ctypes.c_int
        L.rk1828_raw_alloc.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(CRawAlloc),
        ]
        L.rk1828_raw_alloc.restype = ctypes.c_int
        L.rk1828_raw_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        L.rk1828_raw_free.restype = ctypes.c_int
        L.rk1828_raw_dma_write.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t,
        ]
        L.rk1828_raw_dma_write.restype = ctypes.c_int
        L.rk1828_raw_dma_read.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t,
        ]
        L.rk1828_raw_dma_read.restype = ctypes.c_int
        L.rk1828_raw_inline_write.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32,
        ]
        L.rk1828_raw_inline_write.restype = ctypes.c_int
        L.rk1828_raw_inline_read.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32,
        ]
        L.rk1828_raw_inline_read.restype = ctypes.c_int
        L.rk1828_raw_dcache_maint.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ]
        L.rk1828_raw_dcache_maint.restype = ctypes.c_int
        L.rk1828_raw_mmio32_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(CRawMmio32Op),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
        ]
        L.rk1828_raw_mmio32_batch.restype = ctypes.c_int
        L.rk1828_raw_submit.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(CRawTaskSpec), ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(CRawJobResult),
        ]
        L.rk1828_raw_submit.restype = ctypes.c_int
        L.rk1828_raw_poll.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(CRawJobResult),
        ]
        L.rk1828_raw_poll.restype = ctypes.c_int
        L.rk1828_raw_wait.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(CRawJobResult),
        ]
        L.rk1828_raw_wait.restype = ctypes.c_int
        L.rk1828_raw_core_reset.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(CRawJobResult),
        ]
        L.rk1828_raw_core_reset.restype = ctypes.c_int

    def last_error_str(self) -> str:
        if self.ctx.value:
            raw = self.lib.rk1828_raw_last_error(self.ctx)
            if raw:
                return raw.decode("utf-8", errors="replace")
        return ""

    def is_tainted(self) -> bool:
        return bool(self.lib.rk1828_raw_is_tainted(self.ctx)) if self.ctx.value else False

    def rpc_seq_count(self) -> int:
        return int(self.lib.rk1828_raw_rpc_seq(self.ctx)) if self.ctx.value else 0

    def _err(self, rc: int, op: str, *, host_elapsed_ms: float = 0.0) -> RawRpcError:
        return RawRpcError(
            op,
            rc,
            self.last_error_str(),
            host_elapsed_ms=host_elapsed_ms,
            tainted=self.is_tainted(),
        )

    @classmethod
    def from_mock_transport(cls, handler, *, so_path: Path = DEFAULT_SO_PATH) -> "CRawLibraryBackend":
        """Create an offline CRawLibraryBackend backed by compiled librk1828_raw.so mock mode.

        `handler(req_bytes: bytes, timeout_ms: int) -> tuple[int, bytes]` returns
        `(transport_rc, raw_reply_frame_bytes)`.
        """
        inst = cls(so_path=so_path)

        @MOCK_RPC_CFUNC
        def _cb(_user, req_ptr, req_len, rep_ptr, max_rep_len, out_rep_len_ptr, timeout_ms):
            req_bytes = ctypes.string_at(req_ptr, int(req_len))
            rc, rep_bytes = handler(req_bytes, int(timeout_ms))
            if rc < 0:
                out_rep_len_ptr[0] = 0
                return int(rc)
            n = min(len(rep_bytes), int(max_rep_len))
            if n > 0:
                ctypes.memmove(rep_ptr, rep_bytes, n)
            out_rep_len_ptr[0] = len(rep_bytes)
            return int(rc)

        inst._mock_cfunc_ref = _cb
        out_ctx = ctypes.c_void_p(0)
        rc = inst.lib.rk1828_raw_open_mock(_cb, None, ctypes.byref(out_ctx))
        if rc != 0 or not out_ctx.value:
            raise RuntimeError(f"rk1828_raw_open_mock failed: rc={rc}")
        inst.ctx = out_ctx
        return inst

    def open(self) -> None:
        if self.ctx.value:
            return
        if self.lib.rk1828_raw_abi_version() != RK1828_RAW_ABI_VERSION:
            raise RuntimeError("librk1828_raw.so ABI version mismatch")
        err_buf = ctypes.create_string_buffer(512)
        out_ctx = ctypes.c_void_p(0)
        rc = self.lib.rk1828_raw_open(
            self.dev_path.encode("utf-8"),
            self.mutex_path.encode("utf-8") if self.mutex_path else b"",
            1 if self.hold_on_unconfirmed_destroy else 0,
            ctypes.byref(out_ctx),
            err_buf,
            len(err_buf),
        )
        if rc != 0 or not out_ctx.value:
            raise RuntimeError(
                f"rk1828_raw_open({self.dev_path}) failed (rc={rc}): "
                f"{err_buf.value.decode('utf-8', errors='replace')}"
            )
        self.ctx = out_ctx

    def close(self) -> None:
        if self.ctx.value:
            self.lib.rk1828_raw_close(self.ctx)
            self.ctx = ctypes.c_void_p(0)

    def virtual_id(self) -> int:
        return int(self.lib.rk1828_raw_virtual_id(self.ctx)) if self.ctx.value else -1

    def read_err_event(self) -> bytes:
        buf = ctypes.create_string_buffer(32)
        rc = self.lib.rk1828_raw_read_err_event(self.ctx, buf)
        if rc != 0:
            raise self._err(rc, "rk1828_raw_read_err_event")
        return bytes(buf.raw)

    def ping(self) -> dict:
        info = CRawInfo()
        rc = self.lib.rk1828_raw_ping(self.ctx, ctypes.byref(info))
        if rc != 0:
            raise self._err(rc, "rk1828_raw_ping")
        return {
            "status": info.status,
            "abi_version_hex": f"0x{info.abi_version:08x}",
            "service_magic_hex": f"0x{info.service_magic:08x}",
            "active_core_count": info.active_core_count,
            "card_rdtime_24m": info.card_rdtime_24m,
            "cbuf_paddr_base_hex": f"0x{info.cbuf_paddr_base:x}",
            "cbuf_total_bytes": info.cbuf_total_bytes,
            "cbuf_used_bytes": info.cbuf_used_bytes,
            "dram_banks": [
                {
                    "bank_id": b,
                    "total_bytes": int(info.dram_total_bytes[b]),
                    "used_bytes": int(info.dram_used_bytes[b]),
                }
                for b in range(8)
            ],
            "active_jobs": info.active_jobs,
            "total_submits": info.total_submits,
            "total_core_resets": info.total_core_resets,
            "patch_version": info.reserved,
            "patch_version_hex": f"0x{info.reserved:08x}",
        }

    def alloc(self, pool_kind: int, bank_id: int, size: int, align: int, flags: int) -> RawBuffer:
        al = CRawAlloc()
        rc = self.lib.rk1828_raw_alloc(
            self.ctx, pool_kind, bank_id, size, align, flags, ctypes.byref(al)
        )
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_alloc(pool={pool_kind}, bank={bank_id}, size={size})")
        return RawBuffer(
            pool_kind=pool_kind,
            bank_id=bank_id,
            ep_paddr=int(al.ep_paddr),
            local_addr=int(al.local_addr),
            size=int(al.aligned_size),
            pool_free_after=int(al.pool_free_after),
        )

    def free(self, ep_paddr: int) -> None:
        rc = self.lib.rk1828_raw_free(self.ctx, ep_paddr)
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_free(0x{ep_paddr:x})")

    def dma_write(self, ep_paddr: int, data: bytes) -> None:
        buf = ctypes.create_string_buffer(data, len(data))
        rc = self.lib.rk1828_raw_dma_write(self.ctx, ep_paddr, buf, len(data))
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_dma_write(0x{ep_paddr:x}, len={len(data)})")

    def dma_read(self, ep_paddr: int, size: int) -> bytes:
        buf = ctypes.create_string_buffer(size)
        rc = self.lib.rk1828_raw_dma_read(self.ctx, ep_paddr, buf, size)
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_dma_read(0x{ep_paddr:x}, len={size})")
        return bytes(buf.raw)

    def inline_write(self, ep_paddr: int, data: bytes) -> None:
        buf = ctypes.create_string_buffer(data, len(data))
        rc = self.lib.rk1828_raw_inline_write(self.ctx, ep_paddr, buf, len(data))
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_inline_write(0x{ep_paddr:x})")

    def inline_read(self, ep_paddr: int, size: int) -> bytes:
        buf = ctypes.create_string_buffer(size)
        rc = self.lib.rk1828_raw_inline_read(self.ctx, ep_paddr, buf, size)
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_inline_read(0x{ep_paddr:x})")
        return bytes(buf.raw)

    def dcache_maint(self, ep_paddr: int, size: int, mode: int = 3) -> None:
        rc = self.lib.rk1828_raw_dcache_maint(self.ctx, ep_paddr, size, mode)
        if rc != 0:
            raise self._err(rc, "rk1828_raw_dcache_maint")

    def mmio32_batch(self, domain_mode: int, ops: Sequence[tuple[int, int, int]]) -> tuple[int, list[int]]:
        n = len(ops)
        arr = (CRawMmio32Op * n)()
        for i, (op, addr, val) in enumerate(ops):
            arr[i].op = int(op)
            arr[i].value = int(val) & 0xFFFFFFFF
            arr[i].addr = int(addr) & 0xFFFFFFFFFFFFFFFF
        rdt = ctypes.c_uint64(0)
        rc = self.lib.rk1828_raw_mmio32_batch(self.ctx, domain_mode, arr, n, ctypes.byref(rdt))
        if rc != 0:
            raise self._err(rc, "rk1828_raw_mmio32_batch")
        return int(rdt.value), [int(arr[i].value) for i in range(n)]

    def _wrap_job(
        self,
        jr: CRawJobResult,
        *,
        raw_rc: int,
        host_elapsed_ms: float,
        require_job_identity: bool = True,
    ) -> JobResult:
        tc = int(jr.task_count)
        tasks = tuple(
            TaskFaultSnapshot(
                core_id=int(jr.tasks[i].core_id),
                task_state=int(jr.tasks[i].task_state),
                entry_point=int(jr.tasks[i].entry_point),
                pc=int(jr.tasks[i].pc),
                reg44=int(jr.tasks[i].reg44),
                raw_status=int(jr.tasks[i].raw_status),
                reg60=int(jr.tasks[i].reg60),
                was_reset=bool(jr.tasks[i].was_reset),
            )
            for i in range(max(0, min(tc, 4)))
        )
        res = JobResult(
            status=int(jr.status),
            job_id=int(jr.job_id),
            task_count=tc,
            done_mask=int(jr.done_mask),
            submit_rdtime=int(jr.submit_rdtime),
            done_rdtime=int(jr.done_rdtime),
            tasks=tasks,
            raw_rc=int(raw_rc),
            host_elapsed_ms=float(host_elapsed_ms),
            last_error=self.last_error_str(),
        )
        if require_job_identity and res.status in (0, 1, ERR_CORE_TIMEOUT_RESET):
            if res.job_id <= 0 or res.task_count <= 0 or res.task_count > 4 or res.submit_rdtime <= 0:
                raise RawJobValidationError(
                    "unpopulated or degenerate JobResult returned by RPC", res
                )
        return res

    def submit(
        self,
        tasks: Sequence[tuple[int, int, int, int]],
        *,
        sync: bool = True,
        timeout_ms: int = 2000,
    ) -> JobResult:
        n = len(tasks)
        arr = (CRawTaskSpec * n)()
        for i, (cid, eoff, bin_p, arg_p) in enumerate(tasks):
            arr[i].core_id = int(cid)
            arr[i].entry_off = int(eoff)
            arr[i].bin_paddr = int(bin_p)
            arr[i].arg_paddr = int(arg_p)
        jr = CRawJobResult()
        t0 = time.monotonic()
        rc = self.lib.rk1828_raw_submit(
            self.ctx,
            arr,
            n,
            SUBMIT_SYNC if sync else SUBMIT_ASYNC,
            timeout_ms,
            ctypes.byref(jr),
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        if rc != 0:
            raise self._err(rc, "rk1828_raw_submit", host_elapsed_ms=elapsed_ms)
        return self._wrap_job(jr, raw_rc=rc, host_elapsed_ms=elapsed_ms, require_job_identity=True)

    def poll(self, job_id: int) -> JobResult:
        jr = CRawJobResult()
        t0 = time.monotonic()
        rc = self.lib.rk1828_raw_poll(self.ctx, job_id, ctypes.byref(jr))
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_poll({job_id})", host_elapsed_ms=elapsed_ms)
        return self._wrap_job(jr, raw_rc=rc, host_elapsed_ms=elapsed_ms, require_job_identity=True)

    def wait(self, job_id: int, timeout_ms: int = 2000) -> JobResult:
        jr = CRawJobResult()
        t0 = time.monotonic()
        rc = self.lib.rk1828_raw_wait(self.ctx, job_id, timeout_ms, ctypes.byref(jr))
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_wait({job_id})", host_elapsed_ms=elapsed_ms)
        return self._wrap_job(jr, raw_rc=rc, host_elapsed_ms=elapsed_ms, require_job_identity=True)

    def core_reset(self, core_mask: int) -> JobResult:
        jr = CRawJobResult()
        t0 = time.monotonic()
        rc = self.lib.rk1828_raw_core_reset(self.ctx, core_mask, ctypes.byref(jr))
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        if rc != 0:
            raise self._err(rc, f"rk1828_raw_core_reset(0x{core_mask:x})", host_elapsed_ms=elapsed_ms)
        return self._wrap_job(jr, raw_rc=rc, host_elapsed_ms=elapsed_ms, require_job_identity=False)


NOC_CBUF_PACKET_PROBE_BASES: tuple[int, int] = (0x1034020000, 0x1034020400)
NOC_DRAM_PROBE_MID_BASE = 0x0C02030400
NOC_DRAM_PROBE_STRIDE = 0x40000000
NOC_LOCAL_NOC_BASES: tuple[int, int, int, int] = tuple(
    0x0C01010000 + c * 0x40000000 for c in range(4)
)  # type: ignore[assignment]


@dataclasses.dataclass(frozen=True)
class NocProbeSpec:
    """Static FlexNoC PacketProbe descriptor with hardware-specific counter layout."""

    label: str
    base: int
    kind: str  # "cbuf" | "dram_a" | "dram_b"
    main_ctl_init: int
    main_ctl_final: int
    byte_src_off: int
    chain_src_off: int
    byte_val_off: int
    chain_val_off: int

    def arm_ops(self) -> list[tuple[int, int, int]]:
        ops: list[tuple[int, int, int]] = [(1, self.base + 0x0C, 0x00)]
        if self.kind == "dram_a":
            # DRAM probe 0/1 per node: MainCtl stays 0x08; Counter pair at +0x204/+0x214.
            ops.extend(
                [
                    (1, self.base + 0x08, self.main_ctl_init),
                    (1, self.base + self.byte_src_off, 0x08),
                    (1, self.base + self.chain_src_off, 0x10),
                ]
            )
            if self.main_ctl_final != self.main_ctl_init:
                ops.append((1, self.base + 0x08, self.main_ctl_final))
            ops.append((1, self.base + 0x0C, 0x01))
            return ops
        # CBUF + DRAM probe 2/3/4: MainCtl 0x80 -> 0x88; Counter pair +0x284/+0x294.
        ops.extend(
            [
                (1, self.base + 0x08, self.main_ctl_init),
                (1, self.base + self.byte_src_off, 0x08),
                (1, self.base + self.chain_src_off, 0x10),
                (1, self.base + 0x08, self.main_ctl_final),
                (1, self.base + 0x0C, 0x01),
            ]
        )
        return ops


def expected_noc_probe_specs() -> tuple[NocProbeSpec, ...]:
    """Return the 22 stock-firmware PacketProbe definitions in canonical stop() order."""
    specs: list[NocProbeSpec] = []
    for idx, base in enumerate(NOC_CBUF_PACKET_PROBE_BASES):
        specs.append(
            NocProbeSpec(
                label=f"cbuf{idx}",
                base=base,
                kind="cbuf",
                main_ctl_init=0x80,
                main_ctl_final=0x88,
                byte_src_off=0x284,
                chain_src_off=0x294,
                byte_val_off=0x28C,
                chain_val_off=0x29C,
            )
        )
    for node in range(4):
        mid = NOC_DRAM_PROBE_MID_BASE + node * NOC_DRAM_PROBE_STRIDE
        bases = [mid - 0x400, mid, mid + 0x400, mid - 0x30400, mid - 0x30000]
        for j, base in enumerate(bases):
            if j in (0, 1):
                specs.append(
                    NocProbeSpec(
                        label=f"dram{node}_{j}",
                        base=base,
                        kind="dram_a",
                        main_ctl_init=0x08,
                        main_ctl_final=0x08,
                        byte_src_off=0x204,
                        chain_src_off=0x214,
                        byte_val_off=0x20C,
                        chain_val_off=0x21C,
                    )
                )
            else:
                specs.append(
                    NocProbeSpec(
                        label=f"dram{node}_{j}",
                        base=base,
                        kind="dram_b",
                        main_ctl_init=0x80,
                        main_ctl_final=0x88,
                        byte_src_off=0x284,
                        chain_src_off=0x294,
                        byte_val_off=0x28C,
                        chain_val_off=0x29C,
                    )
                )
    return tuple(specs)


class NocProbeUnavailable(RuntimeError):
    """Fail-closed NoC probe discovery failure with raw firmware values attached."""

    def __init__(
        self,
        reason: str,
        raw_values: Sequence[int],
        report: dict | None = None,
    ) -> None:
        self.reason = str(reason)
        self.raw_discovery = tuple(int(x) & 0xFFFFFFFFFFFFFFFF for x in raw_values)
        self.discovery_report = report or {
            "ok": False,
            "reason": self.reason,
            "raw_u64_hex": [f"0x{x:016x}" for x in self.raw_discovery],
        }
        super().__init__(
            f"NoC probe unavailable ({self.reason}); raw_u64_hex="
            f"{self.discovery_report.get('raw_u64_hex', [])}"
        )

    def to_diagnostic_dict(self) -> dict:
        return {
            "error_type": "NocProbeUnavailable",
            "probe_unavailable": True,
            "reason": self.reason,
            "raw_discovery_u64_hex": list(self.discovery_report.get("raw_u64_hex", [])),
            "discovery_report": self.discovery_report,
        }


class SubsocMmioRejected(ValueError):
    """Offline mirror of the firmware's batch-before-execute MMIO whitelist rejection."""

    def __init__(self, index: int, reason: str) -> None:
        self.index = int(index)
        self.reason = str(reason)
        super().__init__(f"subsoc MMIO batch rejected at op[{self.index}]: {self.reason}")


def validate_noc_discovery_values(
    values: Sequence[int],
) -> tuple[tuple[NocProbeSpec, ...], tuple[int, ...], dict]:
    """Validate the 26 u64 probe_sys table against the stock firmware static table."""
    raw = [int(x) & 0xFFFFFFFFFFFFFFFF for x in values]
    specs = expected_noc_probe_specs()
    expected_local = tuple(NOC_LOCAL_NOC_BASES)
    expected_cbuf = tuple(NOC_CBUF_PACKET_PROBE_BASES)
    expected_dram = tuple(s.base for s in specs[2:])
    expected = expected_local + expected_cbuf + expected_dram
    report = {
        "ok": False,
        "expected_source": "stock_subsoc_os_probe_sys_0x540163680_0x540162944",
        "raw_u64_hex": [f"0x{x:016x}" for x in raw],
        "raw_tables": {
            "local_noc": [f"0x{x:016x}" for x in raw[0:4]] if len(raw) >= 4 else [],
            "cbuf": [f"0x{x:016x}" for x in raw[4:6]] if len(raw) >= 6 else [],
            "dram": [
                [f"0x{x:016x}" for x in raw[6 + n * 5 : 6 + (n + 1) * 5]]
                for n in range(4)
            ] if len(raw) >= 26 else [],
        },
    }
    reason: str | None = None
    if len(raw) != len(expected):
        reason = f"invalid_count_{len(raw)}"
    elif all(x == 0 for x in raw):
        reason = "all_zero_table"
    elif any(x == 0 or x <= 0x1000000 for x in raw):
        reason = "mixed_invalid_table"
    elif any((x & 0x3FF) != 0 for x in raw):
        reason = "unaligned_address"
    elif len(set(raw)) != len(raw):
        reason = "duplicate_addresses"
    elif tuple(raw) != expected:
        reason = "out_of_window_or_unknown_address"
    if reason is not None:
        report["reason"] = reason
        raise NocProbeUnavailable(reason, raw, report)
    report["ok"] = True
    report["reason"] = "static_table_match"
    return specs, expected_local, report


def _noc_probe_kind(addr: int) -> tuple[int, int]:
    addr = int(addr)
    if addr < 0x0100000000 or (addr & 3) != 0:
        return 0, 0
    base = addr & ~0x3FF
    off = addr & 0x3FF
    if base in NOC_CBUF_PACKET_PROBE_BASES:
        return 2, off
    for node in range(4):
        mid = NOC_DRAM_PROBE_MID_BASE + node * NOC_DRAM_PROBE_STRIDE
        if base in (mid - 0x400, mid):
            return 1, off
        if base in (mid + 0x400, mid - 0x30400, mid - 0x30000):
            return 2, off
    if base in NOC_LOCAL_NOC_BASES:
        return 3, off
    return 0, 0


def noc_mmio_allowed(addr: int, op: int, val: int) -> bool:
    """Python mirror of the firmware-side strict subsoc MMIO whitelist."""
    op = int(op)
    val = int(val) & 0xFFFFFFFF
    if op not in (0, 1):
        return False
    # probe_sys discovery table reads (0x54029e920 + 0x30..0x11c), read-only.
    if op == 0 and 0x54029E950 <= int(addr) <= 0x54029EA3C and (int(addr) & 3) == 0:
        return True
    kind, off = _noc_probe_kind(addr)
    if kind == 3:
        if off == 0x00:
            return True
        return op == 0 and off == 0x40
    if kind == 1:
        if op == 0:
            return off in (0x08, 0x20C, 0x21C)
        if off == 0x08:
            return val == 0x08
        if off == 0x0C:
            return val <= 1
        if off == 0x28:
            return val == 1
        if off == 0x204:
            return val == 0x08
        if off == 0x214:
            return val == 0x10
        return False
    if kind == 2:
        if op == 0:
            return off in (0x08, 0x28C, 0x29C)
        if off == 0x08:
            return val in (0x80, 0x88)
        if off == 0x0C:
            return val <= 1
        if off == 0x28:
            return val == 1
        if off == 0x284:
            return val == 0x08
        if off == 0x294:
            return val == 0x10
        return False
    return False


def validate_subsoc_mmio_batch_ops(ops: Sequence[tuple[int, int, int]]) -> None:
    if len(ops) > 64:
        raise SubsocMmioRejected(64, f"batch count {len(ops)} > 64")
    for idx, (op, addr, val) in enumerate(ops):
        if int(op) not in (0, 1):
            raise SubsocMmioRejected(idx, f"unsupported op={op}")
        if not noc_mmio_allowed(addr, op, val):
            raise SubsocMmioRejected(
                idx,
                f"address=0x{int(addr):x} op={op} val=0x{int(val) & 0xFFFFFFFF:x} not in whitelist",
            )


class SimulatedRawBackend:
    """Deterministic offline RK1828 RawNpuService simulator for unit tests & device gate."""

    is_simulated = True

    def __init__(self) -> None:
        self.is_open = False
        self.rpc_seq_counter = 0
        self.rdtime = 24_000_000
        self.cbuf_total = 0x20000
        self.dram_total = 0x3C000000
        self.next_dram_off = [0x01000000] * 8
        self.next_cbuf_off = 0x00001000
        self.allocs: dict[int, tuple[int, int, bytearray]] = {}  # ep_paddr -> (pool, bank, buf)
        self.mmio: dict[int, int] = {}
        self.next_job_id = 1
        self.jobs: dict[int, JobResult] = {}
        self.total_submits = 0
        self.total_resets = 0
        self.sim_dram_traffic = [0, 0, 0, 0]
        self.sim_cbuf_traffic = 0
        self._init_sim_probe_sys()

    def _init_sim_probe_sys(self) -> None:
        psys = 0x54029E920
        for c in range(4):
            self._set_u64(psys + 0x30 + c * 8, 0x0C01010000 + c * 0x40000000)
        self._set_u64(psys + 0x70, 0x1034020000)
        self._set_u64(psys + 0x78, 0x1034020400)
        for node in range(4):
            mid = 0x0C02030400 + node * 0x40000000
            subs = [mid - 0x400, mid, mid + 0x400, mid - 0x30400, mid - 0x30000]
            for j, addr in enumerate(subs):
                self._set_u64(psys + 0x80 + (node * 5 + j) * 8, addr)

    def _set_u64(self, addr: int, val: int) -> None:
        self.mmio[addr] = val & 0xFFFFFFFF
        self.mmio[addr + 4] = (val >> 32) & 0xFFFFFFFF

    def rpc_seq_count(self) -> int:
        return self.rpc_seq_counter

    def _bump_rpc_seq(self) -> int:
        self.rpc_seq_counter += 1
        return self.rpc_seq_counter

    def open(self) -> None:
        self._bump_rpc_seq()
        self.is_open = True

    def close(self) -> None:
        self._bump_rpc_seq()
        self.is_open = False

    def virtual_id(self) -> int:
        return 1 if self.is_open else -1

    def read_err_event(self) -> bytes:
        self._bump_rpc_seq()
        return b"\x00" * 32

    def ping(self) -> dict:
        self.rdtime += 2400
        cbuf_used = sum(len(b) for pk, _, b in self.allocs.values() if pk == POOL_CBUF)
        dram_used = [
            sum(len(b) for pk, bk, b in self.allocs.values() if pk == POOL_DRAM and bk == bank)
            for bank in range(8)
        ]
        return {
            "status": 0,
            "abi_version_hex": f"0x{RK1828_RAW_ABI_VERSION:08x}",
            "service_magic_hex": f"0x{RK1828_RAW_SERVICE_MAGIC:08x}",
            "active_core_count": 4,
            "card_rdtime_24m": self.rdtime,
            "cbuf_paddr_base_hex": "0x1040000000",
            "cbuf_total_bytes": self.cbuf_total,
            "cbuf_used_bytes": cbuf_used,
            "dram_banks": [
                {"bank_id": b, "total_bytes": self.dram_total if b < 4 else 0, "used_bytes": dram_used[b]}
                for b in range(8)
            ],
            "active_jobs": 0,
            "total_submits": self.total_submits,
            "total_core_resets": self.total_resets,
            "patch_version": RK1828_RAW_PATCH_VERSION,
            "patch_version_hex": f"0x{RK1828_RAW_PATCH_VERSION:08x}",
        }

    def alloc(self, pool_kind: int, bank_id: int, size: int, align: int, flags: int) -> RawBuffer:
        align = max(64, align)
        if size <= 0 or (align & (align - 1)) != 0:
            raise RuntimeError("invalid alloc size or alignment")
        if pool_kind == POOL_DRAM:
            base = 0x400000000 + bank_id * 0x40000000
            off = (self.next_dram_off[bank_id] + align - 1) & ~(align - 1)
            self.next_dram_off[bank_id] = off + size + 64
            ep = base + off
            free_after = self.dram_total - self.next_dram_off[bank_id]
        elif pool_kind == POOL_CBUF:
            base = 0x1040000000
            off = (self.next_cbuf_off + align - 1) & ~(align - 1)
            if off + size > self.cbuf_total:
                raise RuntimeError("simulated CBUF out of memory")
            self.next_cbuf_off = off + size + 64
            ep = base + off
            free_after = self.cbuf_total - self.next_cbuf_off
        else:
            raise RuntimeError(f"invalid pool_kind={pool_kind}")
        fill = b"\x00" if (flags & ALLOC_ZERO) else b"\xAA"
        self.allocs[ep] = (pool_kind, bank_id, bytearray(fill * size))
        return RawBuffer(
            pool_kind=pool_kind,
            bank_id=bank_id,
            ep_paddr=ep,
            local_addr=(ep & 0x7FFFFFFF) if pool_kind == POOL_CBUF else (ep & 0x3FFFFFFF),
            size=size,
            pool_free_after=free_after,
        )

    def free(self, ep_paddr: int) -> None:
        if ep_paddr not in self.allocs:
            raise RuntimeError(f"unknown allocation 0x{ep_paddr:x}")
        del self.allocs[ep_paddr]

    def _find_slice(self, ep_paddr: int, size: int) -> tuple[int, int, bytearray, int]:
        for base, (pk, bk, buf) in self.allocs.items():
            if base <= ep_paddr and (ep_paddr + size) <= (base + len(buf)):
                return pk, bk, buf, ep_paddr - base
        raise RuntimeError(f"unmapped simulated address 0x{ep_paddr:x} (len={size})")

    def _find_by_local(self, bank_id: int, local_addr: int, size: int) -> tuple[int, int, bytearray, int]:
        for base, (pk, bk, buf) in self.allocs.items():
            if (pk == POOL_DRAM and bk == bank_id) or pk == POOL_CBUF:
                b_loc = (base & 0x7FFFFFFF) if pk == POOL_CBUF else (base & 0x3FFFFFFF)
                if b_loc <= local_addr and (local_addr + size) <= (b_loc + len(buf)):
                    return pk, bk, buf, local_addr - b_loc
        raise RuntimeError(f"unmapped simulated local_addr 0x{local_addr:x} on bank {bank_id}")

    def dma_write(self, ep_paddr: int, data: bytes) -> None:
        pk, bk, buf, off = self._find_slice(ep_paddr, len(data))
        buf[off : off + len(data)] = data
        if pk == POOL_CBUF:
            self.sim_cbuf_traffic += len(data)
        elif bk < 4:
            self.sim_dram_traffic[bk] += len(data)

    def dma_read(self, ep_paddr: int, size: int) -> bytes:
        pk, bk, buf, off = self._find_slice(ep_paddr, size)
        if pk == POOL_CBUF:
            self.sim_cbuf_traffic += size
        elif bk < 4:
            self.sim_dram_traffic[bk] += size
        return bytes(buf[off : off + size])

    def inline_write(self, ep_paddr: int, data: bytes) -> None:
        self.dma_write(ep_paddr, data)

    def inline_read(self, ep_paddr: int, size: int) -> bytes:
        return self.dma_read(ep_paddr, size)

    def dcache_maint(self, ep_paddr: int, size: int, mode: int = 3) -> None:
        _ = (ep_paddr, size, mode)

    def mmio32_batch(self, domain_mode: int, ops: Sequence[tuple[int, int, int]]) -> tuple[int, list[int]]:
        _ = domain_mode
        try:
            validate_subsoc_mmio_batch_ops(ops)
        except SubsocMmioRejected as exc:
            raise RawRpcError("rk1828_raw_mmio32_batch", -22, str(exc)) from exc
        self._bump_rpc_seq()
        self.rdtime += 600
        # Project simulated NOC traffic into the hardware-specific PacketProbe counters.
        specs = expected_noc_probe_specs()
        for spec in specs:
            val = 0
            if spec.label == "cbuf0":
                val = self.sim_cbuf_traffic
            elif spec.label.startswith("dram") and spec.kind == "dram_a" and spec.label.endswith("_0"):
                node = int(spec.label[4:-2])
                val = self.sim_dram_traffic[node]
            self.mmio[spec.base + spec.byte_val_off] = val & 0xFFFF
            self.mmio[spec.base + spec.chain_val_off] = (val >> 16) & 0xFFFF
        for node in range(4):
            loc_noc = NOC_LOCAL_NOC_BASES[node]
            self.mmio[loc_noc + 0x40] = (self.rdtime * 32) & 0xFFFFFFFF
            self.mmio[loc_noc + 0x80] = self.sim_dram_traffic[node] & 0xFFFFFFFF

        out: list[int] = []
        for op, addr, val in ops:
            if op == 1:
                self.mmio[addr] = val & 0xFFFFFFFF
                if (addr & 0xFF) == 0x28 and val == 1:
                    # StatGo resets simulated CBUF traffic accumulators.
                    if (addr & ~0xFFF) == 0x1034020000:
                        self.sim_cbuf_traffic = 0
                out.append(val & 0xFFFFFFFF)
            else:
                out.append(self.mmio.get(addr, 0))
        return self.rdtime, out

    def _emulate_one_task(self, cid: int, eoff: int, bin_p: int, arg_p: int) -> TaskFaultSnapshot:
        _, _, bin_buf, bin_off = self._find_slice(bin_p, 0x60)
        eff_eoff = eoff if eoff != 0 else struct.unpack_from("<I", bin_buf, bin_off + 0x08)[0]
        struct.pack_into(
            "<IIIII",
            bin_buf,
            bin_off + 0x08,
            eff_eoff,
            cid,
            normalize_npu_local_addr(arg_p),
            arg_p & 0xFFFFFFFF,
            (arg_p >> 32) & 0xFFFFFFFF,
        )
        # Detect intentional infinite-loop `jal zero, 0` (`0x0000006f`) without `sw 1 -> 96(0xfff00000)` (`0x0612a023` / `96(t0)`)
        code_slice = bytes(bin_buf[bin_off + eff_eoff :])
        has_completion_store = False
        spin_rel: int | None = None
        for rel in range(0, len(code_slice) - 3, 4):
            insn = struct.unpack_from("<I", code_slice, rel)[0]
            if (insn & 0xFE007FFF) == 0x06002023:  # sw rs2, 96(rs1) -> PC+0x60 = 1
                has_completion_store = True
            if insn == 0x0000006F and spin_rel is None:
                spin_rel = rel

        if not has_completion_store and spin_rel is not None:
            # Emulate stamped hang write if present + live halted PC capture + per-core soft reset!
            if arg_p:
                try:
                    _, _, abuf, aoff = self._find_slice(arg_p, 8)
                    if len(code_slice) >= 0x24:
                        struct.pack_into("<II", abuf, aoff, 0xDEAD1828, cid)
                except RuntimeError:
                    pass
            self.total_resets += 1
            halted_pc = ((bin_p & 0x3FFFFFFF) + eff_eoff + spin_rel) & 0xFFFFFFFF
            return TaskFaultSnapshot(
                core_id=cid,
                task_state=2,
                entry_point=((bin_p & 0x3FFFFFFF) + eff_eoff) & 0xFFFFFFFF,
                pc=halted_pc,
                reg44=0x1,
                raw_status=0x0,
                reg60=0x0,
                was_reset=True,
            )

        is_rv32_l1 = (
            len(bin_buf) - bin_off >= 0x60
            and bytes(bin_buf[bin_off : bin_off + 4]) == b"RV32"
            and struct.unpack_from("<I", bin_buf, bin_off + 0x40)[0] == L1_MAGIC
        )
        if is_rv32_l1:
            meta_off = bin_off + L1_META_OFF
            meta_magic, _code_len, poll_count_meta, action_count = struct.unpack_from(
                "<4I", bin_buf, meta_off
            )
            if meta_magic == L1_META_MAGIC:
                for idx in range(min(action_count, L1_META_MAX_ACTIONS)):
                    src_loc, dst_loc, nbytes = struct.unpack_from(
                        "<III", bin_buf, meta_off + 16 + idx * 12
                    )
                    if nbytes > 0:
                        pk_s, bk_s, sbuf, soff = self._find_by_local(cid, src_loc, nbytes)
                        pk_d, bk_d, dbuf, doff = self._find_by_local(cid, dst_loc, nbytes)
                        dbuf[doff : doff + nbytes] = sbuf[soff : soff + nbytes]
                        if pk_s == POOL_CBUF:
                            self.sim_cbuf_traffic += nbytes
                        elif bk_s < 4:
                            self.sim_dram_traffic[bk_s] += nbytes
                        if pk_d == POOL_CBUF:
                            self.sim_cbuf_traffic += nbytes
                        elif bk_d < 4:
                            self.sim_dram_traffic[bk_d] += nbytes
                polls = poll_count_meta
            else:
                polls = 0
            op_cnt = struct.unpack_from("<I", bin_buf, bin_off + 0x44)[0]
            plim = struct.unpack_from("<I", bin_buf, bin_off + 0x54)[0]
            struct.pack_into(
                "<8I",
                bin_buf,
                bin_off + 0x40,
                L1_MAGIC,
                op_cnt,
                4,
                op_cnt,
                0,
                plim,
                cid,
                polls,
            )
        elif arg_p:
            # Emulate L0 affine_xor or legacy L1 `"L1DS"` descriptor stream
            _, _, abuf, aoff = self._find_slice(arg_p, 32)
            magic = struct.unpack_from("<I", abuf, aoff)[0]
            if magic == L1_MAGIC:
                op_cnt = struct.unpack_from("<I", abuf, aoff + 4)[0]
                # Emulate DPU+DPU_RDMA FP16 copy kicks inside L1DS if present
                pos = aoff + 32
                last_dst_loc: int | None = None
                last_src_loc: int | None = None
                last_copy_elems: int = 0
                polls = 0
                while pos + 4 <= len(abuf):
                    op = struct.unpack_from("<I", abuf, pos)[0]
                    pos += 4
                    if op == L1_OP_END:
                        break
                    elif op == L1_OP_NOP or op == L1_OP_DDMA_HANDSHAKE:
                        continue
                    elif op in (L1_OP_WRITE32, L1_OP_WRITE16):
                        waddr, wval = struct.unpack_from("<II", abuf, pos)
                        pos += 8
                        if waddr == 0xFFF04030:
                            last_dst_loc = wval
                        elif waddr == 0xFFF05054:
                            last_src_loc = wval
                        elif waddr == 0xFFF00808 and wval == 24 and last_copy_elems > 0 and last_src_loc is not None and last_dst_loc is not None:
                            nbytes = last_copy_elems * 2
                            _, _, sbuf, soff = self._find_by_local(cid, last_src_loc, nbytes)
                            _, _, dbuf, doff = self._find_by_local(cid, last_dst_loc, nbytes)
                            dbuf[doff : doff + nbytes] = sbuf[soff : soff + nbytes]
                            self.sim_dram_traffic[cid] += 2 * nbytes
                            last_copy_elems = 0
                    elif op == L1_OP_READ32_DISCARD:
                        pos += 4
                    elif op == L1_OP_VEC32:
                        vaddr, vcnt = struct.unpack_from("<II", abuf, pos)
                        pos += 8
                        vwords = struct.unpack_from(f"<{vcnt}I", abuf, pos)
                        pos += 4 * vcnt
                        if vaddr == 0xFFF04010 and vcnt >= 6 and vwords[0] == 0x40802211:
                            last_copy_elems = (vwords[5] & 0xFFFF) + 1
                    elif op == L1_OP_VEC16:
                        _, vcnt = struct.unpack_from("<II", abuf, pos)
                        pos += 8 + 4 * ((vcnt + 1) // 2)
                    elif op == L1_OP_POLL_7D0:
                        pos += 4
                        polls += 1
                struct.pack_into("<IIIII", abuf, aoff + 8, 4, op_cnt, 0, cid, polls)
                # Correct header fields +0x08..+0x1c
                plim = struct.unpack_from("<I", abuf, aoff + 20)[0]
                struct.pack_into("<6I", abuf, aoff + 8, 4, op_cnt, 0, plim, cid, polls)
            elif len(abuf) - aoff >= 48:
                # L0 affine_xor arg layout
                src_l, dst_l, wcnt, shift_k, add_c, xor_m = struct.unpack_from("<6I", abuf, aoff)
                if 0 < wcnt <= 65536:
                    _, _, sbuf, soff = self._find_by_local(cid, src_l, wcnt * 4)
                    _, _, dbuf, doff = self._find_by_local(cid, dst_l, wcnt * 4)
                    sh = shift_k & 31
                    for k in range(wcnt):
                        sv = struct.unpack_from("<I", sbuf, soff + 4 * k)[0]
                        dv = (((((sv << sh) + sv) & 0xFFFFFFFF) + add_c) ^ xor_m) + cid
                        struct.pack_into("<I", dbuf, doff + 4 * k, dv & 0xFFFFFFFF)
                    struct.pack_into("<4I", abuf, aoff + 32, 0x52415730, cid, wcnt, 0)
                    self.sim_dram_traffic[cid] += wcnt * 8

        return TaskFaultSnapshot(
            core_id=cid,
            task_state=3,
            entry_point=((bin_p & 0x3FFFFFFF) + eff_eoff) & 0xFFFFFFFF,
            pc=0,
            reg44=0,
            raw_status=0,
            reg60=1,
            was_reset=False,
        )

    def submit(
        self,
        tasks: Sequence[tuple[int, int, int, int]],
        *,
        sync: bool = True,
        timeout_ms: int = 2000,
    ) -> JobResult:
        _ = timeout_ms
        self._bump_rpc_seq()
        self.total_submits += 1
        jid = self.next_job_id
        self.next_job_id += 1
        t0 = self.rdtime
        self.rdtime += 1200
        snaps = tuple(self._emulate_one_task(cid, eoff, bp, ap) for cid, eoff, bp, ap in tasks)
        any_reset = any(s.was_reset for s in snaps)
        done_mask = 0
        for idx, s in enumerate(snaps):
            if s.task_state == 3:
                done_mask |= 1 << idx
        fin = JobResult(
            status=ERR_CORE_TIMEOUT_RESET if any_reset else 0,
            job_id=jid,
            task_count=len(snaps),
            done_mask=done_mask,
            submit_rdtime=t0,
            done_rdtime=self.rdtime,
            tasks=snaps,
        )
        if sync:
            return fin
        self.jobs[jid] = fin
        return JobResult(
            status=1,
            job_id=jid,
            task_count=len(snaps),
            done_mask=0,
            submit_rdtime=t0,
            done_rdtime=t0,
            tasks=snaps,
        )

    def poll(self, job_id: int) -> JobResult:
        self._bump_rpc_seq()
        return self.jobs.pop(job_id)

    def wait(self, job_id: int, timeout_ms: int = 2000) -> JobResult:
        _ = timeout_ms
        self._bump_rpc_seq()
        return self.jobs.pop(job_id)

    def core_reset(self, core_mask: int) -> JobResult:
        self._bump_rpc_seq()
        t0 = self.rdtime
        self.rdtime += 480
        snaps = []
        for c in range(4):
            if core_mask & (1 << c):
                self.total_resets += 1
                snaps.append(
                    TaskFaultSnapshot(
                        core_id=c, task_state=4, entry_point=0, pc=0,
                        reg44=0, raw_status=0, reg60=0, was_reset=True,
                    )
                )
        return JobResult(
            status=0, job_id=0, task_count=len(snaps), done_mask=0,
            submit_rdtime=t0, done_rdtime=self.rdtime, tasks=tuple(snaps),
        )


class NocBandwidthProbe:
    """Hardware `FlexNoC PacketProbe` + per-core local NPU NOC telemetry (`subsoc` MMIO).

    Addresses and counter layouts are validated against the stock firmware probe_sys
    static table before any PacketProbe MMIO is issued; there is no silent fallback to
    unverified default addresses.
    """

    PROBE_SYS_VA = 0x54029E920

    def __init__(self, dev: "RawNpuDevice") -> None:
        self.dev = dev
        specs = expected_noc_probe_specs()
        self.probe_specs: tuple[NocProbeSpec, ...] = ()
        self.cbuf_probes: tuple[int, int] = NOC_CBUF_PACKET_PROBE_BASES
        self.dram_probes: list[list[int]] = [
            [specs[2 + n * 5 + j].base for j in range(5)] for n in range(4)
        ]
        self.local_noc: list[int] = list(NOC_LOCAL_NOC_BASES)
        self.raw_discovery_u64s: tuple[int, ...] = ()
        self.discovery_report: dict = {
            "ok": None,
            "reason": "not_discovered",
            "raw_u64_hex": [],
        }
        self._discovered = False
        self._started = False
        self._t0_rdtime: int = 0
        self._local_cyc0: list[int] = [0] * 4

    def _batch_phase(
        self,
        name: str,
        ops: Sequence[tuple[int, int, int]],
        *,
        batch: int | None = None,
    ) -> tuple[int, list[int]]:
        addrs = [int(op[1]) for op in ops]
        fields: dict = {
            "ops_count": len(ops),
            "addr_min": f"0x{min(addrs):x}" if addrs else None,
            "addr_max": f"0x{max(addrs):x}" if addrs else None,
        }
        if batch is not None:
            fields["batch"] = int(batch)
        self.dev.record_phase(name + ".enter", **fields)
        try:
            rdt, vals = self.dev.backend.mmio32_batch(MMIO_DOMAIN_SUBSOC, ops)
        except BaseException as exc:
            err_fields = {
                "ops_count": len(ops),
                "rc": getattr(exc, "rc", None),
                "error": str(exc),
            }
            if batch is not None:
                err_fields["batch"] = int(batch)
            self.dev.record_phase(name + ".error", **err_fields)
            raise
        done_fields: dict = {
            "ops_count": len(ops),
            "returned_ops": len(vals),
            "rdtime": int(rdt),
        }
        if batch is not None:
            done_fields["batch"] = int(batch)
        self.dev.record_phase(name + ".done", **done_fields)
        return int(rdt), [int(v) & 0xFFFFFFFF for v in vals]

    def discover_from_firmware(self) -> None:
        if self._discovered:
            return
        # Read boot-populated probe_sys pointers from subsoc_os 0x54029e920
        ops: list[tuple[int, int, int]] = []
        # 4 local_noc u64 + 2 cbuf u64 + 20 dram u64 = 26 u64 = 52 u32 reads (<= 64!)
        addrs_u64 = (
            [self.PROBE_SYS_VA + 0x30 + c * 8 for c in range(4)]
            + [self.PROBE_SYS_VA + 0x70, self.PROBE_SYS_VA + 0x78]
            + [self.PROBE_SYS_VA + 0x80 + k * 8 for k in range(20)]
        )
        for a in addrs_u64:
            ops.append((0, a, 0))
            ops.append((0, a + 4, 0))
        try:
            _, vals = self._batch_phase("probe.discover", ops)
        except BaseException as exc:
            self.discovery_report = {
                "ok": False,
                "reason": "discovery_rpc_error",
                "error": str(exc),
                "raw_u64_hex": [],
            }
            raise
        if len(vals) != len(ops):
            report = {
                "ok": False,
                "reason": f"discovery_short_reply_{len(vals)}_{len(ops)}",
                "raw_u64_hex": [],
            }
            self.discovery_report = report
            self.dev.record_phase(
                "probe.discover.rejected",
                probe_unavailable=True,
                reason=report["reason"],
            )
            raise NocProbeUnavailable(report["reason"], [], report)
        u64s = [vals[2 * i] | (vals[2 * i + 1] << 32) for i in range(len(addrs_u64))]
        self.raw_discovery_u64s = tuple(u64s)
        try:
            specs, expected_local, report = validate_noc_discovery_values(u64s)
        except NocProbeUnavailable as exc:
            self.discovery_report = exc.discovery_report
            self.dev.record_phase(
                "probe.discover.rejected",
                probe_unavailable=True,
                reason=exc.reason,
                raw_u64_count=len(u64s),
            )
            raise
        self.probe_specs = specs
        self.cbuf_probes = (specs[0].base, specs[1].base)
        self.dram_probes = [
            [specs[2 + n * 5 + j].base for j in range(5)] for n in range(4)
        ]
        self.local_noc = list(expected_local)
        self.discovery_report = report
        self._discovered = True

    def _arm_probes_group(self) -> int:
        # Type A probes use 5 writes, Type B probes 6 writes; 10 probes/batch <= 60 ops.
        last_rdt = 0
        for batch_idx, start in enumerate(range(0, len(self.probe_specs), 10)):
            ops: list[tuple[int, int, int]] = []
            for spec in self.probe_specs[start : start + 10]:
                ops.extend(spec.arm_ops())
            last_rdt, _ = self._batch_phase(
                f"probe.arm.batch{batch_idx}", ops, batch=batch_idx
            )
        return last_rdt

    def start(self) -> None:
        self.discover_from_firmware()
        self._arm_probes_group()
        specs = self.probe_specs
        # Buffer phase log lines while the hardware window is open: no per-line
        # file syscalls / fsyncs may perturb the measured bandwidth window.
        self.dev.begin_phase_buffering()
        try:
            # Read-modify-write MainCtl |= 0x08 before StatGo, and local Ctl |= 0x04.
            pre_ops: list[tuple[int, int, int]] = [
                (0, spec.base + 0x08, 0x00) for spec in specs
            ] + [(0, ln + 0x00, 0x00) for ln in self.local_noc]
            _, pre_vals = self._batch_phase("probe.go.read", pre_ops)
            if len(pre_vals) < len(pre_ops):
                raise RuntimeError("short probe.go.read reply")
            go_ops: list[tuple[int, int, int]] = []
            for idx, spec in enumerate(specs):
                main_ctl = (int(pre_vals[idx]) | 0x08) & 0xFFFFFFFF
                go_ops.append((1, spec.base + 0x08, main_ctl))
                go_ops.append((1, spec.base + 0x28, 1))
            base_idx = len(specs)
            for j, ln in enumerate(self.local_noc):
                ctl = (int(pre_vals[base_idx + j]) | 0x04) & 0xFFFFFFFF
                go_ops.append((1, ln + 0x00, ctl))
                go_ops.append((0, ln + 0x40, 0))
            rdt, vals = self._batch_phase("probe.go", go_ops)
            self._t0_rdtime = rdt
            cycle_base = 2 * len(specs)
            self._local_cyc0 = [vals[cycle_base + 2 * c + 1] for c in range(4)]
            self._started = True
        except BaseException:
            self.dev.end_phase_buffering()
            raise

    def stop(self) -> dict:
        if not self._discovered:
            raise RuntimeError("NoC probe stop() before successful discovery")
        specs = self.probe_specs
        try:
            # Hardware-specific read offsets: type A uses +0x20C/+0x21C, type B +0x28C/+0x29C.
            rd_ops: list[tuple[int, int, int]] = []
            for spec in specs:
                rd_ops.append((0, spec.base + spec.byte_val_off, 0))
                rd_ops.append((0, spec.base + spec.chain_val_off, 0))
            for ln in self.local_noc:
                rd_ops.append((0, ln + 0x00, 0))
                rd_ops.append((0, ln + 0x40, 0))
            t1_rdtime, vals = self._batch_phase("probe.stop.read", rd_ops)
            if len(vals) != len(rd_ops):
                raise RuntimeError(
                    f"short probe.stop.read reply: {len(vals)} != {len(rd_ops)}"
                )

            pp_bytes: list[int] = []
            for k in range(len(specs)):
                lo = int(vals[2 * k]) & 0xFFFF
                hi = int(vals[2 * k + 1]) & 0xFFFF
                pp_bytes.append((hi << 16) | lo)
            base_idx = 2 * len(specs)
            ctls = [int(vals[base_idx + 2 * c]) for c in range(4)]
            cycles = [int(vals[base_idx + 2 * c + 1]) for c in range(4)]

            # Cleanly disarm probes and clear only Ctl bit 0x04 on local NPU NoC blocks.
            disarm_ops: list[tuple[int, int, int]] = [
                (1, spec.base + 0x0C, 0) for spec in specs
            ]
            for c, ln in enumerate(self.local_noc):
                disarm_ops.append((1, ln + 0x00, (ctls[c] & ~0x04) & 0xFFFFFFFF))
            self._batch_phase("probe.stop.disarm", disarm_ops)
            self._started = False

            cbuf_total = pp_bytes[0] + pp_bytes[1]
            dram_per_node = [sum(pp_bytes[2 + n * 5 : 2 + (n + 1) * 5]) for n in range(4)]
            dram_total = sum(dram_per_node)
            cyc_deltas = [
                (cycles[c] - self._local_cyc0[c]) & 0xFFFFFFFF for c in range(4)
            ]

            elapsed_ticks = max(1, t1_rdtime - self._t0_rdtime)
            elapsed_us = elapsed_ticks / 24.0
            elapsed_s = elapsed_ticks / 24_000_000.0
            return {
                "window_elapsed_us": round(elapsed_us, 3),
                "cbuf_bytes": cbuf_total,
                "cbuf_probes_bytes": [pp_bytes[0], pp_bytes[1]],
                "cbuf_bw_mbps": round((cbuf_total / (1024.0 * 1024.0)) / elapsed_s, 3),
                "dram_total_bytes": dram_total,
                "dram_node_bytes": dram_per_node,
                "dram_bw_mbps": round((dram_total / (1024.0 * 1024.0)) / elapsed_s, 3),
                "local_npu_noc_cycle_delta": cyc_deltas,
            }
        finally:
            self.dev.end_phase_buffering()


class RawNpuDevice:
    """High-level `.rknn`-free RK1828 Direct Control SDK."""

    def __init__(
        self,
        *,
        dev_path: str = DEFAULT_DEV,
        mutex_path: str = DEFAULT_MUTEX,
        hold_on_unconfirmed_destroy: bool = True,
        backend: CRawLibraryBackend | SimulatedRawBackend | None = None,
        diagnostic_dir: Path | str | None = None,
        phase_prefix: str = "device",
    ) -> None:
        self.backend = (
            backend
            if backend is not None
            else CRawLibraryBackend(
                dev_path=dev_path,
                mutex_path=mutex_path,
                hold_on_unconfirmed_destroy=hold_on_unconfirmed_destroy,
            )
        )
        self._owned_allocs: list[int] = []
        self._l1_exec_per_core: dict[int, RawBuffer] = {}
        self.diagnostic_history: list[dict] = []
        self.phase_prefix = str(phase_prefix)
        self._phase_seq = 0
        self._phase_records: list[dict] = []
        self._phase_buffering = False
        self._pending_phase_lines: list[str] = []
        self.diagnostic_dir = Path(diagnostic_dir) if diagnostic_dir is not None else None
        if self.diagnostic_dir is not None:
            self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
        self.failure_archive_path = (
            self.diagnostic_dir / "failure_diagnostic.json"
            if self.diagnostic_dir is not None
            else None
        )
        self.phase_log_path = (
            self.diagnostic_dir / "device_phase_trace.jsonl"
            if self.diagnostic_dir is not None
            else None
        )

    def backend_rpc_seq(self) -> int:
        fn = getattr(self.backend, "rpc_seq_count", None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                return 0
        return 0

    def record_phase(self, name: str, **fields) -> dict:
        self._phase_seq += 1
        rec: dict = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "time_epoch": round(time.time(), 6),
            "phase_seq": self._phase_seq,
            "phase": f"{self.phase_prefix}.{name}",
        }
        rec.update(fields)
        if "rpc_seq" not in rec:
            rec["rpc_seq"] = self.backend_rpc_seq()
        self._phase_records.append(rec)
        if len(self._phase_records) > 512:
            self._phase_records = self._phase_records[-512:]
        if self.phase_log_path is not None:
            line = json.dumps(rec, sort_keys=True) + "\n"
            if self._phase_buffering:
                self._pending_phase_lines.append(line)
            else:
                self._append_phase_lines([line])
        return rec

    def _append_phase_lines(self, lines: Sequence[str]) -> None:
        if self.phase_log_path is None or not lines:
            return
        try:
            with self.phase_log_path.open("a", encoding="utf-8") as fh:
                fh.write("".join(lines))
                fh.flush()
                os.fsync(fh.fileno())
        except OSError:
            pass

    def begin_phase_buffering(self) -> None:
        """Buffer phase log lines in memory to avoid fsync stalls inside timing windows."""
        self._phase_buffering = True

    def end_phase_buffering(self) -> None:
        self._phase_buffering = False
        if self._pending_phase_lines:
            lines = list(self._pending_phase_lines)
            self._pending_phase_lines.clear()
            if self.phase_log_path is not None:
                self._append_phase_lines(lines)

    def _persist_failure_before_close(self, exc_type, exc, tb) -> None:
        if self.failure_archive_path is None or exc is None:
            return
        diag = exc.to_diagnostic_dict() if hasattr(exc, "to_diagnostic_dict") else None
        doc = {
            "ok": False,
            "phase": "pre_close_failure",
            "persisted_before_close": True,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "exception_type": exc_type.__name__ if exc_type is not None else type(exc).__name__,
            "exception_message": str(exc),
            "exception_diagnostic": diag,
            "traceback": "".join(traceback.format_exception(exc_type, exc, tb)),
            "phase_prefix": self.phase_prefix,
            "phase_log_path": str(self.phase_log_path) if self.phase_log_path else None,
            "recent_phase_trace": list(self._phase_records[-128:]),
            "recent_device_job_history": list(self.diagnostic_history[-32:]),
        }
        target = self.failure_archive_path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, indent=2, sort_keys=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
            try:
                dfd = os.open(str(target.parent), os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
        except OSError:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def __enter__(self) -> "RawNpuDevice":
        self.record_phase("device_open.enter")
        try:
            self.open()
        except BaseException as exc:
            self.record_phase(
                "device_open.error",
                rc=getattr(exc, "rc", None),
                error=str(exc),
            )
            raise
        self.record_phase("device_open.done")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            self.record_phase(
                "exception.observed",
                exception_type=exc_type.__name__ if exc_type is not None else type(exc).__name__,
                exception_message=str(exc),
                rc=getattr(exc, "rc", None),
            )
            self._persist_failure_before_close(exc_type, exc, tb)
            self.end_phase_buffering()
        self.close()

    def open(self) -> None:
        self.backend.open()

    def close(self) -> None:
        self.end_phase_buffering()
        self._l1_exec_per_core.clear()
        self.record_phase("close.enter", owned_allocations=len(self._owned_allocs))
        for ep in reversed(self._owned_allocs):
            ep_hex = f"0x{ep:x}"
            self.record_phase("close.free.enter", ep_paddr=ep_hex)
            try:
                self.backend.free(ep)
            except Exception as exc:
                self.record_phase(
                    "close.free.error",
                    ep_paddr=ep_hex,
                    rc=getattr(exc, "rc", None),
                    error=str(exc),
                )
            else:
                self.record_phase("close.free.done", ep_paddr=ep_hex)
        self._owned_allocs.clear()
        self.record_phase("close.backend.enter")
        self.backend.close()
        self.record_phase("close.done")

    def ping(self) -> dict:
        return self.backend.ping()

    def read_err_event(self) -> bytes:
        return self.backend.read_err_event()

    def alloc_dram(
        self,
        size: int,
        *,
        bank_id: int = 0,
        align: int = 256,
        zero: bool = False,
        track: bool = True,
    ) -> RawBuffer:
        buf = self.backend.alloc(POOL_DRAM, bank_id, size, align, ALLOC_ZERO if zero else 0)
        if track:
            self._owned_allocs.append(buf.ep_paddr)
        return buf

    def alloc_cbuf(
        self,
        size: int,
        *,
        align: int = 256,
        zero: bool = False,
        track: bool = True,
    ) -> RawBuffer:
        buf = self.backend.alloc(POOL_CBUF, 0, size, align, ALLOC_ZERO if zero else 0)
        if track:
            self._owned_allocs.append(buf.ep_paddr)
        return buf

    def free(self, buf_or_paddr: RawBuffer | int) -> None:
        ep = buf_or_paddr.ep_paddr if isinstance(buf_or_paddr, RawBuffer) else int(buf_or_paddr)
        self.backend.free(ep)
        if ep in self._owned_allocs:
            self._owned_allocs.remove(ep)

    def dma_write(self, buf_or_paddr: RawBuffer | int, data: bytes, *, offset: int = 0) -> None:
        ep = buf_or_paddr.ep_paddr if isinstance(buf_or_paddr, RawBuffer) else int(buf_or_paddr)
        self.backend.dma_write(ep + offset, data)

    def dma_read(self, buf_or_paddr: RawBuffer | int, size: int, *, offset: int = 0) -> bytes:
        ep = buf_or_paddr.ep_paddr if isinstance(buf_or_paddr, RawBuffer) else int(buf_or_paddr)
        return self.backend.dma_read(ep + offset, size)

    def inline_write(self, buf_or_paddr: RawBuffer | int, data: bytes, *, offset: int = 0) -> None:
        ep = buf_or_paddr.ep_paddr if isinstance(buf_or_paddr, RawBuffer) else int(buf_or_paddr)
        self.backend.inline_write(ep + offset, data)

    def inline_read(self, buf_or_paddr: RawBuffer | int, size: int, *, offset: int = 0) -> bytes:
        ep = buf_or_paddr.ep_paddr if isinstance(buf_or_paddr, RawBuffer) else int(buf_or_paddr)
        return self.backend.inline_read(ep + offset, size)

    def ensure_l1_executor(self, core_id: int) -> None:
        if core_id < 0 or core_id > 3:
            raise ValueError(f"RK1828 has 4 active NPU cores (0..3), got core_id={core_id}")
        # Self-contained unrolled RV32+V L1 images are submitted directly; no shared
        # table-driven micro-executor buffer is allocated or reused.
        return None

    def _record_job_call(self, label: str, fn) -> JobResult:
        try:
            jr = fn()
            entry = {"call": label, "ok": True, "job": jr.to_diagnostic_dict()}
            self.diagnostic_history.append(entry)
            if len(self.diagnostic_history) > 32:
                self.diagnostic_history = self.diagnostic_history[-32:]
            return jr
        except Exception as exc:
            diag = exc.to_diagnostic_dict() if hasattr(exc, "to_diagnostic_dict") else {"repr": repr(exc)}
            if hasattr(exc, "job_result") and isinstance(exc.job_result, JobResult):
                diag["job"] = exc.job_result.to_diagnostic_dict()
            self.diagnostic_history.append({"call": label, "ok": False, "error": diag})
            if len(self.diagnostic_history) > 32:
                self.diagnostic_history = self.diagnostic_history[-32:]
            raise

    def raw_submit_rv32(
        self,
        core_id: int,
        bin_buf_or_paddr: RawBuffer | int,
        *,
        arg_buf_or_paddr: RawBuffer | int = 0,
        entry_off: int = RV32_ENTRY_OFF,
        timeout_ms: int = 2000,
        sync: bool = True,
    ) -> JobResult:
        bp = bin_buf_or_paddr.ep_paddr if isinstance(bin_buf_or_paddr, RawBuffer) else int(bin_buf_or_paddr)
        ap = arg_buf_or_paddr.ep_paddr if isinstance(arg_buf_or_paddr, RawBuffer) else int(arg_buf_or_paddr)
        return self._record_job_call(
            f"raw_submit_rv32(core={core_id}, sync={sync}, tmo={timeout_ms})",
            lambda: self.backend.submit([(core_id, entry_off, bp, ap)], sync=sync, timeout_ms=timeout_ms),
        )

    def raw_submit_rv32_multi(
        self,
        specs: Sequence[tuple[int, RawBuffer | int, RawBuffer | int]],
        *,
        entry_off: int = RV32_ENTRY_OFF,
        timeout_ms: int = 2000,
        sync: bool = True,
    ) -> JobResult:
        tasks = [
            (
                int(cid),
                entry_off,
                b.ep_paddr if isinstance(b, RawBuffer) else int(b),
                a.ep_paddr if isinstance(a, RawBuffer) else int(a),
            )
            for cid, b, a in specs
        ]
        cores = [t[0] for t in tasks]
        return self._record_job_call(
            f"raw_submit_rv32_multi(cores={cores}, sync={sync}, tmo={timeout_ms})",
            lambda: self.backend.submit(tasks, sync=sync, timeout_ms=timeout_ms),
        )

    def raw_submit_descriptors(
        self,
        core_id: int,
        desc_buf_or_paddr: RawBuffer | int,
        *,
        timeout_ms: int = 2000,
        sync: bool = True,
    ) -> JobResult:
        if core_id < 0 or core_id > 3:
            raise ValueError(f"RK1828 has 4 active NPU cores (0..3), got core_id={core_id}")
        dp = desc_buf_or_paddr.ep_paddr if isinstance(desc_buf_or_paddr, RawBuffer) else int(desc_buf_or_paddr)
        return self._record_job_call(
            f"raw_submit_descriptors(core={core_id}, sync={sync}, tmo={timeout_ms})",
            lambda: self.backend.submit(
                [(core_id, RV32_ENTRY_OFF, dp, dp)],
                sync=sync,
                timeout_ms=timeout_ms,
            ),
        )

    def raw_submit_descriptors_multi(
        self,
        core_desc_pairs: Sequence[tuple[int, RawBuffer | int]],
        *,
        timeout_ms: int = 2000,
        sync: bool = True,
    ) -> JobResult:
        tasks = []
        for cid, db in core_desc_pairs:
            core_id = int(cid)
            if core_id < 0 or core_id > 3:
                raise ValueError(f"RK1828 has 4 active NPU cores (0..3), got core_id={core_id}")
            dp = db.ep_paddr if isinstance(db, RawBuffer) else int(db)
            tasks.append((core_id, RV32_ENTRY_OFF, dp, dp))
        cores = [t[0] for t in tasks]
        return self._record_job_call(
            f"raw_submit_descriptors_multi(cores={cores}, sync={sync}, tmo={timeout_ms})",
            lambda: self.backend.submit(tasks, sync=sync, timeout_ms=timeout_ms),
        )

    def poll_job(self, job_id: int) -> JobResult:
        return self._record_job_call(f"poll_job({job_id})", lambda: self.backend.poll(job_id))

    def wait_job(self, job_id: int, *, timeout_ms: int = 2000) -> JobResult:
        return self._record_job_call(
            f"wait_job({job_id}, tmo={timeout_ms})",
            lambda: self.backend.wait(job_id, timeout_ms=timeout_ms),
        )

    def soft_reset_cores(self, core_mask: int) -> JobResult:
        return self._record_job_call(
            f"soft_reset_cores(0x{core_mask:x})",
            lambda: self.backend.core_reset(core_mask),
        )

    def noc_probe(self) -> NocBandwidthProbe:
        return NocBandwidthProbe(self)
