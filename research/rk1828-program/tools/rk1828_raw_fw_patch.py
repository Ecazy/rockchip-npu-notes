#!/usr/bin/env python3
"""In-memory incremental RAM firmware patcher for RK1828 `.rknn`-free RawNpuService.

Patches stock `/lib/firmware/rknn3_rk1820.img` strictly in host RAM (never modifies
disk firmware or card non-volatile flash/OTP):
  1. `subsoc_os` (`0x540080000`, LBA `0x2000`):
     - `0x54010bd40` (`fs_mount_oneshot`): `c.li a0, 0; c.jr ra` (eliminates 5.0 s SD
       mount timeout -> `< 1.0 s` cold boot).
     - `[0x540143660, 0x5401446f0)` (`4,240` B verified 0-xref `pwm` FinSH cave):
       `RawNpuBridge` handling `0x7107` (`MMIO32_BATCH_SUBSOC`) locally on `subsoc`
       interconnect (`FlexNoC PacketProbe`) and bridging `0x7100..0x7107` to `node2_os`.
     - static `rt_mq` object at `0x540144600` (112 B) and 4-message pool at
       `0x540144670` (96 B) before the 32 B raw-bridge slot at `0x5401446d0`; the
       request thread uses native `rt_mq_recv`, and the reply hook enqueues the
       reply pointer via native `rt_mq_send` (`0x540157480`).
     - `0x54016e2f8`: 4-byte reply-intercept trampoline for `"RAWSERV1"` (`0x5241575345525631`).
     - `0x5401ca250`: 4-byte unknown-opcode trampoline in `NNService::dispatchMessage`
       (100% stock `NNService` coexistence for `0x00..0x2305`).
  2. `node2_os` (`0x480080000`, LBA `0x6000`):
     - `[0x48009a4f0, 0x48009b690)` (`4,512` B verified 0-xref FinSH `clear/version/list/help/ps/free` cave) +
       `FSymTab` redirects `0x480110a58..0x480110af8 -> 0x48009a4f0`:
       `RawNpuService` implementing `0x7100..0x7107` (`RAW_PING_INFO`, `RAW_MEM_ALLOC`,
       `RAW_MEM_FREE`, `RAW_SUBMIT`, `RAW_POLL`, `RAW_WAIT` with pre-reset live fault
       register capture + non-power-cycle per-core soft reset, `RAW_CORE_RESET`,
       `RAW_INLINE_MEM_MMIO`). Task waits use the native completion `rt_event` at
       `*(void **)(npu_dev + 0x1b0)` with OR|CLEAR option `6` and rdtime absolute
       deadlines (bounded sub-tick tail spin, no full extra tick), then native
       `rknpu_tasks_wait` final cleanup/recovery with return-code checks. The
       `RAW_PING_INFO` reserved word reports firmware patch version `0x00020001`.
     - `0x4800a6a58`: 4-byte RPC dispatch trampoline for `(sub_msg_type >> 8) == 0x71`.
  3. Recomputes both `RESC` SHA256 digests (`hdr[0x64:0x84]` and `tail[-32:]`) without
     changing `RESC` `sz_field`, `.data`, `.bss`, or `heap_begin`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

EXPECTED_STOCK_FW_SHA256 = "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5"
DEFAULT_STOCK_FW_PATH = Path("/lib/firmware/rknn3_rk1820.img")

SUBSOC_BASE = 0x540080000
SUBSOC_FS_MOUNT_VA = 0x54010BD40
SUBSOC_REPLY_HOOK_VA = 0x54016E2F8
SUBSOC_REQ_HOOK_VA = 0x5401CA250
SUBSOC_CAVE_START = 0x540143660
SUBSOC_CAVE_END = 0x5401446F0
SUBSOC_REPLY_TRAMP_VA = 0x540143668
SUBSOC_REQ_TRAMP_VA = 0x5401436A0
SUBSOC_C_ENTRY_VA = 0x5401436E0
SUBSOC_MQ_VA = 0x540144600  # 112 B rt_mq object before slot
SUBSOC_MQ_POOL_VA = 0x540144670  # 4 x 24 B message pool for pointer delivery
SUBSOC_SLOT_VA = 0x5401446D0  # 32 B raw bridge state at end of subsoc cave

NODE2_BASE = 0x480080000
NODE2_RPC_HOOK_VA = 0x4800A6A58
NODE2_FSYM_SLOTS = (
    (0x480110A58, 0x48009B4B0),
    (0x480110A78, 0x48009A510),
    (0x480110A98, 0x48009A4F0),
    (0x480110AB8, 0x48009B630),
    (0x480110AD8, 0x48009B5E0),
    (0x480110AF8, 0x48009B570),
)
NODE2_CAVE_START = 0x48009A4F0
NODE2_CAVE_END = 0x48009B690
NODE2_TRAMP_VA = 0x48009A4F8
NODE2_C_ENTRY_VA = 0x48009A538
NODE2_STATE_PTR_VA = 0x48009B688  # 8 B at end of node2 cave

RAWSERV_TAG = 0x5241575345525631  # "RAWSERV1"
RAWSERV_PATCH_VERSION = 0x00020001  # RTOS event-driven wait optimization build


def enc_j(pc: int, target: int, rd: int = 0) -> int:
    off = target - pc
    if (off & 1) != 0 or not (-0x100000 <= off < 0x100000):
        raise ValueError(f"J-type offset out of range: pc={pc:#x} -> target={target:#x} (off={off:#x})")
    u = off & 0x1FFFFF
    imm20 = (u >> 20) & 1
    imm10_1 = (u >> 1) & 0x3FF
    imm11 = (u >> 11) & 1
    imm19_12 = (u >> 12) & 0xFF
    return (imm20 << 31) | (imm10_1 << 21) | (imm11 << 20) | (imm19_12 << 12) | (rd << 7) | 0x6F


def enc_b(funct3: int, rs1: int, rs2: int, pc: int, target: int) -> int:
    off = target - pc
    if (off & 1) != 0 or not (-0x1000 <= off < 0x1000):
        raise ValueError(f"B-type offset out of range: pc={pc:#x} -> target={target:#x}")
    u = off & 0x1FFF
    imm12 = (u >> 12) & 1
    imm10_5 = (u >> 5) & 0x3F
    imm4_1 = (u >> 1) & 0xF
    imm11 = (u >> 11) & 1
    return (
        (imm12 << 31)
        | (imm10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (imm4_1 << 8)
        | (imm11 << 7)
        | 0x63
    )


def enc_i(opcode: int, funct3: int, rd: int, rs1: int, imm12: int) -> int:
    if not (-2048 <= imm12 <= 2047):
        raise ValueError(f"I-type imm12 out of range: {imm12}")
    return ((imm12 & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode


def enc_s(opcode: int, funct3: int, rs1: int, rs2: int, imm12: int) -> int:
    if not (-2048 <= imm12 <= 2047):
        raise ValueError(f"S-type imm12 out of range: {imm12}")
    u = imm12 & 0xFFF
    return ((u >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | ((u & 0x1F) << 7) | opcode


def enc_u(opcode: int, rd: int, imm20: int) -> int:
    return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | opcode


def split_pcrel(pc: int, target: int) -> tuple[int, int]:
    off = target - pc
    hi = (off + 0x800) >> 12
    lo = off - (hi << 12)
    return hi & 0xFFFFF, lo


def build_subsoc_trampolines() -> tuple[bytes, bytes]:
    """Build `subsoc_reply_tramp` @ `0x540143668` and `subsoc_req_tramp` @ `0x5401436a0`.

    The reply hook enqueues the `s1` reply pointer into the static rt_mq object via
    stock `rt_mq_send` (`0x540157480`) so the waiting request thread wakes immediately
    instead of polling with `rt_thread_mdelay(1)`.
    """
    ZERO, RA, SP, T0, T1, S0, S1, A0, A1, A2, A3, A4, S2, S3 = (
        0, 1, 2, 5, 6, 8, 9, 10, 11, 12, 13, 14, 18, 19
    )

    va0 = SUBSOC_REPLY_TRAMP_VA
    tag_off = 0x30 - 0x04  # tag lives at va0 + 0x30; auipc t1 at va0 + 0x04
    hi_mq, lo_mq = split_pcrel(va0 + 0x14, SUBSOC_MQ_VA)
    rep_bytes = bytearray()
    rep_bytes += struct.pack(
        "<III",
        enc_i(0x03, 0x3, S2, S1, 16),                 # +0x00: ld s2, 16(s1)
        enc_u(0x17, T1, 0),                           # +0x04: auipc t1, 0 (t1 = va0 + 4)
        enc_i(0x03, 0x3, T0, T1, tag_off),            # +0x08: ld t0, tag(t1) -> @ va0 + 0x30
    )
    rep_bytes += struct.pack(
        "<I", enc_b(0x1, S2, T0, va0 + 0x0C, va0 + 0x28)  # +0x0c: bne s2, t0, stock
    )
    rep_bytes += struct.pack("<I", 0x0330000F)        # +0x10: fence rw, rw
    rep_bytes += struct.pack(
        "<II",
        enc_u(0x17, A0, hi_mq),                       # +0x14: auipc a0, hi_mq
        enc_i(0x13, 0x0, A0, A0, lo_mq),              # +0x18: addi a0, a0, lo_mq
    )
    rep_bytes += struct.pack("<HH", 0x858A, 0x4621)   # +0x1c: c.mv a1, sp; c.li a2, 8
    rep_bytes += struct.pack(
        "<III",
        enc_j(va0 + 0x20, 0x540157480, rd=RA),        # +0x20: jal ra, rt_mq_send
        enc_j(va0 + 0x24, 0x54016E2BC),               # +0x24: j 0x54016e2bc (loop next)
        enc_j(va0 + 0x28, 0x54016E2FC),               # +0x28: j 0x54016e2fc (stock)
    )
    rep_bytes += struct.pack("<I", 0x00000013)        # +0x2c: nop
    rep_bytes += struct.pack("<Q", RAWSERV_TAG)       # +0x30: tag
    assert len(rep_bytes) == 0x38
    rep_bytes = bytes(rep_bytes)

    va1 = SUBSOC_REQ_TRAMP_VA
    srliw_t0_a3_8 = (8 << 20) | (A3 << 15) | (5 << 12) | (T0 << 7) | 0x1B
    words_req = [
        srliw_t0_a3_8,                                # +0x00: srliw t0, a3, 8
        enc_i(0x13, 0x0, T1, ZERO, 0x71),             # +0x04: addi t1, zero, 0x71
        enc_b(0x0, T0, T1, va1 + 0x08, va1 + 0x18),   # +0x08: beq t0, t1, do_raw (+0x18)
        enc_b(0x4, A4, ZERO, va1 + 0x0C, va1 + 0x14), # +0x0c: blt a4, zero, +0x14
        enc_j(va1 + 0x10, 0x5401CA254),               # +0x10: j 0x5401ca254
        enc_j(va1 + 0x14, 0x5401C9C9C),               # +0x14: j 0x5401c9c9c
        enc_i(0x13, 0x0, SP, SP, -16),                # +0x18: addi sp, sp, -16
        enc_s(0x23, 0x3, SP, RA, 8),                  # +0x1c: sd ra, 8(sp)
        enc_i(0x13, 0x0, A0, S1, 0),                  # +0x20: mv a0, s1 (self)
        enc_i(0x13, 0x0, A1, S0, 0),                  # +0x24: mv a1, s0 (msg_item)
        enc_i(0x13, 0x0, A2, S3, 0),                  # +0x28: mv a2, s3 (req_body)
        enc_j(va1 + 0x2C, SUBSOC_C_ENTRY_VA, rd=RA),  # +0x2c: jal ra, subsoc_raw_dispatch
        enc_i(0x03, 0x3, RA, SP, 8),                  # +0x30: ld ra, 8(sp)
        enc_i(0x13, 0x0, SP, SP, 16),                 # +0x34: addi sp, sp, 16
        enc_j(va1 + 0x38, 0x5401C9C9C),               # +0x38: j 0x5401c9c9c
        0x00000013,                                   # +0x3c: nop
    ]
    req_bytes = struct.pack(f"<{len(words_req)}I", *words_req)
    assert len(req_bytes) == 0x40
    return rep_bytes, req_bytes


def build_node2_trampoline() -> bytes:
    """Build `node2_tramp` @ `0x480098f88` -> `NODE2_C_ENTRY_VA` @ `0x480098fc8`."""
    ZERO, RA, SP, T0, T1, S1, A0, A1, S7, S8, S9 = 0, 1, 2, 5, 6, 9, 10, 11, 23, 24, 25
    va = NODE2_TRAMP_VA
    srliw_t0_s9_8 = (8 << 20) | (S9 << 15) | (5 << 12) | (T0 << 7) | 0x1B
    words = [
        srliw_t0_s9_8,                                # +0x00: srliw t0, s9, 8
        enc_i(0x13, 0x0, T1, ZERO, 0x71),             # +0x04: addi t1, zero, 0x71
        enc_b(0x0, T0, T1, va + 0x08, va + 0x14),     # +0x08: beq t0, t1, do_raw (+0x14)
        enc_j(va + 0x0C, 0x4800B22E0, rd=RA),         # +0x0c: jal ra, 0x4800b22e0
        enc_j(va + 0x10, 0x4800A6A5C),                # +0x10: j 0x4800a6a5c
        enc_i(0x13, 0x0, SP, SP, -16),                # +0x14: addi sp, sp, -16
        enc_s(0x23, 0x3, SP, RA, 8),                  # +0x18: sd ra, 8(sp)
        enc_i(0x13, 0x0, A0, S1, 0),                  # +0x1c: mv a0, s1 (req)
        enc_i(0x13, 0x0, A1, S9, 0),                  # +0x20: mv a1, s9 (opcode)
        enc_j(va + 0x24, NODE2_C_ENTRY_VA, rd=RA),    # +0x24: jal ra, node2_raw_dispatch
        enc_i(0x13, 0x0, S8, A0, 0),                  # +0x28: mv s8, a0
        enc_i(0x13, 0x0, S7, ZERO, 0),                # +0x2c: li s7, 0
        enc_i(0x03, 0x3, RA, SP, 8),                  # +0x30: ld ra, 8(sp)
        enc_i(0x13, 0x0, SP, SP, 16),                 # +0x34: addi sp, sp, 16
        enc_j(va + 0x38, 0x4800A6CD0),                # +0x38: j 0x4800a6cd0
        0x00000013,                                   # +0x3c: nop
    ]
    out = struct.pack(f"<{len(words)}I", *words)
    assert len(out) == 0x40  # 0x480098f88 + 0x40 == 0x480098fc8 == NODE2_C_ENTRY_VA
    return out


# ---------------------------------------------------------------------------
# Freestanding C sources for `subsoc_os` bridge and `node2_os` RawNpuService
# ---------------------------------------------------------------------------

SUBSOC_C_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

static inline __attribute__((always_inline)) void raw_zero(void *dst, u64 n) {
    volatile u8 *p = (volatile u8 *)dst;
    for (u64 i = 0; i < n; i++) p[i] = 0;
}

static inline __attribute__((always_inline)) void raw_copy(void *dst, const void *src, u64 n) {
    volatile u8 *d = (volatile u8 *)dst;
    const volatile u8 *s = (const volatile u8 *)src;
    for (u64 i = 0; i < n; i++) d[i] = s[i];
}

static inline __attribute__((always_inline)) u64 rdtime_u64(void) {
    u64 v;
    __asm__ volatile("rdtime %0" : "=r"(v));
    return v;
}

struct SubsocRawSlot {
    u8 *req_buf;
    u32 npu_powered;
    u32 bridge_seq;
    u32 mq_ready;
};

static inline __attribute__((always_inline)) void send_host_reply(
    void *self, void *in_msg_item, const u8 *req_body, u32 opcode, const u8 *payload, u64 payload_len
) {
    void *(*op_new)(u64) = (void *(*)(u64))0x5400bd7f0ULL;
    void (*op_del)(void *) = (void (*)(void *))0x5400bd850ULL;
    void *(*get_alloc)(void *) = (void *(*)(void *))0x5401d035aULL;
    void (*alloc_imsg)(u64 *, void *, u64) = (void (*)(u64 *, void *, u64))0x5401cf3f0ULL;
    int (*srv_send)(void *, void *) = (int (*)(void *, void *))0x5401cfff6ULL;

    u64 total_len = 0x80ULL + payload_len;
    u64 wire_len = (total_len < 0x100ULL) ? 0x100ULL : total_len;

    u8 *out_item = (u8 *)op_new(0x18ULL);
    if (!out_item) return;
    *(u32 *)(out_item + 0x00) = *(u32 *)in_msg_item;
    *(u32 *)(out_item + 0x04) = 0;
    *(u64 *)(out_item + 0x08) = 0;
    *(u64 *)(out_item + 0x10) = 0;

    void *srv = *(void **)((u8 *)self + 0x28);
    void *mgr = get_alloc(srv);
    u64 sp_pair[2];
    sp_pair[0] = 0;
    sp_pair[1] = 0;
    alloc_imsg(sp_pair, mgr, wire_len);
    *(u64 *)(out_item + 0x08) = sp_pair[0];
    *(u64 *)(out_item + 0x10) = sp_pair[1];

    void *imsg = (void *)sp_pair[0];
    if (imsg) {
        u64 vtbl = *(u64 *)imsg;
        u8 *(*data_fn)(void *) = (u8 *(*)(void *))(*(u64 *)(vtbl + 0x30));
        void (*flush_fn)(void *) = (void (*)(void *))(*(u64 *)(vtbl + 0x38));
        void (*rel_fn)(void *) = (void (*)(void *))(*(u64 *)(vtbl + 0x18));

        u8 *dst = data_fn(imsg);
        if (dst) {
            raw_zero(dst, wire_len);
            raw_copy(dst, req_body, 0x80ULL);
            *(u32 *)(dst + 0x30) = 0x01352891U;
            *(u32 *)(dst + 0x34) = opcode;
            *(u64 *)(dst + 0x38) = wire_len;
            if (payload && payload_len > 0) {
                raw_copy(dst + 0x80, payload, payload_len);
            }
            flush_fn(imsg);
            srv_send(srv, out_item);
        }
        rel_fn(imsg);
    }

    u8 *ctrl = (u8 *)sp_pair[1];
    if (ctrl) {
        i32 old_use = __atomic_fetch_add((i32 *)(ctrl + 0x30), -1, __ATOMIC_ACQ_REL);
        if (old_use == 1) {
            u64 cv = *(u64 *)ctrl;
            ((void (*)(void *))(*(u64 *)(cv + 0x10)))(ctrl);
            i32 old_wk = __atomic_fetch_add((i32 *)(ctrl + 0x34), -1, __ATOMIC_ACQ_REL);
            if (old_wk == 1) {
                cv = *(u64 *)ctrl;
                ((void (*)(void *))(*(u64 *)(cv + 0x18)))(ctrl);
            }
        }
    }
    op_del(out_item);
}

static inline __attribute__((always_inline)) void send_bridge_err(
    void *self, void *in_msg_item, const u8 *req_body, u32 opcode, i32 err_code
) {
    u32 err_pay[4];
    err_pay[0] = (u32)err_code;
    err_pay[1] = 0x52415745U; /* "RAWE" */
    err_pay[2] = 0x42524447U; /* "BRDG" */
    err_pay[3] = opcode;
    send_host_reply(self, in_msg_item, req_body, opcode, (const u8 *)err_pay, 16ULL);
}

/* Static NoC PacketProbe whitelist. Returns:
 *   0 = invalid/unknown address
 *   1 = DRAM probes 0/1 per node (MainCtl 0x08, BYTE +0x204, CHAIN +0x214)
 *   2 = DRAM probes 2/3/4 per node and both CBUF probes
 *       (MainCtl 0x80/0x88, BYTE +0x284, CHAIN +0x294)
 *   3 = per-core local NPU NoC counter block (Ctl +0x00, cycle +0x40)
 */
static inline __attribute__((always_inline)) int noc_probe_kind(u64 addr, u32 *off) {
    if (addr < 0x0100000000ULL || (addr & 3ULL) != 0ULL) return 0;
    u64 base = addr & ~0x3FFULL;
    *off = (u32)(addr & 0x3FFULL);
    if (base == 0x1034020000ULL || base == 0x1034020400ULL) return 2;
    for (u32 n = 0U; n < 4U; n++) {
        u64 mid = 0x0C02030400ULL + (u64)n * 0x40000000ULL;
        if (base == mid - 0x400ULL || base == mid) return 1;
        if (base == mid + 0x400ULL || base == mid - 0x30400ULL || base == mid - 0x30000ULL) return 2;
    }
    for (u32 c = 0U; c < 4U; c++) {
        if (base == 0x0C01010000ULL + (u64)c * 0x40000000ULL) return 3;
    }
    return 0;
}

static inline __attribute__((always_inline)) int noc_mmio_allowed(u64 addr, u32 op, u32 val) {
    if (op > 1U) return 0;
    /* probe_sys discovery table reads (0x54029e920 + 0x30..0x11c), read-only. */
    if (op == 0U && addr >= 0x54029E950ULL && addr <= 0x54029EA3CULL && (addr & 3ULL) == 0ULL) return 1;
    u32 off = 0U;
    int kind = noc_probe_kind(addr, &off);
    if (kind == 3) {
        if (off == 0x00U) return 1;
        return (op == 0U && off == 0x40U) ? 1 : 0;
    }
    if (kind == 1) {
        if (op == 0U) return (off == 0x08U || off == 0x20CU || off == 0x21CU) ? 1 : 0;
        if (off == 0x08U) return val == 0x08U;
        if (off == 0x0CU) return val <= 1U;
        if (off == 0x28U) return val == 1U;
        if (off == 0x204U) return val == 0x08U;
        if (off == 0x214U) return val == 0x10U;
        return 0;
    }
    if (kind == 2) {
        if (op == 0U) return (off == 0x08U || off == 0x28CU || off == 0x29CU) ? 1 : 0;
        if (off == 0x08U) return (val == 0x80U || val == 0x88U) ? 1 : 0;
        if (off == 0x0CU) return val <= 1U;
        if (off == 0x28U) return val == 1U;
        if (off == 0x284U) return val == 0x08U;
        if (off == 0x294U) return val == 0x10U;
        return 0;
    }
    return 0;
}

__attribute__((section(".text.entry")))
int subsoc_raw_dispatch(void *self, void *msg_item, u8 *req_body, u32 opcode) {
    u64 host_req_len = *(u64 *)(req_body + 0x38);
    if (host_req_len < 0x80ULL || host_req_len > 0x1800ULL) {
        send_bridge_err(self, msg_item, req_body, opcode, -22);
        return 0;
    }

    struct SubsocRawSlot *slot = (struct SubsocRawSlot *)0x5401446d0ULL;
    // Pin PD_NPU (domain 97) powered ON via subsoc rknpu3_srv_power_on (0x54016db1c)
    if (!slot->npu_powered) {
        void (*srv_pwr_on)(void) = (void (*)(void))0x54016db1cULL;
        srv_pwr_on();
        slot->npu_powered = 1U;
    }
    // Ensure active PM run mode & NPU CRU clocks via rknpu3_srv_clk_on (0x54016db60)
    if (opcode == 0x7103U || opcode == 0x7105U || opcode == 0x7106U || opcode == 0x7107U) {
        void (*srv_clk_on)(void) = (void (*)(void))0x54016db60ULL;
        srv_clk_on();
    }

    // Fast subsoc-local path: 0x7107 sub_mode == 3 (MMIO32_BATCH_SUBSOC for FlexNoC PacketProbe)
    if (opcode == 0x7107U && host_req_len >= 0x98ULL && *(u32 *)(req_body + 0x80) == 3U) {
        u32 count = *(u32 *)(req_body + 0x84);
        if (count > 64U || host_req_len < 0x98ULL + (u64)count * 16ULL) {
            send_bridge_err(self, msg_item, req_body, opcode, -22);
            return 0;
        }
        u8 local_rep[24 + 64 * 16];
        u64 t0 = rdtime_u64();
        *(i32 *)(local_rep + 0x00) = 0;
        *(u32 *)(local_rep + 0x04) = count;
        *(u64 *)(local_rep + 0x08) = t0;
        *(u64 *)(local_rep + 0x10) = 0;
        /* Validate the entire batch before issuing any side effect. */
        for (u32 i = 0; i < count; i++) {
            const u8 *ent = req_body + 0x98ULL + (u64)i * 16ULL;
            u32 op = *(const u32 *)(ent + 0);
            u32 val = *(const u32 *)(ent + 4);
            u64 addr = *(const u64 *)(ent + 8);
            if (!noc_mmio_allowed(addr, op, val)) {
                send_bridge_err(self, msg_item, req_body, opcode, -22);
                return 0;
            }
        }
        for (u32 i = 0; i < count; i++) {
            const u8 *ent = req_body + 0x98ULL + (u64)i * 16ULL;
            u8 *out_ent = local_rep + 24ULL + (u64)i * 16ULL;
            u32 op = *(const u32 *)(ent + 0);
            u32 val = *(const u32 *)(ent + 4);
            u64 addr = *(const u64 *)(ent + 8);
            u32 rval = val;
            if (op == 1U) {
                *(volatile u32 *)addr = val;
                __asm__ volatile("fence iorw, iorw" ::: "memory");
            } else {
                __asm__ volatile("fence iorw, iorw" ::: "memory");
                rval = *(volatile u32 *)addr;
            }
            *(u32 *)(out_ent + 0) = op;
            *(u32 *)(out_ent + 4) = rval;
            *(u64 *)(out_ent + 8) = addr;
        }
        send_host_reply(self, msg_item, req_body, opcode, local_rep, 24ULL + (u64)count * 16ULL);
        return 0;
    }

    // Bridge 0x7100..0x7107 to node2_os via inter-SoC mailbox 0x5401a7e6e
    i32 bridge_err = -62; /* -ETIME default */
    void *mq = (void *)0x540144600ULL;
    if (!slot->mq_ready) {
        int (*mq_init)(void *, const char *, void *, u64, u64, u32) =
            (int (*)(void *, const char *, void *, u64, u64, u32))0x540154030ULL;
        int mq_rc = mq_init(mq, (const char *)0x540234760ULL, (void *)0x540144670ULL, 8ULL, 96ULL, 0U);
        if (mq_rc != 0) {
            bridge_err = -12;
            goto do_bridge_fail;
        }
        slot->mq_ready = 1U;
    }
    if (!slot->req_buf) {
        void *(*op_new)(u64) = (void *(*)(u64))0x5400bd7f0ULL;
        u64 raw = (u64)op_new(0x2080ULL);
        if (!raw) {
            send_bridge_err(self, msg_item, req_body, opcode, -12);
            return 0;
        }
        slot->req_buf = (u8 *)((raw + 63ULL) & ~63ULL);
    }

    u32 bridge_tmo_ms = 2500U;
    if (opcode == 0x7103U && host_req_len >= 0x8cULL) {
        u32 flg = *(const u32 *)(req_body + 0x84);
        u32 tmo = *(const u32 *)(req_body + 0x88);
        if (tmo == 0U) tmo = 2000U;
        if (flg & 1U) bridge_tmo_ms = tmo + 1500U;
    } else if (opcode == 0x7105U && host_req_len >= 0x88ULL) {
        u32 tmo = *(const u32 *)(req_body + 0x84);
        if (tmo == 0U) tmo = 2000U;
        bridge_tmo_ms = tmo + 1500U;
    }
    if (bridge_tmo_ms > 60000U) bridge_tmo_ms = 60000U;

    u32 bseq = ++slot->bridge_seq;
    if (bseq == 0U) bseq = ++slot->bridge_seq;

    u8 *q = slot->req_buf;
    u64 n2_len = (host_req_len < 0x100ULL) ? 0x100ULL : ((host_req_len + 63ULL) & ~63ULL);
    raw_zero(q, n2_len);
    if (host_req_len > 0x80ULL) {
        raw_copy(q + 0x80, req_body + 0x80, host_req_len - 0x80ULL);
    }
    *(u32 *)(q + 0x00) = 0x05019d62U;
    *(u32 *)(q + 0x04) = 0x0134dadbU;
    *(u32 *)(q + 0x08) = 0x52415731U;
    *(u32 *)(q + 0x0c) = 0U;
    *(volatile u32 *)(q + 0x10) = 0x45525631U;
    *(volatile u32 *)(q + 0x14) = 0x52415753U;
    *(u16 *)(q + 0x1a) = 0;
    *(u32 *)(q + 0x1c) = opcode;
    *(u64 *)(q + 0x20) = n2_len;
    *(u32 *)(q + 0x2c) = bseq;

    __asm__ volatile("fence rw, rw" ::: "memory");

    int (*mq_recv)(void *, void *, u64, i32) = (int (*)(void *, void *, u64, i32))0x540157a80ULL;
    void (*dcache_fn)(int, void *, u64) = (void (*)(int, void *, u64))0x540093150ULL;

    // Drain and release any late replies queued from earlier timed-out requests.
    u8 *stale = (u8 *)0;
    while (mq_recv(mq, &stale, 8ULL, 0) >= 0) {
        if (stale) {
            stale[0x28] = 1;
            __asm__ volatile("fence rw, rw" ::: "memory");
            dcache_fn(1, stale, 0x80ULL);
        }
        stale = (u8 *)0;
    }

    int (*ipc_send)(void *, u32, int, int) = (int (*)(void *, u32, int, int))0x5401a7e6eULL;
    int s_rc = ipc_send(q, (u32)n2_len, 1, 0);
    if (s_rc < 0) {
        bridge_err = s_rc;
        goto do_bridge_fail;
    }

    u64 deadline = rdtime_u64() + (u64)bridge_tmo_ms * 24000ULL;
    u8 *n2_rep = (u8 *)0;
    i32 wait_err = 0;

    while (1) {
        u64 now = rdtime_u64();
        if (now >= deadline) break;
        u64 ticks = (deadline - now) / 480000ULL; /* 24 MHz rdtime, 50 Hz tick = 20 ms */
        if (ticks > 0x7fffffffULL) ticks = 0x7fffffffULL;
        u8 *cand = (u8 *)0;
        int r_rc = mq_recv(mq, &cand, 8ULL, (i32)ticks);
        if (r_rc >= 0) {
            if (!cand) continue;
            if (*(u32 *)(cand + 0x2c) == bseq) {
                n2_rep = cand;
                break;
            }
            // Release stale reply from an earlier timed-out bridge request
            cand[0x28] = 1;
            __asm__ volatile("fence rw, rw" ::: "memory");
            dcache_fn(1, cand, 0x80ULL);
            continue;
        }
        if (r_rc != -116) {
            wait_err = -5;
            break;
        }
        __asm__ volatile("fence rw, rw" ::: "memory");
    }

    if (wait_err != 0) {
        bridge_err = wait_err;
        goto do_bridge_fail;
    }
    if (!n2_rep) {
        bridge_err = -62; /* -ETIME */
        goto do_bridge_fail;
    }

    u64 rep_len = *(u64 *)(n2_rep + 0x20);
    u64 pay_len = (rep_len > 0x80ULL && rep_len <= 0x1800ULL) ? (rep_len - 0x80ULL) : 8ULL;

    send_host_reply(self, msg_item, req_body, opcode, n2_rep + 0x80, pay_len);

    n2_rep[0x28] = 1;
    __asm__ volatile("fence rw, rw" ::: "memory");
    dcache_fn(1, n2_rep, 0x80ULL);
    return 0;

do_bridge_fail:
    send_bridge_err(self, msg_item, req_body, opcode, bridge_err);
    return 0;
}
"""

NODE2_C_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;

static inline __attribute__((always_inline)) void raw_zero(void *dst, u64 n) {
    void *(*fn)(void *, int, u64) = (void *(*)(void *, int, u64))0x4800a1010ULL;
    fn(dst, 0, n);
}

static inline __attribute__((always_inline)) void raw_copy(void *dst, const void *src, u64 n) {
    void *(*fn)(void *, const void *, u64) = (void *(*)(void *, const void *, u64))0x480092fc0ULL;
    fn(dst, src, n);
}

static inline __attribute__((always_inline)) u64 rdtime_u64(void) {
    u64 v;
    __asm__ volatile("rdtime %0" : "=r"(v));
    return v;
}

struct __attribute__((packed)) RknpuTask {
    u32 id;
    i32 core_id;
    u64 bin_addr;
    u32 regcmd_num;
    u32 reserved;
    volatile u32 state;
};

struct __attribute__((packed)) RknpuSubmit {
    u32 task_start;
    u32 task_number;
    u64 task_obj_addr;
    u32 timeout_ms;
    u32 internal_pad[4];
};

struct __attribute__((packed)) CoreFaultRegs {
    u64 mmio_base;
    u32 pc;           /* +0x08: npu_base + 0x268c (live RV32 PC) */
    u32 entry_point;  /* +0x0c: npu_base + 0x2608 (boot vector) */
    u32 reg44;
    u32 raw_status;
    u32 reg60;
};

struct RawAllocMeta {
    volatile u32 magic_lo;
    volatile u32 magic_hi;
    u64 raw_ptr;
    u64 alloc_span;
    u32 pool_kind;
    u32 bank_id;
};

struct __attribute__((packed)) MemBankInfo20 {
    u32 id;
    u64 total;
    u64 used;
};

struct RawJobSlot {
    u32 in_use;
    u32 job_id;
    u32 task_count;
    u32 default_timeout_ms;
    u64 submit_rdtime;
    struct RknpuSubmit sub;
    u32 pad_align;
    struct RknpuTask tasks[4];
};

struct RawNpuState {
    volatile u32 magic_lo;
    volatile u32 magic_hi;
    void *rt_dev;
    void *npu_dev;
    u32 next_job_id;
    u32 total_submits;
    u32 total_resets;
    u32 reserved;
    struct RawJobSlot jobs[32];
};

__attribute__((section(".text.entry")))
long node2_raw_dispatch(u8 *req, u32 opcode) {
    void *(*msg_alloc)(u64) = (void *(*)(u64))0x4800b2390ULL;
    void (*msg_free)(void *) = (void (*)(void *))0x4800b23f0ULL;
    int (*msg_send)(void *, int) = (int (*)(void *, int))0x4800a97a0ULL;
    void (*dcache_fn)(int, u64, u64) = (void (*)(int, u64, u64))0x48008a300ULL;
    u64 (*ext_alloc)(u32, u64) = (u64 (*)(u32, u64))0x480093480ULL;
    void (*ext_free)(u64) = (void (*)(u64))0x480093500ULL;
    u64 (*cbuf_al)(u64) = (u64 (*)(u64))0x480093280ULL;
    void (*cbuf_fr)(u64) = (void (*)(u64))0x480093290ULL;
    int (*get_mem)(void *, void *) = (int (*)(void *, void *))0x48008bd60ULL;
    int (*tasks_sub)(void *, struct RknpuSubmit *) = (int (*)(void *, struct RknpuSubmit *))0x48008c6b0ULL;
    int (*tasks_wait)(void *, struct RknpuSubmit *) = (int (*)(void *, struct RknpuSubmit *))0x48008c920ULL;
    void (*mdelay_fn)(i32) = (void (*)(i32))0x4800a47b0ULL;
    int (*read_fault)(u32, struct CoreFaultRegs *) = (int (*)(u32, struct CoreFaultRegs *))0x480094ae0ULL;
    int (*core_rst)(void *, u32, int) = (int (*)(void *, u32, int))0x48008b460ULL;
    int (*dev_ctrl)(void *, int, void *) = (int (*)(void *, int, void *))0x480095530ULL;

    u64 rep_alloc_sz = 0x180ULL;
    if (opcode == 0x7107U) {
        u32 sm = *(u32 *)(req + 0x80);
        u32 rlen = *(u32 *)(req + 0x84);
        if (sm == 1U && rlen <= 4096U) {
            rep_alloc_sz = (0x98ULL + (u64)rlen + 63ULL) & ~63ULL;
        } else if (sm == 4U && rlen <= 64U) {
            rep_alloc_sz = (0x98ULL + (u64)rlen * 16ULL + 63ULL) & ~63ULL;
        }
        if (rep_alloc_sz < 0x100ULL) rep_alloc_sz = 0x100ULL;
    }

    struct RawNpuState **pp = (struct RawNpuState **)0x48009b688ULL;
    struct RawNpuState *st = *pp;
    if (!st) {
        void *(*malloc_al)(u64, u64) = (void *(*)(u64, u64))0x4800a1a60ULL;
        st = (struct RawNpuState *)malloc_al((u64)sizeof(struct RawNpuState), 64ULL);
        if (st) {
            raw_zero(st, (u64)sizeof(struct RawNpuState));
            st->magic_lo = 0x54415445U;
            st->magic_hi = 0x52415753U;
            st->next_job_id = 1U;
            *pp = st;
        }
    }

    // Measure cbuf_tot & cbuf_avl BEFORE msg_alloc(rep) so 0x7100 reports pure user CBUF usage (0 B at idle)!
    u64 pre_cbuf_tot = *(volatile u64 *)(0x48011b8a0ULL + 0x30ULL);
    u64 pre_cbuf_avl = *(volatile u64 *)(0x48011b8a0ULL + 0x38ULL);

    u8 *rep = (u8 *)msg_alloc(rep_alloc_sz);
    if (!rep) return -12;
    raw_zero(rep, rep_alloc_sz);
    raw_copy(rep, req, 0x80ULL);
    rep[0x28] = 0;

    u8 *in_p = req + 0x80;
    u8 *out_p = rep + 0x80;
    u64 out_pay_len = (opcode >= 0x7103U && opcode <= 0x7106U) ? 160ULL : ((opcode == 0x7101U) ? 32ULL : 8ULL);
    if (st && !st->npu_dev) {
        void *(*dev_find)(const char *) = (void *(*)(const char *))0x480095710ULL;
        int (*dev_open)(void *, u16) = (int (*)(void *, u16))0x480095850ULL;
        void *rdev = dev_find((const char *)0x4800ece38ULL);
        if (rdev) {
            dev_open(rdev, 3U);
            dev_ctrl(rdev, 9, (void *)0);
            st->rt_dev = rdev;
            st->npu_dev = *(void **)((u8 *)rdev + 0x80);
        }
    }
    if (!st || !st->npu_dev) {
        *(i32 *)(out_p + 0) = -19;
        goto send_out;
    }
    if ((opcode == 0x7103U || opcode == 0x7106U) && *((volatile u8 *)st->npu_dev + 440ULL) == 0U) {
        int pwr_rc = dev_ctrl(st->rt_dev, 9, (void *)0);
        if (pwr_rc != 0) {
            *(i32 *)(out_p + 0) = -5;
            goto send_out;
        }
    }

    struct RawJobSlot *job_slot = (struct RawJobSlot *)0;
    u32 wait_tmo_ms = 0U;
    i32 job_status = 0;
    u32 reset_mask = 0U;
    struct CoreFaultRegs snaps[4];
    u32 has_faults = 0U;

    if (opcode == 0x7100U) {
        out_pay_len = 208ULL;
        *(u32 *)(out_p + 0x04) = 0x00010000U;
        *(u32 *)(out_p + 0x08) = 0x52415732U;
        *(u32 *)(out_p + 0x0c) = 4U;
        *(u64 *)(out_p + 0x10) = rdtime_u64();
        *(volatile u32 *)(out_p + 0x18) = 0x40000000U;
        *(volatile u32 *)(out_p + 0x1c) = 0x10U;
        u64 cbuf_tot = pre_cbuf_tot;
        u64 cbuf_avl = pre_cbuf_avl;
        *(u64 *)(out_p + 0x20) = cbuf_tot;
        *(u64 *)(out_p + 0x28) = (cbuf_tot >= cbuf_avl) ? (cbuf_tot - cbuf_avl) : 0ULL;
        struct MemBankInfo20 banks[8];
        raw_zero(banks, (u64)sizeof(banks));
        get_mem(st->npu_dev, banks);
        for (u32 b = 0; b < 8U; b++) {
            *(u64 *)(out_p + 0x30ULL + (u64)b * 16ULL) = banks[b].total;
            *(u64 *)(out_p + 0x38ULL + (u64)b * 16ULL) = banks[b].used;
        }
        u32 act = 0U;
        for (u32 j = 0; j < 32U; j++) if (st->jobs[j].in_use) act++;
        *(u32 *)(out_p + 0xb0) = act;
        *(u32 *)(out_p + 0xb4) = st->total_submits;
        *(u32 *)(out_p + 0xb8) = st->total_resets;
        *(u32 *)(out_p + 0xbc) = 0x00020001U;
    } else if (opcode == 0x7101U) {
        out_pay_len = 32ULL;
        u32 pool_kind = *(u32 *)(in_p + 0x00);
        u32 bank_id = *(u32 *)(in_p + 0x04);
        u64 size = *(u64 *)(in_p + 0x08);
        u32 align = *(u32 *)(in_p + 0x10);
        u32 flags = *(u32 *)(in_p + 0x14);
        if (align < 64U) align = 64U;
        if (size == 0ULL || (align & (align - 1U)) != 0U || align > 0x100000U || (pool_kind == 0U && bank_id > 7U) || pool_kind > 1U) {
            *(i32 *)(out_p + 0x00) = -22;
        } else {
            u64 aligned_sz = (size + 63ULL) & ~63ULL;
            u64 span = aligned_sz + (u64)align + 192ULL;
            u64 raw_p = (pool_kind == 0U) ? ext_alloc(bank_id, span) : cbuf_al(span);
            if (!raw_p) {
                *(i32 *)(out_p + 0x00) = -12;
            } else {
                u64 ep = (raw_p + 96ULL + ((u64)align - 1ULL)) & ~((u64)align - 1ULL);
                struct RawAllocMeta *m = (struct RawAllocMeta *)(ep - 32ULL);
                m->magic_lo = 0x4c4c4f43U;
                m->magic_hi = 0x52415741U;
                m->raw_ptr = raw_p;
                m->alloc_span = aligned_sz;
                m->pool_kind = pool_kind;
                m->bank_id = bank_id;
                if (flags & 1U) {
                    raw_zero((void *)ep, aligned_sz);
                }
                dcache_fn(3, ep, aligned_sz);
                *(u32 *)(out_p + 0x04) = (pool_kind == 1U) ? (u32)(ep & 0x7FFFFFFFULL) : (u32)(ep & 0x3FFFFFFFULL);
                *(u64 *)(out_p + 0x08) = ep;
                *(u64 *)(out_p + 0x10) = size;
                if (pool_kind == 1U) {
                    *(u64 *)(out_p + 0x18) = *(volatile u64 *)(0x48011b8a0ULL + 0x38ULL);
                } else {
                    struct MemBankInfo20 banks[8];
                    raw_zero(banks, (u64)sizeof(banks));
                    get_mem(st->npu_dev, banks);
                    *(u64 *)(out_p + 0x18) = (banks[bank_id].total >= banks[bank_id].used) ? (banks[bank_id].total - banks[bank_id].used) : 0ULL;
                }
            }
        }
    } else if (opcode == 0x7102U) {
        u64 ep = *(u64 *)(in_p + 0x00);
        if (ep < 0x100000ULL || (ep & 63ULL) != 0ULL) {
            *(i32 *)(out_p + 0x00) = -22;
        } else {
            struct RawAllocMeta *m = (struct RawAllocMeta *)(ep - 32ULL);
            if (m->magic_lo != 0x4c4c4f43U || m->magic_hi != 0x52415741U) {
                *(i32 *)(out_p + 0x00) = -22;
            } else {
                u64 raw_p = m->raw_ptr;
                u64 asz = m->alloc_span;
                u32 pk = m->pool_kind;
                m->magic_lo = 0U;
                m->magic_hi = 0U;
                if (asz > 0ULL) dcache_fn(3, ep, asz);
                if (pk == 0U) ext_free(raw_p);
                else cbuf_fr(raw_p);
            }
        }
    } else if (opcode == 0x7103U) {
        out_pay_len = 160ULL;
        u32 n_tasks = *(u32 *)(in_p + 0x00);
        u32 flags = *(u32 *)(in_p + 0x04);
        u32 tmo_ms = *(u32 *)(in_p + 0x08);
        if (tmo_ms == 0U) tmo_ms = 2000U;
        if (n_tasks == 0U || n_tasks > 4U) {
            *(i32 *)(out_p + 0x00) = -22;
        } else {
            u32 jid = 0U;
            for (u32 step = 0; step < 32U; step++) {
                u32 cand_id = st->next_job_id + step;
                if (cand_id == 0U) cand_id = 1U;
                struct RawJobSlot *cand = &st->jobs[(cand_id - 1U) & 31U];
                u32 free_ok = !cand->in_use;
                if (!free_ok) {
                    free_ok = 1U;
                    for (u32 k = 0; k < cand->task_count; k++) {
                        if (cand->tasks[k].state < 3U) { free_ok = 0U; break; }
                    }
                }
                if (free_ok) {
                    job_slot = cand;
                    jid = cand_id;
                    st->next_job_id = (cand_id + 1U) ? (cand_id + 1U) : 1U;
                    break;
                }
            }
            if (!job_slot) {
                *(i32 *)(out_p + 0x00) = -16;
            } else {
                raw_zero(job_slot, (u64)sizeof(struct RawJobSlot));
                job_slot->in_use = 1U;
                job_slot->job_id = jid;
                job_slot->task_count = n_tasks;
                job_slot->default_timeout_ms = tmo_ms;
                for (u32 i = 0; i < n_tasks; i++) {
                    const u8 *td = in_p + 0x10ULL + (u64)i * 24ULL;
                    i32 cid = *(const i32 *)(td + 0x00);
                    u32 eoff = *(const u32 *)(td + 0x04);
                    u64 bin_p = *(const u64 *)(td + 0x08);
                    u64 arg_p = *(const u64 *)(td + 0x10);
                    dcache_fn(2, bin_p & ~63ULL, 64ULL);
                    *(volatile u32 *)(bin_p + 0x08ULL) = (eoff != 0U) ? eoff : 0x100U;
                    *(volatile u32 *)(bin_p + 0x0cULL) = (u32)cid;
                    *(volatile u32 *)(bin_p + 0x10ULL) = ((arg_p >> 32) == 0x10ULL) ? (u32)(arg_p & 0x7FFFFFFFULL) : (u32)(arg_p & 0x3FFFFFFFULL);
                    *(volatile u32 *)(bin_p + 0x14ULL) = (u32)arg_p;
                    *(volatile u32 *)(bin_p + 0x18ULL) = (u32)(arg_p >> 32);
                    dcache_fn(3, bin_p & ~63ULL, 64ULL);
                    job_slot->tasks[i].id = i;
                    job_slot->tasks[i].core_id = cid;
                    job_slot->tasks[i].bin_addr = bin_p;
                }
                job_slot->sub.task_number = n_tasks;
                job_slot->sub.task_obj_addr = (u64)&job_slot->tasks[0];
                job_slot->sub.timeout_ms = tmo_ms;
                job_slot->submit_rdtime = rdtime_u64();
                st->total_submits++;
                int sub_rc = tasks_sub(st->npu_dev, &job_slot->sub);
                if (sub_rc != 0) {
                    job_slot->in_use = 0U;
                    *(i32 *)(out_p + 0x00) = (sub_rc < 0) ? sub_rc : -5;
                } else if (flags & 1U) {
                    wait_tmo_ms = tmo_ms;
                    goto do_wait_job;
                } else {
                    job_status = 1;
                    goto do_fill_job;
                }
            }
        }
    } else if (opcode == 0x7104U || opcode == 0x7105U) {
        out_pay_len = 160ULL;
        u32 jid = *(u32 *)(in_p + 0x00);
        job_slot = (jid > 0U) ? &st->jobs[(jid - 1U) & 31U] : (struct RawJobSlot *)0;
        if (!job_slot || !job_slot->in_use || job_slot->job_id != jid) {
            *(i32 *)(out_p + 0x00) = -2;
        } else if (opcode == 0x7104U) {
            u32 all_done = 1U;
            for (u32 i = 0; i < job_slot->task_count; i++) {
                if (job_slot->tasks[i].state != 3U) { all_done = 0U; break; }
            }
            if (all_done) {
                job_slot->sub.timeout_ms = 50U;
                tasks_wait(st->npu_dev, &job_slot->sub);
                job_status = 0;
                job_slot->in_use = 0U;
            } else {
                job_status = 1;
            }
            goto do_fill_job;
        } else {
            wait_tmo_ms = *(u32 *)(in_p + 0x04);
            if (wait_tmo_ms == 0U) wait_tmo_ms = job_slot->default_timeout_ms ? job_slot->default_timeout_ms : 2000U;
            goto do_wait_job;
        }
    } else if (opcode == 0x7106U) {
        out_pay_len = 160ULL;
        u32 cmask = *(u32 *)(in_p + 0x00) & 0xFU;
        *(u64 *)(out_p + 0x10) = rdtime_u64();
        u32 idx = 0U;
        for (u32 c = 0; c < 4U; c++) {
            if (cmask & (1U << c)) {
                struct CoreFaultRegs fr;
                raw_zero(&fr, (u64)sizeof(fr));
                read_fault(c, &fr);
                core_rst(st->npu_dev, c, 0);
                st->total_resets++;
                u8 *tp = out_p + 0x20ULL + (u64)idx * 32ULL;
                *(i32 *)(tp + 0x00) = (i32)c;
                *(u32 *)(tp + 0x04) = 4U;
                *(u32 *)(tp + 0x08) = fr.entry_point;
                *(u32 *)(tp + 0x0c) = fr.pc;
                *(u32 *)(tp + 0x10) = fr.reg44;
                *(u32 *)(tp + 0x14) = fr.raw_status;
                *(u32 *)(tp + 0x18) = fr.reg60;
                *(u32 *)(tp + 0x1c) = 1U;
                idx++;
            }
        }
        *(u32 *)(out_p + 0x08) = idx;
        *(u64 *)(out_p + 0x18) = rdtime_u64();
    } else if (opcode == 0x7107U) {
        u32 sub_mode = *(u32 *)(in_p + 0x00);
        u32 len = *(u32 *)(in_p + 0x04);
        u64 addr = *(u64 *)(in_p + 0x08);
        u64 flg = *(u64 *)(in_p + 0x10);
        out_pay_len = 24ULL;
        *(u32 *)(out_p + 0x04) = len;
        *(u64 *)(out_p + 0x08) = rdtime_u64();
        *(u64 *)(out_p + 0x10) = addr;
        if (sub_mode == 0U && len <= 4096U && addr >= 0x100000ULL) {
            raw_copy((void *)addr, in_p + 0x18, (u64)len);
            dcache_fn(3, addr & ~63ULL, ((u64)len + (addr & 63ULL) + 63ULL) & ~63ULL);
        } else if (sub_mode == 1U && len <= 4096U && addr >= 0x100000ULL) {
            dcache_fn(2, addr & ~63ULL, ((u64)len + (addr & 63ULL) + 63ULL) & ~63ULL);
            raw_copy(out_p + 0x18, (const void *)addr, (u64)len);
            out_pay_len = 24ULL + (u64)len;
        } else if (sub_mode == 2U && addr >= 0x100000ULL) {
            int dmode = (int)(flg & 3ULL);
            dcache_fn(dmode ? dmode : 3, addr & ~63ULL, ((u64)len + (addr & 63ULL) + 63ULL) & ~63ULL);
        } else if (sub_mode == 4U && len <= 64U) {
            for (u32 i = 0; i < len; i++) {
                const u8 *ent = in_p + 0x18ULL + (u64)i * 16ULL;
                u8 *oent = out_p + 0x18ULL + (u64)i * 16ULL;
                u32 op = *(const u32 *)(ent + 0);
                u32 val = *(const u32 *)(ent + 4);
                u64 ma = *(const u64 *)(ent + 8);
                if (ma < 0x0100000000ULL || (ma & 3ULL) != 0ULL) {
                    *(i32 *)(out_p + 0x00) = -22;
                    out_pay_len = 8ULL;
                    goto send_out;
                }
                if (op == 1U) {
                    *(volatile u32 *)ma = val;
                    __asm__ volatile("fence iorw, iorw" ::: "memory");
                } else {
                    __asm__ volatile("fence iorw, iorw" ::: "memory");
                    val = *(volatile u32 *)ma;
                }
                *(u32 *)(oent + 0) = op;
                *(u32 *)(oent + 4) = val;
                *(u64 *)(oent + 8) = ma;
            }
            out_pay_len = 24ULL + (u64)len * 16ULL;
        } else {
            *(i32 *)(out_p + 0x00) = -22;
        }
    } else {
        *(i32 *)(out_p + 0x00) = -38;
    }
    goto send_out;

do_wait_job:
    {
        u32 n = job_slot->task_count;
        u64 deadline = rdtime_u64() + (u64)wait_tmo_ms * 24000ULL;
        void *ev = *(void **)((u8 *)st->npu_dev + 0x1b0ULL);
        int (*event_recv)(void *, u32, u32, i32, u32 *) =
            (int (*)(void *, u32, u32, i32, u32 *))0x48009d650ULL;
        i32 wait_err = 0;

        while (1) {
            u32 all_done = 1U;
            u32 pending_mask = 0U;
            for (u32 i = 0; i < n; i++) {
                if (job_slot->tasks[i].state != 3U) {
                    all_done = 0U;
                    pending_mask |= (1U << (u32)job_slot->tasks[i].core_id);
                }
            }
            if (all_done) {
                job_slot->sub.timeout_ms = 50U;
                int tw_rc = tasks_wait(st->npu_dev, &job_slot->sub);
                job_status = (tw_rc == 0) ? 0 : -5;
                job_slot->in_use = 0U;
                goto do_fill_job;
            }
            u64 now = rdtime_u64();
            if (now >= deadline) break;
            u64 remaining = deadline - now;
            if (!ev) {
                /* Degenerate missing completion event: tick-granular sleep, never full busy spin. */
                if (remaining >= 480000ULL) {
                    mdelay_fn(1);
                    continue;
                }
            } else {
                u64 ticks = remaining / 480000ULL; /* 24 MHz rdtime, 50 Hz RTOS tick = 20 ms */
                if (ticks > 0ULL) {
                    if (ticks > 0x7fffffffULL) ticks = 0x7fffffffULL;
                    u32 recved = 0U;
                    int er = event_recv(ev, pending_mask, 6U, (i32)ticks, &recved);
                    __asm__ volatile("fence rw, rw" ::: "memory");
                    if (er != 0 && er != -116) {
                        wait_err = -5;
                        break;
                    }
                    continue;
                }
            }
            /* Less than one RTOS tick remains: bounded rdtime spin avoids a full extra tick. */
            while (rdtime_u64() < deadline) {
                u32 done_tail = 1U;
                for (u32 i = 0; i < n; i++) {
                    if (job_slot->tasks[i].state != 3U) { done_tail = 0U; break; }
                }
                if (done_tail) break;
            }
        }
        u32 final_done = 1U;
        for (u32 i = 0; i < n; i++) {
            if (job_slot->tasks[i].state != 3U) { final_done = 0U; break; }
        }
        if (final_done) {
            job_slot->sub.timeout_ms = 50U;
            int tw_rc = tasks_wait(st->npu_dev, &job_slot->sub);
            job_status = (tw_rc == 0) ? 0 : -5;
            job_slot->in_use = 0U;
            goto do_fill_job;
        }
        raw_zero(snaps, (u64)sizeof(snaps));
        has_faults = 1U;
        for (u32 i = 0; i < n; i++) {
            if (job_slot->tasks[i].state != 3U) {
                i32 cid = job_slot->tasks[i].core_id;
                if (cid >= 0 && cid < 8) read_fault((u32)cid, &snaps[i]);
                reset_mask |= (1U << i);
                st->total_resets++;
            }
        }
        job_slot->sub.timeout_ms = 1U;
        int tw_rc = tasks_wait(st->npu_dev, &job_slot->sub);
        if (wait_err != 0) {
            job_status = wait_err;
        } else {
            job_status = (tw_rc == 2 || tw_rc == 0) ? -110 : -5;
        }
        job_slot->in_use = 0U;
    }

do_fill_job:
    *(i32 *)(out_p + 0x00) = job_status;
    *(u32 *)(out_p + 0x04) = job_slot->job_id;
    *(u32 *)(out_p + 0x08) = job_slot->task_count;
    {
        u32 done_mask = 0U;
        for (u32 i = 0; i < job_slot->task_count && i < 4U; i++) {
            u8 *tp = out_p + 0x20ULL + (u64)i * 32ULL;
            u32 ts = job_slot->tasks[i].state;
            if (ts == 3U) done_mask |= (1U << i);
            *(i32 *)(tp + 0x00) = job_slot->tasks[i].core_id;
            *(u32 *)(tp + 0x04) = ts;
            if (has_faults) {
                *(u32 *)(tp + 0x08) = snaps[i].entry_point;
                *(u32 *)(tp + 0x0c) = snaps[i].pc;
                *(u32 *)(tp + 0x10) = snaps[i].reg44;
                *(u32 *)(tp + 0x14) = snaps[i].raw_status;
                *(u32 *)(tp + 0x18) = snaps[i].reg60;
            }
            *(u32 *)(tp + 0x1c) = (reset_mask >> i) & 1U;
        }
        *(u32 *)(out_p + 0x0c) = done_mask;
        *(u64 *)(out_p + 0x10) = job_slot->submit_rdtime;
        *(u64 *)(out_p + 0x18) = rdtime_u64();
    }

send_out:
    {
        u64 wire_len = ((0x80ULL + out_pay_len + 63ULL) & ~63ULL);
        if (wire_len < 0x100ULL) wire_len = 0x100ULL;
        *(u64 *)(rep + 0x20) = wire_len;
        int send_rc = msg_send(rep, 0);
        if (send_rc == 0) {
            u64 t_rel_end = rdtime_u64() + 2400000ULL; // 100 ms max @ 24 MHz (typical < 150 us!)
            while (rdtime_u64() < t_rel_end) {
                dcache_fn(2, (u64)rep, 128ULL);
                if (*(volatile u8 *)(rep + 0x28ULL) != 0U) break;
            }
        }
        msg_free(rep);
        return send_rc;
    }
}
"""


def _find_llvm_tool(base_name: str) -> str:
    for cand in (f"{base_name}-16", base_name, f"{base_name}-17", f"{base_name}-18"):
        p = shutil.which(cand)
        if p:
            return p
    raise RuntimeError(f"Required LLVM RISC-V tool {base_name!r} not found in PATH")


def compile_rv64_c_blob(c_source: str, label: str) -> bytes:
    """Compile freestanding zero-relocation RV64IMC `.text.entry` blob via Clang."""
    clang = _find_llvm_tool("clang")
    objcopy = _find_llvm_tool("llvm-objcopy")
    objdump = _find_llvm_tool("llvm-objdump")
    with tempfile.TemporaryDirectory(prefix=f"rk1828_raw_{label}_") as td:
        c_path = Path(td) / f"{label}.c"
        o_path = Path(td) / f"{label}.o"
        b_path = Path(td) / f"{label}.bin"
        c_path.write_text(c_source, encoding="utf-8")
        subprocess.check_call(
            [
                clang,
                "--target=riscv64-unknown-elf",
                "-march=rv64imac",
                "-mabi=lp64",
                "-mno-relax",
                "-Oz",
                "-ffreestanding",
                "-fno-builtin",
                "-fno-PIC",
                "-fno-jump-tables",
                "-fno-stack-protector",
                "-fno-asynchronous-unwind-tables",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                str(c_path),
                "-o",
                str(o_path),
            ]
        )
        reloc_txt = subprocess.check_output([objdump, "-r", str(o_path)], text=True)
        # Ensure zero external or unresolved relocations exist in `.text.entry`
        in_entry = False
        bad_relocs: list[str] = []
        for ln in reloc_txt.splitlines():
            if ln.startswith("RELOCATION RECORDS FOR ["):
                in_entry = ".text.entry" in ln
                continue
            if in_entry and "R_RISCV" in ln:
                bad_relocs.append(ln.strip())
        if bad_relocs:
            raise RuntimeError(f"Unexpected relocations in {label} .text.entry: {bad_relocs}")

        subprocess.check_call(
            [objcopy, "-O", "binary", "-j", ".text.entry", str(o_path), str(b_path)]
        )
        blob = b_path.read_bytes()
        if not blob:
            raise RuntimeError(f"Empty .text.entry compiled for {label}")
        return blob


_CACHED_BLOBS: tuple[bytes, bytes] | None = None


def get_compiled_blobs() -> tuple[bytes, bytes]:
    global _CACHED_BLOBS
    if _CACHED_BLOBS is None:
        subsoc_c = compile_rv64_c_blob(SUBSOC_C_SRC, "subsoc_raw")
        node2_c = compile_rv64_c_blob(NODE2_C_SRC, "node2_raw")
        _CACHED_BLOBS = (subsoc_c, node2_c)
    return _CACHED_BLOBS


def verify_resc_digests(resc: bytes) -> bool:
    """Verify `RESC` magic, `sz_field`, header payload SHA256 (`+0x64`), and trailer SHA256."""
    if len(resc) < 0x820 or resc[:4] != b"RESC":
        return False
    sz = struct.unpack_from("<I", resc, 0x54)[0]
    if 0x800 + sz + 32 != len(resc):
        return False
    d_body = hashlib.sha256(resc[0x800 : 0x800 + sz]).digest()
    if resc[0x64:0x84] != d_body:
        return False
    d_all = hashlib.sha256(resc[0 : 0x800 + sz]).digest()
    return resc[0x800 + sz : 0x820 + sz] == d_all


def recompute_resc_digests(resc_buf: bytearray) -> bytes:
    if len(resc_buf) < 0x820 or resc_buf[:4] != b"RESC":
        raise ValueError("invalid RESC partition header")
    sz = struct.unpack_from("<I", resc_buf, 0x54)[0]
    if 0x800 + sz + 32 != len(resc_buf):
        raise ValueError(f"RESC size mismatch: sz=0x{sz:x}, len=0x{len(resc_buf):x}")
    resc_buf[0x64:0x84] = hashlib.sha256(bytes(resc_buf[0x800 : 0x800 + sz])).digest()
    resc_buf[0x800 + sz : 0x820 + sz] = hashlib.sha256(bytes(resc_buf[0 : 0x800 + sz])).digest()
    out = bytes(resc_buf)
    assert verify_resc_digests(out)
    return out


def patch_subsoc_resc(resc: bytes, subsoc_c_blob: bytes) -> tuple[bytes, dict]:
    if not verify_resc_digests(resc):
        raise ValueError("stock subsoc_os RESC failed SHA256 verification before patching")
    buf = bytearray(resc)
    body_off = 0x800

    # Verify original stock bytes at all 3 hook sites before patching
    off_fsm = body_off + (SUBSOC_FS_MOUNT_VA - SUBSOC_BASE)
    off_rep = body_off + (SUBSOC_REPLY_HOOK_VA - SUBSOC_BASE)
    off_req = body_off + (SUBSOC_REQ_HOOK_VA - SUBSOC_BASE)
    if struct.unpack_from("<I", buf, off_rep)[0] != 0x0104B903:  # ld s2, 16(s1)
        raise ValueError(f"unexpected instruction at subsoc 0x54016e2f8: {buf[off_rep:off_rep+4].hex()}")
    if struct.unpack_from("<I", buf, off_req)[0] != 0xA40746E3:  # bltz a4, -0x5b4
        raise ValueError(f"unexpected instruction at subsoc 0x5401ca250: {buf[off_req:off_req+4].hex()}")

    max_c_bytes = SUBSOC_MQ_VA - SUBSOC_C_ENTRY_VA
    if len(subsoc_c_blob) > max_c_bytes:
        raise ValueError(f"subsoc_c_blob ({len(subsoc_c_blob)} B) exceeds cave ({max_c_bytes} B)")

    rep_tramp, req_tramp = build_subsoc_trampolines()

    # 1. Patch fs_mount_oneshot (0x54010bd40): c.li a0, 0; c.jr ra
    buf[off_fsm : off_fsm + 4] = bytes.fromhex("01458280")

    # 2. Populate pwm cave [0x540143660, 0x5401446f0)
    cave_off = body_off + (SUBSOC_CAVE_START - SUBSOC_BASE)
    cave_len = SUBSOC_CAVE_END - SUBSOC_CAVE_START
    buf[cave_off : cave_off + cave_len] = b"\x00" * cave_len
    # Safe CLI stub at 0x540143660: c.li a0, 0; c.jr ra; nop
    buf[cave_off : cave_off + 8] = bytes.fromhex("0145828013000000")
    buf[body_off + (SUBSOC_REPLY_TRAMP_VA - SUBSOC_BASE) : body_off + (SUBSOC_REPLY_TRAMP_VA - SUBSOC_BASE) + len(rep_tramp)] = rep_tramp
    buf[body_off + (SUBSOC_REQ_TRAMP_VA - SUBSOC_BASE) : body_off + (SUBSOC_REQ_TRAMP_VA - SUBSOC_BASE) + len(req_tramp)] = req_tramp
    buf[body_off + (SUBSOC_C_ENTRY_VA - SUBSOC_BASE) : body_off + (SUBSOC_C_ENTRY_VA - SUBSOC_BASE) + len(subsoc_c_blob)] = subsoc_c_blob

    # 3. Install 4-byte J hooks at 0x54016e2f8 and 0x5401ca250
    struct.pack_into("<I", buf, off_rep, enc_j(SUBSOC_REPLY_HOOK_VA, SUBSOC_REPLY_TRAMP_VA))
    struct.pack_into("<I", buf, off_req, enc_j(SUBSOC_REQ_HOOK_VA, SUBSOC_REQ_TRAMP_VA))

    patched = recompute_resc_digests(buf)
    info = {
        "cave_capacity_bytes": max_c_bytes,
        "c_blob_bytes": len(subsoc_c_blob),
        "reply_tramp_bytes": len(rep_tramp),
        "req_tramp_bytes": len(req_tramp),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
    }
    return patched, info


def patch_node2_resc(resc: bytes, node2_c_blob: bytes) -> tuple[bytes, dict]:
    if not verify_resc_digests(resc):
        raise ValueError("stock node2_os RESC failed SHA256 verification before patching")
    buf = bytearray(resc)
    body_off = 0x800

    off_hook = body_off + (NODE2_RPC_HOOK_VA - NODE2_BASE)
    if struct.unpack_from("<I", buf, off_hook)[0] != 0x0890B0EF:  # jal ra, 0x4800b22e0
        raise ValueError(f"unexpected instruction at node2 0x4800a6a58: {buf[off_hook:off_hook+4].hex()}")
    for slot_va, exp_fn in NODE2_FSYM_SLOTS:
        off_fsym = body_off + (slot_va - NODE2_BASE)
        got_fn = struct.unpack_from("<Q", buf, off_fsym)[0]
        if got_fn != exp_fn:
            raise ValueError(f"unexpected FSymTab ptr at node2 {slot_va:#x}: {got_fn:#x} != {exp_fn:#x}")

    max_c_bytes = NODE2_STATE_PTR_VA - NODE2_C_ENTRY_VA
    if len(node2_c_blob) > max_c_bytes:
        raise ValueError(f"node2_c_blob ({len(node2_c_blob)} B) exceeds cave ({max_c_bytes} B)")

    tramp = build_node2_trampoline()

    # 1. Populate shell CLI cave [0x48009a4f0, 0x48009b690) & redirect 6 FSymTab CLI entries
    cave_off = body_off + (NODE2_CAVE_START - NODE2_BASE)
    cave_len = NODE2_CAVE_END - NODE2_CAVE_START
    buf[cave_off : cave_off + cave_len] = b"\x00" * cave_len
    buf[cave_off : cave_off + 8] = bytes.fromhex("0145828013000000")
    for slot_va, _ in NODE2_FSYM_SLOTS:
        struct.pack_into("<Q", buf, body_off + (slot_va - NODE2_BASE), NODE2_CAVE_START)

    buf[body_off + (NODE2_TRAMP_VA - NODE2_BASE) : body_off + (NODE2_TRAMP_VA - NODE2_BASE) + len(tramp)] = tramp
    buf[body_off + (NODE2_C_ENTRY_VA - NODE2_BASE) : body_off + (NODE2_C_ENTRY_VA - NODE2_BASE) + len(node2_c_blob)] = node2_c_blob

    # 2. Install 4-byte J hook at 0x4800a6a58
    struct.pack_into("<I", buf, off_hook, enc_j(NODE2_RPC_HOOK_VA, NODE2_TRAMP_VA))

    patched = recompute_resc_digests(buf)
    info = {
        "cave_capacity_bytes": max_c_bytes,
        "c_blob_bytes": len(node2_c_blob),
        "tramp_bytes": len(tramp),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
    }
    return patched, info


def patch_rkfw_bytes(
    fw_bytes: bytes,
    *,
    expected_stock_sha256: str | None = EXPECTED_STOCK_FW_SHA256,
) -> tuple[bytes, dict]:
    """Patch `RKFW` image strictly in memory without changing total image size or offsets."""
    stock_sha = hashlib.sha256(fw_bytes).hexdigest()
    if expected_stock_sha256 is not None and stock_sha != expected_stock_sha256.lower():
        raise ValueError(
            f"stock firmware SHA256 mismatch: got {stock_sha}, expected {expected_stock_sha256.lower()}"
        )
    if len(fw_bytes) < 0x6A or fw_bytes[:4] != b"RKFW":
        raise ValueError("invalid RKFW magic")

    rkaf_off, rkaf_sz = struct.unpack_from("<II", fw_bytes, 0x21)
    if rkaf_off + rkaf_sz > len(fw_bytes) or fw_bytes[rkaf_off : rkaf_off + 4] != b"RKAF":
        raise ValueError("invalid RKAF section in RKFW image")

    subsoc_c, node2_c = get_compiled_blobs()
    out = bytearray(fw_bytes)
    item_cnt = struct.unpack_from("<I", out, rkaf_off + 0x88)[0]

    patched_items: dict[str, dict] = {}
    for idx in range(item_cnt):
        base = rkaf_off + 0x8C + idx * 112
        iname = bytes(out[base : base + 32]).split(b"\x00", 1)[0].decode("ascii", errors="replace")
        _, pkg_off, _, _, byte_sz = struct.unpack_from("<5I", out, base + 92)
        abs_off = rkaf_off + pkg_off
        if iname == "subsoc_os":
            p_resc, meta = patch_subsoc_resc(bytes(out[abs_off : abs_off + byte_sz]), subsoc_c)
            assert len(p_resc) == byte_sz
            out[abs_off : abs_off + byte_sz] = p_resc
            patched_items["subsoc_os"] = meta
        elif iname == "node2_os":
            p_resc, meta = patch_node2_resc(bytes(out[abs_off : abs_off + byte_sz]), node2_c)
            assert len(p_resc) == byte_sz
            out[abs_off : abs_off + byte_sz] = p_resc
            patched_items["node2_os"] = meta

    if "subsoc_os" not in patched_items or "node2_os" not in patched_items:
        raise ValueError(f"missing subsoc_os or node2_os in RKAF (found {list(patched_items)})")

    # Note: RKFW images carry a 32-bit MD5/checksum trailer in the last 32 bytes only for disk
    # upgrade tools; `rk1828_fw_loader.py` streams `RKAF` items directly into Stage-2 RAMBoot
    # LBA regions and never writes flash. Total byte length remains identical.
    patched_bytes = bytes(out)
    assert len(patched_bytes) == len(fw_bytes)
    summary = {
        "stock_fw_sha256": stock_sha,
        "patched_fw_sha256": hashlib.sha256(patched_bytes).hexdigest(),
        "total_size_bytes": len(patched_bytes),
        "subsoc_os": patched_items["subsoc_os"],
        "node2_os": patched_items["node2_os"],
    }
    return patched_bytes, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RK1828 in-memory RawNpuService firmware patcher")
    ap.add_argument("--firmware", type=Path, default=DEFAULT_STOCK_FW_PATH, help="Read-only stock RKFW image")
    ap.add_argument("--self-test", action="store_true", help="Compile, patch in RAM, and verify RESC SHA256 + disassembly")
    ap.add_argument("--out-json", type=Path, help="Optional JSON report path")
    args = ap.parse_args(argv)

    raw = args.firmware.read_bytes()
    patched, summary = patch_rkfw_bytes(raw)
    if args.self_test:
        # Re-verify stock file on disk is untouched
        disk_sha = hashlib.sha256(args.firmware.read_bytes()).hexdigest()
        assert disk_sha == EXPECTED_STOCK_FW_SHA256
        summary["disk_untouched_verified"] = True
        summary["patched_diff_bytes"] = sum(1 for a, b in zip(raw, patched) if a != b)

    txt = json.dumps(summary, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
