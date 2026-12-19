#!/usr/bin/env python3
"""Emit our own RV32 control program that submits one small conv model's full task config.

Input is `rk1828_trace_sub.py`'s trace: the vendor program's *dynamic* write list in
sub-container coordinates, with `src = {slot, addend}` provenance for every runtime-derived
value.  This tool turns that list into a **fully unrolled** program (the table-driven loop
variant hung on the hardware, see U-10) and emits it into the container.

What is deliberately preserved from the vendor program
------------------------------------------------------
* the exact write order and the exact values of every constant write;
* every runtime-derived value is recomputed at run time from `exec_params`
  (`const_addr`, `io_addr[0]`, `io_addr[1]`, per-core `internal_addr`, all `& 0x3FFFFFFF`),
  never hardcoded;
* the low-address DDMA handshake (`lw 0x04` -> `>>16` -> `sw 0x70`);
* the per-task `csrr 0x7D0` poll with the vendor's mask/compare pair (`0x80000300` /
  `0x80000000`) and the "raw value 0 means idle" early exit;
* the mailbox epilogue: `sw 0x1C = <ret code>`, `sw 0x20 = 0xCAFFE000`, **read `0x2C` once**,
  and only report completion (`PC+0x60 = 1`) when bit0 is set -- otherwise spin, exactly like
  the vendor program does.

What is deliberately *not* reproduced (and why)
-----------------------------------------------
* the prologue's `lw 0x2C; andi 4` branch that picks the stack pointer: this program uses no
  stack (no calls), so neither path is taken.  The read itself is kept so the device sees the
  same access sequence.
* the vendor's error path after a failed poll (`sw PC+0x00`, `sw PC+0x808 = 1`): it is only
  reachable when the status has the `0x300` fault bits set.  Ours spins instead -- a fault
  must be visible as "did not report completion", never as a silent success.

Opt-in completion contract (--post-submit-wait, off by default)
------------------------------------------------------------------
The default builds above keep the vendor's "raw value 0 means idle, stop polling" exit, which
cannot tell "completed" from "never started" (C-219/C-236/C-243).  --post-submit-wait emits
the contract that was accepted on device (C-240/C-241, assembly reference
results/2026-11-30-post-submit-device/normal.S) instead:

* poll0 (before any submission) still accepts a zero sample;
* poll1..N complete only on a non-zero, non-busy sample, so a zero sample after a submission
  enters a diagnostic guard instead of exiting;
* the three input control words -- idle budget (0 = unbounded), CPU delay before the first
  post-submit poll, snapshot threshold -- are read at run time from the LAST 12 BYTES of the
  padded input tensor: capacity-216 / -212 / -208, i.e. 9000 / 9004 / 9008 for the 9216-byte
  input this contract was recorded with.  --input-capacity moves the triple with a larger
  tensor and --input-logical makes the self-check refuse a placement that would read the
  budget out of the tensor data (that is what left K=64 waiting until ACK_FAIL);
* a bounded budget terminates the task only while every sample was zero, and that
  termination stops further submission and commits a diagnostic report (status 6);
* the verdict is a 52-word block written at io_addr1 + logical output bytes (geometry input
  --diag-out-bytes, because a trace carries no tensor sizes) plus 48 B of 0x7e00 poison.

Such a build reports completion unconditionally: PC+0x60 = 1 means "the block was delivered",
and the block's status word (4 completed / 6 idle diagnostic / 7 still waiting) is the verdict.

Self-check
----------
`--verify` emulates the *generated* program and diffs its device-write stream against the
vendor trace event by event.  A mismatch is a hard error: nothing is written to disk.
Repeated writes to the SAME address are replayed and compared in order, one event per event.

16-bit element "LUT" events (--lutext)
-------------------------------------
RK1828's SiLU runs a second LUT program whose table is written as 16-bit *elements*: the
vendor emits `vse16.v` bursts into one MMIO window (40 halfwords per burst, always the same
address) plus scalar halfword writes into the neighbouring register.  Two opt-in trace kinds
carry that write stream:

* `{"kind": "v16", "addr": A, "words": [h0, h1, ...]}` -- ONE `vse16.v` burst of N halfwords
  to A + 2k.  The halfwords are packed into the image payload and fetched with `vle16.v`,
  exactly like the vendor does (`vle16.v` -> `vse16.v`), so the burst costs two instructions,
  not N stores.
* `{"kind": "w16", "addr": A, "value": h}` -- ONE scalar halfword store (`sh`).

Both are refused (a hard error, never a silent truncation) without --lutext, when the address
is not 4-byte aligned, when it leaves the MMIO window, when a group exceeds VLMAX (128
halfwords for e16,m8) or when an element does not fit in 16 bits.  The default build emits no
byte of this machinery.

Usage:
  python3 rk1828_emit_minconv.py --trace results/.../trace-sub.json \
      --model results/.../model.rknn --out out.rknn --json build.json [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_command_scan as base    # noqa: E402
import rk1828_emulate as emu          # noqa: E402

MASK = 0x3FFFFFFF
POLL_MASK = 0x80000300
POLL_BUSY = 0x80000000
RET_CODE = 0
DONE_MAGIC = 0xCAFFE000
POLL_LIMIT = 200_000          # bounded polling: never spin forever in a diagnostic run
SCR_MARK = 0xA5A5A5A5
# scratch word offsets (base = R_SCR)
SC = {"stage": 0, "reason": 4, "polls": 8, "iters": 12, "raw_first": 16,
      "raw_gate": 20, "io0": 24, "io1": 28, "const": 32, "internal": 36,
      "ep78": 40, "ep80": 44, "dev04": 48, "csr_last": 52, "mark": 56, "zero": 60}
SC_NWORDS = 16
SC_POLL_RAW = 64          # 6 x u32: raw CSR at each poll's exit
SC_POLL_IT = 88           # 6 x u32: iterations used by each poll
SC_NWORDS_TOTAL = 28

# ---- post-submit wait contract (specs/rv32-e43-admission.md "完成等待合同") --------------
# The contract below was derived from the BYTES of the hand-written, device-accepted program
# results/2026-11-30-post-submit-device/normal.S (C-239/C-240/C-241), not from its prose:
# poll0 may exit on a zero sample (nothing has been submitted yet); every later poll runs
# after at least one submission, so a zero sample means "never observed to start", never
# "completed", and only "raw != 0 and not busy" completes the wait.
# The three control words are the LAST 12 bytes of the padded input tensor, so their offsets
# are a function of the input CAPACITY, never a constant: 9216 - 216 = 9000.  Reading them at
# a fixed 9000/9004/9008 only works while the input holds <= 9000 B of data -- with a larger
# input (K=64: 35840 B) the "idle budget" is read out of the middle of the tensor, the wait
# predicate then never terminates and the device reports ACK_FAIL.  --input-capacity moves
# the triple with the tensor; --input-logical proves it cannot overlap the data.
DEFAULT_INPUT_CAPACITY = 9216   # the input tensor the vendor traces of this model were taken with
PSW_CTL_TAIL = 216        # capacity - 216 = the idle budget word (9216 -> 9000)
PSW_CTL_SPAN = 256        # the triple must stay inside the last 256 B of the input tensor
PSW_IN_BUDGET = DEFAULT_INPUT_CAPACITY - PSW_CTL_TAIL        # 9000: idle budget, 0 = unbounded
PSW_IN_DELAY = PSW_IN_BUDGET + 4     # 9004: CPU delay before the FIRST post-submit poll
PSW_IN_SNAPSHOT = PSW_IN_DELAY + 4   # 9008: snapshot threshold in consecutive zero samples
# scratch word offsets (base = R_SCR).  Six 16-byte poll slots, then the control words.
PSW_SLOTS = 0             # slot p at PSW_SLOTS + 16*(p-1): first, last, iters, exit-marker
PSW_NPOLL = 96            # 1-based index of the poll currently being waited on
PSW_BUDGET = 100          # budget value last read from the input padding
PSW_SNAPSHOT = 104        # a "still waiting" snapshot was already taken
PSW_CAPTURED = 108        # iteration count captured by that snapshot
PSW_THRESH = 112          # threshold, read once from PSW_IN_SNAPSHOT at start
PSW_KIND = 116            # idle-diagnostic kind = the poll index that saw only zeros
PSW_STATUS = 120          # 4 = completed, 6 = idle diagnostic termination
PSW_MAX_POLLS = 16        # poll segments the contract can carry; the first six keep the
                           # original scratch slots so existing builds stay byte-identical,
                           # segments 7..16 use a second slot bank at PSW_SLOTS2
PSW_BASE_POLLS = 6        # segments that live in the original 96-byte slot block
PSW_SLOTS2 = 0x100        # second slot bank (16 bytes per segment, beyond the control words)
PSW_NWORDS = 31
# Diagnostic block: 52 u32 written at io_addr1 + logical output bytes, followed by 48 B of
# 0x7e00 poison.  Offsets are BYTES inside the block; the values/order are normal.S's dump.
DIAG_TAG = 0x50495045     # "PIPE"
DIAG_WAIT_TAG = 0x57414954  # "WAIT"
DIAG_STRICT = 0x3E        # strict bit mask the device-side runner checks (word 46)
DIAG_PROTOCOL = 3         # protocol revision (word 47)
DIAG_STATUS_OK = 4
DIAG_STATUS_WAIT = 7
DIAG_STATUS_IDLE = 6
DIAG_POISON = 0x7E007E00
DIAG_NWORDS = 52
DIAG_BYTES = 4 * DIAG_NWORDS
DIAG_POISON_BYTES = 48
# A non-zero, non-busy status sample: it completes a post-submit poll.  --verify injects
# [0, PSW_DONE_SAMPLE] (poll0 sees the pre-submit zero sample, every later poll completes) so
# the generated control flow can be diffed against the trace at all; with all-zero samples a
# post-submit build never leaves its first post-submit poll, by construction.
PSW_DONE_SAMPLE = 0x01000000
DIAG_W = {"tag": 0, "ver1": 4, "ver2": 8, "status": 12, "phase": 16, "iteration": 20,
          "submit_mask": 24, "pipeline_mask": 28, "io0": 32, "io1": 36, "const": 40,
          "internal": 44, "packed_out": 48, "gate_2c": 52, "mbox": 56, "injection": 60,
          "wait_tag": 64, "npoll": 68, "npost": 72, "wait_ver": 76, "slots": 80,
          "abort_kind": 176, "idle_budget": 180, "strict": 184, "protocol": 188,
          "commit": 192, "snapshot_seen": 196, "captured": 200, "cur_poll": 204}

# register plan (t/a only -- the s-register variant hung on hardware, see U-10)
R_EP, R_CONST, R_IO0, R_IO1, R_INT, R_MASK = "a0", "a2", "a3", "a4", "a5", "a6"
R_PC, R_CNA, R_CORE, R_DPU, R_DMA = "t3", "t4", "a1", "t5", "t6"
R_T0, R_T1, R_T2 = "t0", "t1", "t2"
R_TBL = "a7"
# --out-slot 2: the program must keep BOTH io_addr1 (the second input of an add) and io_addr2
# (the output) live.  Every t/a register is taken (a7 = the vector payload pointer), and s0-s5
# hung on hardware (U-10), so the const slot's register is reused: the elementwise plans carry
# no const_addr word at all.  A build that does carry one refuses --out-slot 2 (see build()).
R_IO2 = "a2"
R_MBOX = "a6"      # image-relative mailbox base (image_base + 0x10)
MAILBOX_SUB = 0x10  # vendor reaches 0x1C/0x20/0x2C via auipc from here
R_SCR = "a0"          # diagnostic scratch pointer; a0 (exec_params) is dead after setup

BASE_REG = {"PC": R_PC, "CNA": R_CNA, "CORE": R_CORE, "DPU": R_DPU, "DPU_RDMA": R_DMA}
BLOCK = {"PC": 0xFFF00000, "CNA": 0xFFF01000, "CORE": 0xFFF03000,
         "DPU": 0xFFF04000, "DPU_RDMA": 0xFFF05000, "DDMA": 0xFFF02400}
# ---- 16-bit element ("LUT") events (--lutext) --------------------------------------------
# VLMAX of one e16,m8 group.  The e32,m8 path caps a group at 64 words, i.e. VLEN = 256 bit
# (64 * 32 / 8), so the same m8 budget holds 128 halfwords.  A longer group cannot be one
# vse16.v, and splitting it silently would hide an element from the device write stream.
V16_VLMAX = 128
V16_KINDS = ("v16", "w16")


def _n_instr(lines: list[str]) -> int:
    """Count real instructions: skip directives, labels and comment-only lines."""
    import re as _re
    n = 0
    for l in lines:
        t = l.strip()
        if not t or t.startswith(".") or t.startswith("#"):
            continue
        if _re.match(r"^[A-Za-z_0-9]+:", t):      # a label, possibly followed by an insn
            t = t.split(":", 1)[1].strip()
            if not t or t.startswith("#"):
                continue
        n += 1
    return n


def split_addr(addr: int) -> tuple[str, int]:
    for name, b in BLOCK.items():
        if b <= addr < b + 0x1000:
            return name, addr - b
    raise SystemExit("address 0x%08x is not inside a known block" % addr)


def sw(src: str, addr: int, blk: str, out: list[str]) -> None:
    """Store `src` to `addr`; fall back to an absolute address when the offset is > 2047."""
    off = addr - BLOCK[blk]
    if blk in BASE_REG and -2048 <= off <= 2047:
        out.append("    sw    %s, %d(%s)" % (src, off, BASE_REG[blk]))
        return
    li(R_T0, addr, out)
    out.append("    sw    %s, 0(%s)" % (src, R_T0))


def sh(src: str, addr: int, out: list[str]) -> None:
    """Store the low half of src to addr; same addressing rule as sw.

    Only the 16-bit element events of --lutext use this: the LUT window is written a halfword
    at a time by the scalar writes and in bursts by vse16.v.
    """
    if addr < 0x1000:                       # low host-interface window: absolute address
        li(R_T0, addr, out)
        out.append("    sh    %s, 0(%s)" % (src, R_T0))
        return
    blk = split_addr(addr)[0]
    off = addr - BLOCK[blk]
    if blk in BASE_REG and -2048 <= off <= 2047:
        out.append("    sh    %s, %d(%s)" % (src, off, BASE_REG[blk]))
        return
    li(R_T0, addr, out)
    out.append("    sh    %s, 0(%s)" % (src, R_T0))


def addr_reg(reg: str, addr: int, out: list[str]) -> None:
    """Materialise a device address into reg: block base + offset when the offset fits."""
    blk = split_addr(addr)[0]
    off = addr - BLOCK[blk]
    if blk in BASE_REG and -2048 <= off <= 2047:
        out.append("    addi  %s, %s, %d" % (reg, BASE_REG[blk], off))
        return
    li(reg, addr, out)


def check16(addr: int, words: list, what: str) -> int:
    """Validate one 16-bit element event and return its element count.

    Every rejection is a hard error: a halfword burst this model cannot express must never be
    truncated, re-aligned or partially emitted -- a silent short write reaches the device as a
    *correct-looking* program that programmed half a table.
    """
    if addr >= 0x1000 and not (base.MMIO_LO <= addr < base.MMIO_HI):
        raise SystemExit("%s: 0x%08x is outside the MMIO window 0x%08x..0x%08x"
                         % (what, addr, base.MMIO_LO, base.MMIO_HI))
    if addr % 4:
        raise SystemExit("%s: 0x%08x is not 4-byte aligned (the register window is "
                         "word-granular, so a halfword burst cannot start mid-word)"
                         % (what, addr))
    if not words:
        raise SystemExit("%s at 0x%08x carries no element" % (what, addr))
    if len(words) > V16_VLMAX:
        raise SystemExit("%s at 0x%08x: %d halfwords exceed VLMAX %d of one e16,m8 group"
                         % (what, addr, len(words), V16_VLMAX))
    for i, w in enumerate(words):
        if not 0 <= w <= 0xFFFF:
            raise SystemExit("%s at 0x%08x: element %d = %#x does not fit 16 bits (refusing "
                             "to truncate)" % (what, addr, i, w))
    if addr + 2 * len(words) > base.MMIO_HI:
        raise SystemExit("%s at 0x%08x: %d halfwords run past the MMIO window"
                         % (what, addr, len(words)))
    return len(words)


def li(rd: str, val: int, out: list[str]) -> None:
    """Emit the shortest `li`.  Every value here is an unsigned 32-bit literal."""
    v = val & 0xFFFFFFFF
    if v == 0:
        out.append("    addi  %s, zero, 0" % rd)
    elif v < 0x800:
        out.append("    addi  %s, zero, %d" % (rd, v))
    else:
        hi = (v + 0x800) >> 12
        lo = v - ((hi << 12) & 0xFFFFFFFF)
        lo = ((lo & 0xFFF) ^ 0x800) - 0x800
        out.append("    lui   %s, %d" % (rd, hi & 0xFFFFF))
        if lo:
            out.append("    addi  %s, %s, %d" % (rd, rd, lo))


def psw_ctl_offsets(capacity: int) -> tuple[int, int, int]:
    """Offsets of the (idle budget, first-poll delay, snapshot threshold) control words."""
    lo = capacity - PSW_CTL_TAIL
    return lo, lo + 4, lo + 8


def check_psw_ctl(capacity: int, logical: int, ctl: tuple) -> None:
    """The control triple must live in the padding tail, never inside the input DATA.

    A control word that lands on tensor data is not a cosmetic error: the program reads
    whatever the caller wrote there as its idle budget, the wait predicate stops terminating
    and the device reports ACK_FAIL without ever completing (K=64, 35840 B of input, budget
    read out of the middle of the tensor).  Refuse it instead of emitting such a program.
    """
    lo, hi = capacity - PSW_CTL_SPAN, capacity
    if ctl[0] < lo or ctl[2] + 4 > hi:
        raise SystemExit("input control words %d/%d/%d are outside the last %d bytes [%d,%d) "
                         "of the %d-byte input tensor" % (ctl[0], ctl[1], ctl[2],
                                                          PSW_CTL_SPAN, lo, hi, capacity))
    if logical and ctl[0] < logical:
        raise SystemExit("input control words %d/%d/%d overlap the logical input: %d B of data "
                         "occupy [0,%d), so the idle budget would be read from tensor data"
                         % (ctl[0], ctl[1], ctl[2], logical, logical))
    if capacity % 4:
        raise SystemExit("input capacity %d is not a multiple of 4 (the control words are "
                         "u32-aligned)" % capacity)


def psw_poll(p: int, npoll: int, fault_writes: bool, out: list[str], ctl: tuple = None) -> None:
    """One poll segment of the post-submit wait contract (C-239/C-240).

    Which rule applies is a property of the segment's *position*, not of a switch:
      * poll0 (p == 1) runs before any submission, so a zero sample is readiness -> exit;
      * every later poll runs after at least one submitted stage, so a zero sample enters
        the diagnostic guard instead of exiting, and the only completion predicate is
        `raw != 0 && (raw & 0x80000300) != 0x80000000`;
      * a bounded idle budget only terminates the task while EVERY sample so far was zero
        (a non-zero sample, even a fault, never aborts the task -- the vendor keeps
        submitting after its fault path, and so must we);
      * the termination is a *diagnostic* commit (status 6), never a silent exit, and it
        leaves the remaining segments unsubmitted.
    `fault_writes` emits the vendor's PC+0x40 / PC+0x804 fault action only when the trace
    does not already carry it (double-owning it would duplicate both writes, R9 P2-1).
    """
    ctl = ctl or (PSW_IN_BUDGET, PSW_IN_DELAY, PSW_IN_SNAPSHOT)
    if p <= PSW_BASE_POLLS:
        sl = PSW_SLOTS + 16 * (p - 1)
    else:
        sl = PSW_SLOTS2 + 16 * (p - 1 - PSW_BASE_POLLS)
    first, last, iters, exitm = sl, sl + 4, sl + 8, sl + 12
    if p == 2:
        # CPU delay before the first post-submit poll, read from the input padding
        out += ["    # ---- CPU delay before the first post-submit poll (padding %d) ----"
                % ctl[1],
                "    li    %s, %d" % (R_T0, ctl[1]),
                "    add   %s, %s, %s" % (R_T0, R_IO0, R_T0),
                "    lw    %s, 0(%s)" % (R_T0, R_T0),
                "pw_delay:",
                "    beqz  %s, pw%d_start" % (R_T0, p),
                "    addi  %s, %s, -1" % (R_T0, R_T0),
                "    j     pw_delay"]
    out += ["pw%d_start:" % p,
            "    csrr  %s, 0x7d0" % R_T1,
            "    sw    %s, %d(%s)" % (R_T1, last, R_SCR),
            "    lw    %s, %d(%s)" % (R_T0, iters, R_SCR),
            "    addi  %s, %s, 1" % (R_T0, R_T0),
            "    sw    %s, %d(%s)" % (R_T0, iters, R_SCR),
            "    lw    %s, %d(%s)" % (R_T0, first, R_SCR),
            "    bnez  %s, pw%d_captured" % (R_T0, p),
            "    beqz  %s, pw%d_captured" % (R_T1, p),
            "    sw    %s, %d(%s)" % (R_T1, first, R_SCR),
            "pw%d_captured:" % p]
    if p == 1:
        out += ["    beqz  %s, pw1_done" % R_T1]
    else:
        out += ["    beqz  %s, pw%d_idle" % (R_T1, p)]
    out += ["    mv    %s, %s" % (R_T2, R_T1),               # keep the deciding raw sample
            "    li    %s, %d" % (R_T0, POLL_MASK),
            "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
            "    li    %s, %d" % (R_T0, POLL_BUSY),
            "    beq   %s, %s, pw%d_start" % (R_T1, R_T0, p)]
    if fault_writes:
        out += ["    lui   %s, 2048" % R_T1,
                "    addi  %s, %s, -1" % (R_T1, R_T1),        # 0x007fffff
                "    sw    %s, 64(%s)" % (R_T1, R_PC)]        # PC+0x40
        li(R_T1, 1, out)
        li(R_T0, 0xFFF00804, out)
        out += ["    sw    %s, 0(%s)" % (R_T1, R_T0)]         # PC+0x804 = 1
    if p > 1:
        out += ["    j     pw%d_done" % p,
                "pw%d_idle:" % p,
                "    li    %s, %d" % (R_T0, p),
                "    sw    %s, %d(%s)" % (R_T0, PSW_NPOLL, R_SCR),
                # ---- "still waiting" snapshot, taken at most once ----
                "    lw    %s, %d(%s)" % (R_T0, PSW_THRESH, R_SCR),
                "    beqz  %s, pw%d_budget" % (R_T0, p),
                "    lw    %s, %d(%s)" % (R_T2, PSW_SNAPSHOT, R_SCR),
                "    bnez  %s, pw%d_budget" % (R_T2, p),
                "    lw    %s, %d(%s)" % (R_T2, iters, R_SCR),
                "    bltu  %s, %s, pw%d_budget" % (R_T2, R_T0, p),
                "    lw    %s, %d(%s)" % (R_T0, first, R_SCR),
                "    bnez  %s, pw%d_budget" % (R_T0, p),
                "    sw    %s, %d(%s)" % (R_T2, PSW_CAPTURED, R_SCR),
                "    li    %s, 1" % R_T0,
                "    sw    %s, %d(%s)" % (R_T0, PSW_SNAPSHOT, R_SCR),
                "    li    %s, %d" % (R_T2, DIAG_STATUS_WAIT),
                "    jal   ra, pw_block",                 # "still waiting" snapshot
                "pw%d_budget:" % p,
                "    li    %s, %d" % (R_T0, ctl[0]),
                "    add   %s, %s, %s" % (R_T0, R_IO0, R_T0),
                "    lw    %s, 0(%s)" % (R_T0, R_T0),
                "    sw    %s, %d(%s)" % (R_T0, PSW_BUDGET, R_SCR),
                "    beqz  %s, pw%d_start" % (R_T0, p),     # 0 = unbounded: keep waiting
                "    lw    %s, %d(%s)" % (R_T2, iters, R_SCR),
                "    bltu  %s, %s, pw%d_start" % (R_T2, R_T0, p),
                "    lw    %s, %d(%s)" % (R_T2, first, R_SCR),
                "    bnez  %s, pw%d_start" % (R_T2, p),     # a sample was seen: never abort
                "    li    %s, %d" % (R_T0, p),
                "    sw    %s, %d(%s)" % (R_T0, PSW_KIND, R_SCR),
                "    li    %s, %d" % (R_T0, DIAG_STATUS_IDLE),
                "    sw    %s, %d(%s)" % (R_T0, PSW_STATUS, R_SCR),
                "    j     pw_anchor"]   # stop submitting; enter the tail through the anchor
    out += ["pw%d_done:" % p,
            "    li    %s, 1" % R_T0,
            "    sw    %s, %d(%s)" % (R_T0, exitm, R_SCR),  # normal_exit marker for this poll
            "    li    %s, %d" % (R_T0, DIAG_STATUS_OK),
            "    sw    %s, %d(%s)" % (R_T0, PSW_STATUS, R_SCR)]


def psw_diag_block(npoll: int, diag_out_bytes: int, out: list[str],
                   out_reg: str = R_IO1) -> None:
    """The 52-word diagnostic block + 48 B poison, as a subroutine (`t2` = status word).

    Byte order and field meanings are normal.S's dump; the block base is the output slot's
    address + logical output bytes, both runtime values (out_reg = io_addr1 by default,
    io_addr2 under --out-slot 2).  Only t0/t1/t2 are touched, so this may be called
    from inside the submission stream (the "still waiting" snapshot) without clobbering the
    block bases or the vector payload pointer.
    """
    V, S = R_T1, R_T2
    out += ["pw_block:",                                  # subroutine, t2 = status
            "    li    %s, %d" % (R_T0, diag_out_bytes),
            "    add   %s, %s, %s" % (R_T0, out_reg, R_T0),  # t0 = block base
            "    li    %s, %d" % (V, DIAG_TAG),
            "    sw    %s, %d(%s)" % (V, DIAG_W["tag"], R_T0),
            "    li    %s, 1" % V,
            "    sw    %s, %d(%s)" % (V, DIAG_W["ver1"], R_T0),
            "    sw    %s, %d(%s)" % (V, DIAG_W["ver2"], R_T0),
            "    sw    %s, %d(%s)" % (S, DIAG_W["status"], R_T0),
            "    addi  %s, zero, 0" % V,
            "    sw    %s, %d(%s)" % (V, DIAG_W["phase"], R_T0),      # no pipeline stage
            "    sw    %s, %d(%s)" % (V, DIAG_W["iteration"], R_T0),
            "    sw    %s, %d(%s)" % (V, DIAG_W["submit_mask"], R_T0),
            "    sw    %s, %d(%s)" % (V, DIAG_W["pipeline_mask"], R_T0),
            "    sw    %s, %d(%s)" % (R_IO0, DIAG_W["io0"], R_T0),
            "    sw    %s, %d(%s)" % (R_IO1, DIAG_W["io1"], R_T0),
            "    sw    %s, %d(%s)" % (R_CONST, DIAG_W["const"], R_T0),
            "    sw    %s, %d(%s)" % (R_INT, DIAG_W["internal"], R_T0),
            "    sw    %s, %d(%s)" % (V, DIAG_W["packed_out"], R_T0),  # no packing stage
            "    sw    %s, %d(%s)" % (V, DIAG_W["injection"], R_T0),   # no omitted store here
            "    li    %s, %d" % (V, DIAG_WAIT_TAG),
            "    sw    %s, %d(%s)" % (V, DIAG_W["wait_tag"], R_T0),
            "    li    %s, %d" % (V, npoll),
            "    sw    %s, %d(%s)" % (V, DIAG_W["npoll"], R_T0),
            "    li    %s, %d" % (V, npoll - 1),
            "    sw    %s, %d(%s)" % (V, DIAG_W["npost"], R_T0),
            "    li    %s, 1" % V,
            "    sw    %s, %d(%s)" % (V, DIAG_W["wait_ver"], R_T0)]
    # six poll segments, first / last / iters / exit-marker; slots the trace does not use
    # are written as zero so the block never depends on what the runtime left in memory
    for k in range(PSW_BASE_POLLS):   # the diagnostic block keeps its 6-slot layout
        if k < npoll:
            for j in range(4):
                out += ["    lw    %s, %d(%s)" % (V, PSW_SLOTS + 16 * k + 4 * j, R_SCR),
                        "    sw    %s, %d(%s)" % (V, DIAG_W["slots"] + 16 * k + 4 * j, R_T0)]
        else:
            out += ["    addi  %s, zero, 0" % V]
            for j in range(4):
                out += ["    sw    %s, %d(%s)" % (V, DIAG_W["slots"] + 16 * k + 4 * j, R_T0)]
    out += ["    li    %s, %d" % (V, DIAG_STRICT),
            "    sw    %s, %d(%s)" % (V, DIAG_W["strict"], R_T0),
            "    li    %s, %d" % (V, DIAG_PROTOCOL),
            "    sw    %s, %d(%s)" % (V, DIAG_W["protocol"], R_T0)]
    for src, dst in ((PSW_KIND, "abort_kind"), (PSW_BUDGET, "idle_budget"),
                     (PSW_SNAPSHOT, "snapshot_seen"), (PSW_CAPTURED, "captured"),
                     (PSW_NPOLL, "cur_poll")):
        out += ["    lw    %s, %d(%s)" % (V, src, R_SCR),
                "    sw    %s, %d(%s)" % (V, DIAG_W[dst], R_T0)]
    # the mailbox sample and the mailbox pointer are part of the block, as in normal.S
    out += ["    lw    %s, 28(%s)" % (V, R_MBOX),
            "    sw    %s, %d(%s)" % (V, DIAG_W["gate_2c"], R_T0),
            "    sw    %s, %d(%s)" % (R_MBOX, DIAG_W["mbox"], R_T0)]
    # commit kind: 1 = "still waiting" snapshot, 2 = final commit
    out += ["    addi  %s, %s, %d" % (V, S, -DIAG_STATUS_WAIT),
            "    bnez  %s, pw_commit_final" % V,
            "    li    %s, 1" % V,
            "    j     pw_commit_kind",
            "pw_commit_final:",
            "    li    %s, 2" % V,
            "pw_commit_kind:",
            "    sw    %s, %d(%s)" % (V, DIAG_W["commit"], R_T0),
            "    li    %s, %d" % (V, DIAG_POISON)]
    for k in range(DIAG_POISON_BYTES // 4):
        out += ["    sw    %s, %d(%s)" % (V, DIAG_BYTES + 4 * k, R_T0)]
    out += ["    ret"]


def emit_body(trace: dict, vector: bool = False, payload_sub: int = 0,
              diagnose: bool = False, stop_after_poll: int = 0,
              vendor_error_path: bool = False, poll_simple: bool = False,
              runtime_branch: bool = False, branch_too: bool = False,
              post_wait: bool = False, npoll: int = 0, fault_owned: bool = True,
              lutext: bool = False, post: list = None, ctl: tuple = None,
              out_reg: str = R_IO1
              ) -> tuple[list[str], int, list[int]]:
    """Body of the program: one emitted sequence per trace event, in trace order.

    `post` (optional, filled in place) receives the device writes that the trace places AFTER
    the mailbox pair (0x1C / 0x20).  That pair belongs to the epilogue, not to the body, so a
    trace event following it would otherwise be emitted *before* it and the whole write stream
    would shift.  `build` splices `post` back in directly behind the pair.  Callers that do
    not pass `post` keep the old behaviour (everything goes into the body).
    """
    R_OUT = out_reg          # the register that holds the output tensor's address
    body: list[str] = []
    nw = 0
    gate_reads = 0
    payload: list[int] = []      # words copied into the image, in group order
    polls_seen = 0
    # Set once the trace writes the mailbox pair the epilogue owns (0x1C / 0x20).  Everything
    # after it must be emitted after that pair, or the device sees a different write order.
    epi_seen = False
    VOFF = {"CNA+0x20": 0x20, "CORE+0x20": 0x20, "DPU+0x10": 0x10,
            "DPU+0x90": 0x90, "DPU_RDMA+0x20": 0x20}
    VBASE = {"CNA+0x20": R_CNA, "CORE+0x20": R_CORE, "DPU+0x10": R_DPU,
             "DPU+0x90": R_DPU, "DPU_RDMA+0x20": R_DMA}
    for ev in trace["trace"]:
        k = ev["kind"]
        if k == "r":
            if ev["addr"] == 0x2C:
                # the trace reads 0x2C twice: once in the vendor prologue to pick the stack
                # pointer, once in the completion gate.  Our epilogue owns the second read,
                # so emit only the first here (a program with no stack needs neither branch,
                # but the device should still see the same access).
                gate_reads += 1
                if gate_reads == 1:
                    body.append("    addi  %s, zero, 44" % R_T0)
                    body.append("    lw    %s, 0(%s)" % (R_T1, R_T0))
            continue
        if k == "poll":
            if post_wait:
                # post-submit wait contract: poll0 keeps the pre-submit readiness semantics,
                # poll1..N complete only on a non-zero, non-busy sample
                polls_seen += 1
                if polls_seen > PSW_MAX_POLLS:
                    raise SystemExit("post-submit wait layout holds %d poll segments, the "
                                     "trace has more" % PSW_MAX_POLLS)
                psw_poll(polls_seen, npoll, not fault_owned, body, ctl)
                continue
            if diagnose:
                # Bounded, self-describing poll (reviewer R2-R4).  Rules:
                #   * every CSR sample updates csr_last (last raw sample of any kind);
                #   * raw_first keeps the first non-zero sample;
                #   * the segment's iteration count is stored on ALL exit paths;
                #   * fault (non-busy non-zero) and limit-hit stop submission, go to the dump.
                body += ["    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                         "    addi  %s, %s, 1" % (R_T0, R_T0),
                         "    sw    %s, %d(%s)" % (R_T0, SC["stage"], R_SCR),
                         "    addi  %s, zero, 0" % R_T2,           # iterations this segment
                         "1:  csrr  %s, 0x7d0" % R_T1,
                         "    sw    %s, %d(%s)" % (R_T1, SC["csr_last"], R_SCR),
                         "    beqz  %s, 2f" % R_T1,                # raw 0 => idle
                         "    lw    %s, %d(%s)" % (R_T0, SC["raw_first"], R_SCR),
                         "    bnez  %s, 5f" % R_T0,
                         "    sw    %s, %d(%s)" % (R_T1, SC["raw_first"], R_SCR),
                         "5:  addi  %s, %s, 1" % (R_T2, R_T2),
                         "    li    %s, %d" % (R_T0, POLL_LIMIT),
                         "    bge   %s, %s, 3f" % (R_T2, R_T0),
                         "    li    %s, %d" % (R_T0, POLL_MASK),
                         "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
                         "    li    %s, %d" % (R_T0, POLL_BUSY),
                         "    beq   %s, %s, 1b" % (R_T1, R_T0),
                         "    li    %s, 1" % R_T1,
                         "    sw    %s, %d(%s)" % (R_T1, SC["reason"], R_SCR),
                         # OWNERSHIP: by default the branch action (PC+0x40 / PC+0x804)
                         # belongs to the TRACE, never to the poll -- a trace taken under the
                         # real status sequence already carries those writes, and emitting
                         # them here as well would double-write them (reviewer R9 P2-1).
                         # With branch_too=True the poll performs them itself, which is the
                         # U-22 experiment: does *this* write set the 0x2C gate bit?
                         *([] if not branch_too else [
                             "    lui   %s, 2048" % R_T1,
                             "    addi  %s, %s, -1" % (R_T1, R_T1),   # 0x007fffff
                             "    sw    %s, 64(%s)" % (R_T1, R_PC),   # PC+0x40
                             "    li    %s, 1" % R_T1,
                             "    li    %s, %d" % (R_T0, 0xFFF00804),
                             "    sw    %s, 0(%s)" % (R_T1, R_T0),    # PC+0x804 = 1
                         ]),
                         "    j     2f",
                         "3:  li    %s, 2" % R_T1,
                         "    sw    %s, %d(%s)" % (R_T1, SC["reason"], R_SCR),
                         # A poll that is still busy after the limit is NOT the vendor's
                         # non-busy fault path: record the counts via the common exit below,
                         # then stop and dump with reason=2 intact (reviewer R10 P2-2).
                         "    j     9f",
                         "2:",                                   # idle: fall into common exit
                         "9:  lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                         "    slli  %s, %s, 2" % (R_T0, R_T0),
                         "    add   %s, %s, %s" % (R_T0, R_SCR, R_T0),
                         "    lw    %s, %d(%s)" % (R_T1, SC["csr_last"], R_SCR),
                         "    sw    %s, %d(%s)" % (R_T1, SC_POLL_RAW, R_T0),
                         "    sw    %s, %d(%s)" % (R_T2, SC_POLL_IT, R_T0),
                         "    lw    %s, %d(%s)" % (R_T0, SC["iters"], R_SCR),
                         "    add   %s, %s, %s" % (R_T0, R_T0, R_T2),
                         "    sw    %s, %d(%s)" % (R_T0, SC["iters"], R_SCR),
                         "    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                         "    addi  %s, %s, 1" % (R_T0, R_T0),
                         "    sw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                         # only a poll LIMIT (reason=2) stops submission; a non-busy fault
                         # (reason=1) continues, because the trace owns that branch action
                         "    lw    %s, %d(%s)" % (R_T0, SC["reason"], R_SCR),
                         "    li    %s, 2" % R_T1,
                         "    beq   %s, %s, 6f" % (R_T0, R_T1),
                         ]   # NOTE: no "stop on reason" here -- the vendor keeps submitting
                             # after its fault path, and the trace already carries those
                             # branch writes, so the replay must keep going too.
                polls_seen += 1
                if stop_after_poll and polls_seen >= stop_after_poll:
                    # prefix truncation: keep the vendor's write order intact, just stop
                    # submitting further segments and go straight to the diagnostic dump
                    body += ["    j     6f"]
                    break
                continue
            if runtime_branch:
                # Runtime-controlled vendor branch (reviewer R37): raw 0 -> continue;
                # masked == busy -> keep waiting; ANY other non-zero raw -> write
                # PC+0x40 = 0x007fffff and PC+0x804 = 1, then continue.  The trace must NOT
                # carry those two writes, so the control flow is their only owner.
                body += ["1:  csrr  %s, 0x7d0" % R_T1,
                         "    beqz  %s, 2f" % R_T1,
                         "    mv    %s, %s" % (R_T2, R_T1),
                         "    li    %s, %d" % (R_T0, POLL_MASK),
                         "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
                         "    li    %s, %d" % (R_T0, POLL_BUSY),
                         "    beq   %s, %s, 1b" % (R_T1, R_T0),
                         "    lui   %s, 2048" % R_T1,
                         "    addi  %s, %s, -1" % (R_T1, R_T1),
                         "    sw    %s, 64(%s)" % (R_T1, R_PC),
                         "    li    %s, 1" % R_T1,
                         "    li    %s, %d" % (R_T0, 0xFFF00804),
                         "    sw    %s, 0(%s)" % (R_T1, R_T0),
                         "2:"]
                continue
            if poll_simple:
                # The trace already contains the vendor's fault-path registers inline
                # (PC+0x40 / PC+0x804 -- see C-48), so the poll itself must NOT add them;
                # it only reproduces the control flow that produced that write order.
                body += ["1:  csrr  %s, 0x7d0" % R_T1,
                         "    beqz  %s, 2f" % R_T1,
                         "    li    %s, %d" % (R_T0, POLL_MASK),
                         "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
                         "    li    %s, %d" % (R_T0, POLL_BUSY),
                         "    beq   %s, %s, 1b" % (R_T1, R_T0),
                         "2:"]
                continue
            # faithful build: raw 0 => idle, busy-only => keep polling, anything else would
            #   fall through; that is why only the diagnostic build is used for faults.
            body += ["1:  csrr  %s, 0x7d0" % R_T1,
                     "    beqz  %s, 2f" % R_T1,
                     # keep the RAW sample of *this* read before masking: re-reading the CSR
                     # later would not be the value that tripped the branch (reviewer R3 P2-B)
                     "    mv    %s, %s" % (R_T2, R_T1),
                     "    li    %s, %d" % (R_T0, POLL_MASK),
                     "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
                     "    li    %s, %d" % (R_T0, POLL_BUSY),
                     "    beq   %s, %s, 1b" % (R_T1, R_T0),
                     "    sw    %s, %d(%s)" % (R_T2, SC["csr_last"], R_SCR),
                     "    li    %s, 1" % R_T1,
                     "    sw    %s, %d(%s)" % (R_T1, SC["reason"], R_SCR),
                     "4:  j     4b",                          # stop submitting, never report
                     "2:"]
            continue
        addr, src = ev["addr"], ev.get("src")
        if k not in ("w", "v") + V16_KINDS:
            raise SystemExit("unknown trace event kind %r at 0x%08x" % (k, addr))
        # the mailbox pair belongs to the epilogue, so anything the trace places after it is
        # emitted after it too (see the emit_body docstring)
        out = post if (epi_seen and post is not None) else body
        if k == "v16":
            if not lutext:
                raise SystemExit("trace event 'v16' at 0x%08x needs --lutext (16-bit element "
                                 "vector store)" % addr)
            n = check16(addr, ev["words"], "v16")
            # pack the halfwords into the word-granular payload (an odd count is padded with
            # one zero halfword so that every later group stays word-aligned; the store itself
            # still writes exactly n elements)
            first = len(payload)
            payload.extend([0] * ((n + 1) // 2))
            for i, h in enumerate(ev["words"]):
                payload[first + i // 2] |= (h & 0xFFFF) << (16 * (i % 2))
            if n <= 31:
                out.append("    vsetivli zero, %d, e16, m8, ta, ma" % n)
            else:
                out.append("    li    %s, %d" % (R_T1, n))
                out.append("    vsetvli zero, %s, e16, m8, ta, ma" % R_T1)
            out.append("    vle16.v v8, (%s)" % R_TBL)
            addr_reg(R_T0, addr, out)
            out.append("    vse16.v v8, (%s)" % R_T0)
            out.append("    addi  %s, %s, %d" % (R_TBL, R_TBL, 4 * ((n + 1) // 2)))
            nw += n
            continue
        if k == "w16":
            if not lutext:
                raise SystemExit("trace event 'w16' at 0x%08x needs --lutext (16-bit element "
                                 "scalar store)" % addr)
            check16(addr, [ev["value"]], "w16")
            li(R_T1, ev["value"], out)
            sh(R_T1, addr, out)
            nw += 1
            continue
        if k == "v" and vector:
            key = "%s+0x%x" % split_addr(addr)
            if key not in VOFF:
                raise SystemExit("vector store to unexpected group %s" % key)
            n = len(ev["words"])
            if n > 64:
                raise SystemExit("group of %d words exceeds VLMAX for e32,m8" % n)
            payload.extend(ev["words"])
            # vsetivli's AVL is a 5-bit uimm, so 32-word groups need the register form
            if n <= 31:
                out.append("    vsetivli zero, %d, e32, m8, ta, ma" % n)
            else:
                out.append("    li    %s, %d" % (R_T1, n))
                out.append("    vsetvli zero, %s, e32, m8, ta, ma" % R_T1)
            out.append("    vle32.v v8, (%s)" % R_TBL)
            out.append("    addi  %s, %s, %d" % (R_T0, VBASE[key], VOFF[key]))
            out.append("    vse32.v v8, (%s)" % R_T0)
            out.append("    addi  %s, %s, %d" % (R_TBL, R_TBL, 4 * n))
            nw += n
            continue
        if k == "v":
            words, base_addr = ev["words"], addr
            for i, w in enumerate(words):
                a, off = split_addr(base_addr + 4 * i)
                if src:  # vector payloads are always plain constants
                    raise SystemExit("vector payload with provenance is not supported")
                li(R_T1, w & 0xFFFFFFFF, out)
                sw(R_T1, base_addr + 4 * i, a, out)
                nw += 1
            continue
        if addr < 0x1000:                    # low host-interface window: absolute address
            if addr in (0x1C, 0x20):
                # the epilogue below owns these two status writes of the mailbox pair, so it
                # takes over from here: everything the trace writes after them is emitted
                # after the pair, never before it
                epi_seen = True
                continue
            if addr == 0x70:                 # DDMA handshake: value must come from 0x04
                out += ["    addi  %s, zero, 4" % R_T0,
                        "    lw    %s, 0(%s)" % (R_T1, R_T0),
                        "    srli  %s, %s, 16" % (R_T1, R_T1),
                        "    addi  %s, zero, 112" % R_T0,
                        "    sw    %s, 0(%s)" % (R_T1, R_T0)]
            else:
                li(R_T1, ev["value"], out)
                li(R_T0, addr, out)
                out.append("    sw    %s, 0(%s)" % (R_T1, R_T0))
            nw += 1
            continue
        blk, off = split_addr(addr)
        if src:
            slot, addend = src["slot"], src["addend"]
            if slot == "const_addr":
                reg = R_CONST
            elif slot == "io_addr0":
                reg = R_IO0
            elif slot == "io_addr1":
                reg = R_IO1
            elif slot == "io_addr2":
                reg = R_IO2
            elif slot == "internal_addr":
                reg = R_INT
            else:
                raise SystemExit("unknown slot %r" % slot)
            if addend:
                li(R_T2, addend & 0xFFFFFFFF, out)
                out.append("    add   %s, %s, %s" % (R_T1, reg, R_T2))
            else:
                out.append("    addi  %s, %s, 0" % (R_T1, reg))
        else:
            li(R_T1, ev["value"], out)
        sw(R_T1, addr, blk, out)
        nw += 1
    return body, nw, payload


def build(trace: dict, code_sub: int, gate: bool = True, vector: bool = False,
          payload_sub: int = 0, emit_payload: bool = True, scratch_sub: int = 0,
          diagnose: bool = False, stop_after_poll: int = 0, poll_simple: bool = False,
          runtime_branch: bool = False, branch_too: bool = False,
          post_wait: bool = False, diag_out_bytes: int = 0, lutext: bool = False,
          input_capacity: int = 0, input_logical: int = 0, no_mailbox_tail: bool = False,
          out_slot: int = 1
          ) -> tuple[str, int, int, int]:
    # a payload is needed by the e32 register groups (--vector) and by the e16 LUT bursts
    # (--lutext); everything that places or anchors it is keyed on this
    payload_used = bool(vector or lutext)
    # ---- output slot (--out-slot) -----------------------------------------------------
    # The output tensor is the LAST io slot of the container: 1 for a single-input container
    # (io order [input, output], so io_addr1), 2 for a two-input one ([x, y, out], so io_addr2).
    # Loading it into R_IO2 costs the const slot's register, so a trace that still binds words
    # to const_addr cannot use it -- refused instead of silently writing a wrong address.
    if out_slot not in (1, 2):
        raise SystemExit("--out-slot takes 1 (io_addr1) or 2 (io_addr2); the register plan "
                         "holds no third io slot")
    out_reg = R_IO1 if out_slot == 1 else R_IO2
    if out_slot != 1 and any(isinstance(ev.get("src"), dict)
                             and ev["src"].get("slot") == "const_addr"
                             for ev in trace["trace"]):
        raise SystemExit("--out-slot %d reuses the const slot's register for io_addr%d, but "
                         "this trace binds words to const_addr" % (out_slot, out_slot))
    if out_slot == 1 and any(isinstance(ev.get("src"), dict)
                              and ev["src"].get("slot") == "io_addr2"
                              for ev in trace["trace"]):
        # the register is a2, which carries the const slot until --out-slot 2 swaps the load:
        # without the flag such a word would silently receive the const value
        raise SystemExit("this trace binds words to io_addr2, so the output slot is 2: pass "
                         "--out-slot 2 (rk1828_plan_elementwise prints it as "
                         "rewrite.emitter_hint)")
    # the three input control words of the post-submit wait move with the input capacity, and
    # the self-check refuses a placement that would read them out of the tensor data
    capacity = input_capacity or DEFAULT_INPUT_CAPACITY
    ctl = psw_ctl_offsets(capacity)
    if post_wait:
        check_psw_ctl(capacity, input_logical, ctl)
    npoll = sum(1 for ev in trace["trace"] if ev.get("kind") == "poll")
    if post_wait:
        if diagnose or poll_simple or runtime_branch or branch_too or stop_after_poll:
            raise SystemExit("post-submit wait cannot be combined with the diagnostic poll "
                             "variants")
        if npoll < 2:
            raise SystemExit("post-submit wait needs at least one submitted stage (trace has "
                             "%d poll segment(s))" % npoll)
        if not scratch_sub:
            raise SystemExit("post-submit wait needs the diagnostic scratch block")
        if diag_out_bytes <= 0:
            raise SystemExit("post-submit wait needs --diag-out-bytes > 0")
    # The trace owns the vendor fault-path writes whenever it contains them; the poll must
    # not emit them a second time (R9 P2-1).  trace-sub.json does not contain them, so the
    # poll owns them there -- exactly as the hand-written normal.S does.
    fault_owned = any(ev.get("kind") == "w" and ev.get("addr") in (0xFFF00040, 0xFFF00804)
                      for ev in trace["trace"])
    ep_sub = trace["header"]["exec_params_sub"]
    # exec_params is reached IMAGE-RELATIVE (auipc), exactly as the vendor program does and
    # as the v3 mobilenet probe did successfully.  An earlier revision read it at a "fixed
    # absolute" address; that was wrong and, together with a 16-byte boot-entry coordinate
    # error, produced every misleading zero in E1-E5 (C-42/C-43).
    d = (ep_sub - code_sub) & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - ((hi << 12) & 0xFFFFFFFF)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    head = ["    .option norvc", '    .section .text,"ax",@progbits',
            "    .org %d" % code_sub, "    .globl _prog", "_prog:"]
    # ---- the payload pointer must be anchored at a KNOWN pc, so it goes first ----
    # Counting source lines is unsound: the assembler expands `li` and other pseudo
    # instructions, which is exactly how an earlier revision biased the vector payload by
    # several words.  Emitted first, the anchor pc is simply code_sub.
    n_head_insn = 0
    if payload_used:
        dp = (payload_sub - code_sub) & 0xFFFFFFFF
        ph = ((dp + 0x800) >> 12) & 0xFFFFF
        pl = dp - ((ph << 12) & 0xFFFFFFFF)
        pl = ((pl & 0xFFF) ^ 0x800) - 0x800
        head += ["    auipc %s, 0                       # anchor: pc == code_sub" % R_TBL,
                 "    lui   %s, %d" % (R_T2, ph),
                 "    addi  %s, %s, %d" % (R_T2, R_T2, pl),
                 "    add   %s, %s, %s" % (R_TBL, R_TBL, R_T2)]
        n_head_insn += 4
    # ---- exec_params is reached IMAGE-RELATIVE (auipc), like the vendor program ----
    ep_pc = code_sub + 4 * n_head_insn
    d = (ep_sub - ep_pc) & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - ((hi << 12) & 0xFFFFFFFF)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    head += ["    # ---- runtime values from exec_params ----",
             "    auipc %s, 0" % R_EP,
             "    lui   %s, %d" % (R_T0, hi),
             "    addi  %s, %s, %d" % (R_T0, R_T0, lo),
             "    add   %s, %s, %s" % (R_EP, R_EP, R_T0)]
    n_head_insn += 4
    head += ["    lui   %s, 262144" % R_MASK,          # 0x40000000
            "    addi  %s, %s, -1" % (R_MASK, R_MASK),  # -> 0x3fffffff
            ("    lw    %s, %d(%s)" % (R_IO2, 0x98, R_EP) if out_slot != 1 else
             "    lw    %s, 8(%s)" % (R_CONST, R_EP)),
            ("    and   %s, %s, %s" % (R_IO2, R_IO2, R_MASK) if out_slot != 1 else
             "    and   %s, %s, %s" % (R_CONST, R_CONST, R_MASK)),
            "    lw    %s, 136(%s)" % (R_IO0, R_EP),
            "    and   %s, %s, %s" % (R_IO0, R_IO0, R_MASK),
            "    lw    %s, 144(%s)" % (R_IO1, R_EP),
            "    and   %s, %s, %s" % (R_IO1, R_IO1, R_MASK),
            "    lw    %s, 4(%s)" % (R_T1, R_EP),      # core id -> per-core table index
            "    slli  %s, %s, 3" % (R_T1, R_T1),
            "    add   %s, %s, %s" % (R_T1, R_EP, R_T1),
            "    lw    %s, 16(%s)" % (R_INT, R_T1),
            "    and   %s, %s, %s" % (R_INT, R_INT, R_MASK)]
    # a0 held exec_params and is dead from here on: reuse it as the diagnostic scratch
    # pointer, resolved auipc-relative at a known instruction position so the value is exact
    # in the emitted bytes (no absolute image address is ever hardcoded).
    if scratch_sub:
        # the anchor `auipc` below is emitted first in the block, so pc_here is its pc
        # `head` has no pseudo-instructions, so counting its instruction lines IS exact here
        # (unlike instructions emitted later, where `li` expands).  Using n_head_insn pointed
        # this anchor at the exec_params auipc instead of the scratch auipc.
        pc_here = code_sub + 4 * _n_instr(head)
        dsc = (scratch_sub - pc_here) & 0xFFFFFFFF
        sh = ((dsc + 0x800) >> 12) & 0xFFFFF
        sl = dsc - ((sh << 12) & 0xFFFFFFFF)
        sl = ((sl & 0xFFF) ^ 0x800) - 0x800
        head += ["    auipc %s, 0                       # anchor at this instruction" % R_T0,
                 "    lui   %s, %d" % (R_T2, sh),
                 "    addi  %s, %s, %d" % (R_T2, R_T2, sl),
                 "    add   %s, %s, %s" % (R_T2, R_T0, R_T2)]     # t2 = scratch base
        if diagnose:
            # 1) zero the accumulator fields here (a0 is still exec_params, so use t2), then
            # 2) capture the bound values, and only then hand t2 over to a0.  Doing it the
            #    other way round would wipe the captured fields with the zero pass.
            zeroed = [SC[k] for k in ("stage", "reason", "polls", "iters", "raw_first",
                                      "raw_gate", "csr_last", "mark", "zero")]
            zeroed += list(range(SC_POLL_RAW, SC_POLL_RAW + 24)) + \
                      list(range(SC_POLL_IT, SC_POLL_IT + 24))
            head += ["    addi  %s, zero, 0" % R_T1]
            for _w in sorted(zeroed):
                if _w == SC["mark"]:
                    continue
                head += ["    sw    %s, %d(%s)" % (R_T1, _w, R_T2)]
            # the marker is set up front so EVERY exit path (fault / limit / report)
            # carries it -- a marker only the happy path sets cannot identify a silent run
            _mh = ((SCR_MARK + 0x800) >> 12) & 0xFFFFF
            _ml = ((SCR_MARK & 0xFFF) ^ 0x800) - 0x800
            head += ["    lui   %s, %d                     # marker, 2 real instructions: a" % (R_T1, _mh),
                     "    addi  %s, %s, %d                # pseudo `li` would bias every "
                     "later anchor" % (R_T1, R_T1, _ml),
                     "    sw    %s, %d(%s)" % (R_T1, SC["mark"], R_T2)]
            head += ["    sw    %s, %d(%s)" % (R_IO0, SC["io0"], R_T2),
                     "    sw    %s, %d(%s)" % (R_IO1, SC["io1"], R_T2),
                     "    sw    %s, %d(%s)" % (R_CONST, SC["const"], R_T2),
                     "    sw    %s, %d(%s)" % (R_INT, SC["internal"], R_T2),
                     "    lw    %s, 120(%s)" % (R_T1, R_EP),
                     "    sw    %s, %d(%s)" % (R_T1, SC["ep78"], R_T2),
                     "    lw    %s, 128(%s)" % (R_T1, R_EP),
                     "    sw    %s, %d(%s)" % (R_T1, SC["ep80"], R_T2),
                     "    addi  %s, zero, 4" % R_T0,
                     "    lw    %s, 0(%s)" % (R_T1, R_T0),
                     "    sw    %s, %d(%s)" % (R_T1, SC["dev04"], R_T2)]
        elif post_wait:
            # same anchor trick as the diagnostic build: `head` carries no pseudo-expanding
            # `li` before this point, so counting its instruction lines is exact here
            pc_here = code_sub + 4 * _n_instr(head)
            dsc = (scratch_sub - pc_here) & 0xFFFFFFFF
            sh = ((dsc + 0x800) >> 12) & 0xFFFFF
            sl = dsc - ((sh << 12) & 0xFFFFFFFF)
            sl = ((sl & 0xFFF) ^ 0x800) - 0x800
            head += ['    auipc %s, 0                       # anchor at this instruction' % R_T0,
                     '    lui   %s, %d' % (R_T2, sh),
                     '    addi  %s, %s, %d' % (R_T2, R_T2, sl),
                     '    add   %s, %s, %s' % (R_T2, R_T0, R_T2)]   # t2 = scratch base
            head += ['    addi  %s, zero, 0' % R_T1]
            # every slot/control word is zeroed here, so no field inherits runtime memory
            _zeroed = [PSW_SLOTS + 4 * i for i in range(4 * PSW_MAX_POLLS)]
            _zeroed += [PSW_NPOLL, PSW_BUDGET, PSW_SNAPSHOT, PSW_CAPTURED,
                        PSW_KIND, PSW_STATUS]
            for _w in sorted(_zeroed):
                head += ['    sw    %s, %d(%s)' % (R_T1, _w, R_T2)]
            # the snapshot threshold is the only control word read once, up front
            head += ['    li    %s, %d' % (R_T0, ctl[2]),
                     '    add   %s, %s, %s' % (R_T0, R_IO0, R_T0),
                     '    lw    %s, 0(%s)' % (R_T0, R_T0),
                     '    sw    %s, %d(%s)' % (R_T0, PSW_THRESH, R_T2)]
        head += ['    mv    %s, %s' % (R_SCR, R_T2)]           # a0 = scratch base
    # ---- mailbox base: the VENDOR reaches 0x1C/0x20/0x2C image-relative ----
    # (auipc + constant => image_base + 0x10).  A plain absolute 0x1C/0x20/0x2C only
    # coincides when the image is loaded at 0, so reproduce the vendor form (R40 P2-1).
    # The anchor is emitted at the START OF THE TAIL, whose pc is computed from the
    # assembled prefix length (never from counting source lines): that keeps the whole
    # certified window pure code, with no inline register-table data in it.
    head += [
            "    # ---- block bases ----",
            "    lui   %s, 1048320" % R_PC,             # 0xfff00000
            "    lui   %s, 1048321" % R_CNA,            # 0xfff01000
            "    lui   %s, 1048323" % R_CORE,           # 0xfff03000
            "    lui   %s, 1048324" % R_DPU,            # 0xfff04000
            "    lui   %s, 1048325" % R_DMA]            # 0xfff05000

    post: list[str] = []     # device writes the trace places after the mailbox pair
    body, nw, payload = emit_body(trace, vector=vector, payload_sub=payload_sub,
                                  diagnose=diagnose, stop_after_poll=stop_after_poll,
                                  poll_simple=poll_simple, runtime_branch=runtime_branch,
                                  branch_too=branch_too, post_wait=post_wait, npoll=npoll,
                                  fault_owned=fault_owned, lutext=lutext, post=post,
                                  ctl=ctl, out_reg=out_reg)
    if no_mailbox_tail:
        # ---- replay-only tail (--no-mailbox-tail) -------------------------------------
        # A trace whose program writes no completion record (the vendor's elementwise
        # programs end after their last poll) cannot be replayed by a build that always
        # appends the mailbox pair: the pair is two device writes the trace does not have,
        # so the write stream -- and any self-check of it -- ends up two words long.  This
        # tail writes NOTHING: no 0x1c/0x20 pair, no 0x2c gate read, no PC+0x60 report.
        # What is lost is the completion record itself (the vendor's elementwise program
        # does not write one either); the poll loop, the register stream and the DDMA
        # handshake are unchanged, and everything else in the emitter is untouched.
        tail = post + ["9:  j     9b"]      # the certified tail self-loop, no report
    elif post_wait:
        # ---- post-submit wait commit -------------------------------------------------
        # Two entries: pw_complete (the last poll completed) and pw_abort (the idle guard
        # proved that nothing ever started).  Both write the SAME 52-word block, so the
        # verdict lives in the block (status 4 / 6, commit kind 2), never in the report
        # write: PC+0x60 = 1 below says "the block was delivered", not "the math is right".
        # The completion path falls out of the body into the mailbox anchor; the idle-abort
        # path jumps to the same anchor label, so a6 is set exactly once, in one place.
        tail = ["pw_entry:",
                "    lw    %s, %d(%s)" % (R_T2, PSW_STATUS, R_SCR),   # 4 = done, 6 = idle
                "    li    %s, %d" % (R_T1, RET_CODE),
                                "    sw    %s, 12(%s)" % (R_T1, R_MBOX),       # 0x1c
                "    li    %s, %d" % (R_T1, DONE_MAGIC),
                                "    sw    %s, 16(%s)" % (R_T1, R_MBOX)]       # 0x20
        tail += post + ["    jal   ra, pw_block"]  # fills the block, samples 0x2c, step pin
        tail += ["    li    %s, 1" % R_T1,
                 "    sw    %s, 96(%s)" % (R_T1, R_PC),         # PC+0x60 = 1
                 "4:  j     4b"]
        psw_diag_block(npoll, diag_out_bytes, tail, out_reg)
    elif diagnose:
        # ---- diagnostic epilogue -------------------------------------------------
        # Distinguishes "reached the report path" from "computed successfully".  The output
        # tensor is overwritten with the scratch block, so this run is NOT a numeric test.
        tail = ["    # ---- diagnostic epilogue: gate value, then reason code ----",
                "    lw    %s, 28(%s)" % (R_T1, R_MBOX),
                "    sw    %s, %d(%s)" % (R_T1, SC["raw_gate"], R_SCR),
                "    li    %s, %d" % (R_T1, RET_CODE),
                                "    sw    %s, 12(%s)" % (R_T1, R_MBOX),       # 0x1c (image-relative)
                "    li    %s, %d" % (R_T1, DONE_MAGIC),
                                "    sw    %s, 16(%s)" % (R_T1, R_MBOX)]       # 0x20 (image-relative)
        tail += post + [
                # SECOND sample of 0x2C, taken AFTER the mailbox writes -- the vendor reads
                # it at exactly this point.  pre-mailbox sample stays in raw_gate (C-68).
                "    lw    %s, 28(%s)" % (R_T1, R_MBOX),
                "    sw    %s, %d(%s)" % (R_T1, SC["zero"], R_SCR),
                "    li    %s, 4" % R_T1,
                "    sw    %s, %d(%s)" % (R_T1, SC["reason"], R_SCR),   # 4 = report path",
                "    li    %s, %d" % (R_T1, SCR_MARK),
                "    sw    %s, %d(%s)" % (R_T1, SC["mark"], R_SCR),
                "6:  # ---- dump the whole scratch block into the output tensor ----"]
        for i in range(SC_NWORDS_TOTAL):
            tail += ["    lw    %s, %d(%s)" % (R_T0, 4 * i, R_SCR),
                     "    sw    %s, %d(%s)" % (R_T0, 4 * i, out_reg)]
        tail += ["    # Report completion UNCONDITIONALLY as a *diagnostic* carrier: the only",
                 "    # verified host readback path needs the completion report, so a fault or",
                 "    # limit exit that stayed silent could never be seen.  The reason code in",
                 "    # the dumped block says what happened; reason != 4 is NOT a computed result.",
                 "    li    %s, 1" % R_T1,
                 "    sw    %s, 96(%s)" % (R_T1, R_PC),       # PC+0x60 = 1 (diagnostic)
                 "7:  j     7b"]
    else:
        tail = ["    # ---- mailbox epilogue: report status, then gate on 0x2C bit0 ----",
                "    li    %s, %d" % (R_T1, RET_CODE),
                                "    sw    %s, 12(%s)" % (R_T1, R_MBOX),       # 0x1c (image-relative)
                "    li    %s, %d" % (R_T1, DONE_MAGIC),
                                "    sw    %s, 16(%s)" % (R_T1, R_MBOX)]       # 0x20 (image-relative)
        tail += post + ["    lw    %s, 28(%s)" % (R_T1, R_MBOX)]       # read 0x2c ONCE
        if gate:
            tail += ["    andi  %s, %s, 1" % (R_T1, R_T1),
                     "    beqz  %s, 3f" % R_T1]
        tail += ["    li    %s, 1" % R_T1,
                 "    sw    %s, 96(%s)" % (R_T1, R_PC),       # PC+0x60 = 1
                 "3:  j     3b"]
    # ---- mailbox anchor: pc comes from the ASSEMBLED BYTES, never from counting lines ----
    # Pass 1 assembles the whole program with a placeholder delta, then the anchor's real pc
    # is located in those bytes (`auipc` is always decodable).  Instruction sizes cannot
    # change between the passes (norvc, fixed-width branch formats), so the final build puts
    # the same instruction at the same pc.  This is what a source-line count got wrong twice
    # (U-23 and the +4 mailbox bias).
    def _with_anchor(tl: list, anchor_pc: int, label: str = None) -> list:
        _d = (MAILBOX_SUB - anchor_pc) & 0xFFFFFFFF
        _mh = ((_d + 0x800) >> 12) & 0xFFFFF
        _ml = _d - ((_mh << 12) & 0xFFFFFFFF)
        _ml = ((_ml & 0xFFF) ^ 0x800) - 0x800
        return (["%s:" % label] if label else []) + [
                "    # ---- mailbox base, image-relative: a6 = image_base + %#x ----" % MAILBOX_SUB,
                "    auipc %s, 0" % R_MBOX,
                "    lui   %s, %d" % (R_T0, _mh),
                "    addi  %s, %s, %d" % (R_T0, R_T0, _ml),
                "    add   %s, %s, %s" % (R_MBOX, R_MBOX, R_T0)] + tl

    _alabel = "pw_anchor" if post_wait else None
    lines = head + body + _with_anchor(tail, code_sub, _alabel)
    prog0 = assemble("\n".join(lines) + "\n", code_sub)
    _has_payload = bool(payload_used and emit_payload and payload_sub and payload)
    _end0 = payload_sub if _has_payload else code_sub + len(prog0)
    tail_pc = find_pcrel_anchor(prog0, code_sub, _end0, R_MBOX)
    if not tail_pc:
        raise SystemExit("cannot locate the mailbox anchor in the assembled bytes")
    lines = head + body + _with_anchor(tail, tail_pc, _alabel)
    prog1 = assemble("\n".join(lines) + "\n", code_sub)
    if find_pcrel_anchor(prog1, code_sub, _end0, R_MBOX) != tail_pc:
        raise SystemExit("mailbox anchor moved between the two build passes")

    # The expected tail pc is derived from the *assembled bytes* in main(): counting source
    # lines is wrong because the assembler expands `li` (and friends) into more instructions
    # (reviewer R4 P2-1; a source count was 13 instructions short here).
    if _has_payload:
        lines += ["    .org %d" % payload_sub]
        for i in range(0, len(payload), 8):
            lines.append("    .word " + ", ".join("0x%08x" % w for w in payload[i:i + 8]))
    asm = "\n".join(lines) + "\n"
    return asm, nw, len(payload) * 4, tail_pc


def assemble(asm: str, code_sub: int) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        s, o, b = (os.path.join(td, n) for n in ("p.s", "p.o", "p.bin"))
        open(s, "w").write(asm)
        import subprocess
        subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v",
                        "-filetype=obj", s, "-o", o], check=True, capture_output=True)
        subprocess.run(["llvm-objcopy-16", "-O", "binary", "--only-section=.text",
                        o, b], check=True, capture_output=True)
        blob = open(b, "rb").read()
        if any(blob[:code_sub]):
            raise SystemExit("unexpected non-zero padding before .org")
        return blob[code_sub:]


def find_code_sub(blob: bytes, sub: int, need: int, floor: int = 0x1000) -> int:
    """Lowest 4-aligned sub-container offset inside a zero run long enough for the program.

    `floor` keeps the code away from the boot header and the exec_params block at the very
    bottom of the sub-image, which are runtime-filled and only look zero in the file.
    The runtime RAM slots (sub 0x1f090 for this container) are also zero in the file, so a
    candidate placement is additionally required to end before the first slot address.
    """
    data = blob[sub:]
    runs, run, st = [], 0, 0
    for i, byte in enumerate(data):
        if byte == 0:
            if run == 0:
                st = i
            run += 1
        else:
            if run:
                runs.append((st, run))
            run = 0
    if run:
        runs.append((st, run))
    for st, ln in runs:
        a = (st + 3) & ~3
        if a < floor or a + need > st + ln:
            continue
        return a
    raise SystemExit("no zero run of %d bytes found (largest %d)"
                     % (need, max((r[1] for r in runs), default=0)))


def prefix_words_through_poll(trace: dict, k: int) -> int:
    """Number of flattened device words written before the k-th poll (inclusive)."""
    n, polls = 0, 0
    for t in trace["trace"]:
        if t["kind"] == "poll":
            polls += 1
            if polls >= k:
                return n
        elif t["kind"] in ("v", "v16"):
            n += len(t["words"])
        elif t["kind"] in ("w", "w16"):
            n += 1
    return n


# architectural register numbers -> ABI names.  NOTE: capstone's RISC-V register IDs are
# arch+1 (reg_name(16) == "a5", reg_name(17) == "a6"), so an OP-V `rd` field must NOT be fed
# to md.reg_name(): doing so silently invalidated the wrong register (found by a unit test
# for reviewer R41 P2-3).
_ABI_NAMES = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
              "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7",
              "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
              "t3", "t4", "t5", "t6"]

_STORE_MNEMONICS = {"sw", "sh", "sb", "sd", "sq", "fsw", "fsd", "fsq", "vsw"}
# control transfers that never write a GPR (jal/jalr are NOT here: they write rd = ra)
_BRANCH_MNEMONICS = {"beq", "bne", "blt", "bge", "bltu", "bgeu", "beqz", "bnez", "blez",
                     "bgez", "bltz", "bgtz", "bgt", "ble", "bgtu", "bleu", "j", "jr", "ret"}


def _opv_int_writes(word: int) -> set:
    """Integer registers an OP-V word (opcode 0x57) can write, or None if it is not OP-V.

    capstone 5 cannot decode the V extension, so the certification walk has to account for
    these words itself instead of stopping at them.  Only `vsetvli/vsetivli/vsetvl`
    (funct3 = 111) and `vmv.x.s`/`vfmv.f.s` (funct6 = 010000, funct3 = 010) write an
    INTEGER register; every other OP-V form writes vector registers only.  This is a
    whitelist for exactly the forms the emitter produces -- anything else must fail closed.
    """
    if word & 0x7F != 0x57:
        return None
    funct3 = (word >> 12) & 0x7
    funct6 = (word >> 26) & 0x3F
    if funct3 == 0b111 or (funct6 == 0b010000 and funct3 == 0b010):
        return {(word >> 7) & 0x1F}
    return set()


def find_pcrel_anchor(prog: bytes, code_sub: int, code_end: int, reg: str) -> int:
    """pc of the single `auipc <reg>, 0` in [code_sub, code_end), located from the BYTES.

    The anchor's pc must never come from counting source lines (U-23 and the +4 mailbox
    bias).  `auipc` is always capstone-decodable, so scanning 4-byte-aligned words finds the
    real placement even where the surrounding stream contains data or vector instructions.
    Returns 0 when there is not exactly one.
    """
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    hits = []
    for pc in range(code_sub, code_end, 4):
        off = pc - code_sub
        insn = next(md.disasm(prog[off:off + 4], pc), None)
        if insn is None or insn.size != 4 or insn.mnemonic != "auipc":
            continue
        if md.reg_name(insn.operands[0].reg) == reg and insn.operands[1].imm == 0:
            hits.append(pc)
    return hits[0] if len(hits) == 1 else 0


def pcrel_anchors(prog: bytes, code_sub: int, code_end: int = None,
                  start_pc: int = None) -> dict:
    """Value of every register as `coef*image_base + const`, derived from the emitted bytes.

    Three ways a checker like this silently certifies a wrong pointer (reviewer R41 P2-3):
      * keeping an address through an operation with an UNKNOWN operand -- `add a6, a6, a1`
        with a1 unknown must invalidate a6, not preserve it;
      * decoding only a prefix -- capstone stops at the first undecodable word, so a later
        `addi a6, a6, 4` past that point would never be seen;
      * trusting a `regs_access()` result for an instruction it could not decode at all.
    So this walks EVERY 4-byte word in [code_sub, code_end) (`code_end` defaults to the end
    of `prog`; vector payload sections must be excluded by the caller), treats an unknown
    operand as destruction, and returns {} -- "nothing certified" -- on any word it cannot
    account for.
    """
    import capstone
    code_end = code_sub + len(prog) if code_end is None else code_end
    if code_end < code_sub or (code_end - code_sub) % 4:
        return {}
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    regs = {"zero": (0, 0)}
    pc = code_sub if start_pc is None else start_pc
    while pc < code_end:
        off = pc - code_sub
        if off + 4 > len(prog):
            return {}                       # code_end points past the bytes we have
        word = int.from_bytes(prog[off:off + 4], "little")
        insn = next(md.disasm(prog[off:off + 4], pc), None)
        if insn is None or insn.size != 4:
            writes = _opv_int_writes(word)
            if writes is None:
                return {}                   # undecodable and not a known OP-V form
            for r in writes:
                regs[_ABI_NAMES[r]] = None
            pc += 4
            continue
        mn, ops = insn.mnemonic, insn.operands
        rn = md.reg_name
        if mn == "auipc":
            regs[rn(ops[0].reg)] = (1, (pc + ops[1].imm) & 0xFFFFFFFF)
        elif mn == "lui":
            regs[rn(ops[0].reg)] = (0, (ops[1].imm << 12) & 0xFFFFFFFF)
        elif mn == "addi":
            v = regs.get(rn(ops[1].reg))
            regs[rn(ops[0].reg)] = ((v[0], (v[1] + ops[2].imm) & 0xFFFFFFFF) if v else None)
        elif mn in ("add", "sub"):
            a, b = regs.get(rn(ops[1].reg)), regs.get(rn(ops[2].reg))
            d = rn(ops[0].reg)
            if a and b and a[0] + b[0] == 1:
                k = a[1] + b[1] if mn == "add" else a[1] - b[1]
                regs[d] = (a[0] + b[0], k & 0xFFFFFFFF)
            else:
                regs[d] = None              # any unknown operand destroys the pointer
        elif mn == "mv":
            regs[rn(ops[0].reg)] = regs.get(rn(ops[1].reg))
        elif mn == "nop":
            pass
        elif mn in _STORE_MNEMONICS or mn.startswith("vs"):
            pass                            # stores write memory / vector regs, never a GPR
        elif mn in _BRANCH_MNEMONICS:
            pass                            # branches compare, they do not write
        elif mn == "jal":
            # capstone prints the rd-less form as one operand (rd = ra), so a jal ra,sub call
            # site appears as a bare target.  More operands means rd, target: either way the
            # destination cannot hold a pointer any more.  normal.S calls a subroutine the
            # same way, so this form is device-proven.
            if len(ops) == 1:
                regs["ra"] = None
            else:
                regs[rn(ops[0].reg)] = None
        else:
            try:
                _, written = insn.regs_access()
            except Exception:
                # capstone 5 raises on many plain loads/stores with a memory operand, so an
                # unmodelled instruction is handled by destroying its destination (fail
                # closed): operand 0 is the destination for every remaining R/I/load form.
                if ops and ops[0].type == capstone.riscv.RISCV_OP_REG:
                    regs[md.reg_name(ops[0].reg)] = None
                else:
                    return {}               # cannot even tell which register: certify nothing
            else:
                for r in written:
                    regs[md.reg_name(r)] = None
        pc += 4
    return {k: v for k, v in regs.items() if v}
def parse_verify_slots(text: str) -> dict:
    """'0x10=0x6660000,0x88=0x4440000' -> {0x10: 0x6660000, ...}, offsets from exec_params."""
    out = {}
    if not text:
        return out
    for item in str(text).split(","):
        off, val = item.split("=", 1)
        out[int(off, 0)] = int(val, 0)
    return out


def verify(prog: bytes, blob: bytes, trace: dict, code_sub: int,
           expect_extra=None, code_end=None, expect_tail=None, info=None,
           prefix_words=None, csr_seq=None, drop_addrs=None, slot_model=None) -> list[str]:
    """Emulate our program and diff its device-write stream against the vendor trace."""
    sub = trace["header"]["sub_base"]
    image = bytearray(blob[sub:]) + bytearray(0x40000)
    image[code_sub:code_sub + len(prog)] = prog
    start, end = code_sub, code_sub + len(prog)
    tmpdir = tempfile.mkdtemp()
    text = base.disassemble_llvm(bytes(image[start:end]), start, tmpdir)
    insns, _ = base.parse_llvm(text)
    decoded = {i["pc"]: i for i in insns}
    e = emu.Emu(bytes(image), code_sub, 4_000_000, decoded)
    if csr_seq:
        e.csr_done_seq = list(csr_seq)     # the contract needs a status sequence to advance
    ep = trace["header"]["exec_params_sub"]
    e.dev.update({0x0004: 0x00030067, ep + 0x00: 0x45584D44, ep + 0x04: 0x00000000,
                  ep + 0x08: 0x01110000, ep + 0x50: 0x00000001,
                  ep + 0x88: 0x02220000, ep + 0x90: 0x03330000, ep + 0x10: 0x04440000})
    if slot_model:
        # the plan's pointer words are slot-relative, so the verification device model must
        # carry the same slot sentinels the trace was taken with; --verify-slots supplies them
        e.dev.update({ep + off: val for off, val in slot_model.items()})
    prev, same = None, 0
    while e.steps < 4_000_000:
        if not e.step():
            break
        if e.pc == prev:
            same += 1
            if same > 3:
                break
        else:
            same = 0
        prev = e.pc
    def flatten(events):
        """Expand vector stores into per-element writes so both streams are comparable.

        The vendor writes each register group with one `vse32.v`; we cannot (a table-driven
        vector load/store program hung on the hardware, U-10), so we write the same words one
        at a time.  What must match is the sequence of (address, value) the device sees --
        element by element, in order, INCLUDING repeated writes to the same address (the LUT
        window of the SiLU program is rewritten thousands of times, and dropping or
        coalescing a repeat would hide a real ordering difference).

        Both sides use this one function: the trace side supplies kinds `v`/`v16`/`w`/`w16`,
        the emulated side adds the e16 bursts as `v16` (rk1828_emulate.vse16.v) and the
        scalar halfword stores as plain `w` with a 16-bit value.
        """
        out = []
        for t in events:
            if t["kind"] == "v":
                for k, w in enumerate(t["words"]):
                    out.append((t["addr"] + 4 * k, w & 0xFFFFFFFF))
            elif t["kind"] == "v16":
                for k, w in enumerate(t["words"]):
                    out.append((t["addr"] + 2 * k, w & 0xFFFF))
            elif t["kind"] == "w16":
                out.append((t["addr"], t["value"] & 0xFFFF))
            elif t["kind"] == "w":
                out.append((t["addr"], t["value"] & 0xFFFFFFFF))
        return out

    # Termination must be certified: a program that emits the right writes and then jumps
    # into undecoded memory, hits an unknown instruction, runs out of budget or spins
    # somewhere unintended must FAIL (reviewer R3 P2-A).  The only accepted end state is
    # the intended tail self-loop, inside the code region, reached within budget.
    limit = 4_000_000
    end = code_end if code_end is not None else code_sub + len(prog)
    problems = []
    if e.status != "ok":
        problems.append("non-ok termination: status=%s at %s" % (e.status, hex(e.pc)))
    if e.steps >= limit:
        problems.append("execution budget exhausted (%d steps)" % e.steps)
    if not (code_sub <= e.pc < end):
        problems.append("exit pc %s outside the code region [0x%x,0x%x)"
                        % (hex(e.pc), code_sub, end))
    # The tail must be the intended `j .` self-loop.  Comparing against a computed address is
    # brittle when the assembler pads the code to the payload alignment, so verify the actual
    # encoded instruction at the exit pc instead: bytes 6f 00 00 00 == `j .`.
    off = e.pc - code_sub
    is_self_loop = (0 <= off <= len(prog) - 4
                    and prog[off:off + 4] == b"\x6f\x00\x00\x00")
    if not is_self_loop:
        problems.append("exit pc %s is not a `j .` self-loop inside the code (tail was 0x%x)"
                        % (hex(e.pc), expect_tail if expect_tail is not None else 0))
    if info is not None:
        info.update({"exit_pc": hex(e.pc), "expected_tail_pc": hex(expect_tail)
                     if expect_tail is not None else None,
                     "termination_status": e.status, "steps": e.steps,
                     "code_lo": hex(code_sub), "code_hi": hex(end)})
    ours = flatten([t for t in e.trace if t["kind"] in ("w", "v") + V16_KINDS])
    if drop_addrs:
        # the post-submit build owns the vendor fault action because its input trace never
        # took that branch; those two constant words are then not part of the replayed stream
        ours = [w for w in ours if w[0] not in drop_addrs]
    theirs = flatten([t for t in trace["trace"] if t["kind"] in ("w", "v") + V16_KINDS])
    if prefix_words is not None:
        # a prefix-truncated build is only required to reproduce the first N words
        theirs = theirs[:prefix_words]
    if expect_extra:
        # the vendor trace ends in its gate spin and therefore never reports completion;
        # a diagnostic build that reports unconditionally adds exactly this one write
        theirs = theirs + list(expect_extra)
    if len(ours) != len(theirs):
        problems.append("word-write count differs: ours %d vs vendor %d" % (len(ours), len(theirs)))
    for i, (a, b) in enumerate(zip(ours, theirs)):
        if a[0] != b[0]:
            problems.append("#%d addr 0x%08x vs 0x%08x" % (i, a[0], b[0]))
        if a[1] != b[1]:
            problems.append("#%d value 0x%08x vs 0x%08x" % (i, a[1], b[1]))
        if len(problems) > 20:
            problems.append("... truncated")
            break
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--code-sub", default=None, help="override; default = first zero run")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--vector", action="store_true",
                    help="write each register group with one vle32.v/vse32.v burst instead of "
                         "32/4/28 individual sw (the vendor's own form)")
    ap.add_argument("--diagnose", action="store_true",
                    help="DIAGNOSTIC build: bounded polls, stage/raw-CSR/iteration/exit-reason "
                         "in a scratch block dumped into the output tensor. This run reports "
                         "that the report path was reached, NOT that the math is correct.")
    ap.add_argument("--branch-too", action="store_true",
                    help="diagnose composition (U-22): the poll ALSO performs the vendor "
                         "fault writes so their effect on the 0x2C gate can be measured")
    ap.add_argument("--runtime-branch", action="store_true",
                    help="poll emits the vendor fault branch (PC+0x40/PC+0x804) from RUNTIME "
                         "state; the trace must not contain those writes")
    ap.add_argument("--poll-simple", action="store_true",
                    help="poll = read/mask/branch only; use when the trace already contains "
                         "the vendor fault-path writes (PC+0x40 / PC+0x804) inline")
    ap.add_argument("--stop-after-poll", type=int, default=0,
                    help="diagnostic only: stop submitting after the N-th poll (prefix "
                         "truncation). The vendor write order up to that point is unchanged.")
    ap.add_argument("--verify-slots", default=None,
                    help="verification only (never changes the emitted bytes): slot sentinels "
                         "for the self-check's device model, as offsets from exec_params, e.g. "
                         "'0x10=0x6660000,0x88=0x4440000,0x90=0x5550000'.  A trace whose "
                         "pointer words are slot-relative can only be reproduced by a verify "
                         "model that assigns the slot values that trace was taken with.  "
                         "rk1828_plan_elementwise.py prints the value to pass as "
                         "rewrite.emitter_hint")
    ap.add_argument("--out-slot", type=int, default=1, choices=(1, 2),
                    help="which io slot holds the output tensor (default 1 = io_addr1, the "
                         "single-input container's [input, output] order).  A two-input "
                         "container is [x, y, out], so its output is io_addr2 and the caller "
                         "passes 2; the diagnostic block base of --post-submit-wait moves "
                         "with it.  Costs the const slot's register, so a trace with "
                         "const_addr words is refused.  The emitted bytes of the default "
                         "path do not change")
    ap.add_argument("--no-mailbox-tail", action="store_true",
                    help="replay-only build: emit NO completion record at all (no 0x1c/0x20 "
                         "mailbox pair, no 0x2c gate read, no PC+0x60 report) and end in the "
                         "tail self-loop.  Needed for a trace whose program writes none -- the "
                         "vendor's elementwise (relu/mul/add) programs end after their last "
                         "poll.  The emitted write stream is then exactly the trace's, which is "
                         "what the self-check compares.  Default off: the emitted bytes of the "
                         "default path do not change")
    ap.add_argument("--no-gate", action="store_true",
                    help="report completion unconditionally (DIAGNOSTIC ONLY: this is a "
                         "deliberate deviation from the vendor protocol, see PREDICTION-E1b)")
    ap.add_argument("--post-submit-wait", action="store_true",
                    help="emit the post-submit wait contract of specs/rv32-e43-admission.md "
                         "(= the bytes of results/2026-11-30-post-submit-device/normal.S): "
                         "poll0 may accept a zero sample, poll1..N complete only on a non-zero "
                         "non-busy sample, the input padding words 9000/9004/9008 control the "
                         "idle budget / CPU delay / snapshot, and the verdict is a 52-word "
                         "diagnostic block at io_addr1 + logical output bytes.  This build "
                         "REPORTS UNCONDITIONALLY (diagnostic carrier): status 4 in the block "
                         "means completed, 6 means only-zero-samples idle termination.")
    ap.add_argument("--lutext", action="store_true",
                    help="accept the 16-bit element trace kinds 'v16' (one vle16.v + vse16.v "
                         "burst of halfwords per event) and 'w16' (one scalar halfword store, "
                         "sh).  The vendor's SiLU LUT program writes its table that way.  "
                         "Without this flag such an event is a hard error and the program is "
                         "byte-identical to the previous build.")
    ap.add_argument("--input-capacity", type=int, default=None,
                    help="--post-submit-wait only: bytes of the PADDED input tensor.  The three "
                         "control words (idle budget / first-poll delay / snapshot threshold) are "
                         "its last 12 bytes, i.e. capacity-216/-212/-208 -- 9000/9004/9008 for "
                         "the 9216 B tensor this default came from.  A larger input moves them; "
                         "keeping 9000 would read the budget out of the tensor data.")
    ap.add_argument("--input-logical", type=int, default=None,
                    help="--post-submit-wait only: bytes of REAL input data at the start of the "
                         "tensor.  The control triple must start at or after this offset, "
                         "otherwise the program would read its idle budget from the data.")
    ap.add_argument("--diag-out-bytes", type=int, default=None,
                    help="--post-submit-wait only: bytes of LOGICAL output before the "
                         "diagnostic block.  The trace carries no tensor sizes, so this is "
                         "geometry input like --code-sub, never a default.")
    a = ap.parse_args()
    trace = json.load(open(a.trace))
    blob = bytearray(open(a.model, "rb").read())
    sub = trace["header"]["sub_base"]

    if a.post_submit_wait:
        for _flag, _name in ((a.diagnose, "--diagnose"), (a.poll_simple, "--poll-simple"),
                             (a.runtime_branch, "--runtime-branch"),
                             (a.branch_too, "--branch-too"),
                             (a.stop_after_poll, "--stop-after-poll")):
            if _flag:
                raise SystemExit("--post-submit-wait cannot be combined with %s" % _name)
        if a.diag_out_bytes is None:
            raise SystemExit("--post-submit-wait needs --diag-out-bytes: the trace carries no "
                             "tensor sizes, so the diagnostic block offset cannot be derived")
    if a.no_mailbox_tail:
        for _flag, _name in ((a.post_submit_wait, "--post-submit-wait"), (a.diagnose,
                             "--diagnose"), (a.no_gate, "--no-gate")):
            if _flag:
                raise SystemExit("--no-mailbox-tail writes no completion record, so it cannot "
                                 "be combined with %s (which exists to write one)" % _name)
    pw = {"post_wait": a.post_submit_wait, "diag_out_bytes": a.diag_out_bytes or 0,
          "input_capacity": a.input_capacity or 0, "input_logical": a.input_logical or 0,
          "no_mailbox_tail": a.no_mailbox_tail, "out_slot": a.out_slot}
    if a.input_logical and not a.input_capacity:
        raise SystemExit("--input-logical needs --input-capacity")
    in_capacity = a.input_capacity or DEFAULT_INPUT_CAPACITY
    in_ctl = psw_ctl_offsets(in_capacity)

    gate = not a.no_gate
    payload_sub = None
    scratch_sub = 0
    pay = bool(a.vector or a.lutext)     # the image payload (e32 groups and/or e16 LUT halfwords)
    if pay:
        # payload lives immediately after the code, so the code size must be known first:
        # pass 1 emits no payload, pass 2 places it on the next 8-byte boundary.
        asm1, nw1, _, _ = build(trace, 0x0, gate=gate, vector=a.vector, emit_payload=False,
                                scratch_sub=0x3000, diagnose=a.diagnose, stop_after_poll=a.stop_after_poll,
                                poll_simple=a.poll_simple, lutext=a.lutext,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        est = 4 * asm1.count("\n") + 64
        code_sub = (int(a.code_sub, 0) if a.code_sub
                    else find_code_sub(bytes(blob), sub, est + 2048))
        # pass 1 must include the scratch-pointer block, otherwise .org for the payload
        # would land before the end of the real code (llvm rejects a backwards .org)
        asm1, _, _, _ = build(trace, code_sub, gate=gate, vector=a.vector, emit_payload=False,
                              scratch_sub=code_sub + 0x3000, diagnose=a.diagnose, stop_after_poll=a.stop_after_poll,
                                poll_simple=a.poll_simple, lutext=a.lutext,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        code_len = len(assemble(asm1, code_sub))
        payload_sub = (code_sub + code_len + 7) & ~7
        asm, nwrites, plen, build_anchor = build(trace, code_sub, gate=gate, vector=a.vector,
                                            payload_sub=payload_sub,
                                            scratch_sub=code_sub + 0x3000,
                                            diagnose=a.diagnose, stop_after_poll=a.stop_after_poll,
                                poll_simple=a.poll_simple, lutext=a.lutext,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        prog = assemble(asm, code_sub)
        if any(blob[sub + code_sub:sub + code_sub + len(prog)]):
            raise SystemExit("target region (code+payload) is not zero-filled")
    else:
        est = 4 * build(trace, 0x0, gate=gate, scratch_sub=0x3000,
                        diagnose=a.diagnose, stop_after_poll=a.stop_after_poll,
                                poll_simple=a.poll_simple,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)[0].count("\n") + 128
        code_sub = int(a.code_sub, 0) if a.code_sub else find_code_sub(bytes(blob), sub, est)
        asm, nwrites, _, build_anchor = build(trace, code_sub, gate=gate,
                                         scratch_sub=code_sub + 0x3000, diagnose=a.diagnose, stop_after_poll=a.stop_after_poll,
                                poll_simple=a.poll_simple,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        prog = assemble(asm, code_sub)

    scratch_sub = code_sub + 0x3000
    npoll_used = sum(1 for ev in trace["trace"] if ev.get("kind") == "poll")
    fault_owned_used = any(ev.get("kind") == "w"
                           and ev.get("addr") in (0xFFF00040, 0xFFF00804)
                           for ev in trace["trace"])
    nscr = PSW_NWORDS if a.post_submit_wait else SC_NWORDS_TOTAL
    if scratch_sub + 4 * nscr > len(blob) - sub:
        raise SystemExit("diagnostic scratch region 0x%x is past the image" % scratch_sub)
    if code_sub + len(prog) > scratch_sub:
        raise SystemExit("program (0x%x..0x%x) would run into the scratch block at 0x%x"
                         % (code_sub, code_sub + len(prog), scratch_sub))
    if any(blob[sub + scratch_sub:sub + scratch_sub + 4 * nscr]):
        raise SystemExit("diagnostic scratch region 0x%x is not zero-filled" % scratch_sub)
    if not a.no_verify:
        pass
    # expected tail self-loop pc, from the assembled layout (code bytes only).  In a vector
    # build the payload starts on the next 8-byte boundary, so payload_sub - code_sub can
    # include up to 4 bytes of alignment padding; the certification window and the tail pc
    # must use the ASSEMBLED CODE LENGTH instead, or the walk stops on that zero word.
    code_bytes = code_len if (pay and payload_sub) else len(prog)
    if code_bytes < 4 or code_bytes % 4:
        raise SystemExit("implausible code size 0x%x" % code_bytes)
    tail_pc = code_sub + code_bytes - 4
    # The self-check must run before anything is written and before any "pass" is recorded.
    # (An earlier revision defined verify() but never called it while still recording
    # "pass" -- reviewer round 2, P2-1.  A record may only say "pass" if this ran.)
    self_check = "skipped (--no-verify)"
    if not a.no_verify:
        if pay and payload_sub:
            code_end = code_sub + code_bytes
        else:
            code_end = code_sub + len(prog)   # scalar build: prog is code only
        exit_info = {}
        problems = verify(prog, bytes(blob), trace, code_sub,
                          expect_extra=None if a.no_mailbox_tail else
                          ([(0xFFF00060, 1)]
                           if (a.no_gate or a.diagnose or a.post_submit_wait) else None),
                          code_end=code_end, expect_tail=tail_pc, info=exit_info,
                          prefix_words=(prefix_words_through_poll(trace, a.stop_after_poll)
                                        if a.stop_after_poll else None),
                          csr_seq=([0, PSW_DONE_SAMPLE] if a.post_submit_wait else None),
                          drop_addrs=({0xFFF00040, 0xFFF00804}
                                      if (a.post_submit_wait and not fault_owned_used)
                                      else None),
                          slot_model=parse_verify_slots(a.verify_slots))
        # every pc-relative pointer must land where the vendor form puts it, checked on
        # the emitted bytes: a6 (mailbox) = image_base+0x10, a0 (exec_params) = +ep_sub
        want = {R_MBOX: (1, MAILBOX_SUB)}
        if not scratch_sub:
            # whenever a scratch block is used, a0 is later reused as the scratch pointer, so
            # its final value is legitimately not exec_params; a6 is always checked
            want[R_EP] = (1, trace["header"]["exec_params_sub"])
        anchor_pc = find_pcrel_anchor(prog, code_sub, code_end, R_MBOX)
        if not anchor_pc:
            problems.append("no unique `auipc %s, 0` in the code region (found none or several)"
                            % R_MBOX)
        elif build_anchor and anchor_pc != build_anchor:
            problems.append("anchored at 0x%x in the bytes but the assembled prefix length "
                            "says 0x%x" % (anchor_pc, build_anchor))
        got = pcrel_anchors(prog, code_sub, code_end, anchor_pc or code_sub)
        if not got:
            problems.append("anchor certification failed: the emitted bytes could not be "
                            "decoded contiguously in full (unknown operand or truncation)")
        for reg, exp in want.items():
            if got.get(reg) != exp:
                problems.append("%s = %s, expected image_base+%#x (from bytes)"
                                % (reg, got.get(reg), exp[1]))
        if problems:
            print("SELF-CHECK FAILED (nothing written):")
            for pr in problems:
                print("  " + pr)
            return 2
        self_check = "pass"

    off = sub + code_sub
    blob[off:off + len(prog)] = prog
    magic = bytes(blob).find(b"NNRV")
    ent_base = magic - sub
    old = struct.unpack_from("<I", blob, magic + 0x08)[0]
    struct.pack_into("<I", blob, magic + 0x08, code_sub - ent_base)   # entry is magic-relative
    open(a.out, "wb").write(bytes(blob))
    rec = {"trace": os.path.abspath(a.trace), "model": os.path.abspath(a.model),
           "out": os.path.abspath(a.out),
           "code_sub": hex(code_sub), "code_file": hex(off),
           "program_bytes": len(prog), "device_writes": nwrites,
           "entry": {"old": hex(old), "new": hex(code_sub - ent_base),
                     "new_sub": hex(code_sub), "entry_base": hex(ent_base)},
           "self_check": self_check,
           "self_check_exit": exit_info if not a.no_verify else None,
           "expected_tail_pc": hex(tail_pc),
           "scratch_sub": hex(scratch_sub) if scratch_sub else None,
           "gate": ("post-submit wait: report unconditional, verdict in the diagnostic block"
                    if a.post_submit_wait else
                    ("vendor (0x2c bit0)" if not a.no_gate else "DISABLED (diagnostic)")),
           "group_write": ("vle32.v/vse32.v burst" if a.vector else "individual sw")
           + (" + vle16.v/vse16.v e16 bursts" if a.lutext else ""),
           "lutext": bool(a.lutext),
           "diagnose": bool(a.diagnose),
           "post_submit_wait": bool(a.post_submit_wait),
           "no_mailbox_tail": bool(a.no_mailbox_tail),
           "out_slot": a.out_slot,
           "post_submit_wait_layout": ({
               "diag_out_bytes": a.diag_out_bytes,
               "out_slot": a.out_slot,
               "diag_base_register": R_IO1 if a.out_slot == 1 else R_IO2,
               "diag_block_bytes": DIAG_BYTES, "diag_block_words": DIAG_NWORDS,
               "poison_bytes": DIAG_POISON_BYTES, "poison_word": hex(DIAG_POISON),
               "npoll": npoll_used, "offsets": DIAG_W,
               "input_control_offsets": {"idle_budget": in_ctl[0],
                                         "first_delay": in_ctl[1],
                                         "snapshot_threshold": in_ctl[2]},
               "input_capacity": in_capacity,
               "input_logical": a.input_logical or 0,
               "input_control_base": in_ctl[0],
               "scratch_words": {k: v for k, v in (
                   ("slots", PSW_SLOTS), ("n_poll", PSW_NPOLL), ("budget", PSW_BUDGET),
                   ("snapshot", PSW_SNAPSHOT), ("captured", PSW_CAPTURED),
                   ("threshold", PSW_THRESH), ("kind", PSW_KIND),
                   ("status", PSW_STATUS))},
               "completion_predicate": "raw != 0 and (raw & 0x80000300) != 0x80000000",
               "poll0": "raw == 0 accepted (pre-submit readiness)",
               "fault_writes_owned_by": "trace" if fault_owned_used else "poll",
           } if a.post_submit_wait else None),
           "stop_after_poll": a.stop_after_poll or None,
           "scratch_layout": {k: hex(v) for k, v in SC.items()} if a.diagnose else None,
           "payload_sub": hex(payload_sub) if payload_sub is not None else None,
           "source_sha256": hashlib.sha256(open(a.model, "rb").read()).hexdigest(),
           "patched_sha256": hashlib.sha256(bytes(blob)).hexdigest(),
           "asm_sha256": hashlib.sha256(asm.encode()).hexdigest()}
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print("code_sub=0x%x file=0x%x bytes=%d device_writes=%d self_check=%s"
          % (code_sub, off, len(prog), nwrites, rec["self_check"]))
    if a.post_submit_wait:
        print("post-submit wait: polls=%d diag_block=io_addr%d+%d (%dB + %dB poison) "
              "input control words %d/%d/%d (capacity %d, logical %d)"
              % (npoll_used, a.out_slot, a.diag_out_bytes, DIAG_BYTES, DIAG_POISON_BYTES,
                 in_ctl[0], in_ctl[1], in_ctl[2], in_capacity, a.input_logical or 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
