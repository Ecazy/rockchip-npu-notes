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

--verify-src (opt-in, OFF by default; verification only, never changes one emitted byte)
----------------------------------------------------------------------------------------
A *plan* names every runtime pointer as `{"src": {"slot": ..., "addend": ...}}` instead of a
literal `value` (the emission path has always accepted that form: build() turns the slot into a
load of `exec_params + {const_addr 0x08, internal_addr[core] 0x10, io_addr0 0x88, io_addr1
0x90, io_addr2 0x98}`, masked with 0x3FFFFFFF, and adds the addend at run time).  The
SELF-CHECK did not: it read `event["value"]` and therefore raised KeyError on any such write.
With --verify-src the self-check
  * resolves `{"src"}` writes from the verification device model itself -- the same masked slot
    words the emitted program reads at run time, so the two sides cannot disagree by
    construction (the model is the one set up below plus `--verify-slots`), and
  * takes the image coordinates from the DESTINATION image (origin + the measured DRAM
    exec_params) instead of the plan header, which is a claim about the container the plan was
    captured against (a 1.2.0 plan says sub_base 0x948 / exec_params 0x90; our shell image is
    0x898 / 0x80).
The default path is byte-for-byte and message-for-message what it was.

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
is not 4-byte aligned, when it leaves the MMIO window, when a group exceeds VLMAX (64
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
import rk1828_container_assemble as CSA  # noqa: E402

MASK = 0x3FFFFFFF
POLL_MASK = 0x80000300
POLL_BUSY = 0x80000000
RET_CODE = 0
DONE_MAGIC = 0xCAFFE000
OWN_BOOT = False       # --own-boot-trampoline: write nops at code_sub-16 (the boot coordinate)
SET_SP = False        # --set-sp: emulate the vendor prologue (sp = [ep+0x28] + [ep+0x2C])
DUMP_EP = 0           # --dump-exec-params N: copy exec_params[0..4N) to io1[0..4N)
DUMP_LITERAL = 0      # --dump-literal V: bytewise dump of one constant
DUMP_BASE_WORDS = 64  # dump lands after the 52-word diagnostic block (+poison)
ZERO_EP = []          # --zero-ep-fields 8,12,... byte offsets zeroed in exec_params
PROLOGUE_READS = False  # --emit-prologue-reads: replay the trace's non-0x2C `r` events
CSR_TRACE = 0           # --csr-trace N: dump the first N CSR reads after every kick, bytewise
CSR_TRACE_BURST = 0     # --csr-trace-burst N: same, N samples around the LAST descriptor burst
CSR_TRACE_BASE = 0x300  # output-tensor byte offset of the trajectory (4 B per sample)
# --csr-seq: the ORDERED sequence (entry, after every trace event, before every poll, inside
# every poll's loop).  One record per sample point, all in one pre-filled area, so the host can
# tell "this point was reached and read 0" from "never reached".  OFF by default: the emitted
# bytes of every other flag combination are untouched.
CSR_SEQ = False
CSR_SEQ_BASE = 0x220     # output-tensor byte offset of record 0 (past the 0x200 poll marker);
                         # every store is a 12-bit immediate from the io1 base, so the whole
                         # area must stay below 0x800 -- checked in build()
CSR_SEQ_REC = 20         # bytes per record: four byte slots + the tag word
CSR_SEQ_SENT = 1000      # the value the decoder treats as "never written": the INTEGER 1000
                         # in a 32-bit slot is fp16 0x03E8, a denormal the host export round-trips
                         # exactly, while a written slot holds one byte (0..255).  A NaN pattern
                         # was tried first and does NOT survive the export (it comes back as
                         # -0.0), and a 360-word pre-fill of this value was dropped by the device
                         # in the handshake window, so only E4-M's tag slots are pre-filled.
CSR_SEQ_LOG = []         # (record index, label) in emission order; main() writes it to --json
SEQ_NEXT = 0             # next record index, reset by build()
CSR_SEQ_SLOTS = 0        # records this build uses; the LAYOUT is reversed from it (see
                         # seq_record) so a sample's address does not follow its program
                         # position -- the device run of the forward layout lost exactly the
                         # records at the low end of the area, which this layout separates
                         # from "the program stopped"


def csr_dump(n: int, base: int, reg_out: str, tag: str = "") -> list:
    """Instructions that read the status CSR n times and drop each sample bytewise.

    The host readback exports fp16, so an arbitrary 32-bit sample cannot be stored as one
    value: every byte goes into its own 32-bit slot, where a small integer is an exact fp16.
    """
    lines = ["    # ---- %d status-CSR samples%s: %d B ----" % (n, tag, 4 * 4 * n)]
    for i in range(n):
        lines.append("    csrr  %s, 0x7d0" % R_T1)
        for b in range(4):
            if b:
                lines.append("    srli  %s, %s, %d" % (R_T2, R_T1, 8 * b))
            lines.append("    andi  %s, %s, 255" % (R_T2, R_T1 if b == 0 else R_T2))
            lines.append("    sw    %s, %d(%s)" % (R_T2, base + 4 * (4 * i + b), reg_out))
    return lines
def seq_record(value_reg: str, idx: int, reg_out: str, label: str) -> list:
    """One ordered record: four byte slots of `value_reg`, then the tag word `idx`.

    Same bytewise convention as csr_dump (the host read path exports fp16, so an arbitrary
    32-bit sample cannot be one slot).  The tag is what makes the sequence readable: the whole
    area is pre-filled with CSR_SEQ_SENT, so a tag that still holds the sentinel means the
    sample point was never reached, while tag == idx with zero byte slots means "reached, read 0".
    """
    base = seq_offset(idx)
    CSR_SEQ_LOG.append((idx, label))
    lines = []
    for b in range(4):
        if b:
            lines.append("    srli  %s, %s, %d" % (R_T2, value_reg, 8 * b))
        lines.append("    andi  %s, %s, 255" % (R_T2, value_reg if b == 0 else R_T2))
        lines.append("    sw    %s, %d(%s)" % (R_T2, base + 4 * b, reg_out))
    lines += ["    li    %s, %d                      # record tag" % (R_T2, idx),
              "    sw    %s, %d(%s)" % (R_T2, base + 16, reg_out)]
    return lines


def seq_offset(idx: int) -> int:
    """Byte offset of record `idx`: laid out BACKWARDS from the end of the reserved area.

    Forward layout put record 1 (the sample right after the first device write) at 0x234, and
    two device runs both left records 1..6 unwritten while record 0 and 7..27 were written.  The
    record area is the same size either way, so walking the indices backwards keeps every
    program point but moves it to a different address: a repeat of the same hole then means
    "address", and its disappearance means "program position".
    """
    return CSR_SEQ_BASE + CSR_SEQ_REC * (CSR_SEQ_SLOTS - 1 - idx)


def seq_sample(idx: int, reg_out: str, label: str, value_reg: str = None) -> list:
    """Read the status CSR (unless the caller already holds it) and record it."""
    lines = [] if value_reg else ["    csrr  %s, 0x7d0" % R_T1]
    return lines + seq_record(value_reg or R_T1, idx, reg_out, label)


def _seq_idx() -> int:
    global SEQ_NEXT
    i = SEQ_NEXT
    SEQ_NEXT += 1
    return i


def seq_count(trace: dict) -> int:
    """Records a --csr-seq build needs, known BEFORE emission (the pre-fill needs it)."""
    return (1 + len(trace["trace"])
            + 4 * sum(1 for ev in trace["trace"] if ev.get("kind") == "poll"))


def _seq_desc(ev: dict) -> str:
    k = ev.get("kind")
    if k == "poll":
        return "poll exit"
    if "words" in ev:
        return "burst %s 0x%08x (%d words)" % (k, ev["addr"], len(ev["words"]))
    if k == "r":
        return "read 0x%x" % ev["addr"]
    return "write %s 0x%08x" % (k, ev["addr"])


EP_SUB_OVERRIDE = None  # main(): exec_params offset MEASURED from the destination image
DDMA_LITERAL = None   # --ddma-literal: write this value at 0x70 instead of deriving it from 0x04
MAILBOX_ABSOLUTE = False   # --mailbox-absolute: absolute 0x1c/0x20 instead of image-relative
GATE_CLOSED_RECORD = False  # --gate-closed-record: read the closed gate word back, do not spin
POLL_LIMIT = 200_000          # bounded polling: never spin forever in a diagnostic run
# --bounded-poll: emit the bounded, reporting poll (bounded_poll_asm below) instead of the
# vendor's unbounded one.  OFF by default so every already-pinned build keeps its bytes: the
# poll of an un-flagged build is byte-for-byte what it was (tests/test_lutext_vse16,
# test_boot_trampoline, test_post_submit_wait, test_plan_elementwise all pin it).
POLL_BOUNDED = False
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
R_MBOX = "a6"      # image-relative mailbox base (image_base + MAILBOX_SUB)
MAILBOX_SUB = 0x10  # --mailbox-sub: 0x10 reaches 0x1C/0x20/0x2C, 0x00 the vendor's 0x0C/0x10/0x1C
R_SCR = "a0"          # diagnostic scratch pointer; a0 (exec_params) is dead after setup

BASE_REG = {"PC": R_PC, "CNA": R_CNA, "CORE": R_CORE, "DPU": R_DPU, "DPU_RDMA": R_DMA}
BLOCK = {"PC": 0xFFF00000, "CNA": 0xFFF01000, "CORE": 0xFFF03000,
         "DPU": 0xFFF04000, "DPU_RDMA": 0xFFF05000, "DDMA": 0xFFF02400}

# ---- the poll: bounded, and it reports ------------------------------------------------
# The vendor's poll is two unbounded spins: read the status word, keep reading while it is
# busy, and on a non-zero/non-busy sample take its fault path and spin forever.  Reproduced
# verbatim that shape costs the run its diagnosis: a poll that never sees idle leaves the
# program spinning with the completion word (PC+0x60) never written, so the host's rknn3_run
# returns -1 and the run ends as rc=255 with nothing said (results/2026-12-11-entry-exec:
# E2 and E6).  Every poll emitted below therefore carries an iteration bound, and on either
# non-idle exit (bound hit, or the vendor's fault sample) it marks the output + internal
# windows, reports completion and only then stops -- so rc says "completed and reported"
# instead of "never came back".
POLL_MARK_OFF = 0x200             # byte offset into io_addr1 / internal_addr for the marker
POLL_REASON = {1: "fault sample", 2: "bound hit"}


def fp16_bits(value: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(value)))[0]


def marker_words() -> dict:
    """reason -> one word that reads back as fp16 (900 + reason, reason) from the tensor."""
    return {r: (fp16_bits(r) << 16) | fp16_bits(900 + r) for r in POLL_REASON}


# --gate-closed-record writes this at POLL_MARK_OFF when the completion gate reads 0.  Same
# fp16 convention as the poll marker (one decoder reads both): element = (903, 3), and the raw
# gate word follows at POLL_MARK_OFF+4 as its two halfwords.
GATE_CLOSED_TAG = (fp16_bits(3) << 16) | fp16_bits(903)


def bounded_poll_asm(tag: str, idle_label: str, report_label: str, bound: int = None):
    """Vendor-shaped busy/idle poll with a bound; a non-idle exit jumps to report_label.

    On the way out t1 holds the reason (1 = the vendor's fault sample, 2 = bound hit).
    t0/t1/t2 are scratch in every path that emits a poll, so the block owns them.
    """
    bound = POLL_LIMIT if bound is None else bound
    loop, busy = "%s_loop" % tag, "%s_busy" % tag
    return ["    li    %s, %d                      # %s: poll bound" % (R_T2, bound, tag),
            loop + ":",
            "    csrr  %s, 0x7d0" % R_T1,
            "    beqz  %s, %s" % (R_T1, idle_label),
            "    li    %s, %d" % (R_T0, POLL_MASK),
            "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
            "    li    %s, %d" % (R_T0, POLL_BUSY),
            "    beq   %s, %s, %s" % (R_T1, R_T0, busy),
            "    li    %s, 1                      # non-zero, not busy: the fault sample"
            % R_T1,
            "    j     %s" % report_label,
            busy + ":",
            "    addi  %s, %s, -1" % (R_T2, R_T2),
            "    bnez  %s, %s" % (R_T2, loop),
            "    li    %s, 2                      # bound exhausted while still busy" % R_T1,
            "    j     %s" % report_label]


def poll_report_asm(tag: str, reason: str = None, io_reg: str = None, int_reg: str = None,
                    stop_label: str = None):
    """Publish the reason + the sample the poll stopped on, report completion, then stop.

    The marker lands in BOTH the host-visible output window (io_addr1) and the internal
    window, so it survives whichever buffer the runtime hands back.
    """
    reason = reason or R_T1
    io_reg = io_reg or R_IO1
    int_reg = int_reg or R_INT
    pairs = marker_words()
    bound_l, out_l = "%s_bound" % tag, "%s_out" % tag
    lines = ["    li    %s, %d" % (R_T2, 2),
             "    beq   %s, %s, %s" % (reason, R_T2, bound_l),
             "    li    %s, %d                      # reason 1: fault sample"
             % (R_T0, pairs[1]),
             "    j     %s" % out_l,
             bound_l + ":",
             "    li    %s, %d                      # reason 2: bound hit"
             % (R_T0, pairs[2]),
             out_l + ":",
             "    sw    %s, %d(%s)                  # marker, output window"
             % (R_T0, POLL_MARK_OFF, io_reg),
             "    sw    %s, %d(%s)                  # marker, internal window"
             % (R_T0, POLL_MARK_OFF, int_reg),
             "    csrr  %s, 0x7d0                   # the sample the poll stopped on" % R_T2,
             "    sw    %s, %d(%s)" % (R_T2, POLL_MARK_OFF + 4, io_reg),
             "    sw    %s, %d(%s)" % (R_T2, POLL_MARK_OFF + 4, int_reg),
             "    lui   %s, 1048320                 # 0xfff00000 = PC block" % R_T0,
             "    li    %s, 1" % R_T2,
             "    sw    %s, 96(%s)                  # PC+0x60 = 1: report, do not go silent"
             % (R_T2, R_T0)]
    if stop_label is not None:
        lines.append("    j     %s" % stop_label)
    return lines


def poll_trap_asm(tag: str, bound: int = None):
    """A whole bounded poll: idle falls through, any non-idle exit reports and spins here."""
    idle_l, rep_l, stop_l = "%s_idle" % tag, "%s_report" % tag, "%s_stop" % tag
    return (bounded_poll_asm(tag, idle_l, rep_l, bound)
            + [rep_l + ":"]
            + poll_report_asm(tag, stop_label=stop_l)
            + [stop_l + ":", "    j     %s" % stop_l, idle_l + ":"])

def bounded_poll_seq_asm(tag: str, idle_label: str, report_label: str, it_idx: list,
                        out_reg: str, bound: int = None):
    """bounded_poll_asm + a status record on poll iterations 1, 2, 4 and 8.

    The record is the loop's OWN read: nothing re-reads the CSR, so the value recorded is the
    value that decided the branch (the rule the existing poll already follows).  The gate
    compares the countdown register (t2) against bound-(k-1), which is free -- no extra counter
    register and no scratch word, and t2 keeps its meaning for the bound itself.
    """
    bound = POLL_LIMIT if bound is None else bound
    loop, busy = "%s_loop" % tag, "%s_busy" % tag
    labs = {k: "%s_it%d" % (tag, k) for k in (1, 2, 4, 8)}
    nos = "%s_nos" % tag
    lines = ["    li    %s, %d                      # %s: poll bound" % (R_T2, bound, tag),
             loop + ":",
             "    csrr  %s, 0x7d0" % R_T1,
             "    li    %s, %d" % (R_T0, bound - 8),
             "    blt   %s, %s, %s" % (R_T2, R_T0, nos)]     # past iteration 8: no sampling
    for k in (1, 2, 4, 8):
        lines += ["    li    %s, %d" % (R_T0, bound - (k - 1)),
                  "    beq   %s, %s, %s" % (R_T2, R_T0, labs[k])]
    lines += ["    j     %s" % nos]
    for pos, k in enumerate((1, 2, 4, 8)):
        lines += [labs[k] + ":"] + seq_record(R_T1, it_idx[pos], out_reg,
                                             "poll %s iteration %d" % (tag, k))
        lines += ["    j     %s" % nos]
    lines += [nos + ":",
              "    beqz  %s, %s" % (R_T1, idle_label),
              "    li    %s, %d" % (R_T0, POLL_MASK),
              "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
              "    li    %s, %d" % (R_T0, POLL_BUSY),
              "    beq   %s, %s, %s" % (R_T1, R_T0, busy),
              "    li    %s, 1                      # non-zero, not busy: the fault sample"
              % R_T1,
              "    j     %s" % report_label,
              busy + ":",
              "    addi  %s, %s, -1" % (R_T2, R_T2),
              "    bnez  %s, %s" % (R_T2, loop),
              "    li    %s, 2                      # bound exhausted while still busy" % R_T1,
              "    j     %s" % report_label]
    return lines


def poll_trap_seq_asm(tag: str, out_reg: str):
    """poll_trap_asm with the four per-iteration records of --csr-seq."""
    idle_l, rep_l, stop_l = "%s_idle" % tag, "%s_report" % tag, "%s_stop" % tag
    it_idx = [_seq_idx() for _ in range(4)]      # 1st, 2nd, 4th, 8th iteration
    return (bounded_poll_seq_asm(tag, idle_l, rep_l, it_idx, out_reg)
            + [rep_l + ":"]
            + poll_report_asm(tag, stop_label=stop_l)
            + [stop_l + ":", "    j     %s" % stop_l, idle_l + ":"])


def _runtime_branch_bounded(poll_position, ack):
    """The runtime_branch poll, bounded: the fault branch keeps its own ack writes."""
    tag = "rb%d" % poll_position
    # the exit label must not be tag+"_out": poll_report_asm defines that name itself, and
    # llvm-mc rejects the duplicate (the mode had never been emitted with --bounded-poll)
    loop, rep, out, fault = tag + "_loop", tag + "_report", tag + "_done", tag + "_fault"
    stop = tag + "_stop"
    lines = ["    li    %s, %d                      # %s: poll bound"
             % (R_T2, POLL_LIMIT, tag),
             loop + ":",
             "    csrr  %s, 0x7d0" % R_T1,
             "    beqz  %s, %s" % (R_T1, out),
             "    li    %s, %d" % (R_T0, POLL_MASK),
             "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
             "    li    %s, %d" % (R_T0, POLL_BUSY),
             "    bne   %s, %s, %s" % (R_T1, R_T0, fault),
             "    addi  %s, %s, -1" % (R_T2, R_T2),
             "    bnez  %s, %s" % (R_T2, loop),
             "    li    %s, 2                      # bound hit" % R_T1,
             "    j     %s" % rep,
             fault + ":"]
    if ack in ("both", "pc40"):
        lines += ["    lui   %s, 2048" % R_T1,
                  "    addi  %s, %s, -1" % (R_T1, R_T1),
                  "    sw    %s, 64(%s)" % (R_T1, R_PC)]
    if ack in ("both", "pc804"):
        lines += ["    li    %s, 1" % R_T1,
                  "    li    %s, %d" % (R_T0, 0xFFF00804),
                  "    sw    %s, 0(%s)" % (R_T1, R_T0)]
    lines += ["    j     %s" % out, rep + ":"]
    lines += poll_report_asm(tag, stop_label=stop)
    lines += [stop + ":", "    j     %s" % stop, out + ":"]
    return lines

# Whole-program replacement window for a container whose vendor program we retire, in
# SUB-container coordinates: from the vendor code base (file 0xaa40) up to the first image
# byte the vendor program still reads (file 0x20b40) -- CLAIMS C-1289.  A program that
# leaves this window is refused, not truncated.
CODE_REPLACE_WINDOW = (0xa110, 0x20210)
# ---- 16-bit element ("LUT") events (--lutext) --------------------------------------------
V32_VLMAX = emu.VLMAX_E32M8
V16_VLMAX = 2 * V32_VLMAX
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


def poll_owners(trace):
    owners, pending, submitted = [], None, 0
    for event in trace['trace']:
        if event.get('kind') == 'w' and event.get('addr') == 0xFFF00808:
            if pending is not None:
                raise SystemExit('submission-status mode requires a poll between kicks')
            pending = submitted
            submitted += 1
        elif event.get('kind') == 'poll':
            owners.append(pending)
            pending = None
    if pending is not None:
        raise SystemExit('submission-status mode requires a completion poll after the last kick')
    return owners


def emit_body(trace: dict, vector: bool = False, payload_sub: int = 0, live_groups: dict = None, ack: str = "both", kick_delay: int = 0,
              diagnose: bool = False, stop_after_poll: int = 0,
              vendor_error_path: bool = False, poll_simple: bool = False,
              runtime_branch: bool = False, branch_too: bool = False,
              post_wait: bool = False, npoll: int = 0, fault_owned: bool = True,
              lutext: bool = False, post: list = None, ctl: tuple = None,
              out_reg: str = R_IO1, shared_diagnose: bool = False, completion_rechecks: int = 0,
              require_post_submit_status: bool = False, require_submission_status: bool = False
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
    diagnostic_helper = None
    owners = poll_owners(trace) if require_submission_status else []
    poll_position = 0
    # Set once the trace writes the mailbox pair the epilogue owns (0x1C / 0x20).  Everything
    # after it must be emitted after that pair, or the device sees a different write order.
    epi_seen = False
    _kicks_seen = 0          # --csr-trace: which kick's sample block is being laid out
    _burst_seen = 0          # --csr-trace-burst: which last-burst pair is being laid out
    # The "last descriptor burst of a submission" is the last `v` event before that
    # submission's poll: what the status word does across it answers whether 0x100 is a
    # response to a config write or something time-driven.
    _last_burst = set()
    if CSR_TRACE_BURST:
        for _i, _e in enumerate(trace["trace"]):
            if _e.get("kind") != "v":
                continue
            for _j in range(_i + 1, len(trace["trace"])):
                _k = trace["trace"][_j].get("kind")
                if _k == "v":
                    break
                if _k == "poll":
                    _last_burst.add(_i)
                    break
    # DPU+0x100 is the layer-0 program's 40-word group (traced 2026-12-08); the 18x16 conv
    # never writes it, so it is the one group the older table did not carry.
    VOFF = {"CNA+0x20": 0x20, "CORE+0x20": 0x20, "DPU+0x10": 0x10,
            "DPU+0x90": 0x90, "DPU_RDMA+0x20": 0x20, "DPU+0x100": 0x100, "DPU+0x180": 0x180}
    VBASE = {"CNA+0x20": R_CNA, "CORE+0x20": R_CORE, "DPU+0x10": R_DPU,
             "DPU+0x90": R_DPU, "DPU_RDMA+0x20": R_DMA, "DPU+0x100": R_DPU, "DPU+0x180": R_DPU}
    # Groups that mirror a live low-window block: the vendor copies the block
    # [base, base+4n) into the group, so the words in the trace are the emulator's fixed-table
    # answers, not the device's.  Which groups those are is a per-container fact, measured by
    # marking the low addresses (2026-12-08: group word j came from low address 4*j for
    # DPU+0x10, DPU+0x90, DPU_RDMA+0x20, CNA+0x20, CORE+0x20), and passed in explicitly.
    live_groups = live_groups or {}
    _seq_target = body        # the list the PREVIOUS event was emitted into
    for idx, ev in enumerate(trace["trace"]):
        if CSR_SEQ:
            # "after event idx-1" is the same program point as "before event idx", so one
            # record per event yields the whole ordered sequence with no extra reads; a poll
            # event's own record is the "before entering the loop" sample.
            if idx:
                _seq_target.extend(seq_sample(_seq_idx(), R_OUT,
                                              _seq_desc(trace["trace"][idx - 1])))
            _seq_target = body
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
            poll_label = 'diag_post_poll' if require_submission_status and owners[poll_position] is not None else 'diag_poll'
            poll_position += 1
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
                if shared_diagnose and diagnostic_helper is not None:
                    body += ["    jal   ra, " + poll_label]
                    continue
                if shared_diagnose:
                    main_body, body = body, []
                # Bounded, self-describing poll (reviewer R2-R4).  Rules:
                #   * every CSR sample updates csr_last (last raw sample of any kind);
                #   * raw_first keeps the first non-zero sample;
                #   * the segment's iteration count is stored on ALL exit paths;
                #   * fault (non-busy non-zero) and limit-hit stop submission, go to the dump.
                body += ["    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                         "    addi  %s, %s, 1" % (R_T0, R_T0),
                         "    sw    %s, %d(%s)" % (R_T0, SC["stage"], R_SCR),
                         *([] if require_submission_status else ["    addi  %s, zero, 0" % R_T2]),
                         "1:  csrr  %s, 0x7d0" % R_T1,
                         "    sw    %s, %d(%s)" % (R_T1, SC["csr_last"], R_SCR),
                         *(["    bnez  %s, diag_nonzero_status" % R_T1,
                            "    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                            "    beqz  %s, 2f" % R_T0,
                            "    addi  %s, %s, 1" % (R_T2, R_T2),
                            "    li    %s, %d" % (R_T0, POLL_LIMIT),
                            "    bge   %s, %s, 3f" % (R_T2, R_T0),
                            "    j     1b",
                            "diag_nonzero_status:"] if require_post_submit_status else
                           ["    bnez  %s, diag_owned_nonzero" % R_T1,
                            "    andi  %s, %s, 1" % (R_T0, R_T2),
                            "    beqz  %s, 2f" % R_T0,
                            "    addi  %s, %s, 2" % (R_T2, R_T2),
                            "    li    %s, %d" % (R_T0, 2 * POLL_LIMIT),
                            "    bge   %s, %s, 3f" % (R_T2, R_T0),
                            "    j     1b", "diag_owned_nonzero:"] if require_submission_status else
                           ["    beqz  %s, 2f" % R_T1]),
                         "    lw    %s, %d(%s)" % (R_T0, SC["raw_first"], R_SCR),
                         "    bnez  %s, 5f" % R_T0,
                         "    sw    %s, %d(%s)" % (R_T1, SC["raw_first"], R_SCR),
                         "5:  addi  %s, %s, %d" % (R_T2, R_T2, 2 if require_submission_status else 1),
                         "    li    %s, %d" % (R_T0, POLL_LIMIT * (2 if require_submission_status else 1)),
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
                         "9:",
                         *(["    srli  %s, %s, 1" % (R_T2, R_T2)] if require_submission_status else []),
                         "    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                         *(["    li    %s, 6" % R_T1,
                            "    remu  %s, %s, %s" % (R_T0, R_T0, R_T1)]
                           if shared_diagnose else []),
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
                         # 6f is the dump at the very end of a layer-scale program: a
                         # direct beq cannot reach it (+-4 KB), so branch over a jal (1 MB)
                         "    bne   %s, %s, 7f" % (R_T0, R_T1),
                         "    jal   zero, 6f",
                         "7:",
                         ]   # NOTE: no "stop on reason" here -- the vendor keeps submitting
                             # after its fault path, and the trace already carries those
                             # branch writes, so the replay must keep going too.
                if shared_diagnose:
                    if stop_after_poll:
                        body += ["    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                                 "    li    %s, %d" % (R_T1, stop_after_poll),
                                 "    bltu  %s, %s, diag_poll_return" % (R_T0, R_T1),
                                 "    jal   zero, 6f", "diag_poll_return:"]
                    if completion_rechecks:
                        body += ["    lw    %s, %d(%s)" % (R_T0, SC["polls"], R_SCR),
                                 "    li    %s, 2" % R_T1,
                                 "    bltu  %s, %s, completion_rechecks_done" % (R_T0, R_T1)]
                        for recheck in range(completion_rechecks):
                            label = "completion_recheck_%d" % recheck
                            body += ["    li    %s, 0" % R_T2,
                                     label + ":",
                                     "    csrr  %s, 0x7d0" % R_T1,
                                     "    sw    %s, %d(%s)" % (R_T1, SC["csr_last"], R_SCR),
                                     "    li    %s, %d" % (R_T0, POLL_MASK),
                                     "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
                                     "    li    %s, %d" % (R_T0, POLL_BUSY),
                                     "    bne   %s, %s, %s_done" % (R_T1, R_T0, label),
                                     "    addi  %s, %s, 1" % (R_T2, R_T2),
                                     "    li    %s, %d" % (R_T0, POLL_LIMIT),
                                     "    bltu  %s, %s, %s" % (R_T2, R_T0, label),
                                     "    li    %s, 2" % R_T1,
                                     "    sw    %s, %d(%s)" % (R_T1, SC["reason"], R_SCR),
                                     "    jal   zero, 6f",
                                     label + "_done:"]
                        body += ["completion_rechecks_done:"]
                    diagnostic_helper = body + ["    ret"]
                    body = main_body + ["    jal   ra, " + poll_label]
                    continue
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
                if POLL_BOUNDED:
                    # The wait itself is bounded and reports on exhaustion: an unbounded one
                    # leaves PC+0x60 unwritten and the run ends as rc=-1 (bounded_poll_asm).
                    # The bound is counted in t2, so the report re-reads the raw sample.
                    body += _runtime_branch_bounded(poll_position, ack)
                    continue
                body += ["1:  csrr  %s, 0x7d0" % R_T1,
                         "    beqz  %s, 2f" % R_T1,
                         "    mv    %s, %s" % (R_T2, R_T1),
                         "    li    %s, %d" % (R_T0, POLL_MASK),
                         "    and   %s, %s, %s" % (R_T1, R_T1, R_T0),
                         "    li    %s, %d" % (R_T0, POLL_BUSY),
                         "    beq   %s, %s, 1b" % (R_T1, R_T0),
                         *(  ["    lui   %s, 2048" % R_T1,
                              "    addi  %s, %s, -1" % (R_T1, R_T1),
                              "    sw    %s, 64(%s)" % (R_T1, R_PC)]
                             if ack in ("both", "pc40") else []),
                         *(  ["    li    %s, 1" % R_T1,
                              "    li    %s, %d" % (R_T0, 0xFFF00804),
                              "    sw    %s, 0(%s)" % (R_T1, R_T0)]
                             if ack in ("both", "pc804") else []),
                         "2:"]
                continue
            if poll_simple:
                if POLL_BOUNDED:
                    # Bounded and reporting, like every other poll (bounded_poll_asm).
                    body += poll_trap_asm("ps%d" % poll_position)
                    continue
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
            if POLL_BOUNDED:
                # raw 0 => idle, busy-only => keep polling, anything else is the vendor's fault
                #   sample -- but bounded and reporting (see bounded_poll_asm): the unbounded
                #   form leaves PC+0x60 unwritten when the DPU never idles, which the host can
                #   only report as -1 (results/2026-12-11-entry-exec E2/E6).
                body += (poll_trap_seq_asm("fp%d" % poll_position, R_OUT) if CSR_SEQ
                         else poll_trap_asm("fp%d" % poll_position))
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
        if CSR_SEQ:
            _seq_target = out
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
            if idx in _last_burst:
                out += csr_dump(CSR_TRACE_BURST,
                                CSR_TRACE_BASE + 32 * CSR_TRACE_BURST * _burst_seen, R_OUT,
                                " BEFORE the last burst of submission %d" % _burst_seen)
            key = "%s+0x%x" % split_addr(addr)
            if key not in VOFF:
                raise SystemExit("vector store to unexpected group %s" % key)
            n = len(ev["words"])
            if n > V32_VLMAX:
                raise SystemExit("group of %d words exceeds measured e32,m8 VLMAX %d; "
                                 "recapture the vendor trace" % (n, V32_VLMAX))
            src_base = live_groups.get(addr)
            if src_base is None:
                padding = (-len(payload)) % 4
                if padding:
                    payload.extend([0] * padding)
                    out.append("    addi  %s, %s, %d" % (R_TBL, R_TBL, 4 * padding))
                payload.extend(ev["words"])
            # vsetivli's AVL is a 5-bit uimm, so 32-word groups need the register form
            if n <= 31:
                out.append("    vsetivli zero, %d, e32, m8, ta, ma" % n)
            else:
                out.append("    li    %s, %d" % (R_T1, n))
                out.append("    vsetvli zero, %s, e32, m8, ta, ma" % R_T1)
            if src_base is None:
                out.append("    vle32.v v8, (%s)" % R_TBL)
                out.append("    addi  %s, %s, %d" % (R_T0, VBASE[key], VOFF[key]))
                out.append("    vse32.v v8, (%s)" % R_T0)
                out.append("    addi  %s, %s, %d" % (R_TBL, R_TBL, 4 * n))
            else:
                out.append("    li    %s, %d" % (R_T0, src_base))
                out.append("    vle32.v v8, (%s)          # live low-window block" % R_T0)
                out.append("    addi  %s, %s, %d" % (R_T0, VBASE[key], VOFF[key]))
                out.append("    vse32.v v8, (%s)" % R_T0)
            if idx in _last_burst:
                out += csr_dump(CSR_TRACE_BURST,
                                CSR_TRACE_BASE + 32 * CSR_TRACE_BURST * _burst_seen
                                + 16 * CSR_TRACE_BURST, R_OUT,
                                " AFTER the last burst of submission %d" % _burst_seen)
                _burst_seen += 1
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
            if addr == 0x70 and DDMA_LITERAL is not None:
                li(R_T1, DDMA_LITERAL, out)
                li(R_T0, 0x70, out)
                out.append("    sw    %s, 0(%s)" % (R_T1, R_T0))
            elif addr == 0x70:               # DDMA handshake: value must come from 0x04
                out += ["    addi  %s, zero, 4" % R_T0,
                        "    lw    %s, 0(%s)" % (R_T1, R_T0),
                        "    srli  %s, %s, 16" % (R_T1, R_T1),
                        "    addi  %s, zero, 112" % R_T0,
                        "    sw    %s, 0(%s)" % (R_T1, R_T0)]
            else:
                li(R_T1, ev["value"], out)
                li(R_T0, addr, out)
                out.append("    sw    %s, 0(%s)" % (R_T1, R_T0))
                if kick_delay and addr == 0xFFF00808:
                    out += ["    li    %s, %d" % (R_T2, kick_delay),
                            "kd: addi  %s, %s, -1" % (R_T2, R_T2),
                            "    bnez  %s, kd" % R_T2]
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
        if CSR_TRACE and addr == 0xFFF00808:
            # ---- sampling: what does the status word actually do right after a kick? ------
            # Each sample is drained bytewise (one byte per 32-bit slot) because the host read
            # path exports fp16 and would lose an arbitrary 32-bit word.  Samples of one kick
            # occupy CSR_TRACE * 16 bytes, kicks are laid out in submission order, and the
            # dumps between two reads are the measurement's own overhead (~13 instructions).
            _base = CSR_TRACE_BASE + 16 * CSR_TRACE * _kicks_seen
            out += csr_dump(CSR_TRACE, _base, R_OUT,
                            " after kick %d" % _kicks_seen)
        if kick_delay and addr == 0xFFF00808:
            # pacing: give the DPU time to consume a submission before the next one is
            # written.  t2 is a scratch in this emitter and is never live across the store.
            out += ["    li    %s, %d" % (R_T2, kick_delay),
                    "8:  addi  %s, %s, -1" % (R_T2, R_T2),
                    "    bnez  %s, 8b" % R_T2]
        nw += 1
        if addr == 0xFFF00808:
            _kicks_seen += 1
    if CSR_SEQ:
        _seq_target.extend(seq_sample(_seq_idx(), R_OUT,
                                      "after the last event (%s)"
                                      % _seq_desc(trace["trace"][-1])))
        if len(CSR_SEQ_LOG) != seq_count(trace):
            raise SystemExit("--csr-seq layout is %d records, the emission produced %d"
                             % (seq_count(trace), len(CSR_SEQ_LOG)))
    if diagnostic_helper is not None:
        entries = (["diag_poll:", "    li    %s, 0" % R_T2,
                    "    j     diag_poll_common", "diag_post_poll:",
                    "    li    %s, 1" % R_T2, "diag_poll_common:"]
                   if require_submission_status else ["diag_poll:"])
        body += ["    j diag_poll_end"] + entries + diagnostic_helper + ["diag_poll_end:"]
    return body, nw, payload


def build(trace: dict, code_sub: int, gate: bool = True, vector: bool = False, init_prefix: int = 0,
          live_groups: dict = None, ack: str = "both", kick_delay: int = 0,
          payload_sub: int = 0, emit_payload: bool = True, scratch_sub: int = 0,
          diagnose: bool = False, stop_after_poll: int = 0, poll_simple: bool = False,
          runtime_branch: bool = False, branch_too: bool = False,
          post_wait: bool = False, diag_out_bytes: int = 0, lutext: bool = False,
          input_capacity: int = 0, input_logical: int = 0, no_mailbox_tail: bool = False,
          out_slot: int = 1, shared_diagnose: bool = False, preserve_output: bool = False,
          completion_rechecks: int = 0, require_post_submit_status: bool = False,
          require_submission_status: bool = False, exec_params_sub: int = None
          ) -> tuple[str, int, int, int]:
    # a payload is needed by the e32 register groups (--vector) and by the e16 LUT bursts
    # (--lutext); everything that places or anchors it is keyed on this
    payload_used = bool(vector or lutext)
    global SEQ_NEXT, CSR_SEQ_SLOTS
    SEQ_NEXT = 0
    del CSR_SEQ_LOG[:]
    nseq = seq_count(trace) if CSR_SEQ else 0
    CSR_SEQ_SLOTS = nseq
    if CSR_SEQ:
        # The sequence is designed for the plain bounded poll; every other poll variant owns
        # its own scratch block or control flow and would be a different experiment.
        if not POLL_BOUNDED:
            raise SystemExit("--csr-seq samples inside the bounded poll: pass --bounded-poll")
        if diagnose or post_wait or poll_simple or runtime_branch or branch_too:
            raise SystemExit("--csr-seq covers the plain bounded poll only")
        if out_slot != 1:
            raise SystemExit("--csr-seq records into io_addr1, i.e. --out-slot 1")
        if SET_SP:
            raise SystemExit("--csr-seq keeps the entry sample in t1, which --set-sp uses")
        # a record store is `sw reg, imm(io1)` and imm is 12-bit: the area has to stay below
        # 0x800.  74 records (52 events + 5 polls x 4 iterations + entry) need 1480 B, so the
        # window is full at that size -- a longer trace needs the offset formed in a register.
        if CSR_SEQ_BASE + CSR_SEQ_REC * nseq - 4 > 0x7FF:
            raise SystemExit("--csr-seq needs %d B from 0x%x, past the 12-bit store range "
                             "0x7ff: shorten the trace or form the offset in a register"
                             % (CSR_SEQ_REC * nseq, CSR_SEQ_BASE))
    if shared_diagnose and not diagnose:
        raise SystemExit("shared diagnostic polling requires --diagnose")
    if type(completion_rechecks) is not int or completion_rechecks not in (0, 1, 2):
        raise SystemExit("completion rechecks must be 0, 1 or 2")
    if completion_rechecks and (not shared_diagnose or not diagnose or post_wait):
        raise SystemExit("completion rechecks require shared diagnostic polling without post-wait")
    if require_post_submit_status and (not shared_diagnose or not diagnose or post_wait):
        raise SystemExit("post-submit status requires shared diagnostic polling without post-wait")
    if require_submission_status and (not shared_diagnose or not diagnose or post_wait or require_post_submit_status or completion_rechecks):
        raise SystemExit("submission status requires exclusive shared diagnostic polling")
    if preserve_output and (not diagnose or not shared_diagnose or stop_after_poll):
        raise SystemExit("--preserve-output requires complete --diagnose --shared-diagnose execution")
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
    diagnostic_polls = min(npoll, stop_after_poll) if stop_after_poll else npoll
    if diagnose and not shared_diagnose and diagnostic_polls > 6:
        raise SystemExit("--diagnose has six record slots; use --shared-diagnose for longer traces")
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
    # `exec_params_sub` is threaded in by main() as the value MEASURED from the destination
    # image (DMXE minus the image base).  The trace header stays the fallback for callers that
    # have no image (tests, unit-level builds).  A plan header is a claim about the container
    # the plan was taken from, and applying it to another container silently biases the anchor:
    # the 2026-12-11 E2/E2c container read every runtime slot 0xC0 high exactly this way.
    if exec_params_sub is not None:
        ep_sub = exec_params_sub
    elif EP_SUB_OVERRIDE is not None:
        ep_sub = EP_SUB_OVERRIDE
    else:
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
    if init_prefix:
        for _ev in trace["trace"][:init_prefix]:
            if _ev.get("kind") == "w" and not isinstance(_ev.get("src"), dict):
                li(R_T1, _ev["value"], head)
                li(R_T0, _ev["addr"], head)
                head.append("    sw    %s, 0(%s)" % (R_T1, R_T0))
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
    if CSR_SEQ:
        # ---- the entry sample: the first thing the program reads --------------------------
        # After the payload anchor (whose pc must stay == code_sub) and before the exec_params
        # anchor (whose pc is counted from the instructions emitted so far), so no load, store
        # or MMIO access precedes it.  t1 carries the raw sample to its record below and is not
        # written by anything in between.
        head.append("    csrr  %s, 0x7d0                   # --csr-seq: ENTRY sample" % R_T1)
    # ---- exec_params is reached IMAGE-RELATIVE (auipc), like the vendor program ----
    # pc of the anchor below, counted from the instructions ACTUALLY emitted into `head` so
    # far (`_n_instr` skips directives/labels; every emitted line here is a real instruction,
    # `li` included).  Counting the declared blocks by hand (`n_head_insn`) missed the
    # `--init-prefix` writes, which walk the anchor that many instructions down the image.
    ep_pc = code_sub + 4 * _n_instr(head)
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
    if SET_SP:
        head += ["    # ---- vendor prologue: sp = [ep+0x28] + [ep+0x2C] ----",
                 "    lw    %s, 40(%s)" % (R_T1, R_EP),
                 "    lw    %s, 44(%s)" % (R_T2, R_EP),
                 "    add   sp, %s, %s" % (R_T1, R_T2)]
    head += ["    lui   %s, 262144" % R_MASK,          # 0x40000000
            "    addi  %s, %s, -1" % (R_MASK, R_MASK),  # -> 0x3fffffff
            ("    lw    %s, %d(%s)" % (R_IO2, 0x98, R_EP) if out_slot != 1 else
             "    lw    %s, 8(%s)" % (R_CONST, R_EP)),
            ("    and   %s, %s, %s" % (R_IO2, R_IO2, R_MASK) if out_slot != 1 else
             "    and   %s, %s, %s" % (R_CONST, R_CONST, R_MASK)),
            "    lw    %s, 136(%s)" % (R_IO0, R_EP),
            "    and   %s, %s, %s" % (R_IO0, R_IO0, R_MASK),
            "    lw    %s, 144(%s)" % (R_IO1, R_EP),
            "    and   %s, %s, %s" % (R_IO1, R_IO1, R_MASK)]
    if CSR_SEQ:
        # t1 still holds the sample read before the exec_params anchor: record it as soon as
        # the output pointer exists, then pre-fill every remaining slot with the sentinel so an
        # unreached sample point cannot be misread as "read 0".
        head += seq_record(R_T1, _seq_idx(), R_IO1,
                           "entry: first status read of the program")
        # ---- NO pre-fill ---------------------------------------------------------------
        # A 360-word sentinel pre-fill was emitted here first, and the device run of
        # E4-S1 showed it is not free: records 1..6 came back holding the sentinel while
        # every later record was written, and the status word in that container read a
        # constant 0x00050000 where the un-sampled builds read 0.  The tag word alone
        # already separates "reached" from "not reached" (a record writes its own index,
        # and index 0 is the first store the program makes), so the pre-fill is gone.
        _ = nseq
    head += ["    lw    %s, 4(%s)" % (R_T1, R_EP),      # core id -> per-core table index
             "    slli  %s, %s, 3" % (R_T1, R_T1),
             "    add   %s, %s, %s" % (R_T1, R_EP, R_T1),
             "    lw    %s, 16(%s)" % (R_INT, R_T1),
             "    and   %s, %s, %s" % (R_INT, R_INT, R_MASK)]
    if PROLOGUE_READS:
        # The vendor program re-reads seven words out of its own image between the config
        # writes (plan offsets 0x964/0xA18/0x9CC/0x9D0/0xA50/0xA58/0x9D8).  They are in the
        # same coordinate as the `lw 4(a0)` core-id read just above, i.e. exec_params-relative,
        # and the vendor discards their values too -- the probe is whether the ACCESS itself has
        # a side effect (latch clear, calibration fetch) the DPU needs before it reports idle.
        # a0 still holds exec_params here; the offsets are past the 12-bit immediate range, so
        # each read costs four instructions.
        _pr = [e["addr"] for e in trace["trace"]
               if e.get("kind") == "r" and e.get("addr") not in (4, 0x2C)]
        head.append("    # ---- the vendor's %d prologue reads (side-effect probe) ----" % len(_pr))
        for _o in _pr:
            head += ["    li    %s, %d" % (R_T2, _o),
                     "    add   %s, %s, %s" % (R_T2, R_EP, R_T2),
                     "    lw    %s, 0(%s)" % (R_T1, R_T2)]
    if ZERO_EP:
        head.append("    # ---- loader-contract probe: zero chosen exec_params fields ----")
        for _o in ZERO_EP:
            head += ["    sw    zero, %d(%s)" % (_o, R_EP)]
    if DUMP_LITERAL:
        head.append("    # ---- self-check: bytewise dump of a known constant ----")
        _hi = (DUMP_LITERAL + 0x800) >> 12
        _lo = ((DUMP_LITERAL & 0xFFF) ^ 0x800) - 0x800
        head += ["    lui   %s, %d" % (R_T2, _hi), "    addi  %s, %s, %d" % (R_T2, R_T2, _lo)]
        for _b in range(4):
            if _b:
                head += ["    srli  %s, %s, %d" % (R_T1, R_T2, 8 * _b)]
            head += ["    andi  %s, %s, 255" % (R_T1, R_T2 if _b == 0 else R_T1),
                     "    sw    %s, %d(%s)" % (R_T1, 4 * (DUMP_BASE_WORDS + _b), R_IO1)]
    if DUMP_EP:
        # Diagnostic: a0 still holds exec_params and a4 the io1 base, so a plain
        # load/store pair copies words the host can then read back from the output.
        # Dump one byte per 32-bit slot: values 0..255 are exact in fp16, so the
        # host-side fp16-to-fp32 export loses nothing (arbitrary words do not survive).
        head.append("    # ---- dump exec_params[0..%d) bytewise to io1 ----" % (4 * DUMP_EP))
        for _i in range(DUMP_EP):
            head += ["    lw    %s, %d(%s)" % (R_T2, 4 * _i, R_EP)]
            for _b in range(4):
                if _b:
                    head += ["    srli  %s, %s, %d" % (R_T1, R_T2, 8 * _b)]
                head += ["    andi  %s, %s, 255" % (R_T1, R_T2 if _b == 0 else R_T1),
                         "    sw    %s, %d(%s)" % (R_T1, 4 * (DUMP_BASE_WORDS + 4 * _i + _b), R_IO1)]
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
            zeroed += list(range(SC_POLL_RAW, SC_POLL_RAW + 24, 4)) + \
                      list(range(SC_POLL_IT, SC_POLL_IT + 24, 4))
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
    body, nw, payload = emit_body(trace, vector=vector, payload_sub=payload_sub, live_groups=live_groups, ack=ack, kick_delay=kick_delay,
                                  diagnose=diagnose, stop_after_poll=stop_after_poll,
                                  poll_simple=poll_simple, runtime_branch=runtime_branch,
                                  branch_too=branch_too, post_wait=post_wait, npoll=npoll,
                                  fault_owned=fault_owned, lutext=lutext, post=post,
                                  ctl=ctl, out_reg=out_reg, shared_diagnose=shared_diagnose,
                                  completion_rechecks=completion_rechecks,
                                  require_post_submit_status=require_post_submit_status,
                                  require_submission_status=require_submission_status)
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
                *(["    j diag_report"] if preserve_output else []),
                "6:  # ---- dump the whole scratch block into the output tensor ----"]
        for i in range(SC_NWORDS_TOTAL):
            tail += ["    lw    %s, %d(%s)" % (R_T0, 4 * i, R_SCR),
                     "    sw    %s, %d(%s)" % (R_T0, 4 * i, out_reg)]
        tail += ["diag_report:", "    # Report completion UNCONDITIONALLY as a *diagnostic* carrier: the only",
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
        tail += post + ["    lw    %s, 28(%s)" % (R_T1, R_MBOX)]       # read the gate word ONCE
        if gate and GATE_CLOSED_RECORD:
            # --gate-closed-record: the gate itself is UNCHANGED (the completion word is still
            # written only when bit0 is set).  The CLOSED arm gains a readback record, so a gate
            # that never opens is measured instead of hung: a silent spin leaves the host with
            # rc=255 and no exported buffer, i.e. nothing to read the sampled word out of.  The
            # record uses the poll-marker convention at POLL_MARK_OFF in the output window.
            tail += ["    andi  %s, %s, 1" % (R_T2, R_T1),
                     "    bnez  %s, mb_report" % R_T2,
                     "    li    %s, %d                      # gate closed: tag (903, 3)"
                     % (R_T2, GATE_CLOSED_TAG),
                     "    sw    %s, %d(%s)" % (R_T2, POLL_MARK_OFF, out_reg),
                     "    sw    %s, %d(%s)                  # the raw gate word, both halfwords"
                     % (R_T1, POLL_MARK_OFF + 4, out_reg)]
        elif gate:
            tail += ["    andi  %s, %s, 1" % (R_T1, R_T1),
                     "    beqz  %s, 3f" % R_T1]
        # the numeric label 3 is the SELF-LOOP, so the closed-gate arm cannot share it: an open
        # gate has to skip the record and land on the report, which needs its own label.
        tail += (["mb_report:"] if (gate and GATE_CLOSED_RECORD) else []) + [
                 "    li    %s, 1" % R_T1,
                 "    sw    %s, 96(%s)" % (R_T1, R_PC),       # PC+0x60 = 1
                 "3:  j     3b"]
    # ---- mailbox anchor: pc comes from the ASSEMBLED BYTES, never from counting lines ----
    # Pass 1 assembles the whole program with a placeholder delta, then the anchor's real pc
    # is located in those bytes (`auipc` is always decodable).  Instruction sizes cannot
    # change between the passes (norvc, fixed-width branch formats), so the final build puts
    # the same instruction at the same pc.  This is what a source-line count got wrong twice
    # (U-23 and the +4 mailbox bias).
    def _with_anchor(tl: list, anchor_pc: int, label: str = None) -> list:
        if MAILBOX_ABSOLUTE:
            return (["%s:" % label] if label else []) + [
                    "    # ---- mailbox base, absolute (vendor elementwise convention) ----",
                    "    li    %s, 0" % R_MBOX] + tl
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
        r = subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v",
                            "-filetype=obj", s, "-o", o], capture_output=True, text=True)
        if r.returncode:
            # keep the assembler's own diagnosis: a bare CalledProcessError hid the reason a
            # --diagnose build failed (2026-12-08)
            raise SystemExit("llvm-mc-16 failed:\n%s\n%s" % (r.stdout[-2000:], r.stderr[-4000:]))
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


def exec_params_file_sub(data: bytes) -> int:
    """FILE offset of the DMXE magic: where exec_params actually sits in this image.

    The plan header carries the same number in plan coordinates, but that number describes the
    container the plan was captured against.  The image is the authority (the header's copy was
    0x90 for a container whose exec_params is at 0x80).
    """
    magic = data.find(b"NNRV")
    if magic < 0:
        raise SystemExit("NNRV magic missing; cannot locate exec_params")
    hit = data.find(b"DMXE", magic)
    if not 0 < hit - magic < 0x1000:
        raise SystemExit("exec_params magic (DMXE) not found just after NNRV")
    return hit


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
           prefix_words=None, csr_seq=None, drop_addrs=None, slot_model=None,
           resolve_src=False, sub_override=None, ep_override=None) -> list[str]:
    """Emulate our program and diff its device-write stream against the vendor trace.

    resolve_src=False (the default) compares the trace's literal 'value' words exactly as
    before.  resolve_src=True (--verify-src) additionally computes the trace's
    'src': {slot, addend} words from the verification device model's own slot values, and takes
    the image coordinates from sub_override/ep_override (the destination image) instead of the
    plan header, which describes whatever container the plan was captured against.
    """
    sub = sub_override if sub_override is not None else trace["header"]["sub_base"]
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
    ep = ep_override if ep_override is not None else trace["header"]["exec_params_sub"]
    e.dev.update({0x0004: 0x00030067, ep + 0x00: 0x45584D44, ep + 0x04: 0x00000000,
                  ep + 0x08: 0x01110000, ep + 0x50: 0x00000001,
                  ep + 0x88: 0x02220000, ep + 0x90: 0x03330000, ep + 0x10: 0x04440000})
    if slot_model:
        # the plan's pointer words are slot-relative, so the verification device model must
        # carry the same slot sentinels the trace was taken with; --verify-slots supplies them
        e.dev.update({ep + off: val for off, val in slot_model.items()})
    # The masked slot words the EMITTED program reads at run time (see build()'s head: every
    # value is lw exec_params+off, then and MASK).  --verify-src resolves the plan's pointer
    # words from these very words, so the two sides of the diff cannot disagree by construction.
    SLOT_OFF = {"const_addr": 0x08, "internal_addr": 0x10, "io_addr0": 0x88,
                "io_addr1": 0x90, "io_addr2": 0x98}

    def slot_base(slot):
        if slot not in SLOT_OFF:
            raise SystemExit("the trace binds a pointer word to unknown slot %r; --verify-src "
                             "knows %s" % (slot, sorted(SLOT_OFF)))
        return e.dev.get(ep + SLOT_OFF[slot], 0) & MASK

    def resolve(ev):
        """The word the device sees for one trace write.

        Default path: the trace's literal 'value' (unchanged).  --verify-src additionally models
        the two transformations build() applies to a runtime-derived word:
          * a 'src': {slot, addend} pointer -> (masked slot word from this model) + addend;
          * the DDMA handshake at 0x70 -> [0x04] >> 16 (or --ddma-literal), which is what the
            emitted program stores there, never the plan's placeholder.
        """
        if not resolve_src:
            return ev["value"]
        src = ev.get("src")
        if isinstance(src, dict):
            return (slot_base(src["slot"]) + src["addend"]) & 0xFFFFFFFF
        if ev["addr"] == 0x70:
            return (DDMA_LITERAL if DDMA_LITERAL is not None
                    else (e.dev.get(0x04, 0) >> 16) & 0xFFFFFFFF)
        return ev["value"]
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
                out.append((t["addr"], resolve(t) & 0xFFFF))
            elif t["kind"] == "w":
                out.append((t["addr"], resolve(t) & 0xFFFFFFFF))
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
    ap.add_argument("--poll-mask", default=None,
                    help="override POLL_MASK (default 0x80000300, also used by the official "
                         "layer-0 program)")
    ap.add_argument("--bounded-poll", action="store_true",
                    help="emit the poll with an iteration bound (--poll-bound) and a reporting "
                         "exit instead of the vendor's unbounded spin: on a bound hit or a "
                         "fault sample the program marks the output window, writes PC+0x60=1 "
                         "and stops, so a run that never idles ends with a diagnosis instead "
                         "of rc=255.  Default OFF: the unbounded bytes are pinned by several "
                         "tests and by the delivered container")
    ap.add_argument("--poll-busy", default=None,
                    help="override POLL_BUSY (default compare value 0x80000000)")
    ap.add_argument("--kick-delay", type=int, default=0,
                    help="countdown iterations after each 0xFFF00808 kick (pacing)")
    ap.add_argument("--ack", default="both", choices=("both", "pc40", "pc804", "none"),
                    help="--runtime-branch only: which acknowledgement words the non-busy branch writes")
    ap.add_argument("--live-groups", default="",
                    help="comma list addr=lowbase of groups that mirror a live low-window block "
                         "(e.g. 0xfff05020=0x0); those groups are read at run time instead of "
                         "baked from the trace")
    ap.add_argument("--sub-base", default=None,
                    help="file offset of the image origin the trace's coordinates are in.  "
                         "Default: the destination container's own network_offset (the plan "
                         "header's sub_base describes the container the plan was captured "
                         "against and silently misplaces the program when it differs)")
    ap.add_argument("--trust-trace-header", action="store_true",
                    help="take header.sub_base / header.exec_params_sub as given instead of "
                         "measuring them from the image.  Reproduces the pre-2026-12-12 bytes: "
                         "the E2/E2c containers were built this way and their auipc-relative "
                         "pointers are 0xC0 off")
    ap.add_argument("--csr-trace", type=int, default=0, metavar="N",
                    help="after EVERY kick, read the status CSR (0x7d0) N times in a row and dump "
                         "the raw 32-bit samples bytewise into the output tensor (16 B per kick, "
                         "starting at --csr-trace-base).  One device run then says whether the "
                         "status ever leaves the reported value.  Default 0: bytes unchanged")
    ap.add_argument("--csr-trace-burst", type=int, default=0, metavar="N",
                    help="sample the status CSR N times immediately BEFORE and N times "
                         "immediately AFTER the last descriptor burst of every submission "
                         "(the window that decides whether 0x100 answers a config write or "
                         "is time-driven).  Needs --vector.  Default 0: bytes unchanged")
    ap.add_argument("--csr-trace-base", type=lambda x: int(x, 0), default=0x300,
                    help="output-tensor byte offset of the CSR trajectory (default 0x300, well "
                         "past the poll report's 0x200/0x204 words)")
    ap.add_argument("--csr-seq", action="store_true",
                    help="record an ORDERED status-CSR sequence: one sample at entry (before any "
                         "MMIO access), one after every trace event, one before every poll and one "
                         "per poll iteration 1/2/4/8, into a sentinel-prefilled record area of the "
                         "output tensor (the table is written to --json as csr_seq).  Needs "
                         "--bounded-poll.  Default off: bytes unchanged")
    ap.add_argument("--emit-prologue-reads", action="store_true",
                    help="replay the trace's non-0x2C 'r' events as exec_params-relative loads "
                         "(the vendor's seven interleaved prologue reads).  Default OFF: the "
                         "emitted bytes of the default path do not change")
    ap.add_argument("--keep-entry", action="store_true",
                    help="do not rewrite the container entry; some containers boot through their own stub")
    ap.add_argument("--zero-ep-fields", default="", metavar="OFFS", help="comma separated exec_params byte offsets to zero (loader-contract probe)")
    ap.add_argument("--dump-literal", default="0", metavar="V", help="bytewise dump one constant to io1 (dump-path self check)")
    ap.add_argument("--dump-exec-params", type=int, default=0, metavar="N",
                    help="copy N words of exec_params to the start of io1 (diagnostic)")
    ap.add_argument("--own-boot-trampoline", action="store_true",
                    help="write the four boot instructions ourselves instead of keeping the vendor bytes")
    ap.add_argument("--set-sp", action="store_true",
                    help="set sp from [ep+0x28]+[ep+0x2C] like the vendor prologue")
    ap.add_argument("--init-prefix", type=int, default=0,
                    help="emit the first N literal writes of the trace at the very start of the head")
    ap.add_argument("--payload-sub", help="place the image payload here instead of right after the code")
    ap.add_argument("--scratch-sub", default=None,
                    help="absolute sub offset of the 112-byte scratch block; default "
                         "code_sub+0x3000.  A program longer than 0x3000 needs an explicit "
                         "value past its payload")
    ap.add_argument("--replace-code-region", action="store_true",
                    help="the caller replaces a whole vendor program: writing over the "
                         "vendor's non-zero code region is intended, bounded by the image "
                         "data the program reads at 0x20b40 (CLAIMS C-1289/C-1290)")
    ap.add_argument("--ddma-literal", type=lambda x: int(x, 0), default=None,
                    help="write this literal at 0x70 instead of deriving it from 0x04")
    ap.add_argument("--mailbox-absolute", action="store_true",
                    help="write the mailbox pair at absolute 0x1c/0x20 (vendor elementwise convention)")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--vector", action="store_true",
                    help="write each register group with one vle32.v/vse32.v burst instead of "
                         "32/4/28 individual sw (the vendor's own form)")
    ap.add_argument("--diagnose", action="store_true",
                    help="DIAGNOSTIC build: bounded polls, stage/raw-CSR/iteration/exit-reason "
                         "in a scratch block dumped into the output tensor. This run reports "
                         "that the report path was reached, NOT that the math is correct.")
    ap.add_argument("--shared-diagnose", action="store_true",
                    help="--diagnose: share one bounded poll routine and retain the last six "
                         "raw/iteration records in a ring (fits a complete decoder layer)")
    ap.add_argument("--preserve-output", action="store_true",
                    help="shared diagnostic polling: preserve numeric output only after all polls; "
                         "abort paths still return a diagnostic block")
    ap.add_argument("--completion-rechecks", type=int, choices=(0, 1, 2), default=0,
                    help="after each post-submit shared poll, repeat the bounded non-busy "
                         "CSR check without extra acknowledgements; excludes the readiness poll")
    ap.add_argument("--require-post-submit-status", action="store_true",
                    help="EXPERIMENTAL, not admitted for full Layer0: only readiness accepts "
                         "zero; later polls require nonzero non-busy status (C-1732 rejects this contract)")
    ap.add_argument("--require-submission-status", action="store_true",
                    help="EXPERIMENTAL: require nonzero status only for polls owning an actual "
                         "unconsumed kick; preserve zero-ready polls with no intervening submission")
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
    ap.add_argument("--verify-src", action="store_true",
                    help="self-check only (never changes the emitted bytes), default OFF: resolve "
                         "the plan's 'src': {slot, addend} pointer words from the verification "
                         "device model's own masked slot values, and take sub_base / "
                         "exec_params_sub from the DESTINATION image instead of the plan header. "
                         "Without it a plan that carries pointer writes fails the self-check "
                         "with KeyError('value'), because only literal 'value' words are known.")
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
    ap.add_argument("--mailbox-sub", default=None, metavar="HEX",
                    help="image-relative mailbox anchor constant (default 0x10, the archived "
                         "builds' value).  0x00 is the VENDOR epilogue's own base: writes land at "
                         "image+0x0C / +0x10 and the gate reads image+0x1C (see --gate-closed-"
                         "record).  Default off: the emitted bytes of the default path do not "
                         "change")
    ap.add_argument("--gate-closed-record", action="store_true",
                    help="with the gate ON: when the gate word's bit0 is 0, write a tag + the "
                         "raw word into the output window (poll-marker convention, 0x200) and "
                         "still report, instead of spinning silently with nothing exported.  The "
                         "open-gate path is untouched, so a successful run's output is unchanged. "
                         "Default off: the emitted bytes of the default path do not change")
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
    global MAILBOX_ABSOLUTE, DDMA_LITERAL, SET_SP, OWN_BOOT, DUMP_EP, DUMP_LITERAL, ZERO_EP
    global PROLOGUE_READS, MAILBOX_SUB, GATE_CLOSED_RECORD
    MAILBOX_ABSOLUTE = bool(getattr(a, "mailbox_absolute", False))
    if a.mailbox_sub is not None:
        MAILBOX_SUB = int(a.mailbox_sub, 0)
    GATE_CLOSED_RECORD = bool(a.gate_closed_record)
    DDMA_LITERAL = getattr(a, "ddma_literal", None)
    SET_SP = bool(getattr(a, "set_sp", False))
    DUMP_EP = int(getattr(a, "dump_exec_params", 0) or 0)
    DUMP_LITERAL = int(str(getattr(a, "dump_literal", "0")), 0)
    ZERO_EP = [int(x, 0) for x in str(getattr(a, "zero_ep_fields", "")).split(",") if x.strip()]
    OWN_BOOT = bool(getattr(a, "own_boot_trampoline", False))
    PROLOGUE_READS = bool(getattr(a, "emit_prologue_reads", False))
    global CSR_TRACE, CSR_TRACE_BASE
    CSR_TRACE = max(0, int(getattr(a, "csr_trace", 0) or 0))
    CSR_TRACE_BASE = int(getattr(a, "csr_trace_base", 0x300))
    global CSR_TRACE_BURST
    CSR_TRACE_BURST = max(0, int(getattr(a, "csr_trace_burst", 0) or 0))
    global CSR_SEQ
    CSR_SEQ = bool(getattr(a, "csr_seq", False))
    trace = json.load(open(a.trace))
    blob = bytearray(open(a.model, "rb").read())
    # ---- the two coordinates below are FACTS ABOUT THE DESTINATION IMAGE ------------------
    # A plan's header records the container the plan was CAPTURED against; re-using it for a
    # different container shifts every write and every auipc-relative pointer with no error at
    # all.  results/2026-12-11-entry-exec2's E2/E2c took both from the vendor 1.2.0 plan
    # (sub_base 0x948, exec_params_sub 0x90) and wrote into a container whose image starts at
    # 0x898, so the program ran with a0 = image+0x140 instead of +0x80 (every runtime slot read
    # 0xC0 high) and a6 = image+0xC0 instead of +0x10 (the whole mailbox pair, including the
    # completion gate's 0x2C read, 0xB0 high).  Both numbers are now measured from the file
    # being written; the plan's copies are only cross-checked.
    global EP_SUB_OVERRIDE
    image_base = CSA.parse_layout(bytes(blob))["network_offset"]
    declared_sub = trace["header"].get("sub_base")
    declared_ep = trace["header"]["exec_params_sub"]
    ep_file = exec_params_file_sub(bytes(blob))
    if a.trust_trace_header:
        sub, EP_SUB_OVERRIDE = declared_sub, declared_ep
    else:
        # ---- the origin: known conventions only, and the plan's claim is checked ----------
        # Two coordinate origins are in use: image_base == NNRV (this round's 1.2.0 containers
        # and the round's own shells) and image_base == NNRV - 0x10 (the family
        # rk1828_min_container.py builds, where plans say sub_base = network_offset - 0x10).
        # Anything else means the plan was captured against a different container: the program
        # would still be PLACED correctly (the entry is compensated by sub - NNRV) but the
        # mailbox anchor is formed from MAILBOX_SUB relative to that origin, which is how E2's
        # a6 landed at image+0xC0 instead of +0x10.
        sub = int(a.sub_base, 0) if a.sub_base is not None else (
            declared_sub if declared_sub is not None else image_base)
        if sub not in (image_base, image_base - 0x10):
            raise SystemExit(
                "the plan's header.sub_base is 0x%x but this container's image starts at 0x%x: "
                "neither the NNRV origin nor the 16-byte-prefixed one, so the plan was captured "
                "against another container (E2's was: sub_base 0x948, image 0x898, a6 = "
                "image+0xC0 instead of +0x10).  Re-derive the plan from this container or pass "
                "--sub-base 0x%x (--trust-trace-header reproduces the pre-fix bytes)."
                % (sub, image_base, image_base))
        # ---- exec_params: MEASURED, never taken from the plan -----------------------------
        # The delta an auipc must carry is a difference of FILE offsets, so it is
        # (DMXE - origin) whatever the origin is; the plan's copy of that number is a claim
        # about a different container and was 0x90 (E2 = a0 offset by 0xC0) here.
        EP_SUB_OVERRIDE = ep_file - sub
        if declared_ep != EP_SUB_OVERRIDE:
            print("note: the plan's header.exec_params_sub is 0x%x but exec_params (DMXE) is at "
                  "file 0x%x, i.e. 0x%x relative to the origin 0x%x: emitting the MEASURED value "
                  "(every runtime slot would be 0x%x bytes off otherwise)"
                  % (declared_ep, ep_file, EP_SUB_OVERRIDE, sub, declared_ep - EP_SUB_OVERRIDE),
                  file=sys.stderr)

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
          "no_mailbox_tail": a.no_mailbox_tail, "out_slot": a.out_slot,
          "shared_diagnose": a.shared_diagnose, "preserve_output": a.preserve_output,
          "completion_rechecks": a.completion_rechecks,
          "require_post_submit_status": a.require_post_submit_status,
          "require_submission_status": a.require_submission_status}
    if a.input_logical and not a.input_capacity:
        raise SystemExit("--input-logical needs --input-capacity")
    in_capacity = a.input_capacity or DEFAULT_INPUT_CAPACITY
    in_ctl = psw_ctl_offsets(in_capacity)

    global POLL_MASK, POLL_BUSY, POLL_BOUNDED
    POLL_BOUNDED = bool(getattr(a, "bounded_poll", False))
    if a.poll_mask is not None:
        POLL_MASK = int(a.poll_mask, 0)
    if a.poll_busy is not None:
        POLL_BUSY = int(a.poll_busy, 0)
    gate = not a.no_gate
    if GATE_CLOSED_RECORD:
        for _flag, _name in ((a.no_gate, "--no-gate"), (a.diagnose, "--diagnose"),
                             (a.post_submit_wait, "--post-submit-wait"),
                             (a.no_mailbox_tail, "--no-mailbox-tail"),
                             (a.csr_seq, "--csr-seq")):
            if _flag:
                raise SystemExit("--gate-closed-record reads the gate word back through the "
                                 "output window, which %s already owns" % _name)
    lg = {}
    for item in (a.live_groups or "").split(","):
        if item.strip():
            k, v = item.split("=")
            lg[int(k, 0)] = int(v, 0)
    payload_sub = None
    scratch_sub = 0
    pay = bool(a.vector or a.lutext)     # the image payload (e32 groups and/or e16 LUT halfwords)
    if pay:
        # payload lives immediately after the code, so the code size must be known first:
        # pass 1 emits no payload, pass 2 places it on the next 8-byte boundary.
        asm1, nw1, _, _ = build(trace, 0x0, gate=gate, vector=a.vector, emit_payload=False,
                                scratch_sub=0x3000, live_groups=lg, ack=a.ack, kick_delay=a.kick_delay, diagnose=a.diagnose, stop_after_poll=a.stop_after_poll, init_prefix=a.init_prefix,
                                poll_simple=a.poll_simple, lutext=a.lutext,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        est = 4 * asm1.count("\n") + 64
        code_sub = (int(a.code_sub, 0) if a.code_sub
                    else find_code_sub(bytes(blob), sub, est + 2048))
        # pass 1 must include the scratch-pointer block, otherwise .org for the payload
        # would land before the end of the real code (llvm rejects a backwards .org)
        sc = int(a.scratch_sub, 0) if a.scratch_sub else code_sub + 0x3000
        asm1, _, _, _ = build(trace, code_sub, gate=gate, vector=a.vector, emit_payload=False,
                              scratch_sub=sc, live_groups=lg, ack=a.ack, kick_delay=a.kick_delay, diagnose=a.diagnose, stop_after_poll=a.stop_after_poll, init_prefix=a.init_prefix,
                                poll_simple=a.poll_simple, lutext=a.lutext,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        code_len = len(assemble(asm1, code_sub))
        payload_sub = (code_sub + code_len + 15) & ~15
        if a.payload_sub:
            payload_sub = int(a.payload_sub, 0)
        asm, nwrites, plen, build_anchor = build(trace, code_sub, gate=gate, vector=a.vector,
                                            payload_sub=payload_sub,
                                            scratch_sub=sc, live_groups=lg, ack=a.ack, kick_delay=a.kick_delay,
                                            diagnose=a.diagnose, stop_after_poll=a.stop_after_poll, init_prefix=a.init_prefix,
                                poll_simple=a.poll_simple, lutext=a.lutext,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        prog = assemble(asm, code_sub)
        if not a.replace_code_region and any(blob[sub + code_sub:sub + code_sub + len(prog)]):
            raise SystemExit("target region (code+payload) is not zero-filled")
        if a.replace_code_region:
            lo, hi = CODE_REPLACE_WINDOW
            if code_sub < lo or code_sub + len(prog) > hi:
                raise SystemExit("program 0x%x..0x%x leaves the replaceable window [0x%x,0x%x)"
                                 % (code_sub, code_sub + len(prog), lo, hi))
    else:
        est = 4 * build(trace, 0x0, gate=gate, scratch_sub=0x3000, live_groups=lg, ack=a.ack, kick_delay=a.kick_delay,
                        diagnose=a.diagnose, stop_after_poll=a.stop_after_poll, init_prefix=a.init_prefix,
                                poll_simple=a.poll_simple,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)[0].count("\n") + 128
        code_sub = int(a.code_sub, 0) if a.code_sub else find_code_sub(bytes(blob), sub, est)
        sc = int(a.scratch_sub, 0) if a.scratch_sub else code_sub + 0x3000
        asm, nwrites, _, build_anchor = build(trace, code_sub, gate=gate,
                                         scratch_sub=sc, live_groups=lg, ack=a.ack, kick_delay=a.kick_delay, diagnose=a.diagnose, stop_after_poll=a.stop_after_poll, init_prefix=a.init_prefix,
                                poll_simple=a.poll_simple,
                                runtime_branch=a.runtime_branch, branch_too=a.branch_too, **pw)
        prog = assemble(asm, code_sub)

    scratch_sub = sc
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
    if not a.replace_code_region and any(blob[sub + scratch_sub:sub + scratch_sub + 4 * nscr]):
        raise SystemExit("diagnostic scratch region 0x%x is not zero-filled" % scratch_sub)
    if a.replace_code_region and scratch_sub + 4 * nscr > CODE_REPLACE_WINDOW[1]:
        raise SystemExit("scratch block 0x%x would run into the data range at 0x%x"
                         % (scratch_sub, CODE_REPLACE_WINDOW[1]))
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
                          csr_seq=([0, PSW_DONE_SAMPLE] if (a.post_submit_wait or a.require_post_submit_status or a.require_submission_status) else None),
                          drop_addrs=({0xFFF00040, 0xFFF00804}
                                      if ((a.post_submit_wait and not fault_owned_used) or
                                          ((a.require_post_submit_status or a.require_submission_status) and a.branch_too))
                                      else None),
                          slot_model=parse_verify_slots(a.verify_slots),
                          resolve_src=bool(getattr(a, "verify_src", False)),
                          sub_override=sub if getattr(a, "verify_src", False) else None,
                          ep_override=(EP_SUB_OVERRIDE if getattr(a, "verify_src", False)
                                       else None))
        # every pc-relative pointer must land where the vendor form puts it, checked on
        # the emitted bytes: a6 (mailbox) = image_base+0x10, a0 (exec_params) = +ep_sub
        want = {R_MBOX: (1, MAILBOX_SUB)}
        if not scratch_sub:
            # whenever a scratch block is used, a0 is later reused as the scratch pointer, so
            # its final value is legitimately not exec_params; a6 is always checked
            # the value the build actually used: measured from the image (EP_SUB_OVERRIDE)
            # unless the caller pinned it, never a second read of the same plan header
            want[R_EP] = (1, EP_SUB_OVERRIDE if EP_SUB_OVERRIDE is not None
                          else trace["header"]["exec_params_sub"])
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
    if OWN_BOOT:
        # the runtime enters 16 bytes before the program; the vendor used to own
        # those four instructions, nops are enough (C-1635)
        t = sub + code_sub - 16
        blob[t:t + 16] = b"\x13\x00\x00\x00" * 4
    blob[off:off + len(prog)] = prog
    magic = bytes(blob).find(b"NNRV")
    ent_base = magic - sub
    old = struct.unpack_from("<I", blob, magic + 0x08)[0]
    if getattr(a, "keep_entry", False):
        struct.pack_into("<I", blob, magic + 0x08, old)   # --keep-entry: leave the entry untouched
    else:
        struct.pack_into("<I", blob, magic + 0x08, code_sub - ent_base)   # entry is magic-relative
    open(a.out, "wb").write(bytes(blob))
    rec = {"trace": os.path.abspath(a.trace), "model": os.path.abspath(a.model),
           "out": os.path.abspath(a.out),
           "code_sub": hex(code_sub), "code_file": hex(off),
           "program_bytes": len(prog), "device_writes": nwrites,
           "entry_kept": bool(getattr(a, "keep_entry", False)),
           "entry": {"old": hex(old), "new": hex(old if getattr(a, "keep_entry", False) else code_sub - ent_base),
                     "new_sub": hex(code_sub), "entry_base": hex(ent_base)},
           "self_check": self_check,
           "self_check_exit": exit_info if not a.no_verify else None,
           "expected_tail_pc": hex(tail_pc),
           "scratch_sub": hex(scratch_sub) if scratch_sub else None,
           "gate": ("post-submit wait: report unconditional, verdict in the diagnostic block"
                    if a.post_submit_wait else
                    ("diagnostic report unconditional; reason is not a numeric verdict" if a.diagnose else
                     ("vendor (0x2c bit0)" if not a.no_gate else "DISABLED (diagnostic)"))),
           "group_write": ("vle32.v/vse32.v burst" if a.vector else "individual sw")
           + (" + vle16.v/vse16.v e16 bursts" if a.lutext else ""),
           "lutext": bool(a.lutext),
           "diagnose": bool(a.diagnose),
           "preserve_output": bool(a.preserve_output),
           "completion_rechecks": a.completion_rechecks,
           "require_post_submit_status": a.require_post_submit_status,
           "require_submission_status": a.require_submission_status,
           "poll_owners": poll_owners(trace) if a.require_submission_status else None,
           "verification_csr_sequence": ([0, PSW_DONE_SAMPLE]
                                         if (a.post_submit_wait or a.require_post_submit_status or a.require_submission_status) else None),
           "output_contract": ("numeric after all polls; diagnostic block on abort"
                               if a.preserve_output else
                               ("diagnostic block" if a.diagnose else "numeric")),
           "diagnostic_ring": ({"slots": 6, "raw_offset": SC_POLL_RAW,
                                "iterations_offset": SC_POLL_IT,
                                "slot_for_stage": "(stage - 1) % 6"}
                               if a.shared_diagnose else None),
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
           "csr_seq": ({"base": hex(CSR_SEQ_BASE), "record_bytes": CSR_SEQ_REC,
                        "sentinel": hex(CSR_SEQ_SENT), "count": len(CSR_SEQ_LOG),
                        "tag_offset": 16,
                        "samples": [{"index": i, "offset": hex(seq_offset(i)),
                                     "label": lab} for i, lab in CSR_SEQ_LOG]}
                       if CSR_SEQ else None),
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
