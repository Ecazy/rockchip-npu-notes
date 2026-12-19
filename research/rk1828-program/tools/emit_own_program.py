#!/usr/bin/env python3
"""Route E v0: put our own compiled RV32 program into an .rknn and run it.

Two modes:

  sentinel     write a sentinel word into the model's output tensor (exec_params.io_addr[1]),
               signal completion (PC+0x60 = 1), spin.
  write-jump   write one byte at a chosen sub-image offset, then jump to the vendor entry.
               Use this to prove execution: pick a field whose effect on the model output is
               already known from a static patch, so the resulting checksum is a fingerprint.

The program is placed in the zero-filled gap between the end of the vendor code (0xfaba)
and the register-table region (0x19ae0), and only the boot header's entry_point is changed.
Position independence is done the vendor way (auipc + constant delta), because the runtime
load base is unknown.

Usage:
  python3 emit_own_program.py --model m.rknn --out o.rknn --mode sentinel
  python3 emit_own_program.py --model m.rknn --out o.rknn --mode write-jump \
      --target-sub 0x1e294 --value 0x1e --entry-sub 0xa200
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

SUB_OFF = 0x9E0
BOOT_ENTRY = 0x08
IO_ADDR1 = 144
CODE_SUB_DEFAULT = 0x10000



MAGIC_NNRV = b"NNRV"
EXEC_PARAMS_MAGIC = struct.pack("<I", 0x45584D44)   # "DMXE" at exec_params+0x00


def exec_params_sub(data: bytes) -> int:
    """Sub-container offset of exec_params, measured exactly like code_sub.

    Both code_sub and this value are relative to the NNRV magic (C-42), so the auipc delta the
    program bakes is (exec_params_sub - code_sub).  The offset differs per container (0x60 for
    the 2026-12-05 m46a/own3 family, 0x80 elsewhere), so it must be read out of the image
    instead of assumed: a wrong value makes every slot read return garbage, which shows up as
    'the program writes zeros' (C-732/C-735).
    """
    magic = data.find(MAGIC_NNRV)
    if magic < 0:
        raise SystemExit("NNRV magic missing; cannot place exec_params")
    hit = data.find(EXEC_PARAMS_MAGIC, magic)
    if hit < 0:
        raise SystemExit("exec_params magic (DMXE) not found after NNRV")
    off = hit - magic
    if not 0 < off < 0x1000:
        raise SystemExit("implausible exec_params offset 0x%x" % off)
    return off


def _pcrel(code_sub: int, dst_sub: int) -> tuple[int, int]:
    """Return (hi20, lo12) such that PC(code_sub) + (hi<<12) + lo == dst_sub."""
    d = (dst_sub - code_sub) & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = d - (hi << 12)
    lo = ((lo & 0xFFF) ^ 0x800) - 0x800
    return hi, lo


def _assemble(asm: str, code_sub: int) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        s, o, b = (os.path.join(td, n) for n in ("p.s", "p.o", "p.bin"))
        open(s, "w").write(asm)
        # no +c / .option norvc: every instruction is 4 bytes, so the injected block can be
        # byte-for-byte verified by disassembly before it ever touches the device
        subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v",
                        "-filetype=obj", s, "-o", o], check=True, capture_output=True)
        subprocess.run(["llvm-objcopy-16", "-O", "binary", "--only-section=.text",
                        o, b], check=True, capture_output=True)
        blob = open(b, "rb").read()
        assert all(x == 0 for x in blob[:code_sub]), "unexpected non-zero .org padding"
        return blob[code_sub:]


HEADER = """
    .option norvc
    .section .text,"ax",@progbits
    .org {code}
    .globl _prog
_prog:
"""


def build_sentinel(code_sub: int, sentinel: int) -> bytes:
    hi, lo = _pcrel(code_sub, 0x80)          # exec_params
    asm = HEADER.format(code=hex(code_sub)) + f"""
    auipc  a0, 0
    lui    t3, {hi}
    addi   t3, t3, {lo}
    add    a0, a0, t3               # a0 = exec_params
    lw     a1, {IO_ADDR1}(a0)       # a1 = io_addr[1] low 32 bits
    li     t2, {hex(sentinel)}
    sw     t2, 0(a1)                # sentinel -> output tensor
    lui    t0, 0xfff00
    li     t1, 1
    sw     t1, 96(t0)               # PC+0x60 = 1
1:  j      1b
"""
    return _assemble(asm, code_sub)


def build_writes(code_sub: int, pairs, sentinel_read_addr=None) -> bytes:
    """Write a list of (absolute_addr, value) pairs, then signal completion and spin.

    With `sentinel_read_addr`, the program additionally reads that low device address and
    stores (value >> 16) into 0x70 -- mirroring the vendor's boot handshake, to test whether
    that handshake is what makes a DDMA write acceptable.
    """
    body = []
    for addr, val in pairs:
        body.append("    li    t0, %d" % addr)
        body.append("    li    t1, %d" % val)
        body.append("    sw    t1, 0(t0)")
    if sentinel_read_addr is not None:
        body.append("    li    t0, %d" % sentinel_read_addr)
        body.append("    lw    t1, 0(t0)")
        body.append("    srli  t1, t1, 16")
        body.append("    li    t0, 112")
        body.append("    sw    t1, 0(t0)")
    asm = HEADER.format(code=hex(code_sub)) + "\n".join(body) + f"""
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)
1:  j      1b
"""
    return _assemble(asm, code_sub)


def build_probe(code_sub: int, exec_params_sub: int, io_addr_off: int,
                reads: list[tuple[str, int]]) -> bytes:
    """Read a list of device registers / CSRs and publish them into the output tensor.

    This is the *read* half of the observation channel: unlike writes into the output
    buffer (which the runtime takes away before our completion signal, see U-12), a read
    made here and stored to `io_addr[1]` is visible to the host because the host reads the
    output tensor only after our `PC+0x60 = 1`.

    `reads` is a list of ("abs", addr) for the low device window (<0x1000, absolute) or
    ("csr", num). Each value becomes one 32-bit word of the output tensor, in order.
    """
    hi, lo = _pcrel(code_sub, exec_params_sub)
    body = [
        "    auipc  a0, 0",
        "    lui    t3, %d" % hi,
        "    addi   t3, t3, %d" % lo,
        "    add    a0, a0, t3                  # a0 = exec_params",
        "    lw     a1, %d(a0)                  # a1 = io_addr[1] (output tensor)"
        % io_addr_off,
    ]
    for i, (kind, arg) in enumerate(reads):
        if kind == "abs":
            body.append("    li     t0, %d" % arg)
            body.append("    lw     t1, 0(t0)")
        elif kind == "csr":
            body.append("    csrr   t1, %d" % arg)
        elif kind == "ep":
            body.append("    lw     t1, %d(a0)" % arg)
        else:
            raise SystemExit("unknown read kind %r" % kind)
        body.append("    sw     t1, %d(a1)" % (4 * i))
    asm = HEADER.format(code=hex(code_sub)) + "\n".join(body) + f"""
    lui   t0, 1048320                     # 0xfff00000 = PC block
    li    t1, 1
    sw    t1, 96(t0)                      # PC+0x60 = 1 (completion)
1:  j      1b
"""
    return _assemble(asm, code_sub)


def build_trace_i(code_sub: int, exec_params_sub: int, io_off: int, blocks: int,
                  skip: int) -> bytes:
    """Instruction-level execution trace on the RV32 side.

    Each traced block is [auipc t1, 0 ; sw t1, 4*i(a1)]: the pair publishes the address of
    the auipc that actually executed, so the output words are runtime addresses, not
    literals baked in by the tool.  One block (--trace-skip) is jumped over: its slot must
    stay 0 while its neighbours are filled, which separates a real trace from a static
    image dump.
    """
    hi, lo = _pcrel(code_sub, exec_params_sub)
    body = [
        "    auipc  a0, 0",
        "    lui    t3, %d" % hi,
        "    addi   t3, t3, %d" % lo,
        "    add    a0, a0, t3",
        "    lw     a1, %d(a0)" % io_off,
    ]
    for i in range(blocks):
        if i == skip:
            body.append("    j      tr%d" % i)
        body.append("    auipc  t1, 0")
        body.append("    sw     t1, %d(a1)" % (4 * i))
        if i == skip:
            body.append("tr%d:" % i)
    asm = HEADER.format(code=hex(code_sub)) + "\n".join(body) + f"""
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)
1:  j      1b
"""
    return _assemble(asm, code_sub)


def build_csr_kick(code_sub: int, exec_params_sub: int, io_off: int, csr_base: int,
                   csr_count: int, mmio: list[int], delay: int) -> bytes:
    """Read a CSR block and an MMIO block, issue an empty kick, read them again, publish.

    Purpose: find a READABLE DPU-side completion/exception register.  The empty kick
    (0xFFF00808 = 1) is the known-benign form (CLAIMS C-1003/C-1004): it raises the busy
    bit without any task behind it, so any counter that moves must belong to the DPU
    side rather than to our own writes.
    """
    hi, lo = _pcrel(code_sub, exec_params_sub)
    body = [
        "    auipc  a0, 0",
        "    lui    t3, %d" % hi,
        "    addi   t3, t3, %d" % lo,
        "    add    a0, a0, t3",
        "    lw     a1, %d(a0)                  # a1 = output tensor" % io_off,
    ]
    n = 0

    def emit_block(prefix: str) -> list[str]:
        nonlocal n
        out = []
        for i in range(csr_count):
            out += ["    csrr   t1, %d" % (csr_base + i), "    sw     t1, %d(a1)" % (4 * n)]
            n += 1
        for addr in mmio:
            out += ["    li     t0, %d" % (addr & 0xFFFFFFFF), "    lw     t1, 0(t0)",
                    "    sw     t1, %d(a1)" % (4 * n)]
            n += 1
        return out

    body += emit_block("pre")
    body += ["    li     t0, 0xfff00808", "    li     t1, 1", "    sw     t1, 0(t0)     # empty kick (offset exceeds the 12-bit immediate)"]
    body += ["    li     t6, 0",
             "kd1:addi   t6, t6, 1",
             "    li     t1, %d" % delay,
             "    blt    t6, t1, kd1"]
    body += emit_block("post")
    asm = HEADER.format(code=hex(code_sub)) + "\n".join(body) + f"""
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)
1:  j      1b
"""
    return _assemble(asm, code_sub)

def build_write_jump(code_sub: int, target_sub: int, value: int, entry_sub: int) -> bytes:
    th, tl = _pcrel(code_sub, target_sub)
    eh, el = _pcrel(code_sub, entry_sub)
    asm = HEADER.format(code=hex(code_sub)) + f"""
    auipc  a0, 0                    # a0 = code_sub
    lui    t4, {th}
    addi   t4, t4, {tl}
    add    t4, t4, a0               # t4 = target_sub
    li     t5, {value}
    sb     t5, 0(t4)
    lui    t3, {eh}
    addi   t3, t3, {el}
    add    a0, a0, t3               # a0 = entry_sub
    jalr   x0, 0(a0)
"""
    return _assemble(asm, code_sub)


SLOT_EP = {"const_addr": 0x08, "core_mask": 0x50, "io_addr0": 0x88,
           "io_addr1": 0x90, "io_addr2": 0x98}
SLOT_MASK = 0x3FFFFFFF
CSR_STATUS = 2000          # csrr 0x7D0: the vendor's busy/fault word (CLAIMS C-73)
DATA_MARKER_HI, DATA_MARKER_LO = 0x7ABCD, 0x123   # placeholder patched after assembly
IMAGE_DATA_OFF = 0x2000    # where the via-image word block sits, relative to code_sub
MMIO_PROBE = (0xFFF04010, 0xFFF04030, 0xFFF04034, 0xFFF05030, 0xFFF05038,
              0xFFF05050, 0xFFF05054, 0xFFF05058, 0xFFF0505C)


def build_kick_probe(code_sub: int, exec_params_sub: int, io_addr_off: int, events,
                     samples: int = 16, delay: int = 96, sentinel: int = 0xA5A50001,
                     byte_offset: int = 0, summary: bool = False, prefill: bool = False,
                     boot: bool = False, readback_mmio: bool = False,
                     via_image: bool = False, boot_min=None, with_polls: bool = False,
                     poll_bound: int = 200000, vector_bursts: bool = False,
                     mailbox: bool = False, block_bursts: bool = False,
                     busy_bound: int = 4096, final_wait: int = 0, burst_gap: int = 0,
                     deliver_copy: int = 0, deliver_copy_src: int = 0,
                     wait_after_kick: int = 0,
                     swap_io: bool = False,
                     kick_gap: int = 0,
                     loop_bursts: bool = False) -> bytes:
    """Replay a plan with our own straight-line RV32, then sample and publish.

    Everything the plan says is written the way the plan says: slot-backed words are resolved
    at run time from exec_params (never baked as the emulator's sentinels), and bursts are
    expanded into scalar stores (the form every device-proven container of ours uses).
    """
    hi, lo = _pcrel(code_sub, exec_params_sub)
    body = []
    body += [
        "    auipc  a0, 0",
        "    lui    t3, %d" % hi,
        "    addi   t3, t3, %d" % lo,
        "    add    a0, a0, t3                    # a0 = exec_params",
        "    lw     a1, %d(a0)                    # a1 = io_addr[1] (output tensor)"
        % io_addr_off,
    ]
    if via_image or block_bursts or loop_bursts:
        # The anchor must NOT be emitted before the a0/a1 setup (C-824: the runtime keeps
        # the entry register state), so its pc is not known here -- emit a marker and patch
        # the delta after assembly (see DATA_MARKER below).
        anchor_reg = "a6" if via_image else "a3"
        body += ["_dhi:  auipc  %s, %%pcrel_hi(_data_blob)" % anchor_reg,
                 "    addi   %s, %s, %%pcrel_lo(_dhi)" % (anchor_reg, anchor_reg)]

    data_words = []
    poll_id = 0
    burst_seq = [0]
    MAILBOX_OFF = 0x1800
    anchor_done = [False]
    addr_base = [None]

    def _t0_for(addr):
        # reuse t0 as a 2 KB window base: neighbouring descriptor writes then cost one
        # `sw off(t0)` instead of a full `li t0,addr` (C-933).  Any other writer of t0 must
        # call _t0_reset() first.
        base = addr & ~0x7FF
        off = addr - base
        if addr_base[0] != base:
            body.append("    li     t0, %d" % base)
            addr_base[0] = base
        return off

    def _t0_reset():
        addr_base[0] = None

    def plain(addr, value, from_image=False):
        off = _t0_for(addr)
        if from_image:
            data_words.append(value & 0xFFFFFFFF)
            body.append("    lw     t1, 0(a6)                     # image word")
            body.append("    addi   a6, a6, 4")
        else:
            body.append("    li     t1, %d" % (value & 0xFFFFFFFF))
        body.append("    sw     t1, %d(t0)" % off if off else "    sw     t1, 0(t0)")

    def slot(addr, name, addend):
        off_s = _t0_for(addr)
        if name == "internal_addr":
            # per-core table: exec_params+0x10 + 8*core_id
            body.extend(["    lw     t2, 4(a0)",
                         "    slli   t4, t2, 3",
                         "    add    t4, a0, t4",
                         "    lw     t2, 16(t4)"])
        elif name in SLOT_EP:
            off = SLOT_EP[name]
            if swap_io and name == "io_addr0":
                off = SLOT_EP["io_addr1"]
            elif swap_io and name == "io_addr1":
                off = SLOT_EP["io_addr0"]
            body.append("    lw     t2, %d(a0)" % off)
        else:
            raise SystemExit("kick-probe: unsupported slot %r" % name)
        if addend:
            body.append("    li     t3, %d" % (addend & 0xFFFFFFFF))
            body.append("    add    t2, t2, t3")
        # SLOT_MASK is hoisted into a4 once per program (C-933 size work)
        body.append("    and    t2, t2, a4")
        body.append("    sw     t2, %d(t0)" % off_s if off_s else "    sw     t2, 0(t0)")

    if boot_min:
        # C-778: of the vendor's entry block only the status read and the 0x70 heartbeat are
        # load-bearing; its DMA writes carry vendor-image addresses and stall OUR image (C-802).
        if boot_min in (True, "both", "load"):
            body += ["    lw     t1, 4(zero)",
                     "    srli   t1, t1, 16"]
        if boot_min in (True, "both", "store"):
            body += ["    sw     t1, 0x70(zero)"]

    if boot:
        # The vendor's full entry block - unusable for us (C-802/C-822), kept for experiments.
        body += ["    li     t0, 0xFFF02400",
                 "    li     t1, 0x3BAA4",
                 "    sw     t1, 4(t0)",
                 "    li     t2, 0x30030000",
                 "    sw     t2, 8(t0)",
                 "    li     t3, 0x0801C000",
                 "    sw     t3, 0x4C(t0)",
                 "    lw     t1, 4(zero)",
                 "    srli   t1, t1, 16",
                 "    sw     t1, 0x70(zero)"]

    if prefill:
        # A known value in the delivery target: if it survives the plan, the DPU never wrote
        # to io_addr[1]; if it is replaced, the delivery ran (C-792).
        body += ["    li     t1, 0x3C003C00              # two fp16 1.0",
                 "    sw     t1, 0(a1)",
                 "    sw     t1, 4(a1)",
                 "    sw     t1, 8(a1)",
                 "    sw     t1, 12(a1)"]

    if with_polls:
        body += ["    li     t5, 0                      # polls that never saw completion"]

    body += ["    li     a4, %d                      # slot mask, hoisted" % SLOT_MASK]
    for ev in events:
        kind = ev.get("kind")
        if wait_after_kick and kind == "w" and ev.get("addr") == 0xFFF00808:
            _t0_reset()
            wl = "wk%d" % len(body)
            body += ["    li     t6, %d" % wait_after_kick,
                     wl + ": csrr   t1, %d" % CSR_STATUS,
                     "    bltz   t1, " + wl + "                 # spin while busy",
                     "    addi   t6, t6, -1",
                     "    bnez   t6, " + wl]
        if kick_gap and kind == "w" and ev.get("addr") == 0xFFF00808:
            kg = "kg%d" % len(body)
            _t0_reset()
            body += ["    li     t5, %d" % kick_gap,
                     kg + ": addi   t5, t5, -1",
                     "    bnez   t5, " + kg]
        if kind == "poll":
            if not with_polls:
                continue
            poll_id += 1
            _t0_reset()
            p1, p2, p3, p4 = ("p%d_a" % poll_id, "p%d_b" % poll_id,
                              "p%d_c" % poll_id, "p%d_d" % poll_id)
            # the vendor's shape (C-73): wait for the busy bit, then wait for it to clear.
            # Named labels: the summary/delay loops use numeric labels 1-4, and a numeric
            # `1b` inside a poll would silently bind to the wrong one.
            body += ["    li     t6, 0",
                     p1 + ":  csrr   t0, " + str(CSR_STATUS),
                     "    li     t1, 0x80000300",
                     "    and    t0, t0, t1",
                     "    li     t1, 0x80000000",
                     "    beq    t0, t1, " + p2,
                     "    addi   t6, t6, 1",
                     "    li     t1, %d" % busy_bound,
                     "    blt    t6, t1, " + p1,
                     p2 + ":  li     t6, 0",
                     p3 + ":  csrr   t0, " + str(CSR_STATUS),
                     "    beqz   t0, " + p4,
                     "    li     t1, 0x80000300",
                     "    and    t0, t0, t1",
                     "    li     t1, 0x80000000",
                     "    bne    t0, t1, " + p4,
                     "    addi   t6, t6, 1",
                     "    li     t1, " + str(poll_bound),
                     "    blt    t6, t1, " + p3,
                     "    addi   t5, t5, 1",
                     p4 + ":"]
            continue
        if kind == "r":
            # the vendor interleaves reads with its streaming writes; some of those reads are
            # load-bearing (they pace the data port), so replay them in place (C-957).
            _t0_reset()
            body += ["    li     t0, %d" % (ev["addr"] & 0xFFFFFFFF),
                     "    lw     t1, 0(t0)"]
            continue
        if kind == "v":
            words = list(ev.get("words") or ())
            srcs = ev.get("srcs") or []
            has_src = any(isinstance(s, dict) and isinstance(s.get("slot"), str) for s in srcs)
            if loop_bursts and not has_src and words:
                # a runtime loop per burst: same back-to-back stores, 9 instructions per burst
                # instead of 4 per word.  layer0's 7 792 words do not fit any other way (C-932).
                data_words.extend(w & 0xFFFFFFFF for w in words)
                _t0_reset()
                burst_seq[0] += 1
                lab = "bl%d" % burst_seq[0]
                body += ["    li     t0, %d" % (ev["addr"] & 0xFFFFFFFF),
                         "    li     t2, %d" % len(words),
                         lab + ":  lw     t1, 0(a3)",
                         "    sw     t1, 0(t0)",
                         "    addi   a3, a3, 4",
                         "    addi   t0, t0, 4",
                         "    addi   t2, t2, -1",
                         "    bnez   t2, " + lab]
                if burst_gap:
                    g = "bg%d" % burst_seq[0]
                    body += ["    li     t5, %d" % burst_gap,
                             g + ": addi   t5, t5, -1",
                             "    bnez   t5, " + g]
                continue
            if block_bursts and not has_src and words:
                # the vendor's inner loop: descriptor words are lw/sw pairs back to back, with
                # the addresses walking forward by 4 -- no `li` between two stores.
                data_words.extend(w & 0xFFFFFFFF for w in words)
                _t0_reset()
                body += ["    li     t0, %d" % (ev["addr"] & 0xFFFFFFFF)]
                for _ in words:
                    body += ["    lw     t1, 0(a3)",
                             "    sw     t1, 0(t0)",
                             "    addi   a3, a3, 4",
                             "    addi   t0, t0, 4"]
                continue
            if vector_bursts and not has_src and words:
                # the vendor's form: one vector load from the image block + one vector store.
                # The anchor is set up HERE, not at entry: clobbering a register before the
                # a0/exec_params setup is what broke C-824's program.
                if not anchor_done[0]:
                    body += ["    auipc  a3, 0                          # data-block anchor",
                             "    li     t4, %d" % IMAGE_DATA_OFF,
                             "    add    a3, a3, t4"]
                    anchor_done[0] = True
                start = len(data_words)
                data_words.extend(w & 0xFFFFFFFF for w in words)
                body += ["    li     t0, %d" % (ev["addr"] & 0xFFFFFFFF),
                         "    li     t1, %d" % len(words),
                         "    vsetvli zero, t1, e32, m8, ta, ma",
                         "    vle32.v v8, (a3)",
                         "    vse32.v v8, (t0)"]
                if len(words) * 4 <= 2047:
                    body.append("    addi   a3, a3, %d" % (4 * len(words)))
                else:
                    body += ["    li     t4, %d" % (4 * len(words)),
                             "    add    a3, a3, t4"]
                continue
            if loop_bursts and words and has_src:
                # a mixed burst: constant runs go through the data block + a tight loop, the
                # slot-derived pointer words stay scalar.  Order is preserved (C-934).
                _t0_reset()
                i = 0
                n = len(words)
                while i < n:
                    si = srcs[i] if i < len(srcs) else None
                    if isinstance(si, dict) and isinstance(si.get("slot"), str):
                        slot(ev["addr"] + 4 * i, si["slot"], si.get("addend", 0))
                        i += 1
                        continue
                    j = i
                    while j < n:
                        sj = srcs[j] if j < len(srcs) else None
                        if isinstance(sj, dict) and isinstance(sj.get("slot"), str):
                            break
                        j += 1
                    run = words[i:j]
                    data_words.extend(w & 0xFFFFFFFF for w in run)
                    burst_seq[0] += 1
                    lab = "bl%d" % burst_seq[0]
                    body += ["    li     t0, %d" % (ev["addr"] + 4 * i),
                             "    li     t2, %d" % len(run),
                             lab + ":  lw     t1, 0(a3)",
                             "    sw     t1, 0(t0)",
                             "    addi   a3, a3, 4",
                             "    addi   t0, t0, 4",
                             "    addi   t2, t2, -1",
                             "    bnez   t2, " + lab]
                    _t0_reset()
                    i = j
                continue
            for i, w in enumerate(words):
                s = srcs[i] if i < len(srcs) else None
                addr = ev["addr"] + 4 * i
                if isinstance(s, dict) and isinstance(s.get("slot"), str):
                    slot(addr, s["slot"], s.get("addend", 0))
                else:
                    plain(addr, w, from_image=via_image)
            continue
        s = ev.get("src")
        if isinstance(s, dict) and isinstance(s.get("slot"), str):
            slot(ev["addr"], s["slot"], s.get("addend", 0))
        else:
            plain(ev["addr"], ev["value"])

    base_reg = "a1"
    if byte_offset:
        body += ["    li     t2, %d" % (byte_offset & 0xFFFFFFFF),
                 "    add    a2, a1, t2                  # publish window"]
        base_reg = "a2"
    if summary:
        body += ["    li     t5, 0",
                 "    li     t6, 0                      # first sample",
                 "    li     t4, 0                      # last sample"]
        # (t5 already counts poll timeouts; do not clobber it when polls are on)
        if not with_polls:
            body += ["    li     t5, 0                      # busy samples"]
        else:
            body += ["    mv     t3, t5",
                     "    li     t5, 0                      # busy samples",
                     "    mv     t2, t3                      # saved timeouts"]
        for i in range(samples):
            body += ["    li     t3, %d" % delay,
                     "1:  addi   t3, t3, -1",
                     "    bnez   t3, 1b",
                     "    csrr   t1, %d" % CSR_STATUS,
                     "    bnez   t6, 2f",
                     "    add    t6, t1, zero",
                     "2:  add    t4, t1, zero",
                     "    li     t0, 0x80000000",
                     "    and    t0, t1, t0",
                     "    beqz   t0, 3f",
                     "    addi   t5, t5, 1",
                     "3:"]
        body += ["    li     t3, 1000000                # wait for the task to go idle",
                 "4:  csrr   t1, %d" % CSR_STATUS,
                 "    beqz   t1, 5f",
                 "    addi   t3, t3, -1",
                 "    bnez   t3, 4b",
                 "5:"]
        if prefill:
            for i in range(4):
                body += ["    lw     t1, %d(a1)" % (4 * i),
                         "    sw     t1, %d(%s)                     # io[%d] after the plan"
                         % (16 + 4 * i, base_reg, 2 * i)]
        body += ["    sw     t5, 0(%s)                     # busy samples" % base_reg,
                 "    sw     t6, 4(%s)                     # first sample" % base_reg,
                 "    sw     t4, 8(%s)                     # last sample" % base_reg]
        body += ["    mv     t1, t2",
                 "    sw     t1, 12(%s)                    # poll timeouts (first half)" % base_reg
                 ] if with_polls else []
        body += ["    li     t1, %d" % (sentinel & 0xFFFFFFFF),
                 "    sw     t1, %d(%s)                    # sentinel: the program ran"
                 % (4 * samples + 16, base_reg)]
    else:
        for i in range(samples):
            body += ["    li     t3, %d" % delay,
                     "1:  addi   t3, t3, -1",
                     "    bnez   t3, 1b",
                     "    csrr   t1, %d" % CSR_STATUS,
                     "    sw     t1, %d(%s)                    # sample %d"
                     % (4 * i, base_reg, i)]
        body += ["    li     t1, %d" % (sentinel & 0xFFFFFFFF),
                 "    sw     t1, %d(%s)                    # sentinel: the program ran"
                 % (4 * samples, base_reg)]
    if readback_mmio:
        for i, addr in enumerate(MMIO_PROBE):
            body += ["    li     t0, %d" % (addr & 0xFFFFFFFF),
                     "    lw     t1, 0(t0)",
                     "    sw     t1, %d(%s)                    # mmio %#x"
                     % (128 + 4 * i, base_reg, addr)]

    if final_wait:
        # H-completion-2: is the host tearing the run down before the DPU's delivery lands?
        body += ["    li     t3, %d" % final_wait,
                 "fw:  addi   t3, t3, -1",
                 "    bnez   t3, fw"]

    if mailbox:
        # the vendor's completion path (C-73): a6 = image_base + 0x10, write 0x1C/0x20,
        # read 0x2C.  The block sits at a FIXED offset so the auipc delta is a constant.
        body += ["    .org %d" % (code_sub + MAILBOX_OFF),
                 "    auipc  a6, 0",
                 "    li     t4, %d" % (0x10 - MAILBOX_OFF),
                 "    add    a6, a6, t4                   # a6 = image_base + 0x10",
                 "    li     t1, 0",
                 "    sw     t1, 0xc(a6)                  # sub 0x1C: return code 0",
                 "    li     t1, 0xcaffe000",
                 "    sw     t1, 0x10(a6)                 # sub 0x20: magic",
                 "    lw     t1, 0x1c(a6)                 # sub 0x2C: gate word",
                 "    andi   t1, t1, 1",
                 "    sw     t1, 64(a1)                   # publish the gate bit (io+0x40)"]
    if deliver_copy:
        # the vendor delivers into io buffer 0 while the host hands back io buffer 1 (C-1253)
        body += ["    lw     t0, 136(a0)                    # src = io_addr0",
                 "    li     t4, %d" % (deliver_copy_src * 0x50000),
                 "    add    t0, t0, t4                     # skip to io buffer N",
                 "    lw     t1, 144(a0)                    # dst = io_addr1",
                 "    li     t2, %d" % deliver_copy,
                 "dc: lw     t3, 0(t0)",
                 "    sw     t3, 0(t1)",
                 "    addi   t0, t0, 4",
                 "    addi   t1, t1, 4",
                 "    addi   t2, t2, -1",
                 "    bnez   t2, dc"]
    asm = HEADER.format(code=hex(code_sub)) + "\n".join(body) + f"""
    lui   t0, 1048320                     # 0xfff00000 = PC block
    li    t1, 1
    sw    t1, 96(t0)                      # PC+0x60 = 1 (completion)
1:  j      1b
"""
    if data_words:
        asm += "    .org %d" % (code_sub + IMAGE_DATA_OFF)
        asm += "\n_data_blob:\n"
        for i in range(0, len(data_words), 8):
            asm += "    .word " + ", ".join(str(w) for w in data_words[i:i+8]) + "\n"
    return _assemble(asm, code_sub)


def build_ramp(code_sub: int, exec_params_sub: int, io_addr_off: int,
               base_value: int = 0xA5A50000, count: int = 16,
               halves: bool = False) -> bytes:
    """Write a known ramp into the output tensor: base|i at word i.  Proves the readback map.

    No CSR sampling: the only question is where a store at io_addr[1] + 4*i lands in the tensor
    the host hands back (C-787 showed the mapping is not the naive one).
    """
    hi, lo = _pcrel(code_sub, exec_params_sub)
    body = [
        "    auipc  a0, 0",
        "    lui    t3, %d" % hi,
        "    addi   t3, t3, %d" % lo,
        "    add    a0, a0, t3                  # a0 = exec_params",
        "    lw     a1, %d(a0)                  # a1 = io_addr[1]" % io_addr_off,
    ]
    for i in range(count):
        if halves:
            # one fp16 in each half: low = 1.0, high = 1.0 + i.  If the host hands back
            # fp16 elements, the readback shows the pair and fixes the mapping (C-787).
            lo = struct.unpack("<H", struct.pack("<e", 1.0))[0]
            hi = struct.unpack("<H", struct.pack("<e", 1.0 + i))[0]
            value = (hi << 16) | lo
        else:
            value = base_value | i
        body += ["    li     t1, %d" % value,
                 "    sw     t1, %d(a1)" % (4 * i)]
    asm = HEADER.format(code=hex(code_sub)) + "\n".join(body) + f"""
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)
1:  j      1b
"""
    return _assemble(asm, code_sub)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("sentinel", "write-jump", "writes", "probe",
                                      "kick-probe", "ramp", "csr-kick", "trace-i"),
                    default="sentinel")
    ap.add_argument("--plan", default=None, help="mode=kick-probe: plan JSON to replay")
    ap.add_argument("--samples", default="16", help="mode=kick-probe: CSR samples")
    ap.add_argument("--start", default=None,
                    help="mode=kick-probe: replay plan[start:events] (delivery-only runs)")
    ap.add_argument("--via-image", action="store_true",
                    help="mode=kick-probe: load descriptor words from the image instead of `li`")
    ap.add_argument("--readback-mmio", action="store_true",
                    help="mode=kick-probe: read the DPU/RDMA descriptor registers after the events")
    ap.add_argument("--loop-bursts", action="store_true",
                    help="mode=kick-probe: emit each burst as a runtime loop (fits layer0)")
    ap.add_argument("--final-wait", default="0",
                    help="mode=kick-probe: idle iterations between the last kick and completion")
    ap.add_argument("--busy-bound", default="4096",
                    help="mode=kick-probe: phase-1 iterations to wait for the busy bit")
    ap.add_argument("--block-bursts", action="store_true",
                    help="mode=kick-probe: descriptor bursts as back-to-back lw/sw pairs")
    ap.add_argument("--mailbox", action="store_true",
                    help="mode=kick-probe: emit the vendor a6 mailbox writes")
    ap.add_argument("--vector-bursts", action="store_true",
                    help="mode=kick-probe: write descriptor bursts with vle32/vse32 (vendor form)")
    ap.add_argument("--poll-bound", default="200000",
                    help="mode=kick-probe: bounded wait for completion; timeouts are counted")
    ap.add_argument("--with-polls", action="store_true",
                    help="mode=kick-probe: emit the vendor busy/idle poll at each poll event")
    ap.add_argument("--boot-min", nargs="?", const="both", default=None, choices=["both", "load", "store"],
                    help="mode=kick-probe: emit only the status read + 0x70 heartbeat")
    ap.add_argument("--boot", action="store_true",
                    help="mode=kick-probe: emit the vendor entry block (DDMA + status read)")
    ap.add_argument("--prefill", action="store_true",
                    help="mode=kick-probe: write 1.0 into io[0:8] first and report it after")
    ap.add_argument("--events", default=None,
                    help="mode=kick-probe: replay exactly this many plan events (bisect ladder)")
    ap.add_argument("--summary", action="store_true",
                    help="mode=kick-probe: publish busy-count/first/last after the task idles")
    ap.add_argument("--ramp-halves", action="store_true",
                    help="mode=ramp: write fp16 pairs (low 1.0, high 1.0+i)")
    ap.add_argument("--delay", default="96", help="mode=kick-probe: delay iterations between samples")
    ap.add_argument("--byte-offset", default="0",
                    help="mode=kick-probe: publish samples at io_addr[1]+N (away from delivery)")
    ap.add_argument("--trace-blocks", default="6", help="mode=trace-i: number of traced blocks")
    ap.add_argument("--trace-skip", default="2",
                    help="mode=trace-i: block index to jump over (its slot must stay 0)")
    ap.add_argument("--csr-base", default="0x7d0", help="mode=csr-kick: first CSR to read")
    ap.add_argument("--csr-count", default="8", help="mode=csr-kick: how many CSRs")
    ap.add_argument("--mmio", default="4294193172,4294195248",
                    help="mode=csr-kick: comma list of absolute MMIO words to read (default "
                         "0xFFF04010,0xFFF05050, both read in earlier rounds)")
    ap.add_argument("--kick-delay", default="64", help="mode=csr-kick: delay iterations after the kick")
    ap.add_argument("--reads", default=None,
                    help="mode=probe: comma list of kind:arg, kind in abs|csr|ep "
                         "(abs=<low dev addr>, csr=<csr num>, ep=<exec_params field offset>)")
    ap.add_argument("--exec-params", default="auto",
                    help="sub-container offset of exec_params (default: read from the image)")
    ap.add_argument("--io-addr-off", default=None,
                    help="byte offset of io_addr[1] inside exec_params (default: 0x90 for v3)")
    ap.add_argument("--writes", default=None,
                    help="mode=writes: 'addr=value,addr=value' (absolute addresses, hex ok)")
    ap.add_argument("--handshake", action="store_true",
                    help="mode=writes: also read dev reg 0x4 and store >>16 into 0x70")
    ap.add_argument("--code-sub", default=hex(CODE_SUB_DEFAULT))
    ap.add_argument("--sentinel", default="0xdeadbeef")
    ap.add_argument("--target-sub", default=None)
    ap.add_argument("--value", default=None)
    ap.add_argument("--entry-sub", default="0xa200")
    ap.add_argument("--json", default=None)
    ap.add_argument("--place-at", default=None,
                    help="sub-image offset used for FILE placement when it differs from the "
                         "address the code runs at (--code-sub). cut-q: code address 0xa100 "
                         "sits at file 0x940+0xa100, i.e. file base is NNRV=0x940, 0xa0 below "
                         "SUB_OFF; pass --place-at 0xa060 to land a 0xa100 program on 0xaa40")
    ap.add_argument("--keep-entry", action="store_true",
                    help="do not rewrite the boot entry field; cut-q's containers keep entry=0 "
                         "and the fixed boot path reaches the code region anyway (CREPRO/C-1188)")
    ap.add_argument("--force-overwrite", action="store_true",
                    help="allow patching a target region that already holds vendor bytes "
                         "(prints how many non-zero bytes are replaced; needed when the "
                         "container has no zero region large enough, e.g. cut-q probes)")
    args = ap.parse_args()

    code_sub = int(args.code_sub, 0)
    data = bytearray(open(args.model, "rb").read())
    src = bytes(data)

    if args.mode == "kick-probe":
        if not args.plan:
            ap.error("mode=kick-probe requires --plan")
        plan = json.load(open(args.plan))["trace"]
        n = len(plan)
        for i, ev in enumerate(plan):          # prefix: up to and including the first kick
            if ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808:
                n = i + 1
                break
        if args.events is not None:            # bisect ladder: explicit prefix length
            n = min(int(args.events, 0), len(plan))
        start = int(args.start, 0) if args.start is not None else 0
        if start:
            n = max(n, start)
        events = plan[start:n]
        io_off = int(args.io_addr_off, 0) if args.io_addr_off else 0x90
        ep = (exec_params_sub(bytes(data)) if args.exec_params == "auto"
              else int(args.exec_params, 0))
        prog = build_kick_probe(code_sub, ep, io_off, events,
                               samples=int(args.samples, 0), delay=int(args.delay, 0),
                               byte_offset=int(args.byte_offset, 0),
                               summary=bool(args.summary), prefill=bool(args.prefill),
                               boot=bool(args.boot), boot_min=(args.boot_min if args.boot_min in ("load", "store") else bool(args.boot_min)),
                               with_polls=bool(args.with_polls),
                               poll_bound=int(args.poll_bound, 0),
                               vector_bursts=bool(args.vector_bursts),
                               mailbox=bool(args.mailbox),
                               block_bursts=bool(args.block_bursts),
                               busy_bound=int(args.busy_bound, 0),
                               final_wait=int(args.final_wait, 0),
                               loop_bursts=bool(getattr(args, "loop_bursts", False)),
                               readback_mmio=bool(args.readback_mmio),
                               via_image=bool(args.via_image))
        detail = {"plan": os.path.abspath(args.plan), "events": n,
                  "kicks": sum(1 for e in events
                               if e.get("kind") == "w" and e.get("addr") == 0xFFF00808),
                  "samples": int(args.samples, 0), "delay": int(args.delay, 0),
                  "exec_params_sub": hex(ep), "io_addr_off": hex(io_off),
                  "target": "io_addr[1] offset 0" }
    elif args.mode == "ramp":
        io_off = int(args.io_addr_off, 0) if args.io_addr_off else 0x90
        ep = (exec_params_sub(bytes(data)) if args.exec_params == "auto"
              else int(args.exec_params, 0))
        prog = build_ramp(code_sub, ep, io_off, halves=bool(args.ramp_halves))
        detail = {"exec_params_sub": hex(ep), "io_addr_off": hex(io_off),
                  "target": "io_addr[1] words 0..15 = 0xA5A50000|i"}
    elif args.mode == "probe":
        if not args.reads:
            ap.error("mode=probe requires --reads")
        reads = []
        for item in args.reads.split(","):
            kind, arg = item.split(":")
            reads.append((kind, int(arg, 0)))
        io_off = int(args.io_addr_off, 0) if args.io_addr_off else 0x90
        ep = (exec_params_sub(bytes(data)) if args.exec_params == "auto"
              else int(args.exec_params, 0))
        prog = build_probe(code_sub, ep, io_off, reads)
        detail = {"reads": [("%s:%s" % (k, hex(a))) for k, a in reads],
                  "exec_params_sub": hex(ep), "io_addr_off": hex(io_off),
                  "target": "exec_params.io_addr[1]"}
    elif args.mode == "trace-i":
        io_off = int(args.io_addr_off, 0) if args.io_addr_off else 0x90
        ep = (exec_params_sub(bytes(data)) if args.exec_params == "auto"
              else int(args.exec_params, 0))
        prog = build_trace_i(code_sub, ep, io_off, int(args.trace_blocks, 0),
                            int(args.trace_skip, 0))
        detail = {"trace_blocks": int(args.trace_blocks, 0),
                  "trace_skip": int(args.trace_skip, 0), "io_addr_off": hex(io_off),
                  "target": "exec_params.io_addr[1]"}
    elif args.mode == "csr-kick":
        io_off = int(args.io_addr_off, 0) if args.io_addr_off else 0x90
        ep = (exec_params_sub(bytes(data)) if args.exec_params == "auto"
              else int(args.exec_params, 0))
        mmio = [int(x, 0) for x in args.mmio.split(",")]
        prog = build_csr_kick(code_sub, ep, io_off, int(args.csr_base, 0),
                             int(args.csr_count, 0), mmio, int(args.kick_delay, 0))
        detail = {"csr_base": hex(int(args.csr_base, 0)), "csr_count": int(args.csr_count, 0),
                  "mmio": [hex(a) for a in mmio], "io_addr_off": hex(io_off),
                  "kick": "0xfff00808 = 1 (empty)", "delay": int(args.kick_delay, 0)}
    elif args.mode == "writes":
        if not args.writes:
            ap.error("mode=writes requires --writes")
        pairs = []
        for item in args.writes.split(","):
            a, v = item.split("=")
            pairs.append((int(a, 0), int(v, 0)))
        prog = build_writes(code_sub, pairs, 0x4 if args.handshake else None)
        detail = {"writes": [(hex(a), hex(v)) for a, v in pairs],
                  "handshake": bool(args.handshake)}
    elif args.mode == "sentinel":
        prog = build_sentinel(code_sub, int(args.sentinel, 0))
        detail = {"sentinel": args.sentinel, "target": "exec_params.io_addr[1]"}
    else:
        if args.target_sub is None or args.value is None:
            ap.error("write-jump requires --target-sub and --value")
        prog = build_write_jump(code_sub, int(args.target_sub, 0), int(args.value, 0),
                                int(args.entry_sub, 0))
        detail = {"target_sub": args.target_sub, "value": args.value,
                  "entry_sub": args.entry_sub}

    place_sub = code_sub if args.place_at is None else int(args.place_at, 0)
    code_file = SUB_OFF + place_sub
    if code_file + len(prog) > len(data):
        raise SystemExit("program does not fit")
    replaced = sum(1 for b in data[code_file:code_file + len(prog)] if b)
    if place_sub != code_sub:
        print("placing a code_sub=0x%x program at sub 0x%x (file 0x%x)"
              % (code_sub, place_sub, code_file))
    if replaced:
        if not args.force_overwrite:
            raise SystemExit("target region is not zero-filled; refusing to overwrite vendor bytes")
        print("WARNING: --force-overwrite replaces %d non-zero vendor bytes at sub 0x%x "
              "(file 0x%x..0x%x)" % (replaced, code_sub, code_file, code_file + len(prog)))

    data[code_file:code_file + len(prog)] = prog
    old_entry = struct.unpack_from("<I", data, SUB_OFF + BOOT_ENTRY)[0]
    if args.keep_entry:
        print("keeping boot entry 0x%x (--keep-entry)" % old_entry)
    else:
        struct.pack_into("<I", data, SUB_OFF + BOOT_ENTRY, code_sub)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "wb").write(bytes(data))

    report = {"model": os.path.abspath(args.model), "out": os.path.abspath(args.out),
              "mode": args.mode,
              "source_sha256": hashlib.sha256(src).hexdigest(),
              "patched_sha256": hashlib.sha256(bytes(data)).hexdigest(),
              "code_sub_offset": hex(code_sub), "code_file_offset": hex(code_file),
              "program_bytes": len(prog),
              "entry_point": {"old": hex(old_entry), "new": hex(code_sub)},
              "detail": detail, "program_hex": prog.hex()}
    text = json.dumps(report, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
