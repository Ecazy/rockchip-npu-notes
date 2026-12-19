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
                     busy_bound: int = 4096, final_wait: int = 0) -> bytes:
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
    if via_image or block_bursts:
        # The anchor must NOT be emitted before the a0/a1 setup (C-824: the runtime keeps
        # the entry register state), so its pc is not known here -- emit a marker and patch
        # the delta after assembly (see DATA_MARKER below).
        anchor_reg = "a6" if via_image else "a3"
        body += ["_dhi:  auipc  %s, %%pcrel_hi(_data_blob)" % anchor_reg,
                 "    addi   %s, %s, %%pcrel_lo(_dhi)" % (anchor_reg, anchor_reg)]

    data_words = []
    poll_id = 0
    MAILBOX_OFF = 0x1800
    anchor_done = [False]

    def plain(addr, value, from_image=False):
        body.append("    li     t0, %d" % (addr & 0xFFFFFFFF))
        if from_image:
            data_words.append(value & 0xFFFFFFFF)
            body.append("    lw     t1, 0(a6)                     # image word")
            body.append("    addi   a6, a6, 4")
        else:
            body.append("    li     t1, %d" % (value & 0xFFFFFFFF))
        body.append("    sw     t1, 0(t0)")

    def slot(addr, name, addend):
        body.append("    li     t0, %d" % (addr & 0xFFFFFFFF))
        if name == "internal_addr":
            # per-core table: exec_params+0x10 + 8*core_id
            body.extend(["    lw     t2, 4(a0)",
                         "    slli   t4, t2, 3",
                         "    add    t4, a0, t4",
                         "    lw     t2, 16(t4)"])
        elif name in SLOT_EP:
            body.append("    lw     t2, %d(a0)" % SLOT_EP[name])
        else:
            raise SystemExit("kick-probe: unsupported slot %r" % name)
        body.append("    li     t3, %d" % (addend & 0xFFFFFFFF))
        body.append("    add    t2, t2, t3")
        body.append("    li     t4, %d" % SLOT_MASK)
        body.append("    and    t2, t2, t4")
        body.append("    sw     t2, 0(t0)")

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

    for ev in events:
        kind = ev.get("kind")
        if kind == "poll":
            if not with_polls:
                continue
            poll_id += 1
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
        if kind == "v":
            words = list(ev.get("words") or ())
            srcs = ev.get("srcs") or []
            has_src = any(isinstance(s, dict) and isinstance(s.get("slot"), str) for s in srcs)
            if block_bursts and not has_src and words:
                # the vendor's inner loop: descriptor words are lw/sw pairs back to back, with
                # the addresses walking forward by 4 -- no `li` between two stores.
                data_words.extend(w & 0xFFFFFFFF for w in words)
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
                                      "kick-probe", "ramp"),
                    default="sentinel")
    ap.add_argument("--plan", default=None, help="mode=kick-probe: plan JSON to replay")
    ap.add_argument("--samples", default="16", help="mode=kick-probe: CSR samples")
    ap.add_argument("--start", default=None,
                    help="mode=kick-probe: replay plan[start:events] (delivery-only runs)")
    ap.add_argument("--via-image", action="store_true",
                    help="mode=kick-probe: load descriptor words from the image instead of `li`")
    ap.add_argument("--readback-mmio", action="store_true",
                    help="mode=kick-probe: read the DPU/RDMA descriptor registers after the events")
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

    code_file = SUB_OFF + code_sub
    if code_file + len(prog) > len(data):
        raise SystemExit("program does not fit")
    if any(data[code_file:code_file + len(prog)]):
        raise SystemExit("target region is not zero-filled; refusing to overwrite vendor bytes")

    data[code_file:code_file + len(prog)] = prog
    old_entry = struct.unpack_from("<I", data, SUB_OFF + BOOT_ENTRY)[0]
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
