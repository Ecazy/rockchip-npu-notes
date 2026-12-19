#!/usr/bin/env python3
"""Route A / milestone 4: our own RV32 program submits the task configs, table-driven.

The vendor program hard-codes every task's register writes as straight-line code.  We
replace the *control flow* with ours: a small interpreter that walks a table of
(destination, kind, payload) entries and performs the same MMIO writes, polling
`csrr 0x7D0` between tasks exactly like the vendor does, then signalling completion.

What is ours
------------
  * the program (this engine), its placement, the boot entry, the polling and the
    completion sequence;
  * the config itself is a **data table we generate and own** -- group payloads are copied
    into our own data area, so nothing is read back out of the vendor's tables at run time.

What is still inherited
-----------------------
  * the *values* of the entries are extracted from the vendor image for this first proof
    (they are the vendor's config for this model).  Changing a value in the generated
    table is exactly the "config decided by us" step, and is the next milestone.

Entry format (16 bytes):
  +0  u32 dst      absolute MMIO address to write (0 for non-write markers)
  +4  u32 kind     0 = const store, 1 = slot+addend store, 2 = group copy, 3 = poll,
                   4 = finish
  +8  u32 payload  const value / slot delta / group payload delta
  +12 u32 extra    addend (kind 1) / word count (kind 2)

Usage:
  python3 rk1828_replay_engine.py --model vendor.rknn --access-map am.json \
      --groups gd.json --out replay.rknn --json record.json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_retarget as rt  # noqa: E402

SUB_OFF = 0x9E0
BOOT_ENTRY = 0x08
CODE_SUB = 0x10000          # proven-good placement (sentinel program ran here)
TBL_SUB = 0x10100           # entry table right after the engine
PAY_SUB = 0x22800          # payload area: second zero region
MAX_SUB = None              # filled from the image size


def sx(v: int, bits: int = 12) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def assemble(asm: str, origin_sub: int) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        s, o, b = (os.path.join(td, n) for n in ("p.s", "p.o", "p.bin"))
        open(s, "w").write(asm)
        subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=+m,+a,+f,+v",
                        "-filetype=obj", s, "-o", o], check=True, capture_output=True)
        subprocess.run(["llvm-objcopy-16", "-O", "binary", "--only-section=.text",
                        o, b], check=True, capture_output=True)
        blob = open(b, "rb").read()
        assert all(x == 0 for x in blob[:origin_sub]), "unexpected non-zero padding"
        return blob[origin_sub:]


def build_entries(am: dict, gd: dict, code_sub: int, pay_sub: int, payloads: dict,
                  max_tasks=None, poll=True):
    """Return (entries, payload_blob). Payloads are deduped by content."""
    groups_by_pc = {g["store_pc"]: g for g in (gd["groups"] if isinstance(gd, dict) else gd)}
    per_task = {}
    for a in am["accesses"]:
        if a["cls"] != "mmio":
            continue
        per_task.setdefault(a["task"], []).append(a)
    entries, unresolved = [], []
    blob = bytearray()
    tasks = sorted(per_task)
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    for task in tasks:
        for a in sorted(per_task[task], key=lambda x: x["pc"]):
            dst = a.get("dst_addr")
            if dst is None:
                # resolve from block name + offset
                name = a.get("name") or ""
                if "+" not in name:
                    unresolved.append(a["pc"]); continue
                blk, off = name.split("+")
                base = {"PC": 0xFFF00000, "CNA": 0xFFF01000, "DDMA": 0xFFF02400,
                        "CORE": 0xFFF03000, "DPU": 0xFFF04000, "DPU_RDMA": 0xFFF05000}[blk]
                dst = base + int(off, 16)
            v = a.get("value")
            if v is None:                                     # group copy
                g = groups_by_pc.get(a["pc"])
                if not g or not g.get("words"):
                    unresolved.append(a["pc"]); continue
                words = tuple(g["words"])
                if words not in payloads:
                    delta = pay_sub + len(blob) - code_sub
                    payloads[words] = delta
                    for w in words:
                        blob += struct.pack("<I", w)
                entries.append((dst, 2, payloads[words], len(words)))
            elif v == "None":                                 # unresolved scalar value
                unresolved.append(a["pc"]); continue
            elif v.startswith("*"):                           # slot + addend
                slot, addend = v[1:].split("+")
                # the access map reports slot addresses in *file* coordinates
                entries.append((dst, 1,
                                (file_to_sub(int(slot, 16)) - code_sub) & 0xFFFFFFFF,
                                int(addend, 16)))
            else:                                             # constant
                entries.append((dst, 0, int(v, 16), 0))
        if poll:
            entries.append((0, 3, 0, 0))                      # poll after each task
    entries.append((0, 4, 0, 0))                              # finish
    return entries, bytes(blob), unresolved


def sub_to_file(sub: int) -> int:
    return sub + SUB_OFF


def file_to_sub(file_off: int) -> int:
    """The emulator tracks addresses as *file offsets*; the engine runs in *sub* coordinates
    (sub offset 0 = file offset SUB_OFF).  Mixing the two shifts every slot read by 0x9e0."""
    return file_off - SUB_OFF


SLOT_SENTINELS = {0x02220000: 0x2CFE4, 0x03330000: 0x2CFF0, 0x04440000: 0x2CFE8,
                  0x05550000: 0x2CFEC, 0x01110000: 0x2CFF4}


def build_entries_from_trace(trace, code_sub: int, pay_sub: int, srcs_out: dict = None,
                            literal_from_image: bool = False):
    """...  A burst whose words need per-word slot resolution becomes kind 6 and its srcs are
    recorded in srcs_out[payload_offset]; callers that pass no srcs_out (the archived tests,
    the engine) get exactly the same 2-tuple and the same entries as before."""
    """Turn an emulator trace (true execution order) into replay-table entries."""
    entries, blob, payloads = [], bytearray(), {}
    for ev in trace:
        if ev["kind"] == "r":
            continue                      # reads feed later writes; values are already baked in
        if ev["kind"] == "poll":
            entries.append((0, 3, 0, 0))
        elif ev["kind"] == "v":
            words = tuple(ev["words"])
            srcs = ev.get("srcs")
            key = (words, tuple((s["slot"], s["addend"]) if s else None for s in srcs)) \
                if srcs else words
            if key not in payloads:
                payloads[key] = (pay_sub + len(blob) - code_sub) & 0xFFFFFFFF
                for w in words:
                    # a burst word is a 32-bit register value; a plan may carry it as a
                    # negative (base - offset) number, so mask before packing (C-600)
                    blob += struct.pack("<I", w & 0xFFFFFFFF)
                if srcs and srcs_out is not None:
                    srcs_out[payloads[key]] = list(srcs)
            kind = 6 if (srcs and srcs_out is not None) else 2
            entries.append((ev["addr"], kind, payloads[key], len(words)))
        else:
            src = ev.get("src")
            if src:
                kind = 5 if src["mask"] else 1
                entries.append((ev["addr"], kind,
                                (file_to_sub(src["slot"]) - code_sub) & 0xFFFFFFFF,
                                src["addend"]))
            elif literal_from_image:
                # Emit the constant as a 1-word image load + store (`lw`/`sw`) instead of an
                # immediate `li`, matching the form the device-proven own-8 program uses (C-644).
                words = (ev["value"],)
                if words not in payloads:
                    payloads[words] = (pay_sub + len(blob) - code_sub) & 0xFFFFFFFF
                    blob += struct.pack("<I", words[0] & 0xFFFFFFFF)
                entries.append((ev["addr"], 2, payloads[words], 1))
            else:
                entries.append((ev["addr"], 0, ev["value"], 0))
    entries.append((0, 4, 0, 0))
    return entries, bytes(blob)


def engine_asm(code_sub: int, tbl_sub: int, diag_code: str = "") -> str:
    d = (tbl_sub - code_sub) & 0xFFFFFFFF
    hi = ((d + 0x800) >> 12) & 0xFFFFF
    lo = sx((d - (hi << 12)) & 0xFFF)
    # Register plan: only caller-saved t/a registers are touched (an earlier version used
    # s0-s5, which the loader/firmware may rely on after the program finishes).
    #   a5 = code base      a6 = table cursor    a7 = entry index
    #   a0..a3 = current entry fields           t0..t5 = scratch
    #   t6 = poll iteration counter
    return f"""
    .option norvc
    .section .text,"ax",@progbits
    .org {hex(code_sub)}
_prog:
    auipc a5, 0                # a5 = runtime address of this instruction
    lui   a6, {hi}
    addi  a6, a6, {lo}
    add   a6, a5, a6           # a6 = entry table
    li    a7, 0
    li    a4, 0                # a4 = poll timeouts
next:
    addi  a7, a7, 1
    lw    a0, 0(a6)
    lw    a1, 4(a6)
    lw    a2, 8(a6)
    lw    a3, 12(a6)
    addi  a6, a6, 16
    li    t0, 3
    beq   a1, t0, do_poll
    li    t0, 4
    beq   a1, t0, finish
    li    t0, 5
    beq   a1, t0, kind5
    beqz  a1, kind0
    li    t0, 1
    beq   a1, t0, kind1
    j     kind2
kind0:
    sw    a2, 0(a0)
    j     next
kind1:
    add   t1, a5, a2
    lw    t1, 0(t1)
    add   t1, t1, a3
    sw    t1, 0(a0)
    j     next
kind5:
    add   t1, a5, a2
    lw    t1, 0(t1)
    add   t1, t1, a3
    li    t2, 0x0FFFFFFF
    and   t1, t1, t2
    sw    t1, 0(a0)
    j     next
kind2:
    add   t1, a5, a2
    li    t3, 0
copy:
    beq   t3, a3, next
    slli  t4, t3, 2
    add   t4, t1, t4
    lw    t5, 0(t4)
    slli  t4, t3, 2
    add   t4, a0, t4
    sw    t5, 0(t4)
    addi  t3, t3, 1
    j     copy
do_poll:
    li    t6, 0
poll_loop:
    csrr  t0, 2000
    beqz  t0, next
    li    t1, 0x80000300
    and   t0, t0, t1
    li    t1, 0x80000000
    bne   t0, t1, next
    addi  t6, t6, 1
    li    t1, 2000000
    blt   t6, t1, poll_loop
    addi  a4, a4, 1            # poll timeouts
    j     next
finish:
    lui   t0, 1048320          # 0xFFF00000
    li    t1, 1
    sw    t1, 96(t0)           # PC+0x60 = 1  (completion)
{diag_code}
spin:
    j     spin
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--access-map", default=None)
    ap.add_argument("--groups", default=None, help="groupdump output (static mode)")
    ap.add_argument("--trace", default=None, help="emulator trace (preferred: execution order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--max-tasks", type=int, default=None, help="debug: replay only the first N tasks")
    ap.add_argument("--no-poll", action="store_true", help="debug: omit the per-task polls")
    ap.add_argument("--max-entries", type=int, default=None,
                    help="debug: keep only the first N trace entries")
    ap.add_argument("--diag", action="store_true",
                    help="debug: bounded polls + write diagnostics into the output buffer")
    args = ap.parse_args()

    data = bytearray(open(args.model, "rb").read())
    max_sub = len(data) - SUB_OFF
    if args.trace:
        trace = json.load(open(args.trace))["trace"]
        if args.max_entries is not None:
            trace = trace[:args.max_entries]
        entries, payload_blob = build_entries_from_trace(trace, CODE_SUB, PAY_SUB)
        unresolved = []
    else:
        am = json.load(open(args.access_map))
        gd = json.load(open(args.groups))
        entries, payload_blob, unresolved = build_entries(
            am, gd, CODE_SUB, PAY_SUB, payloads={},
            max_tasks=args.max_tasks, poll=not args.no_poll)

    table = b"".join(struct.pack("<4I", *e) for e in entries)
    diag_code = ""
    if args.diag:
        d_io = (0x2CFEC - CODE_SUB) & 0xFFFFFFFF
        hi = ((d_io + 0x800) >> 12) & 0xFFFFF
        lo = sx((d_io - (hi << 12)) & 0xFFF)
        diag_code = f"""
    add   t6, s0, zero
    lui   a0, {hi}
    addi  a0, a0, {lo}
    add   a0, t6, a0
    lw    a0, 0(a0)            # a0 = io_addr[1]
    sw    s2, 0(a0)            # entries executed
    sw    s4, 4(a0)            # poll timeouts
    sw    s5, 8(a0)            # first timed-out entry index
"""
    asm = engine_asm(CODE_SUB, TBL_SUB, diag_code)
    code = assemble(asm, CODE_SUB)
    if TBL_SUB + len(table) > PAY_SUB:
        raise SystemExit("entry table overruns the payload area")
    if PAY_SUB + len(payload_blob) > max_sub:
        raise SystemExit("payload area overruns the image")

    def place(sub: int, blob: bytes):
        off = SUB_OFF + sub
        if any(data[off:off + len(blob)]):
            raise SystemExit("region at sub 0x%x is not zero-filled" % sub)
        data[off:off + len(blob)] = blob

    place(CODE_SUB, code)
    place(TBL_SUB, table)
    place(PAY_SUB, payload_blob)

    old_entry = struct.unpack_from("<I", data, SUB_OFF + BOOT_ENTRY)[0]
    struct.pack_into("<I", data, SUB_OFF + BOOT_ENTRY, CODE_SUB)
    open(args.out, "wb").write(bytes(data))

    rec = {"model": os.path.abspath(args.model), "out": os.path.abspath(args.out),
           "patched_sha256": hashlib.sha256(bytes(data)).hexdigest(),
           "engine": {"code_sub": hex(CODE_SUB), "table_sub": hex(TBL_SUB),
                      "payload_sub": hex(PAY_SUB), "code_bytes": len(code),
                      "table_bytes": len(table), "payload_bytes": len(payload_blob),
                      "entries": len(entries)},
           "entry_point": {"old": hex(old_entry), "new": hex(CODE_SUB)},
           "unresolved_writes": unresolved,
           "kinds": {k: sum(1 for e in entries if e[1] == k) for k in range(5)}}
    text = json.dumps(rec, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
