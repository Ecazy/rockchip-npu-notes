#!/usr/bin/env python3
"""Recover the vendor command program's dynamic write sequence in *sub-container* coords.

Why this exists: `rk1828_emulate.py` maps the image at **file** offsets, but the program's
`auipc`-relative image accesses are computed in **sub-container** coordinates
(`file = sub + sub_base`).  For the mobilenet v1.2.0 image the two coincide only because
that header sits exactly at file 0x9e0 and the emulator was launched at the file offset of
the entry; for a container whose `NNRV` header is *not* at 0x9e0 they do not, and every
image read silently lands 0x(sub_base) bytes off.  C-34 records that the header position is
not fixed (`exec_params offset` is relative to the magic, not to 0x9e0), so the coordinate
base must be derived, never assumed.

This driver therefore:
  * finds the `NNRV` magic, derives `sub_base = magic_pos - 0x10` and reads the header;
  * maps the image so that **index == sub-container offset**;
  * disassembles with the same base, so every `pc` in the trace is a sub coordinate;
  * puts the runtime-filled `exec_params` fields into the emulator's low-address device
    window (`< 0x1000`) with distinguishable sentinels, because for this container
    `exec_params` sits at sub 0x70, i.e. *inside* that window;
  * runs the program and dumps the trace.

Nothing is executed on hardware; this is offline preparation only.

Usage:
  python3 rk1828_trace_sub.py --model m.rknn --entry 0xa110 --start 0xa100 --end 0xa800 \
      --out trace.json [--budget 2000000]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_command_scan as base   # noqa: E402
import rk1828_emulate as emu         # noqa: E402

BOOT_MAGIC = b"NNRV"


def parse_header(blob: bytes) -> dict:
    pos = blob.find(BOOT_MAGIC)
    if pos < 0:
        raise SystemExit("no NNRV boot magic found")
    w = struct.unpack_from("<12I", blob, pos)
    return {"magic_file": pos, "sub_base": pos - 0x10, "version": w[1],
            "entry": w[2], "exec_type": w[5],
            "exec_params_sub": (pos + w[6]) - (pos - 0x10)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0xa100")
    ap.add_argument("--end", default="0xa800")
    ap.add_argument("--entry", default="0xa110")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=2_000_000)
    ap.add_argument("--csr-seq", default=None,
                    help="comma list of CSR 0x7d0 returns to inject, e.g. "
                         "'0x80000000,0x80000000,0'. Default: idle (0) on every poll -- that "
                         "is the 'immediately idle' path the archived trace was taken on.")
    a = ap.parse_args()
    blob = open(a.model, "rb").read()
    hdr = parse_header(blob)
    sub = hdr["sub_base"]
    # The program keeps its stack at a sub-image offset beyond the file length
    # (sp = 0x2f0b0 for this container); the runtime arena is larger than the file, so
    # pad with zeros or every `sw ra, ...(sp)` is silently dropped and `ret` jumps to 0.
    image = bytearray(blob[sub:]) + bytearray(0x40000)   # index == sub offset
    start, end, entry = (int(x, 0) for x in (a.start, a.end, a.entry))

    tmpdir = tempfile.mkdtemp()
    text = base.disassemble_llvm(blob[sub + start:sub + end], start, tmpdir)
    insns, unknown = base.parse_llvm(text)
    decoded = {i["pc"]: i for i in insns}

    e = emu.Emu(bytes(image), entry, a.budget, decoded)
    if a.csr_seq:
        e.csr_done_seq = [int(x, 0) for x in a.csr_seq.split(",")]
    # exec_params fields (sub 0x70 base) get sentinels; low window (<0x1000) reads come
    # from Emu.dev, so this is where they must go.
    ep = hdr["exec_params_sub"]
    e.dev.update({0x0004: 0x00030067,         # measured on device (C-33); program does >>16
                  ep + 0x00: 0x45584D44,      # magic
                  ep + 0x04: 0x00000000,      # core id (must stay 0: indexes the table)
                  ep + 0x08: 0x01110000,      # const_addr
                  ep + 0x50: 0x00000001,      # core_mask
                  ep + 0x88: 0x02220000,      # io_addr[0]
                  ep + 0x90: 0x03330000,      # io_addr[1]
                  ep + 0x10: 0x04440000})     # internal_addr[core 0]

    prev, same = None, 0
    while e.steps < a.budget:
        if not e.step():
            break
        if e.pc == prev:
            same += 1
            if same > 3:
                break
        else:
            same = 0
        prev = e.pc
    if e.steps >= a.budget and e.status == "ok":
        e.status = "budget"
    # a jump to 0 is a normal end only when a `ret` produced it
    if e.status == "missing_decode" and e.bad_pc == 0:
        e.status = ("ok(top_return)" if e.last_transfer == "ret"
                    else "error(zero_pc_without_ret:%s)" % e.last_transfer)

    # Provenance post-pass: for this container exec_params lives in the low device window,
    # where Emu does not set taint, so a scalar write's value arrives as a plain constant.
    # Recover "slot + addend" by decomposing against the injected sentinels (they are
    # 0x01110000 apart, so decomposition is unique for addends below that range).
    mask = 0x3FFFFFFF
    # Only the four address fields are usable as sentinels: core_mask (1) and core_id (0)
    # would match almost any small constant and produce bogus provenance.
    sent = {"const_addr": ep + 0x08, "io_addr0": ep + 0x88, "io_addr1": ep + 0x90,
            "internal_addr": ep + 0x10}
    base_val = {k: e.dev[v] for k, v in sent.items()}
    for t in e.trace:
        if t["kind"] != "w" or "value" not in t:
            continue
        v = t["value"]
        for k, b in base_val.items():
            for bv, tag in ((b, k), (b & mask, k + "&mask")):
                d = v - bv
                if -0x200000 < d < 0x200000:
                    t["src"] = {"slot": tag, "addend": d}
                    break
            if "src" in t:
                break
    mmio = [t for t in e.trace if t["kind"] == "w" and 0xFFF00000 <= t["addr"] < 0xFFF20000]
    low = [t for t in e.trace if t["kind"] == "w" and t["addr"] < 0x1000]
    rec = {"model": os.path.abspath(a.model), "header": hdr,
           "code": {"start": hex(start), "end": hex(end), "entry": hex(entry)},
           "insns": len(insns), "undecodable": unknown,
           "steps": e.steps, "polls": e.polls, "status": e.status,
           "stopped_at": hex(e.pc),
           "counts": {"mmio_writes": len(mmio), "low_writes": len(low),
                      "reads": sum(1 for t in e.trace if t["kind"] == "r"),
                      "events": len(e.trace)},
           "trace": e.trace}
    json.dump(rec, open(a.out, "w"), indent=1)
    print("header: version=%d entry=0x%x exec_params_sub=0x%x sub_base=0x%x"
          % (hdr["version"], hdr["entry"], hdr["exec_params_sub"], sub))
    print("disasm: %d insns (%d undecodable)" % (len(insns), unknown))
    print("run: steps=%d polls=%d status=%s stopped_at=%s"
          % (e.steps, e.polls, e.status, hex(e.pc)))
    print("trace: %d events | mmio_writes=%d low_writes=%d reads=%d"
          % (len(e.trace), len(mmio), len(low), rec["counts"]["reads"]))
    return 0 if e.status in ("ok", "self_loop", "ok(top_return)") else 1


if __name__ == "__main__":
    raise SystemExit(main())
