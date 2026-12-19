#!/usr/bin/env python3
"""Probe which `exec_params` field actually points at the host's output buffer.

Why: `C-37` shows the diagnostic dump never reached the host on the container-v2 conv model
even though the same bytes place all 16 words correctly when emulated -- so the field we
believed was `io_addr[1]` (`+0x90`) is not the output buffer for that container version.
`C-33` verified `+0x90` only on the v3 mobilenet.

Method: write a *distinct* sentinel word to the start of every candidate buffer, report
completion once, and see which sentinel the host hands back in the output tensor.  Exactly
one candidate should appear; if none does, the output buffer is not reachable from any of
these fields and that is itself the finding.

Sentinel choice: `0xA5A5_000k`.  As two fp16 halves that is `0x000k` (subnormal, exact) and
`0xA5A5` (-0.02205, exact), so the 32 bits survive the FP16 tensor round-trip.  Sentinels
that would decode to inf/NaN in either half are deliberately avoided.

Safety: each write is 4 bytes at a device address taken from exec_params.  No task is
submitted, so a wrong candidate can only scribble 4 bytes into some device buffer.

Usage:
  python3 rk1828_emit_probe_io.py --model m.rknn --out o.rknn --json b.json \
      [--code-sub 0x1502c] [--ep-sub 0x70] [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import emit_own_program as eop          # noqa: E402

BOOT_MAGIC = b"NNRV"
MASK = 0x3FFFFFFF
SENT_BASE = 0xA5A50000

# candidate field offsets inside exec_params, in probe order
CANDIDATES = [("ep+0x90", 0x90), ("ep+0x88", 0x88), ("ep+0x78", 0x78),
              ("ep+0x80", 0x80)]
DEFAULT_OFFSETS = [0x0, 0x4, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800]


def find_sub_base(blob: bytes) -> int:
    pos = blob.find(BOOT_MAGIC)
    if pos < 0:
        raise SystemExit("no NNRV boot magic")
    return pos - 0x10


def build_timedelay(code_sub: int, kind: str, arg: str, unit: int) -> bytes:
    """Report completion after a delay proportional to a value -- a coarse *multi-bit* channel.

    kind "const": loop exactly `int(arg)` iterations (calibration).
    kind "field": read the 32-bit word at absolute `arg`, shift/mask to a byte, loop that many
                 `unit`-sized steps, then report.  The host's printed `run ... ms` decodes it.

    Needed because on the container-v2 model we have found no buffer whose contents the host
    hands back (C-37/C-38), while the 1-bit channel is far too slow to read a 32-bit address.
    """
    body = []
    if kind == "const":
        n = int(arg, 0)
        body += ["    li    a1, %d" % unit,
                 "    li    t1, %d" % n,
                 "    mul   a1, a1, t1"]
    elif kind == "field":
        spec = arg.split(":")
        addr = int(spec[0], 0)
        shift = int(spec[1], 0) if len(spec) > 1 else 0
        body += ["    li    t0, %d" % addr,
                 "    lw    t1, 0(t0)",
                 "    srli  t1, t1, %d" % shift,
                 "    andi  t1, t1, 255"]
        if shift == 8:
            body += ["    srli  t1, t1, 0"]      # keep the byte
        body += ["    li    a1, %d" % unit,
                 "    mul   a1, a1, t1"]
    else:
        raise SystemExit("unknown delay kind %r" % kind)
    body += ["1:  beqz  a1, 2f",
             "    addi  a1, a1, -1",
             "    j     1b",
             "2:  lui   t0, 1048320",
             "    li    t1, 1",
             "    sw    t1, 96(t0)              # PC+0x60 = 1",
             "3:  j     3b"]
    asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(body) + "\n"
    return eop._assemble(asm, code_sub)


def build_offsets(code_sub: int, ep_sub: int, base_off: int, offsets: list[int],
                  rel: bool = False) -> bytes:
    """Write a distinct sentinel at `*(ep+base_off) + off` for each candidate offset.

    `rel=True` reaches exec_params image-relative (auipc), which is what the vendor program
    does and what worked on the v3 mobilenet; `rel=False` uses the absolute low address.
    Which one is right for a container is an empirical question (U-18/C-42).
    """
    if rel:
        # image-relative (auipc): this is what the v3 mobilenet probe used successfully, and
        # what the vendor program itself does -- exec_params is reached from the image base.
        d = (ep_sub - code_sub) & 0xFFFFFFFF
        hi = ((d + 0x800) >> 12) & 0xFFFFF
        lo = d - ((hi << 12) & 0xFFFFFFFF)
        lo = ((lo & 0xFFF) ^ 0x800) - 0x800
        body = ["    auipc a0, 0",
                "    lui   t0, %d" % hi,
                "    addi  t0, t0, %d" % lo,
                "    add   a0, a0, t0                 # a0 = exec_params (image-relative)",
                "    lui   a6, 262144",
                "    addi  a6, a6, -1                 # 0x3fffffff",
                "    lw    a1, %d(a0)                  # base buffer" % base_off]
    else:
        body = ["    addi  a0, zero, %d                 # a0 = exec_params (fixed absolute)" % ep_sub,
                "    lui   a6, 262144",
                "    addi  a6, a6, -1                 # 0x3fffffff",
                "    lw    a1, %d(a0)                  # base buffer" % base_off]
    body += ["    and   a1, a1, a6"]
    for k, offv in enumerate(offsets):
        if offv:
            if -2048 <= offv <= 2047:
                body.append("    addi  t2, a1, %d" % offv)
            else:                       # addi's immediate is 12-bit signed
                body += ["    li    t2, %d" % offv,
                         "    add   t2, a1, t2"]
            tgt = "t2"
        else:
            tgt = "a1"
        body += ["    li    t1, %d" % (SENT_BASE | k),
                 "    sw    t1, 0(%s)               # sentinel %d -> base+0x%x" % (tgt, k, offv)]
    body += ["    lui   t0, 1048320",
             "    li    t1, 1",
             "    sw    t1, 96(t0)              # PC+0x60 = 1",
             "1:  j     1b"]
    asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(body) + "\n"
    return eop._assemble(asm, code_sub)


def build_predicate(code_sub: int, ep_sub: int, field: int, mode: str,
                    then_entry: int | None = None, want_s: str = "0") -> tuple[bytes, int]:
    """One-bit channel that needs no output buffer: report completion only if a predicate holds.

    mode "nonzero": report iff the raw 32-bit value at `*(ep+field)` is non-zero.
    mode "zero":    report iff it is zero.

    With `then_entry`, the stub at the very start of the code jumps to that sub-image address
    (normally the vendor entry `0xa110`) and the *predicate still gates whether we get there*.
    That distinguishes "the host fills the field only when the vendor program is going to run"
    from "the field is simply not part of this container's layout" -- a normal completion then
    also carries the vendor checksum, which proves the jump landed.

    The stub occupies a fixed 5 instructions so `_start` and the stub's anchor pc are both
    known constants; nothing is inferred from source-line counts.
    """
    # every `auipc`-based address below is anchored at the pc of ITS OWN auipc.  When a jump
    # stub precedes `_start`, that pc is code_sub + stub_bytes, not code_sub -- getting this
    # wrong silently biased exec_params by 20 bytes in an earlier revision.
    entry = code_sub
    head: list[str] = []
    if then_entry is not None:
        delta = (then_entry - code_sub) & 0xFFFFFFFF
        jhi = ((delta + 0x800) >> 12) & 0xFFFFF
        jlo = delta - ((jhi << 12) & 0xFFFFFFFF)
        jlo = ((jlo & 0xFFF) ^ 0x800) - 0x800
        head = ["_go: auipc t2, 0                     # t2 = code_sub",
                "    lui   t3, %d" % jhi,
                "    addi  t3, t3, %d" % jlo,       # delta = then_entry - code_sub
                "    add   t2, t2, t3",
                "    jalr  x0, 0(t2)                  # -> then_entry"]
        entry = code_sub + 5 * 4             # _start is right after the 5-insn stub
    # exec_params is at a fixed absolute address; no position-dependent biasing (C-39).

    if mode == "or":
        lo_a, hi_a = (int(x, 0) for x in want_s.split("-"))
        body = []
        for off in range(lo_a, hi_a + 1, 4):
            body.append("    li    t0, %d" % off)
            body.append("    lw    t1, 0(t0)" if off == lo_a else "    lw    t1, 0(t0)")
            body.append("    or    a2, a2, t1" if off != lo_a else "    mv    a2, t1")
        body = ["    addi  a2, zero, 0"] + body + [
            "    beqz  a2, 9f                   # whole range zero -> never report",
            "    lui   t0, 1048320",
            "    li    t1, 1",
            "    sw    t1, 96(t0)              # PC+0x60 = 1 (some word in range is non-zero)",
            "9:  j     9b"]
        asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(body) + "\n"
        return eop._assemble(asm, code_sub), entry
    body = ["    addi  a0, zero, %d                 # a0 = exec_params (fixed absolute)" % ep_sub,
            "    lw    a1, %d(a0)" % field]
    if mode == "zero":
        body += ["    bnez  a1, 9f                   # nonzero -> never report"]
    elif mode == "nonzero":
        body += ["    beqz  a1, 9f                   # zero -> never report"]
    elif mode == "eq":
        want = int(want_s, 0)
        body += ["    li    t1, %d" % want,
                 "    bne   a1, t1, 9f               # != expected -> never report"]
    else:
        raise SystemExit("unknown predicate mode %r" % mode)
    if then_entry is not None:
        body += ["    j     _go                       # predicate held -> run the vendor program"]
    else:
        body += ["    lui   t0, 1048320",
                 "    li    t1, 1",
                 "    sw    t1, 96(t0)              # PC+0x60 = 1 (predicate held)"]
    body += ["9:  j     9b"]
    asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(head + body) + "\n"
    return eop._assemble(asm, code_sub), entry


def build(code_sub: int, ep_sub: int, core_off: int) -> bytes:
    """Write one distinct sentinel at the start of each candidate buffer."""
    body = ["    addi  a0, zero, %d                 # a0 = exec_params (fixed absolute)" % ep_sub,
            "    lui   a6, 262144",
            "    addi  a6, a6, -1                 # 0x3fffffff"]
    for k, (_name, off) in enumerate(CANDIDATES):
        body += ["    lw    a1, %d(a0)" % off,
                 "    and   a1, a1, a6",
                 "    li    t1, %d" % (SENT_BASE | k),
                 "    sw    t1, 0(a1)               # sentinel %d -> %s" % (k, _name)]
    # per-core internal_addr table entry, as a fifth candidate
    body += ["    lw    t0, 4(a0)",
             "    slli  t0, t0, 3",
             "    add   t0, a0, t0",
             "    lw    a1, %d(t0)" % core_off,
             "    and   a1, a1, a6",
             "    li    t1, %d" % (SENT_BASE | len(CANDIDATES)),
             "    sw    t1, 0(a1)               # sentinel k=%d -> internal_addr" % len(CANDIDATES),
             "    lui   t0, 1048320",
             "    li    t1, 1",
             "    sw    t1, 96(t0)              # PC+0x60 = 1",
             "1:  j     1b"]
    asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(body) + "\n"
    return eop._assemble(asm, code_sub)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--code-sub", default="0x1502c")
    ap.add_argument("--ep-sub", default=None, help="default: from the boot header")
    ap.add_argument("--ep-rel", action="store_true",
                    help="read exec_params image-relative (auipc) instead of absolute")
    ap.add_argument("--delay", default=None,
                    help="'const:N' -- loop N*unit iterations then report (calibration)")
    ap.add_argument("--encode", default=None,
                    help="'addr:shift' -- delay proportional to byte at absolute addr, then report")
    ap.add_argument("--unit", default="30000", help="iterations per encoded unit")
    ap.add_argument("--then-entry", default=None,
                    help="with --predicate: on success jump to this sub-image address "
                         "(e.g. 0xa110, the vendor entry) so the model still runs")
    ap.add_argument("--sub-base", default=None,
                    help="explicit sub-container base in the file. Default: magic-0x10, which "
                         "holds for the toolkit v2 containers; the vendor mobilenet has the "
                         "magic AT the sub base (file 0x9e0), so pass it explicitly there")
    ap.add_argument("--predicate", default=None,
                    help="e.g. 'nonzero:0x90' -- report completion only if the predicate "
                         "holds; the host's normal-exit-vs-ACK_FAIL is the 1-bit answer")
    ap.add_argument("--offsets", default=None,
                    help="comma list: write a distinct sentinel at *(ep+0x90)+off for each")
    ap.add_argument("--base-off", default="0x90",
                    help="with --offsets: which exec_params field is the buffer base")
    ap.add_argument("--core-off", default="0x10",
                    help="offset of the per-core table entry inside exec_params")
    a = ap.parse_args()
    data = bytearray(open(a.model, "rb").read())
    src = bytes(data)
    sub = int(a.sub_base, 0) if a.sub_base else find_sub_base(src)
    # Header field offsets are relative to the NNRV magic itself, which is NOT always at a
    # fixed position inside the sub-container (v2 toolkit: magic at sub+0x10; vendor
    # mobilenet: magic at sub+0x00).  Using sub+0x10 as the header start silently read the
    # wrong words for mobilenet -- caught by a control run, see C-34.
    magic = src.find(BOOT_MAGIC)
    entry_off = magic + 0x08
    ep_off = magic + 0x18
    ep_sub = (int(a.ep_sub, 0) if a.ep_sub
              else (magic + struct.unpack_from("<I", src, ep_off)[0]) - sub)
    code_sub = int(a.code_sub, 0)
    core_off = int(a.core_off, 0)

    offsets = [int(x, 0) for x in a.offsets.split(",")] if a.offsets else None
    entry_override = None
    if a.delay or a.encode:
        if a.delay:
            kind, arg = "const", a.delay.split(":")[1]
        else:
            kind, arg = "field", a.encode
        prog = build_timedelay(code_sub, kind, arg, int(a.unit, 0))
    elif a.predicate:
        parts = a.predicate.split(":")
        mode, fld = parts[0], parts[1]
        want = parts[2] if len(parts) > 2 else "0"
        fld_arg = 0 if mode == "or" else int(fld, 0)
        want_arg = fld if mode == "or" else want
        prog, entry_override = build_predicate(code_sub, ep_sub, fld_arg, mode,
                                               int(a.then_entry, 0) if a.then_entry else None,
                                               want_arg)
    elif offsets:
        prog = build_offsets(code_sub, ep_sub, int(a.base_off, 0), offsets,
                             rel=a.ep_rel)
    else:
        prog = build(code_sub, ep_sub, core_off)
    off = sub + code_sub
    if off + len(prog) > len(data):
        raise SystemExit("program does not fit")
    if any(data[off:off + len(prog)]):
        raise SystemExit("target region is not zero-filled")
    data[off:off + len(prog)] = prog
    old = struct.unpack_from("<I", data, entry_off)[0]
    # The boot entry is resolved relative to the NNRV magic, NOT to the sub-container base:
    # for this container magic-sub = 0x10, and the model's own entry 0xa100 lands on the
    # vendor's first instruction at sub 0xa110 (C-42, dual-control experiment).
    ent_base = magic - sub
    sub_entry = entry_override if entry_override is not None else code_sub
    new_entry = sub_entry - ent_base
    struct.pack_into("<I", data, entry_off, new_entry)
    open(a.out, "wb").write(bytes(data))
    rec = {"model": os.path.abspath(a.model), "out": os.path.abspath(a.out),
           "sub_base": hex(sub), "magic_file": hex(magic),
           "exec_params_sub": hex(ep_sub), "core_off": hex(core_off),
           "code_sub": hex(code_sub), "code_file": hex(off),
           "program_bytes": len(prog),
           "entry": {"old": hex(old), "new": new_entry,
                     "new_sub": hex(sub_entry), "entry_base": hex(ent_base)},
           "then_entry": a.then_entry,
           "predicate": a.predicate,
           "candidates": ([{"k": k, "field": "ep+0x%x + 0x%x" % (int(a.base_off, 0), o),
                            "sentinel": hex(SENT_BASE | k)} for k, o in enumerate(offsets)]
                          if offsets else
                          [{"k": k, "field": n, "sentinel": hex(SENT_BASE | k)}
                           for k, (n, _o) in enumerate(CANDIDATES)]
                          + [{"k": len(CANDIDATES), "field": "ep+%s+8*core" % hex(core_off),
                              "sentinel": hex(SENT_BASE | len(CANDIDATES))}]),
           "source_sha256": hashlib.sha256(src).hexdigest(),
           "patched_sha256": hashlib.sha256(bytes(data)).hexdigest()}
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    print("code_sub=0x%x file=0x%x bytes=%d ep_sub=0x%x entry %s -> %s (sub 0x%x, magic-rel)"
          % (code_sub, off, len(prog), ep_sub, hex(old), hex(new_entry), sub_entry))
    print("candidates: " + ", ".join("%s(0x%08x)" % (c["field"], int(c["sentinel"], 16))
                                     for c in rec["candidates"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
