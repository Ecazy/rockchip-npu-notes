#!/usr/bin/env python3
"""Build a bounded single-core diagnostic for the low-window 0/4 write semantics.

It writes 3, 4, 1, 2 to address 0 and 0x18 to address 4, reading after each step.  It does
NOT clear all bits and does not retry.  Output is read through the existing FP16 output
pointer; this is a diagnostic carrier, not a numeric model.

The program is patched into a known vendor container's zero code region.  No device is
touched by this builder.
"""
from __future__ import annotations
import argparse, hashlib, json, os, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_readout_base as rb
import emit_own_program as eop

CODE = 0x1502C
EP = 0x70
IO_OFF = 0x90


def emit(code_sub=CODE, ep_sub=EP, io_off=IO_OFF):
    a = rb._lui_addi
    L = ["    auipc t2, 0                         # anchor: code_sub"]
    L += a("t3", ep_sub - code_sub)
    L += ["    add   a1, t2, t3                   # exec_params view",
          "    lw    a0, %d(a1)                   # output pointer" % io_off,
          "    lui   a5, 262144",
          "    addi  a5, a5, -1",
          "    and   a0, a0, a5",
          "    lui   t4, 1048320                  # PC block"]
    off = 0
    def read(addr):
        nonlocal off
        L.extend(a("t0", addr)); L.append("    lw    t1, 0(t0)")
        L.append("    sw    t1, %d(a0)              # w%d read %#x" % (off, off // 4, addr)); off += 4
    def write(addr, value):
        L.extend(a("t0", addr)); L.extend(a("t1", value))
        L.append("    sw    t1, 0(t0)                # write %#x <- %#x" % (addr, value))
    read(0); read(4)
    write(0, 3); read(0)
    write(0, 4); read(0)
    read(4)
    write(4, 0x18); read(0); read(4)
    write(0, 1); read(0)
    write(0, 2); read(0); read(4)
    L += a("t1", 1)
    L.append("    sw    t1, 96(t4)                # PC+0x60 = 1")
    L.append("1:  j     1b")
    return L, off // 4


def build(base_model: str, out: str, code_sub=CODE, ep_sub=EP, io_off=IO_OFF):
    src = Path(base_model).read_bytes(); loc = rb.locate(src)
    lines, nwords = emit(code_sub, ep_sub, io_off)
    asm = eop.HEADER.format(code=hex(code_sub)) + "\n".join(lines) + "\n"
    prog = eop._assemble(asm, code_sub)
    off = loc["sub_base"] + code_sub
    if off + len(prog) > len(src):
        raise SystemExit("diagnostic does not fit")
    if any(src[off:off + len(prog)]):
        raise SystemExit("code region is not zero-filled")
    d = bytearray(src); d[off:off + len(prog)] = prog
    old = struct.unpack_from("<I", d, loc["entry_file"])[0]
    new = (code_sub - loc["entry_base"]) & 0xFFFFFFFF
    struct.pack_into("<I", d, loc["entry_file"], new)
    Path(out).write_bytes(d)
    rec = {"base_model": str(Path(base_model).resolve()), "source_sha256": hashlib.sha256(src).hexdigest(),
           "out": str(Path(out).resolve()), "out_sha256": hashlib.sha256(d).hexdigest(),
           "code_sub": hex(code_sub), "ep_sub": hex(ep_sub), "io_off": hex(io_off),
           "program_bytes": len(prog), "program_sha256": hashlib.sha256(prog).hexdigest(),
           "read_words": nwords, "entry_old": hex(old), "entry_new": hex(new),
           "code_file": hex(off), "magic_file": hex(loc["magic_file"]),
           "sub_base": hex(loc["sub_base"]), "diagnostic_only": True}
    return rec


def analyze(npy: str):
    """Restore FP16 half-word *bit patterns*; never round through integer floats."""
    import numpy as np
    x = np.load(npy).ravel()
    if x.size < 20:
        raise SystemExit("need at least 20 FP16 half-words (10 u32 words); got %d" % x.size)
    h = x.astype(np.float16).view(np.uint16)          # preserve raw half-word bits
    words = [int(h[2 * i]) | (int(h[2 * i + 1]) << 16) for i in range(10)]
    # A NaN/Inf half cannot round-trip through the host FP16 reader.
    unreliable = [i for i in range(10)
                  if ((int(h[2*i]) & 0x7C00) == 0x7C00) or
                     ((int(h[2*i+1]) & 0x7C00) == 0x7C00)]
    return {"words": [hex(w) for w in words],
            "raw_halves": [int(v) for v in h[:20]],
            "unreliable_words": unreliable}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None); ap.add_argument("--analyze", default=None)
    a = ap.parse_args()
    if a.analyze:
        print(json.dumps(analyze(a.analyze), indent=1)); return 0
    if not (a.base_model and a.out and a.json):
        raise SystemExit("build mode requires --base-model/--out/--json")
    r = build(a.base_model, a.out)
    Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
