#!/usr/bin/env python3
"""Build a bounded read-only diagnostic for low addresses 0x00..0x3c.

No low-window writes are performed.  The 16 words are packed into the existing FP16
output tensor and decoded by bit pattern.  This is a diagnostic carrier, not numeric or
multi-core acceptance.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_readout_base as rb
import emit_own_program as eop

CODE = 0x1502C; EP = 0x70; IO_OFF = 0x90


def emit(code_sub=CODE, ep_sub=EP, io_off=IO_OFF):
    a = rb._lui_addi
    L = ["    auipc t2, 0                         # anchor: code_sub"]
    L += a("t3", ep_sub - code_sub)
    L += ["    add   a1, t2, t3",
          "    lw    a0, %d(a1)                   # output pointer" % io_off,
          "    lui   a5, 262144", "    addi  a5, a5, -1", "    and   a0, a0, a5",
          "    lui   t4, 1048320                  # PC block"]
    off = 0
    for addr in range(0x00, 0x40, 4):
        L.extend(a("t0", addr)); L.append("    lw    t1, 0(t0)")
        L.append("    sw    t1, %d(a0)              # w%d read %#x" % (off, off // 4, addr)); off += 4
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
    if off + len(prog) > len(src) or any(src[off:off + len(prog)]):
        raise SystemExit("code region not zero/fit")
    data = bytearray(src); data[off:off + len(prog)] = prog
    old = struct.unpack_from("<I", data, loc["entry_file"])[0]
    new = (code_sub - loc["entry_base"]) & 0xFFFFFFFF
    struct.pack_into("<I", data, loc["entry_file"], new)
    Path(out).write_bytes(data)
    return {"base_model": str(Path(base_model).resolve()),
            "source_sha256": hashlib.sha256(src).hexdigest(),
            "out": str(Path(out).resolve()), "out_sha256": hashlib.sha256(data).hexdigest(),
            "program_bytes": len(prog), "program_sha256": hashlib.sha256(prog).hexdigest(),
            "read_words": nwords, "code_sub": hex(code_sub), "ep_sub": hex(ep_sub),
            "io_off": hex(io_off), "entry_old": hex(old), "entry_new": hex(new),
            "code_file": hex(off), "diagnostic_read_only": True}


def analyze(npy: str):
    import numpy as np
    x = np.load(npy).ravel()
    if x.size < 32:
        raise SystemExit("need at least 32 FP16 halfwords (16 u32 words)")
    h = x.astype(np.float16).view(np.uint16)
    words = [int(h[2*i]) | (int(h[2*i+1]) << 16) for i in range(16)]
    bad = [i for i in range(16) if (int(h[2*i]) & 0x7C00) == 0x7C00 or
           (int(h[2*i+1]) & 0x7C00) == 0x7C00]
    return {"words": [hex(w) for w in words], "raw_halves": [int(v) for v in h[:32]],
            "unreliable_words": bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None); ap.add_argument("--analyze", default=None)
    a = ap.parse_args()
    if a.analyze:
        print(json.dumps(analyze(a.analyze), indent=1)); return 0
    if not (a.base_model and a.out and a.json):
        raise SystemExit("build mode requires --base-model/--out/--json")
    r = build(a.base_model, a.out); Path(a.json).write_text(json.dumps(r, indent=1)+"\n")
    print(json.dumps(r, indent=1)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
