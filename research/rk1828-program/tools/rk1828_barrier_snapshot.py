#!/usr/bin/env python3
"""Build a bounded core0 barrier-state snapshot diagnostic (no device execution here).

Hooks the barrier entry (before low0/4 writes), the post-wait point (after wait, before
release writes) and the original completion-report site.  State is stored in a local zero
scratch and read back to the output after the original report point.  core1 is untouched.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb

ENTRY_HOOK = 0xae90
EXIT_HOOK = 0xafb4
REPORT_HOOK = 0xa1fc
ENTRY_CAVE = 0xbe20
EXIT_CAVE = 0xbf00
FINAL_CAVE = 0xc100
SCRATCH = 0xc800
# The first instruction is `mv t3,t0`; the AUIPC anchor is therefore cave+4.
ENTRY_ANCHOR = ENTRY_CAVE + 4
EXIT_ANCHOR = EXIT_CAVE + 4
IO_OFF = 0x90
EP = 0x70


def asm_at(addr: int, lines: list[str]) -> bytes:
    return eop._assemble(eop.HEADER.format(code=hex(addr)) + "\n".join(lines) + "\n", addr)


def j(dst: int, src: int):
    # This assembler's `j imm` uses a PC-relative offset.
    return "    j %s" % hex(dst - src)


def store_word(lines, scratch_reg, off, src_reg):
    lines.append("    sw %s, %d(%s)" % (src_reg, off, scratch_reg))


def entry_cave():
    L=["    mv t3,t0", "    auipc t2, 0", "    mv t0,t2"]
    L += rb._lui_addi("t4", SCRATCH-ENTRY_ANCHOR)
    L += ["    add t4,t0,t4", "    sw t3,64(t4)",
          "    sw a0,0(t4)", "    sw a1,4(t4)", "    sw a2,8(t4)",
          "    lw t1,0(zero)", "    sw t1,12(t4)", "    lw t1,4(zero)", "    sw t1,16(t4)"]
    for i,addr in enumerate([0xfff02404,0xfff02408,0xfff024a0]):
        L += rb._lui_addi("t3", addr); L += ["    lw t1,0(t3)", "    sw t1,%d(t4)"%(20+4*i)]
    L += ["    lw t0,64(t4)", "    lui a3, 524288"]
    L += rb._lui_addi("t4", 0xae94-ENTRY_ANCHOR)
    L += ["    add t3,t2,t4", "    jalr zero, 0(t3)"]
    return L

def exit_cave():
    L=["    mv t3,t0", "    auipc t2, 0", "    mv t0,t2"]
    L += rb._lui_addi("t4", SCRATCH-EXIT_ANCHOR)
    L += ["    add t4,t0,t4", "    sw t3,68(t4)",
          "    lw t1,0(zero)", "    sw t1,32(t4)", "    lw t1,4(zero)", "    sw t1,36(t4)",
          "    sw a0,40(t4)", "    sw a1,44(t4)", "    sw a2,48(t4)"]
    for i,addr in enumerate([0xfff02404,0xfff02408]):
        L += rb._lui_addi("t3", addr); L += ["    lw t1,0(t3)", "    sw t1,%d(t4)"%(52+4*i)]
    # restore the original DDMA base in t0 before returning to the release path
    L += ["    lw t0,68(t4)", "    sw a2,4(zero)", "    addi t4,zero,32", "    sw t4,0(zero)"]
    # t0 now holds the DDMA base; t2 still holds the cave-local image anchor.
    L += rb._lui_addi("t4", 0xafc0-EXIT_ANCHOR)
    L += ["    add t3,t2,t4", "    jalr zero, 0(t3)"]
    return L

def final_cave():
    L=["    auipc t0, 0"]
    L += rb._lui_addi("t3", SCRATCH-FINAL_CAVE)
    L += ["    add t4,t0,t3"]
    L += rb._lui_addi("t3", EP-FINAL_CAVE)
    L += ["    add a1,t0,t3", "    lw a0,%d(a1)"%IO_OFF, "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    for i,off in enumerate([0,4,8,12,16,20,24,28,32,36,40,44,48,52,56]):
        L += ["    lw t1,%d(t4)"%off, "    sw t1,%d(a0)"%(4*i)]
    L += ["    lui t3,1048320", "    addi t2,zero,1", "    sw t2,96(t3)", "1:  j 1b"]
    return L

def build(model: str, out: str):
    m=Path(model).read_bytes(); nnrv=m.find(b"NNRV")
    if nnrv<0: raise SystemExit("NNRV missing")
    img=nnrv-16
    def f(a): return img+a
    for a,size in [(ENTRY_CAVE,0x100),(EXIT_CAVE,0x100),(FINAL_CAVE,0x200),(SCRATCH,0x100)]:
        if any(m[f(a):f(a)+size]): raise SystemExit("cave/scratch %#x not zero"%a)
    d=bytearray(m)
    en=asm_at(ENTRY_CAVE,entry_cave()); ex=asm_at(EXIT_CAVE,exit_cave()); fin=asm_at(FINAL_CAVE,final_cave())
    d[f(ENTRY_CAVE):f(ENTRY_CAVE)+len(en)]=en
    d[f(EXIT_CAVE):f(EXIT_CAVE)+len(ex)]=ex
    d[f(FINAL_CAVE):f(FINAL_CAVE)+len(fin)]=fin
    # Hooks: j is relative in this assembler.
    for hook,dst,name in [(ENTRY_HOOK,ENTRY_CAVE,"entry"),(EXIT_HOOK,EXIT_CAVE,"exit"),(REPORT_HOOK,FINAL_CAVE,"report")]:
        jump=asm_at(hook,[j(dst,hook)])
        d[f(hook):f(hook)+4]=jump
    Path(out).write_bytes(d)
    hooks = {"entry": bytes(d[f(ENTRY_HOOK):f(ENTRY_HOOK)+4]).hex(),
             "exit": bytes(d[f(EXIT_HOOK):f(EXIT_HOOK)+4]).hex(),
             "report": bytes(d[f(REPORT_HOOK):f(REPORT_HOOK)+4]).hex()}
    return {"model":str(Path(model).resolve()),"out":str(Path(out).resolve()),
            "source_sha256":hashlib.sha256(m).hexdigest(),"out_sha256":hashlib.sha256(d).hexdigest(),
            "entry_hook":hex(ENTRY_HOOK),"exit_hook":hex(EXIT_HOOK),"report_hook":hex(REPORT_HOOK),
            "entry_cave":hex(ENTRY_CAVE),"exit_cave":hex(EXIT_CAVE),"final_cave":hex(FINAL_CAVE),
            "scratch":hex(SCRATCH),"read_words":15,"diagnostic_only":True,
            "hook_bytes":hooks,
            "preserves_wait":True,"preserves_report_after_snapshot":True}

def analyze(npy: str):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h)<30: raise SystemExit("need 15 words")
    words=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(15)]
    bad=[i for i in range(15) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    return {"words":[hex(w) for w in words],"unreliable_words":bad}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--json"); ap.add_argument("--analyze")
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not (a.model and a.out and a.json): raise SystemExit("model/out/json required")
    r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+"\n"); print(json.dumps(r,indent=1)); return 0

if __name__=="__main__": raise SystemExit(main())
