#!/usr/bin/env python3
"""Build a single-core post-load code-byte snapshot probe (diagnostic only).

Patch core0's normal completion loop to jump into a zero cave; after the vendor task path
has run, the cave reads selected core0 command-code words and writes them to the output
tensor, then reports completion.  core1 is left untouched; the run is diagnostic, not
numeric or scheduling acceptance.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_min_container as mc
import rk1828_readout_base as rb

CAVE = 0xbe20
HOOK = 0xa1fc
IDLE = 0xa200
EP = 0x70
IO_OFF = 0x90
TARGETS = [0xa134, 0xa13c, 0xaf54, 0xaf90, 0xafb4, 0xafbc, 0xaff0, 0xa1f0]


def emit(code_sub=CAVE, ep_sub=EP, io_off=IO_OFF):
    a=rb._lui_addi
    L=["    auipc t2, 0                         # local code address anchor"]
    L += a("t3", ep_sub-code_sub)
    L += ["    add a1,t2,t3", "    lw a0,%d(a1)"%io_off, "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    off=0
    for addr in TARGETS:
        L += a("t3", addr-code_sub)
        L += ["    add t0,t2,t3", "    lw t1,0(t0)", "    sw t1,%d(a0)              # word %d <- %#x"%(off,off//4,addr)]
        off += 4
    # report ONLY after the eight-word snapshot is complete; use a true immediate 1.
    L += ["    lui t0,1048320", "    addi t1,zero,1", "    sw t1,96(t0)", "1:  j 1b"]
    return L, off//4


def build(model: str, out: str, weight: str):
    m=Path(model).read_bytes(); lay=mc.top_layout_parse(m)
    # core0 command segment starts at NNRV; local image base is 16 bytes before it.
    nnrv=m.find(b"NNRV")
    if nnrv < 0: raise SystemExit("NNRV missing")
    img_base=nnrv-16
    def f(local): return img_base+local
    if any(m[f(CAVE):f(CAVE)+256]): raise SystemExit("cave is not zero")
    lines,n=emit(); asm=eop.HEADER.format(code=hex(CAVE))+"\n".join(lines)+"\n"; prog=eop._assemble(asm,CAVE)
    # `j imm` is a PC-relative offset in this assembler/toolchain; using the absolute
    # cave address encoded a jump to HOOK+CAVE (the r3 failure).  Encode the delta.
    jlines=["    j %s" % hex(CAVE - HOOK)]
    jasm=eop.HEADER.format(code=hex(HOOK))+"\n".join(jlines)+"\n"; jump=eop._assemble(jasm,HOOK)
    d=bytearray(m); d[f(CAVE):f(CAVE)+len(prog)]=prog; d[f(HOOK):f(HOOK)+len(jump)]=jump
    Path(out).write_bytes(d)
    return {"base_model":str(Path(model).resolve()),"base_sha256":hashlib.sha256(m).hexdigest(),
            "out":str(Path(out).resolve()),"out_sha256":hashlib.sha256(d).hexdigest(),
            "weight_sha256":hashlib.sha256(Path(weight).read_bytes()).hexdigest(),
            "cave_local":hex(CAVE),"hook_local":hex(HOOK),"idle_local":hex(IDLE),
            "program_bytes":len(prog),"hook_jump_bytes":jump.hex(),
            "report_after_snapshot":True,"completion_value":1,
            "read_words":n,"target_local_addresses":[hex(x) for x in TARGETS],
            "diagnostic_only":True,"preserves_vendor_task_path_until_completion":True}


def analyze(npy: str):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h) < 16: raise SystemExit("need 16 FP16 halfwords")
    words=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(8)]
    bad=[i for i in range(8) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    return {"words":[hex(w) for w in words],"unreliable_words":bad}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--weight"); ap.add_argument("--out"); ap.add_argument("--json"); ap.add_argument("--analyze")
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not (a.model and a.weight and a.out and a.json): raise SystemExit("model/weight/out/json required")
    r=build(a.model,a.out,a.weight); Path(a.json).write_text(json.dumps(r,indent=1)+"\n"); print(json.dumps(r,indent=1)); return 0

if __name__=="__main__": raise SystemExit(main())
