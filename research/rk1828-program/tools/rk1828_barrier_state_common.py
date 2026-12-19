#!/usr/bin/env python3
"""Barrier entry + common-return snapshot (no stack/DDMA).

Entry at ae90 records counter/low0/4/args.  Common return at b02c records the matching
exit, sets a0=0, and returns to the single epilogue at b030.  The final report hook copies
16 scratch words to output.  The common return is a *function return* snapshot, not a
proof that the wait succeeded on this path.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb
import rk1828_barrier_scratch_nostack as base

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
RET_HOOK=0xb02c; RET_CAVE=0xbf00; RET_RESUME=0xb030
FINAL_HOOK=0xa1fc; FINAL_CAVE=0xc100; SCRATCH=0xc800; IO_OFF=0x90; EP=0x70

def asm(addr,lines): return eop._assemble(eop.HEADER.format(code=hex(addr))+"\n".join(lines)+"\n",addr)
def jw(target,pc): return "    .word %#010x" % base.jal(0,target,pc)

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    for a in (ENTRY_CAVE,RET_CAVE,FINAL_CAVE):
        if any(m[img+a:img+a+128]): raise SystemExit('cave not zero')
    d=bytearray(m)
    E=["    auipc a3, 0"]
    E += rb._lui_addi("a4", SCRATCH-ENTRY_CAVE)
    E += ["    add a3,a3,a4", "    lw a4,0(a3)", "    addi a4,a4,1", "    sw a4,0(a3)", "    sw a4,24(a3)",
          "    sw zero,60(a3)", "    lw a4,0(zero)", "    sw a4,4(a3)", "    lw a4,4(zero)", "    sw a4,8(a3)",
          "    sw a0,12(a3)", "    sw a1,16(a3)", "    sw a2,20(a3)"]
    E += rb._lui_addi("a4",0xCAFE0001); E += ["    sw a4,28(a3)", "    lui a3,524288"]
    pc=ENTRY_CAVE+4*len(E); E.append(jw(ENTRY_RESUME,pc)); en=asm(ENTRY_CAVE,E)
    R=["    auipc a3, 0"]
    R += rb._lui_addi("a4", SCRATCH-RET_CAVE)
    R += ["    add a3,a3,a4", "    lw a4,0(a3)", "    sw a4,52(a3)",
          "    lw a4,0(zero)", "    sw a4,32(a3)", "    lw a4,4(zero)", "    sw a4,36(a3)",
          "    sw a0,40(a3)", "    sw a1,44(a3)", "    sw a2,48(a3)"]
    R += rb._lui_addi("a4",0xCAFE0002); R += ["    sw a4,56(a3)", "    addi a4,zero,1", "    sw a4,60(a3)", "    addi a0,zero,0"]
    pc=RET_CAVE+4*len(R); R.append(jw(RET_RESUME,pc)); ex=asm(RET_CAVE,R)
    # final copy 16 words and report
    F=["    auipc t0, 0"]
    F += rb._lui_addi("a4", SCRATCH-FINAL_CAVE)
    F += ["    add a3,t0,a4"]
    F += rb._lui_addi("a4", EP-FINAL_CAVE)
    F += ["    add a1,t0,a4", "    lw a0,%d(a1)"%IO_OFF, "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    for i in range(16): F += ["    lw a4,%d(a3)"%(4*i), "    sw a4,%d(a0)"%(4*i)]
    F += ["    lui a4,1048320", "    addi a3,zero,1", "    sw a3,96(a4)", "1:  j 1b"]
    fi=asm(FINAL_CAVE,F)
    d[img+ENTRY_CAVE:img+ENTRY_CAVE+len(en)]=en; d[img+RET_CAVE:img+RET_CAVE+len(ex)]=ex; d[img+FINAL_CAVE:img+FINAL_CAVE+len(fi)]=fi
    for hook,cave in [(ENTRY_HOOK,ENTRY_CAVE),(RET_HOOK,RET_CAVE),(FINAL_HOOK,FINAL_CAVE)]:
        d[img+hook:img+hook+4]=struct.pack('<I',base.jal(0,cave,hook))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),'out_sha256':hashlib.sha256(d).hexdigest(),
            'entry_hook':hex(ENTRY_HOOK),'ret_hook':hex(RET_HOOK),'final_hook':hex(FINAL_HOOK),
            'entry_cave':hex(ENTRY_CAVE),'ret_cave':hex(RET_CAVE),'final_cave':hex(FINAL_CAVE),'scratch':hex(SCRATCH),
            'entry_bytes':en.hex(),'ret_bytes':ex.hex(),'final_bytes':fi.hex(),
            'no_stack':True,'no_ddma_reads':True,'snapshot_kind':'function_return_before_ret','diagnostic_only':True}

def analyze(npy):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h)<32: raise SystemExit('need 16 words')
    w=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(16)]
    bad=[i for i in range(16) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    return {'words':[hex(x) for x in w],'unreliable_words':bad,'entry_seq':hex(w[6]),'exit_seq':hex(w[13]),
            'exit_valid':w[6]==w[13] and w[15]==1,'tags_ok':w[7]==0xCAFE0001 and w[14]==0xCAFE0002}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--json'); ap.add_argument('--analyze')
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not(a.model and a.out and a.json): raise SystemExit('model/out/json required')
    r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
