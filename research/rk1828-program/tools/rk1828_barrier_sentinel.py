#!/usr/bin/env python3
"""Independent-scratch sentinel/staged-read diagnostic for core0 barrier.

S = local 0xc600:
  0 sentinel, 4 counter, 8 immediate_seq, 12 immediate_complete,
  16 return_read_seq, 20 return_read_complete, 24 immediate_low0,
  28 immediate_low4, 32 immediate_a2, 36 tagC.

Entry writes sentinel/counter and clears immediate/return flags.  Immediate hook
(af58, after low0 write) writes seq/low0/4/a2 and complete.  Common return copies the
immediate seq/complete into return_read fields.  Final report copies 10 words to output.
No stack, no DDMA, no numeric claim.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb
import rk1828_barrier_scratch_nostack as base

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
IMM_HOOK=0xaf58; IMM_CAVE=0xc000; IMM_RESUME=0xaf5c
RET_HOOK=0xb02c; RET_CAVE=0xbf00; RET_RESUME=0xb030
FINAL_HOOK=0xa1fc; FINAL_CAVE=0xc100
S=0xc600; IO_OFF=0x90; EP=0x70

def asm(addr,lines): return eop._assemble(eop.HEADER.format(code=hex(addr))+"\n".join(lines)+"\n",addr)
def jw(target,pc): return "    .word %#010x" % base.jal(0,target,pc)

def store_const(L,reg,off,val):
    L += rb._lui_addi(reg,val); L.append("    sw %s,%d(a3)"%(reg,off))

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    for a in (ENTRY_CAVE,IMM_CAVE,RET_CAVE,FINAL_CAVE,S):
        if any(m[img+a:img+a+128]): raise SystemExit('cave/scratch not zero %#x'%a)
    d=bytearray(m)
    # Entry
    E=["    auipc a3, 0"]
    E += rb._lui_addi("a4", S-ENTRY_CAVE)
    E += ["    add a3,a3,a4"]
    store_const(E,"a4",0,0xA5C0DE01)
    E += ["    lw a4,4(a3)", "    addi a4,a4,1", "    sw a4,4(a3)",
          "    sw zero,12(a3)", "    sw zero,16(a3)", "    sw zero,20(a3)",
          "    sw zero,44(a3)", "    lui a3,524288"]
    pc=ENTRY_CAVE+4*len(E); E.append(jw(ENTRY_RESUME,pc)); en=asm(ENTRY_CAVE,E)
    # Immediate
    I=["    auipc a3, 0"]
    I += rb._lui_addi("a4", S-IMM_CAVE)
    I += ["    add a3,a3,a4", "    lw a4,4(a3)", "    sw a4,8(a3)",
          "    lw a4,0(zero)", "    sw a4,24(a3)", "    lw a4,4(zero)", "    sw a4,28(a3)",
          "    sw a2,32(a3)", "    addi a4,zero,1", "    sw a4,12(a3)"]
    store_const(I,"a4",36,0xCAFE0003)
    pc=IMM_CAVE+4*len(I); I.append(jw(IMM_RESUME,pc)); imm=asm(IMM_CAVE,I)
    # Common return reads/copies immediate state
    R=["    auipc a3, 0"]
    R += rb._lui_addi("a4", S-RET_CAVE)
    R += ["    add a3,a3,a4", "    lw a4,8(a3)", "    sw a4,16(a3)",
          "    lw a4,12(a3)", "    sw a4,20(a3)"]
    R += rb._lui_addi("a4",0xCAFE0002); R += ["    sw a4,40(a3)", "    addi a4,zero,1", "    sw a4,44(a3)", "    addi a0,zero,0"]
    pc=RET_CAVE+4*len(R); R.append(jw(RET_RESUME,pc)); ret=asm(RET_CAVE,R)
    # Final copy 10 words
    F=["    auipc t0, 0"]
    F += rb._lui_addi("a4", S-FINAL_CAVE)
    F += ["    add a3,t0,a4"]
    F += rb._lui_addi("a4", EP-FINAL_CAVE)
    F += ["    add a1,t0,a4", "    lw a0,%d(a1)"%IO_OFF, "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    for i in range(12): F += ["    lw a4,%d(a3)"%(4*i), "    sw a4,%d(a0)"%(4*i)]
    F += ["    lui a4,1048320", "    addi a3,zero,1", "    sw a3,96(a4)", "1:  j 1b"]
    fin=asm(FINAL_CAVE,F)
    for a,data in [(ENTRY_CAVE,en),(IMM_CAVE,imm),(RET_CAVE,ret),(FINAL_CAVE,fin)]: d[img+a:img+a+len(data)]=data
    for hook,cave in [(ENTRY_HOOK,ENTRY_CAVE),(IMM_HOOK,IMM_CAVE),(RET_HOOK,RET_CAVE),(FINAL_HOOK,FINAL_CAVE)]:
        d[img+hook:img+hook+4]=struct.pack('<I',base.jal(0,cave,hook))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),'out_sha256':hashlib.sha256(d).hexdigest(),
            'scratch':hex(S),'read_words':12,'hooks':{'entry':hex(ENTRY_HOOK),'immediate':hex(IMM_HOOK),'return':hex(RET_HOOK),'final':hex(FINAL_HOOK)},
            'caves':{'entry':hex(ENTRY_CAVE),'immediate':hex(IMM_CAVE),'return':hex(RET_CAVE),'final':hex(FINAL_CAVE)},
            'no_stack':True,'no_ddma_reads':True,'diagnostic_only':True}

def analyze(npy):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h)<24: raise SystemExit('need 12 words')
    w=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(12)]
    bad=[i for i in range(12) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    return {'words':[hex(x) for x in w],'unreliable_words':bad,'sentinel_ok':w[0]==0xA5C0DE01,
            'counter':hex(w[1]),'immediate_seq':hex(w[2]),'immediate_complete':w[3]==1,
            'return_read_seq':hex(w[4]),'return_read_complete':w[5]==1,
            'same_call_seq':w[1]==w[2]==w[4],
            'tagC_ok':w[9]==0xCAFE0003,'tagB_ok':w[10]==0xCAFE0002,
            'return_stage_recorded':w[11]==1 and w[10]==0xCAFE0002,
            'immediate_low':[hex(w[6]),hex(w[7])],'immediate_a2':hex(w[8])}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--json'); ap.add_argument('--analyze')
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not(a.model and a.out and a.json): raise SystemExit('model/out/json required')
    r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
