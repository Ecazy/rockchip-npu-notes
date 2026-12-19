#!/usr/bin/env python3
"""Same-call aef0 + duplicated af50 B records for scratch hold control (no stack/DDMA)."""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb
import rk1828_barrier_scratch_nostack as base

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
A_HOOK=0xaef0; A_CAVE=0xbf00; A_RESUME=0xaef4
B_HOOK=0xaf50; B_CAVE=0xc000; B_RESUME=0xaf54
RET_HOOK=0xb02c; RET_CAVE=0xc100; RET_RESUME=0xb030
FINAL_HOOK=0xa1fc; FINAL_CAVE=0xc200
S=0xc600; IO_OFF=0x90; EP=0x70

def asm(addr,lines): return eop._assemble(eop.HEADER.format(code=hex(addr))+"\n".join(lines)+"\n",addr)
def jw(target,pc): return "    .word %#010x" % base.jal(0,target,pc)
def const(L,reg,val): L += rb._lui_addi(reg,val)

def record(A,base,low,arg,seq,complete,tag):
    # A is line list; base=auipc cave address, offsets absolute in S.
    A += ["    auipc a3, 0"]
    A += rb._lui_addi("a4", S-base)
    A += ["    add a3,a3,a4", "    lw a4,4(a3)", "    sw a4,%d(a3)"%seq,
          "    lw a4,0(zero)", "    sw a4,%d(a3)"%low[0], "    lw a4,4(zero)", "    sw a4,%d(a3)"%low[1],
          "    sw a2,%d(a3)"%arg, "    addi a4,zero,1", "    sw a4,%d(a3)"%complete]
    const(A,"a4",tag); A += ["    sw a4,%d(a3)"% (complete+4)]

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    for a in (ENTRY_CAVE,A_CAVE,B_CAVE,RET_CAVE,FINAL_CAVE,S):
        if any(m[img+a:img+a+128]): raise SystemExit('cave/scratch not zero %#x'%a)
    d=bytearray(m)
    # entry
    E=["    auipc a3, 0"]; E += rb._lui_addi("a4",S-ENTRY_CAVE); E += ["    add a3,a3,a4"]
    const(E,"a4",0xA5C0DE01); E += ["    sw a4,0(a3)", "    lw a4,4(a3)", "    addi a4,a4,1", "    sw a4,4(a3)",
          "    sw zero,24(a3)", "    sw zero,48(a3)", "    sw zero,96(a3)", "    sw zero,56(a3)", "    sw zero,60(a3)",
          "    sw zero,64(a3)", "    sw zero,68(a3)", "    sw zero,76(a3)", "    lui a3,524288"]
    pc=ENTRY_CAVE+4*len(E); E.append(jw(ENTRY_RESUME,pc)); en=asm(ENTRY_CAVE,E)
    # A at aef0
    A=[]; record(A,A_CAVE,[8,12],16,20,24,0xCAFE000A); A += ["    lui t0,1048322"]
    pc=A_CAVE+4*len(A); A.append(jw(A_RESUME,pc)); a=asm(A_CAVE,A)
    # B at af50
    B=[]; record(B,B_CAVE,[32,36],40,44,48,0xCAFE000B)
    # duplicate B record in a second scratch region, reusing the a3 base established
    # by the first record (no second AUIPC anchor).
    B += ["    lw a4,4(a3)", "    sw a4,92(a3)",
          "    lw a4,0(zero)", "    sw a4,80(a3)", "    lw a4,4(zero)", "    sw a4,84(a3)",
          "    sw a2,88(a3)", "    addi a4,zero,1", "    sw a4,96(a3)"]
    const(B,"a4",0xCAFE000D); B += ["    sw a4,100(a3)", "    addi t3,a1,3"]
    pc=B_CAVE+4*len(B); B.append(jw(B_RESUME,pc)); b=asm(B_CAVE,B)
    # return copies both stages
    R=["    auipc a3, 0"]; R += rb._lui_addi("a4",S-RET_CAVE); R += ["    add a3,a3,a4",
          "    lw a4,20(a3)", "    sw a4,56(a3)", "    lw a4,24(a3)", "    sw a4,60(a3)",
          "    lw a4,44(a3)", "    sw a4,64(a3)", "    lw a4,48(a3)", "    sw a4,68(a3)"]
    const(R,"a4",0xCAFE000C); R += ["    sw a4,72(a3)", "    addi a4,zero,1", "    sw a4,76(a3)", "    addi a0,zero,0"]
    pc=RET_CAVE+4*len(R); R.append(jw(RET_RESUME,pc)); ret=asm(RET_CAVE,R)
    # final 20 words
    F=["    auipc t0, 0"]; F += rb._lui_addi("a4",S-FINAL_CAVE); F += ["    add a3,t0,a4"]
    F += rb._lui_addi("a4",EP-FINAL_CAVE); F += ["    add a1,t0,a4", "    lw a0,%d(a1)"%IO_OFF,
          "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    for i in range(26): F += ["    lw a4,%d(a3)"%(4*i), "    sw a4,%d(a0)"%(4*i)]
    F += ["    lui a4,1048320", "    addi a3,zero,1", "    sw a3,96(a4)", "1:  j 1b"]
    fin=asm(FINAL_CAVE,F)
    for addr,data in [(ENTRY_CAVE,en),(A_CAVE,a),(B_CAVE,b),(RET_CAVE,ret),(FINAL_CAVE,fin)]: d[img+addr:img+addr+len(data)]=data
    for hook,cave in [(ENTRY_HOOK,ENTRY_CAVE),(A_HOOK,A_CAVE),(B_HOOK,B_CAVE),(RET_HOOK,RET_CAVE),(FINAL_HOOK,FINAL_CAVE)]:
        d[img+hook:img+hook+4]=struct.pack('<I',base.jal(0,cave,hook))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),'out_sha256':hashlib.sha256(d).hexdigest(),
            'scratch':hex(S),'read_words':26,'hooks':{'entry':hex(ENTRY_HOOK),'aef0':hex(A_HOOK),'af50':hex(B_HOOK),'return':hex(RET_HOOK),'final':hex(FINAL_HOOK)},
            'caves':{'entry':hex(ENTRY_CAVE),'aef0':hex(A_CAVE),'af50':hex(B_CAVE),'return':hex(RET_CAVE),'final':hex(FINAL_CAVE)},
            'same_call_stages':['aef0','af50','af50-b2'],'no_stack':True,'no_ddma_reads':True,'diagnostic_only':True}

def analyze(npy):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h)<52: raise SystemExit('need 26 words')
    w=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(26)]
    bad=[i for i in range(26) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    return {'words':[hex(x) for x in w],'unreliable_words':bad,'sentinel_ok':w[0]==0xA5C0DE01,
            'counter':hex(w[1]),
            'a':{'low':[hex(w[2]),hex(w[3])],'a2':hex(w[4]),'seq':hex(w[5]),'complete':w[6]==1,'tag_ok':w[7]==0xCAFE000A},
            'b':{'low':[hex(w[8]),hex(w[9])],'a2':hex(w[10]),'seq':hex(w[11]),'complete':w[12]==1,'tag_ok':w[13]==0xCAFE000B},
            'return':{'a_seq':hex(w[14]),'a_complete':w[15]==1,'b_seq':hex(w[16]),'b_complete':w[17]==1,'tag_ok':w[18]==0xCAFE000C,'valid':w[19]==1},
            'b2':{'low':[hex(w[20]),hex(w[21])],'a2':hex(w[22]),'seq':hex(w[23]),'complete':w[24]==1,'tag_ok':w[25]==0xCAFE000D},
            'same_call':w[1]==w[5]==w[11]==w[14]==w[16] and w[6]==1 and w[12]==1 and w[15]==1 and w[17]==1 and w[19]==1,
            'hold_consistent':w[8:13]==w[20:25] and w[13]==0xCAFE000B and w[25]==0xCAFE000D}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--json'); ap.add_argument('--analyze')
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not(a.model and a.out and a.json): raise SystemExit('model/out/json required')
    r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
