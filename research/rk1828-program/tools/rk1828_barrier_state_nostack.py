#!/usr/bin/env python3
"""No-stack/no-DDMA core0 barrier state snapshot (entry/exit low0/4 + args)."""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb
import rk1828_barrier_scratch_nostack as base

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
EXIT_HOOK=0xafb4; EXIT_CAVE=0xbf00; EXIT_RESUME=0xafb8
FINAL_HOOK=0xa1fc; FINAL_CAVE=0xc100; SCRATCH=0xc800; IO_OFF=0x90; EP=0x70

def asm(addr,lines): return eop._assemble(eop.HEADER.format(code=hex(addr))+"\n".join(lines)+"\n",addr)

def jw(target,pc): return "    .word %#010x" % base.jal(0,target,pc)

def store_block(cave,offsets,resume,original,tail):
    L=["    auipc a3, 0"]
    L += rb._lui_addi("a4", SCRATCH-cave)
    L += ["    add a3,a3,a4"]
    for off,reg in offsets:
        L.append("    sw %s,%d(a3)"%(reg,off))
    for off,val in [(20,0xCAFE0001)] if cave==ENTRY_CAVE else [(44,0xCAFE0002)]:
        L += rb._lui_addi("a4",val); L.append("    sw a4,%d(a3)"%off)
    L += [original] + tail
    pc=cave+4*len(L); L.append(jw(resume,pc)); return L

def final_cave():
    L=["    auipc t0, 0"]
    L += rb._lui_addi("a4", SCRATCH-FINAL_CAVE)
    L += ["    add a3,t0,a4"]
    L += rb._lui_addi("a4", EP-FINAL_CAVE)
    L += ["    add a1,t0,a4", "    lw a0,%d(a1)"%IO_OFF, "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    for i in range(16):
        L += ["    lw a4,%d(a3)"%(4*i), "    sw a4,%d(a0)"%(4*i)]
    L += ["    lui a4,1048320", "    addi a3,zero,1", "    sw a3,96(a4)", "1:  j 1b"]
    return L

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    for a in (ENTRY_CAVE,EXIT_CAVE,FINAL_CAVE):
        if any(m[img+a:img+a+128]): raise SystemExit('cave not zero')
    d=bytearray(m)
    en=asm(ENTRY_CAVE,store_block(ENTRY_CAVE,[(0,'zero'),(4,'zero'),(8,'a0'),(12,'a1'),(16,'a2')],ENTRY_RESUME,"    lui a3,524288",[]))
    # low0/low4 values need lw into a4, not direct zero stores; replace simple stores by explicit code below
    # rebuild entry with explicit low reads
    E=["    auipc a3, 0"]
    E += rb._lui_addi("a4", SCRATCH-ENTRY_CAVE)
    E += ["    add a3,a3,a4",
          "    lw a4,0(a3)", "    addi a4,a4,1", "    sw a4,0(a3)", "    sw a4,24(a3)",
          "    sw zero,60(a3)",
          "    lw a4,0(zero)", "    sw a4,4(a3)", "    lw a4,4(zero)", "    sw a4,8(a3)",
          "    sw a0,12(a3)", "    sw a1,16(a3)", "    sw a2,20(a3)"]
    E += rb._lui_addi("a4",0xCAFE0001); E += ["    sw a4,28(a3)", "    lui a3,524288"]
    pc=ENTRY_CAVE+4*len(E); E.append(jw(ENTRY_RESUME,pc)); en=asm(ENTRY_CAVE,E)
    X=["    auipc a3, 0"]
    X += rb._lui_addi("a4", SCRATCH-EXIT_CAVE)
    X += ["    add a3,a3,a4",
          "    lw a4,0(a3)", "    sw a4,52(a3)",
          "    lw a4,0(zero)", "    sw a4,32(a3)", "    lw a4,4(zero)", "    sw a4,36(a3)",
          "    sw a0,40(a3)", "    sw a1,44(a3)", "    sw a2,48(a3)"]
    X += rb._lui_addi("a4",0xCAFE0002); X += ["    sw a4,56(a3)", "    addi a4,zero,1", "    sw a4,60(a3)", "    sw a2,4(zero)"]
    pc=EXIT_CAVE+4*len(X); X.append(jw(EXIT_RESUME,pc)); ex=asm(EXIT_CAVE,X)
    fi=asm(FINAL_CAVE,final_cave())
    d[img+ENTRY_CAVE:img+ENTRY_CAVE+len(en)]=en; d[img+EXIT_CAVE:img+EXIT_CAVE+len(ex)]=ex; d[img+FINAL_CAVE:img+FINAL_CAVE+len(fi)]=fi
    for hook,cave in [(ENTRY_HOOK,ENTRY_CAVE),(EXIT_HOOK,EXIT_CAVE),(FINAL_HOOK,FINAL_CAVE)]:
        d[img+hook:img+hook+4]=struct.pack('<I',base.jal(0,cave,hook))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),'out_sha256':hashlib.sha256(d).hexdigest(),
            'entry_cave':hex(ENTRY_CAVE),'exit_cave':hex(EXIT_CAVE),'final_cave':hex(FINAL_CAVE),'scratch':hex(SCRATCH),
            'entry_bytes':en.hex(),'exit_bytes':ex.hex(),'final_bytes':fi.hex(),'no_stack':True,'no_ddma_reads':True,'diagnostic_only':True}

def analyze(npy):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h)<32: raise SystemExit('need 16 words')
    words=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(16)]
    bad=[i for i in range(16) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    entry_seq=words[6]; exit_seq=words[13]; valid=words[15]
    return {'words':[hex(w) for w in words],'unreliable_words':bad,
            'entry_seq':hex(entry_seq),'exit_seq':hex(exit_seq),'exit_valid':exit_seq==entry_seq and valid==1,
            'tags_ok':words[7]==0xCAFE0001 and words[14]==0xCAFE0002}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--json'); ap.add_argument('--analyze')
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not(a.model and a.out and a.json): raise SystemExit('model/out/json required')
    r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
