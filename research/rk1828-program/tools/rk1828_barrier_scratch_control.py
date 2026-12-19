#!/usr/bin/env python3
"""Barrier entry/exit hooks with local scratch writes/reads only (no DDMA reads).

This control keeps the original output and completion path; scratch is at local 0xc800.
Each cave saves t0..t4 on the stack, performs a scratch write/read of a0/a1/a2, restores
registers, and returns with a raw JAL to the original next instruction.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
EXIT_HOOK=0xafb4; EXIT_CAVE=0xbf00; EXIT_RESUME=0xafb8
SCRATCH=0xc800

def jal(rd,target,pc):
    imm=(target-pc)&0x1fffff
    return (((imm>>20)&1)<<31 | ((imm>>1)&0x3ff)<<21 | ((imm>>11)&1)<<20 |
            ((imm>>12)&0xff)<<12 | ((rd&31)<<7) | 0x6f)

def asm_at(addr,lines):
    return eop._assemble(eop.HEADER.format(code=hex(addr))+"\n".join(lines)+"\n",addr)

def cave_lines(cave,resume,original):
    L=["    addi sp,sp,-32", "    sw t0,0(sp)", "    sw t1,4(sp)", "    sw t2,8(sp)",
       "    sw t3,12(sp)", "    sw t4,16(sp)", "    auipc t0,0"]
    L += rb._lui_addi("t3", SCRATCH-(cave+24))  # AUIPC is at cave+24
    L += ["    add t4,t0,t3", "    sw a0,0(t4)", "    sw a1,4(t4)", "    sw a2,8(t4)",
          "    lw t1,0(t4)", "    lw t1,4(t4)", "    lw t1,8(t4)"]
    L += ["    lw t4,16(sp)", "    lw t3,12(sp)", "    lw t2,8(sp)", "    lw t1,4(sp)",
          "    lw t0,0(sp)", "    addi sp,sp,32", original[-4:] if False else ""]
    # caller supplies the original instruction separately
    return L

def build_cave(cave,resume,original_insn):
    L=["    addi sp,sp,-32", "    sw t0,0(sp)", "    sw t1,4(sp)", "    sw t2,8(sp)",
       "    sw t3,12(sp)", "    sw t4,16(sp)", "    auipc t0,0"]
    L += rb._lui_addi("t3", SCRATCH-(cave+24))
    L += ["    add t4,t0,t3", "    sw a0,0(t4)", "    sw a1,4(t4)", "    sw a2,8(t4)",
          "    lw t1,0(t4)", "    lw t1,4(t4)", "    lw t1,8(t4)"]
    L += ["    lw t4,16(sp)", "    lw t3,12(sp)", "    lw t2,8(sp)", "    lw t1,4(sp)",
          "    lw t0,0(sp)", "    addi sp,sp,32", "    .word %#010x" % struct.unpack('<I',original_insn)[0]]
    pc=cave+4*len(L)
    L.append("    .word %#010x" % jal(0,resume,pc))
    return L

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    if n<0: raise SystemExit('NNRV missing')
    for a in (ENTRY_CAVE,EXIT_CAVE):
        if any(m[img+a:img+a+128]): raise SystemExit('cave %#x not zero'%a)
    en=asm_at(ENTRY_CAVE,build_cave(ENTRY_CAVE,ENTRY_RESUME,m[img+ENTRY_HOOK:img+ENTRY_HOOK+4]))
    ex=asm_at(EXIT_CAVE,build_cave(EXIT_CAVE,EXIT_RESUME,m[img+EXIT_HOOK:img+EXIT_HOOK+4]))
    d=bytearray(m); d[img+ENTRY_CAVE:img+ENTRY_CAVE+len(en)]=en; d[img+EXIT_CAVE:img+EXIT_CAVE+len(ex)]=ex
    d[img+ENTRY_HOOK:img+ENTRY_HOOK+4]=struct.pack('<I',jal(0,ENTRY_CAVE,ENTRY_HOOK))
    d[img+EXIT_HOOK:img+EXIT_HOOK+4]=struct.pack('<I',jal(0,EXIT_CAVE,EXIT_HOOK))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),
            'source_sha256':hashlib.sha256(m).hexdigest(),'out_sha256':hashlib.sha256(d).hexdigest(),
            'entry_hook':hex(ENTRY_HOOK),'exit_hook':hex(EXIT_HOOK),
            'entry_cave':hex(ENTRY_CAVE),'exit_cave':hex(EXIT_CAVE),'scratch':hex(SCRATCH),
            'entry_cave_bytes':en.hex(),'exit_cave_bytes':ex.hex(),
            'no_ddma_reads':True,'scratch_only':True,'preserves_output':True}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--json',required=True)
    a=ap.parse_args(); r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
