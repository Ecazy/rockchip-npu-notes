#!/usr/bin/env python3
"""Barrier hooks with local scratch write/read only, no stack saves (a3/a4 scratch).

Entry cave uses a3/a4 (a3 is restored to the original lui value before return; a4 is set
by the original next instruction).  Exit cave uses a3/a4 after the barrier wait; neither is
live in the original release tail.  No DDMA reads, no output overwrite.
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

def cave(cave_addr,resume,original,tail):
    L=["    auipc a3, 0"]
    L += rb._lui_addi("a4", SCRATCH-cave_addr)
    L += ["    add a3,a3,a4", "    sw a0,0(a3)", "    sw a1,4(a3)", "    sw a2,8(a3)",
          "    lw a4,0(a3)", "    lw a4,4(a3)", "    lw a4,8(a3)", original]
    L += tail
    pc=cave_addr+4*len(L)
    L.append("    .word %#010x" % jal(0,resume,pc))
    return L

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    if n<0: raise SystemExit('NNRV missing')
    for a in (ENTRY_CAVE,EXIT_CAVE):
        if any(m[img+a:img+a+128]): raise SystemExit('cave not zero')
    en=asm_at(ENTRY_CAVE,cave(ENTRY_CAVE,ENTRY_RESUME, "    lui a3, 524288", []))
    # Reproduce ONLY the overwritten instruction; afb8/afbc execute afterwards exactly once.
    ex=asm_at(EXIT_CAVE,cave(EXIT_CAVE,EXIT_RESUME, "    sw a2,4(zero)", []))
    d=bytearray(m); d[img+ENTRY_CAVE:img+ENTRY_CAVE+len(en)]=en; d[img+EXIT_CAVE:img+EXIT_CAVE+len(ex)]=ex
    d[img+ENTRY_HOOK:img+ENTRY_HOOK+4]=struct.pack('<I',jal(0,ENTRY_CAVE,ENTRY_HOOK))
    d[img+EXIT_HOOK:img+EXIT_HOOK+4]=struct.pack('<I',jal(0,EXIT_CAVE,EXIT_HOOK))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),
            'source_sha256':hashlib.sha256(m).hexdigest(),'out_sha256':hashlib.sha256(d).hexdigest(),
            'entry_hook':hex(ENTRY_HOOK),'exit_hook':hex(EXIT_HOOK),
            'entry_cave':hex(ENTRY_CAVE),'exit_cave':hex(EXIT_CAVE),'scratch':hex(SCRATCH),
            'entry_cave_bytes':en.hex(),'exit_cave_bytes':ex.hex(),
            'no_stack_saves':True,'scratch_only':True,'no_ddma_reads':True,'preserves_output':True}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--json',required=True)
    a=ap.parse_args(); r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
