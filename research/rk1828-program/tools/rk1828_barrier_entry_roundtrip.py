#!/usr/bin/env python3
"""Minimal entry-only JAL round-trip control for core0 barrier.

Patch ae90 -> cave be20; cave executes the original `lui a3,0x80000000` and JALs back
to ae94.  No scratch, DDMA reads, exit hook, or output overwrite.  The original numeric
output should remain bitwise unchanged.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop

HOOK=0xae90; CAVE=0xbe20; RESUME=0xae94

def jal(rd:int, target:int, pc:int)->int:
    imm=(target-pc)&0x1fffff
    return (((imm>>20)&1)<<31 | ((imm>>1)&0x3ff)<<21 | ((imm>>11)&1)<<20 |
            ((imm>>12)&0xff)<<12 | ((rd&31)<<7) | 0x6f)

def build(model:str,out:str):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    if n<0: raise SystemExit('NNRV missing')
    if any(m[img+CAVE:img+CAVE+16]): raise SystemExit('cave not zero')
    d=bytearray(m)
    # cave: original instruction + JAL x0 back to resume
    d[img+CAVE:img+CAVE+4]=struct.pack('<I',0x800006b7)  # lui a3,0x80000000 (rd=a3)
    d[img+CAVE+4:img+CAVE+8]=struct.pack('<I',jal(0,RESUME,CAVE+4))
    # hook: JAL x0 to cave
    d[img+HOOK:img+HOOK+4]=struct.pack('<I',jal(0,CAVE,HOOK))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),
            'source_sha256':hashlib.sha256(m).hexdigest(),'out_sha256':hashlib.sha256(d).hexdigest(),
            'hook':hex(HOOK),'cave':hex(CAVE),'resume':hex(RESUME),
            'hook_bytes':d[img+HOOK:img+HOOK+4].hex(),'cave_bytes':d[img+CAVE:img+CAVE+8].hex(),
            'diagnostic_only':False,'preserves_output':True}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--json',required=True)
    a=ap.parse_args(); r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
