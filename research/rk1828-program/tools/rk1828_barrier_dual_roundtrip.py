#!/usr/bin/env python3
"""Minimal entry+exit JAL round-trip control for core0 barrier (no scratch/DDMA).

Entry ae90 -> cave be20 (original lui a3) -> ae94.
Exit  afb4 -> cave be40 (original sw a2,4(zero)) -> afb8.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
EXIT_HOOK=0xafb4; EXIT_CAVE=0xbe40; EXIT_RESUME=0xafb8

def jal(rd,target,pc):
    imm=(target-pc)&0x1fffff
    return (((imm>>20)&1)<<31 | ((imm>>1)&0x3ff)<<21 | ((imm>>11)&1)<<20 |
            ((imm>>12)&0xff)<<12 | ((rd&31)<<7) | 0x6f)

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    if n<0: raise SystemExit('NNRV missing')
    for a,size in [(ENTRY_CAVE,8),(EXIT_CAVE,8)]:
        if any(m[img+a:img+a+size]): raise SystemExit('cave %#x not zero'%a)
    d=bytearray(m)
    # entry cave: copy original lui a3; JAL back
    d[img+ENTRY_CAVE:img+ENTRY_CAVE+4]=m[img+ENTRY_HOOK:img+ENTRY_HOOK+4]
    d[img+ENTRY_CAVE+4:img+ENTRY_CAVE+8]=struct.pack('<I',jal(0,ENTRY_RESUME,ENTRY_CAVE+4))
    # exit cave: copy original sw a2,4(zero); JAL back
    d[img+EXIT_CAVE:img+EXIT_CAVE+4]=m[img+EXIT_HOOK:img+EXIT_HOOK+4]
    d[img+EXIT_CAVE+4:img+EXIT_CAVE+8]=struct.pack('<I',jal(0,EXIT_RESUME,EXIT_CAVE+4))
    d[img+ENTRY_HOOK:img+ENTRY_HOOK+4]=struct.pack('<I',jal(0,ENTRY_CAVE,ENTRY_HOOK))
    d[img+EXIT_HOOK:img+EXIT_HOOK+4]=struct.pack('<I',jal(0,EXIT_CAVE,EXIT_HOOK))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),
            'source_sha256':hashlib.sha256(m).hexdigest(),'out_sha256':hashlib.sha256(d).hexdigest(),
            'entry_hook':hex(ENTRY_HOOK),'entry_cave':hex(ENTRY_CAVE),
            'exit_hook':hex(EXIT_HOOK),'exit_cave':hex(EXIT_CAVE),
            'entry_cave_bytes':d[img+ENTRY_CAVE:img+ENTRY_CAVE+8].hex(),
            'exit_cave_bytes':d[img+EXIT_CAVE:img+EXIT_CAVE+8].hex(),
            'entry_hook_bytes':d[img+ENTRY_HOOK:img+ENTRY_HOOK+4].hex(),
            'exit_hook_bytes':d[img+EXIT_HOOK:img+EXIT_HOOK+4].hex(),
            'no_scratch':True,'no_ddma_reads':True,'preserves_output':True,'diagnostic_only':False}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--out',required=True); ap.add_argument('--json',required=True)
    a=ap.parse_args(); r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
