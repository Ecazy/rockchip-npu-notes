#!/usr/bin/env python3
"""Static audit of explicit zero-base loads/stores in each core command segment.

This does NOT decide whether the runtime relocates address 0.  It inventories every
`(zero)` memory operand, its PC/local address, mnemonic and offset so that load-time
relocation/self-modification hypotheses can be checked against actual bytes.
"""
from __future__ import annotations
import argparse, json, re, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_command_scan as base
from rk1828_multicore_layout import normalize_bytes
from rk1828_trace_sub import parse_header

LINE = re.compile(r"^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$")
MEMZERO = re.compile(r"(-?(?:0x[0-9a-f]+|\d+))?\(zero\)")


def segments(blob: bytes):
    pos=[]; p=0
    while True:
        p=blob.find(b"NNRV",p)
        if p<0: break
        pos.append(p); p+=1
    return [(pos[i]-16, pos[i+1] if i+1<len(pos) else len(blob)) for i in range(len(pos))], pos


def audit(model: str):
    m=Path(model).read_bytes(); segs,pos=segments(m); out=[]
    for i,(start,end) in enumerate(segs):
        local=m[start:end]+bytearray(0x60000)
        text=base.disassemble_llvm(local[0xa100:min(len(local),0x60000)],0xa100,tempfile.mkdtemp())
        insns,unk=base.parse_llvm(text)
        hits=[]
        for ins in insns:
            mm=MEMZERO.search(ins.get("ops") or "")
            if not mm: continue
            hits.append({"pc":hex(ins["pc"]), "mnemonic":ins["mnemonic"],
                         "ops":ins.get("ops"), "offset":mm.group(1) or "0",
                         "bytes":ins.get("bytes")})
        out.append({"core":i,"segment_nnrv_file_offset":pos[i],
                    "segment_size":end-pos[i],"undecodable":unk,
                    "zero_base_accesses":hits,
                    "counts":{k:sum(1 for h in hits if h["mnemonic"]==k)
                              for k in sorted({h["mnemonic"] for h in hits})}})
    return {"model":str(Path(model).resolve()),"segments":out}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--model",required=True); ap.add_argument("--json",required=True)
    a=ap.parse_args(); r=audit(a.model); Path(a.json).write_text(json.dumps(r,indent=1)+"\n")
    print(json.dumps({"segments":[{"core":s["core"],"counts":s["counts"],
                                   "zero_base_accesses":s["zero_base_accesses"]}
                                  for s in r["segments"]]},indent=1)); return 0

if __name__=="__main__": raise SystemExit(main())
