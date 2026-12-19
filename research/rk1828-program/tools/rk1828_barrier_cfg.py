#!/usr/bin/env python3
"""Static CFG/dominator audit of the core0 barrier function (no device)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC

START=0xae90; END=0xb030

def analyze(model: str, image_floor=0, image_ceil=0):
    m=Path(model).read_bytes(); n=m.find(b'NNRV')
    if n<0: raise SystemExit('NNRV missing')
    img=n-16
    code=m[img+START:img+END+4]
    md=Cs(CS_ARCH_RISCV,CS_MODE_RISCV32|CS_MODE_RISCVC); md.detail=True
    ins=list(md.disasm(code,START))
    by={i.address:i for i in ins}
    succ={}
    for i in ins:
        a=i.address; nxt=a+i.size
        mn=i.mnemonic
        if mn=='ret':
            succ[a]=[]
        elif mn=='j' or mn=='jal':
            # capstone shows relative imm for jump/branch operands
            t=a+i.operands[-1].imm
            succ[a]=[t] if t in by else []
        elif mn.startswith('b') and len(i.operands)>=3 and i.operands[-1].type==2:
            t=a+i.operands[-1].imm
            succ[a]=([nxt] if nxt in by else [])+([t] if t in by else [])
        else:
            succ[a]=[nxt] if nxt in by else []
    # reachable
    reach=set(); stack=[START]
    while stack:
        x=stack.pop()
        if x in reach or x not in by: continue
        reach.add(x); stack += succ.get(x,[])
    # dominators over reachable nodes, iterative
    nodes=sorted(reach); dom={x:(set(nodes) if x!=START else {START}) for x in nodes}
    changed=True
    while changed:
        changed=False
        for x in nodes:
            if x==START: continue
            preds=[p for p in nodes if x in succ.get(p,[])]
            if not preds:
                new={x}
            else:
                new={x}|set.intersection(*(dom[p] for p in preds))
            if new!=dom[x]: dom[x]=new; changed=True
    target=0xaf58
    common=0xb02c
    return {'model':str(Path(model).resolve()),'start':hex(START),'end_ret':hex(END),
            'instructions':len(ins),'reachable':len(nodes),
            'af58_in_all_paths_to_ret': START in dom.get(END,set()) or target in dom.get(END,set()),
            'af58_is_dominator_of_ret': target in dom.get(END,set()),
            'af58_reachable': target in reach,
            'ret_reachable': END in reach,
            'common_return':hex(common),'common_return_reachable':common in reach,
            'af58_dominators':[hex(x) for x in sorted(dom.get(target,set()))],
            'ret_dominators':[hex(x) for x in sorted(dom.get(END,set()))],
            'successors_around':{hex(a):[hex(x) for x in succ.get(a,[])] for a in [0xae90,0xaeb0,0xaed0,0xaf54,0xaf58,0xaf70,0xafb0,0xafd0,0xb010,0xb02c,0xb030]}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--json',required=True)
    a=ap.parse_args(); r=analyze(a.model); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
