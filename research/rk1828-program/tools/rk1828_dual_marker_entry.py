#!/usr/bin/env python3
"""Frozen entry for the dual-marker task1 execution/output diagnostic.

Verifies all freeze hashes and mask/npu declaration before delegating exactly once to
rk1828_binding_probe_runner.py (which owns serial_calib and health).
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,HERE)
import rk1828_min_container as mc
from rknn.fbs.Header import Header
from rk1828_multicore_layout import normalize_bytes

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mask_check(model, mask):
    d=Path(model).read_bytes(); lay=mc.top_layout_parse(d); h=normalize_bytes(mc.dump_header(Header.GetRootAs(d,0x50)))
    npu=int(h['hardware']['npu']); bits=bin(int(str(mask),0)).count('1')
    if npu!=bits: raise SystemExit('mask popcount %d != Header npu %d'%(bits,npu))
    return npu,bits

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--freeze',required=True); ap.add_argument('--out-root',required=True); ap.add_argument('--tag',default='dm'); ap.add_argument('--core-mask',default='0x3'); ap.add_argument('--dry-run',action='store_true'); a=ap.parse_args()
    f=json.loads(Path(a.freeze).read_text()); c=f['candidate']
    for k in ('model','weight','input'):
        p=Path(c[k]['path']); want=c[k]['sha256']
        if not p.exists() or sha(p)!=want: raise SystemExit('frozen asset mismatch '+k)
    npu,bits=mask_check(c['model']['path'],a.core_mask)
    if a.dry_run:
        print(json.dumps({'dry_run':True,'freeze':str(Path(a.freeze).resolve()),'header_npu':npu,'core_mask_bits':bits},indent=1)); return 0
    cmd=[sys.executable,str(HERE/'rk1828_binding_probe_runner.py'),
         '--rknn',c['model']['path'],'--weight',c['weight']['path'],'--input',c['input']['path'],
         '--out-root',a.out_root,'--tag',a.tag,'--core-mask',a.core_mask,
         '--marker0',str(c['marker0']),'--marker1',str(c['marker1']),
         '--probe-tag0',str(c['tag0']),'--probe-tag1',str(c['tag1']),
         '--record-words','7','--expected-shape','1,16,20,14']
    rc=subprocess.run(cmd,check=False).returncode
    return rc

if __name__=='__main__': raise SystemExit(main())
