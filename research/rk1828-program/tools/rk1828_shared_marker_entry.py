#!/usr/bin/env python3
"""Frozen entry for shared-output dual marker diagnostic (vendor-like shared output)."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; sys.path.insert(0,HERE)
import rk1828_serial_calib as sc
import rk1828_binding_probe_runner as bpr
import rk1828_min_container as mc
from rknn.fbs.Header import Header
from rk1828_multicore_layout import normalize_bytes

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def mask_check(model,mask):
    d=Path(model).read_bytes(); h=normalize_bytes(mc.dump_header(Header.GetRootAs(d,0x50)))
    npu=int(h['hardware']['npu']); bits=bin(int(str(mask),0)).count('1')
    if npu!=bits: raise SystemExit('mask popcount %d != Header npu %d'%(bits,npu))
    return npu,bits

def evaluate_output0(path, c):
    d1=bpr.decode(path,c['marker0'],c['tag0'],7) if Path(path).exists() else {'record':None,'shape':None}
    d2=bpr.decode(path,c['marker1'],c['tag1'],7) if Path(path).exists() else {'record':None,'shape':None}
    want=tuple(c['expected_shape'])
    shape_ok=(tuple(d1.get('shape') or ())==want and tuple(d2.get('shape') or ())==want)
    ok=bool(d1.get('record') and d2.get('record') and d1.get('record_finite') and d2.get('record_finite') and shape_ok)
    return {'ok':ok,'shape_ok':shape_ok,'expected_shape':list(want),'shape':d1.get('shape'),'record0':d1.get('record'),'record1':d2.get('record'),'record_finite':bool(d1.get('record_finite') and d2.get('record_finite'))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',required=True); ap.add_argument('--out-root',required=True)
    ap.add_argument('--tag',default='sm'); ap.add_argument('--core-mask',default='0x3')
    ap.add_argument('--dry-run',action='store_true'); a=ap.parse_args()
    f=json.loads(Path(a.freeze).read_text()); c=f['candidate']
    for k in ('model','weight','input'):
        p=Path(c[k]['path']); want=c[k]['sha256']
        if not p.exists() or sha(p)!=want: raise SystemExit('frozen asset mismatch '+k)
    npu,bits=mask_check(c['model']['path'],a.core_mask)
    if a.dry_run:
        print(json.dumps({'dry_run':True,'freeze':str(Path(a.freeze).resolve()),'header_npu':npu,'core_mask_bits':bits,'tags':[c['tag0'],c['tag1']]},indent=1)); return 0
    outd=Path(a.out_root)/a.tag
    rc,rec,fresh=sc.run_one(c['model']['path'],c['weight']['path'],c['input']['path'],str(outd),a.tag,runner=str(HERE/'rk1828_run_ours.py'),core_mask=a.core_mask)
    out0=outd/('out-%s.npy'%a.tag)
    ev=evaluate_output0(out0,c)
    ok=(rc==0 and fresh and sc.is_ok(rec) and ev['ok'])
    out={'tag':a.tag,'rc':rc,'record':str(outd/('ours-%s.json'%a.tag)),'health_before':rec.get('health_before'),'health_after':rec.get('health_after'),'out0':str(out0),'shape_ok':ev['shape_ok'],'expected_shape':ev['expected_shape'],'shape':ev['shape'],'record0':ev['record0'],'record1':ev['record1'],'record_finite':ev['record_finite'],'verdict':'PASS' if ok else 'FAIL','scope':'shared-output dual marker; not real compute/M1'}
    Path(a.out_root).mkdir(parents=True,exist_ok=True)
    (Path(a.out_root)/('shared-marker-%s.json'%a.tag)).write_text(json.dumps(out,indent=1)+'\n')
    print(json.dumps(out,indent=1)); return 0 if ok else 1

if __name__=='__main__': raise SystemExit(main())
