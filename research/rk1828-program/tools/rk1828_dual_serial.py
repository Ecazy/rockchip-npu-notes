#!/usr/bin/env python3
"""Sequential two-task / two-core host driver using the established serial gate.

This is deliberately NOT concurrent: each task is run by rk1828_run_ours (pre/post health),
then checked before the next task.  It provides independent-task ordering evidence on two
core masks; it is not an autonomous two-Task container or a concurrency proof.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import rk1828_serial_calib as sc

def resolve(p):
    q=Path(p); return q if q.is_absolute() else ROOT/q
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest(p):
    d=json.loads(Path(p).read_text());
    if len(d.get('tasks',[]))!=2: raise SystemExit('need exactly two tasks')
    return d
def accept_task(t, rc, rec, fresh, out, comp):
    return bool(rc==0 and fresh and sc.is_ok(rec) and out.exists()
                and comp.get('shape_ok') and comp.get('bitwise_equal')
                and rec.get('checksum')==t.get('expected_checksum'))

def compare(out,exp):
    import numpy as np
    a=np.load(out).astype(np.float32); b=np.load(exp).astype(np.float32)
    if a.shape!=b.shape: return {'shape_ok':False,'shape':list(a.shape),'expected_shape':list(b.shape)}
    return {'shape_ok':True,'n':int(a.size),'bitwise_equal':bool(np.array_equal(a,b)),
            'max_abs_diff':float(np.max(np.abs(a-b))) }
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--run-root',required=True); ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args(); m=manifest(a.manifest); root=Path(a.run_root); root.mkdir(parents=True,exist_ok=True)
    cmds=[]
    for t in m['tasks']:
        for k in ('model','weight','input','expected'):
            p=resolve(t[k])
            if not p.exists(): raise SystemExit('missing %s: %s'%(k,p))
            if t.get(k+'_sha256') and sha(p)!=t[k+'_sha256']: raise SystemExit('hash mismatch %s: %s'%(k,p))
        cmds.append({'name':t['name'],'core_mask':t['core_mask'],'model':str(resolve(t['model'])),'weight':str(resolve(t['weight'])),'input':str(resolve(t['input']))})
    if a.dry_run: print(json.dumps({'dry_run':True,'tasks':cmds,'sequential':True},indent=1)); return 0
    summary={'manifest':str(Path(a.manifest).resolve()),'manifest_sha256':sha(a.manifest),'tasks':[],'stopped_at':None}
    ok_all=True
    for t,c in zip(m['tasks'],cmds):
        out_dir=str(root/t['name']); rc,rec,fresh=sc.run_one(c['model'],c['weight'],c['input'],out_dir,t['name'],core_mask=t['core_mask'])
        ok=(rc==0 and fresh and sc.is_ok(rec))
        out=Path(out_dir)/('out-%s.npy'%t['name']); comp={}
        if ok and out.exists():
            try: comp=compare(out,resolve(t['expected']))
            except Exception as e: comp={'shape_ok':False,'error':str(e)}
        else:
            comp={'shape_ok':False}
        ok=accept_task(t,rc,rec,fresh,out,comp)
        summary['tasks'].append({'name':t['name'],'core_mask':t['core_mask'],'runner_exit':rc,'record_fresh':fresh,
            'record_ok':sc.is_ok(rec),'checksum':rec.get('checksum'),'expected_checksum':t.get('expected_checksum'),
            'output':str(out),'compare':comp,'ok':ok})
        if not ok:
            ok_all=False; summary['stopped_at']=t['name']; break
    summary['verdict']='PASS' if ok_all else 'FAIL'
    (root/'dual-serial.json').write_text(json.dumps(summary,indent=1)+'\n'); print(json.dumps(summary,indent=1)); return 0 if ok_all else 1
if __name__=='__main__': raise SystemExit(main())
