#!/usr/bin/env python3
"""Run the self-generated isolated-output two-Task container through the single-call health gate.

It delegates the device call to rk1828_run_ours.py (which owns pre/post health gates), then
collects rt_output0.npy and rt_output1.npy from the task working directory.  This is an
experimental structural container test, not proof of per-core concurrency/completion.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fresh(p, started):
    return Path(p).exists() and Path(p).stat().st_mtime >= started
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--rknn',required=True); ap.add_argument('--weight',required=True); ap.add_argument('--input',required=True)
 ap.add_argument('--out-root',required=True); ap.add_argument('--tag',default='t0'); ap.add_argument('--core-mask',default='0x3')
 ap.add_argument('--expected0',required=True); ap.add_argument('--expected1',required=True)
 ap.add_argument('--expected-checksum0',required=True); ap.add_argument('--expected-checksum1',required=True)
 a=ap.parse_args(); root=Path(a.out_root); wd=root/a.tag; outd=root/(a.tag+'-out')
 for d in (wd,outd):
  if d.exists(): shutil.rmtree(d)
  d.mkdir(parents=True,exist_ok=True)
 started=time.time()
 cmd=[sys.executable,str(HERE/'rk1828_run_ours.py'),'--rknn',str(Path(a.rknn).resolve()),'--weight',str(Path(a.weight).resolve()),
      '--input',str(Path(a.input).resolve()),'--out-dir',str(outd.resolve()),'--tag',a.tag,'--core-mask',a.core_mask]
 rc=subprocess.run(cmd,cwd=wd,check=False).returncode
 rec_path=outd/('ours-%s.json'%a.tag); rec=json.loads(rec_path.read_text()) if fresh(rec_path,started) else {}
 out0=outd/('out-%s.npy'%a.tag); out1=wd/'rt_output1.npy'
 got0=fresh(out0,started); got1=fresh(out1,started)
 out1_copy=outd/('out-%s-1.npy'%a.tag)
 if got1: shutil.copyfile(out1,out1_copy)
 else:
  if out1_copy.exists(): out1_copy.unlink()
 def cmp(p,e):
  import numpy as np
  if not Path(p).exists(): return {'exists':False}
  x=np.load(p).astype('float32'); y=np.load(e).astype('float32')
  if x.shape!=y.shape: return {'exists':True,'shape_ok':False,'shape':list(x.shape),'expected_shape':list(y.shape)}
  return {'exists':True,'shape_ok':True,'n':int(x.size),'bitwise_equal':bool(np.array_equal(x,y)),'max_abs_diff':float(np.abs(x-y).max())}
 c0=cmp(out0,a.expected0) if got0 else {'exists':False}
 c1=cmp(out1_copy,a.expected1) if got1 else {'exists':False}
 # parse all output checksums from the log
 log=Path(rec.get('log','')) if rec else None; txt=log.read_text(errors='replace') if log and log.exists() else ''
 import re
 css=re.findall(r'output\[(\d+)\] baseline checksum: (0x[0-9a-f]+)',txt)
 out={'tag':a.tag,'rc':rc,'record':str(rec_path),'health_before':rec.get('health_before'),'health_after':rec.get('health_after'),
      'record_checksum':rec.get('checksum'),'log_checksums':css,'output0':str(out0),'output1':str(out1_copy),'output0_fresh':got0,'output1_fresh':got1,'record_fresh':bool(rec),
      'compare0':c0,'compare1':c1,'expected_checksum0':a.expected_checksum0,'expected_checksum1':a.expected_checksum1}
 ok=(rc==0 and bool(rec) and rec.get('verdict')=='PASS' and rec.get('health_before',{}).get('ok') and rec.get('health_after',{}).get('ok')
     and got0 and got1 and c0.get('shape_ok') and c0.get('bitwise_equal') and c1.get('shape_ok') and c1.get('bitwise_equal')
     and rec.get('checksum')==a.expected_checksum0
     and any(idx=='1' and cs==a.expected_checksum1 for idx,cs in css))
 out['verdict']='PASS' if ok else 'FAIL'; json.dump(out,open(root/(a.tag+'-two-task.json'),'w'),indent=1); print(json.dumps(out,indent=1)); return 0 if ok else 1
if __name__=='__main__': raise SystemExit(main())
