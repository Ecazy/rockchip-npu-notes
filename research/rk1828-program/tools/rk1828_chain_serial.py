#!/usr/bin/env python3
"""Host-level data-dependent task chain A(g1)->slice->B(g2), sequential serial gate.

A output supplies B input (first 8 NCHW channels); B is scored against a frozen
numpy-ONNX reference. This is host orchestration, not device-side dependency scheduling.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE)); import rk1828_serial_calib as sc
def resolve(p): q=Path(p); return q if q.is_absolute() else ROOT/q
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bitwise(a,b):
 import numpy as np
 x=np.load(a); y=np.load(b); return {'shape_ok':x.shape==y.shape,'n':int(x.size),'bitwise_equal':bool(np.array_equal(x,y)) if x.shape==y.shape else False}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--a-model',required=True); ap.add_argument('--a-weight',required=True); ap.add_argument('--a-input',required=True); ap.add_argument('--a-expected',required=True); ap.add_argument('--a-checksum',required=True)
 ap.add_argument('--b-model',required=True); ap.add_argument('--b-weight',required=True); ap.add_argument('--b-reference',required=True); ap.add_argument('--b-reference-sha256',required=True); ap.add_argument('--b-expected-input',required=True); ap.add_argument('--b-budget',type=float,required=True); ap.add_argument('--freeze',required=True)
 ap.add_argument('--out-root',required=True); ap.add_argument('--tag',default='chain')
 a=ap.parse_args(); root=Path(a.out_root); root.mkdir(parents=True,exist_ok=True)
 # mandatory asset preflight before any device call
 fz=json.loads(Path(a.freeze).read_text());
 for rel,want in fz.get('assets',{}).items():
  p=resolve(rel)
  if not p.exists() or sha(p)!=want: raise SystemExit('frozen asset mismatch: %s'%rel)
 if sha(resolve(a.b_reference))!=a.b_reference_sha256: raise SystemExit('b-reference hash mismatch')
 # A
 ra_dir=str(root/('a-'+a.tag)); rcA,recA,freshA=sc.run_one(str(resolve(a.a_model)),str(resolve(a.a_weight)),str(resolve(a.a_input)),ra_dir,'a',core_mask='0x1')
 outA=Path(ra_dir)/('out-a.npy'); cmpA=bitwise(outA,resolve(a.a_expected)) if outA.exists() else {'shape_ok':False}
 okA=bool(rcA==0 and freshA and sc.is_ok(recA) and cmpA.get('shape_ok') and cmpA.get('bitwise_equal') and recA.get('checksum')==a.a_checksum)
 if not okA:
  json.dump({'a':{'rc':rcA,'record_ok':sc.is_ok(recA),'compare':cmpA,'checksum':recA.get('checksum')},'verdict':'FAIL','stopped':'A'},open(root/'chain.json','w'),indent=1); return 1
 # derive B input from A output; verify against frozen input
 import numpy as np
 b_in=root/('b-input.npy'); arr=np.load(outA); np.save(b_in,arr[:,:8,:,:].astype(np.float32))
 in_ok=sha(b_in)==sha(resolve(a.b_expected_input))
 if not in_ok:
  json.dump({'a':{'rc':rcA,'record_ok':sc.is_ok(recA),'checksum':recA.get('checksum'),'compare':cmpA},'b_input':str(b_in),'b_input_matches_frozen':False,'verdict':'FAIL','stopped':'B_INPUT'},open(root/'chain.json','w'),indent=1); return 1
 # B
 rb_dir=str(root/('b-'+a.tag)); rcB,recB,freshB=sc.run_one(str(resolve(a.b_model)),str(resolve(a.b_weight)),str(b_in),rb_dir,'b',core_mask='0x2')
 outB=Path(rb_dir)/('out-b.npy'); score_path=root/'b-score.json'
 score_ok=False; score={}
 if rcB==0 and freshB and sc.is_ok(recB) and outB.exists():
  import numpy as np
  ref=np.load(resolve(a.b_reference)).astype(np.float64); dev=np.load(outB).astype(np.float64)
  if dev.shape==ref.shape:
   diff=np.abs(dev-ref); mx=float(diff.max())
   score={'n':int(ref.size),'shape_match':True,'max_abs_diff':mx,'budget':a.b_budget,'ratio':mx/a.b_budget,'verdict':'PASS within budget' if mx<=a.b_budget else 'FAIL over budget'}
  else: score={'shape_match':False,'verdict':'FAIL shape mismatch'}
  score_path.write_text(json.dumps(score,indent=1)+'\n'); score_ok=bool(score.get('shape_match') and score.get('verdict','').startswith('PASS'))
 ok=bool(in_ok and score_ok)
 out={'a':{'rc':rcA,'record_ok':sc.is_ok(recA),'checksum':recA.get('checksum'),'compare':cmpA},'b_input':str(b_in),'b_input_matches_frozen':in_ok,
      'b':{'rc':rcB,'record_ok':sc.is_ok(recB),'checksum':recB.get('checksum'),'score':score,'score_path':str(score_path)},'verdict':'PASS' if ok else 'FAIL'}
 json.dump(out,open(root/'chain.json','w'),indent=1); print(json.dumps(out,indent=1)); return 0 if ok else 1
if __name__=='__main__': raise SystemExit(main())
