#!/usr/bin/env python3
"""Per-input w8a8 gate: archived run + independent quantised-boundary reference."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
def arr_equal(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and np.array_equal(a,b)
COMPARE=os.path.join(HERE,'..','results','2026-11-24-minconv','compare_quant.py')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--record',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--onnx',required=True); ap.add_argument('--input',required=True)
    ap.add_argument('--in-scale',type=float,required=True); ap.add_argument('--in-zp',type=int,required=True)
    ap.add_argument('--out-scale',type=float,required=True); ap.add_argument('--out-zp',type=int,required=True)
    ap.add_argument('--budget',type=float,required=True); ap.add_argument('--json',required=True)
    ap.add_argument('--expected-output',default=None,help='archived C-113 output for carrier equivalence')
    ap.add_argument('--expected-checksum',default=None)
    ap.add_argument('--min-corr',type=float,default=0.999)
    a=ap.parse_args()
    rec=json.load(open(a.record)); checks={}
    checks['record_verdict_PASS']=rec.get('verdict')=='PASS'
    checks['exit_zero']=rec.get('exit_code')==0
    checks['completed']=bool(rec.get('completed'))
    checks['output_fresh']=bool(rec.get('output_fresh'))
    checks['health_before_ok']=bool((rec.get('health_before') or {}).get('ok'))
    checks['health_after_ok']=bool((rec.get('health_after') or {}).get('ok'))
    checks['checksum_expected']=(True if not a.expected_checksum else rec.get('checksum')==a.expected_checksum)
    out=np.load(a.output)
    if out.ndim==0: raise SystemExit('invalid output')
    if a.expected_output:
        checks['output_bitwise_equal_archive']=arr_equal(out,np.load(a.expected_output))
    else:
        checks['output_bitwise_equal_archive']='not requested'
    py=os.environ.get('RK1828_ONNX_PY','/tmp/onnxenv/bin/python')
    cmp_json=os.path.splitext(a.json)[0]+'-compare.json'
    cmd=[py,COMPARE,a.output,'--onnx',a.onnx,'--input',a.input,'--in-scale',repr(a.in_scale),
         '--in-zp',str(a.in_zp),'--out-scale',repr(a.out_scale),'--out-zp',str(a.out_zp),
         '--budget',repr(a.budget),'--json',cmp_json]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    checks['compare_exit_zero']=proc.returncode==0
    cmp={}
    if os.path.exists(cmp_json): cmp=json.load(open(cmp_json))
    checks['compare_shape_ok']=bool(cmp.get('shape_match'))
    checks['compare_size_ok']=bool(cmp.get('size_match',cmp.get('shape_match')))
    checks['full_output_shape_size']=bool(cmp.get('shape_match') and cmp.get('size_match',cmp.get('shape_match')))
    fr=cmp.get('float_reference') or {}; qr=cmp.get('quantised_boundary_reference') or {}
    checks['float_ref_within_budget']=bool(fr.get('within_budget'))
    checks['quant_ref_within_budget']=bool(qr.get('within_budget'))
    checks['corr_float_ok']=bool(fr.get('corr',-1)>=a.min_corr)
    checks['corr_quant_ok']=bool(qr.get('corr',-1)>=a.min_corr)
    checks['not_all_zero']=not bool(cmp.get('device_all_zero',True))
    ok=all(checks.values())
    rec_out={'record':os.path.abspath(a.record),'output':os.path.abspath(a.output),
             'expected_output':os.path.abspath(a.expected_output) if a.expected_output else None,
             'expected_checksum':a.expected_checksum,'actual_checksum':rec.get('checksum'),
             'checks':checks,'compare':cmp,'compare_stdout':proc.stdout[-3000:],
             'compare_stderr':proc.stderr[-3000:],'verdict':'PASS' if ok else 'FAIL'}
    os.makedirs(os.path.dirname(a.json) or '.',exist_ok=True)
    json.dump(rec_out,open(a.json,'w'),indent=1)
    print(json.dumps(rec_out,indent=1)[:5000])
    return 0 if ok else 1
if __name__=='__main__': raise SystemExit(main())
