#!/usr/bin/env python3
"""M1 single-call two-output real-compute runner, frozen-freeze driven.

This is the child entry used by rk1828_serial_calib.run_one.  It refuses to start the
device path unless every asset hash in the freeze matches; it then makes exactly one
rk1828_run_ours.py call, checks fresh outputs against the frozen CPU reference budget,
and writes an `ours-<tag>.json` record that the serial gate can validate.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fresh(p,t): return Path(p).exists() and Path(p).stat().st_mtime>=t

def cmp(p, expected, budget):
    import numpy as np
    if not Path(p).exists(): return {'exists':False}
    a=np.load(p).astype('float32'); b=np.load(expected).astype('float32')
    if a.shape!=b.shape: return {'exists':True,'shape_ok':False,'shape':list(a.shape),'expected_shape':list(b.shape)}
    d=np.abs(a-b); mx=float(d.max()) if d.size else 0.0
    return {'exists':True,'shape_ok':True,'n':int(a.size),'max_abs_diff':mx,'budget':float(budget),
            'within_budget':bool(mx<=float(budget)),'finite':bool(np.isfinite(a).all()),
            'all_zero':bool(not np.any(a)),'corr':float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.size>1 else 1.0}

def check_mask_declaration(model_path, core_mask):
    """Reject before child/health/device if mask popcount != Header NpuCoreNumber."""
    import rk1828_min_container as mc
    from rknn.fbs.Header import Header
    from rk1828_multicore_layout import normalize_bytes
    data=Path(model_path).read_bytes()
    lay=mc.top_layout_parse(data)
    h=normalize_bytes(mc.dump_header(Header.GetRootAs(data,0x50)))
    npu=int(h['hardware']['npu'])
    try: bits=bin(int(str(core_mask),0)).count('1')
    except Exception as e: raise SystemExit('invalid core_mask: %r'%core_mask)
    if bits!=npu:
        raise SystemExit('core_mask popcount %d != Header NpuCoreNumber %d'%(bits,npu))
    return {'header_npu':npu,'core_mask_bits':bits}

def load_freeze(path):
    f=json.loads(Path(path).read_text())
    c=f['candidate']
    keys=['model','weight','input','expected0']
    if 'expected1' in c: keys.append('expected1')
    return f, {k:Path(c[k]['path']) for k in keys}, c

def verify(freeze_path, cli):
    f,paths,c=load_freeze(freeze_path)
    keys=['model','weight','input','expected0']
    if 'expected1' in c: keys.append('expected1')
    expected={k:c[k]['sha256'] for k in keys}
    for k,p in paths.items():
        if not p.exists():
            raise SystemExit('missing frozen asset %s: %s'%(k,p))
        got=sha(p)
        if got!=expected[k]:
            raise SystemExit('frozen asset hash mismatch %s: %s != %s'%(k,got,expected[k]))
    # If serial entry passes CLI paths, they must be identical assets, not merely existing.
    for k in ('model','weight','input'):
        q=cli.get(k)
        if q and sha(q)!=expected[k]:
            raise SystemExit('CLI %s hash mismatch'%k)
    if str(c.get('expected_shape'))!='[1, 16, 20, 14]':
        raise SystemExit('unexpected frozen shape')
    return f,paths,c

def write_fail(outd, tag, msg, health=None):
    outd.mkdir(parents=True,exist_ok=True)
    rec={'tag':tag,'verdict':'FAIL','error':msg,'health_before':health.get('health_before') if health else None,
         'health_after':health.get('health_after') if health else None}
    (outd/('ours-%s.json'%tag)).write_text(json.dumps(rec,indent=1)+'\n')
    print(json.dumps(rec,indent=1))
    return 2

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',required=True)
    ap.add_argument('--rknn'); ap.add_argument('--weight'); ap.add_argument('--input')
    ap.add_argument('--out-dir',required=True); ap.add_argument('--tag',default='m1'); ap.add_argument('--core-mask',default='0x3')
    ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args()
    f,paths,c=verify(a.freeze, {'model':a.rknn,'weight':a.weight,'input':a.input})
    mask_check=check_mask_declaration(paths['model'], a.core_mask)
    if a.dry_run:
        print(json.dumps({'dry_run':True,'freeze':str(Path(a.freeze).resolve()),'assets':{k:str(p) for k,p in paths.items()},'budget':c['budget'],'core_mask':a.core_mask,'mask_check':mask_check},indent=1)); return 0
    outd=Path(a.out_dir); root=outd.parent; wd=root/(a.tag+'-wd')
    for d in (outd,wd):
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True,exist_ok=True)
    started=time.time()
    child=[sys.executable,str(HERE/'rk1828_run_ours.py'),'--rknn',str(paths['model'].resolve()),'--weight',str(paths['weight'].resolve()),
           '--input',str(paths['input'].resolve()),'--out-dir',str(outd.resolve()),'--tag',a.tag,'--core-mask',a.core_mask]
    rc=subprocess.run(child,cwd=wd,check=False).returncode
    child_rec_path=outd/('ours-%s.json'%a.tag)
    child_rec=json.loads(child_rec_path.read_text()) if child_rec_path.exists() else {}
    health={'health_before':child_rec.get('health_before'),'health_after':child_rec.get('health_after')}
    out0=outd/('out-%s.npy'%a.tag); out1_src=wd/'rt_output1.npy'; out1=outd/('out-%s-1.npy'%a.tag)
    single=bool(f.get('single_output', c.get('single_output',False)))
    got0=fresh(out0,started); got1=(not single) and fresh(out1_src,started)
    if got1: shutil.copyfile(out1_src,out1)
    c0=cmp(out0,paths['expected0'],c['budget']) if got0 else {'exists':False}
    c1=cmp(out1,paths['expected1'],c['budget']) if (got1 and 'expected1' in paths) else {'exists':False,'not_required':single}
    distinct={}
    distinct_ok=True
    if (not single) and got0 and got1:
        import numpy as np
        arr0=np.load(out0).astype('float32'); arr1=np.load(out1).astype('float32')
        er0=np.load(paths['expected0']).astype('float32'); er1=np.load(paths['expected1']).astype('float32')
        if arr0.shape==arr1.shape==er0.shape==er1.shape:
            d01=float(np.abs(arr0-arr1).max()); d10=float(np.abs(arr1-er0).max()); d01e1=float(np.abs(arr0-er1).max())
            distinct={'shape_ok':True,'out0_out1_max_abs':d01,'out1_to_expected0_max_abs':d10,
                      'out0_to_expected1_max_abs':d01e1,'budget':float(c['budget']),
                      'out1_closer_to_expected1':bool(d10>float(c['budget'])),
                      'out0_closer_to_expected0':bool(d01e1>float(c['budget'])),
                      'outputs_distinct':bool(d01>float(c['budget']))}
            distinct_ok=all(distinct[k] for k in ('out1_closer_to_expected1','out0_closer_to_expected0','outputs_distinct'))
        else:
            distinct={'shape_ok':False}; distinct_ok=False
    require_distinct=bool(f.get('require_distinct_outputs', c.get('require_distinct_outputs',False)))
    if not require_distinct:
        distinct_ok=True
    core_ok=(got0 and c0.get('shape_ok') and c0.get('finite') and c0.get('within_budget'))
    if not single:
        core_ok=core_ok and got1 and c1.get('shape_ok') and c1.get('finite') and c1.get('within_budget')
    ok=(rc==0 and child_rec.get('verdict')=='PASS'
        and child_rec.get('health_before',{}).get('ok') and child_rec.get('health_after',{}).get('ok')
        and core_ok and distinct_ok)
    rec={'tag':a.tag,'rc':rc,'record':str(child_rec_path),'health_before':child_rec.get('health_before'),
         'health_after':child_rec.get('health_after'),'record_checksum':child_rec.get('checksum'),
         'out0':str(out0),'out1':str(out1) if not single else None,'out0_fresh':got0,'out1_fresh':got1,
         'single_output':single,'compare0':c0,'compare1':c1,'distinct':distinct,'require_distinct_outputs':require_distinct,'budget':c['budget'],'verdict':'PASS' if ok else 'FAIL',
         'scope':'M1 two-output real-compute gate; not completion/concurrency proof'}
    (outd/('ours-%s.json'%a.tag)).write_text(json.dumps(rec,indent=1)+'\n')
    (outd/('m1-%s.json'%a.tag)).write_text(json.dumps(rec,indent=1)+'\n')
    print(json.dumps(rec,indent=1)); return 0 if ok else 1

if __name__=='__main__': raise SystemExit(main())
