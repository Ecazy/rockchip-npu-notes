#!/usr/bin/env python3
"""Host-level two-task/two-core independent runner scaffold.

Each task runs in its own working directory with rknn3_model_test and a distinct core mask.
The script owns one pre/post vendor health gate; --dry-run performs no device access.
This is a host orchestration diagnostic, not evidence of a self-generated two-Task container.
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_onboard as ob

ROOT=Path(__file__).resolve().parents[3]

def resolve(p):
    q=Path(p)
    return q if q.is_absolute() else ROOT/q

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_manifest(p):
    d=json.loads(Path(p).read_text()); tasks=d.get('tasks');
    if not isinstance(tasks,list) or len(tasks)!=2: raise SystemExit('manifest needs exactly two tasks')
    return d

def dry_commands(m,run_root):
    root=Path(run_root); out=[]
    for i,t in enumerate(m['tasks']):
        wd=root/t['name']; wd.mkdir(parents=True,exist_ok=True)
        cmd=['rknn3_model_test',str(resolve(t['model'])),str(resolve(t['weight'])),t['core_mask'],
             str(resolve(t['input'])),'', '0','1','0','path','none','1']
        out.append({'name':t['name'],'cwd':str(wd),'core_mask':t['core_mask'],'command':cmd})
    return out

def compare_npy(out,exp):
    import numpy as np
    a=np.load(out).astype(np.float32); b=np.load(exp).astype(np.float32)
    if a.shape!=b.shape: return {'shape_ok':False,'shape':list(a.shape),'expected_shape':list(b.shape)}
    d=np.abs(a-b); corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1]) if a.size>1 else 1.0
    return {'shape_ok':True,'size_ok':a.size==b.size,'n':int(a.size),'max_abs_diff':float(d.max()),
            'mean_abs_diff':float(d.mean()),'corr':corr,'bitwise_equal':bool(np.array_equal(a,b))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',required=True); ap.add_argument('--run-root',required=True)
    ap.add_argument('--dry-run',action='store_true'); ap.add_argument('--timeout',type=float,default=60)
    a=ap.parse_args(); m=load_manifest(a.manifest); root=Path(a.run_root); root.mkdir(parents=True,exist_ok=True)
    cmds=dry_commands(m,root)
    if a.dry_run: print(json.dumps({'dry_run':True,'tasks':cmds},indent=1)); return 0
    # preflight before any device access
    for t in m['tasks']:
        for k in ('model','weight','input','expected'):
            path=resolve(t[k])
            if not path.exists(): raise SystemExit('missing %s for %s: %s'%(k,t['name'],t[k]))
            want=t.get(k+'_sha256')
            if want and sha(path)!=want:
                raise SystemExit('hash mismatch %s for %s: %s'%(k,t['name'],t[k]))
    lock_path=ROOT/'.rk1828-device.lock'
    with open(lock_path,'w') as lockf:
        fcntl.flock(lockf,fcntl.LOCK_EX)
        pre=ob.health_check(str(root),'before-dual')
        rec={'manifest':str(Path(a.manifest).resolve()),'manifest_sha256':sha(a.manifest),'health_before':pre,'tasks':[],'procs_started':0}
        if not pre.get('ok'):
            rec['verdict']='FAIL'; rec['error']='health_before_failed_no_tasks_started'
            json.dump(rec,open(root/'dual-record.json','w'),indent=1); print(json.dumps(rec,indent=1)); return 2
        procs=[]
        try:
            for t,c in zip(m['tasks'],cmds):
                log=Path(c['cwd'])/'task.log'; fh=open(log,'wb')
                p=subprocess.Popen(c['command'],cwd=c['cwd'],stdout=fh,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                procs.append((t,c,p,fh,log)); rec['procs_started']+=1
            for t,c,p,fh,log in procs:
                try: rc=p.wait(timeout=a.timeout)
                except subprocess.TimeoutExpired:
                    p.kill(); rc=p.wait(); rec.setdefault('timeouts',[]).append(t['name'])
                fh.close(); txt=log.read_text(errors='replace'); cs=ob.ORACLE_RE.findall(txt)
                fresh=Path(c['cwd'])/'rt_output0.npy'; out=Path(c['cwd'])/'out.npy'
                got=fresh.exists() and fresh.stat().st_mtime>=log.stat().st_mtime-1
                if got: shutil.copyfile(fresh,out)
                comp=compare_npy(out,resolve(t['expected'])) if got else {'shape_ok':False}
                rec['tasks'].append({'name':t['name'],'core_mask':t['core_mask'],'exit_code':rc,'log':str(log),
                    'checksum':cs[0] if cs else None,'expected_checksum':t.get('expected_checksum'),
                    'completed':'All 1 loops completed successfully' in txt,
                    'output_fresh':got,'output':str(out) if got else None,'compare':comp})
        except Exception as exc:
            rec['error']='exception: %s'%exc
            for t,c,p,fh,log in procs:
                if p.poll() is None:
                    p.kill(); p.wait()
                try: fh.close()
                except Exception: pass
        finally:
            # Ensure no child can overlap the post-health gate.
            for t,c,p,fh,log in procs:
                if p.poll() is None:
                    p.kill(); p.wait()
                if not fh.closed:
                    try: fh.close()
                    except Exception: pass
            rec['health_after']=ob.health_check(str(root),'after-dual')
        ok=bool(rec['health_before'].get('ok') and rec['health_after'].get('ok') and len(rec['tasks'])==2)
        for t in rec['tasks']:
            ok = ok and t['exit_code']==0 and t['completed'] and t['output_fresh']
            ok = ok and t['compare'].get('shape_ok') and t['compare'].get('bitwise_equal')
            ok = ok and t['checksum']==t.get('expected_checksum')
        rec['verdict']='PASS' if ok else 'FAIL'
        json.dump(rec,open(root/'dual-record.json','w'),indent=1); print(json.dumps(rec,indent=1)); return 0 if ok else 1
if __name__=='__main__': raise SystemExit(main())
