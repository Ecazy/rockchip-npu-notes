#!/usr/bin/env python3
"""Frozen execution entry for the M1 two-output candidate.

All device calls go through rk1828_serial_calib.run_one.  The child runner is the
freeze-driven M1 runner, which verifies all asset hashes before its single device call
and writes an `ours-<tag>.json` record for the serial gate.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,HERE)
import rk1828_serial_calib as sc

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze',required=True)
    ap.add_argument('--out-root',required=True)
    ap.add_argument('--tag',default='m1')
    ap.add_argument('--core-mask',default='0x3')
    ap.add_argument('--dry-run',action='store_true')
    a=ap.parse_args()
    f=json.loads(Path(a.freeze).read_text()); c=f['candidate']
    model=c['model']['path']; weight=c['weight']['path']; inp=c['input']['path']
    if a.dry_run:
        cmd=[sys.executable,str(HERE/'rk1828_m1_dualcore_runner.py'),'--freeze',str(Path(a.freeze).resolve()),
             '--rknn',model,'--weight',weight,'--input',inp,'--out-dir',os.path.join(a.out_root,a.tag),
             '--tag',a.tag,'--core-mask',a.core_mask,'--dry-run']
        rc=subprocess.run(cmd,check=False).returncode
        print(json.dumps({'dry_run':True,'preflight_rc':rc,'freeze':str(Path(a.freeze).resolve())},indent=1))
        return rc
    outd=os.path.join(a.out_root,a.tag)
    rc,rec,fresh=sc.run_one(model,weight,inp,outd,a.tag,
                            runner=str(HERE/'rk1828_m1_dualcore_runner.py'),
                            core_mask=a.core_mask,
                            runner_args=['--freeze',str(Path(a.freeze).resolve())])
    ok=(rc==0 and fresh and sc.is_ok(rec))
    summary={'freeze':str(Path(a.freeze).resolve()),'tag':a.tag,'core_mask':a.core_mask,
             'child_exit_code':rc,'record_fresh':fresh,'record':rec,'ok':ok,
             'verdict':'PASS' if ok else 'FAIL'}
    Path(a.out_root).mkdir(parents=True,exist_ok=True)
    (Path(a.out_root)/('m1-serial-%s.json'%a.tag)).write_text(json.dumps(summary,indent=1)+'\n')
    print(json.dumps({k:summary[k] for k in ('tag','child_exit_code','record_fresh','ok','verdict')},indent=1))
    return 0 if ok else 3

if __name__=='__main__': raise SystemExit(main())
