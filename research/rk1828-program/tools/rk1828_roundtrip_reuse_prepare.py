"""Offline session freeze from fresh, independently prepared fixed-E43 job freezes."""
from pathlib import Path
import argparse,json
from rk1828_pipeline import pin
from rk1828_pipeline_run import verify_pins
from rk1828_roundtrip_reuse import load_session
from rk1828_onboard import HEALTH_ORACLE


def prepare(job_freezes,worker,prediction,out_dir):
 out_dir=Path(out_dir)
 if out_dir.exists() and any(out_dir.iterdir()):raise ValueError('output directory must be absent or empty')
 if not 1<=len(job_freezes)<=64:raise ValueError('session requires 1..64 jobs')
 jobs=[];nonces=[];names=[];lines=[]
 for path in job_freezes:
  f=json.loads(Path(path).read_text());verify_pins(f);c=f['candidate']
  if c['mode']!='roundtrip' or c['core_mask']!='0x3' or f['health']['oracle']!=HEALTH_ORACLE:raise ValueError('requires fixed roundtrip jobs and frozen health oracle')
  if jobs and any(c[key]!=jobs[0]['candidate'][key] for key in ['model','weight','core_mask']):raise ValueError('all jobs must use identical model, weight and core mask')
  if jobs and f['health']!=jobs[0]['health']:raise ValueError('all jobs must use identical health contract')
  paths=[i['path'] for i in c['raw_inputs']]
  if len(paths)!=2 or any(any(ch in p for ch in '\t\r\n') for p in paths):raise ValueError('requires two tab-safe input paths')
  lines.append('\t'.join(paths));nonces.append(Path(paths[0]).read_bytes()[9032:9056]);names.append(c['job']);jobs.append(f)
 if len(set(nonces))!=len(jobs) or len(set(names))!=len(jobs):raise ValueError('all jobs require distinct attempt names and nonces')
 c=jobs[0]['candidate'];out_dir.mkdir(parents=True,exist_ok=True);manifest=out_dir/'jobs.tsv';manifest.write_text('\n'.join(lines)+'\n')
 tools=Path(__file__).resolve().parent
 frozen=dict(schema='rk1828-reuse-freeze/v1',experiment='prepared persistent-context session',candidate={key:c[key] for key in ['model','weight','input','core_mask']},worker=pin(worker),job_list=pin(manifest),jobs=[pin(p) for p in job_freezes],health=jobs[0]['health'],
  provenance=dict(preparer=pin(__file__),prediction=pin(prediction),tools=[pin(tools/name) for name in ['rknn3_roundtrip_reuse_worker.cpp','build_roundtrip_reuse_worker.sh','rk1828_roundtrip_reuse.py','rk1828_roundtrip_reuse_entry.py','rk1828_roundtrip_run.py','rk1828_serial_calib.py','rk1828_onboard.py']]),
  run=dict(no_retry=True,runs=len(jobs),init_count=1,tensor_alloc_count=4,health_checks=2*len(jobs)+2),scope='same fixed E43 public runtime context and tensor objects; per-call health and serial acceptance')
 path=out_dir/'freeze.json';path.write_text(json.dumps(frozen,indent=2)+'\n');load_session(path);return frozen


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--jobs',nargs='+',type=Path,required=True)
 for name in ['worker','prediction','out-dir']:ap.add_argument('--'+name,type=Path,required=True)
 a=ap.parse_args();f=prepare(a.jobs,a.worker,a.prediction,a.out_dir);print(json.dumps(dict(status='PREPARED_OFFLINE',jobs=len(f['jobs']),health_checks=f['run']['health_checks'],freeze=str((a.out_dir/'freeze.json').resolve()),device_calls=0)))


if __name__=='__main__':main()
