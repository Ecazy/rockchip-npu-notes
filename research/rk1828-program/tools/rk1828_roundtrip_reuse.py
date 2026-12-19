"""Frozen persistent-context roundtrip jobs, with per-call health and serial acceptance.

The RV32/model are unchanged. A paused native worker owns one context and the
same input/output buffers until all jobs pass or a known-completed job fails.
"""
from pathlib import Path
import argparse,hashlib,json,queue,subprocess,sys,threading,time
import rk1828_onboard as onboard
import rk1828_serial_calib as serial
from rk1828_pipeline_run import verify_pins
from rk1828_roundtrip_run import evaluate

PREFIX='RK1828_REUSE_EVENT '
IDENTITY_KEYS=('pid','context','init_count','model_load_count','tensor_alloc_count','bindings')


def identity(event):return {key:event[key] for key in IDENTITY_KEYS}


class NativeWorker:
 def __init__(self,command,log_path):
  self.events=queue.Queue();self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  def reader():
   try:
    with Path(log_path).open('w') as log:
     for line in self.process.stdout:
      log.write(line);log.flush()
      if line.startswith(PREFIX):self.events.put(json.loads(line[len(PREFIX):]))
   except Exception as error:self.events.put(dict(reader_error=str(error)))
   finally:self.events.put(None)
  self.thread=threading.Thread(target=reader,daemon=True);self.thread.start()
 def read(self,kind,timeout=60):
  try:event=self.events.get(timeout=timeout)
  except queue.Empty:raise TimeoutError('worker event timed out: '+kind)
  if not event or event.get('event')!=kind:raise RuntimeError('unexpected worker event: '+str(event))
  return event
 def send(self,command):self.process.stdin.write(command+'\n');self.process.stdin.flush()
 def run(self,index):self.send('RUN '+str(index));return self.read('DONE')
 def finish(self):
  self.send('CLOSE');event=self.read('CLOSED');assert self.process.wait(timeout=10)==0;self.thread.join(timeout=1);return event
 def abandon(self):
  # EOF tells the worker to exit without explicit device cleanup, if/when idle.
  self.process.stdin.close()


def execute_session(f,out_dir,tag,health,spawn=NativeWorker,evaluate_job=evaluate):
 out_dir=Path(out_dir);jobs=[json.loads(Path(x['path']).read_text()) for x in f['jobs']]
 # health() raises SystemExit(86) on actual failure: no catch/finally may issue cleanup,
 # inspect outputs, write a summary or permit a later job in that case.
 before_load=health('before-load-'+tag)
 command=[f['worker']['path'],'--model',f['candidate']['model']['path'],'--weight',f['candidate']['weight']['path'],'--core-mask','0x3','--job-list',f['job_list']['path'],'--out-dir',str(out_dir/'native')]
 worker=spawn(command,out_dir/'worker.log');rows=[];ready=None;closed=None;last_health=before_load;failure=None
 try:ready=worker.read('READY')
 except Exception as error:
  last_health=health('after-worker-start-failure-'+tag);worker.abandon();failure=str(error)
 if ready is not None:
  stable=None
  try:
   stable=identity(ready)
   valid=ready['jobs']==len(jobs) and stable['init_count']==1 and stable['model_load_count']==1 and stable['tensor_alloc_count']==4 and len(stable['bindings'])==4 and stable['pid']>0 and stable['context']>0
  except Exception:valid=False
  if not valid:
   last_health=health('after-invalid-ready-'+tag);worker.abandon();failure='invalid READY identity/count'
  else:
   for index,job in enumerate(jobs):
    job_tag=job['candidate']['job'];before=health('before-'+job_tag);started=time.time();event=None;request_error=None
    try:event=worker.run(index)
    except Exception as error:request_error=str(error)
    after=health('after-'+job_tag);last_health=after
    result=dict(gate_pass=False);folder=out_dir/'native'/str(index)
    if event is not None:
     try:
      assert event['job_index']==index and event['run_call_count']==index+1 and identity(event)==stable
      assert (folder/'native.json').stat().st_mtime>=started-1
      result=evaluate_job(job,folder)
      meta=result['native'];binding_ok=identity(meta)==stable and meta['job_index']==index and meta['run_call_count']==index+1
      result['persistent_identity_exact']=binding_ok;result['gate_pass']=bool(result['gate_pass'] and binding_ok)
     except Exception as error:request_error=str(error);result=dict(gate_pass=False)
    record=dict(schema='rk1828-reuse-job/v1',tag=job_tag,index=index,verdict='PASS' if result['gate_pass'] else 'FAIL',health_before=before,health_after=after,result=result,worker_event=event,error=request_error,
     freeze=f['jobs'][index]['path'],freeze_sha256=f['jobs'][index]['sha256'])
    (out_dir/f'job-{index}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');rows.append(record)
    if not serial.is_ok(record):
     failure='job failed: '+job_tag
     if event is None:worker.abandon()
     break
   # CLOSE only follows a received DONE and successful real health (even when
   # application acceptance failed). A health exception bypasses this entire block.
   if rows and rows[-1]['worker_event'] is not None:
    try:closed=worker.finish()
    except Exception as error:failure='close failed: '+str(error);worker.abandon()
    last_health=health('after-close-'+tag)
    if closed is not None and closed['run_call_count']!=len(rows):failure='closed run count mismatch'
 passed=failure is None and len(rows)==len(jobs) and closed is not None and all(serial.is_ok(row) for row in rows)
 return dict(schema='rk1828-reuse-session/v1',tag=tag,verdict='PASS' if passed else 'FAIL',health_before=before_load,health_after=last_health,ready=ready,closed=closed,jobs=rows,error=failure,
  same_context_and_buffers=bool(passed),scope='same runtime context/tensor buffers for fixed E43 jobs; software failures distinct from per-job inference success')


def load_session(path):
 f=json.loads(Path(path).read_text());verify_pins(f)
 assert f['health']['oracle']==onboard.HEALTH_ORACLE and f['candidate']['core_mask']=='0x3'
 jobs=[json.loads(Path(x['path']).read_text()) for x in f['jobs']]
 assert 1<=len(jobs)<=64
 nonces=[];lines=[]
 for job in jobs:
  verify_pins(job);c=job['candidate']
  assert c['model']==f['candidate']['model'] and c['weight']==f['candidate']['weight'] and c['core_mask']=='0x3' and c['mode']=='roundtrip'
  paths=[x['path'] for x in c['raw_inputs']]
  assert all(not any(ch in path for ch in '\t\r\n') for path in paths)
  lines.append('\t'.join(paths));nonces.append(Path(paths[0]).read_bytes()[9032:9056])
 assert len(set(nonces))==len(jobs)
 assert Path(f['job_list']['path']).read_text()=='\n'.join(lines)+'\n'
 return f


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--freeze',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--tag',required=True);ap.add_argument('--dry-run',action='store_true')
 for key in ['--rknn','--weight','--input','--core-mask']:ap.add_argument(key)
 a=ap.parse_args();f=load_session(a.freeze)
 command=[f['worker']['path'],'--model',f['candidate']['model']['path'],'--weight',f['candidate']['weight']['path'],'--core-mask','0x3','--job-list',f['job_list']['path'],'--out-dir',str(a.out_dir/'native')]
 if a.dry_run:return subprocess.run(command+['--dry-run'],check=False).returncode
 if a.out_dir.exists() and any(a.out_dir.iterdir()):raise ValueError('refuse to reuse session outputs')
 a.out_dir.mkdir(parents=True,exist_ok=True)
 def health(tag):
  h=f['health']
  try:return onboard.health_check(str(a.out_dir),tag,model=h['model']['path'],weight=h['weight']['path'],input_path=h['input']['path'],executable=h['executable']['path'],oracle=h['oracle'])
  except SystemExit as error:print('DEVICE_HEALTH_LOST_STOP: '+str(error),flush=True);raise SystemExit(86)
 r=execute_session(f,a.out_dir,a.tag,health);r.update(freeze=str(a.freeze.resolve()),freeze_sha256=hashlib.sha256(a.freeze.read_bytes()).hexdigest())
 (a.out_dir/f'ours-{a.tag}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(verdict=r['verdict'],jobs=len(r['jobs']),error=r['error']),indent=2))
 return 0 if serial.is_ok(r) else 3


if __name__=='__main__':raise SystemExit(main())
