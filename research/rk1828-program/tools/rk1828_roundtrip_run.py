"""Run a frozen fixed-E43 distributed pipeline; distinguish transport and application state."""
from pathlib import Path
import argparse,hashlib,json,struct,sys,time,subprocess
import numpy as np
import rk1828_onboard as onboard
import rk1828_b1_scmtc_runner as common
from rk1828_pipeline_run import verify_pins
from rk1828_roundtrip import TAG,LOGICAL,CAPACITY,DIAGNOSTIC


def validate_actor(candidate,role,input_after,output):
 c=candidate;control=c['mode']=='client_control'
 flags=c['flags'];z=not flags[0];y=z and not flags[1] and not c['bad_ready'];final=y and not c.get('final_flag',0) and not c.get('bad_ack',False)
 logical=8960 if control else LOGICAL[role];capacity=9216 if control else CAPACITY[role];diagnostic=128 if control else DIAGNOSTIC
 if len(output)!=capacity or len(input_after)!=9216:raise ValueError('unexpected native buffer sizes')
 ctx=list(struct.unpack_from('<32I' if control else '<48I',output,logical))
 if control:
  state_ok=ctx[:10]==[0x58435631,role,4,1,1,1,4,3,role,3] and ctx[26]==1 and ctx[29]==8960 and ctx[30:32]==[0,1]
  phases=[(role,0,True)];expected_echo=Path(c['expected_echo'][role]['path']).read_bytes();final_echo_ok=True
 else:
  ready=(1 if z else 2) if role==0 else (3 if c['bad_ready'] else 1 if z else 2)
  ack=(3 if c['bad_ack'] and y else 1 if y else 2) if role==0 else (1 if y else 2)
  jobs=(7 if final else 5 if z else 3) if role==0 else (6 if y else 3)
  error=7 if (role==0 and c['bad_ack'] and y or role==1 and c['bad_ready']) else 0
  done=(5 if final else 1 if z else 0) if role==0 else (2 if y else 0)
  count=(2 if final else 1 if z else 0) if role==0 else int(y)
  state_ok=ctx[:10]==[TAG,role,4 if final else 2,int(z if role==0 else y),ready,ack,jobs,4,role,3] and ctx[26]==1 and ctx[29:34]==[logical,error,2,int(final) if role==0 else 0,1 if final else 2] and ctx[35]==done and ctx[44]==count and ctx[47]==0
  phases=[(0,0,z),(2,8960,final)] if role==0 else [(1,0,y)]
  expected_echo=Path(c['expected_echo'][role]['path']).read_bytes()
  final_echo_ok=struct.pack('<8I',*ctx[36:44])==Path(c['expected_final']['path']).read_bytes()
 input_ok=input_after==Path(c['raw_inputs'][role]['path']).read_bytes()
 padding=output[logical+diagnostic:];canary=padding==b'\x00\x7e'*(len(padding)//2)
 pointer_ok=ctx[12]==ctx[13 if role==0 else 14] and all(0<x<0x40000000 and x%4==0 for x in ctx[10:15])
 echo_ok=struct.pack('<8I',*ctx[18:26])==expected_echo
 comparisons=[]
 for stage,offset,computed in phases:
  raw=output[offset:offset+8960]
  if computed:
   array=np.frombuffer(raw,dtype='<f2').astype(np.float32).reshape(1,16,20,14);ref=np.load(c['expected_outputs'][stage]['path']);budget=c['expected_outputs'][stage]['budget']
   if ref.shape!=array.shape or not np.isfinite(ref).all() or not 0<budget<float('inf'):raise ValueError('invalid independent CPU reference/budget')
   finite=bool(np.isfinite(array).all());error=float(np.max(np.abs(array-ref))) if finite else None
   exact=raw==Path(c['baselines'][stage]['path']).read_bytes()
   passed=finite and error<=budget and exact
   comparisons.append(dict(stage=stage,computed=True,finite=finite,max_abs_error=error,budget=budget,single_Core_FP16_bytes_exact=exact,passed=bool(passed)))
  else:comparisons.append(dict(stage=stage,computed=False,poison=raw==b'\x00\x7e'*4480,passed=raw==b'\x00\x7e'*4480))
 passed=state_ok and pointer_ok and input_ok and canary and echo_ok and final_echo_ok and all(x['passed'] for x in comparisons)
 return dict(role=role,passed=bool(passed),context=ctx,state_ok=bool(state_ok),pointers_ok=bool(pointer_ok),input_unchanged=input_ok,unused_padding_poison=canary,received_Ready_or_ACK_exact=echo_ok,current_final_message_exact=final_echo_ok,phases=comparisons)


def evaluate(f,folder):
 c=f['candidate'];folder=Path(folder);meta=json.loads((folder/'native.json').read_text());actors=[validate_actor(c,role,(folder/f'input-after-{role}.bin').read_bytes(),(folder/f'output-{role}.bin').read_bytes()) for role in [0,1]]
 ok=meta['api_run_ret']==0 and len(meta['inputs'])==len(meta['outputs'])==2 and all(a['passed'] for a in actors)
 success=not any(c['flags']) and not c['bad_ready'] and not c.get('final_flag',0) and not c.get('bad_ack',False)
 return dict(gate_pass=bool(ok),actors=actors,native=meta,job=c['job'],complete_roundtrip_inference_PASS=bool(ok and success and c['mode']!='client_control'),control_inference_PASS=bool(ok and c['mode']=='client_control'),
  expected_application_failure=not success,numerical_verdict='PASS' if success and ok else 'FAIL_EXPECTED_APPLICATION_FAILURE' if not success and ok else 'FAIL',
  scope='fixed E43 dependency across two prelaunched own actors; actual current ACK/final software messages, no HW IRQ or firmware Task creation claim')


def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--freeze',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--tag',required=True)
 for key in ['--rknn','--weight','--input','--core-mask']:ap.add_argument(key)
 ap.add_argument('--dry-run',action='store_true');a=ap.parse_args();f=json.loads(a.freeze.read_text());verify_pins(f);c=f['candidate']
 assert f['health']['oracle']==onboard.HEALTH_ORACLE
 mask=a.core_mask or c['core_mask'];assert mask==c['core_mask'];common.check_mask_declaration(c['model']['path'],mask)
 command=[f['native_executable']['path'],'--model',c['model']['path'],'--weight',c['weight']['path'],'--core-mask',mask,'--inputs','#'.join(x['path'] for x in c['raw_inputs']),'--out-dir',str(a.out_dir/'native')]
 if a.dry_run:return subprocess.run(command+['--dry-run'],check=False).returncode
 a.out_dir.mkdir(parents=True,exist_ok=True)
 def health(tag):
  h=f['health']
  try:return onboard.health_check(str(a.out_dir),tag,model=h['model']['path'],weight=h['weight']['path'],input_path=h['input']['path'],executable=h['executable']['path'],oracle=h['oracle'])
  except SystemExit as error:print('DEVICE_HEALTH_LOST_STOP: '+str(error),flush=True);raise SystemExit(86)
 before=health('before-'+a.tag);started=time.time();timeout=False
 try:
  with (a.out_dir/f'ours-{a.tag}.log').open('wb') as log:
   child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
   try:rc=child.wait(timeout=60)
   except subprocess.TimeoutExpired:timeout=True;child.kill();rc=child.wait()
 finally:after=health('after-'+a.tag)
 result=dict(gate_pass=False)
 if rc==0 and not timeout and (a.out_dir/'native/native.json').exists():
  assert (a.out_dir/'native/native.json').stat().st_mtime>=started-1;result=evaluate(f,a.out_dir/'native')
 r=dict(schema='rk1828-roundtrip-run/v1',tag=a.tag,verdict='PASS' if result['gate_pass'] else 'FAIL',rc=rc,timed_out=timeout,
  freeze=str(a.freeze.resolve()),freeze_sha256=hashlib.sha256(a.freeze.read_bytes()).hexdigest(),health_before=before,health_after=after,result=result)
 (a.out_dir/f'ours-{a.tag}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
 print(json.dumps(dict(verdict=r['verdict'],result=result,health_before=before['checksum'],health_after=after['checksum']),indent=2))
 return 0 if result['gate_pass'] else 1


if __name__=='__main__':raise SystemExit(main())
