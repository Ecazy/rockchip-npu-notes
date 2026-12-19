"""Offline preparation for a fresh fixed-E43 roundtrip job and immutable acceptance inputs.

Requires the corresponding validated single-Core three-stage raw output, in addition
to independent CPU ONNX models. New inputs first need that same-input baseline.
"""
from pathlib import Path
import argparse,json,uuid
import numpy as np
import onnxruntime as ort
from rk1828_pipeline import pin
from rk1828_pipeline_prepare import pack_input
from rk1828_pipeline_run import verify_pins
from rk1828_roundtrip_messages import input_bytes,messages
from rk1828_onboard import HEALTH_ORACLE


def reference_chain(value,onnx_models):
 if len(onnx_models)!=3:raise ValueError('three CPU models W0/W1/W0 are required')
 refs=[]
 for model in onnx_models:
  session=ort.InferenceSession(str(model),providers=['CPUExecutionProvider'])
  if len(session.get_inputs())!=1 or len(session.get_outputs())!=1:raise ValueError('each CPU model must have one input and output')
  ref=session.run(None,{session.get_inputs()[0].name:value})[0].astype(np.float32)
  if ref.shape!=(1,16,20,14) or not np.isfinite(ref).all() or float(np.max(np.abs(ref)))==0:raise ValueError('CPU reference must be finite nonzero (1,16,20,14)')
  refs.append(ref)
  with np.errstate(over='ignore'):value=ref[:,:8].astype(np.float16).astype(np.float32)
  if not np.isfinite(value).all():raise ValueError('intermediate FP16 overflow')
 return refs


def prepare(build_path,input_path,dummy_path,onnx_models,single_core_output,native_executable,health_freeze,output_dir,job=None,fail_stage=0,stale_ready=False,stale_ack=False):
 output_dir=Path(output_dir)
 if output_dir.exists() and any(output_dir.iterdir()):raise ValueError('output directory must be absent or empty')
 if type(fail_stage) is not int or fail_stage not in range(4) or sum([fail_stage!=0,stale_ready,stale_ack])>1:raise ValueError('choose at most one supported failure case')
 job=job or ('roundtrip-'+uuid.uuid4().hex)
 if not isinstance(job,str) or not job.strip():raise ValueError('job must be a nonempty unique attempt identifier')
 build=json.loads(Path(build_path).read_text());verify_pins(build)
 if 'three Conv stages' not in build['scope']:raise ValueError('unsupported build contract')
 health_source=json.loads(Path(health_freeze).read_text());health=health_source['health'];verify_pins(health)
 if health['oracle']!=HEALTH_ORACLE:raise ValueError('health oracle differs from frozen vendor baseline')
 root_native,value=pack_input(np.load(input_path),0,3);peer_native,_=pack_input(np.load(dummy_path),0,3)
 refs=reference_chain(value,onnx_models);baseline=Path(single_core_output).read_bytes()
 if len(baseline)<26880:raise ValueError('single-Core baseline must include all three raw stages')
 for stage,ref in enumerate(refs):
  got=np.frombuffer(baseline[stage*8960:(stage+1)*8960],dtype='<f2').astype(np.float32).reshape(1,16,20,14)
  if not np.isfinite(got).all() or np.max(np.abs(got-ref))>float(np.max(np.abs(ref)))/256:raise ValueError('single-Core baseline fails independent CPU budget for this input')
 flags=[int(fail_stage==1),int(fail_stage==2)];final_flag=int(fail_stage==3)
 raw=[input_bytes(root_native[:8960],job,flags[0],final_flag,bad_ready=stale_ready),input_bytes(peer_native[:8960],job,flags[1],bad_ack=stale_ack)]
 peer_data=not any(flags) and not stale_ready;success=peer_data and not final_flag and not stale_ack;packets=messages(job)
 output_dir.mkdir(parents=True,exist_ok=True);inputs=[];expected=[];baselines=[];echoes=[]
 for role,data in enumerate(raw):
  path=output_dir/f'input{role}.bin';path.write_bytes(data);inputs.append(pin(path))
  message=(raw[1][9024:9056] if peer_data else raw[1][9056:9088]) if role==0 else (raw[0][8992:9024] if flags[0] else raw[0][8960:8992])
  path=output_dir/f'echo{role}.bin';path.write_bytes(message);echoes.append(pin(path))
 for stage,ref in enumerate(refs):
  path=output_dir/f'reference{stage}.npy';np.save(path,ref);expected.append(dict(**pin(path),budget=float(np.max(np.abs(ref)))/256))
  path=output_dir/f'baseline{stage}.bin';path.write_bytes(baseline[stage*8960:(stage+1)*8960]);baselines.append(pin(path))
 path=output_dir/'final.bin';path.write_bytes(packets[4 if success else 5]);expected_final=pin(path)
 tools=Path(__file__).resolve().parent
 provenance=dict(build=pin(build_path),reference_builder=pin(__file__),CPU_models=[pin(p) for p in onnx_models],single_Core_output=pin(single_core_output),health_source=pin(health_freeze),dummy=pin(dummy_path),ort_version=ort.__version__,providers=['CPUExecutionProvider'],
  tools=[pin(tools/name) for name in ['rk1828_roundtrip.py','rk1828_roundtrip_messages.py','rk1828_roundtrip_run.py','rk1828_roundtrip_entry.py','rknn3_roundtrip_runner.cpp','rk1828_pipeline.py','rk1828_pipeline_prepare.py','rk1828_pipeline_run.py','rk1828_emit_minconv.py','rk1828_barrier.py','rk1828_copy_plan.py','rk1828_peer_copy_plan.py','rk1828_onboard.py','rk1828_serial_calib.py']],
  API_header=health_source['provenance']['API_header'],API_library=health_source['provenance']['API_library'])
 c=dict(mode='roundtrip',job=job,model=build['model'],weight=build['weight'],input=pin(input_path),raw_inputs=inputs,flags=flags,final_flag=final_flag,bad_ready=stale_ready,bad_ack=stale_ack,expected_outputs=expected,baselines=baselines,expected_echo=echoes,expected_final=expected_final,core_mask='0x3')
 frozen=dict(schema='rk1828-roundtrip-freeze/v1',experiment=job,candidate=c,native_executable=pin(native_executable),health=health,provenance=provenance,run=dict(runs=1,no_retry=True),scope='fixed E43 three Conv dependency; fresh nonce and mandatory same-input single-Core baseline; offline preparation only')
 verify_pins(frozen);(output_dir/'freeze.json').write_text(json.dumps(frozen,indent=2)+'\n');return frozen


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for name in ['build','input','dummy','single-core-output','native-executable','health-freeze','out-dir']:ap.add_argument('--'+name,type=Path,required=True)
 ap.add_argument('--onnx-models',nargs=3,required=True);ap.add_argument('--job');ap.add_argument('--fail-stage',type=int,choices=range(4),default=0)
 ap.add_argument('--stale-ready',action='store_true');ap.add_argument('--stale-ack',action='store_true');a=ap.parse_args()
 f=prepare(a.build,a.input,a.dummy,a.onnx_models,a.single_core_output,a.native_executable,a.health_freeze,a.out_dir,a.job,a.fail_stage,a.stale_ready,a.stale_ack)
 print(json.dumps(dict(status='PREPARED_OFFLINE',job=f['candidate']['job'],budgets=[x['budget'] for x in f['candidate']['expected_outputs']],freeze=str((a.out_dir/'freeze.json').resolve()),device_calls=0)))


if __name__=='__main__':main()
