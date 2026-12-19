"""Exercise actual assembled distributed control flow, remote dependency and acceptance gates."""
from pathlib import Path
import copy,json,struct,sys,tempfile,unittest
from unittest import mock
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import rk1828_roundtrip as builder
from rk1828_roundtrip_sim import Pair,validate
from rk1828_roundtrip_messages import messages,input_bytes
import rk1828_roundtrip_run as runner

SOURCE=ROOT/'results/2026-11-29-dual-pipeline/model/model.rknn'
TRACE=ROOT/'results/2026-11-24-minconv/e43-blind20x14/trace-20x14-predicted.json'
PREFIX=ROOT/'results/2026-11-29-copy-control/full-plan.json'
WEIGHT=SOURCE.with_suffix('.weight')


@unittest.skipUnless(all(x.exists() for x in [SOURCE,TRACE,PREFIX,WEIGHT]),'archived E43 fixtures absent')
class RoundtripTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();cls.directory=Path(cls.tmp.name)
  cls.build=builder.build(SOURCE,TRACE,PREFIX,WEIGHT,cls.directory)
  cls.trace=json.loads(TRACE.read_text())['trace'][:-3]
  cls.refs=[(np.arange(4480).reshape(1,16,20,14)/8192+(i+1)/8).astype(np.float16).astype(np.float32) for i in range(3)]
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def pair(self,job='unit',flags=(0,0),final=0,bad_ack=False):
  x=[input_bytes(bytes(8960),job,flags[0],final),input_bytes(bytes(8960),job,flags[1],bad_ack=bad_ack)]
  return Pair(self.directory,x,self.refs,self.trace),x
 def candidate(self,pair,x,job):
  d=self.directory/job;d.mkdir(exist_ok=True)
  c=dict(mode='roundtrip',job=job,flags=[0,0],bad_ready=False,bad_ack=False,final_flag=0,raw_inputs=[],expected_outputs=[],baselines=[],expected_echo=[])
  for role,data in enumerate(x):
   path=d/f'x{role}';path.write_bytes(data);c['raw_inputs'].append(dict(path=str(path)))
  for stage,ref in enumerate(self.refs):
   path=d/f'ref{stage}.npy';np.save(path,ref);c['expected_outputs'].append(dict(path=str(path),budget=0.001))
   path=d/f'baseline{stage}.bin';path.write_bytes(ref.astype('<f2').tobytes());c['baselines'].append(dict(path=str(path)))
  packets=messages(job)
  for role,data in enumerate([packets[2],packets[0]]):
   path=d/f'echo{role}';path.write_bytes(data);c['expected_echo'].append(dict(path=str(path)))
  path=d/'final';path.write_bytes(packets[4]);c['expected_final']=dict(path=str(path))
  return c
 def test_actual_three_stage_bytes_and_heterogeneous_outputs(self):
  pair,x=self.pair();pair.run((3,1));contexts=validate(pair,x,'unit')
  self.assertEqual([a.conv_checked for a in pair.actors],[[0,2],[1]])
  self.assertEqual([len(a.yram) for a in pair.actors],[18432,9216])
  c=self.candidate(pair,x,'unit')
  self.assertTrue(all(runner.validate_actor(c,a.role,bytes(a.xram),bytes(a.yram))['passed'] for a in pair.actors))
  self.assertEqual([ctx[35] for ctx in contexts],[5,2])
 def test_wrong_return_tensor_rejected_before_final_conv(self):
  pair,x=self.pair();original=pair.read
  def corrupt(core,addr,n):
   data=original(core,addr,n)
   if core==1 and 0x04440000<=addr<0x04440000+8960:return bytes([data[0]^1])+data[1:]
   return data
  pair.read=corrupt
  with self.assertRaisesRegex(AssertionError,'transferred predecessor'):pair.run()
 def test_current_nonce_ack_gate_and_final_notification(self):
  pair,x=self.pair('stale',bad_ack=True);pair.run((1,5));contexts=validate(pair,x,'stale',bad_ack=True)
  self.assertEqual([ctx[2] for ctx in contexts],[2,2])
  self.assertEqual(contexts[0][5],3)
  self.assertEqual(pair.actors[0].conv_checked,[0])
 def test_third_stage_software_failure_notifies_peer(self):
  pair,x=self.pair('fail-final',final=1);pair.run();contexts=validate(pair,x,'fail-final',final_flag=1)
  self.assertEqual([ctx[2] for ctx in contexts],[2,2])
  self.assertEqual([a.conv_checked for a in pair.actors],[[0],[1]])
  self.assertEqual(contexts[1][3],1)
 def test_forged_state_stale_final_input_or_padding_rejected(self):
  pair,x=self.pair('tamper');pair.run();c=self.candidate(pair,x,'tamper')
  for role,offset in [(0,17920+35*4),(1,8960+36*4),(0,18431)]:
   with self.subTest(role=role,offset=offset):
    data=bytearray(pair.actors[role].yram);data[offset]^=1
    self.assertFalse(runner.validate_actor(c,role,x[role],bytes(data))['passed'])
  altered=bytearray(x[0]);altered[0]^=1
  self.assertFalse(runner.validate_actor(c,0,bytes(altered),bytes(pair.actors[0].yram))['passed'])
 def test_finite_normal_wire_messages_and_distinct_attempts(self):
  nonces=[]
  for job in ['first','second','third']:
   packets=messages(job);nonces.append(packets[0][8:])
   self.assertEqual(len(set(packets)),6)
   for packet in packets:
    a=np.frombuffer(packet,dtype='<f2');self.assertTrue(np.isfinite(a).all() and (abs(a)>=np.finfo(np.float16).tiny).all())
  self.assertEqual(len(set(nonces)),3)
 def test_failed_health_cannot_submit_or_parse(self):
  with tempfile.TemporaryDirectory() as d:
   freeze=Path(d)/'f.json';freeze.write_text(json.dumps(dict(candidate=dict(core_mask='0x3',model=dict(path='m'),weight=dict(path='w'),raw_inputs=[dict(path='i0'),dict(path='i1')]),health=dict(oracle=runner.onboard.HEALTH_ORACLE,model=dict(path='hm'),weight=dict(path='hw'),input=dict(path='hi'),executable=dict(path='he')),native_executable=dict(path='native'))))
   with mock.patch.object(sys,'argv',['runner','--freeze',str(freeze),'--out-dir',str(Path(d)/'out'),'--tag','h']),mock.patch.object(runner,'verify_pins'),mock.patch.object(runner.common,'check_mask_declaration'),mock.patch.object(runner.onboard,'health_check',side_effect=SystemExit('health lost')),mock.patch.object(runner.subprocess,'Popen') as submit,mock.patch.object(runner,'evaluate') as parse:
    with self.assertRaises(SystemExit) as error:runner.main()
    self.assertEqual(error.exception.code,86);submit.assert_not_called();parse.assert_not_called()


if __name__=='__main__':unittest.main()
