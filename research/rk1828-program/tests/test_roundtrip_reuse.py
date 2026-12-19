"""Persistent worker protocol and per-call health gates; all APIs in native tests are fake."""
from pathlib import Path
import copy,json,os,queue,shutil,subprocess,sys,tempfile,unittest
from unittest import mock
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from rk1828_roundtrip_reuse import execute_session,NativeWorker,identity

BASE=dict(pid=1234,context=42,init_count=1,model_load_count=1,tensor_alloc_count=4,bindings=[dict(virt=i+1,size=n) for i,n in enumerate([9216,9216,18432,9216])])


class CoordinatorTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.jobs=[]
  for i in range(2):
   p=self.root/f'f{i}.json';p.write_text(json.dumps(dict(candidate=dict(job=f'j{i}'))));self.jobs.append(dict(path=str(p),sha256='fake'))
  self.f=dict(jobs=self.jobs,worker=dict(path='native'),candidate=dict(model=dict(path='m'),weight=dict(path='w')),job_list=dict(path='jobs'))
  self.calls=[];self.worker=mock.Mock();self.worker.read.return_value=dict(event='READY',jobs=2,**BASE)
  def run(i):
   self.calls.append(i);folder=self.root/'native'/str(i);folder.mkdir(parents=True)
   meta=dict(api_run_ret=0,job_index=i,run_call_count=i+1,**BASE);(folder/'native.json').write_text(json.dumps(meta));return dict(event='DONE',**meta)
  self.worker.run.side_effect=run;self.worker.finish.return_value=dict(event='CLOSED',run_call_count=2)
  self.spawn=mock.Mock(return_value=self.worker);self.health_calls=[]
 def tearDown(self):self.tmp.cleanup()
 def health(self,tag):self.health_calls.append(tag);return dict(ok=True,checksum='0x15ad8318e64ce586')
 def evaluate(self,job,folder):return dict(gate_pass=True,native=json.loads((folder/'native.json').read_text()),numerical_verdict='PASS')
 def run_case(self,health=None,evaluate=None):return execute_session(self.f,self.root,'session',health or self.health,spawn=self.spawn,evaluate_job=evaluate or self.evaluate)
 def test_two_jobs_only_one_spawn_and_stable_identity(self):
  r=self.run_case();self.assertEqual(r['verdict'],'PASS');self.assertEqual(self.calls,[0,1]);self.spawn.assert_called_once();self.worker.finish.assert_called_once()
  self.assertEqual(len(self.health_calls),6)
 def test_post_health_loss_prevents_parse_next_job_and_cleanup(self):
  def health(tag):
   if tag=='after-j0':raise SystemExit(86)
   return self.health(tag)
  parser=mock.Mock(side_effect=self.evaluate)
  with self.assertRaises(SystemExit) as e:self.run_case(health,parser)
  self.assertEqual(e.exception.code,86);self.assertEqual(self.calls,[0]);parser.assert_not_called();self.worker.finish.assert_not_called();self.worker.abandon.assert_not_called()
  self.assertFalse((self.root/'job-0.json').exists())
 def test_next_pre_health_loss_does_not_submit_or_cleanup(self):
  def health(tag):
   if tag=='before-j1':raise SystemExit(86)
   return self.health(tag)
  with self.assertRaises(SystemExit):self.run_case(health)
  self.assertEqual(self.calls,[0]);self.worker.finish.assert_not_called()
 def test_gate_failure_stops_even_with_healthy_device(self):
  self.worker.finish.return_value=dict(event='CLOSED',run_call_count=1)
  r=self.run_case(evaluate=lambda job,folder:dict(gate_pass=False,native=json.loads((folder/'native.json').read_text())))
  self.assertEqual(r['verdict'],'FAIL');self.assertEqual(self.calls,[0]);self.worker.finish.assert_called_once();self.assertIn('after-close-session',self.health_calls)
 def test_expected_application_failure_gate_can_continue(self):
  def expected(job,folder):
   r=self.evaluate(job,folder);r['numerical_verdict']='FAIL_EXPECTED_APPLICATION_FAILURE';return r
  self.assertEqual(self.run_case(evaluate=expected)['verdict'],'PASS');self.assertEqual(self.calls,[0,1])
 def test_identity_change_stops_before_output_evaluation(self):
  original=self.worker.run.side_effect
  def altered(i):e=original(i);e['context']+=1;return e
  self.worker.run.side_effect=altered;self.worker.finish.return_value=dict(event='CLOSED',run_call_count=1);parser=mock.Mock(side_effect=self.evaluate)
  self.assertEqual(self.run_case(evaluate=parser)['verdict'],'FAIL');parser.assert_not_called();self.assertEqual(self.calls,[0])
 def test_missing_ready_fields_checked_by_health_and_abandoned(self):
  self.worker.read.return_value=dict(event='READY',jobs=2)
  self.assertEqual(self.run_case()['verdict'],'FAIL');self.assertEqual(self.calls,[]);self.worker.abandon.assert_called_once();self.assertEqual(len(self.health_calls),2)
 def test_event_timeout_still_checks_health_and_never_advances(self):
  self.worker.run.side_effect=TimeoutError('synthetic worker timeout')
  self.assertEqual(self.run_case()['verdict'],'FAIL');self.assertIn('after-j0',self.health_calls);self.worker.finish.assert_not_called();self.worker.abandon.assert_called_once()


@unittest.skipUnless(shutil.which('g++'),'C++ compiler absent')
class NativeProtocolTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);header=ROOT.parent/'rk182x-re/refs/rknn3-toolkit/rknn3-runtime/rknn3-api/include'
  if not (header/'rknn3_api.h').exists():raise unittest.SkipTest('API header absent')
  stub=cls.root/'api.cpp';stub.write_text(r'''
#include "rknn3_api.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
static void log(const char* text){FILE* f=fopen(getenv("RK_REUSE_FAKE_LOG"),"a");fprintf(f,"%s\n",text);fclose(f);}
extern "C" {
int rknn3_init(rknn3_context* c,rknn3_init_extend*){log("init");*c=42;return 0;}
int rknn3_load_model_from_path(rknn3_context,const char*,const char*){log("load");return 0;}
int rknn3_model_init(rknn3_context,rknn3_config*){log("model_init");return 0;}
int rknn3_query(rknn3_context,rknn3_query_cmd cmd,void* ptr,uint64_t){
 if(cmd==RKNN3_QUERY_IN_OUT_NUM){auto* n=(rknn3_input_output_num*)ptr;n->n_input=2;n->n_output=2;return 0;}
 auto* a=(rknn3_tensor_attr*)ptr;bool input=cmd==RKNN3_QUERY_INPUT_ATTR;a->dtype=RKNN3_TENSOR_FLOAT16;a->core_id=a->index;a->layout=input?RKNN3_TENSOR_NC1HWC2:RKNN3_TENSOR_NCHW;a->n_dims=input?5:4;
 uint32_t in[]={1,1,20,14,16};uint32_t out[]={1,a->index==0?32u:16u,20,14};memcpy(a->shape,input?in:out,a->n_dims*4);a->aligned_size=input||a->index?9216:18432;return 0;
}
rknn3_tensor_mem* rknn3_create_mem(rknn3_context,uint64_t size,int32_t core,rknn3_mem_alloc_flags){log("alloc");auto* m=new rknn3_tensor_mem{};m->size=size;m->core_id=core;m->virt_addr=malloc(size);m->phys_addr=(uintptr_t)m->virt_addr;return m;}
int rknn3_mem_sync(rknn3_context,rknn3_tensor_mem*,rknn3_mem_sync_mode){return 0;}
int rknn3_run(rknn3_context,const rknn3_tensor in[],uint32_t,rknn3_tensor out[],uint32_t){log("run");for(int i=0;i<2;i++){auto* p=(uint16_t*)out[i].mem->virt_addr;for(uint64_t j=0;j<out[i].mem->size/2;j++)if(p[j]!=0x7e00)return -1;memset(p,*(unsigned char*)in[i].mem->virt_addr,out[i].mem->size);}return 0;}
int rknn3_destroy_mem(rknn3_context,rknn3_tensor_mem* m){log("free");free(m->virt_addr);delete m;return 0;}
int rknn3_destroy(rknn3_context){log("destroy");return 0;}
}
''')
  cls.exe=cls.root/'worker';subprocess.run(['g++','-std=c++17','-O0','-I'+str(header),str(ROOT/'tools/rknn3_roundtrip_reuse_worker.cpp'),str(stub),'-o',str(cls.exe)],check=True,capture_output=True)
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def start(self,d):
  d=Path(d);jobs=[]
  for i in range(2):
   paths=[]
   for role in range(2):p=d/f'x{i}-{role}';p.write_bytes(bytes([i*2+role+1])*9216);paths.append(str(p))
   jobs.append('\t'.join(paths))
  joblist=d/'jobs';joblist.write_text('\n'.join(jobs)+'\n');self.api_log=d/'api.log'
  with mock.patch.dict(os.environ,{'RK_REUSE_FAKE_LOG':str(self.api_log)}):worker=NativeWorker([str(self.exe),'--model','fake','--weight','fake','--job-list',str(joblist),'--out-dir',str(d/'native'),'--core-mask','0x3'],d/'worker.log')
  return worker
 def test_native_two_jobs_reuse_and_output_repoison(self):
  with tempfile.TemporaryDirectory() as d:
   w=self.start(d);ready=w.read('READY')
   for i in range(2):self.assertEqual(identity(w.run(i)),identity(ready))
   self.assertEqual(w.finish()['run_call_count'],2);calls=self.api_log.read_text().splitlines();self.assertEqual(calls.count('init'),1);self.assertEqual(calls.count('alloc'),4);self.assertEqual(calls.count('run'),2);self.assertEqual(calls.count('free'),4)
   for i in range(2):
    folder=Path(d)/'native'/str(i);meta=json.loads((folder/'native.json').read_text());self.assertEqual(meta['run_call_count'],i+1);self.assertEqual((folder/'output-0.bin').read_bytes(),bytes([2*i+1])*18432)
 def test_eof_never_issues_explicit_device_cleanup(self):
  with tempfile.TemporaryDirectory() as d:
   w=self.start(d);w.read('READY');w.abandon();self.assertEqual(w.process.wait(timeout=5),0);w.thread.join(timeout=1)
   calls=self.api_log.read_text().splitlines();self.assertNotIn('run',calls);self.assertNotIn('free',calls);self.assertNotIn('destroy',calls)
 def test_duplicate_run_cannot_execute_again(self):
  with tempfile.TemporaryDirectory() as d:
   w=self.start(d);w.read('READY');w.run(0);w.send('RUN 0');self.assertEqual(w.process.wait(timeout=5),5);w.thread.join(timeout=1)
   calls=self.api_log.read_text().splitlines();self.assertEqual(calls.count('run'),1);self.assertNotIn('free',calls)


if __name__=='__main__':unittest.main()
