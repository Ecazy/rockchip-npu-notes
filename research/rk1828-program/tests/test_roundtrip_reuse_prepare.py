from pathlib import Path
import json,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from rk1828_roundtrip_reuse_prepare import prepare
from rk1828_pipeline import pin
from rk1828_roundtrip_reuse import load_session
R=ROOT/'results/2026-11-30-reuse'


@unittest.skipUnless((R/'freeze-reuse_sequence.json').exists(),'reuse fixture absent')
class PrepareReuseTests(unittest.TestCase):
 def setUp(self):self.old=json.loads((R/'freeze-reuse_sequence.json').read_text());self.jobs=[x['path'] for x in self.old['jobs']]
 def prepare(self,jobs,out):return prepare(jobs,R/'rknn3_roundtrip_reuse_worker',R/'PREDICTION.md',out)
 def test_session_freeze_reproduces_same_ordered_job_list(self):
  with tempfile.TemporaryDirectory() as d:
   f=self.prepare(self.jobs,Path(d)/'session');self.assertEqual(f['run']['health_checks'],24);self.assertEqual(load_session(Path(d)/'session/freeze.json'),f)
   self.assertEqual(Path(f['job_list']['path']).read_bytes(),Path(self.old['job_list']['path']).read_bytes())
 def test_duplicate_nonce_and_name_rejected_before_write(self):
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)/'session'
   with self.assertRaisesRegex(ValueError,'distinct'):self.prepare([self.jobs[0],self.jobs[0]],out)
   self.assertFalse(out.exists())
 def test_different_model_rejected_before_write(self):
  with tempfile.TemporaryDirectory() as d:
   f=json.loads(Path(self.jobs[1]).read_text());f['candidate']['model']=pin(ROOT/'results/2026-11-30-cross-conv/model.rknn');path=Path(d)/'other.json';path.write_text(json.dumps(f))
   with self.assertRaisesRegex(ValueError,'identical model'):self.prepare([self.jobs[0],path],Path(d)/'session')


if __name__=='__main__':unittest.main()
