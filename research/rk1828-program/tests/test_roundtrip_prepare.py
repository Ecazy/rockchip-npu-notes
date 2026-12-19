from pathlib import Path
import json,sys,tempfile,unittest
from unittest import mock
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from rk1828_roundtrip_prepare import prepare,reference_chain
from rk1828_pipeline_run import verify_pins
R=ROOT/'results/2026-11-30-roundtrip'


@unittest.skipUnless((R/'build.json').exists(),'roundtrip fixture absent')
class PrepareRoundtripTests(unittest.TestCase):
 def args(self,out):
  old=ROOT/'results/2026-11-29-pipeline-tool';a=json.loads((old/'freeze-three_a.json').read_text());b=json.loads((old/'freeze-three_b.json').read_text());refs=json.loads((R/'references.json').read_text())
  models=[refs['CPU_models'][0]['path'],refs['CPU_models'][1]['path'],refs['CPU_models'][0]['path']]
  return [R/'build.json',a['candidate']['input']['path'],b['candidate']['input']['path'],models,old/'runs/three_a1/native/output-0.bin',R/'rknn3_roundtrip_runner',ROOT/'results/2026-11-30-cross-conv/freeze-conv_a1.json',out]
 def test_prepare_recomputes_original_refs_native_bytes_and_fresh_job(self):
  with tempfile.TemporaryDirectory() as d:
   f=prepare(*self.args(Path(d)/'prepared'));verify_pins(f);c=f['candidate']
   original=json.loads((R/'freeze-round_a1.json').read_text())['candidate']
   for actual,expected in zip(c['raw_inputs'],original['raw_inputs']):self.assertEqual(Path(actual['path']).read_bytes()[:8960],Path(expected['path']).read_bytes()[:8960])
   for actual,expected in zip(c['expected_outputs'],original['expected_outputs']):self.assertEqual(actual['sha256'],expected['sha256']);self.assertEqual(actual['budget'],expected['budget'])
   self.assertNotEqual(c['job'],'round_a1')
   with self.assertRaisesRegex(ValueError,'absent or empty'):prepare(*self.args(Path(d)/'prepared'))
 def test_wrong_same_input_baseline_rejected_offline(self):
  with tempfile.TemporaryDirectory() as d:
   args=self.args(Path(d)/'prepared');bad=Path(d)/'baseline';bad.write_bytes(bytes(26880));args[4]=bad
   with self.assertRaisesRegex(ValueError,'CPU budget'):prepare(*args)
   self.assertFalse((Path(d)/'prepared').exists())
 def test_unsupported_failure_combinations_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaisesRegex(ValueError,'at most one'):prepare(*self.args(Path(d)/'prepared'),fail_stage=3,stale_ack=True)


if __name__=='__main__':unittest.main()
