import copy,json
from pathlib import Path
import sys,unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import rk1828_dual_pipeline as builder
import rk1828_multi_pipeline_run as runner

DUAL=ROOT/'results/2026-11-29-core-io-contract/dual-local.rknn'
PIPE=ROOT/'results/2026-11-29-pipeline-tool/model3/model.rknn'


@unittest.skipUnless(DUAL.exists() and PIPE.exists(),'archived source models absent')
class DualMetadataTests(unittest.TestCase):
    def sources(self):
        _,_,h,s=builder.carrier.load(DUAL)
        _,_,ph,ps=builder.carrier.load(PIPE)
        return h,s,ph,ps

    def test_local_io_global_internal_and_separate_core_resources_are_preserved(self):
        h,s=builder.metadata(*self.sources());g=s['compute_graphs'][0]
        self.assertEqual([t['inputs'] for t in g['tasks']],[[0],[0]])
        self.assertEqual([t['outputs'] for t in g['tasks']],[[1],[1]])
        self.assertEqual([t['internals'] for t in g['tasks']],[[2],[5]])
        self.assertEqual(s['weight_size'],61440)
        self.assertEqual(s['internal_size'],93184)
        self.assertEqual([t['weights'] for t in g['tasks']],[[[512,30208]],[[512,30208]]])
        self.assertEqual([o['shape'] for o in h['io_configs'][0]['outputs']],[[1,48,20,14]]*2)
        self.assertEqual([o['name'] for o in h['io_configs'][0]['outputs']],['output0','output1'])

    def test_global_io_candidate_is_rejected(self):
        h,s,ph,ps=self.sources();s['compute_graphs'][0]['tasks'][1]['outputs']=[4]
        with self.assertRaisesRegex(ValueError,'local-I/O'):
            builder.metadata(h,s,ph,ps)

    def test_aliasing_core_declarations_are_rejected(self):
        h,s,ph,ps=self.sources();s['compute_graphs'][0]['allocs'][1]['core']=0
        with self.assertRaises(ValueError):builder.metadata(h,s,ph,ps)


class AggregateTests(unittest.TestCase):
    def test_expected_failure_is_never_all_pipeline_inference_pass(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/'native.json').write_text(json.dumps(dict(api_run_ret=0,stages=3,inputs=[{},{}],outputs=[{},{}])))
            for i in range(2):
                (folder/f'input-after-{i}.bin').write_bytes(b'x')
                (folder/f'output-{i}.bin').write_bytes(b'y')
            row=dict(stages=3,completion='diagnostic',raw_input=dict(path=str(folder/'input-after-0.bin')),
                     expected=[],baselines=[],injection=0)
            other=copy.deepcopy(row);other['injection']=3
            with mock.patch.object(runner,'validate_buffers',return_value=dict(gate_pass=True)):
                result=runner.evaluate_archive(dict(candidate=dict(pipelines=[row,other])),folder)
            self.assertTrue(result['gate_pass'])
            self.assertFalse(result['complete_all_pipelines_inference_PASS'])
            self.assertEqual(result['numerical_verdict'],'FAIL_EXPECTED_APPLICATION_FAILURE')


if __name__=='__main__':unittest.main()
