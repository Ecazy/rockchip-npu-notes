import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_two_task_shell_proposal as s
A=os.path.join(os.path.dirname(__file__),'..','results','2026-11-23-geometry-sweep','g1_k1s1p0')
B=os.path.join(os.path.dirname(__file__),'..','results','2026-11-23-geometry-sweep','g2_k3s1p1')
@unittest.skipUnless(os.path.exists(os.path.join(A,'model.rknn')) and os.path.exists(os.path.join(B,'model.rknn')),'models unavailable')
class ShellProposalTest(unittest.TestCase):
    def test_structural_two_task(self):
        with tempfile.TemporaryDirectory() as d:
            out=os.path.join(d,'x.rknn'); w=os.path.join(d,'x.weight'); j=os.path.join(d,'x.json')
            a=s.one(os.path.join(A,'model.rknn'),os.path.join(A,'model.weight'),'task0')
            b=s.one(os.path.join(B,'model.rknn'),os.path.join(B,'model.weight'),'task1')
            hdr,sm=s.merge(a,b); hf=s.sh.build_header(hdr); sf=s.sh.build_submodel(sm)
            self.assertGreater(len(hf),0); self.assertGreater(len(sf),0)
            self.assertEqual(len(sm['compute_graphs'][0]['tasks']),2)
            self.assertEqual([t['plan_core'] for t in sm['compute_graphs'][0]['tasks']],[0,1])
            self.assertEqual(sm['npu_per_vrv'],2)
            self.assertEqual([t['commands'][0][0] for t in sm['compute_graphs'][0]['tasks']],[0,0])
            self.assertEqual(sm['compute_graphs'][0]['inputs'],[0])
if __name__=='__main__': unittest.main()
