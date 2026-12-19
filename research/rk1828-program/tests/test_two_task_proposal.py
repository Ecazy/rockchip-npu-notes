import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_two_task_proposal as p
A=os.path.join(os.path.dirname(__file__),'..','results','2026-11-23-geometry-sweep','g1_k1s1p0')
B=os.path.join(os.path.dirname(__file__),'..','results','2026-11-23-geometry-sweep','g2_k3s1p1')
@unittest.skipUnless(os.path.exists(os.path.join(A,'model.rknn')) and os.path.exists(os.path.join(B,'model.rknn')),'models unavailable')
class ProposalTest(unittest.TestCase):
    def test_proposal(self):
        a=p.one(os.path.join(A,'model.rknn'),os.path.join(A,'model.weight'),'a',0)
        b=p.one(os.path.join(B,'model.rknn'),os.path.join(B,'model.weight'),'b',1)
        q=p.proposal(a,b)
        self.assertFalse(q['executable']); self.assertFalse(q['vendor_command_copy'])
        self.assertEqual(len(q['tasks']),2)
        self.assertEqual(q['tasks'][0]['weight_bytes'],2048)
        self.assertEqual(q['tasks'][1]['weight_bytes'],10240)
        self.assertEqual(q['proposed']['npu_per_vrv'],2)
        self.assertEqual(q['proposed']['plan_cores'],[0,1])
if __name__=='__main__': unittest.main()
