import os, sys, tempfile, time, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_two_task_isolated_runner as r
class FreshnessTest(unittest.TestCase):
    def test_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,'x'); open(p,'wb').write(b'x')
            self.assertTrue(r.fresh(p,time.time()-1)); self.assertFalse(r.fresh(os.path.join(d,'missing'),time.time()-1))
            old=time.time()-100; os.utime(p,(old,old)); self.assertFalse(r.fresh(p,time.time()-10))
if __name__=='__main__': unittest.main()
