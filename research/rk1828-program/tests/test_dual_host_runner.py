import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_dual_host_runner as r
class DualHostTest(unittest.TestCase):
    def test_manifest_and_dry_commands(self):
        d={"tasks":[
            {"name":"a","model":"/m","weight":"/w","input":"/i","expected":"/e","core_mask":"0x1"},
            {"name":"b","model":"/m2","weight":"/w2","input":"/i2","expected":"/e2","core_mask":"0x2"}]}
        with tempfile.TemporaryDirectory() as td:
            p=os.path.join(td,'m.json'); open(p,'w').write(json.dumps(d)); m=r.load_manifest(p)
            cmds=r.dry_commands(m,os.path.join(td,'run'))
        self.assertEqual([c['core_mask'] for c in cmds],['0x1','0x2'])
        self.assertEqual(cmds[0]['command'][0],'rknn3_model_test')
        self.assertNotEqual(cmds[0]['cwd'],cmds[1]['cwd'])
    def test_compare_bitwise_and_shape(self):
        import tempfile
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            a=os.path.join(td,'a.npy'); b=os.path.join(td,'b.npy'); c=os.path.join(td,'c.npy')
            x=np.arange(8,dtype=np.float32); np.save(a,x); np.save(b,x); np.save(c,x[:4])
            ra=r.compare_npy(a,b); rb=r.compare_npy(a,c)
        self.assertTrue(ra['shape_ok']); self.assertTrue(ra['bitwise_equal'])
        self.assertFalse(rb['shape_ok'])
if __name__=='__main__': unittest.main()
