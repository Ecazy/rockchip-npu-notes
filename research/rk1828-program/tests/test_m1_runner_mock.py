import json, os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_m1_dualcore_runner as m1

SHAPE=(1,16,20,14); N=16*20*14

def make_freeze(root, ref0, ref1, budget=0.1, distinct=True):
    import numpy as np
    paths={}
    for name in ('model','weight','input'):
        p=Path(root)/(name+'.bin'); p.write_bytes((name+' frozen').encode()); paths[name]=p
    for name,arr in (('expected0',ref0),('expected1',ref1)):
        p=Path(root)/(name+'.npy'); np.save(p,arr); paths[name]=p
    def h(p): import hashlib; return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    f={'candidate':{
        'model':{'path':str(paths['model']),'sha256':h(paths['model'])},
        'weight':{'path':str(paths['weight']),'sha256':h(paths['weight'])},
        'input':{'path':str(paths['input']),'sha256':h(paths['input'])},
        'expected0':{'path':str(paths['expected0']),'sha256':h(paths['expected0'])},
        'expected1':{'path':str(paths['expected1']),'sha256':h(paths['expected1'])},
        'expected_shape':list(SHAPE),'budget':budget},
        'require_distinct_outputs':distinct}
    p=Path(root)/'freeze.json'; p.write_text(json.dumps(f)); return p

class M1RunnerMockTest(unittest.TestCase):
    def run_with_outputs(self, out0, out1, distinct=True):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); ref0=np.arange(N,dtype=np.float32).reshape(SHAPE); ref1=ref0+1.0
            freeze=make_freeze(root,ref0,ref1,0.1,distinct)
            outd=root/'out'; calls=[]
            def fake_run(cmd,**kwargs):
                calls.append(cmd)
                outd.mkdir(parents=True,exist_ok=True)
                tag=cmd[cmd.index('--tag')+1]
                (outd/('ours-%s.json'%tag)).write_text(json.dumps({'verdict':'PASS','health_before':{'ok':True},'health_after':{'ok':True},'checksum':'0xmock'}))
                np.save(outd/('out-%s.npy'%tag),out0)
                wd=outd.parent/(tag+'-wd'); wd.mkdir(parents=True,exist_ok=True)
                np.save(wd/'rt_output1.npy',out1)
                return SimpleNamespace(returncode=0)
            old=sys.argv
            try:
                sys.argv=['m1','--freeze',str(freeze),'--out-dir',str(outd),'--tag','m1','--core-mask','0x3']
                with mock.patch.object(m1,'check_mask_declaration',return_value={'header_npu':1,'core_mask_bits':1}), mock.patch.object(m1.subprocess,'run',side_effect=fake_run):
                    rc=m1.main()
            finally:
                sys.argv=old
            rec=json.loads((outd/'ours-m1.json').read_text())
            return rc,rec,len(calls)
    def test_pass_path_writes_record_and_calls_child_once(self):
        import numpy as np
        ref0=np.arange(N,dtype=np.float32).reshape(SHAPE); ref1=ref0+1.0
        rc,rec,n=self.run_with_outputs(ref0,ref1)
        self.assertEqual(rc,0); self.assertEqual(n,1)
        self.assertEqual(rec['verdict'],'PASS'); self.assertTrue(rec['compare0']['within_budget']); self.assertTrue(rec['compare1']['within_budget'])
        self.assertTrue(rec['distinct']['outputs_distinct'])
    def test_numeric_fail_path_writes_record_and_no_retry(self):
        import numpy as np
        ref0=np.arange(N,dtype=np.float32).reshape(SHAPE)
        rc,rec,n=self.run_with_outputs(ref0,ref0)
        self.assertNotEqual(rc,0); self.assertEqual(n,1)
        self.assertEqual(rec['verdict'],'FAIL'); self.assertFalse(rec['compare1']['within_budget'])

    def test_single_output_path_calls_child_once(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); ref=np.arange(N,dtype=np.float32).reshape(SHAPE)
            p=Path(root)/'model.bin'; p.write_bytes(b'm'); w=Path(root)/'w.bin'; w.write_bytes(b'w'); i=Path(root)/'i.bin'; i.write_bytes(b'i'); e=Path(root)/'e.npy'; np.save(e,ref)
            def h(x): import hashlib; return hashlib.sha256(Path(x).read_bytes()).hexdigest()
            f={'candidate':{'model':{'path':str(p),'sha256':h(p)},'weight':{'path':str(w),'sha256':h(w)},'input':{'path':str(i),'sha256':h(i)},'expected0':{'path':str(e),'sha256':h(e)},'expected_shape':list(SHAPE),'budget':0.1,'single_output':True,'require_distinct_outputs':False}}
            fp=Path(root)/'freeze.json'; fp.write_text(json.dumps(f)); outd=root/'out'; calls=[]
            def fake_run(cmd,**kwargs):
                calls.append(cmd); outd.mkdir(parents=True,exist_ok=True); tag=cmd[cmd.index('--tag')+1]
                (outd/('ours-%s.json'%tag)).write_text(json.dumps({'verdict':'PASS','health_before':{'ok':True},'health_after':{'ok':True},'checksum':'0xmock'}))
                np.save(outd/('out-%s.npy'%tag),ref)
                return SimpleNamespace(returncode=0)
            old=sys.argv
            try:
                sys.argv=['m1','--freeze',str(fp),'--out-dir',str(outd),'--tag','m1','--core-mask','0x2']
                with mock.patch.object(m1,'check_mask_declaration',return_value={'header_npu':1,'core_mask_bits':1}), mock.patch.object(m1.subprocess,'run',side_effect=fake_run): rc=m1.main()
            finally: sys.argv=old
            rec=json.loads((outd/'ours-m1.json').read_text())
            self.assertEqual(rc,0); self.assertEqual(len(calls),1); self.assertTrue(rec['single_output']); self.assertEqual(rec['verdict'],'PASS')

if __name__=='__main__': unittest.main()
