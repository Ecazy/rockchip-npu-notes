import json, os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_dual_serial as s
class DualSerialTest(unittest.TestCase):
    def test_accept_task_requires_existing_output_and_checksum(self):
        import types
        t={'expected_checksum':'0xabc'}
        rec={'checksum':'0xabc','verdict':'PASS','health_before':{'ok':True},'health_after':{'ok':True}}
        # fake path with exists false
        from pathlib import Path
        self.assertFalse(s.accept_task(t,0,rec,True,Path('/nonexistent'),{'shape_ok':True,'bitwise_equal':True}))
        self.assertFalse(s.accept_task(t,0,{'checksum':'0xdef'},True,Path('x'),{'shape_ok':True,'bitwise_equal':True}))
        import tempfile, os
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'out.npy'; out.write_bytes(b'x')
            self.assertTrue(s.accept_task(t,0,rec,True,out,{'shape_ok':True,'bitwise_equal':True}))
    def test_compare(self):
        with tempfile.TemporaryDirectory() as d:
            a=os.path.join(d,'a.npy'); b=os.path.join(d,'b.npy'); c=os.path.join(d,'c.npy')
            x=np.arange(8,dtype=np.float32); np.save(a,x); np.save(b,x); np.save(c,x[:4])
            self.assertTrue(s.compare(a,b)['bitwise_equal']); self.assertFalse(s.compare(a,c)['shape_ok'])
    def test_manifest_two_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,'m.json')
            with open(p,'w') as f: json.dump({'tasks':[{'name':'a'},{'name':'b'}]},f)
            self.assertEqual([t['name'] for t in s.manifest(p)['tasks']],['a','b'])
if __name__=='__main__': unittest.main()
