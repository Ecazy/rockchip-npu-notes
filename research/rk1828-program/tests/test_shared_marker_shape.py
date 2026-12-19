import os, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_shared_marker_entry as sme
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent

C={'marker0':1,'marker1':2,'tag0':0x3c003c01,'tag1':0x3c003c02,'expected_shape':[1,16,20,14]}

def put_record(h, off, marker, tag, core=0, task=0):
    vals=[0x000d2000,0x000d6000,marker,core,task,3,tag]
    for j,w in enumerate(vals):
        h[off+2*j]=w & 0xffff; h[off+2*j+1]=(w>>16)&0xffff

def save(path, shape, records):
    x=np.zeros(shape,dtype=np.float16); h=x.view(np.uint16).ravel()
    for off,marker,tag,core,task in records: put_record(h,off,marker,tag,core,task)
    np.save(path,x)

class SharedMarkerShapeTest(unittest.TestCase):
    def test_full_shape_both_records_pass(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'o.npy'; save(p,(1,16,20,14),[(0,1,0x3c003c01,0,0),(2048,2,0x3c003c02,1,1)])
            ev=sme.evaluate_output0(p,C); self.assertTrue(ev['shape_ok']); self.assertTrue(ev['ok'])
    def test_truncated_shape_with_both_records_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'o.npy'; save(p,(2062,),[(0,1,0x3c003c01,0,0),(2048,2,0x3c003c02,1,1)])
            ev=sme.evaluate_output0(p,C); self.assertFalse(ev['shape_ok']); self.assertFalse(ev['ok'])
    def test_missing_second_record_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'o.npy'; save(p,(1,16,20,14),[(0,1,0x3c003c01,0,0)])
            ev=sme.evaluate_output0(p,C); self.assertTrue(ev['shape_ok']); self.assertFalse(ev['ok'])

if __name__=='__main__': unittest.main()


class SharedMarkerEntryTest(unittest.TestCase):
    FREEZE=ROOT/'results'/'2026-11-27-m1-dualcore'/'freeze-shared-marker-r2.json'
    @unittest.skipUnless(FREEZE.exists(), 'shared marker R2 freeze absent')
    def _run_main(self, shape, records):
        import json, sys, tempfile
        from types import SimpleNamespace
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            def fake_run_one(model,weight,inp,out_dir,tag,**kw):
                import numpy as np
                p=Path(out_dir); p.mkdir(parents=True,exist_ok=True)
                x=np.zeros(shape,dtype=np.float16); h=x.view(np.uint16).ravel()
                for off,marker,tagv,core,task in records: put_record(h,off,marker,tagv,core,task)
                np.save(p/('out-%s.npy'%tag),x)
                rec={'verdict':'PASS','health_before':{'ok':True},'health_after':{'ok':True},'checksum':'0xmock'}
                (p/('ours-%s.json'%tag)).write_text(json.dumps(rec)); return 0,rec,True
            old=sys.argv
            try:
                sys.argv=['x','--freeze',str(self.FREEZE),'--out-root',td,'--tag','sm','--core-mask','0x3']
                with mock.patch.object(sme.sc,'run_one',side_effect=fake_run_one) as m:
                    rc=sme.main(); calls=m.call_count
            finally: sys.argv=old
            return rc,calls
    def test_entry_full_shape_pass(self):
        rc,n=self._run_main((1,16,20,14),[(0,1,0x3c003c01,0,0),(2048,2,0x3c003c02,1,1)])
        self.assertEqual(rc,0); self.assertEqual(n,1)
    def test_entry_truncated_shape_fail(self):
        rc,n=self._run_main((2062,),[(0,1,0x3c003c01,0,0),(2048,2,0x3c003c02,1,1)])
        self.assertEqual(rc,1); self.assertEqual(n,1)
    def test_entry_missing_tag_fail(self):
        rc,n=self._run_main((1,16,20,14),[(0,1,0x3c003c01,0,0)])
        self.assertEqual(rc,1); self.assertEqual(n,1)
