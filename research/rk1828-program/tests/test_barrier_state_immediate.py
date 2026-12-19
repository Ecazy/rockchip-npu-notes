import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_barrier_state_immediate as s

def make(words):
    h=[]
    for w in words: h += [w&0xffff,(w>>16)&0xffff]
    return np.array(h,dtype=np.uint16).view(np.float16).astype(np.float32)
class ImmediateDecodeTest(unittest.TestCase):
    def test_paired(self):
        w=[3,0x802303,0x30067,0,0,3,3,0xCAFE0001,0x802303,0x30067,0,0,0x18,3,0xCAFE0002,1,3,4,0x18,3,0xCAFE0003,1,0,0,0,0]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(w)); r=s.analyze(f)
        self.assertTrue(r['paired']); self.assertTrue(r['tags_ok']); self.assertEqual(r['unreliable_words'],[])
    def test_missing_immediate_invalid(self):
        w=[3,0x802303,0x30067,0,0,3,3,0xCAFE0001,0x802303,0x30067,0,0,0x18,3,0xCAFE0002,1,0,0,0,3,0xCAFE0003,0,0,0,0,0]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(w)); r=s.analyze(f)
        self.assertFalse(r['paired']); self.assertTrue(r['tags_ok'])
if __name__=='__main__': unittest.main()
