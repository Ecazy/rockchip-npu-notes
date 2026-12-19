import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_barrier_sentinel as s

def make(words):
    h=[]
    for w in words: h += [w&0xffff,(w>>16)&0xffff]
    return np.array(h,dtype=np.uint16).view(np.float16).astype(np.float32)
class SentinelDecodeTest(unittest.TestCase):
    def test_immediate_visible(self):
        w=[0xA5C0DE01,3,3,1,3,1,0x802303,0x30067,0x18,0xCAFE0003,0xCAFE0002,1]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(w)); r=s.analyze(f)
        self.assertTrue(r['sentinel_ok']); self.assertTrue(r['immediate_complete']); self.assertTrue(r['return_read_complete']); self.assertTrue(r['same_call_seq']); self.assertTrue(r['tagC_ok']); self.assertEqual(r['unreliable_words'],[])
    def test_immediate_missing(self):
        w=[0xA5C0DE01,3,0,0,0,0,0,0,0,0,0,0]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(w)); r=s.analyze(f)
        self.assertTrue(r['sentinel_ok']); self.assertFalse(r['immediate_complete']); self.assertFalse(r['same_call_seq']); self.assertFalse(r['tagC_ok'])
if __name__=='__main__': unittest.main()
