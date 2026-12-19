import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_barrier_hold as s
def make(words):
    h=[]
    for w in words: h += [w&0xffff,(w>>16)&0xffff]
    return np.array(h,dtype=np.uint16).view(np.float16).astype(np.float32)
class HoldTest(unittest.TestCase):
    def test_consistent(self):
        w=[0xA5C0DE01,3,0x802303,0x30067,3,3,1,0xCAFE000A,0x802303,0x30067,3,3,1,0xCAFE000B,3,1,3,1,0xCAFE000C,1,0x802303,0x30067,3,3,1,0xCAFE000D]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(w)); r=s.analyze(f)
        self.assertTrue(r['hold_consistent']); self.assertTrue(r['b2']['complete']); self.assertTrue(r['b']['complete'])
    def test_b_missing(self):
        w=[0xA5C0DE01,3,0x802303,0x30067,3,3,1,0xCAFE000A,0,0,0,0,0,0,3,1,0,0,0xCAFE000C,1,0,0,0,0,0,0]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(w)); r=s.analyze(f)
        self.assertFalse(r['b']['complete']); self.assertFalse(r['b2']['complete']); self.assertFalse(r['hold_consistent'])
if __name__=='__main__': unittest.main()
