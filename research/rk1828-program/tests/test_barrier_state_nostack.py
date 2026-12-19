import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_barrier_state_nostack as s

def make(words):
    h=[]
    for w in words: h += [w&0xffff,(w>>16)&0xffff]
    return np.array(h,dtype=np.uint16).view(np.float16).astype(np.float32)
class StateDecodeTest(unittest.TestCase):
    def test_paired_valid(self):
        words=[1,0x11,0x22,0x33,0x44,0x55,1,0xCAFE0001,0x66,0x77,0x88,0x99,0xAA,1,0xCAFE0002,1]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(words)); r=s.analyze(f)
        self.assertTrue(r['exit_valid']); self.assertTrue(r['tags_ok']); self.assertEqual(r['unreliable_words'],[])
    def test_unpaired_entry_invalid(self):
        words=[2,0x11,0x22,0x33,0x44,0x55,2,0xCAFE0001,0x66,0x77,0x88,0x99,0xAA,1,0xCAFE0002,0]
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,make(words)); r=s.analyze(f)
        self.assertFalse(r['exit_valid']); self.assertTrue(r['tags_ok'])
if __name__=='__main__': unittest.main()
