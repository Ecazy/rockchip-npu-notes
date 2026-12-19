import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_loaded_code_probe as p

class LoadedCodeDecodeTest(unittest.TestCase):
    def test_8_word_roundtrip(self):
        words=[0x00402303,0x06602823,0x01c02023,0x0002e83,0x00c02223,0x01d02023,0x0002e83,0x100006f]
        h=[]
        for w in words: h += [w&0xffff,(w>>16)&0xffff]
        a=np.array(h,dtype=np.uint16).view(np.float16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,a); r=p.analyze(f)
        self.assertEqual([int(x,16) for x in r['words']],words)
        self.assertEqual(r['unreliable_words'],[])
    def test_nonfinite(self):
        words=[0]*8; h=[]
        for w in words: h += [w&0xffff,(w>>16)&0xffff]
        h[0]=0xfc00; a=np.array(h,dtype=np.uint16).view(np.float16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            f=os.path.join(d,'o.npy'); np.save(f,a); r=p.analyze(f)
        self.assertEqual(r['unreliable_words'],[0])

if __name__=='__main__': unittest.main()
