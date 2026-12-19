import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_low_neighborhood as n

class LowNeighborhoodDecodeTest(unittest.TestCase):
    def test_16_words_roundtrip(self):
        words = [0x00802303, 0x00030067] + [0x10000000 + 4*i for i in range(14)]
        h = []
        for w in words: h += [w & 0xffff, (w >> 16) & 0xffff]
        a = np.array(h, dtype=np.uint16).view(np.float16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'o.npy'); np.save(f, a); r = n.analyze(f)
        self.assertEqual([int(x, 16) for x in r['words']], words)
        self.assertEqual(r['unreliable_words'], [])
    def test_nonfinite_both_signs_are_unreliable(self):
        # 16 words; make both halves of word 3 non-finite in both signs.
        words = [0x00802303, 0x00030067] + [0x10000000 + 4*i for i in range(14)]
        h = []
        for w in words: h += [w & 0xffff, (w >> 16) & 0xffff]
        h[6:8] = [0x7c00, 0xfc00]   # +Inf / -Inf
        h[8:10] = [0x7e00, 0xfe00]  # +NaN / -NaN
        a = np.array(h, dtype=np.uint16).view(np.float16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'o.npy'); np.save(f, a); r = n.analyze(f)
        self.assertEqual(r['unreliable_words'], [3, 4])
    def test_short_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 's.npy'); np.save(f, np.zeros(20, dtype=np.float32))
            with self.assertRaises(SystemExit): n.analyze(f)

if __name__ == '__main__': unittest.main()
