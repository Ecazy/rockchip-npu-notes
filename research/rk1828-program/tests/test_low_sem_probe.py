import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_low_sem_probe as p

class LowSemDecodeTest(unittest.TestCase):
    def test_fp16_bit_pattern_roundtrip(self):
        words = [0x00030067, 0x00000008, 0x00030067 | 8,
                 0x00030067 | 24, 0x00030067 & ~0x18,
                 0x00030067, 0x00030067 | 2, 0x00030067 | 6,
                 0x00000018, 0x00000000]
        halves = []
        for w in words:
            halves += [w & 0xffff, (w >> 16) & 0xffff]
        # Simulate the host path: FP16 tensor -> FP32 npy -> decoder.
        arr = np.array(halves, dtype=np.uint16).view(np.float16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'out.npy'); np.save(f, arr)
            r = p.analyze(f)
        self.assertEqual([int(x, 16) for x in r['words']], words)
        self.assertEqual(r['unreliable_words'], [])

    def test_nonfinite_negative_sign_is_unreliable(self):
        words = [0x00030067] * 10
        h = []
        for w in words: h += [w & 0xffff, (w >> 16) & 0xffff]
        h[4:6] = [0xfc00, 0xfe00]  # -Inf / -NaN
        a = np.array(h, dtype=np.uint16).view(np.float16).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'o.npy'); np.save(f, a); r = p.analyze(f)
        self.assertEqual(r['unreliable_words'], [2])
    def test_short_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, 'short.npy'); np.save(f, np.zeros(10, dtype=np.float32))
            with self.assertRaises(SystemExit):
                p.analyze(f)

if __name__ == '__main__': unittest.main()
