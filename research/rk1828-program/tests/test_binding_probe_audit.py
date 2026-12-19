import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_binding_probe_audit as a


def save(path, words):
    h = []
    for w in words:
        h += [w & 0xffff, (w >> 16) & 0xffff]
    np.save(path, np.asarray(h, dtype=np.uint16).view(np.float16))


class AuditTest(unittest.TestCase):
    def test_both_markers_any_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p0, p1 = os.path.join(d, '0.npy'), os.path.join(d, '1.npy')
            save(p0, [0x0cd000, 0x0d0000, 1] + [0] * 100)
            save(p1, [0] * 100 + [0x0cd000, 0x0d0000, 2] + [0] * 20)
            rec = a.audit(p0, p1)
            self.assertEqual(rec['verdict'], 'BOTH_MARKERS_FOUND')
            self.assertEqual(rec['out1_hits'][0]['byte_offset'], 400)

    def test_missing_marker(self):
        with tempfile.TemporaryDirectory() as d:
            p0, p1 = os.path.join(d, '0.npy'), os.path.join(d, '1.npy')
            save(p0, [0x0cd000, 0x0d0000, 1])
            save(p1, [0] * 20)
            rec = a.audit(p0, p1)
            self.assertEqual(rec['verdict'], 'MARKER_MISSING')
            self.assertFalse(rec['out1_marker_found'])


if __name__ == '__main__':
    unittest.main()
