import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_binding_probe_runner as r


def save_words(path, words):
    halves = []
    for w in words:
        halves += [w & 0xffff, (w >> 16) & 0xffff]
    np.save(path, np.asarray(halves, dtype=np.uint16).view(np.float16))


class DecodeTest(unittest.TestCase):
    def test_marker_at_nonzero_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            save_words(p, [0] * 64 + [0x0cd000, 0x0d0000, 2])
            rec = r.decode(p, 2)
            self.assertEqual(rec['record']['word_index'], 64)
            self.assertEqual(rec['record']['marker'], 2)
            self.assertEqual(rec['record']['io0'], '0x000cd000')
            self.assertEqual(rec['record']['io1'], '0x000d0000')

    def test_tag_record(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            words = [0] * 8 + [0x11110000, 0x22220000, 2, 1, 7, 3, 0xfeed0002]
            save_words(p, words)
            rec = r.decode(p, 2, 0xfeed0002)
            hit = rec['record']
            self.assertEqual(hit['kind'], 'tag')
            self.assertEqual(hit['word_index'], 8)
            self.assertEqual(hit['local_core_id'], 1)
            self.assertEqual(hit['ep_task_id'], 7)
            self.assertEqual(hit['core_mask'], 3)

    def test_wrong_marker_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            save_words(p, [0] * 8 + [0x11110000, 0x22220000, 2])
            self.assertIsNone(r.decode(p, 1)['record'])


    def test_internal_record_and_end_tag(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            tag, end = 0x3c003c02, 0xc3ffc3fd
            words = [0x11110000, 0x22220000, 2, 1, 7, 3, tag,
                     0x00001000, 0x20000000, 0x30000000, end]
            save_words(p, [0] * 5 + words)
            rec = r.decode(p, 2, tag, 11, end)
            hit = rec['record']
            self.assertIsNotNone(hit)
            self.assertEqual(hit['record_words'], 11)
            self.assertEqual(hit['const_addr_low'], '0x00001000')
            self.assertEqual(hit['internal_addr0_low'], '0x20000000')
            self.assertEqual(hit['internal_addr1_low'], '0x30000000')
            self.assertEqual(hit['end_tag'], '0xc3ffc3fd')
            self.assertTrue(rec['record_finite'])

    def test_wrong_end_tag_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            tag, end = 0x3c003c02, 0xc3ffc3fd
            words = [0x11110000, 0x22220000, 2, 1, 7, 3, tag,
                     0x00001000, 0x20000000, 0x30000000, end]
            save_words(p, words)
            self.assertIsNone(r.decode(p, 2, tag, 11, 0xdeadbeef)['record'])

    def test_wrong_tag_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            # A valid old-style marker record must not satisfy a requested tag.
            save_words(p, [0x11110000, 0x22220000, 2])
            rec = r.decode(p, 2, 0x3c003c02)
            self.assertEqual(rec['hits'], [])
            self.assertIsNone(rec['record'])

    def test_truncated_tag_record_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            # Tag word present but record has only six words (no room for tag).
            save_words(p, [0x11110000, 0x22220000, 2, 1, 7, 3])
            rec = r.decode(p, 2, 0x3c003c02)
            self.assertIsNone(rec['record'])

    def test_nonfinite_tag_record_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.npy')
            # 0xfe00 is a negative NaN halfword in io0's high half.
            save_words(p, [0x1111fe00, 0x22220000, 2, 1, 7, 3, 0x3c003c02])
            rec = r.decode(p, 2, 0x3c003c02)
            self.assertIsNotNone(rec['record'])
            self.assertFalse(rec['record_finite'])
            self.assertTrue(rec['record_nonfinite_halfwords'])

    def test_acceptance_rejects_wrong_shape_and_tag(self):
        good0 = {'shape': [1, 16, 16, 16], 'record_finite': True,
                 'record': {'kind': 'tag', 'tag': '0x3c003c01', 'marker': 1}}
        good1 = {'shape': [1, 16, 16, 16], 'record_finite': True,
                 'record': {'kind': 'tag', 'tag': '0x3c003c02', 'marker': 2}}
        rec = {'verdict': 'PASS', 'health_before': {'ok': True}, 'health_after': {'ok': True}}
        ok, checks = r.acceptance(0, True, rec, True, True, good0, good1,
                                  1, 2, 0x3c003c01, 0x3c003c02,
                                  (1, 16, 16, 16))
        self.assertTrue(ok, checks)
        bad1 = dict(good1); bad1['shape'] = [1, 14]
        ok, checks = r.acceptance(0, True, rec, True, True, good0, bad1,
                                  1, 2, 0x3c003c01, 0x3c003c02,
                                  (1, 16, 16, 16))
        self.assertFalse(ok)
        self.assertFalse(checks['shape1_ok'])
        bad2 = dict(good1); bad2['record'] = {'kind': 'tag', 'tag': '0x3c003c01', 'marker': 2}
        ok, checks = r.acceptance(0, True, rec, True, True, good0, bad2,
                                  1, 2, 0x3c003c01, 0x3c003c02,
                                  (1, 16, 16, 16))
        self.assertFalse(ok)
        self.assertFalse(checks['tag1_ok'])


if __name__ == '__main__':
    unittest.main()


class ProbeVerifyTest(unittest.TestCase):
    def test_r6_final_bytes(self):
        import rk1828_task_binding_probe as p
        model = os.path.join(os.path.dirname(__file__), '..', 'results',
                             '2026-11-27-task-path-r6-observation', 'binding-probe-r6.rknn')
        if not os.path.exists(model):
            self.skipTest('r6 candidate absent')
        # Verify each patched source model; the merged container only concatenates them.
        for name, task in (('g1-probe-r6.rknn', 1), ('g2-probe-r6.rknn', 2)):
            v = p.verify_patched(os.path.join(os.path.dirname(model), name), task)
            self.assertTrue(v['checks']['all'], v)

    def test_r6b_final_bytes(self):
        import rk1828_task_binding_probe as p
        root = os.path.join(os.path.dirname(__file__), '..', 'results',
                            '2026-11-27-internal-address-r6b')
        if not os.path.exists(root):
            self.skipTest('r6b candidate absent')
        for name, task in (('g1-probe-r6b.rknn', 1), ('g2-probe-r6b.rknn', 2)):
            v = p.verify_patched(os.path.join(root, name), task, record_internal=True)
            self.assertTrue(v['checks']['all'], v)
            self.assertEqual(v['record_words'], 11)
