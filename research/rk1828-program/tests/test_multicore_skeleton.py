import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_multicore_layout as ml
import rk1828_multicore_skeleton as skel

MODEL = os.path.join(os.path.dirname(__file__), '..', 'results', '2026-11-25-multicore-fit', 'core2-3op', 'target', 'model.rknn')

@unittest.skipUnless(os.path.exists(MODEL), 'core2 fit model not available')
class MultiCoreSkeletonTest(unittest.TestCase):
    def test_skeleton_binds_two_cores(self):
        layout = ml.parse(MODEL)
        s = skel.build(layout)
        self.assertFalse(s['executable'])
        self.assertEqual([t['plan_core'] for t in s['tasks']], [0, 1])
        self.assertEqual(s['tasks'][1]['entry_nnrv_relative'], 0x2b700)
        self.assertEqual(s['tasks'][1]['entry_image_relative'], 0x2b710)
        self.assertEqual(s['tasks'][0]['command_range_in_core'], [0, 136704])
        self.assertEqual(s['tasks'][1]['command_range_in_core'], [0, 127488])
        self.assertEqual(s['checks']['expected_command_sum'], 264192)
        self.assertEqual(s['header']['hardware']['target'], 'p1')
        ti = s['header']['io'][0]['inputs'][0]
        self.assertEqual((ti['name'], ti['qtype'], ti['qmethod']), ('input', 'float16', ''))
        self.assertNotIn("b'", json.dumps(s))

if __name__ == '__main__':
    unittest.main()
