import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_multicore_layout as ml
import rk1828_multicore_bindings as mb

BASE = os.path.join(os.path.dirname(__file__), '..', 'results', '2026-11-25-multicore-fit', 'core2-3op')
MODEL = os.path.join(BASE, 'target', 'model.rknn')
WEIGHT = os.path.join(BASE, 'target', 'model.weight')

@unittest.skipUnless(os.path.exists(MODEL) and os.path.exists(WEIGHT), 'core2 fit model not available')
class MultiCoreBindingsTest(unittest.TestCase):
    def test_per_core_segments(self):
        r = mb.build(ml.parse(MODEL), MODEL, WEIGHT)
        c = r['checks']
        self.assertTrue(c['segment_count_matches_tasks'])
        self.assertTrue(c['command_sum_matches'])
        self.assertTrue(c['segments_match_command_alloc'])
        self.assertTrue(c['all_entries_inside_segments'])
        self.assertTrue(c['local_entries_equal'])
        self.assertEqual(c['command_alloc_sum'], 264192)
        self.assertEqual([b['plan_core'] for b in r['bindings']], [0, 1])
        b0, b1 = r['bindings']
        self.assertEqual(b0['segment_file_range'], [0x0dc8, 0x223c8])
        self.assertEqual(b1['segment_file_range'], [0x223c8, 0x415c8])
        self.assertEqual(b0['local_entry_nnrv_relative'], 0xa100)
        self.assertEqual(b1['local_entry_nnrv_relative'], 0xa100)
        self.assertEqual(b0['local_exec_params_nnrv_relative'], 0x60)
        self.assertEqual(b1['local_exec_params_nnrv_relative'], 0x60)
        self.assertEqual(b0['entry_file_offset'], 0x0dc8 + 0xa100)
        self.assertEqual(b1['entry_file_offset'], 0x223c8 + 0xa100)
        self.assertEqual(b0['command_bytes_available_from_entry'], 95488)
        self.assertEqual(b1['command_bytes_available_from_entry'], 86272)
        self.assertEqual(b0['weight_payload_range'], [512, 10752])
        self.assertEqual(b1['weight_payload_range'], [11264, 16896])

if __name__ == '__main__': unittest.main()
