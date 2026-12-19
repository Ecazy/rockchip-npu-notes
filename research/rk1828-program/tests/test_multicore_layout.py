import unittest, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_multicore_layout as ml

MODEL = os.path.join(os.path.dirname(__file__), '..', 'results', '2026-11-25-multicore-fit', 'core2-3op', 'target', 'model.rknn')

@unittest.skipUnless(os.path.exists(MODEL), 'core2 fit model not available')
class MultiCoreLayoutTest(unittest.TestCase):
    def test_two_tasks_two_cores(self):
        r = ml.parse(MODEL)
        d = r['derived']
        self.assertEqual(d['task_count'], 2)
        self.assertEqual(d['plan_cores'], [0, 1])
        self.assertEqual(r['submodel']['npu_per_vrv'], 2)
        self.assertTrue(d['command_size_matches_submodel'])
        self.assertEqual(r['header']['hardware']['target'], 'p1')
        self.assertEqual(r['header']['hardware']['npu'], 2)
        ti = r['header']['io'][0]['inputs'][0]
        to = r['header']['io'][0]['outputs'][0]
        self.assertEqual((ti['name'], ti['qtype'], ti['qmethod']), ('input', 'float16', ''))
        self.assertEqual((to['name'], to['qtype'], to['qmethod']), ('output', 'float16', ''))
        self.assertEqual([x['core'] for x in d['core_entry_chain']], [0, 1])
        c0, c1 = d['core_entry_chain']
        self.assertEqual(c0['entry_nnrv_relative'], 0xA100)
        self.assertEqual(c0['entry_image_relative'], 0xA110)
        self.assertEqual(c0['entry_file_offset'], r['header']['sub_base'] + 0xA110)
        self.assertEqual(c1['entry_nnrv_relative'], 0x2B700)
        self.assertEqual(c1['entry_image_relative'], 0x2B710)
        self.assertEqual(c1['entry_file_offset'], r['header']['sub_base'] + 0x2B710)
        self.assertEqual(c0['first_insn_hex'], 'b722f0ff')
        self.assertEqual(c1['first_insn_hex'], 'b722f0ff')
        self.assertEqual(c1['entry_nnrv_relative'], c0['entry_nnrv_relative'] + d['command_sizes'][0])
        self.assertEqual(c1['entry_image_relative'], c0['entry_image_relative'] + d['command_sizes'][0])

if __name__ == '__main__':
    unittest.main()
