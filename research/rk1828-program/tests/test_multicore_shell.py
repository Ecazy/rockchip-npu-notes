import json, os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_build_multicore_shell as sh
import rk1828_min_container as mc
import rknn.fbs.Header as H, rknn.fbs.SubModel as SM

MODEL = os.path.join(os.path.dirname(__file__), '..', 'results', '2026-11-25-multicore-fit', 'core2-3op', 'target', 'model.rknn')

@unittest.skipUnless(os.path.exists(MODEL), 'core2 fit model not available')
class MultiCoreShellTest(unittest.TestCase):
    def test_shell_keeps_two_task_metadata(self):
        d = open(MODEL,'rb').read(); lay = mc.top_layout_parse(d)
        hdr = sh.normalize_bytes(mc.dump_header(H.Header.GetRootAs(d, 0x50)))
        sm = sh.normalize_bytes(mc.dump_submodel(SM.SubModel.GetRootAs(d, lay['sub_fbs_offset'])))
        out = sh.mc.make_container(sh.build_header(hdr), sh.build_submodel(sm),
                                   d[lay['network_offset']:lay['network_offset']+lay['command_size']],
                                   header_fbs_size=lay['header_size'], sub_fbs_size=lay['sub_fbs_size'])[0]
        l2 = mc.top_layout_parse(out)
        sm2 = sh.normalize_bytes(mc.dump_submodel(SM.SubModel.GetRootAs(out, l2['sub_fbs_offset'])))
        self.assertEqual(len(sm2['compute_graphs'][0]['tasks']), 2)
        self.assertEqual([t['plan_core'] for t in sm2['compute_graphs'][0]['tasks']], [0,1])
        self.assertEqual(sm2['npu_per_vrv'], 2)
        self.assertEqual(sh.mc.normalize_command_sizes(sm), sh.mc.normalize_command_sizes(sm2))

if __name__ == '__main__': unittest.main()
