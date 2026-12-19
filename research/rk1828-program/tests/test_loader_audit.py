import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_loader_audit as la
FW = '/home/maoyu/rk1828-build/pkg/root_m2/usr/lib/firmware/rknn3_rk1820.img'
@unittest.skipUnless(os.path.exists(FW), 'vendor firmware not available')
class LoaderAuditTest(unittest.TestCase):
    def test_loader_strings(self):
        r = la.audit(FW)
        self.assertGreaterEqual(r['counts']['command_load'], 10)
        self.assertGreaterEqual(r['counts']['relocation_elf'], 10)
        self.assertEqual(r['counts']['patch_config_false_positive'], 3)
        self.assertTrue(any('Loading command for core' in s for s in r['strings']['command_load']))

if __name__ == '__main__': unittest.main()
