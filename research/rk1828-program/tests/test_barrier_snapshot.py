import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_barrier_snapshot as b
MODEL=os.path.join(os.path.dirname(__file__),'..','results','2026-11-25-multicore-fit','core2-3op','target','model.rknn')
@unittest.skipUnless(os.path.exists(MODEL),'core2 model not available')
class BarrierSnapshotBuildTest(unittest.TestCase):
 def test_build_layout(self):
  with tempfile.TemporaryDirectory() as d:
   out=os.path.join(d,'x.rknn'); r=b.build(MODEL,out)
   self.assertTrue(os.path.exists(out))
   self.assertEqual(r['hook_bytes']['entry'],'6f001079')
   self.assertEqual(r['hook_bytes']['exit'],'6f00d074')
   self.assertEqual(r['hook_bytes']['report'],'6f105070')
   self.assertEqual(r['read_words'],15)
   self.assertEqual([hex(x) for x in [b.ENTRY_CAVE,b.EXIT_CAVE,b.FINAL_CAVE,b.SCRATCH]],['0xbe20','0xbf00','0xc100','0xc800'])
if __name__=='__main__': unittest.main()
