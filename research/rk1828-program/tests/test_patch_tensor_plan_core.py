import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_patch_tensor_plan_core as p
import rk1828_task_path_static as tps

HERE=os.path.dirname(__file__); ROOT=os.path.dirname(HERE)
SRC=os.path.join(ROOT,'results','2026-11-27-internal-address-r6b','binding-probe-r6b.rknn')
REF=os.path.join(ROOT,'results','2026-11-25-multicore-fit','core2-3op','target','model.rknn')
FW='/home/maoyu/rk1828-build/pkg/root_m2/usr/lib/rknn3_rk1820.img'

@unittest.skipUnless(os.path.exists(SRC), 'r6b candidate absent')
class PatchTest(unittest.TestCase):
    def test_only_plan_core_changes(self):
        with tempfile.TemporaryDirectory() as d:
            out=os.path.join(d,'r7.rknn'); js=os.path.join(d,'b.json')
            old=sys.argv
            try:
                sys.argv=['x','--model',SRC,'--out',out,'--tensor-index','4','--plan-core','1','--json',js]
                self.assertEqual(p.main(),0)
            finally:
                sys.argv=old
            with open(js) as f:
                rec=json.load(f)
            self.assertEqual(rec['semantic_diffs'],[["/compute_graphs/0/tensors/4/plan_core",0,1]])
            self.assertTrue(rec['only_target_semantic_field_changed'])
            self.assertTrue(rec['fbs_size_preserved'])
            self.assertTrue(rec['table_object_bounds_valid'])
            if os.path.exists(REF) and os.path.exists(FW):
                a=tps.audit(out,REF,FW)
                self.assertTrue(a['checks']['internal_plan_core_matches_task'])
                self.assertFalse(a['checks']['tensor_names_unique'])
                self.assertFalse(a['checks']['internal_tensors_unique'])

    def test_table_bounds_rejects_corrupted_slot(self):
        import shutil, struct
        with tempfile.TemporaryDirectory() as d:
            out=os.path.join(d,'r7.rknn'); js=os.path.join(d,'b.json')
            old=sys.argv
            try:
                sys.argv=['x','--model',SRC,'--out',out,'--tensor-index','4','--plan-core','1','--json',js]
                self.assertEqual(p.main(),0)
            finally:
                sys.argv=old
            data=bytearray(open(out,'rb').read())
            # Corrupt one tensor table: point a present scalar field outside object_size.
            import rk1828_min_container as mc
            from rknn.fbs.SubModel import SubModel
            lay=mc.top_layout_parse(data); s=SubModel.GetRootAs(bytes(data),lay['sub_fbs_offset'])
            t=s.ComputeGraphs(0).Tensors(0); tab=t._tab; pos=tab.Pos
            vt=pos-struct.unpack_from('<i',data,pos)[0]
            struct.pack_into('<H',data,vt+4,0xffff)  # field 0 offset beyond object
            b=p.table_bounds(bytes(data),lay['sub_fbs_offset'])
            self.assertFalse(b['ok'])

if __name__=='__main__': unittest.main()
