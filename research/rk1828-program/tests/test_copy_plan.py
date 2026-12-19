from pathlib import Path
import sys,unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import rk1828_copy_plan as own


class CopyPlanTests(unittest.TestCase):
    def test_crop_addresses_are_byte_offsets_from_runtime_buffers(self):
        rect=own.CopyRect(height=7,width=5,src_y=3,src_x=2,dst_y=8,dst_x=6)
        words={event['addr']:event for event in own.local_plan(rect) if event['kind']=='w'}
        self.assertEqual(words[0xfff05054]['src'],dict(slot='io_addr0',addend=1408))
        self.assertEqual(words[0xfff04030]['src'],dict(slot='io_addr1',addend=3776))
        self.assertEqual(words[0xfff05030]['value'],0x00060004)

    def test_local_plan_never_selects_remote_ddma_windows(self):
        events=own.local_plan(own.CopyRect())
        self.assertFalse(any(e.get('addr') in [0xfff02444,0xfff02448] for e in events))
        self.assertEqual([e['value'] for e in events if e.get('addr')==0xfff00808],[24])

    def test_out_of_surface_and_multi_tile_geometry_are_rejected(self):
        for args in [dict(width=15),dict(src_y=-1),dict(dst_y=1),dict(src_h=70000,dst_h=70000,height=70000)]:
            with self.assertRaises(ValueError):own.CopyRect(**args)

    def test_bad_masked_addresses_are_rejected(self):
        for addr in [0,0x40000000,0x02220002,0x3fffff00]:
            with self.assertRaises(ValueError):own.local_plan(own.CopyRect(),src=addr)


if __name__=='__main__':unittest.main()
