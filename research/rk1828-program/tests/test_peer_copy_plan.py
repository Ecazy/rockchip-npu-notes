import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from rk1828_copy_plan import CopyRect
from rk1828_peer_copy_plan import peer_read_plan


class PeerCopyPlanTests(unittest.TestCase):
    def test_read_window_tracks_source_domain_not_owner_domain(self):
        for source,owner,window in [(0,1,0x04000000),(1,0,0x04400000)]:
            events=peer_read_plan(CopyRect(),source,owner)
            self.assertEqual([e['value'] for e in events if e.get('addr')==0xfff02444],[window])
            self.assertFalse(any(e.get('addr')==0xfff02448 for e in events))
            self.assertEqual(events[-2:],[dict(kind='w',addr=0xfff02404,value=0x2aaa4),dict(kind='w',addr=0xfff02408,value=0)])

    def test_equal_numeric_buffer_addresses_are_allowed_for_distinct_domains(self):
        events=peer_read_plan(CopyRect(),0,1,src=0x0d6200,dst=0x0d6200)
        addresses={e['addr']:e['value'] for e in events if e['kind']=='w'}
        self.assertEqual(addresses[0xfff05054],addresses[0xfff04030])
        self.assertEqual(addresses[0xfff00808],24)

    def test_unverified_core_pairs_are_rejected(self):
        for source,owner in [(0,0),(1,1),(2,0),(0,2),(False,1)]:
            with self.assertRaises(ValueError):peer_read_plan(CopyRect(),source,owner)


if __name__=='__main__':unittest.main()
