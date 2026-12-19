"""Static interval allocator (goal phase 1, C-490)."""
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
import rk1828_interval_alloc as ia  # noqa: E402

TENSOR = 576 * 280 * 2


class Placements(unittest.TestCase):
    def test_disjoint_lifetimes_share_one_range(self):
        rec = ia.allocate([{"name": "a", "bytes": TENSOR, "live": [0, 1]},
                           {"name": "b", "bytes": TENSOR, "live": [2, 3]}])
        self.assertEqual(rec["peak_bytes"], TENSOR)
        self.assertEqual(rec["offsets"]["a"], rec["offsets"]["b"])

    def test_overlapping_lifetimes_never_overlap(self):
        tensors = [{"name": "a", "bytes": TENSOR, "live": [0, 5]},
                   {"name": "b", "bytes": TENSOR // 2, "live": [1, 3]},
                   {"name": "c", "bytes": TENSOR // 4, "live": [2, 6]}]
        rec = ia.allocate(tensors)
        ranges = [(s, e, nm) for s, e, nm in rec["ranges"]]
        for i in range(len(ranges)):
            for j in range(i + 1, len(ranges)):
                (s1, e1, n1), (s2, e2, n2) = ranges[i], ranges[j]
                live1 = [t["live"] for t in tensors if t["name"] == n1][0]
                live2 = [t["live"] for t in tensors if t["name"] == n2][0]
                if not (live1[1] < live2[0] or live2[1] < live1[0]):
                    self.assertTrue(e1 <= s2 or e2 <= s1, "%s and %s overlap in bytes" % (n1, n2))

    def test_offsets_are_aligned(self):
        tensors = [{"name": "a", "bytes": 8960, "live": [0, 2]},
                   {"name": "b", "bytes": 156800, "live": [1, 3]},
                   {"name": "c", "bytes": 322560, "live": [2, 4]}]
        rec = ia.allocate(tensors, alignment=512)
        for nm, off in rec["offsets"].items():
            self.assertEqual(off % 512, 0, nm)

    def test_inverted_live_range_is_rejected(self):
        with self.assertRaises(SystemExit):
            ia.allocate([{"name": "x", "bytes": 512, "live": [3, 1]}])


class NeverWorseThanWholeSlots(unittest.TestCase):
    """Byte-level allocation must not lose to one fixed slot per live tensor (C-490)."""

    CASES = {
        "chain_uniform": [{"name": "y%d" % i, "bytes": TENSOR, "live": [i, i + 1]} for i in range(8)],
        "layer_phase_serial": [
            {"name": "ae", "bytes": 322560, "live": [0, 3]}, {"name": "as8", "bytes": 322560, "live": [3, 4]},
            {"name": "apv", "bytes": 322560, "live": [4, 5]}, {"name": "attn", "bytes": 156800, "live": [5, 6]},
            {"name": "rsqrt", "bytes": 8960, "live": [6, 7]}, {"name": "gate", "bytes": 322560, "live": [7, 8]},
            {"name": "up", "bytes": 322560, "live": [7, 8]}, {"name": "fu", "bytes": 322560, "live": [8, 9]},
            {"name": "dn", "bytes": 322560, "live": [9, 10]}],
        "mixed_alive_together": [
            {"name": "qk", "bytes": 156800, "live": [0, 4]}, {"name": "pv", "bytes": 156800, "live": [0, 4]},
            {"name": "rsqrt", "bytes": 8960, "live": [0, 4]}, {"name": "mask", "bytes": 8960, "live": [0, 4]},
            {"name": "attn", "bytes": 156800, "live": [0, 4]}],
    }

    def test_never_worse(self):
        for label, tensors in self.CASES.items():
            rec = ia.allocate(tensors)
            slot_peak, _live = ia.whole_slot_peak(tensors)
            self.assertLessEqual(rec["peak_bytes"], slot_peak, label)

    def test_mixed_sizes_alive_together_gain(self):
        tensors = self.CASES["mixed_alive_together"]
        rec = ia.allocate(tensors)
        slot_peak, _live = ia.whole_slot_peak(tensors)
        self.assertGreater(slot_peak / rec["peak_bytes"], 1.5)


if __name__ == "__main__":
    unittest.main()
