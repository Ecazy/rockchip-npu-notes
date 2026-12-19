"""Lifetime analysis (goal phase 3, C-494)."""
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
import rk1828_lifetimes as lt  # noqa: E402


def inst(write_base=None, read_bases=(), rows=0x100, gap=0):
    """One trace instance: optional internal output write, then reads, then a kick."""
    ev = []
    if write_base is not None:
        ev.append({"kind": "w", "addr": 0xFFF04030, "value": 0,
                   "src": {"slot": "internal_addr", "addend": write_base}})
    for b in read_bases:
        ev.append({"kind": "w", "addr": 0xFFF05054, "value": 0,
                   "src": {"slot": "internal_addr", "addend": b}})
    ev.append({"kind": "w", "addr": 0xFFF00808, "value": 1})
    return ev


class LifetimeAnalysis(unittest.TestCase):
    def test_basic_ownership_and_liveness(self):
        trace = inst(0x0) + inst(0x200, [0x0]) + inst(0x400, [0x200])
        tensors, unmatched = lt.analyse(trace, 0x200)
        self.assertEqual(unmatched, [])
        self.assertEqual(len(tensors), 3)
        by_base = {t["base"]: t for t in tensors}
        self.assertEqual(by_base[0x0]["live"], [0, 1])
        self.assertEqual(by_base[0x200]["live"], [1, 2])
        self.assertEqual(by_base[0x400]["live"], [2, 2])

    def test_overlapping_bases_resolve_to_the_most_recent_writer(self):
        # the generator parks a staging tensor 0x200 into an existing slot, so both bases cover
        # the read at 0x300; the newest writer must own it.
        trace = inst(0x0) + inst(0x200, [0x0]) + inst(None, [0x300])
        tensors, unmatched = lt.analyse(trace, 0x400)
        self.assertEqual(unmatched, [])
        by_base = {t["base"]: t for t in tensors}
        self.assertIn(2, by_base[0x200]["readers"])     # the staging tensor owns the read
        self.assertNotIn(2, by_base[0x0]["readers"])

    def test_reads_outside_every_tensor_are_reported(self):
        trace = inst(0x0) + inst(None, [0x9000])
        _tensors, unmatched = lt.analyse(trace, 0x200)
        self.assertEqual(len(unmatched), 1)


if __name__ == "__main__":
    unittest.main()

class TimeAwareOwnership(unittest.TestCase):
    """C-501: a read can never belong to a buffer created later, and a buffer's live range must
    cover ALL of its writes."""

    def _trace(self, *insts):
        trace = []
        for i in insts:
            trace.extend(i)
        return trace

    def test_read_before_create_is_unmatched_not_inverted(self):
        trace = self._trace(inst(None, [0x200]), inst(None, []), inst(0x0))
        tensors, unmatched = lt.analyse(trace, 0x400)
        self.assertEqual(len(unmatched), 1)
        for t in tensors:
            self.assertLessEqual(t["live"][0], t["live"][1], t["name"])

    def test_later_write_extends_the_live_range(self):
        # A written at 0 and 4, read at 1; B written at 2, read at 5
        trace = self._trace(inst(0x0), inst(None, [0x0]), inst(0x400), inst(None, []),
                            inst(0x0), inst(None, [0x400]))
        tensors, unmatched = lt.analyse(trace, 0x200)
        self.assertEqual(unmatched, [])
        by_base = {t["base"]: t for t in tensors}
        self.assertEqual(by_base[0x0]["live"], [0, 4])
        self.assertEqual(by_base[0x400]["live"], [2, 5])


if __name__ == "__main__":
    unittest.main()
