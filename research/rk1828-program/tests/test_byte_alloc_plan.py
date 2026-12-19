"""Byte-level plan rewrite (goal phases 1-4, C-495)."""
import copy
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
import rk1828_byte_alloc_plan as ba  # noqa: E402
import rk1828_lifetimes as lt  # noqa: E402

B = 0x200


def inst(write_base=None, read_bases=(), rows=0x100, gap=0):
    ev = []
    if write_base is not None:
        ev.append({"kind": "w", "addr": 0xFFF04038, "value": rows})
        ev.append({"kind": "w", "addr": 0xFFF04024, "value": 0xFF})
        ev.append({"kind": "w", "addr": 0xFFF04030, "value": 0,
                   "src": {"slot": "internal_addr", "addend": write_base}})
    for b in read_bases:
        ev.append({"kind": "w", "addr": 0xFFF05054, "value": 0,
                   "src": {"slot": "internal_addr", "addend": b}})
    ev.append({"kind": "w", "addr": 0xFFF00808, "value": 1})
    return ev


def plan_of(*insts):
    trace = []
    for i in insts:
        trace.extend(i)
    return {"fuse": {"n_nodes": len(insts)}, "trace": trace}


class Rewrite(unittest.TestCase):
    def test_offsets_are_remapped_and_liveness_preserved(self):
        plan = plan_of(inst(0x0), inst(0x200, [0x0]), inst(None, [0x200]))
        out, rep = ba.rewrite(plan, mode="tensors", bytes_per_tensor=B, margin=0)
        self.assertEqual(rep["peak_bytes"], 2 * B)
        new_tensors, unmatched = lt.analyse(out["trace"], B)
        self.assertEqual(unmatched, [])
        self.assertEqual(len(new_tensors), 2)
        self.assertEqual(out["fuse"]["internal_size"], 2 * B)

    def test_idempotent_peak(self):
        plan = plan_of(inst(0x0), inst(0x200, [0x0]), inst(0x400, [0x200]))
        out, rep = ba.rewrite(plan, mode="tensors", bytes_per_tensor=B, margin=0)
        _out2, rep2 = ba.rewrite(copy.deepcopy(out), mode="tensors", bytes_per_tensor=B, margin=0)
        self.assertEqual(rep2["peak_bytes"], rep["peak_bytes"])

    def test_read_outside_every_tensor_is_refused(self):
        plan = plan_of(inst(0x0), inst(None, [0x9000]))
        with self.assertRaises(SystemExit):
            ba.rewrite(plan, mode="tensors", bytes_per_tensor=B)


if __name__ == "__main__":
    unittest.main()

class TimeAwareRewrite(unittest.TestCase):
    """C-501: the rewrite must refuse an access that predates the buffer it would map through."""

    def test_read_before_create_is_refused(self):
        plan = plan_of(inst(None, [0x200]), inst(None, []), inst(0x0))
        with self.assertRaises(SystemExit):
            ba.rewrite(plan, "bases", 0x400)

    def test_two_independent_buffers_stay_apart(self):
        # A is written again at instance 4 while B (written at 2) is still live until 5
        plan = plan_of(inst(0x0), inst(None, [0x0]), inst(0x400), inst(None, []),
                       inst(0x0), inst(None, [0x400]))
        _out, rep = ba.rewrite(plan, "bases", 0x200)
        offsets = list(rep["new_base"].values())
        self.assertEqual(len(offsets), 2)
        self.assertNotEqual(offsets[0], offsets[1], "distinct buffers collapsed onto one address")


if __name__ == "__main__":
    unittest.main()
