"""Prevent burst defaults from being mistaken for separate CNA task pointers."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools"))
from rk1828_plan_fields import effective_at_kicks, flatten

CNA70, CNA74, KICK = 0xFFF01070, 0xFFF01074, 0xFFF00808


def write(addr, value):
    return {"kind": "w", "addr": addr, "value": value}


class EffectiveFieldsTests(unittest.TestCase):
    def test_defaults_are_overwritten_in_both_groups(self):
        trace = []
        for _ in range(2):
            trace += [{"kind": "v", "addr": CNA70, "words": [0, 0]},
                      write(CNA70, 0x2220000), write(CNA74, 0x2220200),
                      write(KICK, 13)]
        self.assertEqual(flatten(trace)[CNA74], [0, 0x2220200, 0, 0x2220200])
        snapshots = effective_at_kicks(trace, [CNA70, CNA74])
        self.assertEqual([s["fields"][CNA74]["value"] for s in snapshots],
                         [0x2220200, 0x2220200])
        self.assertEqual(snapshots[0]["fields"][CNA74]["writer_events"], [2])

    def test_registers_persist_and_unwritten_fields_stay_unknown(self):
        snapshots = effective_at_kicks([write(CNA70, 123), write(KICK, 13),
                                       {"kind": "poll"}, write(KICK, 24)], [CNA70, CNA74])
        for snapshot in snapshots:
            self.assertEqual(snapshot["fields"][CNA70]["value"], 123)
            self.assertIsNone(snapshot["fields"][CNA74]["value"])

    def test_partial_writes_reconstruct_bytes(self):
        trace = [write(CNA74, -1),
                 {"kind": "v16", "addr": CNA74, "words": [0x1234]},
                 {"kind": "v8", "addr": CNA74 + 3, "words": [0x56]}, write(KICK, 13)]
        field = effective_at_kicks(trace, [CNA74])[0]["fields"][CNA74]
        self.assertEqual(field["value"], 0x56FF1234)
        self.assertEqual(field["writer_events"], [0, 1, 2])

    def test_partial_uninitialized_word_is_unknown(self):
        trace = [{"kind": "v16", "addr": CNA74, "words": [512]}, write(KICK, 13)]
        self.assertIsNone(effective_at_kicks(trace, [CNA74])[0]["fields"][CNA74]["value"])

    def test_vector_kick_and_unsigned_word(self):
        trace = [write(CNA74, -1), {"kind": "v", "addr": KICK, "words": [13]}]
        snapshot = effective_at_kicks(trace, [CNA74])[0]
        self.assertEqual(snapshot["kick"], 13)
        self.assertEqual(snapshot["fields"][CNA74]["value"], 0xFFFFFFFF)


if __name__ == "__main__":
    unittest.main()
