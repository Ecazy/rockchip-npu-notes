"""Offline check for tools/rk1828_layer0_transfer_gen.py.

The claim is narrow and testable: every pure-transfer submission of the frozen layer plan is
reproduced field for field (address, value, src, kick) by our own emitter from
(schema, schedule parameters).  Skips without the frozen plan.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rk1828_layer0_transfer_gen as G

PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")


@unittest.skipUnless(os.path.exists(PLAN), "frozen layer-0 plan not present")
class TransferRegeneration(unittest.TestCase):
    def test_every_transfer_segment_regenerates(self):
        subs = G.segments(json.load(open(PLAN))["trace"])
        seen = matched = 0
        for s in subs:
            if G.classify_tail(s):
                seen += 1
                matched += int(G.same(G.emit_tail({}), s))
                continue
            name, params = G.classify(s)
            if name is None:
                continue
            seen += 1
            matched += int(G.same(G.emit(name, params, params.pop("kick", 0x18)), s))
        self.assertEqual(seen, 96)
        self.assertEqual(matched, 96)

    def test_schema_table_is_strict(self):
        # a submission with an unknown address order must not be silently classified
        bogus = [{"kind": "w", "addr": 0xFFF09999, "value": 0, "src": {"slot": "internal_addr", "addend": 0}},
                 {"kind": "poll", "addr": 0x7D0},
                 {"kind": "w", "addr": 0xFFF00808, "value": 0x18}]
        name, _ = G.classify(bogus)
        self.assertIsNone(name)


if __name__ == "__main__":
    unittest.main()
