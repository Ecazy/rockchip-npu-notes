"""Offline checks for tools/rk1828_layer0_segments.py.

The segmentation is the unit of replacement for the whole-layer work: if the submission count
or the first segment's shape drifts, every later "replace one segment and re-verify" claim is
measuring a different object.  Skips when the frozen plan is absent.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rk1828_layer0_segments as S

PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")


class Segmentation(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(PLAN), "frozen layer-0 plan not present")
    def test_counts_and_first_segment(self):
        subs = S.submissions(json.load(open(PLAN))["trace"])
        self.assertEqual(len(subs), 191)          # 190 kicks + the trailing epilogue interval
        kicks = sum(1 for s in subs for ev in s
                    if ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808)
        self.assertEqual(kicks, 190)
        sig = S.signature(subs[0])
        self.assertEqual(sig["w0"], "0x40802215")
        self.assertEqual(sig["kick"], "0x18")
        self.assertEqual(sig["rdma_words"], 28)
        self.assertEqual(sorted(sig["src"]), [("internal_addr", 0x9FC00), ("io_addr0", 0)])

    @unittest.skipUnless(os.path.exists(PLAN), "frozen layer-0 plan not present")

    @unittest.skipUnless(os.path.exists(PLAN), "frozen layer-0 plan not present")
    def test_lane_variance(self):
        subs = S.submissions(json.load(open(PLAN))["trace"])
        rows = []
        for s in subs:
            g = {ev["addr"]: [int(w) for w in ev["words"]] for ev in s if ev.get("kind") == "v"}
            if g.get(0xFFF04010):
                rows.append(g[0xFFF04010])
        self.assertEqual(len(rows), 95)
        lane0 = sorted({r[0] for r in rows})
        self.assertEqual(len(lane0), 17)
        varying = set()
        for i in range(32):
            if len({r[i] for r in rows if len(r) > i}) > 1:
                varying.add(i)
        self.assertEqual(len(varying), 23)

    def test_every_segment_has_a_kick_except_the_tail(self):
        subs = S.submissions(json.load(open(PLAN))["trace"])
        for i, s in enumerate(subs):
            has = any(ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808 for ev in s)
            if i < len(subs) - 1:
                self.assertTrue(has, "segment %d has no kick" % i)
            else:
                self.assertFalse(has, "tail segment must not contain a kick")


if __name__ == "__main__":
    unittest.main()