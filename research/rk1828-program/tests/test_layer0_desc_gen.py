"""Offline check for tools/rk1828_layer0_desc_gen.py (GEMM class).

Claim (C-1335): a 0x40802290 descriptor is (class, family template, M, N) -> 32 words, with
lane4/6 = M-1, lane5 = (N-1) duplicated, lane11 = (280 - M) & 0xFF, and every other lane
constant inside its (lane20, lane21) family.  Skips without the frozen plan.
"""
import collections
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rk1828_layer0_desc_gen as D

PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")


@unittest.skipUnless(os.path.exists(PLAN), "frozen layer-0 plan not present")
class GemmDescriptor(unittest.TestCase):
    def test_all_gemm_descriptors_derive(self):
        subs = D.segments(json.load(open(PLAN))["trace"])
        rows = []
        for s in subs:
            for ev in s:
                if ev.get("kind") == "v" and ev.get("addr") == 0xFFF04010:
                    w = [int(x) for x in ev["words"]]
                    if w[0] == 0x40802290:
                        rows.append(w)
        self.assertEqual(len(rows), 8)
        fam = collections.defaultdict(list)
        for w in rows:
            fam[(w[20], w[21])].append(w)
        derived = 0
        for items in fam.values():
            template = {}
            for lane in range(32):
                if lane in (4, 5, 6, 11):
                    continue
                vals = {w[lane] for w in items}
                if len(vals) == 1:
                    template[lane] = vals.pop()
            for w in items:
                got = D.derive(w[0], w[4] + 1, (w[5] >> 16) + 1, template)
                self.assertEqual(got, w)
                derived += 1
        self.assertEqual(derived, 8)

    def test_lane11_rule(self):
        for m in (280, 85, 25, 24, 128):
            words = D.derive(0x40802290, m, 576, {})
            # not masked: M=24 -> 256 (0x100), M=128 -> 152 (0x98)
            self.assertEqual(words[11], 280 - m)
            self.assertEqual(words[4], m - 1)
            self.assertEqual(words[5], ((575 << 16) | 575))


if __name__ == "__main__":
    unittest.main()
