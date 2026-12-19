"""Offline check for tools/rk1828_layer0_segment_gen.py.

Claim under test (C-1321): every submission of the frozen layer plan is reproduced by our own
emitter from an ordered description whose groups are table references (231) or literal
payloads (95), whose stores are runtime slot + addend, and whose kick is a value.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rk1828_layer0_segment_gen as S

PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")
IMAGE = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")


@unittest.skipUnless(os.path.exists(PLAN) and os.path.exists(IMAGE), "frozen plan/image absent")
class FullPlanGeneration(unittest.TestCase):
    def test_all_segments_regenerate(self):
        image = open(IMAGE, "rb").read()
        segs = S.segments(json.load(open(PLAN))["trace"])
        self.assertEqual(len(segs), 191)
        table = literal = 0
        for i, s in enumerate(segs):
            sp = S.spec(s, image)
            for p in sp["parts"]:
                if p["part"] == "v":
                    if p["table_offset"] is not None:
                        table += 1
                    else:
                        literal += 1
            self.assertTrue(S.same(S.emit(sp, image), s), "segment %d" % i)
        self.assertEqual((table, literal), (231, 95))


if __name__ == "__main__":
    unittest.main()
