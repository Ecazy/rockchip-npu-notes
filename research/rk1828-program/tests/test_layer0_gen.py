"""Offline check for tools/rk1828_layer0_gen.py (descriptor composer).

Claim C-1351: a GEMM (0x40802290) descriptor is composed from
(class, family, form constants, M, N, pad) with lane4=6=M-1, lane5=(N-1) duplicated,
lane9=pad, lane10=280+pad, lane11=280-M, and every other lane from the form table.
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rk1828_layer0_gen as G
import rk1828_layer0_segment_gen as S

PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")
IMAGE = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")
TEMPLATES = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/descriptor-templates.json")


@unittest.skipUnless(all(os.path.exists(p) for p in (PLAN, IMAGE, TEMPLATES)),
                     "frozen plan/image/templates absent")
class Composer(unittest.TestCase):
    def test_gemm_descriptors_compose(self):
        image = open(IMAGE, "rb").read()
        templates = json.load(open(TEMPLATES))
        subs = S.segments(json.load(open(PLAN))["trace"])
        composed = 0
        for s in subs:
            groups = {p["addr"]: p["words"] for p in S.spec(s, image)["parts"] if p["part"] == "v"}
            d = groups.get(0xFFF04010)
            if not d or d[0] != 0x40802290:
                continue
            op = {"class": d[0], "family": [d[20], d[21]], "M": d[4] + 1,
                  "N": (d[5] >> 16) + 1, "lane6_from_m": True, "pad": d[10] - 280}
            self.assertEqual(G.compose_descriptor(op, templates), d)
            composed += 1
        self.assertEqual(composed, 8)


if __name__ == "__main__":
    unittest.main()
