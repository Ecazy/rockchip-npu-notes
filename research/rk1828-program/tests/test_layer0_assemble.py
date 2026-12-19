"""Offline checks for the run-grammar assembler and the parametric generators.

Locks in the results of C-1391 (the assembler reconstructs the whole plan from the run spec),
C-1397 (nine-step loops rebuild from per-slot base/step/repeat) and C-1401 (the regenerated
runs, mixed with the extracted ones, still assemble to the frozen plan).
"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import rk1828_layer0_assemble as A
import rk1828_layer0_segment_gen as S

PLAN = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/plan.json")
IMAGE = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")


@unittest.skipUnless(os.path.exists(PLAN) and os.path.exists(IMAGE), "frozen plan/image absent")
class Assembler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = open(IMAGE, "rb").read()
        cls.plan = json.load(open(PLAN))
        cls.spec = A.extract(cls.plan, cls.image)

    def test_spec_round_trip(self):
        built = A.build(self.spec, self.image)
        self.assertTrue(S.same(built["trace"], self.plan["trace"]))

    def test_every_run_is_piecewise_linear(self):
        def pieces(vals):
            out, i = [], 0
            while i < len(vals):
                step = vals[i + 1] - vals[i] if i + 1 < len(vals) else 0
                j = i
                while j + 1 < len(vals) and vals[j + 1] - vals[j] == step:
                    j += 1
                out.append((i, vals[i], step, j - i + 1))
                i = j + 1
            return out

        slots, multi = 0, 0
        for run in self.spec["runs"]:
            for item in run["schedule"].values():
                if item["slot"] != "internal_addr":
                    continue
                slots += 1
                if len(pieces(item["values"])) > 1:
                    multi += 1
        self.assertGreater(slots, 100)
        # a handful of slots need two pieces (C-1398); none needs more
        self.assertLessEqual(multi, 10)

    def test_mixed_generation_matches(self):
        """loops are regenerated from (base, step, repeat); the assembled plan still matches."""
        runs = []
        regenerated = 0
        for run in self.spec["runs"]:
            if run["length"] == 9:
                schedule = {}
                for addr, item in run["schedule"].items():
                    if item["slot"] == "internal_addr":
                        vals = item["values"]
                        step = vals[1] - vals[0] if len(vals) > 1 else 0
                        schedule[addr] = {"slot": "internal_addr",
                                          "values": [vals[0] + i * step for i in range(len(vals))],
                                          "repeat": list(item["repeat"])}
                    else:
                        schedule[addr] = item
                runs.append(dict(run, schedule=schedule))
                regenerated += 1
            else:
                runs.append(run)
        self.assertEqual(regenerated, 10)
        built = A.build({"runs": runs}, self.image)
        self.assertTrue(S.same(built["trace"], self.plan["trace"]))


if __name__ == "__main__":
    unittest.main()
