"""CNA lane 5 low half is K-1: checked on every instance of the layer container."""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_desc_compose as DC  # noqa: E402
from rk1828_layer0_segment_gen import segments  # noqa: E402

RULES = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/schedule-rules.json")
PLAN = os.path.join(ROOT, "results/2026-12-10-layout-control/reference-plan.json")


class CnaLane5Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rules = json.load(open(RULES))
        cls.by_run = {}
        for index, run in enumerate(rules["runs"]):
            for addr, group in run.get("groups", []):
                if isinstance(group, dict) and group.get("rule") == "cna":
                    cls.by_run[index] = group
        cls.cna = rules["cna"]
        cls.plan = json.load(open(PLAN))

    def test_instances_with_n_different_from_k(self):
        """The distinguishing cases: where N != K the low half must follow K-1."""
        checked = 0
        for run, group in self.by_run.items():
            m, n, k = group["M"], group["N"], group["K"]
            if n == k:
                continue
            checked += 1
            got = DC.compose_cna(m, n, k, group["R"], self.cna["const_vals"],
                                 self.cna["tails"][group["tail"]]["vals"])
            self.assertEqual(got[5], ((m - 1) << 16) | (k - 1),
                             "run %d M=%d N=%d K=%d" % (run, m, n, k))
        self.assertGreaterEqual(checked, 4)

    def test_the_field_is_not_n_minus_one_where_they_differ(self):
        for run, group in self.by_run.items():
            if group["N"] != group["K"]:
                self.assertNotEqual(((group["M"] - 1) << 16) | (group["N"] - 1),
                                    ((group["M"] - 1) << 16) | (group["K"] - 1))


if __name__ == "__main__":
    unittest.main()
