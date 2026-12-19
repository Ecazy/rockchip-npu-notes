"""The pointer-footprint gate must reject the overrun that wedged the device twice."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_footprint_check as F  # noqa: E402

BUDGETS = {"internal": 24576, "weight": 8704, "tensor": 12288,
           "io_addr0": 12288, "io_addr1": 12288, "io_addr2": 12288}


def plan(addends):
    return {"trace": [{"kind": "w", "addr": 0xFFF04030,
                       "src": {"slot": "internal_addr", "addend": a}} for a in addends]}


class FootprintGateTest(unittest.TestCase):
    def test_fitting_store_is_accepted(self):
        self.assertEqual(F.violations(plan([12288]), BUDGETS), [])

    def test_the_wedging_offset_is_rejected(self):
        bad = F.violations(plan([16384]), BUDGETS)
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]["overrun"], 4096)

    def test_weight_base_pointer_is_bounded_by_its_own_blob(self):
        ok = {"trace": [{"kind": "w", "addr": 0xFFF01070,
                         "src": {"slot": "const_addr", "addend": 0}}]}
        self.assertEqual(F.violations(ok, BUDGETS), [])
        beyond = {"trace": [{"kind": "w", "addr": 0xFFF01070,
                              "src": {"slot": "const_addr", "addend": 9000}}]}
        self.assertEqual(len(F.violations(beyond, BUDGETS)), 1)


if __name__ == "__main__":
    unittest.main()
