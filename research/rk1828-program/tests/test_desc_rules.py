import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_desc_rules as R  # noqa: E402
from rk1828_layer0_segment_gen import segments  # noqa: E402

PLAN = os.path.join(ROOT, "results/2026-12-10-layout-control/reference-plan.json")
GROUPS = {0xFFF04010: "DPU", 0xFFF05020: "RDMA"}


def submissions():
    plan = json.load(open(PLAN))
    out = []
    for segment in segments(plan["trace"]):
        groups = {}
        for event in segment:
            if event.get("kind") == "v" and event.get("addr") in GROUPS:
                groups[GROUPS[event["addr"]]] = event["words"]
        if "RDMA" in groups and "DPU" in groups:
            out.append(groups)
    return out


class DescriptorRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = R.families()
        cls.cases = submissions()

    def test_family_count(self):
        self.assertEqual(len(self.table), 26)

    def test_one_unknown_word_only(self):
        pending = R.unknowns(self.table)
        self.assertEqual(len(pending), 1)
        key, word = pending[0]
        self.assertEqual(word, 8)
        self.assertTrue(key.startswith("40802211:117:220005"))

    def test_generated_words_match_the_frozen_plan(self):
        exact = total = missing = 0
        for groups in self.cases:
            selector = groups["RDMA"][:R.SELECTOR]
            words, gaps = R.generate_partial(groups["DPU"], selector, self.table)
            self.assertEqual(len(words), 28)
            missing += len(gaps)
            for index in range(R.SELECTOR, 28):
                if words[index] is None:
                    continue
                total += 1
                if words[index] == (groups["RDMA"][index] & R.MASK):
                    exact += 1
        self.assertEqual(total, len(self.cases) * (28 - R.SELECTOR) - missing)
        self.assertEqual(exact, total)
        self.assertEqual(missing, 7)

    def test_container_fields_must_be_supplied(self):
        missing_total = 0
        for groups in self.cases:
            selector = groups["RDMA"][:R.SELECTOR]
            words, gaps = R.generate_partial(groups["DPU"], selector, self.table,
                                             use_defaults=False)
            missing_total += len(gaps)
            for index in gaps:
                self.assertIsNone(words[index])
        expected = 7 + sum(len([1 for word, rule in self.table[R.family_key(
            groups["DPU"], groups["RDMA"][:R.SELECTOR])]["rules"].items()
            if rule.get("class") == "container"]) for groups in self.cases)
        self.assertEqual(missing_total, expected)
        self.assertGreater(len(R.container_fields(self.table)), 0)

    def test_supplied_container_field_is_used(self):
        key, word = R.container_fields(self.table)[0]
        supplied = {(key, word): 0x1234}
        table = {key: self.table[key]}
        dpu = None
        for groups in self.cases:
            if R.family_key(groups["DPU"], groups["RDMA"][:R.SELECTOR]) == key:
                dpu = groups
                break
        self.assertIsNotNone(dpu)
        words, gaps = R.generate_partial(dpu["DPU"], dpu["RDMA"][:R.SELECTOR], table,
                                         container_values=supplied, use_defaults=False)
        self.assertNotIn(word, gaps)
        self.assertEqual(words[word], 0x1234)

    def test_selectors_are_returned_verbatim(self):
        for groups in self.cases[:5]:
            selector = groups["RDMA"][:R.SELECTOR]
            try:
                words = R.generate(groups["DPU"], selector, self.table)
            except R.UnknownField:
                continue
            self.assertEqual(words[:R.SELECTOR], selector)


if __name__ == "__main__":
    unittest.main()
