from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rk1828_readback_contract import assess


class ReadbackContractTests(unittest.TestCase):
    def test_records_bad_first_read_but_requires_both_final_reads_correct(self):
        expected = np.arange(64, dtype=np.uint16)
        first = expected.copy()
        first[:32] = 0x3555
        report = assess([first, expected.copy(), expected.copy()],
                        [{'name': 'pattern', 'start_byte': 0, 'expected': expected}])
        self.assertTrue(report['passed'])
        self.assertFalse(report['first_read_matches_reference'])
        self.assertEqual(report['reads'][0]['wrong_words'], 32)
        self.assertTrue(report['full_reference_coverage'])

    def test_stable_but_wrong_data_never_qualifies(self):
        expected = np.arange(64, dtype=np.uint16)
        wrong = np.full(64, 0x3555, dtype=np.uint16)
        report = assess([wrong, wrong, wrong], [{'name': 'pattern', 'start_byte': 0, 'expected': expected}])
        self.assertTrue(report['final_two_identical'])
        self.assertFalse(report['passed'])

    def test_no_best_two_of_three_selection(self):
        expected = np.arange(64, dtype=np.uint16)
        wrong = np.zeros(64, dtype=np.uint16)
        report = assess([expected, wrong, expected], [{'name': 'pattern', 'start_byte': 0, 'expected': expected}])
        self.assertFalse(report['passed'])

    def test_partial_reference_coverage_is_explicit_and_unknown_area_must_still_be_stable(self):
        expected = np.arange(16, dtype=np.uint16)
        actual = np.zeros(64, dtype=np.uint16)
        actual[16:32] = expected
        regions = [{'name': 'tensor', 'start_byte': 32, 'expected': expected}]
        report = assess([actual, actual, actual], regions)
        self.assertTrue(report['passed'])
        self.assertFalse(report['full_reference_coverage'])
        self.assertEqual(report['reference_bytes'], 32)
        later = actual.copy()
        later[-1] = 1
        self.assertFalse(assess([actual, actual, later], regions)['passed'])

    def test_rejects_truncation_float_conversion_missing_reference_and_overlaps(self):
        expected = np.arange(16, dtype=np.uint16)
        region = {'name': 'tensor', 'start_byte': 0, 'expected': expected}
        for reads, regions in (([expected, expected], [region]),
                               ([expected, expected[:-1], expected], [region]),
                               ([expected.astype(np.float16)] * 3, [region]),
                               ([expected] * 3, []), ([expected] * 3, [region, region])):
            with self.assertRaises(ValueError):
                assess(reads, regions)


if __name__ == '__main__':
    unittest.main()
