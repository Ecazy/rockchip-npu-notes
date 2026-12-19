import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rk1828_schedule_timing import analyse_pairs, parse_timings


def fixture(savings):
    pairs = []
    for index, saving in enumerate(savings):
        pair = {"pair": index, "order": ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]}
        for arm, run in (("baseline", 5.0), ("candidate", 5.0 - saving)):
            pair[arm] = [{"input_sync_ms": 1., "run_ms": run, "output_sync_ms": 2., "total_ms": run + 3.}
                         for _ in range(23)]
        pairs.append(pair)
    return pairs


class PairedScheduleTimingTests(unittest.TestCase):
    def test_positive_independent_paired_saving(self):
        result = analyse_pairs(fixture([0.2] * 12))
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(result["independent_samples"], 12)
        self.assertAlmostEqual(result["median_run_saving_fraction"], 0.04)

    def test_one_fast_invocation_cannot_hide_paired_noise(self):
        result = analyse_pairs(fixture([0.5] * 6 + [-0.4] * 6))
        self.assertEqual(result["verdict"], "NO_PROVEN_BENEFIT")

    def test_small_effect_does_not_meet_preregistered_one_percent(self):
        self.assertEqual(analyse_pairs(fixture([0.02] * 12))["verdict"], "NO_PROVEN_BENEFIT")

    def test_wrong_order_or_missing_pair_is_rejected(self):
        pairs = fixture([0.2] * 12)
        with self.assertRaisesRegex(ValueError, "sample count"):
            analyse_pairs(pairs[:-1])
        pairs[1]["order"] = ["baseline", "candidate"]
        with self.assertRaisesRegex(ValueError, "AB/BA"):
            analyse_pairs(pairs)

    def test_warmup_is_excluded_but_not_lost(self):
        pairs = fixture([0.2] * 12)
        for pair in pairs:
            for sample in pair["candidate"][:3]:
                sample["run_ms"] = 50.
                sample["total_ms"] = 53.
        self.assertAlmostEqual(analyse_pairs(pairs)["median_run_saving_fraction"], 0.04)
        pairs[0]["candidate"] = pairs[0]["candidate"][3:]
        with self.assertRaisesRegex(ValueError, "warm-up"):
            analyse_pairs(pairs)

    def test_parser_rejects_duplicate_loop_and_nonfinite_values(self):
        text = "Running model 2 times...\n" + "\n".join(
            "loop %d: input sync 1 ms, run 5 ms, output sync 2 ms, total 8 ms" % index for index in (1, 2))
        text += "\nAll 2 loops completed successfully\n"
        self.assertEqual(len(parse_timings(text, 2)), 2)
        for changed in (text.replace("loop 2:", "loop 1:"), text.replace("run 5", "run nan"),
                        text.replace("total 8", "total 9")):
            with self.assertRaises(ValueError):
                parse_timings(changed, 2)

    def test_input_is_not_modified(self):
        pairs = fixture([0.2] * 12)
        original = copy.deepcopy(pairs)
        analyse_pairs(pairs)
        self.assertEqual(pairs, original)


if __name__ == "__main__":
    unittest.main()
