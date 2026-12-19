from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rk1828_layer0_replay_run as runner


class Layer0NumericAcceptanceTests(unittest.TestCase):
    def test_complete_equal_arrays_pass_all_gates(self):
        reference = np.ones(runner.SHAPE, dtype=np.float32)
        self.assertTrue(all(gate["ok"] for gate in runner.compare_outputs(reference, reference, reference)))

    def test_short_or_broadcastable_shapes_do_not_pass(self):
        reference = np.ones(runner.SHAPE, dtype=np.float32)
        for output in (reference[:, :, :1], reference.reshape(-1), reference[:, :-1, :]):
            with self.subTest(shape=output.shape):
                self.assertFalse(any(gate["ok"] for gate in runner.compare_outputs(output, reference, reference)))

    def test_nan_or_inf_in_any_array_is_rejected(self):
        for index in range(3):
            for value in (np.nan, np.inf):
                arrays = [np.ones(runner.SHAPE, dtype=np.float32) for _ in range(3)]
                arrays[index].flat[-1] = value
                self.assertFalse(any(gate["ok"] for gate in runner.compare_outputs(*arrays)))

    def test_vendor_agreement_does_not_hide_cpu_budget_failure(self):
        reference = np.ones(runner.SHAPE, dtype=np.float32)
        output = reference.copy()
        output.flat[-1] = 1.02
        d3, d4, d5 = runner.compare_outputs(output, output, reference)
        self.assertTrue(d3["ok"])
        self.assertTrue(d4["ok"])
        self.assertFalse(d5["ok"])

    def test_zero_reference_requires_zero_numeric_error(self):
        reference = np.zeros(runner.SHAPE, dtype=np.float32)
        output = reference.copy()
        output.flat[-1] = 1e-8
        self.assertFalse(runner.compare_outputs(output, output, reference)[2]["ok"])


if __name__ == "__main__":
    unittest.main()
