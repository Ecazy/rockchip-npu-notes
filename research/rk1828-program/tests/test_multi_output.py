"""Tests for the multi-output index arithmetic (C-692)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rk1828_own_llm_model as packer


class OutputIndexTest(unittest.TestCase):
    def test_single_output_matches_the_legacy_layout(self):
        self.assertEqual(packer.output_indices(2, 1), [2])
        self.assertEqual(packer.internal_tensor_index(2, 1), 5)

    def test_three_outputs(self):
        self.assertEqual(packer.output_indices(2, 3), [2, 3, 4])
        self.assertEqual(packer.internal_tensor_index(2, 3), 7)

    def test_single_input(self):
        self.assertEqual(packer.output_indices(1, 1), [1])
        self.assertEqual(packer.internal_tensor_index(1, 1), 3)

    def test_defaults_use_module_state(self):
        self.assertEqual(packer.output_indices(2, packer.N_OUTPUTS), packer.output_indices(2))


if __name__ == "__main__":
    unittest.main()
