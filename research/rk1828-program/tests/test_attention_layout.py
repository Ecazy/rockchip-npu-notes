from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rk1828_attention_layout import affine_exp_bits, affine_softmax_reference, key_weight_bits, native_heads, padded_scores, scores, softmax_reference, value_pad_bits
from rk1828_weight_pack import pack_act, unpack_matrix


class AttentionLayoutTests(unittest.TestCase):
    def test_score_panels_keep_query_rows_and_physical_key_padding_distinct(self):
        values = np.arange(9 * 280 * 288, dtype=np.uint32).reshape(9, 280, 288) % 127
        values = values.astype(np.float16)
        raw = np.concatenate([pack_act(head).view(np.uint16) for head in values])
        np.testing.assert_array_equal(padded_scores(raw), values)
        np.testing.assert_array_equal(scores(raw), values[:, :, :280])
        self.assertFalse(np.array_equal(scores(raw), values[:, :280, :280].transpose(0, 2, 1)))

    def test_native_padding_and_key_transpose_match_independent_unpackers(self):
        values = (np.arange(9 * 280 * 64).reshape(9, 280, 64) % 31).astype(np.float16)
        raw = np.concatenate([pack_act(head).view(np.uint16) for head in values])
        np.testing.assert_array_equal(native_heads(raw), values)
        weights = key_weight_bits(raw).view(np.float16).reshape(9, -1)
        padded_values = value_pad_bits(raw).view(np.float16).reshape(9, 4, 288, 16).transpose(0, 2, 1, 3).reshape(9, 288, 64)
        for head in range(9):
            key = unpack_matrix(weights[head], 64, 288)
            np.testing.assert_array_equal(key[:, :280], values[head].T)
            self.assertTrue(np.all(key[:, 280:] == 0))
        np.testing.assert_array_equal(padded_values[:, :280], values)
        self.assertTrue(np.all(padded_values[:, 280:] == 0))

    def test_softmax_normalizes_key_axis_and_is_invariant_to_query_offsets(self):
        values = np.zeros((9, 280, 280), dtype=np.float32)
        values[:, :, 0] = 1
        actual = softmax_reference(values)
        np.testing.assert_allclose(actual.sum(axis=-1), 1)
        self.assertTrue(np.all(actual[:, :, 0] > actual[:, :, 1]))
        np.testing.assert_allclose(actual, softmax_reference(values + np.arange(280).reshape(1, 280, 1)))

    def test_truncation_float_conversion_and_missing_padding_are_rejected(self):
        for raw in (np.zeros(9 * 280 * 280, dtype=np.uint16), np.zeros(9 * 280 * 288, dtype=np.float16)):
            with self.assertRaises(ValueError):
                scores(raw)
        with self.assertRaises(ValueError):
            softmax_reference(np.zeros((280, 280), dtype=np.float32))

    def test_descriptor_coefficients_define_bit_affine_exp_not_mathematical_exp(self):
        actual = affine_exp_bits(np.array([0, -1, -2, -10000], dtype=np.float32), 0x466F127F, 0x65C5)
        np.testing.assert_array_equal(actual, [0x3BC5, 0x3600, 0x303B, 0])
        self.assertNotEqual(actual[0], np.float16(1).view(np.uint16))
        probability = affine_softmax_reference(np.zeros((9, 280, 288), dtype=np.float32), 0x466F127F, 0x65C5)
        np.testing.assert_allclose(probability, np.full((9, 280, 288), 1 / 288))

    def test_bit_exp_rejects_values_outside_its_qualified_softmax_domain(self):
        for values in ([1], [-70000], [float('nan')], [-0.1234567]):
            with self.assertRaises(ValueError):
                affine_exp_bits(np.array(values, dtype=np.float32), 0x466F127F, 0x65C5)
