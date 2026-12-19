import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
import rk1828_desc_compose as compose
import rk1828_shape_plan as shape


class PackGeometry(unittest.TestCase):
    def test_does_not_misclassify_unfitted_direct_and_variant_b_loads(self):
        for variant in (0xF8000000, 0x18339CE7):
            words = [0x40804411, variant] + [0] * 30
            self.assertIsNone(shape.classify(words))
        self.assertIsNone(shape.classify([0x40804411]))

    def test_measured_panel_factor_pairs(self):
        measured = {64: 0x10001, 128: 0x10003, 192: 0x20003,
                    256: 0x30003, 320: 0x30004, 384: 0x30005,
                    448: 0x30006, 512: 0x30007, 576: 0x50005,
                    640: 0x40007, 704: 0x3000A, 768: 0x50007,
                    832: 0x3000C, 1024: 0x70007, 1536: 0x7000B}
        for columns, expected in measured.items():
            with self.subTest(columns=columns):
                words = shape.apply(shape.PACK_OUT, 280, columns, [0] * 32)
                self.assertEqual(words[6], expected)

    def test_factorization_is_exact_and_balanced(self):
        for panels in range(1, 257):
            first, second = shape.pack_factors(panels)
            self.assertEqual(first * second, panels)
            self.assertLessEqual(first, second)
            self.assertFalse(any(panels % candidate == 0
                                 for candidate in range(first + 1, math.isqrt(panels) + 1)))

    def test_non_aligned_rows_and_signed_stride(self):
        measured = {(257, 672): (0x14F014F, 0xFFFFD60F),
                    (271, 832): (0x19F019F, 0xFFFFCC0F),
                    (263, 704): (0x15F015F, 0xFFFFD40F)}
        for (rows, columns), (extent, stride) in measured.items():
            words = shape.apply(shape.PACK_IN, rows, columns, [0] * 32)
            self.assertEqual(words[4], 0x10F0000)
            self.assertEqual(words[5], extent)
            self.assertEqual(words[6], 0x100000)
            self.assertEqual(words[7], 0x1210)
            self.assertEqual(words[11], stride)

    def test_read_padding_counts_all_missing_rows(self):
        for rows, columns, expected in ((257, 672, 630), (271, 832, 52), (263, 704, 396)):
            words = shape.apply(shape.READ, rows, columns, [0] * 32)
            self.assertEqual(words[11], expected)

    def test_wide_output_grouping_uses_measured_exceptions(self):
        for columns, expected in ((1152, 0x17002F), (1280, 0x27001F), (1536, 0x1F002F)):
            words = shape.apply(shape.PACK_OUT, 280, columns, [0] * 32)
            self.assertEqual(words[4], expected)
        with self.assertRaisesRegex(ValueError, 'measured'):
            shape.apply(shape.PACK_OUT, 280, 2048, [0] * 32)

    def test_composer_generates_output_geometry_and_preserves_class_tail(self):
        tail = list(range(100, 120))
        words = compose.compose(0x40804411, {'R': 280, 'S': 576, 'variant': 'out'}, 0x927BDEF, tail)
        self.assertEqual(words[:12], [0x40804411, 0x927BDEF, 0, 0,
                                     0x11001F, 0x8F008F, 0x50005, 0x2880, 0, 0, 36, 540])
        self.assertEqual(words[12:], tail)

    def test_rejects_unrepresentable_column_geometry(self):
        for rows, columns in ((0, 576), (-1, 576), (280, 0), (280, 577)):
            with self.assertRaises(ValueError):
                shape.apply(shape.PACK_IN, rows, columns, [0] * 32)
