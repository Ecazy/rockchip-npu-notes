from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rk1828_weight_build import MATRICES, PAYLOAD_BYTES, R_AT, build_payload


def fixture():
    values = {name: np.zeros((32, 16), dtype=np.float32) for name in MATRICES}
    values.update(cos=np.zeros((280, 64), dtype=np.float32), sin=np.zeros((280, 64), dtype=np.float32),
                  g1=np.zeros(576, dtype=np.float32), g2=np.zeros(576, dtype=np.float32),
                  mask=np.zeros((280, 280), dtype=np.float32), R=np.zeros((64, 64), dtype=np.float32))
    return values


class RotationWeightBuildTests(unittest.TestCase):
    def test_graph_rotation_value_is_serialized_not_replaced_by_fixed_sign_table(self):
        values = fixture()
        values['R'][0, 0] = 0.5
        payload = build_payload(values)
        self.assertEqual(len(payload), PAYLOAD_BYTES)
        self.assertEqual(payload[R_AT:R_AT + 2], np.float16(0.5).tobytes())

    def test_rotation_edit_changes_only_its_packed_matrix_element(self):
        values = fixture()
        original = build_payload(values)
        values['R'][50, 5] = -0.25
        changed = build_payload(values)
        position = R_AT + (512 + 5 * 32 + 18) * 2
        self.assertEqual(changed[position:position + 2], np.float16(-0.25).tobytes())
        self.assertEqual(original[:position], changed[:position])
        self.assertEqual(original[position + 2:], changed[position + 2:])

    def test_wrong_rotation_shape_cannot_resize_or_overlap_reserved_weight_regions(self):
        values = fixture()
        values['R'] = np.zeros((32, 64), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'R must be 64x64'):
            build_payload(values)


if __name__ == '__main__':
    unittest.main()
