import copy
from pathlib import Path
import sys
import unittest

import numpy as np
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import rk1828_layer0_onnx as reference
from rk1828_graph_weight_build import canonical_initializers
from rk1828_weight_build import build_payload


class GraphWeightBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hidden, intermediate, kv_width = 576, 1536, 192
        values = {'g1': np.full(hidden, 0.25, dtype=np.float32), 'g2': np.full(hidden, 0.5, dtype=np.float32)}
        dimensions = [('Wq', (hidden, hidden)), ('Wk', (kv_width, hidden)), ('Wv', (kv_width, hidden)),
                      ('Wo', (hidden, hidden)), ('Wg', (intermediate, hidden)),
                      ('Wu', (intermediate, hidden)), ('Wd', (hidden, intermediate))]
        for index, (name, shape) in enumerate(dimensions):
            matrix = np.full(shape, (index + 1) / 64, dtype=np.float32)
            matrix[0, 1] += 0.125
            matrix[1, 0] -= 0.125
            values[name] = matrix
        cls.model = reference.build_graph(values)

    def test_renamed_initializer_roles_build_the_same_complete_payload(self):
        original, _ = canonical_initializers(self.model)
        model = copy.deepcopy(self.model)
        mapping = {item.name: 'constant_%d' % index for index, item in enumerate(model.graph.initializer)}
        for item in model.graph.initializer:
            item.name = mapping[item.name]
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                if name in mapping:
                    node.input[index] = mapping[name]
        renamed, ir = canonical_initializers(model)
        self.assertEqual(ir['constant_roles']['WkT'], mapping['WkT'])
        self.assertEqual(ir['constant_roles']['WvT'], mapping['WvT'])
        self.assertTrue(all(np.array_equal(original[role], renamed[role]) for role in original))
        self.assertEqual(build_payload(original), build_payload(renamed))

    def test_unlowered_scalar_change_does_not_silently_encode_weights_for_the_old_program(self):
        model = copy.deepcopy(self.model)
        epsilon = next(item for item in model.graph.initializer if item.name == 'eps')
        epsilon.CopyFrom(numpy_helper.from_array(np.array([0.001], dtype=np.float32), 'eps'))
        with self.assertRaisesRegex(ValueError, 'outside the admitted'):
            canonical_initializers(model)


if __name__ == '__main__':
    unittest.main()
