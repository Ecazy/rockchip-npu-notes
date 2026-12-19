import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import rk1828_layer0_onnx as reference
from rk1828_layer0_graph_ir import build_ir


def fixture():
    rng = np.random.default_rng(73)
    hidden, intermediate, kv_width = 32, 64, 16
    weights = {'g1': np.ones(hidden, dtype=np.float32), 'g2': np.ones(hidden, dtype=np.float32)}
    for name, shape in (('Wq', (hidden, hidden)), ('Wk', (kv_width, hidden)), ('Wv', (kv_width, hidden)),
                        ('Wo', (hidden, hidden)), ('Wg', (intermediate, hidden)),
                        ('Wu', (intermediate, hidden)), ('Wd', (hidden, intermediate))):
        weights[name] = rng.normal(0, 0.05, size=shape).astype(np.float32)
    with mock.patch.multiple(reference, M=4, H=hidden, NH=4, NKV=2, D=8, I=intermediate):
        return reference.build_graph(weights)


def replace_initializer(model, name, value):
    original = next(item for item in model.graph.initializer if item.name == name)
    original.CopyFrom(numpy_helper.from_array(value, name))


class LayerGraphIrTests(unittest.TestCase):
    def test_all_53_nodes_have_exactly_one_semantic_owner_and_physical_state_is_unbound(self):
        ir = build_ir(fixture())
        self.assertEqual(ir['graph_node_count'], 53)
        self.assertEqual(len(ir['nodes']), 16)
        owned = [index for node in ir['nodes'] for index in node['graph_nodes']]
        self.assertEqual(sorted(owned), list(range(53)))
        self.assertFalse(ir['hardware_ready'])
        self.assertFalse(ir['target_profile_compatible'])
        self.assertTrue(all(node['kernel'] is None for node in ir['nodes']))
        self.assertTrue(all(tensor['physical_bytes'] is None for tensor in ir['tensors'].values()))
        score = next(node for node in ir['nodes'] if node['id'] == 'qk_score')
        pv = next(node for node in ir['nodes'] if node['id'] == 'pv')
        self.assertTrue(score['attrs']['transpose_rhs'])
        self.assertTrue(pv['attrs']['transpose_lhs'])

    def test_tensor_renaming_and_independent_source_node_order_do_not_define_operator_roles(self):
        model = fixture()
        nodes = [copy.deepcopy(node) for node in model.graph.node]
        projections = [index for index, node in enumerate(nodes) if node.op_type == 'MatMul'
                       and node.input[1] in ('WqT', 'WkT', 'WvT')]
        selected = [nodes[index] for index in reversed(projections)]
        for index, node in zip(projections, selected):
            nodes[index] = node
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        names = {name for node in model.graph.node for name in list(node.input) + list(node.output)}
        mapping = {name: 'anonymous_tensor_%d' % index for index, name in enumerate(sorted(names))}
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                node.input[index] = mapping[name]
            node.output[0] = mapping[node.output[0]]
        for item in model.graph.initializer:
            item.name = mapping[item.name]
        for item in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
            item.name = mapping[item.name]
        ir = build_ir(model, ('v', 'k', 'q'))
        self.assertEqual(ir['constant_roles']['WqT'], mapping['WqT'])
        self.assertEqual(ir['constant_roles']['WkT'], mapping['WkT'])
        self.assertEqual(ir['constant_roles']['WvT'], mapping['WvT'])
        self.assertEqual(ir['schedule'][1:4], ['v_projection', 'k_projection', 'q_projection'])

    def test_schedule_drives_closed_lifetimes_not_frozen_addresses(self):
        model = fixture()
        forward, reverse = build_ir(model), build_ir(model, ('v', 'k', 'q'))
        output = next(node['output'] for node in forward['nodes'] if node['id'] == 'q_projection')
        self.assertEqual(forward['lifetimes'][output]['birth'], 1)
        self.assertEqual(reverse['lifetimes'][output]['birth'], 3)
        self.assertEqual(forward['lifetimes'][forward['input']]['last_use'], forward['schedule'].index('o_residual'))
        residual = next(node['output'] for node in forward['nodes'] if node['id'] == 'o_residual')
        self.assertEqual(forward['lifetimes'][residual]['last_use'], forward['schedule'].index('down_residual'))
        self.assertEqual(forward['lifetimes'][forward['output']]['last_use'], len(forward['schedule']))

    def test_scalar_and_weight_changes_are_reflected_in_ir_instead_of_replaying_old_constants(self):
        model = fixture()
        original = build_ir(model)
        replace_initializer(model, 'eps', np.array([0.001], dtype=np.float32))
        weight = numpy_helper.to_array(next(item for item in model.graph.initializer if item.name == 'WqT')).copy()
        weight[0, 0] += 1
        replace_initializer(model, 'WqT', weight)
        changed = build_ir(model)
        norm = next(node for node in changed['nodes'] if node['id'] == 'norm1')
        self.assertEqual(norm['attrs']['epsilon'], float(np.float32(0.001)))
        self.assertNotEqual(original['initializer_fingerprints']['WqT']['sha256'], changed['initializer_fingerprints']['WqT']['sha256'])
        self.assertNotEqual(original['model_proto_sha256'], changed['model_proto_sha256'])

    def test_interleaved_kv_tile_is_not_mislabelled_as_grouped_repeat(self):
        model = fixture()
        replace_initializer(model, 'kr9_us', np.array([1, 1, 2, 4, 8], dtype=np.int64))
        replace_initializer(model, 'kr9_rp', np.array([1, 2, 1, 1, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            build_ir(model)

    def test_unmatched_nodes_or_wrong_normalization_are_rejected(self):
        model = fixture()
        model.graph.node.append(helper.make_node('Relu', ['x'], ['unused_but_uncovered']))
        with self.assertRaisesRegex(ValueError, 'uncovered'):
            build_ir(model)
        model = fixture()
        mean = next(node for node in model.graph.node if node.op_type == 'ReduceMean')
        next(item for item in mean.attribute if item.name == 'axes').ints[:] = [1]
        with self.assertRaises(ValueError):
            build_ir(model)

    def test_invalid_axes_are_not_modulo_normalized_into_valid_operators(self):
        model = fixture()
        softmax = next(node for node in model.graph.node if node.op_type == 'Softmax')
        next(item for item in softmax.attribute if item.name == 'axis').i = 7
        with self.assertRaises(ValueError):
            build_ir(model)
        model = fixture()
        mean = next(node for node in model.graph.node if node.op_type == 'ReduceMean')
        next(item for item in mean.attribute if item.name == 'axes').ints[:] = [5]
        with self.assertRaises(ValueError):
            build_ir(model)


if __name__ == '__main__':
    unittest.main()
