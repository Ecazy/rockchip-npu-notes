import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import rk1828_layer0_onnx as reference
from rk1828_layer0_backend import allocate, compile_fragments, emit_fragment, import_profiles, validate_profiles
from rk1828_layer0_segment_gen import KICK


class LayerBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = json.loads((ROOT / 'specs/layer0-kernel-profiles.json').read_text())
        weights = {'g1': np.ones(576, dtype=np.float32), 'g2': np.ones(576, dtype=np.float32)}
        for name, shape in (('Wq', (576, 576)), ('Wk', (192, 576)), ('Wv', (192, 576)),
                            ('Wo', (576, 576)), ('Wg', (1536, 576)),
                            ('Wu', (1536, 576)), ('Wd', (576, 1536))):
            weights[name] = np.zeros(shape, dtype=np.float32)
        cls.model = reference.build_graph(weights)

    def test_profiles_have_no_absolute_runtime_pointers_and_payload_drift_is_rejected(self):
        validate_profiles(self.library)
        for profile in self.library['profiles'].values():
            for step in profile['steps']:
                for event in step['events']:
                    self.assertNotIn('src', event)
                    if event['kind'] == 'w':
                        self.assertNotIn('value', event)
                        self.assertIn(event['port'], profile['ports'])
        changed = copy.deepcopy(self.library)
        changed['profiles']['q_projection']['steps'][0]['events'][0]['words'][0] ^= 1
        with self.assertRaisesRegex(ValueError, 'pinned'):
            validate_profiles(changed)

    def test_source_import_does_not_accept_arbitrary_trace_provenance(self):
        with self.assertRaisesRegex(ValueError, 'exact admitted'):
            import_profiles(b'{"trace": []}')

    def test_six_macros_emit_isolated_fragments_not_a_full_plan(self):
        result = compile_fragments(self.model, self.library)
        self.assertEqual([fragment['node'] for fragment in result['fragments']],
                         ['norm1', 'q_projection', 'k_projection', 'v_projection', 'o_residual', 'norm2'])
        self.assertEqual(len(result['unbound_providers']), 10)
        self.assertFalse(result['allocation_complete'])
        self.assertFalse(result['hardware_ready'])
        self.assertIsNone(result['execution_plan'])
        self.assertNotIn('trace', result)
        self.assertEqual(sum(node['kernel'] is not None for node in result['nodes']), 6)
        for fragment in result['fragments']:
            trace = fragment['trace']
            self.assertEqual(trace[0], {'kind': 'poll', 'addr': 0x7D0})
            self.assertEqual(trace[-1], trace[0])
            kicks = sum(event.get('addr') == KICK for event in trace)
            self.assertEqual(sum(event['kind'] == 'poll' for event in trace), kicks + 1)

    def test_complete_plan_request_fails_closed_on_all_missing_providers(self):
        with self.assertRaisesRegex(ValueError, 'unbound providers.*q_rotary.*down_residual'):
            compile_fragments(self.model, self.library, require_complete=True)

    def test_projection_schedule_drives_fragment_order_and_lifetimes(self):
        result = compile_fragments(self.model, self.library, ('v', 'k', 'q'))
        self.assertEqual([fragment['node'] for fragment in result['fragments']][1:4],
                         ['v_projection', 'k_projection', 'q_projection'])
        query = next(node for node in result['nodes'] if node['id'] == 'q_projection')
        self.assertEqual(result['allocations'][query['output']]['birth'], 3)
        self.assertEqual(result['allocations'][query['output']]['bytes'], 322560)

    def test_closed_intervals_cannot_reuse_at_same_macro_but_reuse_after_last_use(self):
        requests = {'first': {'bytes': 257, 'birth': -1, 'last_use': 1},
                    'same_macro': {'bytes': 256, 'birth': 1, 'last_use': 2},
                    'later': {'bytes': 512, 'birth': 2, 'last_use': 3}}
        placements, arena = allocate(requests)
        self.assertEqual(placements['first']['offset'], 0)
        self.assertEqual(placements['same_macro']['offset'], 512)
        self.assertEqual(placements['later']['offset'], 0)
        self.assertEqual(arena, 768)
        for invalid in ({'bytes': True, 'birth': 0, 'last_use': 1},
                        {'bytes': 256, 'birth': 2, 'last_use': 1}):
            with self.assertRaises(ValueError):
                allocate({'invalid': invalid})

    def test_allocated_live_tensor_and_workspace_spans_are_disjoint(self):
        result = compile_fragments(self.model, self.library)
        allocations = list(result['allocations'].values())
        for index, allocation in enumerate(allocations):
            self.assertEqual(allocation['offset'] % 256, 0)
            self.assertLessEqual(allocation['offset'] + allocation['reserved_bytes'], result['partial_arena_bytes'])
            for other in allocations[index + 1:]:
                live = not (allocation['last_use'] < other['birth'] or other['last_use'] < allocation['birth'])
                overlapping = allocation['offset'] < other['offset'] + other['reserved_bytes'] and other['offset'] < allocation['offset'] + allocation['reserved_bytes']
                self.assertFalse(live and overlapping)
        self.assertEqual(result['allocations']['@workspace/norm1']['bytes'], 645120)
        self.assertLess(result['allocations']['@workspace/norm1']['last_use'], result['allocations']['@workspace/norm2']['birth'])
        context = next(node['output'] for node in result['nodes'] if node['id'] == 'pv')
        self.assertEqual(result['tensors'][context]['physical_layout'], 'compact16')
        self.assertFalse(result['tensors'][context]['physical_producer_bound'])

    def test_pointer_values_follow_allocations_and_weight_roles(self):
        result = compile_fragments(self.model, self.library)
        for fragment in result['fragments']:
            requirements = self.library['profiles']['rmsnorm' if fragment['node'] in ('norm1', 'norm2') else fragment['node']]
            flat = [event for step in requirements['steps'] for event in step['events'] if event['kind'] == 'w']
            emitted = [event for event in fragment['trace'] if event.get('src')]
            self.assertEqual(len(flat), len(emitted))
            for original, event in zip(flat, emitted):
                port = fragment['ports'][original['port']]
                self.assertEqual(event['src'], {'slot': port['slot'], 'addend': port['offset'] + original['offset']})
        norm1, norm2 = result['fragments'][0], result['fragments'][-1]
        self.assertNotEqual(norm1['ports']['weight']['offset'], norm2['ports']['weight']['offset'])

    def test_fragment_storage_rejects_overlap_wrong_layout_bounds_and_unaligned_ports(self):
        result = compile_fragments(self.model, self.library)
        fragment = result['fragments'][1]
        profile = self.library['profiles']['q_projection']
        for key, value in (('layout', 'row-major'), ('offset', 1), ('bytes', True),
                           ('offset', result['partial_arena_bytes'])):
            ports = copy.deepcopy(fragment['ports'])
            ports['output'][key] = value
            with self.assertRaises(ValueError):
                emit_fragment(profile, ports, result['partial_arena_bytes'], 7322624)
        ports = copy.deepcopy(fragment['ports'])
        ports['output']['offset'] = ports['input']['offset']
        with self.assertRaisesRegex(ValueError, 'aliasing'):
            emit_fragment(profile, ports, result['partial_arena_bytes'], 7322624)

    def test_unsupported_graph_scalar_does_not_silently_reuse_old_kernel(self):
        model = copy.deepcopy(self.model)
        epsilon = next(item for item in model.graph.initializer if item.name == 'eps')
        epsilon.CopyFrom(numpy_helper.from_array(np.array([0.001], dtype=np.float32), 'eps'))
        with self.assertRaisesRegex(ValueError, 'outside the admitted'):
            compile_fragments(model, self.library)

    def test_renamed_graph_tensor_edges_still_bind_their_actual_ports(self):
        model = copy.deepcopy(self.model)
        names = sorted({name for node in model.graph.node for name in list(node.input) + list(node.output)})
        mapping = {name: 'anonymous_%d' % index for index, name in enumerate(names)}
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                node.input[index] = mapping[name]
            node.output[0] = mapping[node.output[0]]
        for item in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info) + list(model.graph.initializer):
            item.name = mapping[item.name]
        result = compile_fragments(model, self.library)
        self.assertEqual(result['input'], mapping['x'])
        self.assertEqual(result['fragments'][0]['ports']['input']['offset'], result['allocations'][mapping['x']]['offset'])
        self.assertEqual(len(result['fragments']), 6)


if __name__ == '__main__':
    unittest.main()
