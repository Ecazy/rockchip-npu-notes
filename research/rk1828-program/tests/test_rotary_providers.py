import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import test_layer0_backend as backend_fixture
from rk1828_layer0_backend import bound_prefix, compile_fragments, emit_fragment
from rk1828_layer0_segment_gen import KICK
from rk1828_rotary_providers import HEAD_BYTES, expand_step, import_templates, providers


class RotaryProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend_fixture.LayerBackendTests.setUpClass()
        cls.model = backend_fixture.LayerBackendTests.model
        cls.base = backend_fixture.LayerBackendTests.library
        cls.library = json.loads((ROOT / 'specs/layer0-rotary-profiles.json').read_text())

    def compile(self, order=('q', 'k', 'v'), policy='reuse'):
        return compile_fragments(self.model, self.base, order, attention_library=self.library, allocation_policy=policy)

    def test_three_templates_cover_54_native_steps_without_a_full_schedule(self):
        self.assertEqual(set(self.library['templates']), {'multiply', 'rotation_add', 'repeat_head'})
        self.assertEqual({name: len(indices) for name, indices in self.library['equivalent_source_kicks'].items()},
                         {'multiply': 24, 'rotation_add': 12, 'repeat_head': 18})
        expanded = providers(self.library)
        self.assertEqual({name: len(profile['steps']) for name, profile in expanded.items()},
                         {'q_rotary': 27, 'k_rotary': 9, 'k_repeat': 9, 'v_repeat': 9})

    def test_rotary_has_distinct_cos_sin_workspace_and_packed_rotation_ports(self):
        for name, heads in (('q_rotary', 9), ('k_rotary', 3)):
            profile = providers(self.library)[name]
            self.assertEqual(profile['ports']['workspace']['bytes'], 2 * heads * HEAD_BYTES)
            for index, step in enumerate(profile['steps']):
                writes = {event['addr']: event for event in step['events'] if event['kind'] == 'w'}
                if index < 2 * heads:
                    term = 'cos' if index < heads else 'sin'
                    self.assertEqual(writes[0xFFF05058]['port'], term)
                    self.assertEqual(writes[0xFFF04030]['offset'], index * HEAD_BYTES)
                    self.assertEqual(writes[0xFFF05054]['offset'], (index % heads) * HEAD_BYTES)
                else:
                    head = index - 2 * heads
                    self.assertEqual(writes[0xFFF0106C]['offset'], (heads + head) * HEAD_BYTES)
                    self.assertEqual(writes[0xFFF05050]['offset'], head * HEAD_BYTES)
                    self.assertEqual(writes[0xFFF01070]['port'], 'rotation')

    def test_repeat_head_mapping_is_grouped_not_interleaved(self):
        for name in ('k_repeat', 'v_repeat'):
            profile = providers(self.library)[name]
            for head, step in enumerate(profile['steps']):
                writes = {event['addr']: event for event in step['events'] if event['kind'] == 'w'}
                self.assertEqual(writes[0xFFF05054]['offset'], (head // 3) * HEAD_BYTES)
                self.assertEqual(writes[0xFFF04030]['offset'], head * HEAD_BYTES)

    def test_ten_bound_macros_still_refuse_complete_plan(self):
        result = self.compile()
        self.assertEqual(len(result['fragments']), 10)
        self.assertEqual(result['unbound_providers'], ['qk_score', 'softmax', 'pv', 'gate_silu', 'up_gate', 'down_residual'])
        self.assertFalse(result['hardware_ready'])
        self.assertFalse(result['allocation_complete'])
        with self.assertRaisesRegex(ValueError, 'unbound providers.*qk_score'):
            compile_fragments(self.model, self.base, require_complete=True, attention_library=self.library)

    def test_eight_macro_prefix_uses_semantic_schedule_and_never_fills_the_gap(self):
        result = self.compile(('v', 'k', 'q'))
        prefix = bound_prefix(result)
        self.assertEqual(prefix['nodes'][1:4], ['v_projection', 'k_projection', 'q_projection'])
        self.assertEqual(len(prefix['nodes']), 8)
        self.assertEqual(prefix['remaining_nodes'][0], 'qk_score')
        self.assertNotIn('o_residual', prefix['nodes'])
        self.assertEqual(sum(event.get('addr') == KICK for event in prefix['trace']), 64)
        self.assertEqual(sum(event['kind'] == 'poll' for event in prefix['trace']), 65)

    def test_disjoint_policy_keeps_even_nonlive_allocations_apart(self):
        result = self.compile(policy='disjoint')
        allocations = sorted(result['allocations'].values(), key=lambda item: item['offset'])
        for previous, following in zip(allocations, allocations[1:]):
            self.assertLessEqual(previous['offset'] + previous['reserved_bytes'], following['offset'])
        self.assertGreater(result['partial_arena_bytes'], self.compile()['partial_arena_bytes'])

    def test_unknown_profile_or_unbounded_head_access_is_rejected(self):
        changed = copy.deepcopy(self.library)
        changed['templates']['repeat_head']['events'][0]['words'][0] ^= 1
        with self.assertRaisesRegex(ValueError, 'pinned'):
            providers(changed)
        with self.assertRaisesRegex(ValueError, 'exact admitted'):
            import_templates(b'{}')
        profile = providers(self.library)['v_repeat']
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            expand_step(self.library['templates']['repeat_head'],
                        {'input': ('input', 3 * HEAD_BYTES), 'output': ('output', 0)}, profile['ports'])

    def test_constant_and_native_namespaces_are_not_interchangeable(self):
        result = self.compile()
        fragment = next(item for item in result['fragments'] if item['node'] == 'q_rotary')
        profile = providers(self.library)['q_rotary']
        ports = copy.deepcopy(fragment['ports'])
        ports['cos']['slot'] = 'internal_addr'
        with self.assertRaisesRegex(ValueError, 'storage/layout'):
            emit_fragment(profile, ports, result['partial_arena_bytes'], 7322624)
        changed = copy.deepcopy(result)
        changed['schedule'][0:2] = ['q_projection', 'norm1']
        with self.assertRaisesRegex(ValueError, 'dependency'):
            bound_prefix(changed)


if __name__ == '__main__':
    unittest.main()
