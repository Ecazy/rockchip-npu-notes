import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import test_layer0_backend as fixture
from rk1828_attention_providers import SCORE, SCORE_LAYOUT, import_templates, providers
from rk1828_layer0_backend import bound_prefix, compile_fragments
from rk1828_layer0_segment_gen import KICK


class AttentionProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LayerBackendTests.setUpClass()
        cls.model, cls.base = fixture.LayerBackendTests.model, fixture.LayerBackendTests.library
        cls.rotary = json.loads((ROOT / 'specs/layer0-rotary-profiles.json').read_text())
        cls.library = json.loads((ROOT / 'specs/layer0-attention-profiles.json').read_text())

    def compile(self):
        return compile_fragments(self.model, self.base, attention_library=self.rotary, score_library=self.library)

    def test_twelve_templates_cover_103_source_kicks_and_expand_three_macros(self):
        self.assertEqual(len(self.library['templates']), 12)
        self.assertEqual(sorted(index for indices in self.library['equivalent_source_kicks'].values() for index in indices), list(range(65, 168)))
        self.assertEqual({name: len(profile['steps']) for name, profile in providers(self.library).items()},
                         {'qk_score': 20, 'softmax': 72, 'pv': 11})

    def test_key_and_value_padding_are_distinct_from_logical_score_storage(self):
        profiles = providers(self.library)
        self.assertEqual(profiles['qk_score']['ports']['output']['bytes'], SCORE)
        self.assertEqual(profiles['qk_score']['ports']['output']['logical_bytes'], 1411200)
        self.assertEqual(profiles['qk_score']['ports']['output']['layout'], SCORE_LAYOUT)
        self.assertEqual(profiles['qk_score']['ports']['workspace']['bytes'], 663552)
        self.assertEqual(profiles['pv']['ports']['workspace']['bytes'], 331776)

    def test_max_reduce_tail_and_head_strides_are_explicit(self):
        steps = providers(self.library)['softmax']['steps']
        for head in range(9):
            for block in range(3):
                writes = {event['addr']: event for event in steps[head * 3 + block]['events'] if event['kind'] == 'w'}
                self.assertEqual(writes[0xFFF05054]['offset'], head * 161280 + block * 4096)
                self.assertEqual(writes[0xFFF05050]['offset'], head * 161280 + block * 4096 + 8960)
                self.assertEqual(writes[0xFFF04030]['offset'], head * 1024 + block * 256)
        self.assertNotEqual(steps[0]['events'][0]['words'], steps[2]['events'][0]['words'])

    def test_thirteen_macro_prefix_stops_before_swiglu_and_never_emits_full_plan(self):
        result = self.compile()
        self.assertEqual(len(result['fragments']), 13)
        self.assertEqual(result['unbound_providers'], ['gate_silu', 'up_gate', 'down_residual'])
        prefix = bound_prefix(result)
        self.assertEqual(len(prefix['nodes']), 13)
        self.assertEqual(prefix['nodes'][-1], 'norm2')
        self.assertEqual(sum(event.get('addr') == KICK for event in prefix['trace']), 175)
        self.assertFalse(result['hardware_ready'])
        self.assertFalse(result['allocation_complete'])
        self.assertIsNone(result['execution_plan'])

    def test_graph_edges_bind_both_matrix_operands_in_correct_semantic_order(self):
        result = self.compile()
        nodes = {node['id']: node for node in result['nodes']}
        fragments = {fragment['node']: fragment for fragment in result['fragments']}
        for identifier, extra in (('qk_score', 'query'), ('pv', 'value')):
            node, fragment = nodes[identifier], fragments[identifier]
            self.assertEqual(fragment['ports']['input']['offset'], result['allocations'][node['inputs'][0]]['offset'])
            self.assertEqual(fragment['ports'][extra]['offset'], result['allocations'][node['inputs'][1]]['offset'])
        score = result['tensors'][nodes['qk_score']['output']]
        self.assertEqual(score['physical_bytes'], SCORE)
        self.assertGreater(score['physical_bytes'], score['logical_bytes_fp16'])

    def test_approximation_is_not_relabelled_as_strict_mathematical_softmax(self):
        result = self.compile()
        contract = result['attention_numeric_contract']
        self.assertFalse(contract['mathematical_softmax_strict_gate_admitted'])
        self.assertEqual(contract['exp']['bias_fp32_word'], 0x466F127F)
        self.assertEqual(contract['exp']['slope_fp16_word'], 0x65C5)
        node = next(node for node in result['nodes'] if node['id'] == 'softmax')
        self.assertIn('NOT strict mathematical Softmax', node['kernel']['numeric_mode'])

    def test_unknown_source_and_drifted_approximation_contract_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'exact admitted'):
            import_templates(b'{}')
        changed = copy.deepcopy(self.library)
        changed['exp_contract']['mathematical_exp'] = True
        with self.assertRaisesRegex(ValueError, 'pinned'):
            providers(changed)
        with self.assertRaisesRegex(ValueError, 'unbound providers.*gate_silu'):
            compile_fragments(self.model, self.base, attention_library=self.rotary, score_library=self.library, require_complete=True)


if __name__ == '__main__':
    unittest.main()
