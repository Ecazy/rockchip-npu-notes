import copy
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from rk1828_internal_layout import grow_arena, translate_plan
from rk1828_container_assemble import parse_layout


def fixture():
    return {'header': {'entry': 0xAA30}, 'trace': [
        {'kind': 'w', 'addr': 0xFFF04030, 'value': 0x04440000,
         'src': {'slot': 'internal_addr', 'addend': 0}},
        {'kind': 'w', 'addr': 0xFFF05054, 'value': 0x04440200,
         'src': {'slot': 'internal_addr', 'addend': 512}},
        {'kind': 'w', 'addr': 0xFFF05058, 'value': 0x01110000,
         'src': {'slot': 'const_addr', 'addend': 0}},
        {'kind': 'v16', 'addr': 0xFFF04100, 'words': [0x301F, 1]},
        {'kind': 'poll', 'addr': 2000}, {'kind': 'w', 'addr': 0xFFF00808, 'value': 24}]}


class UniformTranslation(unittest.TestCase):
    def test_translates_only_internal_runtime_expressions(self):
        plan = fixture()
        snapshot = copy.deepcopy(plan)
        moved = translate_plan(plan, 256, 1024, 1280)
        self.assertEqual(plan, snapshot)
        self.assertEqual(moved['header'], plan['header'])
        for index in (0, 1):
            self.assertEqual(moved['trace'][index]['src']['addend'], plan['trace'][index]['src']['addend'] + 256)
            self.assertEqual(moved['trace'][index]['value'], plan['trace'][index]['value'] + 256)
        self.assertEqual(moved['trace'][2:], plan['trace'][2:])

    def test_identity_translation(self):
        plan = fixture()
        self.assertEqual(translate_plan(plan, 0, 1024, 1024), plan)

    def test_requires_space_for_the_entire_old_arena(self):
        with self.assertRaisesRegex(ValueError, 'contain'):
            translate_plan(fixture(), 256, 1024, 1024)
        for delta in (-256, 1, 1.5):
            with self.assertRaises(ValueError):
                translate_plan(fixture(), delta, 1024, 2048)

    def test_rejects_unknown_events_and_outside_pointers(self):
        plan = fixture()
        plan['trace'].append({'kind': 'unmodelled'})
        with self.assertRaisesRegex(ValueError, 'unknown'):
            translate_plan(plan, 256, 1024, 1280)
        plan = fixture()
        plan['trace'][0]['src']['addend'] = 1024
        with self.assertRaisesRegex(ValueError, 'outside'):
            translate_plan(plan, 256, 1024, 1280)


@unittest.skipUnless((ROOT / 'results/2026-12-08-layer0-shared-output/model.rknn').exists(), 'Layer-0 archive missing')
class TypedArenaGrowth(unittest.TestCase):
    def setUp(self):
        try:
            from rknn.fbs.SubModel import SubModel
            from rk1828_shell_build import parse_submodel, build_submodel
        except ImportError:
            self.skipTest('toolkit FlatBuffer bindings are required')
        self.root_type, self.parse, self.build = SubModel, parse_submodel, build_submodel
        self.blob = (ROOT / 'results/2026-12-08-layer0-shared-output/model.rknn').read_bytes()
        self.layout = parse_layout(self.blob)
        self.values = self.parse(self.root_type.GetRootAs(self.blob, self.layout['sub_fbs_offset']))

    def test_updates_all_five_size_declarations_without_changing_command(self):
        old_size = self.values['internal_size']
        grown = grow_arena(self.blob, old_size + 65536)
        values = self.parse(self.root_type.GetRootAs(grown, self.layout['sub_fbs_offset']))
        self.assertEqual(values['internal_size'], old_size + 65536)
        self.assertEqual(values['task']['memory_info']['internal_size'], old_size + 65536)
        self.assertEqual(values['memalloc']['internal'], old_size + 65536)
        self.assertEqual(values['memalloc']['total'], self.values['memalloc']['total'] + 65536)
        arena = next(tensor for tensor in values['tensors'] if tensor['category'] == 7)
        self.assertEqual(arena['plan_size'], old_size + 65536)
        start = self.layout['sub_fbs_offset']
        end = start + self.layout['sub_fbs_size']
        self.assertEqual(grown[:start], self.blob[:start])
        self.assertEqual(grown[end:], self.blob[end:])
        self.assertEqual(values['tensors'][:3], self.values['tensors'][:3])

    def test_rejects_shrink_unaligned_and_overflow_sizes(self):
        old = self.values['internal_size']
        for size in (old - 256, old + 1, 1 << 64):
            with self.assertRaises(ValueError):
                grow_arena(self.blob, size)

    def test_rejects_inconsistent_metadata_instead_of_guessing_by_value(self):
        values = copy.deepcopy(self.values)
        values['task']['memory_info']['internal_size'] += 256
        payload = self.build(values)
        source = bytearray(self.blob)
        start = self.layout['sub_fbs_offset']
        source[start:start + self.layout['sub_fbs_size']] = payload + bytes(self.layout['sub_fbs_size'] - len(payload))
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            grow_arena(bytes(source), self.values['internal_size'] + 65536)
