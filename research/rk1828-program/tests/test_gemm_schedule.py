import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
from rk1828_gemm_schedule import CNA, DPU, extract


def configure(rows=85, columns=576, inner=1536):
    words = [0] * 32
    words[0] = 0x2222
    words[3] = columns - 1
    words[4] = (rows - 1) << 16
    words[5] = ((rows - 1) << 16) | (inner - 1)
    words[6] = rows - 1
    return [{'kind': 'v', 'addr': CNA, 'words': words},
            {'kind': 'v', 'addr': DPU, 'words': [0x408022D0] + [0] * 31}]


def kick(value=29):
    return {'kind': 'w', 'addr': 0xFFF00808, 'value': value}


class EffectiveGemmSchedule(unittest.TestCase):
    def test_counts_inherited_submissions(self):
        trace = configure() + [kick(), kick(), kick()] + configure(rows=25) + [kick()]
        tasks = extract(trace)['tasks']
        self.assertEqual([task['rows'] for task in tasks], [85, 85, 85, 25])
        self.assertEqual([task['geometry_inherited'] for task in tasks], [False, True, True, False])
        self.assertEqual(sum(task['rows'] for task in tasks), 280)

    def test_disabled_cna_does_not_turn_a_copy_into_gemm(self):
        record = extract(configure() + [kick(), kick(24), kick()])
        self.assertEqual([task['segment'] for task in record['tasks']], [0, 2])

    def test_halfword_updates_and_runtime_pointer_provenance(self):
        trace = configure() + [kick(),
                               {'kind': 'v16', 'addr': CNA + 18, 'words': [24]},
                               {'kind': 'w', 'addr': CNA + 20, 'value': (24 << 16) | 1535},
                               {'kind': 'w', 'addr': CNA + 24, 'value': 24},
                               {'kind': 'w', 'addr': 0xFFF0106C, 'value': 0,
                                'src': {'slot': 'internal_addr', 'addend': 8160}}, kick()]
        task = extract(trace)['tasks'][-1]
        self.assertEqual((task['rows'], task['columns'], task['inner']), (25, 576, 1536))
        self.assertEqual(task['fields']['0xfff0106c']['src'], {'slot': 'internal_addr', 'addend': 8160})

    def test_rejects_disagreeing_row_fields(self):
        trace = configure() + [{'kind': 'w', 'addr': CNA + 24, 'value': 24}, kick()]
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            extract(trace)

    def test_preserves_unclassified_active_cna(self):
        record = extract([{'kind': 'w', 'addr': CNA, 'value': 0x3333}, kick()])
        self.assertEqual(record['tasks'], [])
        self.assertEqual(record['unclassified_cna_kicks'][0]['cna_class'], 0x3333)

    def test_rejects_unknown_effects(self):
        with self.assertRaisesRegex(ValueError, 'unknown event'):
            extract(configure() + [{'kind': 'unknown'}, kick()])
