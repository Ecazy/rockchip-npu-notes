import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
from rk1828_gemm_schedule import extract
from rk1828_layer0_retile import BASES, retile
from rk1828_layer0_segment_gen import segments


def fixture():
    trace, row = [], 0
    for index in range(190):
        rows = 25 if index == 185 else 85
        if index in (182, 183, 185):
            cna = [0] * 32
            cna[0], cna[3], cna[4], cna[5], cna[6] = 0x2222, 575, (rows - 1) << 16, ((rows - 1) << 16) | 1535, rows - 1
            cna[15], cna[16] = 4480, 1120
            dpu = [0] * 32
            dpu[0], dpu[4], dpu[6], dpu[10], dpu[11] = 0x40802290, rows - 1, rows - 1, 280, 280 - rows
            rdma = [0] * 28
            rdma[0], rdma[4], rdma[5], rdma[10], rdma[11] = 0x22000E, rows - 1, rows - 1, 280 - rows, 280
            trace += [{'kind': 'v', 'addr': address, 'words': words} for address, words in (
                (0xFFF01020, cna), (0xFFF03020, [0x10200200, rows - 1, 575, 0]),
                (0xFFF04010, dpu), (0xFFF05020, rdma))]
        if 182 <= index <= 185:
            for address, base in BASES.items():
                trace.append({'kind': 'w', 'addr': address, 'value': 0x04440000 + base + row * 32,
                              'src': {'slot': 'internal_addr', 'addend': base + row * 32}})
            row += rows
        trace += [{'kind': 'poll', 'addr': 2000},
                  {'kind': 'w', 'addr': 0xFFF00808, 'value': 29 if 182 <= index <= 185 else 24}]
    trace.append({'kind': 'poll', 'addr': 2000})
    return {'header': {}, 'trace': trace}


class LayerRowRetiling(unittest.TestCase):
    def test_default_retiles_only_down_and_preserves_inherited_skeleton(self):
        plan = fixture()
        saved = copy.deepcopy(plan)
        changed = retile(plan)
        self.assertEqual(plan, saved)
        original, modified = segments(plan['trace']), segments(changed['trace'])
        self.assertEqual([index for index, (old, new) in enumerate(zip(original, modified)) if old != new],
                         [182, 183, 184, 185])
        self.assertEqual([len(block) for block in original], [len(block) for block in modified])
        self.assertFalse(any(event['kind'] == 'v' for event in modified[184]))
        tasks = extract(changed['trace'])['tasks']
        self.assertEqual([task['rows'] for task in tasks], [80, 80, 80, 40])
        self.assertTrue(tasks[2]['geometry_inherited'])
        for index, row in zip(range(182, 186), (0, 80, 160, 240)):
            for event in modified[index]:
                if event.get('src'):
                    self.assertEqual(event['src']['addend'], BASES[event['addr']] + row * 32)

    def test_compiler_alignment_is_exact_identity(self):
        original = fixture()
        self.assertEqual(retile(original, 1), original)

    def test_rejects_foreign_buffer_layout(self):
        plan = fixture()
        next(event for event in plan['trace'] if event.get('src'))['src']['addend'] += 256
        with self.assertRaisesRegex(ValueError, 'binding'):
            retile(plan)

    def test_rejects_different_submission_skeleton(self):
        with self.assertRaisesRegex(ValueError, 'four blocks'):
            retile(fixture(), 32)
