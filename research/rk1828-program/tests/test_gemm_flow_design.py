import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
from rk1828_gemm_flow_design import build
from rk1828_layer0_segment_gen import segments


def fixture():
    classes = {0: 0x40802215, 1: 0x40804411, 2: 0x40804411,
               3: 0x40804411, 4: 0x40802211, 12: 0x40802290,
               187: 0x40802211, 188: 0x40802211, 189: 0x40802211}
    trace = []
    for index in range(190):
        trace.append({'kind': 'v', 'addr': 0xFFF04010,
                      'words': [classes.get(index, 0)] + [0] * 31})
        if index == 12:
            trace += [{'kind': 'v', 'addr': 0xFFF01020,
                       'words': [0, 0, 0, 575, 279 << 16, (279 << 16) | 575, 279]},
                      {'kind': 'w', 'addr': 0xFFF0106C,
                       'src': {'slot': 'internal_addr', 'addend': 322560}},
                      {'kind': 'w', 'addr': 0xFFF04030,
                       'src': {'slot': 'internal_addr', 'addend': 645120}}]
        if index >= 187:
            count = 30208 if index == 189 else 65536
            trace[-1]['words'][5] = ((count - 1) << 16) | (count - 1)
            rdma = [0] * 28
            rdma[6] = count - 1
            trace += [{'kind': 'v', 'addr': 0xFFF05020, 'words': rdma},
                      {'kind': 'w', 'addr': 0xFFF05054,
                       'src': {'slot': 'internal_addr', 'addend': 322560 + (index - 187) * 131072}}]
        trace.append({'kind': 'w', 'addr': 0xFFF00808, 'value': 24})
    trace.append({'kind': 'poll', 'addr': 2000})
    return {'header': {}, 'trace': trace}


class CompactGemmFlow(unittest.TestCase):
    def test_preserves_compaction_before_gemm_and_rebinds_consumers(self):
        original = fixture()
        snapshot = copy.deepcopy(original)
        result = segments(build(original)['trace'])
        self.assertEqual(original, snapshot)
        self.assertEqual(len(result), 10)
        self.assertEqual(result[4][0]['words'][0], 0x40802211)
        self.assertEqual(result[5][0]['words'][0], 0x40802290)
        source = next(event['src'] for event in result[5] if event.get('addr') == 0xFFF0106C)
        self.assertEqual(source, {'slot': 'internal_addr', 'addend': 0})
        for index in range(3):
            source = next(event['src'] for event in result[index + 6] if event.get('addr') == 0xFFF05054)
            self.assertEqual(source['addend'], 0x100000 + index * 131072)
            expected = 0x75FF75FF if index == 2 else 0xFFFFFFFF
            self.assertEqual(result[index + 6][0]['words'][5], expected)

    def test_output_copy_extent_does_not_exceed_the_tensor(self):
        result = segments(build(fixture())['trace'])
        counts = []
        for segment in result[6:9]:
            dpu = next(event['words'] for event in segment if event.get('addr') == 0xFFF04010)
            rdma = next(event['words'] for event in segment if event.get('addr') == 0xFFF05020)
            count = (dpu[5] & 0xFFFF) + 1
            self.assertEqual(rdma[6] + 1, count)
            counts.append(count)
        self.assertEqual(counts, [65536, 65536, 30208])
        self.assertEqual(sum(counts), 280 * 576)

    def test_rejects_unsupported_geometry(self):
        plan = fixture()
        next(event for event in plan['trace'] if event.get('addr') == 0xFFF01020)['words'][3] = 191
        with self.assertRaisesRegex(ValueError, 'geometry'):
            build(plan)

    def test_rejects_missing_compaction_descriptor(self):
        plan = fixture()
        segments(plan['trace'])[4][0]['words'][0] = 0x40802290
        with self.assertRaisesRegex(ValueError, 'segment 4'):
            build(plan)
