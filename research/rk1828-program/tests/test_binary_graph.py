import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
from rk1828_binary_graph import lower
from rk1828_layer0_segment_gen import segments


def profile():
    slots = {'io_addr0': 0x02220000, 'io_addr1': 0x03330000,
             'internal_addr': 0x04440000, 'io_addr2': 0x05550000}
    definitions = [
        (0x40802215, [(0xFFF04030, 'internal_addr', 976896), (0xFFF05054, 'io_addr0', 0)]),
        (0x40804411, [(0xFFF04030, 'internal_addr', 645120), (0xFFF05054, 'internal_addr', 976896)]),
        (0x40802215, [(0xFFF04030, 'internal_addr', 1308672), (0xFFF05054, 'io_addr1', 0)]),
        (0x40804411, [(0xFFF04030, 'internal_addr', 976896), (0xFFF05054, 'internal_addr', 1308672)]),
        (0x40802215, [(0xFFF04030, 'internal_addr', 0), (0xFFF05054, 'internal_addr', 645120),
                      (0xFFF05058, 'internal_addr', 976896), (0xFFF0505C, 'internal_addr', 976896), (0xFFF05050, 'internal_addr', 976896)]),
        (0x40804411, [(0xFFF04030, 'internal_addr', 331776), (0xFFF05054, 'internal_addr', 0)]),
    ]
    for index in range(3):
        definitions.append((0x40802211, [(0xFFF04030, 'io_addr2', index * 131072),
                                          (0xFFF05054, 'internal_addr', 331776 + index * 131072)]))
    trace = []
    for index, (class_word, pointers) in enumerate(definitions):
        words = [class_word] + [0] * 31
        if index == 0:
            words[4] = 0x1170023
        if index == 4:
            words[4:7] = [575, 0x11F011F, 575]
            words[16:18] = [0x90021C, 0x21C]
        trace += [{'kind': 'v', 'addr': 0xFFF04010, 'words': words},
                  {'kind': 'v', 'addr': 0xFFF04090, 'words': [0] * 4},
                  {'kind': 'v', 'addr': 0xFFF05020, 'words': [0] * 28}]
        for address, slot, offset in pointers:
            trace.append({'kind': 'w', 'addr': address, 'value': slots[slot] + offset,
                          'src': {'slot': slot, 'addend': offset}})
        trace += [{'kind': 'poll', 'addr': 2000}, {'kind': 'w', 'addr': 0xFFF00808, 'value': 24}]
    trace += [{'kind': 'poll', 'addr': 2000}, {'kind': 'w', 'addr': 28, 'value': 0},
              {'kind': 'w', 'addr': 32, 'value': 0xCAFFE000}, {'kind': 'r', 'addr': 44}]
    return {'header': {}, 'trace': trace}


def graph():
    return {'shape': [1, 280, 576], 'inputs': ['x', 'y'],
            'nodes': [{'op': 'Mul', 'inputs': ['t', 'y'], 'output': 'z'},
                      {'op': 'Add', 'inputs': ['x', 'y'], 'output': 't'}], 'output': 'z'}


class NativeBinaryGraph(unittest.TestCase):
    def test_owns_topological_order_and_reuses_native_intermediates(self):
        source = profile()
        snapshot = copy.deepcopy(source)
        plan, report = lower(graph(), source, 1640448)
        self.assertEqual(source, snapshot)
        self.assertEqual(report['node_order'], ['t', 'z'])
        self.assertEqual(report['submissions'], 10)
        blocks = segments(plan['trace'])
        first = next(event['words'] for event in blocks[4] if event.get('addr') == 0xFFF04010)
        second = next(event['words'] for event in blocks[5] if event.get('addr') == 0xFFF04010)
        self.assertEqual(first[16:18], [0x90021C, 0x21C])
        self.assertEqual(second[16:18], [0x90001A, 0x1A])
        producer = next(event['src'] for event in blocks[4] if event.get('addr') == 0xFFF04030)
        consumer = next(event['src'] for event in blocks[5] if event.get('addr') == 0xFFF05054)
        self.assertEqual(producer, consumer)

    def test_materialization_adds_three_conversions_without_moving_native_results(self):
        _, native = lower(graph(), profile(), 1640448)
        _, expanded = lower(graph(), profile(), 1640448, materialize=True)
        self.assertEqual(expanded['submissions'], native['submissions'] + 3)
        self.assertEqual(expanded['allocations'][:2], native['allocations'])
        intervals = [(entry['offset'], entry['offset'] + entry['reserved_bytes']) for entry in expanded['allocations']]
        self.assertTrue(all(start >= 1640448 and end <= expanded['required_internal_size'] for start, end in intervals))
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:])))

    def test_refuses_cycles_and_unknown_values(self):
        invalid = graph()
        invalid['nodes'][1]['inputs'][0] = 'z'
        with self.assertRaisesRegex(ValueError, 'cycle'):
            lower(invalid, profile(), 1640448)

    def test_refuses_other_shapes_and_insufficient_profile_memory(self):
        invalid = graph()
        invalid['shape'] = [1, 281, 576]
        with self.assertRaises(ValueError):
            lower(invalid, profile(), 1640448)
        with self.assertRaisesRegex(ValueError, 'span'):
            lower(graph(), profile(), 1024)

    def test_refuses_missing_third_io_context(self):
        invalid = profile()
        for event in invalid['trace']:
            if event.get('src', {}).get('slot') == 'io_addr2':
                del event['src']
        with self.assertRaisesRegex(ValueError, 'three'):
            lower(graph(), invalid, 1640448)

    def test_refuses_duplicate_outputs_and_unsupported_operations(self):
        invalid = graph()
        invalid['nodes'][0]['output'] = 't'
        with self.assertRaisesRegex(ValueError, 'unique'):
            lower(invalid, profile(), 1640448)
        invalid = graph()
        invalid['nodes'][0]['op'] = 'MatMul'
        with self.assertRaisesRegex(ValueError, 'Add/Mul'):
            lower(invalid, profile(), 1640448)
