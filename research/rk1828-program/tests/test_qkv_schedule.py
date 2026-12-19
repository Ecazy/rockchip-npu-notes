import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rk1828_qkv_schedule import COLUMNS, CONSUMERS, GROUPS, INPUT, KICK, OLD_OUTPUT, OUTPUT, PRODUCERS, build
from rk1828_weight_build import MATRICES
from test_plan_capture import states_at_kicks


def pointer(address, slot, addend):
    base = 0x4440000 if slot == 'internal_addr' else 0x1110000
    return {'kind': 'w', 'addr': address, 'value': base + addend, 'src': {'slot': slot, 'addend': addend}}


def fixture():
    trace = []
    for index in range(186):
        role = next((role for role in PRODUCERS if PRODUCERS[role] == index), None)
        consumer = next((role for role in CONSUMERS if index in CONSUMERS[role]), None)
        if index == 0 or role:
            for address, size in GROUPS.items():
                words = [index + 100] * size
                if role and address == 0xFFF04010:
                    columns = COLUMNS[role]
                    words[0] = 0x40802290
                    words[4:7] = [279, ((columns - 1) << 16) | (columns - 1), 279]
                elif role and address == 0xFFF01020:
                    words[3:7] = [COLUMNS[role] - 1, 279 << 16, (279 << 16) | 575, 279]
                elif role and address == 0xFFF03020:
                    words[1:3] = [279, COLUMNS[role] - 1]
                trace.append({'kind': 'v', 'addr': address, 'words': words})
        if role:
            trace += [pointer(0xFFF0106C, 'internal_addr', 322560),
                      pointer(0xFFF01070, 'const_addr', MATRICES['W' + role + 'T']),
                      pointer(OUTPUT, 'internal_addr', OLD_OUTPUT)]
        elif consumer:
            head = (index - CONSUMERS[consumer][0]) % (COLUMNS[consumer] // 64)
            trace += [pointer(OUTPUT, 'internal_addr', 0x200000 + head * 35840),
                      pointer(INPUT, 'internal_addr', OLD_OUTPUT + head * 35840)]
        trace += [{'kind': 'poll', 'addr': 0x7d0}, {'kind': 'w', 'addr': KICK, 'value': 13 if role else 24}]
    trace.append({'kind': 'poll', 'addr': 0x7d0})
    return {'header': {}, 'trace': trace}


class QkvSchedulingTests(unittest.TestCase):
    def test_disjoint_native_allocations_and_unchanged_kick_count(self):
        source = fixture()
        saved = copy.deepcopy(source)
        plan, report = build(source)
        self.assertEqual(source, saved)
        self.assertEqual(len(states_at_kicks(plan)), 186)
        self.assertEqual(report['arena_bytes'], 6828288)
        allocations = list(report['allocations'].values())
        self.assertEqual([item['bytes'] for item in allocations], [322560, 107520, 107520])
        for previous, following in zip(allocations, allocations[1:]):
            self.assertEqual(previous['offset'] + previous['bytes'] + 256, following['offset'])
        self.assertEqual(sum(event['kind'] == 'poll' for event in plan['trace']), 187)

    def test_each_moved_kick_materializes_exact_original_state_except_declared_ports(self):
        original = fixture()
        reference = states_at_kicks(original)
        for schedule, order in (('interleaved', ('q', 'k', 'v')), ('clustered', ('v', 'k', 'q'))):
            result, report = build(original, schedule, order)
            actual = states_at_kicks(result)
            for location, index in enumerate(report['original_kick_indices']):
                expected = dict(reference[index])
                for port, addend in report['relocated_ports'].get(str(index), {}).items():
                    expected[port] = 0x4440000 + addend
                self.assertEqual(actual[location], expected, (schedule, location, index))

    def test_clustered_schedule_respects_tensor_lifetimes(self):
        _, report = build(fixture(), 'clustered')
        self.assertEqual(report['original_kick_indices'][8:11], [8, 27, 34])
        self.assertEqual([report['allocations'][role]['birth'] for role in ('q', 'k', 'v')], [8, 9, 10])
        self.assertTrue(all(allocation['last_use'] > allocation['birth'] for allocation in report['allocations'].values()))

    def test_rejects_wrong_geometry_pointer_contract_and_invalid_order(self):
        for change in ('geometry', 'pointer', 'span'):
            plan = fixture()
            if change == 'geometry':
                next(event for event in plan['trace'] if event.get('kind') == 'v' and event['addr'] == 0xFFF04010 and event['words'][0] == 0x40802290)['words'][4] = 287
            elif change == 'pointer':
                next(event for event in plan['trace'] if event.get('addr') == 0xFFF0106C)['src']['addend'] = 0
            else:
                next(event for event in plan['trace'] if event.get('addr') == INPUT)['src']['addend'] = 0
            with self.assertRaises(ValueError):
                build(plan)
        with self.assertRaises(ValueError):
            build(fixture(), 'clustered', ('q', 'q', 'v'))


if __name__ == '__main__':
    unittest.main()
