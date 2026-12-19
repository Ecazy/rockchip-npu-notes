import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rk1828_plan_capture import DESTINATION, GROUPS, KICK, SOURCE, insert_capture


def fixture():
    trace = []
    for index in range(5):
        for address, size in GROUPS.items():
            words = [index + 100] * size
            if address == 0xFFF04010:
                words[0] = 0x40802211
                words[1] = 0xF8000000
                words[4] = words[6] = 0
                words[5] = 0xFFFFFFFF
            elif address == 0xFFF05020:
                words[:8] = [0x220005, 2048, 1, 2048, 0, 0, 65535, 0]
            trace.append({'kind': 'v', 'addr': address, 'words': words})
        for port, offset in ((SOURCE, 0), (DESTINATION, 0x100000)):
            trace.append({'kind': 'w', 'addr': port, 'value': 0x4440000 + offset,
                          'src': {'slot': 'internal_addr', 'addend': offset}})
        trace += [{'kind': 'poll', 'addr': 0x7d0}, {'kind': 'w', 'addr': KICK, 'value': 24}]
    trace.append({'kind': 'poll', 'addr': 0x7d0})
    return {'header': {}, 'trace': trace}


def states_at_kicks(plan):
    state, records = {}, []
    for event in plan['trace']:
        if event.get('kind') == 'v':
            for index, word in enumerate(event['words']):
                state[event['addr'] + index * 4] = word
        elif event.get('kind') == 'w':
            if event['addr'] == KICK:
                records.append(dict(state))
            else:
                state[event['addr']] = event['value']
    return records


class PlanCaptureTests(unittest.TestCase):
    def test_preserves_extra_idle_poll_after_consuming_only_the_completion_poll(self):
        from rk1828_emit_minconv import poll_owners
        plan = fixture()
        second_kick = [index for index, event in enumerate(plan['trace']) if event.get('addr') == KICK][1]
        plan['trace'].insert(second_kick, {'kind': 'poll', 'addr': 0x7d0})
        result, report = insert_capture(plan, 0, 0, 0x600000, 256, 0x600000, 0x650000)
        self.assertEqual(report['added_submissions'], 1)
        owners = poll_owners(result)
        self.assertEqual(owners[:5], [None, 0, 1, None, 2])
        self.assertEqual(sum(owner is None for owner in owners), 2)
        expected = states_at_kicks(plan)
        actual = states_at_kicks(result)
        self.assertEqual(expected, [actual[index] for index in (0, 2, 3, 4, 5)])

    def test_chunk_bounds_polls_and_input_immutability(self):
        plan = fixture()
        original = copy.deepcopy(plan)
        result, report = insert_capture(plan, 0, 0, 0x600000, 322560, 0x600000, 0x650000)
        self.assertEqual(plan, original)
        self.assertEqual(report['added_submissions'], 3)
        states = states_at_kicks(result)
        copies = states[1:4]
        counts = [(state[0xFFF04024] & 0xFFFF) + 1 for state in copies]
        self.assertEqual(counts, [65536, 65536, 30208])
        self.assertEqual([state[0xFFF05038] + 1 for state in copies], counts)
        self.assertEqual(copies[-1][DESTINATION] + counts[-1] * 2, 0x4440000 + 0x600000 + 322560)
        self.assertEqual(sum(event['kind'] == 'poll' for event in result['trace']), 9)

    def test_restores_full_groups_and_overlapping_symbolic_pointer_stores(self):
        plan = fixture()
        result, _ = insert_capture(plan, 0, 0, 0x600000, 322560, 0x600000, 0x650000)
        self.assertEqual(states_at_kicks(plan), [states_at_kicks(result)[index] for index in (0, 4, 5, 6, 7)])

    def test_restores_inherited_groups_when_next_segment_omits_them(self):
        plan = fixture()
        beginning = 7
        plan['trace'][beginning:beginning + 3] = []
        result, _ = insert_capture(plan, 0, 0, 0x600000, 256, 0x600000, 0x650000)
        self.assertEqual(states_at_kicks(plan), [states_at_kicks(result)[index] for index in (0, 2, 3, 4, 5)])

    def test_rejects_out_of_bounds_overlaps_alignment_and_unmodelled_state(self):
        for change in ({'source': 0x600000}, {'destination': 0x500000},
                       {'length': 1}, {'arena_size': 0x600000}, {'after_kick': -1}):
            arguments = dict(after_kick=0, source=0, destination=0x600000, length=256,
                             old_size=0x600000, arena_size=0x650000)
            arguments.update(change)
            with self.assertRaises(ValueError):
                insert_capture(fixture(), **arguments)
        plan = fixture()
        plan['trace'].pop(1)
        with self.assertRaisesRegex(ValueError, 'all overwritten groups'):
            insert_capture(plan, 0, 0, 0x600000, 256, 0x600000, 0x650000)


if __name__ == '__main__':
    unittest.main()
