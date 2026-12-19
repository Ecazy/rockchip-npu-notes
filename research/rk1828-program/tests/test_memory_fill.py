import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rk1828_memory_fill import TILE_BYTES, build
from rk1828_plan_capture import DESTINATION, GROUPS, KICK, SOURCE


def pointer(address, slot, offset):
    base = {'internal_addr': 0x4440000, 'io_addr0': 0x2220000, 'io_addr1': 0x3330000}[slot]
    return {'kind': 'w', 'addr': address, 'value': base + offset, 'src': {'slot': slot, 'addend': offset}}


def fixture():
    first, raw_copy = [], []
    for address, size in GROUPS.items():
        words = [0] * size
        if address == 0xFFF04010:
            words[:2] = [0x40804411, 0xF8000000]
            words[4:7] = [0x1170000, 0x11F011F, 279]
        elif address == 0xFFF05020:
            words[0] = 0x440005
        first.append({'kind': 'v', 'addr': address, 'words': words})
        words = [0] * size
        if address == 0xFFF04010:
            words[:2] = [0x40802211, 0xF8000000]
            words[5] = 0xFFFFFFFF
        elif address == 0xFFF05020:
            words[:8] = [0x220005, 2048, 1, 2048, 0, 0, 65535, 0]
        raw_copy.append({'kind': 'v', 'addr': address, 'words': words})
    first += [pointer(DESTINATION, 'internal_addr', 0), pointer(SOURCE, 'io_addr0', 0),
              {'kind': 'poll', 'addr': 0x7d0}, {'kind': 'w', 'addr': KICK, 'value': 24}]
    raw_copy += [pointer(DESTINATION, 'io_addr1', 0), pointer(SOURCE, 'internal_addr', TILE_BYTES),
                 {'kind': 'poll', 'addr': 0x7d0}, {'kind': 'w', 'addr': KICK, 'value': 24}]
    trace = first + [{'kind': 'w', 'addr': KICK, 'value': 24} for _ in range(182)]
    trace += raw_copy * 3 + [{'kind': 'poll', 'addr': 0x7d0}]
    return {'header': {}, 'trace': trace}


class MemoryFillTests(unittest.TestCase):
    def test_covers_every_internal_byte_once_and_echoes_last_full_tile(self):
        profile = fixture()
        saved = copy.deepcopy(profile)
        plan, report = build(profile, 6828288)
        self.assertEqual(profile, saved)
        ranges = [(0, TILE_BYTES)] + [(item['destination'], item['destination'] + item['bytes'])
                                    for item in report['transfers'] if item['destination_slot'] == 'internal_addr']
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], 6828288)
        self.assertTrue(all(left[1] == right[0] for left, right in zip(ranges, ranges[1:])))
        self.assertEqual(report['echo_source'] + TILE_BYTES, 6828288)
        self.assertEqual(sum(event.get('addr') == KICK for event in plan['trace']), report['submissions'])
        self.assertEqual(sum(event['kind'] == 'poll' for event in plan['trace']), report['submissions'] + 1)

    def test_every_copy_has_matching_counts_and_stays_in_bounds(self):
        plan, report = build(fixture(), TILE_BYTES + 256)
        dpu_counts = [(event['words'][5] & 65535) + 1 for event in plan['trace']
                      if event.get('kind') == 'v' and event['addr'] == 0xFFF04010][1:]
        rdma_counts = [event['words'][6] + 1 for event in plan['trace']
                       if event.get('kind') == 'v' and event['addr'] == 0xFFF05020][1:]
        self.assertEqual(dpu_counts, rdma_counts)
        self.assertEqual(dpu_counts, [128, 65536, 65536, 30208])
        self.assertEqual(report['transfers'][0]['bytes'], 256)

    def test_rejects_invalid_arena_and_incoherent_copy_profile(self):
        for size in (0, TILE_BYTES - 256, TILE_BYTES + 1, True, 1 << 30):
            with self.assertRaises(ValueError):
                build(fixture(), size)
        profile = fixture()
        copies = [event for event in profile['trace'] if event.get('kind') == 'v' and event['addr'] == 0xFFF05020]
        copies[1]['words'][6] = 127
        with self.assertRaisesRegex(ValueError, 'coherent'):
            build(profile, 6828288)


if __name__ == '__main__':
    unittest.main()
