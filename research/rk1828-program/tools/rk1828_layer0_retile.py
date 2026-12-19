#!/usr/bin/env python3
"""Retile the admitted Layer-0 down projection while retaining its write skeleton.

The first three blocks must have equal sizes so the third can retain inherited
configuration. All other submissions, descriptors, strides, weights and waits
remain byte-for-byte equivalent at the plan-event level.
"""
import argparse
import copy
import json
from pathlib import Path

from rk1828_gemm_schedule import extract
from rk1828_gemm_tiling import row_tiles
from rk1828_layer0_segment_gen import segments

FIRST, LAST = 182, 185
BASES = {0xFFF0106C: 1505280, 0xFFF04030: 0, 0xFFF05050: 322560}


def retile(plan, alignment=16):
    chain = segments(plan['trace'])
    if len(chain) != 191:
        raise ValueError('requires the admitted 191-segment Layer-0 plan')
    original = [task for task in extract(plan['trace'])['tasks'] if FIRST <= task['segment'] <= LAST]
    if [(task['rows'], task['columns'], task['inner']) for task in original] != [
            (85, 576, 1536), (85, 576, 1536), (85, 576, 1536), (25, 576, 1536)]:
        raise ValueError('unexpected down projection geometry')
    blocks = row_tiles(280, 1536, alignment)
    if len(blocks) != 4 or len(set(blocks[:3])) != 1:
        raise ValueError('requires four blocks with equal first three blocks')
    result = copy.deepcopy(plan)
    changed = segments(result['trace'])
    previous_row, next_row = 0, 0
    for index, old, rows in zip(range(FIRST, LAST + 1), original, blocks):
        seen = set()
        for event in changed[index]:
            address = event.get('addr')
            if event.get('kind') == 'v':
                words = event['words']
                if address == 0xFFF01020:
                    words[4] = (rows - 1) << 16
                    words[5] = ((rows - 1) << 16) | 1535
                    words[6] = rows - 1
                elif address == 0xFFF03020:
                    words[1] = rows - 1
                elif address == 0xFFF04010:
                    if words[0] != 0x40802290 or words[10] != 280:
                        raise ValueError('unexpected down DPU descriptor')
                    words[4] = words[6] = rows - 1
                    words[11] = 280 - rows
                elif address == 0xFFF05020:
                    if words[0] != 0x22000E or words[11] != 280:
                        raise ValueError('unexpected down RDMA descriptor')
                    words[4] = words[5] = rows - 1
                    words[10] = 280 - rows
            elif event.get('kind') == 'w' and address in BASES:
                expected = {'slot': 'internal_addr', 'addend': BASES[address] + previous_row * 32}
                if event.get('src') != expected:
                    raise ValueError('unexpected down buffer binding at %s' % hex(address))
                delta = (next_row - previous_row) * 32
                event['src']['addend'] += delta
                event['value'] = (event['value'] + delta) & 0xFFFFFFFF
                seen.add(address)
        if seen != set(BASES):
            raise ValueError('incomplete down buffer bindings')
        previous_row += old['rows']
        next_row += rows
    tasks = [task for task in extract(result['trace'])['tasks'] if FIRST <= task['segment'] <= LAST]
    if [task['rows'] for task in tasks] != blocks:
        raise ValueError('effective inherited geometry disagrees with requested tiles')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--alignment', type=int, default=16)
    arguments = parser.parse_args()
    original = json.loads(Path(arguments.plan).read_text())
    result = retile(original, arguments.alignment)
    Path(arguments.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({'old_rows': [85, 85, 85, 25], 'new_rows': row_tiles(280, 1536, arguments.alignment),
                      'submissions': 190, 'scope': 'down projection row tiling only'}))


if __name__ == '__main__':
    main()
