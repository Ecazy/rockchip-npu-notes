#!/usr/bin/env python3
"""Read effective FP16 GEMM geometry at kicks, including inherited configuration.

This inventories the software configuration stream. Compiler tiling choices are
not hardware limits, and register snapshots do not prove hardware latch semantics.
"""
import argparse
import hashlib
import json
from pathlib import Path

from rk1828_plan_fields import STRIDE, effective_at_kicks

CNA = 0xFFF01020
DPU = 0xFFF04010
POINTERS = (0xFFF0106C, 0xFFF01070, 0xFFF04030, 0xFFF05050)
SELECTED = {CNA + 4 * index for index in range(7)} | {
    DPU, DPU + 16, DPU + 20, DPU + 24, DPU + 44} | set(POINTERS)


def extract(trace):
    if any(event.get('kind') not in set(STRIDE) | {'poll', 'r'} for event in trace):
        raise ValueError('unknown event prevents complete configuration tracking')
    tasks, unclassified = [], []
    previous_kick = -1
    for number, snapshot in enumerate(effective_at_kicks(trace, SELECTED, provenance=True)):
        fields = snapshot['fields']
        if snapshot['kick'] & 1:
            if fields[CNA]['value'] != 0x2222:
                unclassified.append({'segment': number, 'kick': snapshot['kick'],
                                     'cna_class': fields[CNA]['value']})
            else:
                required = [fields[CNA + 4 * index]['value'] for index in (3, 4, 5, 6)]
                if any(value is None for value in required):
                    raise ValueError('incomplete GEMM geometry at kick %d' % number)
                columns, rows, inner, repeated_rows = required
                rows = (rows >> 16) + 1
                if (inner >> 16) + 1 != rows or repeated_rows + 1 != rows:
                    raise ValueError('inconsistent GEMM row fields at kick %d' % number)
                tasks.append({'segment': number, 'kick_event': snapshot['event_index'],
                              'kick': snapshot['kick'], 'rows': rows,
                              'columns': columns + 1, 'inner': (inner & 0xFFFF) + 1,
                              'dpu_class': fields[DPU]['value'],
                              'geometry_inherited': all(writer <= previous_kick
                                                        for index in (3, 4, 5, 6)
                                                        for writer in fields[CNA + 4 * index]['writer_events']),
                              'fields': {hex(address): value for address, value in fields.items()}})
        previous_kick = snapshot['event_index']
    return {'tasks': tasks, 'unclassified_cna_kicks': unclassified,
            'scope': 'effective software geometry; no hardware capacity or completion inference'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--json', required=True)
    arguments = parser.parse_args()
    payload = Path(arguments.plan).read_bytes()
    record = extract(json.loads(payload)['trace'])
    record['plan_sha256'] = hashlib.sha256(payload).hexdigest()
    Path(arguments.json).write_text(json.dumps(record, indent=2))
    print(json.dumps([(task['rows'], task['columns'], task['inner']) for task in record['tasks']]))


if __name__ == '__main__':
    main()
