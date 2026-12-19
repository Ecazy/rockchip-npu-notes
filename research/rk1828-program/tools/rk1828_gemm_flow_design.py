#!/usr/bin/env python3
"""Construct the fixed Layer-0 Q projection with its required compacting stage.

    rk1828_gemm_flow_design.py --plan layer-plan.json --out q-plan.json

The reference plan supplies the measured descriptors, initialization and completion
protocol. This constructs a different chain; it does not infer unknown descriptors
or support shapes other than 280x576x576. C-1709 binds the compacting stage.
"""
import argparse
import copy
import json

from rk1828_layer0_segment_gen import SENTINEL, segments


def build(plan):
    chain = segments(plan['trace'])
    expected = {0: 0x40802215, 1: 0x40804411, 2: 0x40804411,
                3: 0x40804411, 4: 0x40802211, 12: 0x40802290,
                187: 0x40802211, 188: 0x40802211, 189: 0x40802211}
    if len(chain) != 191:
        raise ValueError('requires the measured 191-segment Layer-0 plan')
    for index, descriptor in expected.items():
        groups = [event['words'] for event in chain[index]
                  if event.get('kind') == 'v' and event.get('addr') == 0xFFF04010]
        if len(groups) != 1 or groups[0][0] != descriptor:
            raise ValueError('unexpected descriptor at segment %d' % index)
    source = next(event['src'] for event in chain[12] if event.get('addr') == 0xFFF0106C)
    if source != {'slot': 'internal_addr', 'addend': 322560}:
        raise ValueError('unexpected Q input binding')
    geometry = next(event['words'] for event in chain[12] if event.get('addr') == 0xFFF01020)
    if geometry[3:7] != [575, 279 << 16, (279 << 16) | 575, 279]:
        raise ValueError('requires Q geometry M=280, N=576, K=576')
    result = copy.deepcopy(plan)
    trace = copy.deepcopy(sum(chain[:5], []))
    multiplication = copy.deepcopy(chain[12])
    for event in multiplication:
        if event.get('addr') == 0xFFF0106C:
            event['src'] = {'slot': 'internal_addr', 'addend': 0}
        elif event.get('addr') == 0xFFF04030:
            event['src'] = {'slot': 'internal_addr', 'addend': 0x100000}
    trace += multiplication
    for index in (187, 188, 189):
        output = copy.deepcopy(chain[index])
        for event in output:
            if event.get('addr') == 0xFFF05054:
                event['src']['addend'] += 0x100000 - 322560
        trace += output
    trace += copy.deepcopy(chain[190])
    for event in trace:
        source = event.get('src')
        if source:
            event['value'] = SENTINEL[source['slot']] + source['addend']
    result['trace'] = trace
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--out', required=True)
    arguments = parser.parse_args()
    with open(arguments.plan) as stream:
        plan = build(json.load(stream))
    with open(arguments.out, 'w') as stream:
        json.dump(plan, stream, indent=2)
    print('Q flow: read + 3 packs + compact + GEMM + 3 writes')


if __name__ == '__main__':
    main()
