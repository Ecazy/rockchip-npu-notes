"""Replace the admitted Layer-0 input conversion with one equivalent kernel.

The standalone RMSNorm profile provides a direct planar-to-native load. All seven
arithmetic stages must have the same group payloads as the existing whole layer.
Only the five-stage input preparation is replaced; arithmetic and weights stay put.
"""
import copy

from rk1828_layer0_segment_gen import segments


def groups(block):
    payloads = {}
    for event in block:
        if event.get('kind') == 'v':
            if event['addr'] in payloads:
                raise ValueError('repeated group writes require an ordered kernel comparison')
            payloads[event['addr']] = event['words']
    return payloads


def replace(plan, rms_profile):
    old = segments(plan['trace'])
    profile = segments(rms_profile['trace'])
    if len(old) != 191 or len(profile) < 8:
        raise ValueError('requires the admitted whole layer and a complete RMSNorm profile')
    expected = [0x40802215, 0x40804411, 0x40804411, 0x40804411, 0x40802211]
    for index, class_word in enumerate(expected):
        words = groups(old[index]).get(0xFFF04010, [])
        if len(words) != 32 or words[0] != class_word:
            raise ValueError('unexpected original input-preparation stages')
    for old_index, new_index in zip(range(5, 12), range(1, 8)):
        if groups(old[old_index]) != groups(profile[new_index]):
            raise ValueError('RMSNorm arithmetic kernel mismatch at stage %d' % old_index)
    initial = groups(profile[0])
    dpu = initial.get(0xFFF04010, [])
    rdma = initial.get(0xFFF05020, [])
    if len(dpu) != 32 or dpu[:2] != [0x40804411, 0xF8000000] or dpu[4:7] != [0x1170000, 0x11F011F, 279]:
        raise ValueError('unexpected direct input conversion geometry')
    if len(rdma) != 28 or rdma[0] != 0x440005:
        raise ValueError('unexpected direct input load family')
    old_payload = next(index for index, event in enumerate(old[0]) if event.get('kind') == 'v')
    profile_payload = next(index for index, event in enumerate(profile[0]) if event.get('kind') == 'v')
    direct = copy.deepcopy(profile[0][profile_payload:])
    bases = {}
    for event in plan['trace']:
        source = event.get('src')
        if source:
            base = (event['value'] - source['addend']) & 0xFFFFFFFF
            if source['slot'] in bases and bases[source['slot']] != base:
                raise ValueError('inconsistent whole-layer runtime pointer model')
            bases[source['slot']] = base
    destination = [event['src'] for event in old[4] if event.get('addr') == 0xFFF04030 and event.get('src')]
    source_input = [event['src'] for event in old[0] if event.get('addr') == 0xFFF05054 and event.get('src')]
    if len(destination) != 1 or destination[0]['slot'] != 'internal_addr':
        raise ValueError('unknown original native input destination')
    if len(source_input) != 1 or source_input[0] != {'slot': 'io_addr0', 'addend': 0}:
        raise ValueError('requires the admitted planar host input')
    bindings = {0xFFF04030: destination[0], 0xFFF05054: source_input[0]}
    seen = set()
    for event in direct:
        source = event.get('src')
        if source:
            address = event['addr']
            if address not in bindings:
                raise ValueError('unmodelled pointer in direct input kernel')
            event['src'] = dict(bindings[address])
            event['value'] = (bases[event['src']['slot']] + event['src']['addend']) & 0xFFFFFFFF
            seen.add(address)
    if seen != set(bindings):
        raise ValueError('incomplete direct input kernel bindings')
    result = copy.deepcopy(plan)
    result['trace'] = copy.deepcopy(old[0][:old_payload]) + direct + copy.deepcopy(sum(old[5:], []))
    return result
