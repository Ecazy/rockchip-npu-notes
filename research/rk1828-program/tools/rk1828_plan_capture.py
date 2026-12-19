"""Insert bounded physical-memory snapshots while restoring inherited configuration.

This is an observation-plan constructor, not a semantic tensor decoder or a graph
compiler. Device admission of the copied internal destination is separate.
"""
import copy

from rk1828_layer0_segment_gen import KICK, segments

GROUPS = {0xFFF04010: 32, 0xFFF04090: 4, 0xFFF05020: 28}
DESTINATION = 0xFFF04030
SOURCE = 0xFFF05054


def insert_capture(plan, after_kick, source, destination, length, old_size, arena_size):
    numbers = (after_kick, source, destination, length, old_size, arena_size)
    if any(type(value) is not int for value in numbers):
        raise ValueError('capture geometry must contain integers')
    if min(source, destination) < 0 or length <= 0 or any(value % 256 for value in numbers[1:]):
        raise ValueError('capture spans and arenas require positive 256-aligned geometry')
    if source + length > old_size or destination < old_size or destination + length > arena_size:
        raise ValueError('source must stay in the old arena and capture must use a disjoint extension')
    chain = segments(plan['trace'])
    if not 0 <= after_kick < len(chain) - 1:
        raise ValueError('capture requires a producer kick and a following completion poll')
    following_polls = [event for event in chain[after_kick + 1] if event.get('kind') == 'poll']
    if not following_polls:
        raise ValueError('following segment must have a completion poll')
    template = chain[-4]
    groups = {event['addr']: event for event in template if event.get('kind') == 'v'}
    if set(groups) != set(GROUPS) or any(len(groups[address]['words']) != size for address, size in GROUPS.items()):
        raise ValueError('requires the admitted complete output-copy profile')
    dpu = groups[0xFFF04010]['words']
    rdma = groups[0xFFF05020]['words']
    if dpu[:2] != [0x40802211, 0xF8000000] or dpu[4:7] != [0, 0xFFFFFFFF, 0] or rdma[:8] != [0x220005, 2048, 1, 2048, 0, 0, 65535, 0]:
        raise ValueError('requires matching full-chunk DPU/RDMA output-copy geometry')
    ports = [event['addr'] for event in template if event.get('kind') == 'w' and event['addr'] != KICK]
    if sorted(ports) != sorted((DESTINATION, SOURCE)) or any(event.get('kind') not in ('v', 'w', 'poll') for event in template):
        raise ValueError('copy profile has unmodelled register effects')
    if sum(event.get('addr') == KICK for event in template) != 1:
        raise ValueError('copy profile requires exactly one kick')
    if next(event['value'] for event in template if event.get('addr') == KICK) != 24:
        raise ValueError('requires the admitted DPU/RDMA kick mask')
    states = {}
    bases = set()
    for event in sum(chain[:after_kick + 1], []):
        pointer = event.get('src')
        if pointer and pointer['slot'] == 'internal_addr':
            bases.add((event['value'] - pointer['addend']) & 0xFFFFFFFF)
        for address, size in GROUPS.items():
            if event.get('kind') == 'v' and event['addr'] == address:
                if len(event['words']) != size or event.get('srcs'):
                    raise ValueError('unmodelled inherited group geometry')
                states[address] = [copy.deepcopy(event)]
            elif address <= event.get('addr', -1) < address + 4 * size and event.get('kind') not in ('r', 'poll'):
                if event.get('kind') != 'w' or event['addr'] % 4 or address not in states:
                    raise ValueError('unmodelled partial configuration update')
                states[address].append(copy.deepcopy(event))
    if set(states) != set(GROUPS) or len(bases) != 1:
        raise ValueError('all overwritten groups and one internal runtime base must be known')
    internal_base = bases.pop()
    prefix = copy.deepcopy(sum(chain[:after_kick + 1], []))
    injected = []
    for offset in range(0, length, 131072):
        count = min(131072, length - offset) // 2
        injected.append(copy.deepcopy(following_polls[0]))
        for original in template:
            if original.get('kind') == 'poll':
                continue
            event = copy.deepcopy(original)
            if event.get('kind') == 'v' and event['addr'] == 0xFFF04010:
                event['words'][5] = ((count - 1) << 16) | (count - 1)
            elif event.get('kind') == 'v' and event['addr'] == 0xFFF05020:
                event['words'][6] = count - 1
            elif event.get('kind') == 'w' and event['addr'] in (DESTINATION, SOURCE):
                addend = (destination if event['addr'] == DESTINATION else source) + offset
                event['src'] = {'slot': 'internal_addr', 'addend': addend}
                event['value'] = (internal_base + addend) & 0xFFFFFFFF
            injected.append(event)
    injected.append(copy.deepcopy(following_polls[0]))
    for address in GROUPS:
        injected += states[address]
    suffix = copy.deepcopy(sum(chain[after_kick + 1:], []))
    suffix.pop(next(index for index, event in enumerate(suffix) if event.get('kind') == 'poll'))
    result = copy.deepcopy(plan)
    result['trace'] = prefix + injected + suffix
    report = {'after_kick': after_kick, 'source_span': [source, source + length],
              'capture_span': [destination, destination + length],
              'added_submissions': (length + 131071) // 131072,
              'restored_groups': [hex(address) for address in GROUPS],
              'layout': 'physical bytes; no logical tensor semantics inferred'}
    return result, report
