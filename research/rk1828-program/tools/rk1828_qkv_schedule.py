"""Schedule the admitted Layer-0 Q/K/V region with disjoint native outputs.

The remaining layer stays a frozen kernel profile. This is a bounded branch
scheduler with explicit lifetimes, not a whole-graph compiler. Every moved kick
materializes its inherited five-group configuration after waiting for its predecessor.
"""
import copy

from rk1828_layer0_segment_gen import KICK, segments
from rk1828_weight_build import MATRICES

GROUPS = {0xFFF01020: 32, 0xFFF03020: 4, 0xFFF04010: 32,
          0xFFF04090: 4, 0xFFF05020: 28}
PRODUCERS = {'q': 8, 'k': 27, 'v': 34}
CONSUMERS = {'q': list(range(9, 27)), 'k': list(range(28, 34)), 'v': list(range(35, 44))}
COLUMNS = {'q': 576, 'k': 192, 'v': 192}
OUTPUT = 0xFFF04030
INPUT = 0xFFF05054
OLD_OUTPUT = 645120
OLD_SIZE = 6289920


def contexts(trace):
    state, result = {}, []
    for event in trace:
        address = event.get('addr', -1)
        if event.get('kind') == 'v' and address in GROUPS:
            if len(event['words']) != GROUPS[address] or event.get('srcs'):
                raise ValueError('unsupported group geometry or symbolic vector operands')
            state[address] = {'group': copy.deepcopy(event), 'scalars': {}}
        else:
            group = next((start for start, size in GROUPS.items() if start <= address < start + 4 * size), None)
            if group is not None and event.get('kind') not in ('r', 'poll'):
                if event.get('kind') != 'w' or address % 4 or group not in state:
                    raise ValueError('unsupported partial or uninitialized configuration')
                state[group]['scalars'].pop(address, None)
                state[group]['scalars'][address] = copy.deepcopy(event)
        if event.get('kind') == 'w' and address == KICK:
            result.append(copy.deepcopy(state))
    return result


def materialize(context, replacement):
    if set(context) != set(GROUPS):
        raise ValueError('all five inherited configuration groups must be known')
    output = []
    patched = set()
    for address in GROUPS:
        output.append(copy.deepcopy(context[address]['group']))
        for original in context[address]['scalars'].values():
            event = copy.deepcopy(original)
            if event['addr'] in replacement:
                source = event.get('src')
                if not source or source['slot'] != 'internal_addr':
                    raise ValueError('relocation requires a symbolic internal pointer')
                delta = replacement[event['addr']] - source['addend']
                source['addend'] += delta
                event['value'] = (event['value'] + delta) & 0xFFFFFFFF
                patched.add(event['addr'])
            output.append(event)
    if patched != set(replacement):
        raise ValueError('missing relocation port in inherited configuration')
    return output


def build(plan, schedule='interleaved', projection_order=('q', 'k', 'v'), relocate=True):
    if schedule not in ('interleaved', 'clustered') or sorted(projection_order) != ['k', 'q', 'v']:
        raise ValueError('requires interleaved/clustered schedule and a Q/K/V permutation')
    if schedule == 'interleaved' and tuple(projection_order) != ('q', 'k', 'v'):
        raise ValueError('interleaved control uses the original Q/K/V order')
    if not relocate and schedule != 'interleaved':
        raise ValueError('clustered producers require disjoint relocated outputs')
    chain = segments(plan['trace'])
    if len(chain) != 187:
        raise ValueError('requires the admitted 186-kick direct-input Layer-0 profile')
    inherited = contexts(plan['trace'])
    pointers, allocations, guard_spans, offset = {}, {}, [], OLD_SIZE
    for role in ('q', 'k', 'v'):
        index = PRODUCERS[role]
        block = chain[index]
        groups = {event['addr']: event['words'] for event in block if event.get('kind') == 'v'}
        dpu, cna, core = (groups.get(address, []) for address in (0xFFF04010, 0xFFF01020, 0xFFF03020))
        if len(dpu) != 32 or len(cna) != 32 or len(core) != 4:
            raise ValueError('each projection requires explicit CNA/CORE/DPU geometry')
        columns = COLUMNS[role]
        if dpu[0] != 0x40802290 or dpu[4:7] != [279, ((columns - 1) << 16) | (columns - 1), 279] or cna[3:7] != [columns - 1, 279 << 16, (279 << 16) | 575, 279] or core[1:3] != [279, columns - 1]:
            raise ValueError('unsupported projection geometry')
        actual = {event['addr']: event['src'] for event in block if event.get('src')}
        expected = {0xFFF0106C: {'slot': 'internal_addr', 'addend': 322560},
                    0xFFF01070: {'slot': 'const_addr', 'addend': MATRICES['W' + role + 'T']},
                    OUTPUT: {'slot': 'internal_addr', 'addend': OLD_OUTPUT}}
        if actual != expected:
            raise ValueError('projection input, packed weight or output contract differs')
        length = 280 * columns * 2
        placement = offset if relocate else OLD_OUTPUT
        allocations[role] = {'offset': placement, 'bytes': length, 'shape': [280, columns],
                             'layout': 'compact16', 'producer': index, 'consumers': CONSUMERS[role]}
        pointers[index] = {OUTPUT: placement}
        for consumer in CONSUMERS[role]:
            sources = [event['src'] for event in chain[consumer] if event.get('addr') == INPUT and event.get('src')]
            if len(sources) != 1 or sources[0]['slot'] != 'internal_addr':
                raise ValueError('consumer requires one native projection input')
            relative = sources[0]['addend'] - OLD_OUTPUT
            if relative < 0 or relative + 280 * 64 * 2 > length or relative % (280 * 64 * 2):
                raise ValueError('consumer head span exceeds its projection tensor')
            pointers[consumer] = {INPUT: placement + relative}
        guard_spans.append([offset + length, offset + length + 256])
        offset += length + 256
    selected = list(range(8, 44)) if schedule == 'interleaved' else (
        [PRODUCERS[role] for role in projection_order] + CONSUMERS['q'] + CONSUMERS['k'] + CONSUMERS['v'])
    output = copy.deepcopy(sum(chain[:8], []))
    for index in selected:
        block = chain[index]
        polls = [event for event in block if event.get('kind') == 'poll']
        kicks = [event for event in block if event.get('kind') == 'w' and event.get('addr') == KICK]
        if len(polls) != 1 or len(kicks) != 1:
            raise ValueError('moved blocks require one poll and one kick')
        expected_kick = 13 if index in PRODUCERS.values() else 24
        if kicks[0]['value'] != expected_kick:
            raise ValueError('unexpected active-engine mask in Q/K/V region')
        for event in block:
            if event.get('kind') == 'w' and event['addr'] != KICK and not any(start <= event['addr'] < start + 4 * size for start, size in GROUPS.items()):
                raise ValueError('moved block has unmodelled register effects')
        output.append(copy.deepcopy(polls[0]))
        output += materialize(inherited[index], pointers[index])
        output.append(copy.deepcopy(kicks[0]))
    tail = copy.deepcopy(sum(chain[44:], []))
    boundary_poll = next(index for index, event in enumerate(tail) if event.get('kind') == 'poll')
    output.append(tail.pop(boundary_poll))
    output += materialize(inherited[43], {})
    output += tail
    indices = list(range(8)) + selected + list(range(44, 186))
    for role, allocation in allocations.items():
        allocation['birth'] = indices.index(PRODUCERS[role])
        allocation['last_use'] = max(indices.index(index) for index in CONSUMERS[role])
    result = copy.deepcopy(plan)
    result['trace'] = output
    report = {'schedule': schedule, 'projection_order': list(projection_order), 'relocate': relocate,
              'original_kick_indices': indices, 'arena_bytes': offset, 'reserved_original_bytes': OLD_SIZE,
              'allocations': allocations, 'relocated_ports': {str(index): ports for index, ports in pointers.items()},
              'guard_spans': guard_spans,
              'dependencies': {role: ['norm1'] for role in PRODUCERS},
              'synchronization': 'one predecessor completion poll before each materialized configuration; original kick count unchanged',
              'scope': 'bounded Q/K/V scheduler; remaining layer and kernel payloads retain frozen provenance'}
    return result, report
