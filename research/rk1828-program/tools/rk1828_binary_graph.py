"""Lower a same-shape Add/Mul DAG using an admitted two-input kernel profile.

The transport and kernel constants come from a measured Add profile. Node order,
native intermediate allocations and optional layout materialization are selected
here. Admission currently covers the 280x576 profile, not arbitrary operator graphs.
"""
import copy

from rk1828_layer0_segment_gen import segments

DST, SOURCE, OPERANDS = 0xFFF04030, 0xFFF05054, (0xFFF05058, 0xFFF0505C, 0xFFF05050)


def lower(graph, profile, arena_size, materialize=False):
    if graph.get('shape') != [1, 280, 576] or graph.get('inputs') != ['x', 'y']:
        raise ValueError('requires the admitted [1,280,576] two-input profile')
    chain = segments(profile['trace'])
    if len(chain) != 10:
        raise ValueError('requires nine admitted Add submissions and its completion epilogue')
    expected = [0x40802215, 0x40804411, 0x40802215, 0x40804411,
                0x40802215, 0x40804411, 0x40802211, 0x40802211, 0x40802211]
    for index, class_word in enumerate(expected):
        groups = [event['words'] for event in chain[index] if event.get('kind') == 'v' and event['addr'] == 0xFFF04010]
        if len(groups) != 1 or groups[0][0] != class_word:
            raise ValueError('unexpected profile descriptor at segment %d' % index)
    read_words = next(event['words'] for event in chain[0] if event.get('kind') == 'v' and event['addr'] == 0xFFF04010)
    operation_words = next(event['words'] for event in chain[4] if event.get('kind') == 'v' and event['addr'] == 0xFFF04010)
    if read_words[4] != 0x1170023 or operation_words[4:7] != [575, 0x11F011F, 575]:
        raise ValueError('profile geometry differs from the admitted shape')
    base_slots = {}
    for event in profile['trace']:
        source = event.get('src')
        if source:
            base = (event['value'] - source['addend']) & 0xFFFFFFFF
            if source['slot'] in base_slots and base_slots[source['slot']] != base:
                raise ValueError('inconsistent profile runtime pointer model')
            base_slots[source['slot']] = base
    if set(base_slots) != {'internal_addr', 'io_addr0', 'io_addr1', 'io_addr2'}:
        raise ValueError('profile requires all three named IO slots and no constant operand')

    def pointer(block, port):
        found = [event['src'] for event in block if event.get('addr') == port and event.get('src')]
        if len(found) != 1 or found[0]['slot'] != 'internal_addr':
            raise ValueError('profile operand must be one internal symbolic pointer')
        return found[0]['addend']

    def bind(block, replacements):
        block = copy.deepcopy(block)
        seen = set()
        for event in block:
            address = event.get('addr')
            if event.get('kind') == 'w' and address in replacements:
                source = {'slot': 'internal_addr', 'addend': replacements[address]}
                event['src'] = source
                event['value'] = (base_slots['internal_addr'] + source['addend']) & 0xFFFFFFFF
                seen.add(address)
        if seen != set(replacements):
            raise ValueError('profile lacks a requested pointer port')
        return block

    nodes = copy.deepcopy(graph.get('nodes', []))
    if not nodes:
        raise ValueError('graph requires at least one node')
    declared = set(graph['inputs'])
    for node in nodes:
        if node.get('op') not in ('Add', 'Mul') or len(node.get('inputs', [])) != 2:
            raise ValueError('only binary Add/Mul nodes are admitted')
        if not all(isinstance(name, str) for name in node['inputs']):
            raise ValueError('node inputs must be tensor names')
        if not isinstance(node.get('output'), str) or node['output'] in declared:
            raise ValueError('node outputs must be unique names')
        declared.add(node['output'])
    buffers = {'x': pointer(chain[4], SOURCE), 'y': pointer(chain[4], OPERANDS[0])}
    if any(pointer(chain[4], port) != buffers['y'] for port in OPERANDS):
        raise ValueError('inconsistent profile second operand bindings')
    ordered = []
    ready = set(buffers)
    while nodes:
        node = next((node for node in nodes if all(name in ready for name in node['inputs'])), None)
        if node is None:
            raise ValueError('graph contains a cycle or an unknown input')
        ordered.append(node)
        ready.add(node['output'])
        nodes.remove(node)
    output = graph.get('output')
    if output not in declared - set(graph['inputs']):
        raise ValueError('graph output must be produced by an admitted node')
    if not isinstance(arena_size, int) or arena_size <= 0 or arena_size % 256:
        raise ValueError('profile arena size must be a positive multiple of 256')
    padded_bytes = 288 * 576 * 2
    offsets = [event['src']['addend'] for event in profile['trace'] if event.get('src', {}).get('slot') == 'internal_addr']
    if min(offsets) < 0 or max(offsets) + padded_bytes > arena_size:
        raise ValueError('profile pointers and staging span exceed the original arena')
    reserve = 2 * padded_bytes
    next_offset = arena_size
    allocations = []
    for node in ordered:
        buffers[node['output']] = next_offset
        allocations.append({'tensor': node['output'], 'offset': next_offset, 'reserved_bytes': reserve,
                            'layout': 'profile native elementwise layout'})
        next_offset += reserve
    output_locations = dict(buffers)
    trace = copy.deepcopy(sum(chain[:4], []))
    for index, node in enumerate(ordered):
        replacements = {DST: output_locations[node['output']], SOURCE: buffers[node['inputs'][0]]}
        replacements.update({port: buffers[node['inputs'][1]] for port in OPERANDS})
        operation = bind(chain[4], replacements)
        for event in operation:
            if event.get('kind') != 'v':
                continue
            if event['addr'] == 0xFFF04010:
                event['words'][16], event['words'][17] = ((0x90021C, 0x21C) if node['op'] == 'Add' else (0x90001A, 0x1A))
            elif event['addr'] == 0xFFF05020:
                event['words'][1] = event['words'][3] = 0x101 if node['op'] == 'Add' else 0x202
        trace += operation
        if materialize and index + 1 < len(ordered):
            planar, staging, native = next_offset, next_offset + reserve, next_offset + 2 * reserve
            next_offset += 3 * reserve
            trace += bind(chain[5], {DST: planar, SOURCE: output_locations[node['output']]})
            trace += bind(chain[2], {DST: staging, SOURCE: planar})
            trace += bind(chain[1], {DST: native, SOURCE: staging})
            buffers[node['output']] = native
            allocations.append({'tensor': node['output'] + ':roundtrip', 'offset': planar,
                                'reserved_bytes': 3 * reserve, 'layout': 'planar/staging/native'})
    trace += bind(chain[5], {SOURCE: output_locations[output]})
    trace += copy.deepcopy(sum(chain[6:], []))
    result = {'header': copy.deepcopy(profile['header']), 'trace': trace}
    report = {'shape': graph['shape'], 'node_order': [node['output'] for node in ordered],
              'materialize_intermediates': materialize, 'allocations': allocations,
              'required_internal_size': next_offset,
              'submissions': sum(event.get('addr') == 0xFFF00808 and event.get('kind') == 'w' for event in trace)}
    return result, report
