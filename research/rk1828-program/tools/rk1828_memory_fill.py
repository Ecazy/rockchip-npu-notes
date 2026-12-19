"""Build a bounded, independently checkable native-input tiling and echo plan.

The admitted direct-input load supplies a 280x576 compact16 tile. Raw copy
descriptors tile it across the declared arena, then echo its last tensor-sized
window. This qualifies observation samples, not arbitrary addresses or precision.
"""
import copy

from rk1828_layer0_segment_gen import KICK, segments
from rk1828_plan_capture import DESTINATION, GROUPS, SOURCE

TILE_BYTES = 280 * 576 * 2


def build(profile, arena_size):
    if type(arena_size) is not int or arena_size < TILE_BYTES or arena_size % 256 or arena_size >= 1 << 30:
        raise ValueError('requires a positive 256-aligned arena containing the admitted input tile')
    chain = segments(profile['trace'])
    if len(chain) != 187:
        raise ValueError('requires the admitted direct-input Layer-0 profile')
    first = chain[0]
    first_groups = {event['addr']: event['words'] for event in first if event.get('kind') == 'v'}
    dpu = first_groups.get(0xFFF04010, [])
    rdma = first_groups.get(0xFFF05020, [])
    if len(dpu) != 32 or dpu[:2] != [0x40804411, 0xF8000000] or dpu[4:7] != [0x1170000, 0x11F011F, 279] or len(rdma) != 28 or rdma[0] != 0x440005:
        raise ValueError('unsupported input-load geometry')
    first_ports = {event['addr']: event['src'] for event in first if event.get('src')}
    if first_ports != {DESTINATION: {'slot': 'internal_addr', 'addend': 0}, SOURCE: {'slot': 'io_addr0', 'addend': 0}}:
        raise ValueError('input load must bind IO0 to internal offset zero')
    template = chain[-4]
    groups = {event['addr']: event['words'] for event in template if event.get('kind') == 'v'}
    if set(groups) != set(GROUPS) or any(len(groups[address]) != size for address, size in GROUPS.items()):
        raise ValueError('incomplete raw-copy profile')
    if groups[0xFFF04010][:2] != [0x40802211, 0xF8000000] or groups[0xFFF04010][4:7] != [0, 0xFFFFFFFF, 0] or groups[0xFFF05020][:8] != [0x220005, 2048, 1, 2048, 0, 0, 65535, 0]:
        raise ValueError('raw-copy extents must be coherent and full-sized')
    writes = [event for event in template if event.get('kind') == 'w']
    if sorted(event['addr'] for event in writes) != sorted((DESTINATION, SOURCE, KICK)) or next(event['value'] for event in writes if event['addr'] == KICK) != 24:
        raise ValueError('unmodelled copy effects or active-engine mask')
    bases = {}
    for event in profile['trace']:
        pointer = event.get('src')
        if pointer:
            value = (event['value'] - pointer['addend']) & 0xFFFFFFFF
            if pointer['slot'] in bases and bases[pointer['slot']] != value:
                raise ValueError('inconsistent runtime slot model')
            bases[pointer['slot']] = value
    if not {'internal_addr', 'io_addr0', 'io_addr1'}.issubset(bases):
        raise ValueError('missing required runtime slots')
    trace = copy.deepcopy(first)
    transfers = []
    wait = {'kind': 'poll', 'addr': 0x7D0}

    def transfer(source, destination, length, slot):
        if length <= 0 or length % 256 or source < 0 or source + length > arena_size:
            raise ValueError('copy source span exceeds its admitted allocation')
        capacity = arena_size if slot == 'internal_addr' else TILE_BYTES
        if destination < 0 or destination + length > capacity:
            raise ValueError('copy destination span exceeds its admitted allocation')
        for offset in range(0, length, 131072):
            count = min(131072, length - offset) // 2
            trace.append(copy.deepcopy(wait))
            for original in template:
                if original.get('kind') == 'poll':
                    continue
                event = copy.deepcopy(original)
                if event.get('kind') == 'v' and event['addr'] == 0xFFF04010:
                    event['words'][5] = ((count - 1) << 16) | (count - 1)
                elif event.get('kind') == 'v' and event['addr'] == 0xFFF05020:
                    event['words'][6] = count - 1
                elif event.get('kind') == 'w' and event['addr'] in (DESTINATION, SOURCE):
                    pointer_slot = slot if event['addr'] == DESTINATION else 'internal_addr'
                    addend = (destination if event['addr'] == DESTINATION else source) + offset
                    event['src'] = {'slot': pointer_slot, 'addend': addend}
                    event['value'] = (bases[pointer_slot] + addend) & 0xFFFFFFFF
                trace.append(event)
            transfers.append({'source': source + offset, 'destination': destination + offset,
                              'bytes': count * 2, 'destination_slot': slot})

    for destination in range(TILE_BYTES, arena_size, TILE_BYTES):
        transfer(0, destination, min(TILE_BYTES, arena_size - destination), 'internal_addr')
    echo_source = arena_size - TILE_BYTES
    transfer(echo_source, 0, TILE_BYTES, 'io_addr1')
    trace += copy.deepcopy(chain[-1])
    result = copy.deepcopy(profile)
    result['trace'] = trace
    report = {'arena_bytes': arena_size, 'tile_bytes': TILE_BYTES, 'layout': 'compact16 native tile repeated as physical bytes',
              'echo_source': echo_source, 'echo_bytes': TILE_BYTES, 'transfers': transfers,
              'submissions': 1 + len(transfers),
              'scope': 'whole-span known-pattern observation calibration, not a Layer-0 arithmetic implementation'}
    return result, report
