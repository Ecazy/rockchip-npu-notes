"""Fixed-profile Rotary and grouped-repeat kernels with explicit native ports.

Three pinned single-head primitives expand from semantic head counts. No complete
layer schedule is stored here. Numeric admission and arbitrary placement are
separate from this offline profile import and expansion.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from rk1828_layer0_segment_gen import segments
from rk1828_qkv_schedule import GROUPS, contexts
from rk1828_weight_build import COS_AT, R_AT, SIN_AT


SOURCE_SHA256 = '6126fc040adf76be08f1d7785b8bbb81b99c48f0d18c97b1a31b81a93a253001'
LIBRARY_SHA256 = 'ead0b4986ea59759803a3bfe107f7c0e02b955d79593c91bd80de784f983764c'
HEAD_BYTES = 280 * 64 * 2


def storage(length, layout, access, constant=False):
    result = {'bytes': length, 'layout': layout, 'access': access}
    if constant:
        result['space'] = 'const'
    return result


def import_templates(plan_bytes):
    if hashlib.sha256(plan_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError('requires the exact admitted direct-input plan')
    plan = json.loads(plan_bytes)
    chain, inherited = segments(plan['trace']), contexts(plan['trace'])

    def extract(index, addresses):
        kick = chain[index][-1]['value']
        groups = list(GROUPS) if kick == 29 else [0xFFF04010, 0xFFF04090, 0xFFF05020]
        events = []
        for address in groups:
            state = inherited[index][address]
            events.append(copy.deepcopy(state['group']))
            for original in state['scalars'].values():
                event = copy.deepcopy(original)
                source = event.pop('src', None)
                if source is None or (source['slot'], source['addend']) not in addresses:
                    raise ValueError('unmodelled primitive pointer or scalar')
                event['port'] = addresses[(source['slot'], source['addend'])]
                event['offset'] = 0
                event.pop('value')
                events.append(event)
        return {'events': events, 'kick': kick}

    templates, indices = {}, {'multiply': [], 'rotation_add': [], 'repeat_head': []}
    for role, heads, multiply_start, input_base, product_base, rotated_start, output_base in (
            ('q', 9, 9, 645120, 967680, 44, 1612800),
            ('k', 3, 28, 645120, 752640, 53, 645120)):
        for term, constant, term_offset in (('cos', COS_AT, 0), ('sin', SIN_AT, heads * HEAD_BYTES)):
            for head in range(heads):
                index = multiply_start + (0 if term == 'cos' else heads) + head
                addresses = {('internal_addr', input_base + head * HEAD_BYTES): 'input',
                             ('internal_addr', product_base + term_offset + head * HEAD_BYTES): 'output',
                             ('const_addr', constant): 'table'}
                primitive = extract(index, addresses)
                if 'multiply' in templates and primitive != templates['multiply']:
                    raise ValueError('head products cannot share one primitive')
                templates['multiply'] = primitive
                indices['multiply'].append(index)
        for head in range(heads):
            index = rotated_start + head
            addresses = {('internal_addr', product_base + (heads + head) * HEAD_BYTES): 'input',
                         ('internal_addr', product_base + head * HEAD_BYTES): 'residual',
                         ('internal_addr', output_base + head * HEAD_BYTES): 'output',
                         ('const_addr', R_AT): 'weight'}
            primitive = extract(index, addresses)
            if 'rotation_add' in templates and primitive != templates['rotation_add']:
                raise ValueError('head rotations cannot share one primitive')
            templates['rotation_add'] = primitive
            indices['rotation_add'].append(index)
    for start, input_base, output_base in ((35, 645120, 322560), (56, 645120, 752640)):
        for head in range(9):
            index = start + head
            addresses = {('internal_addr', input_base + (head // 3) * HEAD_BYTES): 'input',
                         ('internal_addr', output_base + head * HEAD_BYTES): 'output'}
            primitive = extract(index, addresses)
            if 'repeat_head' in templates and primitive != templates['repeat_head']:
                raise ValueError('grouped repeats cannot share one primitive')
            templates['repeat_head'] = primitive
            indices['repeat_head'].append(index)
    return {'version': 1, 'source_plan_sha256': SOURCE_SHA256, 'head_shape': [280, 64],
            'templates': templates, 'equivalent_source_kicks': indices,
            'scope': 'native head primitives only; no padded attention layout or whole-layer schedule'}


def validate_templates(library):
    digest = hashlib.sha256(json.dumps(library, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != LIBRARY_SHA256:
        raise ValueError('Rotary/repeat profile differs from pinned payload and provenance')


def expand_step(template, mapping, ports):
    result = copy.deepcopy(template)
    for event in result['events']:
        if event['kind'] != 'w':
            continue
        port, offset = mapping[event['port']]
        event['port'] = port
        event['offset'] += offset
        span = 8192 if port == 'rotation' else HEAD_BYTES
        if event['offset'] < 0 or event['offset'] + span > ports[port]['bytes']:
            raise ValueError('head primitive exceeds its macro port')
    return result


def providers(library):
    validate_templates(library)
    result = {}
    for name, heads in (('q_rotary', 9), ('k_rotary', 3)):
        length = heads * HEAD_BYTES
        ports = {'input': storage(length, 'compact16', 'read'),
                 'output': storage(length, 'compact16', 'write'),
                 'workspace': storage(2 * length, 'rotary-products-compact16', 'read-write'),
                 'cos': storage(HEAD_BYTES, 'compact16', 'read', True),
                 'sin': storage(HEAD_BYTES, 'compact16', 'read', True),
                 'rotation': storage(8192, 'weight-pack32x16', 'read', True)}
        steps = []
        for term, term_offset in (('cos', 0), ('sin', length)):
            for head in range(heads):
                mapping = {'input': ('input', head * HEAD_BYTES),
                           'output': ('workspace', term_offset + head * HEAD_BYTES), 'table': (term, 0)}
                steps.append(expand_step(library['templates']['multiply'], mapping, ports))
        for head in range(heads):
            mapping = {'input': ('workspace', length + head * HEAD_BYTES),
                       'residual': ('workspace', head * HEAD_BYTES),
                       'output': ('output', head * HEAD_BYTES), 'weight': ('rotation', 0)}
            steps.append(expand_step(library['templates']['rotation_add'], mapping, ports))
        result[name] = {'ports': ports, 'steps': steps, 'constant_roles': {'cos': 'cos', 'sin': 'sin', 'rotation': 'R'},
                        'in_place': False, 'alignment': 256,
                        'relocation_admission': 'offline-only; native conditional ABI and relocated placement need device qualification'}
    for name in ('k_repeat', 'v_repeat'):
        ports = {'input': storage(3 * HEAD_BYTES, 'compact16', 'read'),
                 'output': storage(9 * HEAD_BYTES, 'compact16', 'write')}
        steps = [expand_step(library['templates']['repeat_head'],
                             {'input': ('input', (head // 3) * HEAD_BYTES), 'output': ('output', head * HEAD_BYTES)}, ports)
                 for head in range(9)]
        result[name] = {'ports': ports, 'steps': steps, 'constant_roles': {},
                        'in_place': False, 'alignment': 256,
                        'relocation_admission': 'offline-only; grouped native copy interface, not padded layout admission'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-admitted-plan', required=True)
    parser.add_argument('--out', required=True)
    arguments = parser.parse_args()
    library = import_templates(Path(arguments.import_admitted_plan).read_bytes())
    validate_templates(library)
    Path(arguments.out).write_text(json.dumps(library, indent=2) + '\n')


if __name__ == '__main__':
    main()
