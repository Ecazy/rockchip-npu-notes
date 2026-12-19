"""Offline-only fixed-profile QK, bit-affine Softmax and PV providers.

Native inputs and padded/transposed intermediates are explicit. The mathematical
Softmax strict gate failed in the observation witness; this provider records its
descriptor-defined approximation rather than silently claiming exact Softmax.
Complete relocated execution and PV arithmetic are not yet admitted.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from rk1828_layer0_segment_gen import segments
from rk1828_qkv_schedule import GROUPS, contexts
from rk1828_rotary_providers import storage
from rk1828_weight_build import MASK_AT


SOURCE_SHA256 = '6126fc040adf76be08f1d7785b8bbb81b99c48f0d18c97b1a31b81a93a253001'
LIBRARY_SHA256 = '0f165e2a238616dadba5082e667d950cc9fa5b3af761416dd13ef8dd3a12da63'
NATIVE_HEAD = 35840
PADDED_HEAD = 36864
SCORE_HEAD = 161280
NATIVE = 9 * NATIVE_HEAD
PADDED_NATIVE = 9 * PADDED_HEAD
SCORE = 9 * SCORE_HEAD
SCALARS = 18432
SCORE_LAYOUT = 'query-major-key288-compact16'


def import_templates(plan_bytes):
    if hashlib.sha256(plan_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError('requires exact admitted direct-input source plan')
    plan = json.loads(plan_bytes)
    chain, inherited = segments(plan['trace']), contexts(plan['trace'])
    templates, instances = {}, {}

    def record(name, index, pointers):
        kick = chain[index][-1]['value']
        groups = list(GROUPS) if kick == 29 else ([0xFFF01020, 0xFFF03020, 0xFFF04010, 0xFFF04090] if kick == 13 else [0xFFF04010, 0xFFF04090, 0xFFF05020])
        events = []
        for address in groups:
            state = inherited[index][address]
            events.append(copy.deepcopy(state['group']))
            for original in state['scalars'].values():
                event = copy.deepcopy(original)
                source = event.pop('src', None)
                if source is None or (source['slot'], source['addend']) not in pointers:
                    raise ValueError('undeclared attention primitive pointer/scalar')
                event['port'], event['offset'] = pointers[(source['slot'], source['addend'])]
                event.pop('value')
                events.append(event)
        step = {'events': events, 'kick': kick}
        if name in templates and templates[name] != step:
            raise ValueError('attention instances cannot share primitive ' + name)
        templates[name] = step
        instances.setdefault(name, []).append(index)

    for zero_index, pad_index, output, source in ((65, 66, 3386880, 752640), (157, 158, 646656, 322560)):
        record('zero_pad', zero_index, {('internal_addr', output): ('padded', 0)})
        record('pad_native', pad_index, {('internal_addr', output): ('padded', 0), ('internal_addr', source): ('input', 0)})
    for head in range(9):
        record('pack_key', 67 + head, {('internal_addr', 3386880 + head * PADDED_HEAD): ('padded', 0),
                ('internal_addr', 3386880 + head * PADDED_HEAD + 9216): ('padded', 9216),
                ('internal_addr', 647168 + head * PADDED_HEAD): ('packed', 0)})
        record('qk', 76 + head, {('internal_addr', 1612800 + head * NATIVE_HEAD): ('query', 0),
                ('internal_addr', 647168 + head * PADDED_HEAD): ('packed', 0),
                ('internal_addr', 1935360 + head * SCORE_HEAD): ('output', 0), ('const_addr', MASK_AT): ('mask', 0)})
        for block, rows in ((0, 128), (1, 128), (2, 24)):
            record('max' + str(rows), 85 + head * 3 + block,
                   {('internal_addr', 1935360 + head * SCORE_HEAD + block * 4096): ('input', 0),
                    ('internal_addr', 1935360 + head * SCORE_HEAD + block * 4096 + 8960): ('input', 8960),
                    ('internal_addr', 646656 + head * 1024 + block * 256): ('reduced', 0)})
        record('subtract', 112 + head, {('internal_addr', 1935360 + head * SCORE_HEAD): ('input', 0),
                ('internal_addr', 646656 + head * 1024): ('reduced', 0),
                ('internal_addr', 4838400 + head * SCORE_HEAD): ('shifted', 0)})
        record('exp', 121 + head, {('internal_addr', 4838400 + head * SCORE_HEAD): ('shifted', 0),
                ('internal_addr', 1397760 + head * SCORE_HEAD): ('exponent', 0)})
        record('sum', 130 + head, {('internal_addr', 1397760 + head * SCORE_HEAD): ('exponent', 0),
                ('internal_addr', 646656 + head * 1024): ('reduced', 0)})
        record('reciprocal', 139 + head, {('internal_addr', 646656 + head * 1024): ('reduced', 0),
                ('internal_addr', 655872 + head * 1024): ('inverse', 0)})
        record('normalize', 148 + head, {('internal_addr', 1397760 + head * SCORE_HEAD): ('exponent', 0),
                ('internal_addr', 655872 + head * 1024): ('inverse', 0),
                ('internal_addr', 3386880 + head * SCORE_HEAD): ('output', 0)})
        record('pv', 159 + head, {('internal_addr', 3386880 + head * SCORE_HEAD): ('input', 0),
                ('internal_addr', 646656 + head * PADDED_HEAD): ('padded', 0),
                ('internal_addr', 1075200 + head * NATIVE_HEAD): ('output', 0)})
    coefficients = next(event['words'] for event in templates['exp']['events'] if event['addr'] == 0xFFF05020)
    if coefficients[20] != coefficients[24] or coefficients[21] != coefficients[25] or coefficients[21] > 65535:
        raise ValueError('unsupported bit-affine coefficient encoding')
    return {'version': 1, 'source_plan_sha256': SOURCE_SHA256, 'geometry': [9, 280, 64, 288],
            'templates': templates, 'equivalent_source_kicks': instances,
            'exp_contract': {'bias_fp32_word': coefficients[20], 'slope_fp16_word': coefficients[21],
                             'formula': 'reinterpret_fp16(uint16(clip(RNE(float32(x*slope+bias)),0,65535)))',
                             'domain': 'actual FP16 max-subtracted logits in [-65504,0]',
                             'mathematical_exp': False},
            'admission': 'offline-only; one interrupted observation witness; full attention execution unqualified'}


def validate_templates(library):
    digest = hashlib.sha256(json.dumps(library, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != LIBRARY_SHA256:
        raise ValueError('attention library differs from pinned source/payload/approximation contract')


def providers(library):
    validate_templates(library)

    def profile(ports, indices, constants=None, numeric_mode=None):
        return {'ports': ports, 'steps': [], 'tensor_input_indices': indices, 'constant_roles': constants or {},
                'in_place': False, 'alignment': 256, 'numeric_mode': numeric_mode or 'fixed-fp16',
                'relocation_admission': 'offline-only; observation witness interrupted before complete PV; requires new operator qualification'}

    def append(result, primitive, mapping):
        step = copy.deepcopy(library['templates'][primitive])
        for event in step['events']:
            if event['kind'] != 'w':
                continue
            port, offset = mapping[event['port']]
            event['port'] = port
            event['offset'] += offset
            if not 0 <= event['offset'] < result['ports'][port]['bytes']:
                raise ValueError('attention pointer is outside its macro port')
        result['steps'].append(step)

    score_port = lambda access: {**storage(SCORE, SCORE_LAYOUT, access), 'logical_bytes': 9 * 280 * 280 * 2}
    qk = profile({'input': storage(NATIVE, 'compact16', 'read'), 'query': storage(NATIVE, 'compact16', 'read'),
                  'output': score_port('write'), 'workspace': storage(2 * PADDED_NATIVE, 'key-pad-and-pack', 'read-write'),
                  'mask': storage(SCORE_HEAD, 'mask-query-major-key288-compact16', 'read', True)},
                 {'input': 0, 'query': 1}, {'mask': 'mask'})
    append(qk, 'zero_pad', {'padded': ('workspace', 0)})
    append(qk, 'pad_native', {'padded': ('workspace', 0), 'input': ('input', 0)})
    for head in range(9):
        append(qk, 'pack_key', {'padded': ('workspace', head * PADDED_HEAD), 'packed': ('workspace', PADDED_NATIVE + head * PADDED_HEAD)})
    for head in range(9):
        append(qk, 'qk', {'query': ('query', head * NATIVE_HEAD), 'packed': ('workspace', PADDED_NATIVE + head * PADDED_HEAD),
                          'output': ('output', head * SCORE_HEAD), 'mask': ('mask', 0)})
    softmax = profile({'input': score_port('read'), 'output': score_port('write'),
                       'workspace': storage(SCALARS + 2 * SCORE, 'softmax-reductions-shift-exp', 'read-write')},
                      {'input': 0}, numeric_mode='fp16-bit-affine-exp-normalize; NOT strict mathematical Softmax')
    for head in range(9):
        for block, rows in ((0, 128), (1, 128), (2, 24)):
            append(softmax, 'max' + str(rows), {'input': ('input', head * SCORE_HEAD + block * 4096),
                                              'reduced': ('workspace', head * 1024 + block * 256)})
    for primitive in ('subtract', 'exp', 'sum', 'reciprocal', 'normalize'):
        for head in range(9):
            append(softmax, primitive, {'input': ('input', head * SCORE_HEAD), 'output': ('output', head * SCORE_HEAD),
                    'reduced': ('workspace', head * 1024), 'inverse': ('workspace', 9216 + head * 1024),
                    'shifted': ('workspace', SCALARS + head * SCORE_HEAD),
                    'exponent': ('workspace', SCALARS + SCORE + head * SCORE_HEAD)})
    pv = profile({'input': score_port('read'), 'value': storage(NATIVE, 'compact16', 'read'),
                  'output': storage(NATIVE, 'compact16', 'write'),
                  'workspace': storage(PADDED_NATIVE, 'value-native288', 'read-write')}, {'input': 0, 'value': 1})
    append(pv, 'zero_pad', {'padded': ('workspace', 0)})
    append(pv, 'pad_native', {'padded': ('workspace', 0), 'input': ('value', 0)})
    for head in range(9):
        append(pv, 'pv', {'input': ('input', head * SCORE_HEAD), 'padded': ('workspace', head * PADDED_HEAD),
                          'output': ('output', head * NATIVE_HEAD)})
    return {'qk_score': qk, 'softmax': softmax, 'pv': pv}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-admitted-plan', required=True)
    parser.add_argument('--out', required=True)
    arguments = parser.parse_args()
    result = import_templates(Path(arguments.import_admitted_plan).read_bytes())
    validate_templates(result)
    Path(arguments.out).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
