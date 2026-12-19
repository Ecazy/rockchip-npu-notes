"""Bind admitted Layer-0 operator interfaces to relocatable kernel fragments.

The profile importer is an offline provenance step, not graph compilation.
Compilation consumes ONNX and operator profiles, never a whole-layer trace.
Unbound macros prevent complete-plan emission. Relocated fragments require their
own device admission; original operator evidence does not certify new placement.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import onnx

from rk1828_graph_weight_build import canonical_initializers
from rk1828_layer0_graph_ir import build_ir
from rk1828_layer0_segment_gen import KICK, SENTINEL, segments
from rk1828_qkv_schedule import GROUPS, contexts
from rk1828_weight_build import COS_AT, G1_AT, G2_AT, MASK_AT, MATRICES, R_AT, SIN_AT


SOURCE_SHA256 = '6126fc040adf76be08f1d7785b8bbb81b99c48f0d18c97b1a31b81a93a253001'
LIBRARY_SHA256 = 'a2e91a036ee395653bbe1e3304595590a571ec41bedbbcdf158f4e3f1e7f055f'
GEOMETRY = {'tokens': 280, 'hidden': 576, 'query_heads': 9, 'kv_heads': 3,
            'head_dim': 64, 'intermediate': 1536}
EPSILON = 9.999999747378752e-06
PROFILE_NAMES = ('rmsnorm', 'q_projection', 'k_projection', 'v_projection', 'o_residual')


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError('expected an integer >= %d' % minimum)
    return value


def aligned(value):
    return (value + 255) // 256 * 256


def contract(name):
    if name not in PROFILE_NAMES:
        raise ValueError('unknown provider ' + name)
    columns = 192 if name in ('k_projection', 'v_projection') else 576
    ports = {'input': {'bytes': 322560, 'layout': 'compact16', 'access': 'read'},
             'output': {'bytes': 280 * columns * 2, 'layout': 'compact16', 'access': 'write'}}
    if name == 'rmsnorm':
        ports['weight'] = {'bytes': 1152, 'layout': 'fp16-vector', 'access': 'read'}
        ports['workspace'] = {'bytes': 645120, 'layout': 'opaque-rmsnorm-workspace', 'access': 'read-write'}
    else:
        ports['weight'] = {'bytes': 576 * columns * 2, 'layout': 'weight-pack32x16', 'access': 'read'}
    if name == 'o_residual':
        ports['residual'] = {'bytes': 322560, 'layout': 'compact16', 'access': 'read'}
    return ports


def import_profiles(plan_bytes):
    if hashlib.sha256(plan_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError('profile import requires the exact admitted direct-input plan')
    plan = json.loads(plan_bytes)
    chain, inherited = segments(plan['trace']), contexts(plan['trace'])
    if len(chain) != 187 or len(inherited) != 186:
        raise ValueError('unexpected source plan geometry')

    def extract(name, indices, addresses):
        ports = contract(name)
        steps = []
        for index in indices:
            kick = chain[index][-1]
            active = list(GROUPS) if kick['value'] == 29 else (
                [0xFFF01020, 0xFFF03020, 0xFFF04010, 0xFFF04090] if kick['value'] == 13 else
                [0xFFF04010, 0xFFF04090, 0xFFF05020])
            events = []
            for address in active:
                state = inherited[index][address]
                events.append(copy.deepcopy(state['group']))
                for original in state['scalars'].values():
                    event = copy.deepcopy(original)
                    source = event.pop('src', None)
                    if source is None:
                        raise ValueError('unexpected non-pointer scalar inside provider')
                    location = (source['slot'], source['addend'])
                    if location not in addresses:
                        raise ValueError('undeclared pointer in provider: %r' % (location,))
                    port, offset = addresses[location]
                    if not 0 <= offset < ports[port]['bytes']:
                        raise ValueError('profile pointer is outside its declared port')
                    event.pop('value')
                    event['port'], event['offset'] = port, offset
                    events.append(event)
            steps.append({'events': events, 'kick': kick['value']})
        return {'ports': ports, 'steps': steps, 'source_kicks': list(indices),
                'in_place': False, 'alignment': 256,
                'relocation_admission': 'offline-only; new full configuration and placement need device qualification'}

    def rms_addresses(inputs, output, gamma):
        return {('internal_addr', inputs): ('input', 0),
                ('internal_addr', output): ('output', 0),
                ('internal_addr', 645632): ('workspace', 0),
                ('internal_addr', 646272): ('workspace', 640),
                ('internal_addr', 968192): ('workspace', 322560),
                ('const_addr', gamma): ('weight', 0)}

    profiles = {'rmsnorm': extract('rmsnorm', range(1, 8), rms_addresses(0, 322560, G1_AT))}
    second = extract('rmsnorm', range(169, 176), rms_addresses(322560, 0, G2_AT))
    if second['steps'] != profiles['rmsnorm']['steps']:
        raise ValueError('norm1/norm2 cannot share this provider')
    profiles['rmsnorm']['equivalent_source_kicks'] = list(range(169, 176))
    for role, index in (('q', 8), ('k', 27), ('v', 34), ('o', 168)):
        name = role + '_projection' if role != 'o' else 'o_residual'
        addresses = {('internal_addr', 322560 if role != 'o' else 1075200): ('input', 0),
                     ('internal_addr', 645120 if role != 'o' else 322560): ('output', 0),
                     ('const_addr', MATRICES['W' + role + 'T']): ('weight', 0)}
        if role == 'o':
            addresses[('internal_addr', 0)] = ('residual', 0)
        profiles[name] = extract(name, [index], addresses)
    result = {'version': 1, 'source_plan_sha256': SOURCE_SHA256, 'geometry': GEOMETRY,
              'profiles': profiles, 'workspace_scope': 'conservative disjoint source-region extents, not minimum physical capacity',
              'evidence': ['C-1731', 'C-1736', 'C-1737', 'C-1745'],
              'hardware_ready': False}
    validate_profiles(result)
    return result


def validate_profiles(library):
    if library.get('version') != 1 or library.get('geometry') != GEOMETRY or library.get('source_plan_sha256') != SOURCE_SHA256:
        raise ValueError('unsupported provider library provenance or geometry')
    profiles = library.get('profiles', {})
    if set(profiles) != set(PROFILE_NAMES):
        raise ValueError('provider library is incomplete or contains unknown kernels')
    for name, profile in profiles.items():
        if profile.get('ports') != contract(name) or profile.get('in_place') is not False or profile.get('alignment') != 256:
            raise ValueError('unsupported port/workspace/in-place contract')
        expected_kick = 24 if name == 'rmsnorm' else (29 if name == 'o_residual' else 13)
        steps = profile.get('steps', [])
        if len(steps) != (7 if name == 'rmsnorm' else 1):
            raise ValueError('unexpected provider step count')
        for step_index, step in enumerate(steps):
            kick = 29 if name == 'rmsnorm' and step_index == 1 else expected_kick
            if step.get('kick') != kick:
                raise ValueError('unexpected provider active-engine mask')
            expected_groups = set(GROUPS) if kick == 29 else (
                {0xFFF01020, 0xFFF03020, 0xFFF04010, 0xFFF04090} if kick == 13 else
                {0xFFF04010, 0xFFF04090, 0xFFF05020})
            groups, pointers = set(), set()
            current = None
            for event in step['events']:
                address = integer(event.get('addr'))
                if event.get('kind') == 'v':
                    if set(event) != {'kind', 'addr', 'words'} or address not in expected_groups or address in groups:
                        raise ValueError('unknown, repeated or symbolic provider group')
                    words = event['words']
                    if len(words) != GROUPS[address] or any(type(word) is not int or not 0 <= word < 1 << 32 for word in words):
                        raise ValueError('invalid provider payload words')
                    current = address
                    groups.add(address)
                elif event.get('kind') == 'w':
                    if set(event) != {'kind', 'addr', 'port', 'offset'} or current is None or not current <= address < current + 4 * GROUPS[current] or address % 4 or address in pointers:
                        raise ValueError('provider scalar must be a unique typed pointer in the current group')
                    if event['port'] not in profile['ports'] or integer(event['offset']) >= profile['ports'][event['port']]['bytes']:
                        raise ValueError('undeclared or out-of-bounds port')
                    pointers.add(address)
                else:
                    raise ValueError('unmodelled provider event')
            if groups != expected_groups:
                raise ValueError('provider must materialize every active group')
    digest = hashlib.sha256(json.dumps(library, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != LIBRARY_SHA256:
        raise ValueError('provider payload/contract differs from the pinned offline profile')


def allocate(requests, reuse=True):
    placements = {}
    ordered = sorted(requests.items(), key=lambda item: (item[1]['birth'], item[0]))
    for name, request in ordered:
        size = integer(request['bytes'], 1)
        birth, end = request['birth'], request['last_use']
        if type(birth) is not int or type(end) is not int or birth < -1 or end < birth:
            raise ValueError('invalid closed lifetime')
        conflicts = sorted((value['offset'], value['offset'] + value['reserved_bytes'])
                           for value in placements.values() if not reuse or not (value['last_use'] < birth or end < value['birth']))
        offset = 0
        for start, stop in conflicts:
            if offset + aligned(size) <= start:
                break
            offset = max(offset, stop)
        placements[name] = {**request, 'offset': offset, 'reserved_bytes': aligned(size)}
    return placements, max((item['offset'] + item['reserved_bytes'] for item in placements.values()), default=0)


def emit_fragment(profile, bindings, arena_bytes, weight_bytes):
    integer(arena_bytes, 1)
    integer(weight_bytes, 1)
    if set(bindings) != set(profile['ports']):
        raise ValueError('fragment bindings must cover every port exactly')
    spans = []
    for port, requirement in profile['ports'].items():
        binding = bindings[port]
        slot, offset = binding['slot'], integer(binding['offset'])
        integer(binding['bytes'], 1)
        constant = port == 'weight' or requirement.get('space') == 'const'
        expected_slot = 'const_addr' if constant else 'internal_addr'
        limit = weight_bytes if constant else arena_bytes
        if slot != expected_slot or offset % 256 or binding['layout'] != requirement['layout'] or binding['bytes'] < requirement['bytes'] or offset + binding['bytes'] > limit:
            raise ValueError('fragment port storage/layout is incompatible')
        for previous_slot, previous_offset, previous_stop in spans:
            if slot == previous_slot and offset < previous_stop and previous_offset < offset + binding['bytes']:
                raise ValueError('provider has no admitted in-place/aliasing ports')
        spans.append((slot, offset, offset + binding['bytes']))
    trace = []
    for step in profile['steps']:
        trace.append({'kind': 'poll', 'addr': 0x7D0})
        for original in step['events']:
            event = copy.deepcopy(original)
            if event['kind'] == 'w':
                binding = bindings[event.pop('port')]
                offset = binding['offset'] + event.pop('offset')
                event['src'] = {'slot': binding['slot'], 'addend': offset}
                event['value'] = (SENTINEL[binding['slot']] + offset) & 0xFFFFFFFF
            trace.append(event)
        trace.append({'kind': 'w', 'addr': KICK, 'value': step['kick']})
    trace.append({'kind': 'poll', 'addr': 0x7D0})
    return trace


def compile_fragments(model, library, projection_order=('q', 'k', 'v'), require_complete=False,
                      attention_library=None, allocation_policy='reuse', score_library=None):
    validate_profiles(library)
    if allocation_policy not in ('reuse', 'disjoint'):
        raise ValueError('unsupported allocation policy')
    profiles = dict(library['profiles'])
    if attention_library is not None:
        from rk1828_rotary_providers import providers
        profiles.update(providers(attention_library))
    if score_library is not None:
        from rk1828_attention_providers import providers as score_providers
        profiles.update(score_providers(score_library))
    _, ir = canonical_initializers(model)
    ir = build_ir(model, projection_order)
    if ir['geometry'] != GEOMETRY or not ir['target_profile_compatible']:
        raise ValueError('graph is outside the admitted provider profile')
    result = copy.deepcopy(ir)
    by_id = {node['id']: node for node in result['nodes']}
    requests, bindings, missing = {}, {}, []
    for position, identifier in enumerate(ir['schedule']):
        node = by_id[identifier]
        name = 'rmsnorm' if identifier in ('norm1', 'norm2') else identifier
        if name not in profiles:
            missing.append(identifier)
            continue
        if name == 'rmsnorm' and (node['kind'] != 'RMSNorm' or node['attrs']['epsilon'] != EPSILON):
            raise ValueError('unsupported RMSNorm attributes')
        profile = profiles[name]
        tensor_ports = {port: node['inputs'][index] for port, index in profile.get('tensor_input_indices', {'input': 0}).items()}
        tensor_ports['output'] = node['output']
        if name == 'o_residual':
            tensor_ports['residual'] = node['inputs'][1]
        for port, tensor_name in tensor_ports.items():
            tensor, requirement = result['tensors'][tensor_name], profile['ports'][port]
            if tensor['logical_bytes_fp16'] != requirement.get('logical_bytes', requirement['bytes']):
                raise ValueError('provider tensor size differs from graph geometry')
            if tensor['physical_layout'] not in (None, requirement['layout']):
                raise ValueError('producer/consumer layout mismatch requires an explicit conversion')
            tensor.update(physical_layout=requirement['layout'], physical_bytes=requirement['bytes'])
            requests[tensor_name] = {'bytes': requirement['bytes'], 'layout': requirement['layout'],
                                     'birth': ir['lifetimes'][tensor_name]['birth'],
                                     'last_use': ir['lifetimes'][tensor_name]['last_use']}
            result['lifetimes'][tensor_name]['physical_layout_unbound'] = False
        constant_roles = profile.get('constant_roles')
        if constant_roles is None:
            constant_roles = {'weight': node['attrs'].get('gamma_role', node['attrs'].get('weight_role'))}
        offsets = {'g1': G1_AT, 'g2': G2_AT, 'cos': COS_AT, 'sin': SIN_AT, 'R': R_AT, 'mask': MASK_AT, **MATRICES}
        constants = {port: {'slot': 'const_addr', 'offset': offsets[role], **profile['ports'][port]}
                     for port, role in constant_roles.items()}
        bindings[identifier] = {'profile': name, 'tensor_ports': tensor_ports, 'constants': constants}
        if 'workspace' in profile['ports']:
            workspace = '@workspace/' + identifier
            requests[workspace] = {'bytes': profile['ports']['workspace']['bytes'],
                                   'layout': profile['ports']['workspace']['layout'], 'birth': position, 'last_use': position}
            bindings[identifier]['workspace'] = workspace
        node['kernel'] = {'provider': name, 'relocation_admission': profile['relocation_admission']}
        if 'numeric_mode' in profile:
            node['kernel']['numeric_mode'] = profile['numeric_mode']
    if missing and require_complete:
        raise ValueError('unbound providers prevent complete plan emission: ' + ', '.join(missing))
    placements, arena_bytes = allocate(requests, reuse=allocation_policy == 'reuse')
    bound_outputs = {node['output'] for node in result['nodes'] if node['kernel'] is not None}
    for tensor_name, tensor in result['tensors'].items():
        tensor['physical_producer_bound'] = tensor_name in bound_outputs
    fragments = []
    for identifier in ir['schedule']:
        if identifier not in bindings:
            continue
        binding = bindings[identifier]
        profile = profiles[binding['profile']]
        ports = {port: {'slot': 'internal_addr', **placements[tensor_name]}
                 for port, tensor_name in binding['tensor_ports'].items()}
        if 'workspace' in binding:
            ports['workspace'] = {'slot': 'internal_addr', **placements[binding['workspace']]}
        ports.update(binding['constants'])
        fragments.append({'node': identifier, 'ports': ports,
                          'trace': emit_fragment(profile, ports, arena_bytes, 7322624)})
    result.update(allocations=placements, partial_arena_bytes=arena_bytes, unbound_providers=missing,
                  fragments=fragments, hardware_ready=False, execution_plan=None,
                  allocation_complete=not missing,
                  arbitrary_weight_numerical_admission=False,
                  status='partial graph backend; isolated relocated fragments are offline-only; no whole-layer fallback',
                  layout_scope='port constraints on bound edges, not admission of unbound producers',
                  synchronization='each isolated fragment retains pre-submit polls and an explicit final completion poll')
    if score_library is not None:
        result['attention_numeric_contract'] = {'exp': score_library['exp_contract'],
              'mathematical_softmax_strict_gate_admitted': False,
              'attention_device_admission': 'incomplete; interrupted observation witness and offline providers only'}
    return result


def bound_prefix(compiled):
    fragments = {fragment['node']: fragment for fragment in compiled['fragments']}
    nodes = {node['id']: node for node in compiled['nodes']}
    ready, trace, selected, last_kicks = {compiled['input']}, [], [], {}
    kicks = 0
    for identifier in compiled['schedule']:
        if identifier not in fragments:
            break
        node = nodes[identifier]
        if any(name not in ready for name in node['inputs']):
            raise ValueError('prefix schedule has an unresolved data dependency')
        fragment = fragments[identifier]['trace']
        if not fragment or fragment[-1] != {'kind': 'poll', 'addr': 0x7D0}:
            raise ValueError('prefix fragment must have an explicit completion poll')
        trace.extend(copy.deepcopy(fragment[:-1]))
        kicks += sum(event.get('addr') == KICK and event['kind'] == 'w' for event in fragment)
        last_kicks[identifier] = kicks - 1
        ready.add(node['output'])
        selected.append(identifier)
    if trace:
        trace.append({'kind': 'poll', 'addr': 0x7D0})
    return {'trace': trace, 'nodes': selected, 'last_kicks': last_kicks,
            'remaining_nodes': compiled['schedule'][len(selected):],
            'scope': 'bound semantic prefix only; no IO initialization, tail fallback or full-plan completion'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--import-admitted-plan')
    parser.add_argument('--onnx')
    parser.add_argument('--profiles')
    parser.add_argument('--attention-profiles')
    parser.add_argument('--score-profiles')
    parser.add_argument('--out', required=True)
    parser.add_argument('--projection-order', choices=('qkv', 'vkq'), default='qkv')
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--allocation-policy', choices=('reuse', 'disjoint'), default='reuse')
    arguments = parser.parse_args()
    if arguments.import_admitted_plan:
        if arguments.onnx or arguments.profiles or arguments.attention_profiles or arguments.score_profiles or arguments.require_complete:
            parser.error('profile import and graph compilation are separate operations')
        result = import_profiles(Path(arguments.import_admitted_plan).read_bytes())
    else:
        if not arguments.onnx or not arguments.profiles:
            parser.error('compilation requires --onnx and --profiles')
        result = compile_fragments(onnx.load(arguments.onnx), json.loads(Path(arguments.profiles).read_text()),
                                   tuple(arguments.projection_order), arguments.require_complete,
                                   json.loads(Path(arguments.attention_profiles).read_text()) if arguments.attention_profiles else None,
                                   arguments.allocation_policy,
                                   json.loads(Path(arguments.score_profiles).read_text()) if arguments.score_profiles else None)
    Path(arguments.out).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
