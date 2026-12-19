"""Recognize a static decoder Layer-0 graph and construct its semantic dataflow.

This front end consumes graph edges, shapes and constants, not a hardware trace.
It neither emits register writes nor claims that unbound kernels are admitted.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


class Matcher:
    def __init__(self, model):
        self.model_hash = hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()
        if {item.domain: item.version for item in model.opset_import}.get('') != 13:
            raise ValueError('requires the admitted opset-13 operator grammar')
        try:
            onnx.checker.check_model(model)
            inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
        except Exception as error:
            raise ValueError('invalid or uninferable static graph: ' + str(error)) from error
        self.graph = inferred.graph
        if len(self.graph.input) != 1 or len(self.graph.output) != 1 or self.graph.sparse_initializer:
            raise ValueError('requires one dense input, one output and dense initializers')
        if self.graph.input[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError('source reference graph must have FP32 input; target precision is separate')
        self.nodes = list(self.graph.node)
        if any(len(node.output) != 1 or node.domain not in ('', 'ai.onnx') for node in self.nodes):
            raise ValueError('requires single-output standard operators')
        self.producers = {node.output[0]: (index, node) for index, node in enumerate(self.nodes)}
        self.initializers = {item.name: numpy_helper.to_array(item) for item in self.graph.initializer}
        self.shapes = {}
        for value in list(self.graph.input) + list(self.graph.value_info) + list(self.graph.output):
            dimensions = value.type.tensor_type.shape.dim
            if not dimensions or any(not item.HasField('dim_value') or item.dim_value <= 0 for item in dimensions):
                raise ValueError('all graph tensor shapes must be positive and static')
            self.shapes[value.name] = tuple(item.dim_value for item in dimensions)
        self.input = self.graph.input[0].name
        self.output = self.graph.output[0].name
        shape = self.shape(self.input)
        if len(shape) != 3 or shape[0] != 1:
            raise ValueError('requires a batch-one sequence/hidden input')
        self.tokens, self.hidden = shape[1:]
        self.roles, self.aliases, self.macros, self.owners = {}, {}, [], {}

    def shape(self, name):
        if name in self.initializers:
            return self.initializers[name].shape
        if name not in self.shapes:
            raise ValueError('missing static tensor shape: ' + name)
        return self.shapes[name]

    def node(self, name, kind):
        if name not in self.producers or self.producers[name][1].op_type != kind:
            raise ValueError('expected %s producer for %s' % (kind, name))
        node = self.producers[name][1]
        if len(node.input) != (1 if kind in ('Sqrt', 'Sigmoid', 'Softmax', 'Transpose', 'ReduceMean') else 2):
            raise ValueError('unsupported arity for ' + kind)
        return node

    def constant(self, name):
        if name not in self.initializers:
            raise ValueError('expected graph initializer: ' + name)
        return self.initializers[name]

    def role(self, role, name):
        value = self.constant(name)
        if role in self.roles and self.roles[role] != name:
            if not np.array_equal(self.constant(self.roles[role]), value):
                raise ValueError('inconsistent shared constant role ' + role)
            self.aliases[name] = self.roles[role]
        else:
            self.roles[role] = name
        return name

    def attrs(self, node):
        return {item.name: helper.get_attribute_value(item) for item in node.attribute}

    def const_data(self, node):
        constants = [name for name in node.input if name in self.initializers]
        if len(constants) != 1:
            raise ValueError('requires exactly one constant operand for ' + node.op_type)
        name = constants[0]
        return name, node.input[1] if node.input[0] == name else node.input[0]

    def scalar(self, name):
        value = self.constant(name)
        if value.size != 1 or not np.isfinite(value).all():
            raise ValueError('requires a finite scalar initializer')
        return float(value.reshape(-1)[0])

    def split_kind(self, node, kind):
        selected = [name for name in node.input if name in self.producers and self.producers[name][1].op_type == kind]
        if len(selected) != 1:
            raise ValueError('requires exactly one ' + kind + ' branch')
        name = selected[0]
        return name, node.input[1] if node.input[0] == name else node.input[0]

    def matrix(self, output, rows=None, cols=None):
        node = self.node(output, 'MatMul')
        value = self.constant(node.input[1])
        if value.ndim != 2 or (rows is not None and value.shape[0] != rows) or (cols is not None and value.shape[1] != cols):
            raise ValueError('unsupported matrix shape for ' + output)
        return node

    def transpose(self, output, permutation):
        node = self.node(output, 'Transpose')
        if list(self.attrs(node).get('perm', [])) != list(permutation):
            raise ValueError('unsupported transpose permutation for ' + output)
        return node

    def reshape(self, output, shape):
        node = self.node(output, 'Reshape')
        self.constant(node.input[1])
        if self.shape(output) != tuple(shape):
            raise ValueError('unexpected reshape geometry for ' + output)
        return node

    def rms(self, output, gamma_role):
        multiply = self.node(output, 'Mul')
        gamma, divided = self.const_data(multiply)
        if self.shape(gamma) != (self.hidden,):
            raise ValueError('normalization gamma must match hidden width')
        divide = self.node(divided, 'Div')
        inputs, rooted = divide.input
        root = self.node(rooted, 'Sqrt')
        addition = self.node(root.input[0], 'Add')
        epsilon, mean_output = self.const_data(addition)
        epsilon_value = self.scalar(epsilon)
        if epsilon_value <= 0:
            raise ValueError('RMSNorm epsilon must be positive')
        mean = self.node(mean_output, 'ReduceMean')
        attrs = self.attrs(mean)
        rank = len(self.shape(inputs))
        raw_axes = [int(axis) for axis in attrs.get('axes', [])]
        if any(axis < -rank or axis >= rank for axis in raw_axes):
            raise ValueError('normalization axis is outside its tensor rank')
        axes = [axis % rank for axis in raw_axes]
        if axes != [rank - 1] or attrs.get('keepdims', 1) != 1:
            raise ValueError('requires last-axis RMSNorm with keepdims')
        square = self.node(mean.input[0], 'Mul')
        if list(square.input) != [inputs, inputs]:
            raise ValueError('RMSNorm must reduce the square of its actual input')
        self.role(gamma_role, gamma)
        return {'input': inputs, 'nodes': [square, mean, addition, root, divide, multiply],
                'attrs': {'epsilon': epsilon_value, 'axis': -1, 'gamma_role': gamma_role}}

    def heads(self, output):
        transposed = self.transpose(output, [0, 2, 1, 3])
        reshaped = self.node(transposed.input[0], 'Reshape')
        dimensions = self.shape(reshaped.output[0])
        if len(dimensions) != 4 or dimensions[:2] != (1, self.tokens):
            raise ValueError('head split must preserve batch and token axes')
        self.reshape(reshaped.output[0], dimensions)
        count, width = dimensions[2:]
        if self.shape(reshaped.input[0]) != (1, self.tokens, count * width):
            raise ValueError('head split disagrees with projection width')
        return {'input': reshaped.input[0], 'heads': count, 'width': width, 'nodes': [reshaped, transposed]}

    def rotary(self, output):
        addition = self.node(output, 'Add')
        rotated, cosine_output = self.split_kind(addition, 'MatMul')
        rotation = self.node(rotated, 'MatMul')
        sine = self.node(rotation.input[0], 'Mul')
        sine_constant, head_output = self.const_data(sine)
        cosine = self.node(cosine_output, 'Mul')
        cosine_constant, cosine_head = self.const_data(cosine)
        if head_output != cosine_head:
            raise ValueError('rotary sine/cosine terms must use the same head tensor')
        heads = self.heads(head_output)
        width = heads['width']
        if self.shape(rotation.input[1]) != (width, width):
            raise ValueError('rotary matrix shape disagrees with head width')
        for name in (sine_constant, cosine_constant):
            if self.shape(name) != (1, 1, self.tokens, width):
                raise ValueError('rotary constants must broadcast over batch/head only')
        self.role('R', rotation.input[1])
        self.role('cos', cosine_constant)
        self.role('sin', sine_constant)
        canonical = np.zeros((width, width), dtype=np.float32)
        for index in range(width // 2):
            canonical[width // 2 + index, index] = -1
            canonical[index, width // 2 + index] = 1
        return {'input': heads['input'], 'heads': heads['heads'], 'width': width,
                'nodes': heads['nodes'] + [cosine, sine, rotation, addition],
                'attrs': {'heads': heads['heads'], 'head_dim': width,
                          'split_input_heads': True, 'head_permutation': [0, 2, 1, 3],
                          'formula': '(heads * sin) @ R + heads * cos',
                          'canonical_rotate_half': width % 2 == 0 and bool(np.array_equal(self.constant(rotation.input[1]), canonical))}}

    def repeat(self, output):
        dimensions = self.shape(output)
        if len(dimensions) != 4 or dimensions[0] != 1 or dimensions[2] != self.tokens:
            raise ValueError('repeat output must have batch/head/token/channel axes')
        target_heads, width = dimensions[1], dimensions[3]
        merged = self.reshape(output, dimensions)
        tiled = self.node(merged.input[0], 'Tile')
        expanded = self.node(tiled.input[0], 'Reshape')
        source = expanded.input[0]
        source_shape = self.shape(source)
        if len(source_shape) != 4 or source_shape[0] != 1 or source_shape[2:] != (self.tokens, width):
            raise ValueError('repeat input must be a head tensor')
        source_heads = source_shape[1]
        if target_heads % source_heads:
            raise ValueError('query heads must be an integer multiple of KV heads')
        factor = target_heads // source_heads
        self.reshape(expanded.output[0], (1, source_heads, 1, self.tokens, width))
        if self.constant(tiled.input[1]).reshape(-1).tolist() != [1, 1, factor, 1, 1]:
            raise ValueError('requires grouped KV repeat, not interleaved Tile')
        return {'input': source, 'heads': target_heads, 'kv_heads': source_heads, 'width': width,
                'nodes': [expanded, tiled, merged],
                'attrs': {'repeat': factor, 'query_heads': target_heads, 'kv_heads': source_heads,
                          'head_dim': width, 'head_mapping': 'query_head // repeat', 'split_input_heads': False}}

    def emit(self, identifier, kind, inputs, output, nodes, attrs=None):
        indices = sorted(self.producers[node.output[0]][0] for node in nodes)
        if len(set(indices)) != len(indices) or any(index in self.owners for index in indices):
            raise ValueError('graph nodes cannot be silently covered twice')
        external = set()
        for node in nodes:
            for name in node.input:
                if name in self.initializers:
                    continue
                producer = self.producers.get(name)
                if producer is None or producer[0] not in indices:
                    external.add(name)
        if external != set(inputs):
            raise ValueError('fused macro inputs do not cover its actual data dependencies')
        for index in indices:
            self.owners[index] = identifier
        self.macros.append({'id': identifier, 'kind': kind, 'inputs': list(inputs), 'output': output,
                            'graph_nodes': indices, 'attrs': attrs or {}, 'kernel': None})


def schedule(ir, projection_order=('q', 'k', 'v')):
    if sorted(projection_order) != ['k', 'q', 'v']:
        raise ValueError('projection order must be a Q/K/V permutation')
    pending = list(ir['nodes'])
    ready = {ir['input']}
    result = []
    ranks = {role + '_projection': index for index, role in enumerate(projection_order)}
    while pending:
        candidates = [node for node in pending if all(name in ready for name in node['inputs'])]
        if not candidates:
            raise ValueError('semantic macro graph has a cycle or missing input')
        selected = min(candidates, key=lambda node: (0, ranks[node['id']]) if node['id'] in ranks else (1, min(node['graph_nodes'])))
        pending.remove(selected)
        ready.add(selected['output'])
        result.append(selected['id'])
    return result


def build_ir(model, projection_order=('q', 'k', 'v')):
    match = Matcher(model)
    final = match.node(match.output, 'Add')
    down_output, residual1 = match.split_kind(final, 'MatMul')
    down = match.matrix(down_output, cols=match.hidden)
    gated = match.node(down.input[0], 'Mul')
    up_output, silu_output = match.split_kind(gated, 'MatMul')
    up = match.matrix(up_output, rows=match.hidden)
    silu = match.node(silu_output, 'Mul')
    sigmoid_output, gate_output = match.split_kind(silu, 'Sigmoid')
    sigmoid = match.node(sigmoid_output, 'Sigmoid')
    if sigmoid.input[0] != gate_output:
        raise ValueError('SiLU must multiply sigmoid(gate) by the same gate')
    gate = match.matrix(gate_output, rows=match.hidden, cols=match.shape(up.input[1])[1])
    if gate.input[0] != up.input[0]:
        raise ValueError('SwiGLU gate and up projections must share their input')
    intermediate = match.shape(up.input[1])[1]
    if match.shape(down.input[1]) != (intermediate, match.hidden):
        raise ValueError('down projection must consume the SwiGLU width')
    norm2_output = gate.input[0]
    norm2 = match.rms(norm2_output, 'g2')
    if norm2['input'] != residual1:
        raise ValueError('norm2 and final residual must use the same residual1')
    first_add = match.node(residual1, 'Add')
    projected, residual_input = match.split_kind(first_add, 'MatMul')
    if residual_input != match.input:
        raise ValueError('attention residual must preserve the actual graph input')
    output_projection = match.matrix(projected, rows=match.hidden, cols=match.hidden)
    context_output = output_projection.input[0]
    context_merge = match.reshape(context_output, (1, match.tokens, match.hidden))
    context_transpose = match.transpose(context_merge.input[0], [0, 2, 1, 3])
    context = match.node(context_transpose.input[0], 'MatMul')
    probability_transpose = match.transpose(context.input[0], [0, 1, 3, 2])
    probability = probability_transpose.input[0]
    softmax = match.node(probability, 'Softmax')
    raw_axis = int(match.attrs(softmax).get('axis', -1))
    if raw_axis < -4 or raw_axis >= 4:
        raise ValueError('softmax axis is outside its tensor rank')
    axis = raw_axis % 4
    masked_output = softmax.input[0]
    masked = match.node(masked_output, 'Add')
    mask, scaled_output = match.const_data(masked)
    if match.shape(mask) != (1, 1, match.tokens, match.tokens):
        raise ValueError('attention mask must have explicit key/query geometry')
    scaled = match.node(scaled_output, 'Mul')
    scale, score_output = match.const_data(scaled)
    scale_value = match.scalar(scale)
    score = match.node(score_output, 'MatMul')
    query_transpose = match.transpose(score.input[1], [0, 1, 3, 2])
    query_rotary_output = query_transpose.input[0]
    query_rotary = match.rotary(query_rotary_output)
    key_repeat_output = score.input[0]
    key_repeat = match.repeat(key_repeat_output)
    key_rotary_output = key_repeat['input']
    key_rotary = match.rotary(key_rotary_output)
    value_repeat_output = context.input[1]
    value_repeat = match.repeat(value_repeat_output)
    value_heads = match.heads(value_repeat['input'])
    heads, kv_heads, width = query_rotary['heads'], key_rotary['heads'], query_rotary['width']
    if not (heads == key_repeat['heads'] == value_repeat['heads'] and kv_heads == value_repeat['kv_heads'] == value_heads['heads']
            and width == key_rotary['width'] == key_repeat['width'] == value_repeat['width'] == value_heads['width']
            and match.hidden == heads * width):
        raise ValueError('inconsistent Q/K/V head geometry')
    projections = {role: match.matrix(output, rows=match.hidden, cols=columns)
                   for role, output, columns in (('q', query_rotary['input'], heads * width),
                                                 ('k', key_rotary['input'], kv_heads * width),
                                                 ('v', value_heads['input'], kv_heads * width))}
    norm1_output = projections['q'].input[0]
    if any(node.input[0] != norm1_output for node in projections.values()):
        raise ValueError('Q/K/V projections must share norm1')
    norm1 = match.rms(norm1_output, 'g1')
    if norm1['input'] != match.input:
        raise ValueError('norm1 must consume the actual graph input')
    for role, node in projections.items():
        match.role('W' + role + 'T', node.input[1])
    for role, node in (('WoT', output_projection), ('WgT', gate), ('WuT', up), ('WdT', down)):
        match.role(role, node.input[1])
    match.role('mask', mask)
    match.role('attention_scale', scale)
    match.emit('norm1', 'RMSNorm', [match.input], norm1_output, norm1['nodes'], norm1['attrs'])
    for role, node in projections.items():
        match.emit(role + '_projection', 'MatMul', [norm1_output], node.output[0], [node], {'weight_role': 'W' + role + 'T'})
    match.emit('q_rotary', 'RotaryMix', [query_rotary['input']], query_rotary_output, query_rotary['nodes'], query_rotary['attrs'])
    match.emit('k_rotary', 'RotaryMix', [key_rotary['input']], key_rotary_output, key_rotary['nodes'], key_rotary['attrs'])
    match.emit('k_repeat', 'GroupedKVRepeat', [key_rotary_output], key_repeat_output, key_repeat['nodes'], key_repeat['attrs'])
    match.emit('v_repeat', 'GroupedKVRepeat', [value_heads['input']], value_repeat_output,
               value_heads['nodes'] + value_repeat['nodes'], {**value_repeat['attrs'], 'split_input_heads': True})
    match.emit('qk_score', 'ScaledMaskedMatMul', [key_repeat_output, query_rotary_output], masked_output,
               [query_transpose, score, scaled, masked], {'scale': scale_value, 'transpose_rhs': True,
                   'logical_axes': ['batch', 'head', 'key', 'query']})
    match.emit('softmax', 'Softmax', [masked_output], probability, [softmax], {'axis': axis})
    match.emit('pv', 'BatchedMatMul', [probability, value_repeat_output], context_output,
               [probability_transpose, context, context_transpose, context_merge],
               {'transpose_lhs': True, 'merge_heads': True, 'result_permutation': [0, 2, 1, 3]})
    match.emit('o_residual', 'MatMulAdd', [context_output, match.input], residual1, [output_projection, first_add], {'weight_role': 'WoT'})
    match.emit('norm2', 'RMSNorm', [residual1], norm2_output, norm2['nodes'], norm2['attrs'])
    match.emit('gate_silu', 'MatMulSiLU', [norm2_output], silu_output, [gate, sigmoid, silu], {'weight_role': 'WgT'})
    match.emit('up_gate', 'MatMulMul', [norm2_output, silu_output], gated.output[0], [up, gated], {'weight_role': 'WuT'})
    match.emit('down_residual', 'MatMulAdd', [gated.output[0], residual1], match.output, [down, final], {'weight_role': 'WdT'})
    if set(match.owners) != set(range(len(match.nodes))):
        raise ValueError('uncovered graph nodes remain; no frozen-plan fallback is allowed')
    macro_owner = {node['output']: node['id'] for node in match.macros}
    for macro in match.macros:
        owned_outputs = {match.nodes[index].output[0] for index in macro['graph_nodes']}
        for node in match.nodes:
            if match.producers[node.output[0]][0] not in macro['graph_nodes']:
                if any(name in owned_outputs and name != macro['output'] for name in node.input):
                    raise ValueError('fused internal tensor has an undeclared external consumer')
    tensors = {name: {'shape': list(match.shape(name)), 'logical_bytes_fp16': math.prod(match.shape(name)) * 2,
                      'physical_layout': None, 'physical_bytes': None}
               for name in [match.input] + list(macro_owner)}
    target = {'tokens': match.tokens, 'hidden': match.hidden, 'query_heads': heads, 'kv_heads': kv_heads,
              'head_dim': width, 'intermediate': intermediate}
    causal = np.where(np.arange(match.tokens)[:, None] > np.arange(match.tokens)[None, :], -10000.0, 0.0).astype(np.float32)
    compatible = (target == {'tokens': 280, 'hidden': 576, 'query_heads': 9, 'kv_heads': 3, 'head_dim': 64, 'intermediate': 1536}
                  and norm1['attrs']['epsilon'] == norm2['attrs']['epsilon'] == float(np.float32(1e-5))
                  and scale_value == 0.125 and axis == 2 and query_rotary['attrs']['canonical_rotate_half']
                  and key_rotary['attrs']['canonical_rotate_half'] and np.array_equal(match.constant(mask).reshape(match.tokens, match.tokens), causal))
    ir = {'version': 1, 'model_proto_sha256': match.model_hash, 'input': match.input, 'output': match.output,
          'source_precision': 'float32', 'target_precision': 'float16', 'geometry': target,
          'graph_node_count': len(match.nodes), 'covered_graph_nodes': sorted(match.owners),
          'nodes': match.macros, 'tensors': tensors, 'constant_roles': match.roles, 'constant_aliases': match.aliases,
          'initializer_fingerprints': {role: {'source_name': name, 'shape': list(match.shape(name)),
              'sha256': hashlib.sha256(match.constant(name).tobytes()).hexdigest()} for role, name in match.roles.items()},
          'target_profile_compatible': bool(compatible), 'hardware_ready': False,
          'profile_compatibility_scope': 'geometry/scalar/mask/rotation structure only, not numerical weight admission',
          'status': 'semantic graph only; kernel binding, physical layout, allocation and event emission are not implemented'}
    ir['schedule'] = schedule(ir, projection_order)
    positions = {identifier: index for index, identifier in enumerate(ir['schedule'])}
    lifetimes = {}
    for name in tensors:
        birth = positions[macro_owner[name]] if name in macro_owner else -1
        uses = [positions[node['id']] for node in match.macros if name in node['inputs']]
        if name == match.output:
            uses.append(len(ir['schedule']))
        lifetimes[name] = {'birth': birth, 'last_use': max(uses, default=birth), 'physical_layout_unbound': True}
    ir['lifetimes'] = lifetimes
    ir['interval_semantics'] = 'closed macro positions; do not reuse end==birth storage without an admitted in-place provider'
    return ir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--projection-order', choices=('qkv', 'vkq'), default='qkv')
    arguments = parser.parse_args()
    path = Path(arguments.onnx)
    ir = build_ir(onnx.load(path), tuple(arguments.projection_order))
    ir['source_onnx_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(arguments.out).write_text(json.dumps(ir, indent=2) + '\n')
    print(json.dumps({'graph_nodes': ir['graph_node_count'], 'macro_nodes': len(ir['nodes']),
                      'schedule': ir['schedule'], 'hardware_ready': ir['hardware_ready']}))


if __name__ == '__main__':
    main()
