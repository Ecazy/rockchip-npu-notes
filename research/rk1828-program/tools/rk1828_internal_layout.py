#!/usr/bin/env python3
"""Grow one admitted internal arena or uniformly translate symbolic plan pointers.

These operations preserve buffer separations. They do not admit arbitrary aliases,
infer allocation lifetimes, or establish physical alignment and capacity limits.
"""
import argparse
import copy
import json
from pathlib import Path

from rk1828_container_assemble import parse_layout
from rk1828_plan_fields import STRIDE


def grow_arena(blob, new_size):
    from rknn.fbs.SubModel import SubModel
    from rk1828_shell_build import build_submodel, parse_submodel
    layout = parse_layout(blob)
    root = SubModel.GetRootAs(blob, layout['sub_fbs_offset'])
    if root.ComputeGraphsLength() != 1:
        raise ValueError('only one compute graph is admitted')
    graph = root.ComputeGraphs(0)
    if graph.TasksLength() != 1 or graph.MemoryAllocationsLength() != 1:
        raise ValueError('only one task and allocation are admitted')
    values = parse_submodel(root)
    old_size = values['internal_size']
    if not isinstance(new_size, int) or new_size < old_size or new_size >= 1 << 63 or new_size % 256:
        raise ValueError('arena growth requires a 256-aligned size at least as large as the original')
    memory = values['task']['memory_info']
    allocation = values['memalloc']
    if values['kvcache_size'] or memory['kvcache_size'] or memory['nbuf_size']:
        raise ValueError('KV cache and N-buffer allocations are outside this admission')
    tensors = [values['tensors'][index] for index in values['task']['internals']
               if values['tensors'][index]['category'] == 7]
    if len(tensors) != 1:
        raise ValueError('requires exactly one internal arena tensor')
    if not (memory['internal_size'] == allocation['internal'] == tensors[0]['plan_size'] == old_size):
        raise ValueError('inconsistent internal allocation declarations')
    if allocation['total'] != old_size + allocation['weight'] + allocation['command']:
        raise ValueError('unmodelled components in the total allocation')
    if memory['cmd_size'] != values['command_size'] or memory['weight_size'] != values['weight_size']:
        raise ValueError('inconsistent command/weight allocation declarations')
    delta = new_size - old_size
    if allocation['total'] + delta >= 1 << 63:
        raise ValueError('total allocation exceeds its signed 64-bit representation')
    values['internal_size'] = new_size
    memory['internal_size'] = new_size
    allocation['internal'] = new_size
    allocation['total'] += delta
    tensors[0]['plan_size'] = new_size
    serialized = build_submodel(values)
    if len(serialized) > layout['sub_fbs_size']:
        raise ValueError('new SubModel does not fit its reserved section')
    result = bytearray(blob)
    start = layout['sub_fbs_offset']
    result[start:start + layout['sub_fbs_size']] = serialized + bytes(layout['sub_fbs_size'] - len(serialized))
    if parse_submodel(SubModel.GetRootAs(result, start)) != values:
        raise ValueError('resized SubModel typed round-trip failed')
    return bytes(result)


def translate_plan(plan, delta, old_size, new_size):
    if not isinstance(delta, int) or delta < 0 or delta % 256:
        raise ValueError('translation must be a nonnegative multiple of 256 bytes')
    if not isinstance(old_size, int) or not isinstance(new_size, int) or old_size <= 0 or new_size < old_size + delta:
        raise ValueError('new arena cannot contain the translated old arena')
    result = copy.deepcopy(plan)
    changed = 0
    for event in result['trace']:
        if event.get('kind') not in set(STRIDE) | {'poll', 'r'}:
            raise ValueError('unknown event prevents complete pointer translation')
        source = event.get('src', {})
        if source.get('slot') != 'internal_addr':
            continue
        if event['kind'] != 'w' or not isinstance(source.get('addend'), int):
            raise ValueError('only scalar symbolic internal pointers are admitted')
        if not 0 <= source['addend'] < old_size:
            raise ValueError('original internal pointer is outside the declared arena')
        source['addend'] += delta
        event['value'] = (event['value'] + delta) & 0xFFFFFFFF
        changed += 1
    if not changed:
        raise ValueError('no symbolic internal pointers found')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    grow = commands.add_parser('grow')
    grow.add_argument('--model', required=True)
    grow.add_argument('--out', required=True)
    grow.add_argument('--size', type=lambda value: int(value, 0), required=True)
    move = commands.add_parser('translate')
    move.add_argument('--plan', required=True)
    move.add_argument('--out', required=True)
    for option in ('delta', 'old-size', 'new-size'):
        move.add_argument('--' + option, type=lambda value: int(value, 0), required=True)
    arguments = parser.parse_args()
    if arguments.operation == 'grow':
        result = grow_arena(Path(arguments.model).read_bytes(), arguments.size)
        Path(arguments.out).write_bytes(result)
    else:
        plan = json.loads(Path(arguments.plan).read_text())
        result = translate_plan(plan, arguments.delta, arguments.old_size, arguments.new_size)
        Path(arguments.out).write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
