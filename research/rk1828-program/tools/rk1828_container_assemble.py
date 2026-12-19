#!/usr/bin/env python3
"""Assemble one RKNX submodel using its declared section lengths.

The 0x58-byte RKNX_SUB descriptor holds submodel size, command size and padding.
FlatBuffer tables belong to Header/SubModel sections, not to that descriptor.
--rebuild-shell serializes both FlatBuffers from the supported typed values.
"""
import argparse
import struct

HEADER_OFF = 0x50
DESCRIPTOR_SIZE = 0x58


def parse_layout(blob):
    if len(blob) < HEADER_OFF or blob[:4] != b'RKNX':
        raise ValueError('truncated or missing RKNX prefix')
    header_size, network, header_pad = struct.unpack_from('<QQQ', blob, 0x38)
    descriptor = HEADER_OFF + header_size + header_pad
    if descriptor + DESCRIPTOR_SIZE > len(blob):
        raise ValueError('descriptor outside the container')
    if blob[descriptor:descriptor + 8] != b'RKNX_SUB':
        raise ValueError('RKNX_SUB missing at the declared descriptor offset')
    sub_size, command_size, sub_pad = struct.unpack_from('<QQQ', blob, descriptor + 8)
    sub_offset = descriptor + DESCRIPTOR_SIZE
    if not header_size or not sub_size:
        raise ValueError('empty Header or SubModel section')
    if sub_offset + sub_size + sub_pad != network:
        raise ValueError('SubModel sections do not end at network_offset')
    if network + command_size != len(blob):
        raise ValueError('command size does not match the file boundary')
    return {'header_size': header_size, 'header_pad': header_pad,
            'descriptor_offset': descriptor, 'sub_fbs_offset': sub_offset,
            'sub_fbs_size': sub_size, 'sub_pad': sub_pad,
            'network_offset': network, 'command_size': command_size}


def build_descriptor(sub_fbs_size, command_size, sub_pad):
    values = (sub_fbs_size, command_size, sub_pad)
    if any(not isinstance(value, int) or not 0 <= value < 1 << 64 for value in values):
        raise ValueError('descriptor sizes must be uint64 values')
    return b'RKNX_SUB' + struct.pack('<QQQ', *values) + bytes(DESCRIPTOR_SIZE - 32)


def assemble(src, rebuild_shell=False):
    layout = parse_layout(src)
    descriptor, sub_offset, network = (layout[key] for key in (
        'descriptor_offset', 'sub_fbs_offset', 'network_offset'))
    header_end = HEADER_OFF + layout['header_size']
    sub_end = sub_offset + layout['sub_fbs_size']
    if any(src[4:0x38]) or any(src[descriptor + 32:sub_offset]):
        raise ValueError('unsupported nonzero prefix/descriptor reserved fields')
    if any(src[header_end:descriptor]) or any(src[sub_end:network]):
        raise ValueError('unsupported nonzero section padding')
    header = src[HEADER_OFF:header_end]
    submodel = src[sub_offset:sub_end]
    mode = 'all' if rebuild_shell is True else rebuild_shell
    if mode not in (False, 'header', 'submodel', 'all'):
        raise ValueError('unknown shell rebuild mode')
    if mode:
        from rknn.fbs.Header import Header
        from rknn.fbs.SubModel import SubModel
        from rk1828_shell_build import build_header, build_submodel, parse_header, parse_submodel
        if mode in ('header', 'all'):
            root_header = Header.GetRootAs(header, 0)
            if root_header.SubmodelNumber() != 1 or root_header.IoConfigsLength() != 1:
                raise ValueError('typed Header rebuild admits one submodel and one IO configuration')
            header_values = parse_header(root_header)
            header = build_header(header_values)
            if parse_header(Header.GetRootAs(header, 0)) != header_values:
                raise ValueError('Header typed round-trip failed')
        if mode in ('submodel', 'all'):
            root_submodel = SubModel.GetRootAs(submodel, 0)
            if root_submodel.ComputeGraphsLength() != 1:
                raise ValueError('typed SubModel rebuild admits one compute graph')
            graph = root_submodel.ComputeGraphs(0)
            if graph.TasksLength() != 1 or graph.MemoryAllocationsLength() != 1:
                raise ValueError('typed SubModel rebuild admits one task and one allocation')
            if any(root_submodel.InputShapeInfos(index).ShapesLength() != 1
                   for index in range(root_submodel.InputShapeInfosLength())):
                raise ValueError('typed SubModel rebuild admits one shape per input shape record')
            sub_values = parse_submodel(root_submodel)
            submodel = build_submodel(sub_values)
            if parse_submodel(SubModel.GetRootAs(submodel, 0)) != sub_values:
                raise ValueError('SubModel typed round-trip failed')
        if len(header) > layout['header_size'] or len(submodel) > layout['sub_fbs_size']:
            raise ValueError('serialized FlatBuffer exceeds its reserved section')
    out = bytearray(len(src))
    out[:4] = b'RKNX'
    struct.pack_into('<QQQ', out, 0x38, layout['header_size'], network, layout['header_pad'])
    out[HEADER_OFF:HEADER_OFF + len(header)] = header
    out[descriptor:sub_offset] = build_descriptor(layout['sub_fbs_size'], layout['command_size'], layout['sub_pad'])
    out[sub_offset:sub_offset + len(submodel)] = submodel
    out[network:] = src[network:]
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="container built by our tools")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="require byte identity with --model")
    ap.add_argument("--rebuild-shell", nargs='?', const='all', default=False,
                    choices=('header', 'submodel', 'all'), help="serialize typed shell sections")
    a = ap.parse_args()

    src = open(a.model, "rb").read()
    blob = assemble(src, rebuild_shell=a.rebuild_shell)
    open(a.out, "wb").write(blob)
    print("assembled %d bytes -> %s" % (len(blob), a.out))
    if a.check:
        diff = [i for i, (x, y) in enumerate(zip(blob, src)) if x != y]
        print("differing bytes vs the source: %d" % len(diff))
        if diff:
            print("first:", [hex(i) for i in diff[:8]])
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
