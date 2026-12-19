"""Bounded Header/IO-config reader for the observed RKNX FlatBuffer schema.

Header fields 8/9 are DefaultShapeId/IoConfigs; IO-config fields 0/1/2
are ShapeId/Inputs/Outputs. Counts are read without importing toolkit bindings.
"""
import struct

from rk1828_container_assemble import HEADER_OFF, parse_layout


def io_counts(blob):
    layout = parse_layout(blob)
    header = memoryview(blob)[HEADER_OFF:HEADER_OFF + layout['header_size']]

    def read(format_string, offset):
        width = struct.calcsize(format_string)
        if offset < 0 or offset + width > len(header):
            raise ValueError('IO metadata read outside the declared Header')
        return struct.unpack_from(format_string, header, offset)[0]

    def field(table, index):
        vtable = table - read('<i', table)
        length, object_size = read('<H', vtable), read('<H', vtable + 2)
        if length < 4 or length % 2 or vtable + length > len(header) or object_size < 4 or table + object_size > len(header):
            raise ValueError('invalid IO metadata table boundary')
        if 4 + index * 2 >= length:
            return None
        offset = read('<H', vtable + 4 + index * 2)
        if not offset:
            return None
        if offset < 4 or offset % 4 or offset + 4 > object_size:
            raise ValueError('invalid IO metadata field offset')
        return table + offset

    def vector(pointer):
        if pointer is None:
            return None, 0
        relative = read('<I', pointer)
        if relative < 4:
            raise ValueError('invalid IO metadata vector pointer')
        position = pointer + relative
        count = read('<I', position)
        if position + 4 + 4 * count > len(header):
            raise ValueError('IO metadata vector exceeds the Header')
        return position, count

    root = read('<I', 0)
    if root < 4:
        raise ValueError('invalid Header root pointer')
    shape_field = field(root, 8)
    default_shape = read('<I', shape_field) if shape_field is not None else 0
    configurations, count = vector(field(root, 9))
    matches = []
    for index in range(count):
        pointer = configurations + 4 + index * 4
        relative = read('<I', pointer)
        if relative < 4:
            raise ValueError('invalid IO configuration pointer')
        configuration = pointer + relative
        shape_field = field(configuration, 0)
        shape_id = read('<I', shape_field) if shape_field is not None else 0
        if shape_id == default_shape:
            inputs = vector(field(configuration, 1))[1]
            outputs = vector(field(configuration, 2))[1]
            matches.append((inputs, outputs))
    if len(matches) != 1:
        raise ValueError('requires one IO configuration for the default shape')
    inputs, outputs = matches[0]
    if not outputs or not 1 <= inputs + outputs <= 32:
        raise ValueError('IO slot count is outside the modelled context')
    return inputs, outputs


def io_slot_values(count, coordinates='file'):
    if not isinstance(count, int) or not 1 <= count <= 32:
        raise ValueError('IO slot count must be in [1,32]')
    if coordinates not in ('file', 'sub'):
        raise ValueError('unknown IO sentinel coordinate model')
    start = 4 if coordinates == 'file' else 2
    return {index: (start + index + (index >= 2)) * 0x01110000 for index in range(count)}
