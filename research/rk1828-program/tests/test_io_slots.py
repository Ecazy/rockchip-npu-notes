import os
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from rk1828_io_slots import io_counts, io_slot_values
from rk1828_container_assemble import build_descriptor
import rk1828_emulate as emulate


def fixture(configurations=((0, 2, 1),), default_shape=0):
    header = bytearray(512)
    struct.pack_into('<I', header, 0, 32)
    struct.pack_into('<HH', header, 8, 24, 12)
    struct.pack_into('<HH', header, 8 + 4 + 8 * 2, 4, 8)
    struct.pack_into('<iII', header, 32, 24, default_shape, 24)
    struct.pack_into('<I', header, 64, len(configurations))
    for index, (shape_id, inputs, outputs) in enumerate(configurations):
        table = 128 + index * 128
        pointer = 68 + index * 4
        struct.pack_into('<I', header, pointer, table - pointer)
        struct.pack_into('<HHHHH', header, table - 12, 10, 16, 4, 8, 12)
        struct.pack_into('<iIII', header, table, 12, shape_id, 40, 84)
        struct.pack_into('<I', header, table + 48, inputs)
        struct.pack_into('<I', header, table + 96, outputs)
    descriptor = 0x50 + len(header) + 8
    network = descriptor + 0x58 + 8 + 8
    blob = bytearray(network + 8)
    blob[:4] = b'RKNX'
    struct.pack_into('<QQQ', blob, 0x38, len(header), network, 8)
    blob[0x50:0x50 + len(header)] = header
    blob[descriptor:descriptor + 0x58] = build_descriptor(8, 8, 8)
    return bytes(blob)


class IoContext(unittest.TestCase):
    def test_counts_every_input_and_output(self):
        self.assertEqual(io_counts(fixture()), (2, 1))
        self.assertEqual(io_counts(fixture(((0, 1, 1),))), (1, 1))

    def test_selects_the_declared_default_shape(self):
        blob = fixture(((0, 1, 1), (7, 2, 1)), default_shape=7)
        self.assertEqual(io_counts(blob), (2, 1))

    def test_rejects_ambiguous_missing_and_unbounded_vectors(self):
        for blob in (fixture(((0, 1, 1), (0, 2, 1))), fixture(default_shape=7),
                     fixture(((0, 1 << 30, 1),)), fixture(((0, 33, 1),))):
            with self.assertRaises(ValueError):
                io_counts(blob)

    def test_third_slot_does_not_collide_with_internal_memory(self):
        self.assertEqual(io_slot_values(3), {0: 0x04440000, 1: 0x05550000, 2: 0x07770000})
        self.assertEqual(io_slot_values(3, 'sub'), {0: 0x02220000, 1: 0x03330000, 2: 0x05550000})
        slots = emulate.exec_params_slots(0x100, 3)
        self.assertEqual(slots[0x198], 0x07770000)
        self.assertEqual(slots[0x110], 0x06660000)
        self.assertEqual(emulate.exec_params_slots(0x100), emulate.exec_params_slots(0x100, 2))

    @unittest.skipUnless((ROOT / 'results/2026-12-10-pack-geometry/1.2.0/add-280x576/model.rknn').exists(), 'Add archive missing')
    def test_real_add_output_writes_use_the_third_slot(self):
        model = ROOT / 'results/2026-12-10-pack-geometry/1.2.0/add-280x576/model.rknn'
        try:
            geometry = emulate.container_geometry(model.read_bytes())
        except ValueError as error:
            self.skipTest(str(error))
        self.assertEqual(io_counts(model.read_bytes()), (2, 1))
        complete = emulate.build_trace(str(model))
        old_slots = emulate.exec_params_slots(geometry['exec_params'], 2)
        legacy = emulate.build_trace(str(model), slots=old_slots)
        changes = [(old, new) for old, new in zip(legacy['trace'], complete['trace']) if old != new]
        self.assertEqual(len(changes), 3)
        for (old, new), offset in zip(changes, (0, 131072, 262144)):
            self.assertEqual(old['addr'], 0xFFF04030)
            self.assertEqual(old['value'], offset)
            self.assertEqual(new['value'], 0x07770000 + offset)
