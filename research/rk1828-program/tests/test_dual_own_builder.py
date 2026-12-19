#!/usr/bin/env python3
"""Structural regressions for the geometry-only two-Task container builder."""
import struct
import unittest

import rk1828_build_dual_own as dual
import rk1828_min_container as mc


def geometry():
    g = mc.geometry_metadata(20, 14, 8, 16)
    g["input_bytes"] = g["output_bytes"] = 9216
    return g


def block(size=4096, program=b"\x13\x00\x00\x00" * 8):
    command = bytearray(size)
    for offset, value in [(0x00, mc.NNRV_MAGIC), (0x04, 2), (0x08, dual.CODE - 16),
                          (0x14, 1), (0x18, 0x60), (0x60, mc.DMXE_MAGIC),
                          (0xe0, 1), (0xe4, 1)]:
        struct.pack_into("<I", command, offset, value)
    if dual.CODE - 16 + len(program) <= size:
        command[dual.CODE - 16:dual.CODE - 16 + len(program)] = program
    return bytes(command)


class DualOwnBuilderTests(unittest.TestCase):
    def test_structure_is_two_tasks_on_two_cores(self):
        g = geometry()
        size = dual.CODE + 1024
        command = block(size) + block(size)
        model, layout = dual.make_dual_container(g, size, 46592, 10240, command,
                                                b"\0" * 20480)
        dump = dual.structural_dump(model, layout)
        self.assertEqual([t["plan_core"] for t in dump["tasks"]], [0, 1])
        self.assertEqual([t["inputs"] for t in dump["tasks"]], [[0], [0]])
        self.assertEqual([t["outputs"] for t in dump["tasks"]], [[1], [1]])
        self.assertEqual([t["internals"] for t in dump["tasks"]], [[2], [5]])
        self.assertEqual([a["core"] for a in dump["allocs"]], [0, 1])
        self.assertEqual([a["cmd"] for a in dump["allocs"]], [size, size])
        self.assertEqual([a["weight"] for a in dump["allocs"]], [10240, 10240])
        self.assertEqual(dump["submodel"]["command_size"], 2 * size)
        self.assertEqual(dump["submodel"]["internal_size"], 2 * 46592)
        self.assertEqual(dump["submodel"]["weight_size"], 2 * 10240)
        self.assertEqual(dump["submodel"]["npu_per_vrv"], 2)
        self.assertEqual([t["plan_size"] for t in dump["tensors"] if t["category"] == 7],
                         [46592, 46592])

    def test_output_override_changes_only_that_core(self):
        g = geometry()
        size = dual.CODE + 1024
        outputs = [dict(shape=[1, 32, 20, 14], orig=[1, 32, 20, 14],
                        stride=[8960, 280, 14, 1], plan_size=18432), None]
        model, layout = dual.make_dual_container(g, size, 46592, 10240,
                                                block(size) * 2, b"\0" * 20480, outputs)
        dump = dual.structural_dump(model, layout)
        rows = [(t["plan_size"], t["plan_core"]) for t in dump["tensors"] if t["category"] == 2]
        self.assertEqual(rows, [(18432, 0), (9216, 1)])

    def test_mismatched_command_length_is_rejected(self):
        with self.assertRaises(SystemExit):
            dual.make_dual_container(geometry(), 4096, 46592, 10240,
                                     block(4096), b"\0" * 20480)

    def test_mismatched_weight_length_is_rejected(self):
        with self.assertRaises(SystemExit):
            dual.make_dual_container(geometry(), 4096, 46592, 10240,
                                     block(4096) * 2, b"\0" * 10240)

    def test_core_command_block_rejects_stray_bytes(self):
        size = dual.CODE + 4096
        program = b"\x13\x00\x00\x00" * 8
        good = dual.core_command_block(program, size, "core0")
        self.assertEqual(len(good), size)
        self.assertEqual(good[0:4], b"NNRV")
        tampered = bytearray(good)
        tampered[0x200] = 1
        allowed = bytearray(size)
        for offset, width in dual.BOOT_FIELDS:
            allowed[offset:offset + width] = b"\x01" * width
        allowed[dual.CODE - 16:dual.CODE - 16 + len(program)] = b"\x01" * len(program)
        stray = [i for i, v in enumerate(tampered) if v and not allowed[i]]
        self.assertEqual(stray, [0x200])

    def test_program_overrun_is_rejected(self):
        program = b"\x13\x00\x00\x00" * 4
        with self.assertRaises(SystemExit):
            dual.core_command_block(program, dual.CODE - 16 + 8, "core0")


if __name__ == "__main__":
    unittest.main()
