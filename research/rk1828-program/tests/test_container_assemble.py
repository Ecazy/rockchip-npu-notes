"""Offline guard: the container can be assembled from our own pieces (C-1639/C-1640)."""
import os
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
from rk1828_container_assemble import assemble, build_descriptor, parse_layout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools/rk1828_container_assemble.py")
LAYER = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output/model.rknn")


def fixture(header_size=0x120, sub_size=0x80):
    descriptor = 0x50 + header_size + 8
    network = descriptor + 0x58 + sub_size + 8
    blob = bytearray(network + 64)
    blob[:4] = b'RKNX'
    struct.pack_into('<QQQ', blob, 0x38, header_size, network, 8)
    blob[0x50:0x50 + header_size] = bytes([0xA5]) * header_size
    blob[descriptor:descriptor + 0x58] = build_descriptor(sub_size, 64, 8)
    blob[descriptor + 0x58:network - 8] = bytes([0x5A]) * sub_size
    blob[network:] = bytes(range(64))
    return bytes(blob)


class ContainerLayout(unittest.TestCase):
    def test_section_offsets_follow_declared_sizes(self):
        for header_size, sub_size in ((0x120, 0x80), (0x2E8, 0x5A0), (0x330, 0x600)):
            blob = fixture(header_size, sub_size)
            layout = parse_layout(blob)
            self.assertEqual(layout['descriptor_offset'], 0x50 + header_size + 8)
            self.assertEqual(layout['sub_fbs_offset'], layout['descriptor_offset'] + 0x58)
            self.assertEqual(assemble(blob), blob)

    def test_descriptor_is_magic_and_uint64_lengths(self):
        descriptor = build_descriptor(1 << 40, 1 << 41, 8)
        self.assertEqual(len(descriptor), 0x58)
        self.assertEqual(descriptor[:8], b'RKNX_SUB')
        self.assertEqual(struct.unpack_from('<QQQ', descriptor, 8), (1 << 40, 1 << 41, 8))
        self.assertFalse(any(descriptor[32:]))

    def test_rejects_truncated_and_inconsistent_sections(self):
        blob = fixture()
        for truncated in (blob[:20], blob[:-1]):
            with self.assertRaises(ValueError):
                assemble(truncated)
        invalid = bytearray(blob)
        struct.pack_into('<Q', invalid, 0x40, len(blob))
        with self.assertRaisesRegex(ValueError, 'network_offset'):
            assemble(invalid)

    def test_rejects_unknown_reserved_fields_instead_of_erasing_them(self):
        blob = bytearray(fixture())
        layout = parse_layout(blob)
        for position in (4, layout['descriptor_offset'] + 32,
                         0x50 + layout['header_size'], layout['network_offset'] - 1):
            changed = bytearray(blob)
            changed[position] = 1
            with self.assertRaises(ValueError):
                assemble(changed)


@unittest.skipUnless(os.path.exists(LAYER), "layer-0 container not present")
class Assemble(unittest.TestCase):
    def test_assembly_reproduces_the_container(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "a.rknn")
            r = subprocess.run([sys.executable, TOOL, "--model", LAYER, "--out", out, "--check"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("differing bytes vs the source: 0", r.stdout)


if __name__ == "__main__":
    unittest.main()
