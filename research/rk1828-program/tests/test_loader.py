"""Offline checks for the loader skeleton (tools/rk1828_loader.py).

The reference values are the ones read back from the device on 2026-12-11 with
`--dump-exec-params` (specs/load-contract.md section 15).
"""
import os
import struct
import sys
import unittest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
sys.path.insert(0, TOOLS)
import rk1828_loader as L


class Build(unittest.TestCase):
    def test_layout(self):
        blk = L.build_exec_params(const=0xD4C00, internal=[0x7D1000], io=[0xDD2000, 0xE22000], core=0)
        self.assertEqual(len(blk), L.BLOCK)
        u32 = lambda off: struct.unpack_from("<I", blk, off)[0]
        self.assertEqual(u32(0x00), L.MAGIC)
        self.assertEqual(u32(0x04), 0)
        self.assertEqual(u32(0x08), 0xD4C00)
        self.assertEqual(u32(0x10), 0x7D1000)
        self.assertEqual(u32(0x18), 0)          # internal_addr[1] unused here
        self.assertEqual(u32(0x88), 0xDD2000)
        self.assertEqual(u32(0x90), 0xE22000)
        self.assertEqual(u32(0x98), 0)

    def test_zeroable_fields_default_to_zero(self):
        blk = L.build_exec_params(const=1, internal=[1], io=[1])
        for off in (0x0C, 0x50, 0x80, 0x84):
            self.assertEqual(struct.unpack_from("<I", blk, off)[0], 0, hex(off))

    def test_core_selects_the_internal_entry(self):
        blk = L.build_exec_params(internal=[0xAA, 0xBB], core=1)
        self.assertEqual(struct.unpack_from("<I", blk, 0x04)[0], 1)
        self.assertEqual(struct.unpack_from("<I", blk, 0x18)[0], 0xBB)


class DeviceReference(unittest.TestCase):
    """What the runtime actually wrote on device (specs/load-contract.md 15.2)."""

    DEVICE = {0x00: 0x45584D44, 0x04: 0, 0x08: 0xD4C00, 0x0C: 4, 0x10: 0x7D1000,
              0x14: 4, 0x50: 1, 0x80: 1, 0x84: 1, 0x88: 0xDD2000, 0x8C: 4,
              0x90: 0xE22000, 0x94: 4, 0x98: 0}

    REQUIRED = (0x00, 0x04, 0x08, 0x10, 0x88, 0x90)
    MAY_BE_ZERO = (0x0C, 0x14, 0x50, 0x80, 0x84, 0x8C, 0x94)

    def test_loader_reproduces_every_required_field(self):
        blk = L.build_exec_params(const=self.DEVICE[0x08], internal=[self.DEVICE[0x10]],
                                  io=[self.DEVICE[0x88], self.DEVICE[0x90]])
        for off in self.REQUIRED:
            self.assertEqual(struct.unpack_from("<I", blk, off)[0], self.DEVICE[off], hex(off))

    def test_every_field_the_loader_zeroes_is_one_we_measured_as_zeroable(self):
        blk = L.build_exec_params(const=self.DEVICE[0x08], internal=[self.DEVICE[0x10]],
                                  io=[self.DEVICE[0x88], self.DEVICE[0x90]])
        for off, want in self.DEVICE.items():
            got = struct.unpack_from("<I", blk, off)[0]
            if got == want:
                continue
            self.assertIn(off, self.MAY_BE_ZERO,
                          "field 0x%x differs from the device and was not cleared in the probe" % off)


class Patch(unittest.TestCase):
    def _image(self):
        blk = bytearray(0x100)
        blk[0:4] = b"NNRV"
        struct.pack_into("<I", blk, 0x08, 0xA100)
        struct.pack_into("<I", blk, 0x18, 0x60)
        return bytes(blk) + bytes(0x200)

    def test_patch_and_read_back(self):
        img = self._image()
        blk = L.build_exec_params(const=0x1234, internal=[0x5678], io=[0x9ABC, 0xDEF0])
        patched = L.patch_image(img, blk)
        pos, off = L.exec_params_offset(patched)
        got = L.read_exec_params(patched[pos + off:pos + off + L.BLOCK])
        self.assertEqual(got["magic"], L.MAGIC)
        self.assertEqual(got["const"], 0x1234)
        self.assertEqual(got["internal"][0], 0x5678)
        self.assertEqual(got["io"][:2], [0x9ABC, 0xDEF0])

    def test_missing_magic_is_rejected(self):
        with self.assertRaises(SystemExit):
            L.exec_params_offset(b"\0" * 0x100)


if __name__ == "__main__":
    unittest.main()
