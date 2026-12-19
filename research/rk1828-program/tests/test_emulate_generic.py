#!/usr/bin/env python3
"""Offline regressions for the container-generalised emulator (`rk1828_emulate.py`).

Three things are pinned here:
  * geometry comes from the container (boot_params: entry at +0x08, exec_params at +0x18)
    instead of the frozen 2026-11-24 mobilenet_v2 constants;
  * the frozen constants are still what a default invocation of that image reproduces, so
    the archived traces stay valid -- `--geometry legacy` and the derived path must agree
    item for item;
  * an undecodable word is reported and stops the run: it is never stepped over, and the
    record always carries the count.
"""

import json
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_emulate as emu  # noqa: E402

# V1.2.0 image whose boot header is not at the frozen 0x9e0/0xa200 position pair.
E43 = os.path.join(ROOT, "results", "2026-11-24-minconv", "e43-blind20x14",
                   "target", "model.rknn")
# The image the frozen constants were derived from; its archived trace is the anchor.
MNV2 = os.path.normpath(os.path.join(ROOT, "..", "rk182x-re", "refs", "models",
                                     "mobilenet_v2_v120.rknn"))
MNV2_ARCHIVE = os.path.join(ROOT, "results", "2026-11-24-replay", "trace.json")

# The slot table `main()` used to hardcode for the mobilenet_v2 image.
LEGACY_SLOTS = {0x0A64: 0x00000000, 0x0A68: 0x02220000, 0x0A70: 0x06660000,
                0x0A78: 0x06660000, 0x0AB0: 0x03330000, 0x0AE8: 0x04440000,
                0x0AF0: 0x05550000}


def key(ev):
    return (ev["kind"], ev.get("addr"), ev.get("value"), ev.get("words"))


class LegacyFrozenConstantsTest(unittest.TestCase):
    def test_frozen_geometry_expands_to_the_old_slot_table(self):
        geo = emu.legacy_geometry()
        self.assertEqual(geo["entry"], 0xABE0)
        self.assertEqual(tuple(geo["code"]), (0xABE0, 0xFABC))
        self.assertEqual(geo["slots"], LEGACY_SLOTS)


@unittest.skipUnless(os.path.exists(E43), "archived e43 model absent")
class ContainerGeometryTest(unittest.TestCase):
    def setUp(self):
        with open(E43, "rb") as f:
            self.blob = f.read()

    def test_entry_command_span_and_exec_params_come_from_the_container(self):
        geo = emu.container_geometry(self.blob)
        net = geo["network_offset"]
        self.assertEqual(geo["source"], "container")
        # boot_params sits at network_offset; entry/exec_params are relative to it
        self.assertEqual(net, 2544)
        self.assertEqual(geo["header_offset"], net)
        self.assertEqual(struct.unpack_from("<I", self.blob, net + 0x08)[0], 0xA100)
        self.assertEqual(geo["entry"], net + 0xA100)          # 0xaaf0, not 0xabe0
        self.assertEqual(geo["entry"], 0xAAF0)
        self.assertEqual(geo["code"][0], geo["entry"])
        # command span = [network_offset + entry, network_offset + command_size)
        self.assertEqual(geo["code"][1], net + geo["command_size"])
        self.assertEqual(geo["code"][1], len(self.blob))
        # exec_params = network_offset + boot_params[0x18]
        self.assertEqual(struct.unpack_from("<I", self.blob, net + 0x18)[0], 0x60)
        self.assertEqual(geo["exec_params"], net + 0x60)
        self.assertEqual(sorted(geo["slots"]),
                         sorted(geo["exec_params"] + off
                                for off, _ in emu.EXEC_PARAMS_SENTINELS))

    def test_derived_geometry_reaches_a_real_execution(self):
        rec = emu.build_trace(E43, budget=200_000)
        self.assertEqual(rec["geometry"]["source"], "container")
        self.assertEqual(rec["entry"], "0xaaf0")
        self.assertGreater(rec["insns"], 100)
        self.assertIn("undecodable", rec)          # reported, not silently swallowed
        self.assertGreater(rec["undecodable"], 0)  # the tail of the span is data
        self.assertTrue(any(t["kind"] == "w" and t["addr"] >= emu.MMIO_LO
                            for t in rec["trace"]), "no MMIO write recorded at all")

    def test_unparsable_container_falls_back_to_the_frozen_numbers(self):
        geo = emu.resolve_geometry(b"not a container", "auto")
        self.assertEqual(geo["source"], "legacy")
        self.assertIn("fell back", geo["reason"])
        self.assertEqual(geo["entry"], 0xABE0)


@unittest.skipUnless(os.path.exists(MNV2), "mobilenet_v2 reference model absent")
class BackwardCompatibilityTest(unittest.TestCase):
    def test_default_invocation_still_reproduces_the_frozen_geometry(self):
        auto = emu.build_trace(MNV2)
        legacy = emu.build_trace(MNV2, geometry="legacy")
        # the derivation lands on exactly the hardcoded entry/slots for this image
        self.assertEqual(auto["geometry"]["source"], "container")
        self.assertEqual(auto["entry"], legacy["entry"])
        self.assertEqual(auto["geometry"]["exec_params"],
                         legacy["geometry"]["exec_params"])
        self.assertEqual([key(t) for t in auto["trace"]],
                         [key(t) for t in legacy["trace"]])
        self.assertEqual(auto["status"], "ok(top_return)")
        self.assertEqual((auto["steps"], auto["polls"]), (4524, 80))

    @unittest.skipUnless(os.path.exists(MNV2_ARCHIVE), "archived anchor trace absent")
    def test_default_invocation_matches_the_archived_trace(self):
        rec = emu.build_trace(MNV2)
        with open(MNV2_ARCHIVE) as f:
            arch = json.load(f)
        self.assertEqual([key(t) for t in rec["trace"]],
                         [key(t) for t in arch["trace"]])
        for field in ("entry", "steps", "polls", "writes", "stopped_at", "status"):
            self.assertEqual(rec[field], arch[field], field)

    def test_explicit_slots_override_the_derived_table(self):
        rec = emu.build_trace(MNV2, slots={0xA54: 0x12345678})
        self.assertTrue(rec["geometry"]["exec_params_overridden"])
        self.assertEqual(rec["assumptions"]["exec_params_sentinels"],
                         {"0xa54": "0x12345678"})


class UndecodableInstructionTest(unittest.TestCase):
    """A word the decoder cannot turn into an instruction must stop the run."""

    WORDS = (0xFFF022B7,   # lui   t0, 0xfff02
             0x40028293,   # addi  t0, t0, 0x400
             0x0002A023,   # sw    zero, 0(t0)
             0xFFFFFFFF)   # not an RV32 instruction

    def _image(self):
        blob = bytearray(0x1000) + b"".join(struct.pack("<I", w) for w in self.WORDS)
        fd, path = tempfile.mkstemp(suffix=".bin")
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        self.addCleanup(os.unlink, path)
        return path

    def test_unknown_word_is_reported_and_not_stepped_over(self):
        rec = emu.build_trace(self._image(), geometry="explicit", entry=0x1000,
                              code_start=0x1000, code_end=0x1010, slots={})
        self.assertGreaterEqual(rec["undecodable"], 1)
        self.assertNotIn(rec["status"], emu.OK_STATUSES)
        self.assertIn("undecodable", rec["status"])
        self.assertEqual(rec["stopped_at"], "0x100c")
        # the write before the bad word is still recorded: it stopped *there*, in order
        self.assertEqual([key(t) for t in rec["trace"]],
                         [("w", 0xFFF02400, 0, None)])

    def test_emu_refuses_a_decoded_unknown_entry(self):
        e = emu.Emu(bytes(16), 0x1000, 10, {0x1000: {"pc": 0x1000,
                                                    "mnemonic": "<unknown>",
                                                    "ops": "", "unknown": True}})
        self.assertFalse(e.step())
        self.assertEqual(e.status, "undecodable")
        self.assertEqual(e.bad_pc, 0x1000)


if __name__ == "__main__":
    unittest.main()
