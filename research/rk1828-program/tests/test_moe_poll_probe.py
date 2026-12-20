#!/usr/bin/env python3
"""Offline tests for RW polling diagnostics D1/D2/D3 (no device access)."""
from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_poll_probe as PP  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402

B_ACT = ROOT / "results/2026-12-19-moe-ep-B/stages/activation_T8"


class PollProbeTests(unittest.TestCase):
    def setUp(self):
        self.events = PP.load_events(B_ACT / "plan_events.json")

    def test_legacy_compiler_reproduces_archived_descriptor(self):
        img = RD.compile_events_to_l1(
            self.events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
        )
        self.assertEqual(img, (B_ACT / "descriptor.bin").read_bytes())

    def test_production_plan_avoids_branch_at_512b_line_end(self):
        img = ME.compile_plan(self.events, poll_limit=25_000_000)
        self.assertNotEqual(img, (B_ACT / "descriptor.bin").read_bytes())
        meta = struct.unpack_from("<4I", img, 0x60)
        code_len = meta[1]
        ctrl_offsets = []
        for off in range(0x100, 0x100 + code_len, 4):
            word = struct.unpack_from("<I", img, off)[0]
            if (word & 0x7F) in (0x63, 0x67, 0x6F):
                ctrl_offsets.append(off)
        self.assertTrue(ctrl_offsets)
        self.assertEqual([o for o in ctrl_offsets if o % 512 in (0xFC, 0x1FC)], [])
        hdr = RD.parse_l1_descriptor_header(img[:0x60])
        self.assertEqual(hdr["op_count"], 1072)
        self.assertEqual(hdr["poll_limit"], 25_000_000)

    def test_d2_uses_immediate_instead_of_header_load(self):
        img = PP.compile_variant("D2", self.events)
        hdr = RD.parse_l1_descriptor_header(img[:0x60])
        self.assertEqual(hdr["poll_limit"], 25_000_000)
        self.assertEqual(hdr["op_count"], 1072)
        # `lw a4, 0x54(a0)` must be gone; `lui a4,0x17d8` / `addi a4,-0x7c0` present.
        self.assertNotIn(b"\x03\x27\x45\x05", img)
        self.assertIn(struct.pack("<I", 0x017D8737), img)  # lui a4, 0x17d8
        self.assertIn(struct.pack("<I", 0x84070713), img)  # addi a4, a4, -0x7c0

    def test_d3_layer0_poll_order_drops_only_intermediate_post_kick_poll(self):
        ev = PP.layer0_poll_order(self.events)
        self.assertEqual(len(self.events) - len(ev), 1)
        polls = [i for i, e in enumerate(ev) if e["kind"] == "poll"]
        self.assertEqual(polls, [5, 1055, 1057])
        self.assertEqual(ev[1057]["kind"], "poll")
        for i in polls:
            if i + 1 < len(ev):
                prev = ev[i - 1]
                self.assertFalse(
                    prev["kind"] == "w" and prev["addr"] == PP.KICK_ADDR,
                    f"intermediate post-kick poll remains at {i}",
                )
        img = PP.compile_variant("D3", self.events)
        meta = struct.unpack_from("<4I", img, 0x60)
        self.assertEqual(meta[2], 3)  # poll count
        hdr = RD.parse_l1_descriptor_header(img[:0x60])
        self.assertEqual(hdr["op_count"], 1071)
        self.assertEqual(hdr["poll_limit"], 25_000_000)

    def test_d1_records_globals_and_every_poll(self):
        img = PP.compile_variant("D1", self.events, diag_addr=0x300000)
        hdr = RD.parse_l1_descriptor_header(img[:0x60])
        self.assertEqual(hdr["op_count"], 1072)
        meta = struct.unpack_from("<4I", img, 0x60)
        self.assertEqual(meta[2], 4)
        # 4 polls: each poll gets one extra first-sample csrr + its loop csrr.
        self.assertEqual(img.count(struct.pack("<I", 0x7D002373)), 8)
        # global a0/a4 store at diag+0 and diag+4
        self.assertIn(struct.pack("<I", 0x003002B7), img)  # lui t0, 0x300
        img2 = PP.compile_variant("D1", self.events, diag_addr=0x310000)
        self.assertNotEqual(img, img2)

    def test_build_verify_roundtrip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rep = PP.build_all(Path(td))
            self.assertTrue(rep["all_arms_distinct"])
            ver = PP.verify_build(Path(td))
            self.assertTrue(ver["ok"])


if __name__ == "__main__":
    unittest.main()
