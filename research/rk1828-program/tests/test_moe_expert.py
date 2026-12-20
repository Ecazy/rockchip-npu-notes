#!/usr/bin/env python3
"""Offline regression tests for the Stage-B MoE single-expert tool."""
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_moe_expert as ME  # noqa: E402


class DescriptorCompositionTests(unittest.TestCase):
    def test_target_descriptors_match_vendor_reference_words(self):
        r = ME.descriptor_check()
        self.assertTrue(r["ok"], r["diffs"])
        self.assertEqual(r["checked"], 14)

    def test_silu_lut_constants_are_pinned(self):
        ev = ME.silu_lut_events()
        self.assertEqual(len(ev), 1040)
        # 1026 scalar table writes + 2 address writes each at 0x100/0x108 + 2 vectors + 4+4 CP writes
        from collections import Counter
        c = Counter((e["kind"], hex(e["addr"])) for e in ev)
        self.assertEqual(c[("w", "0xfff04104")], 1026)
        self.assertEqual(c[("v", "0xfff04100")], 1)
        self.assertEqual(c[("v", "0xfff04180")], 1)
        self.assertEqual(c[("w", "0xfff01004")], 2)
        values = [e.get("value") for e in ev[:7]]
        self.assertEqual(values, [48, 48, 48, 48, 0x20000, 0xf0000, 65437])
        self.assertEqual([e["value"] for e in ev[-4:]], [62, 62, 62, 62])

    def test_gemm_cna_bucket_rule_cross_geometry(self):
        # C-1781 bucket n=ceil(M_pass*K/16384); w8/w9 carry n.
        for M, K, n in ((8, 2048, 1), (8, 512, 1), (128, 64, 1), (192, 128, 2), (280, 576, 10)):
            w = ME.gemm_cna(M, 512, K)
            self.assertEqual(w[8], 0x18000000 | (512 * n))
            self.assertEqual(w[9], ((0x0101 * n) << 16) & 0xFFFFFFFF)
            self.assertEqual(w[5], ((M - 1) << 16) | (K - 1))

    def test_loader_rdma_rule_matches_s0_and_target(self):
        # S0 loader descriptor from the frozen device-verified plan (M=192,K=128).
        self.assertEqual(ME.load_dpu(192, 128)[4:7], [0xBF0000, 0x3F003F, 0xBF])
        self.assertEqual(ME.load_rdma(192, 128)[4:9], [0xBF0000, 0, 0x3F, 7, 0xFFFFFA08])


class PlanStructureTests(unittest.TestCase):
    def _plan(self, kind):
        sizes = ME.required_buffer_sizes(kind)
        base, off = {}, 0x10000000
        for name, size in sizes.items():
            base[name] = off
            off += ((size + 255) // 256) * 256
        events, outputs = ME.plan_buffers_and_events(kind, base, M=8)
        return sizes, base, events, outputs

    def test_buffer_sizes_match_frozen_inventory(self):
        full = ME.required_buffer_sizes("full")
        self.assertEqual(full["Wg"], 2097152)
        self.assertEqual(full["Wu"], 2097152)
        self.assertEqual(full["Wd"], 2097152)
        self.assertEqual(full["x_row"], 32768)
        self.assertEqual(full["S"], 8192)
        self.assertEqual(full["Z"], 8192)
        self.assertEqual(full["F"], 32768)
        # A inventory fixed buffers 6,315,568 plus our extra row-major loader staging copy.
        self.assertEqual(sum(full.values()), 6406144)

    def test_event_sequence_and_compilation(self):
        expected = {
            "G": (18, 1920), "U": (18, 1920), "activation": (1059, 18624),
            "product": (1071, 19456), "down": (18, 1920), "full": (1081, 20160),
        }
        for kind, (n_events, n_bytes) in expected.items():
            with self.subTest(kind=kind):
                _, _, events, outputs = self._plan(kind)
                self.assertEqual(len(events), n_events)
                img = ME.compile_plan(events)
                self.assertEqual(len(img), n_bytes)
                self.assertEqual(img[:4], b"RV32")
                hdr = ME.RD.parse_l1_descriptor_header(img[:0x60])
                self.assertEqual(hdr["magic_hex"], "0x4c314453")
                self.assertGreaterEqual(hdr["op_count"], n_events)
                kicks = [e["value"] for e in events if e.get("kind") == "w" and e.get("addr") == ME.ADDR_KICK]
                self.assertEqual(kicks, [24, 13] if kind in ("G", "U", "down") else
                                 [24, 29] if kind == "activation" else
                                 [24, 29, 29] if kind == "product" else [24, 29, 29, 13])
                import struct
                code_len = struct.unpack_from("<4I", img, 0x60)[1]
                bad = []
                for off in range(0x100, 0x100 + code_len, 4):
                    word = struct.unpack_from("<I", img, off)[0]
                    if (word & 0x7F) in (0x63, 0x67, 0x6F) and off % 512 in (0xFC, 0x1FC):
                        bad.append(hex(off))
                self.assertEqual(bad, [], f"{kind}: control transfer at 512-byte fetch-line end")

    def test_full_chain_has_no_host_io_or_vendor_slot(self):
        _, base, events, outputs = self._plan("full")
        self.assertEqual(set(outputs), {"S", "Z", "F"})
        # Every pointer written is a concrete local address in the placeholder arena.
        allowed = set(base.values())
        for e in events:
            if e.get("kind") == "w" and e["addr"] in (0xFFF0106C, 0xFFF01070, 0xFFF04030, 0xFFF05050, 0xFFF05054):
                self.assertIn(e["value"], allowed)

    def test_activation_and_full_include_lut_once(self):
        for kind in ("activation", "product", "full"):
            _, _, events, _ = self._plan(kind)
            lut = [e for e in events if e.get("kind") == "w" and e.get("addr") == 0xFFF04104]
            self.assertEqual(len(lut), 1026, kind)

    def test_unpack_compact16_roundtrip(self):
        rng = np.random.default_rng(7)
        for rows, cols in ((8, 512), (8, 2048), (1, 16), (3, 48)):
            a = rng.standard_normal((rows, cols)).astype(np.float16)
            raw = ME.pack_compact16(a)
            b = ME.unpack_compact16(raw, rows, cols)
            self.assertTrue(np.array_equal(a.view("<u2"), b.view("<u2")))


class StageCompareTests(unittest.TestCase):
    def test_valid_rows_only_and_padding_recorded(self):
        rng = np.random.default_rng(3)
        ref = rng.standard_normal((1, 32)).astype(np.float32)
        actual = np.zeros((8, 32), dtype=np.float16)
        actual[0] = ref.astype(np.float16)
        rep = ME._compare_stage(actual, ref, 1, 5e-4, 1e-3, "G", "G")
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["report"]["elements"], 32)
        self.assertEqual(rep["padding_rows"], 7)
        self.assertTrue(rep["padding_all_zero"])

    def test_exceed_is_not_hidden_by_padding(self):
        ref = np.zeros((1, 16), dtype=np.float32)
        actual = np.zeros((8, 16), dtype=np.float16)
        actual[0, 3] = 1.0
        rep = ME._compare_stage(actual, ref, 1, 5e-4, 1e-3, "G", "G")
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["report"]["exceeds_count"], 1)
        self.assertEqual(rep["report"]["first_exceed_index"], [0, 3])

    def test_activation_reference_plan_gating(self):
        self.assertTrue(ME._needs_activation_reference("activation"))
        self.assertTrue(ME._needs_activation_reference("product"))
        self.assertTrue(ME._needs_activation_reference("full"))
        for kind in ("G", "U", "down"):
            self.assertFalse(ME._needs_activation_reference(kind))

    def test_descriptor_completion_requires_status4_and_all_ops(self):
        ok_hdr = {"magic_hex": "0x4c314453", "status": 4, "completed_ops": 1094, "op_count": 1094}
        self.assertTrue(ME._descriptor_completion_ok(ok_hdr))
        timeout_hdr = {"magic_hex": "0x4c314453", "status": 2, "completed_ops": 1071, "op_count": 1072}
        self.assertFalse(ME._descriptor_completion_ok(timeout_hdr))
        short_hdr = {"magic_hex": "0x4c314453", "status": 4, "completed_ops": 1071, "op_count": 1072}
        self.assertFalse(ME._descriptor_completion_ok(short_hdr))
        self.assertFalse(ME._descriptor_completion_ok({}))

    def test_product_loads_G_and_Z_references(self):
        self.assertEqual(ME._required_reference_stages("product"), ["G", "Z"])
        self.assertEqual(ME._required_reference_stages("activation"), ["G"])
        self.assertEqual(ME._required_reference_stages("full"), ["G", "Z", "F"])
        self.assertEqual(ME._required_reference_stages("down"), ["F", "Z"])


if __name__ == "__main__":
    unittest.main()
