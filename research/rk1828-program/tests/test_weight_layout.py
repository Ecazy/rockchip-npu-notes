#!/usr/bin/env python3
"""Tests for rk1828_weight_layout.py (symbolic pointer propagation + weight-size fit).

The point of these tests is the *refusal* behaviour: this tool must never invent an
address.  An earlier generation of tools in this directory (`rk1828_tasktable.py`)
cleared registers at every control transfer and then mis-attributed stores; a later
one treated `w3`'s high half as zero and manufactured a fake field difference.  Both
are regression-tested here at the level of the primitive that failed.

Run: python3 -m unittest discover -s research/rk1828-program/tests -p 'test_*.py'
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import rk1828_weight_layout as wl  # noqa: E402


def I(pc, mnemonic, ops="", unknown=False):
    return {"pc": pc, "mnemonic": mnemonic, "ops": ops, "unknown": unknown}


def run(insns, entry=None):
    """Transfer `insns` linearly and return (state, events)."""
    st, evs = {}, []
    for ins in insns:
        st, ex = wl.transfer(ins, st)
        if "store" in ex:
            evs.append(ex["store"])
    return st, evs


class SymbolicTests(unittest.TestCase):
    def test_lui_addi_is_absolute(self):
        st, _ = run([I(0x100, "lui", "a0, 1048321"),      # 0xfff01000 (CNA block)
                     I(0x104, "addi", "a0, a0, 112")])    # CNA+0x70
        self.assertEqual(st["a0"], wl.SV(0xFFF01070))

    def test_lw_of_exec_params_slot_keeps_field_identity(self):
        st, _ = run([I(0x100, "lui", "a6, 461"),          # 0x1cd000 -> arbitrary
                     I(0x104, "lw", "a3, 116(a6)")])      # *(image slot)
        self.assertEqual(st["a3"].mem, 0x1CD000 + 116)
        self.assertEqual(st["a3"].off, 0)

    def test_slot_plus_constant_survives_add(self):
        st, _ = run([I(0x100, "lui", "a7, 0"),
                     I(0x104, "lw", "t0, 116(a7)"),
                     I(0x108, "lui", "t1, 429"),
                     I(0x10c, "addi", "t1, t1, -1024"),    # 0x1acc00
                     I(0x110, "add", "t0, t0, t1")])
        self.assertEqual(st["t0"].mem, 0x74)
        self.assertEqual(st["t0"].off, 0x1ACC00)

    def test_two_slot_values_are_not_added(self):
        # Both operands are memory-derived: the sum is NOT a tracked pointer.
        st, _ = run([I(0x100, "lui", "a7, 0"),
                     I(0x104, "lw", "t0, 116(a7)"),
                     I(0x108, "lw", "t1, 116(a7)"),
                     I(0x10c, "add", "t0, t0, t1")])
        self.assertNotIn("t0", st)

    def test_mask_keeps_field_identity_but_and_of_ptr_and_ptr_does_not(self):
        st, _ = run([I(0x100, "lui", "a0, 0"),
                     I(0x104, "lw", "a4, 8(a0)"),          # *(exec_params+8) = const_addr
                     I(0x108, "lui", "a1, 262144"),
                     I(0x10c, "addi", "a1, a1, -1"),       # 0x3fffffff
                     I(0x110, "and", "a4, a4, a1")])
        self.assertEqual(st["a4"].mem, 8)
        self.assertEqual(st["a4"].off, 0)

    def test_store_with_unproven_base_is_unresolved(self):
        _, evs = run([I(0x100, "sw", "a1, 32(a0)")])
        self.assertEqual(len(evs), 1)
        self.assertIsNone(evs[0]["dst_addr"])

    def test_store_into_mmio_is_resolved_to_a_block_offset(self):
        _, evs = run([I(0x100, "lui", "t1, 1048321"),
                      I(0x104, "sw", "t0, 120(t1)")])
        self.assertEqual(evs[0]["dst_addr"], 0xFFF01078)
        # block naming must match rk1828_command_scan's convention
        import rk1828_command_scan as base
        self.assertEqual(base.block_name(evs[0]["dst_addr"]), "CNA+0x78")

    def test_load_result_is_a_slot_symbol_not_a_constant(self):
        # A loaded word is *never* treated as a known value: it becomes `*addr + off`,
        # so it can be named (which slot it came from) but not folded into a constant.
        st, _ = run([I(0x100, "lw", "a0, 4(zero)"),
                     I(0x104, "addi", "a0, a0, 16")])
        self.assertEqual(st["a0"].mem, 0x4)
        self.assertEqual(st["a0"].off, 16)
        _, evs = run([I(0x100, "lw", "a0, 4(zero)"),
                      I(0x104, "lui", "t0, 1048321"),
                      I(0x108, "sw", "a0, 120(t0)")])
        self.assertEqual(evs[0]["val"].mem, 0x4)   # provenance kept, value not invented


class FitTests(unittest.TestCase):
    """The fit must reject a 3x3 claim on a pointwise layer instead of rounding it in."""

    def rows(self, oc, ic, base, end=None, w3hi=0, dw=False):
        ptrs = {"CNA+0x70": {"slot": "0x2cfe4", "off": base}}
        if end is not None:
            ptrs["CNA+0x78"] = {"slot": "0x2cfe4", "off": end}
        geo = {"w3_lo_v": oc, "w5_lo_v": ic, "w3_hi_v": w3hi, "depthwise_bit18": dw}
        return {"index": 0, "pcs": [], "geometry": geo, "weight_pointers": ptrs, "groups": []}

    def test_pointwise_layer_reports_k1(self):
        f = wl.fit([self.rows(192, 32, 0xF000, 0xF000 + 32 * 192)], "0x2cfe4")
        L = f["layers"][0]
        self.assertEqual(L["W"], 6144)
        self.assertEqual(L["k_from_W"], 1)
        self.assertEqual(L["k2_ratio"], 1.0)

    def test_conv1_needs_padded_ic_and_reports_k3(self):
        # ic=3 is padded to 32 by the packer; the layout then shows exactly 9 units.
        f = wl.fit([self.rows(32, 3, 0, 9 * 32 * 32, w3hi=0x202)], "0x2cfe4")
        L = f["layers"][0]
        self.assertEqual(L["W"], 9216)
        self.assertEqual(L["ic_pad32"], 32)
        self.assertEqual(L["k_from_W"], 3)

    def test_size_that_is_not_one_of_the_k_candidates_is_not_rounded_in(self):
        # W = 4 x (ic*oc) matches no kernel; the tool must not claim k=2.
        f = wl.fit([self.rows(64, 64, 0, 4 * 64 * 64)], "0x2cfe4")
        self.assertIsNone(f["layers"][0]["k_from_W"])

    def test_real_plus_256_anomalies_stay_unknown(self):
        # The two layers that the vendor packer made 256 B larger than
        # round_up(ic,32)*oc (site data: 96->24 at 0x5a00, 144->24 at 0x9600).
        rows = [self.rows(24, 96, 0x5A00, 0x5A00 + 96 * 24 + 0x100),
                self.rows(24, 144, 0x9600, 0x9600 + 160 * 24 + 0x100)]
        f = wl.fit(rows, "0x2cfe4")
        for L in f["layers"]:
            self.assertIsNone(L["k_from_W"])          # must NOT be rounded into k=1
            self.assertEqual(L["closest_k_candidate"]["k"], 1)   # heuristic only
            self.assertEqual(L["closest_k_candidate"]["delta"], 0x100)

    def test_near_9x_is_not_reported_as_k3(self):
        # 8.2 x ic*oc is "close to 9" but exact equality is the only criterion.
        f = wl.fit([self.rows(128, 128, 0, int(8.2 * 128 * 128))], "0x2cfe4")
        self.assertIsNone(f["layers"][0]["k_from_W"])

    def test_span_is_not_a_weight_size(self):
        # base-to-base distance keeps the +0x200 pointer region; it must not be
        # interpreted as the weight array size.
        rows = [self.rows(32, 16, 0x3200, 0x3200 + 0x200),
                self.rows(96, 16, 0x3800, 0x3800 + 0xC00)]
        f = wl.fit(rows, "0x2cfe4")
        self.assertEqual(f["layers"][0]["W"], 0x200)
        self.assertEqual(f["layers"][0]["span_to_next"], 0x600)
        self.assertEqual(f["accounting"]["with_W"], 2)
        self.assertEqual(f["accounting"]["sum_known_W"], 0x200 + 0xC00)

    def test_accounting_counts_unknown_sizes(self):
        f = wl.fit([self.rows(2, 64, 0x4A00, None, w3hi=0x0202, dw=True)], "0x2cfe4")
        acc = f["accounting"]
        self.assertEqual((acc["allocations"], acc["with_W"], acc["without_W"]), (1, 0, 1))

    def test_depthwise_layer_without_end_pointer_reports_no_size(self):
        f = wl.fit([self.rows(2, 64, 0x4A00, None, w3hi=0x0202, dw=True),
                    self.rows(192, 32, 0x4E80, 0x4E80 + 32 * 192)], "0x2cfe4")
        dw, nxt = f["layers"][0], f["layers"][1]
        self.assertIsNone(dw["W"])
        self.assertEqual(dw["span_to_next"], 0x480)
        self.assertEqual(nxt["k_from_W"], 1)

    def test_only_pointers_through_the_weight_slot_are_used(self):
        rows = [self.rows(64, 384, 0x1000, 0x1000 + 64 * 384)]
        rows[0]["weight_pointers"]["CNA+0x70"]["slot"] = "0x2cfe0"   # internal, not weights
        self.assertEqual(wl.fit(rows, "0x2cfe4")["layers"], [])


class GeometryTests(unittest.TestCase):
    def test_pool_geometry_does_not_pin_the_kernel(self):
        # Regression for a retracted claim: 7x7 -> 1x1 at stride 7 is satisfied by
        # k=1..7, so this geometry cannot be quoted as evidence for k=7.
        self.assertEqual(wl.kernel_candidates(7, 1, 7), [1, 2, 3, 4, 5, 6, 7])

    def test_first_layer_forces_pad1_once_kernel3_is_known(self):
        # k=3 comes from the weight byte count (9216 = 9*32*32); with 224->112 at
        # stride 2 the only consistent padding is 1, which is what refutes `pad-1`.
        self.assertEqual(wl.pad_given_kernel(224, 112, 2, 3), [1])
        self.assertNotIn(3, wl.kernel_candidates(224, 112, 2, 0))

    def test_decode_cna_reports_kernel_halfword_and_stride_separately(self):
        words = [0x00040000, 0x01010402, 0x0000FFFF, 0x02020001,
                 0x006F0063, 0x006F001F, 0x00002B4F, 0]
        geo = wl.decode_cna(words)
        self.assertEqual(geo["w3_lo_v"], 2)          # oc-1 = 1 -> oc = 2
        self.assertEqual(geo["w3_hi_v"], 0x0202)     # kernel-1 pair (see spec §14)
        self.assertEqual(geo["w5_lo_v"], 32)
        self.assertEqual(geo["stride"], 2)
        self.assertTrue(geo["depthwise_bit18"])

    def test_round_up(self):
        self.assertEqual(wl.round_up(3, 32), 32)
        self.assertEqual(wl.round_up(144, 32), 160)
        self.assertEqual(wl.round_up(96, 32), 96)


if __name__ == "__main__":
    unittest.main()
