"""Offline P2-B contract checks for RK1828 NBUF/DDMA port and acceptance design.

These tests are pure static-analysis guards: they encode the extracted DDMA
field layout, NBUF geometry, and acceptance matrix constraints documented in
specs/raw-direct-firmware-abi.md. They do not touch hardware or firmware.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "specs" / "raw-direct-firmware-abi.md"

# RKNPU_DDMA_AXI_SEL / ADDR_SEL layout from librknnc.so embedded rknrv_reg_axi.h.
AXI_FIELDS = {
    "RD_KDMA0": (0, 2),
    "RD_KDMA1": (2, 2),
    "RD_FDMA": (4, 2),
    "RD_PDMA": (6, 2),
    "RD_DPU": (8, 2),
    "RD_INST": (10, 2),
    "RD_LSU": (12, 2),
    "WR_DPU": (14, 2),
    "WR_LSU": (16, 2),
}
ADDR_FIELDS = {
    "KDMA": (0, 3),
    "FDMA": (4, 3),
    "PDMA": (8, 3),
    "DPURD": (12, 3),
    "LSURD": (16, 3),
    "DPUWR": (24, 3),
    "LSUWR": (28, 3),
}
DPU_RDMA_SCALAR_READ_REGS = (0x50, 0x54, 0x58, 0x5C)


def decode_fields(value, fields):
    return {
        name: (value >> shift) & ((1 << width) - 1)
        for name, (shift, width) in fields.items()
    }


class P2BNbufContractTests(unittest.TestCase):
    def test_ddma_config_constants_decode(self):
        self.assertEqual(
            decode_fields(0x2AAA4, AXI_FIELDS),
            {
                "RD_KDMA0": 0,
                "RD_KDMA1": 1,
                "RD_FDMA": 2,
                "RD_PDMA": 2,
                "RD_DPU": 2,
                "RD_INST": 2,
                "RD_LSU": 2,
                "WR_DPU": 2,
                "WR_LSU": 2,
            },
        )
        self.assertEqual(decode_fields(0x2EAA4, AXI_FIELDS)["WR_DPU"], 3)
        self.assertEqual(decode_fields(0x2EAA4, AXI_FIELDS)["RD_DPU"], 2)
        dtcm = decode_fields(0x3BAA4, AXI_FIELDS)
        self.assertEqual(dtcm["RD_LSU"], 3)
        self.assertEqual(dtcm["WR_LSU"], 3)
        self.assertEqual(decode_fields(0x70070000, ADDR_FIELDS)["LSURD"], 7)
        self.assertEqual(decode_fields(0x70070000, ADDR_FIELDS)["LSUWR"], 7)
        self.assertEqual(decode_fields(0x07000000, ADDR_FIELDS)["DPUWR"], 7)
        self.assertEqual(decode_fields(0x70071000, ADDR_FIELDS)["DPURD"], 1)
        self.assertEqual(decode_fields(0x70071000, ADDR_FIELDS)["LSURD"], 7)
        self.assertEqual(decode_fields(0x40040000, ADDR_FIELDS)["LSURD"], 4)

    def test_dpu_rdma_reads_share_one_selector(self):
        # The P1 header has exactly one RD_DPU AXI path field and one DPURD
        # base selector; there is no second DPU read path field.
        self.assertEqual(
            [name for name in AXI_FIELDS if name.startswith("RD_DPU")], ["RD_DPU"]
        )
        self.assertEqual(
            [name for name in ADDR_FIELDS if "DPU" in name and "RD" in name],
            ["DPURD"],
        )
        self.assertEqual(len(DPU_RDMA_SCALAR_READ_REGS), 4)
        # All four scalar DPU_RDMA read registers are on that one port.
        self.assertEqual(set(DPU_RDMA_SCALAR_READ_REGS), {0x50, 0x54, 0x58, 0x5C})

    def test_nbuf_geometry_and_reserved_banks(self):
        nbuf_size = 384 * 1024
        bank_size = 32 * 1024
        self.assertEqual(nbuf_size, 0x60000)
        self.assertEqual(nbuf_size // bank_size, 12)
        dtcm_offset = 0x48000
        self.assertEqual(dtcm_offset, 9 * bank_size)
        front_end = dtcm_offset
        reserved_size = nbuf_size - dtcm_offset
        self.assertEqual(front_end, 9 * bank_size)
        self.assertEqual(front_end, 288 * 1024)
        self.assertEqual(reserved_size, 3 * bank_size)
        self.assertEqual(reserved_size, 96 * 1024)
        nbuf_base = 0x08040000 << 8
        self.assertEqual(nbuf_base, 0x804000000)
        self.assertEqual(0x08040480 << 8, 0x804048000)
        self.assertEqual(nbuf_base + dtcm_offset, 0x804048000)
        # nbuf_malloc returns a different pointer form; keep the alias unresolved.
        self.assertNotEqual(0x80400000, 0)
        self.assertNotEqual(0x80400000, nbuf_base)

    def test_cna_selectors_independent_but_kdma_shares_base(self):
        for field in ("RD_KDMA0", "RD_KDMA1", "RD_FDMA", "RD_PDMA"):
            self.assertIn(field, AXI_FIELDS)
        for field in ("KDMA", "FDMA", "PDMA"):
            self.assertIn(field, ADDR_FIELDS)
        self.assertEqual(
            [name for name in ADDR_FIELDS if name.startswith("KDMA")], ["KDMA"]
        )
        # Different fields in the same register must not alias bit ranges.
        for fields in (AXI_FIELDS, ADDR_FIELDS):
            spans = [(shift, shift + width) for shift, width in fields.values()]
            for i, (a0, a1) in enumerate(spans):
                for b0, b1 in spans[i + 1:]:
                    self.assertTrue(a1 <= b0 or b1 <= a0, (a0, a1, b0, b1))

    def test_p2b_acceptance_matrix_is_documented(self):
        text = SPEC.read_text(encoding="utf-8")
        self.assertIn("### 3.4 P2-B", text)
        for n in range(7):
            self.assertRegex(text, rf"\|\s*\*\*N{n}\*\*\s*\|")
        for term in ("N4", "CNA-MIX", "ROPE-ADD-MIX", "已证实的 LSU/`WR_DPU`"):
            self.assertIn(term, text)


if __name__ == "__main__":
    unittest.main()
