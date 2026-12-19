"""P2-C1 independent storage planner tests (offline, no device access)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_storage_planner as sp  # noqa: E402


class StoragePlannerTests(unittest.TestCase):
    def test_domains_are_distinct_and_nbuf_uses_offsets(self):
        p = sp.StoragePlanner()
        a = p.allocate("dram_a", sp.Domain.DRAM, 0x1000, align=256, fixed_offset=0x1000, bank_id=0)
        b = p.allocate("nbuf_a", sp.Domain.NBUF, 0x1000, align=256, fixed_offset=0x1000)
        c = p.allocate("node2_a", sp.Domain.NODE2_SRAM, 0x1000, align=256, fixed_offset=0x1000)
        self.assertEqual(a.domain, sp.Domain.DRAM)
        self.assertEqual(b.domain, sp.Domain.NBUF)
        self.assertEqual(c.domain, sp.Domain.NODE2_SRAM)
        self.assertEqual(b.offset, 0x1000)
        self.assertEqual(b.global_start, sp.NBUF_BASE_GLOBAL + 0x1000)
        self.assertEqual(a.global_start, sp.DRAM_BANK_BASE + 0x1000)
        self.assertEqual(c.global_start, sp.NODE2_SRAM_BASE_GLOBAL + 0x1000)
        # Same numeric offset in different domains is not an overlap.
        self.assertTrue(p.validate())
        self.assertEqual(p.locate(sp.Domain.NBUF, 0x1000, 0x100).name, "nbuf_a")
        self.assertEqual(p.locate(sp.Domain.DRAM, 0x1000, 0x100, bank_id=0).name, "dram_a")

    def test_nbuf_reserved_banks_9_to_11_are_rejected(self):
        p = sp.StoragePlanner()
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("bad", sp.Domain.NBUF, 0x100, fixed_offset=sp.NBUF_RESERVED_START)
        self.assertEqual(ctx.exception.code, "NBUF_RESERVED_REGION")
        # exact front-end boundary without guard is allowed
        ok = p.allocate("edge", sp.Domain.NBUF, 0x100, fixed_offset=sp.NBUF_USABLE_BYTES - 0x100)
        self.assertEqual(ok.data_end, sp.NBUF_USABLE_BYTES)
        # any guard crossing into bank 9 is rejected
        p2 = sp.StoragePlanner(guard_bytes=64)
        with self.assertRaises(sp.StoragePlanError) as ctx2:
            p2.allocate("edge_guard", sp.Domain.NBUF, 0x100,
                        fixed_offset=sp.NBUF_USABLE_BYTES - 0x100)
        self.assertEqual(ctx2.exception.code, "NBUF_RESERVED_REGION")
        # nbuf_limit cannot be raised into the reserved region
        with self.assertRaises(sp.StoragePlanError) as ctx3:
            sp.StoragePlanner(nbuf_limit=sp.NBUF_USABLE_BYTES + 1)
        self.assertEqual(ctx3.exception.code, "BAD_NBUF_LIMIT")

    def test_nbuf_bump_capacity_does_not_cross_reserved_frontier(self):
        p = sp.StoragePlanner(guard_bytes=0)
        p.allocate("a", sp.Domain.NBUF, 0x30000)
        p.allocate("b", sp.Domain.NBUF, 0x18000)
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("too_much", sp.Domain.NBUF, 1)
        self.assertIn(ctx.exception.code, ("CAPACITY", "NBUF_RESERVED_REGION"))

    def test_alignment_and_overlap_and_guard_checks(self):
        p = sp.StoragePlanner(guard_bytes=0x40)
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("misaligned", sp.Domain.NBUF, 0x100, align=256, fixed_offset=0x101)
        self.assertEqual(ctx.exception.code, "UNALIGNED_OFFSET")
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("bad_align", sp.Domain.NBUF, 0x100, align=192)
        self.assertEqual(ctx.exception.code, "BAD_ALIGN")

        a = p.allocate("a", sp.Domain.NBUF, 0x100, align=0x40, fixed_offset=0x1000)
        self.assertEqual(a.guard_start, 0xFC0)
        self.assertEqual(a.guard_end, 0x1140)
        # Data range disjoint but guard zones collide.
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("b", sp.Domain.NBUF, 0x100, align=0x40, fixed_offset=0x1100)
        self.assertEqual(ctx.exception.code, "OVERLAP")
        # Exact next legal offset after a's post-guard.
        b = p.allocate("b", sp.Domain.NBUF, 0x100, align=0x40, fixed_offset=0x1180)
        self.assertEqual(b.offset, 0x1180)

        # Guard extending before offset 0 is rejected.
        p2 = sp.StoragePlanner(guard_bytes=0x100)
        with self.assertRaises(sp.StoragePlanError):
            p2.allocate("bad_guard", sp.Domain.NBUF, 0x100, fixed_offset=0x0)

    def test_dram_banks_do_not_overlap_and_node2_capacity_checked(self):
        p = sp.StoragePlanner()
        p.allocate("b0", sp.Domain.DRAM, 0x1000, fixed_offset=0x1000, bank_id=0)
        p.allocate("b1", sp.Domain.DRAM, 0x1000, fixed_offset=0x1000, bank_id=1)
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("b0_overlap", sp.Domain.DRAM, 0x100, fixed_offset=0x1000, bank_id=0)
        self.assertEqual(ctx.exception.code, "OVERLAP")
        with self.assertRaises(sp.StoragePlanError) as ctx2:
            p.allocate("too_big", sp.Domain.NODE2_SRAM, sp.NODE2_SRAM_BYTES + 1)
        self.assertIn(ctx2.exception.code, ("CAPACITY", "OUT_OF_RANGE"))

    def test_duplicate_names_rejected_and_summary(self):
        p = sp.StoragePlanner()
        p.allocate("x", sp.Domain.NBUF, 0x100)
        with self.assertRaises(sp.StoragePlanError) as ctx:
            p.allocate("x", sp.Domain.DRAM, 0x100)
        self.assertEqual(ctx.exception.code, "DUPLICATE_NAME")
        s = p.summary()
        self.assertEqual(s["nbuf"]["reserved_bytes"], 96 * 1024)
        self.assertEqual(s["nbuf"]["planner_limit_bytes"], 288 * 1024)
        self.assertEqual(s["node2_sram"]["total_bytes"], 128 * 1024)


if __name__ == "__main__":
    unittest.main()
