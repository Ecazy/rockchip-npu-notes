"""N-chunk delivery rebuild (goal step 1, C-510)."""
import copy
import sys
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "tools"))
import rk1828_identity_delivery as ident  # noqa: E402

OUT, RD, LEN, ROWS, RDLEN, KICK = (0xFFF04030, 0xFFF05054, 0xFFF04024, 0xFFF04038,
                                  0xFFF05038, 0xFFF00808)


def compute_inst(producer, per_row=0x600, rows=0x118):
    return [{"kind": "w", "addr": LEN, "value": (per_row - 1) | ((per_row - 1) << 16)},
            {"kind": "w", "addr": ROWS, "value": rows},
            {"kind": "w", "addr": 0xFFF0403C, "value": 0},
            {"kind": "w", "addr": OUT, "value": 0,
             "src": {"slot": "internal_addr", "addend": producer}},
            {"kind": "w", "addr": KICK, "value": 1}]


def copy_inst(out_off, rd_off, elems):
    return [{"kind": "w", "addr": LEN, "value": (elems - 1) | ((elems - 1) << 16)},
            {"kind": "w", "addr": ROWS, "value": 1},
            {"kind": "w", "addr": RDLEN, "value": elems - 1},
            {"kind": "w", "addr": OUT, "value": 0, "src": {"slot": "io_addr2", "addend": out_off}},
            {"kind": "w", "addr": RD, "value": 0,
             "src": {"slot": "internal_addr", "addend": rd_off}},
            {"kind": "w", "addr": KICK, "value": 1}]


def plan(producer=0x1000, copy_elems=65536, out_off=0):
    trace = (compute_inst(producer) + copy_inst(out_off, producer, copy_elems)
             + [{"kind": "w", "addr": KICK, "value": 1}])
    return {"fuse": {"n_nodes": 1}, "trace": trace}


class RebuildCopies(unittest.TestCase):
    def test_full_coverage_and_offsets(self):
        trace, rep = ident.rebuild_copies(plan()["trace"], 430080, 65536, nodes=1)
        self.assertEqual(rep["chunks"], [65536] * 6 + [36864])
        self.assertEqual(sum(rep["chunks"]), 430080)
        self.assertEqual(rep["out_bytes"], 860160)
        self.assertEqual(rep["write_offsets"][:3], [0, 131072, 262144])
        producer = rep["producer_addend"]
        self.assertEqual(rep["read_ranges"][0][0], producer)
        for k in range(1, len(rep["read_ranges"])):
            self.assertEqual(rep["read_ranges"][k][0], rep["read_ranges"][k - 1][1],
                             "chunk %d does not start where chunk %d ended" % (k, k - 1))
        self.assertEqual(rep["read_ranges"][-1][1], producer + 860160)

    def test_instances_are_compute_plus_copies(self):
        # the plan's tail belonged to the epilogue being replaced, so it is dropped (C-517)
        trace, rep = ident.rebuild_copies(plan()["trace"], 200000, 65536, nodes=1)
        self.assertEqual(rep["copies"], 4)
        self.assertEqual(rep["instances_after"], 1 + 4)
        self.assertEqual(len(ident.instances(trace)), rep["instances_after"])

    def test_out_slot_follows_the_template(self):
        p = plan()
        for e in p["trace"]:
            if e.get("addr") == OUT and (e.get("src") or {}).get("slot", "").startswith("io_addr"):
                e["src"]["slot"] = "io_addr1"       # a one-input container delivers through io1
        _trace, rep = ident.rebuild_copies(p["trace"], 200000, 65536, nodes=1)
        self.assertEqual(rep["out_slot"], "io_addr1")

    def test_no_template_length_is_refused(self):
        p = plan()
        for e in p["trace"]:
            if e.get("addr") in (LEN, RDLEN):
                e["addr"] = 0xFFF0FFFF          # hide every length word
        with self.assertRaises(SystemExit):
            ident.rebuild_copies(p["trace"], 430080, 65536, nodes=1)

    def test_missing_node_count_is_refused(self):
        with self.assertRaises(SystemExit):
            ident.rebuild_copies(plan()["trace"], 430080, 65536)


if __name__ == "__main__":
    unittest.main()
