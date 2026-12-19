#!/usr/bin/env python3
"""Offline regression for rk1828_plan_elementwise.py and the emitter's replay-only tail.

Fixture: a conv plan of the shape the vendor generates at 20x14/C16 (388 words: a 13-word
header, the 36-word CNA/CORE front-end, two extra CNA words, n x 67-word instance blocks and a
2-word tail) whose instance-0 descriptor carries the *conv* values the rule table is fitted
against.  No results/ asset and no /tmp trace is needed for those cases.

Covered
-------
* the ordered comparison keeps repeated writes to one address (the "0 differences" trap) and
  resolves src{slot, addend} words only when a slot table is supplied;
* the structural step reproduces the vendor's elementwise length (348 unary / 351 binary) and
  writes the operand group in the vendor's order;
* mul and add are distinguished (DPU+0x050/0x054, DPU_RDMA+0x024/0x02c, operand-B base);
* the per-instance buffer chain follows the fitted (slot, addend) formulas, chains R = F(i-1)
  and truncates to [first, last] for a 3-instance layout;
* the low-window word 0x70 is NOT a plan field: the 0x3 vs 0x0 difference is the emulator's
  model of device register 0x04, not the vendor program;
* below 16 channels the chain is unfitted: reported, kept, and refused under --strict;
* op=relu on an already-elementwise plan is the identity, byte for byte;
* the emitter's --no-mailbox-tail: the default path stays byte-identical (pinned), a trace that
  does contain the completion pair fails the self-check with the flag, and an elementwise plan
  builds with self_check=pass.

What this does NOT show
-----------------------
Everything here is offline.  A passing self-check proves the emitted program reproduces the
trace's device-write order inside the emulator's device model; it does not prove that hardware
executed or that the numbers are right.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)

import rk1828_cfg_retarget as cr            # noqa: E402
import rk1828_plan_elementwise as ew       # noqa: E402

SLOTS = ("internal_addr=0x06660000,io_addr0=0x04440000,io_addr1=0x05550000,"
         "const_addr=0x02220000")      # rk1828_emulate.EXEC_PARAMS_SENTINELS
I_BASE, IO1_BASE = 0x04440000, 0x03330000      # plan-space slots of the conv template

# instance-0 (conv) descriptor values the rule table's source side expects
DPU0 = {0: 0x40802290, 4: 0x0013000d, 5: 0x000f000f, 6: 0x0013000d, 10: 0x118, 12: 1,
        16: 0x0090020c, 17: 0x1f, 18: 0x10, 21: 1, 24: 0, 26: 0, 28: 0xf0500, 29: 0xffffffff}
DPU_OTHER = {0: 0x40802211, 4: 0x0013000d, 5: 0x000f000f, 6: 0x0013000d, 10: 0x110,
             16: 0x0090001f, 17: 0x1f, 18: 0, 21: 1, 24: 0, 26: 0, 28: 0xf0500, 29: 0}
RDMA0 = {0: 0x0022000e, 1: 0x121, 2: 1, 3: 0x800, 4: 0x0013000d, 6: 0x0000000f}
RDMA_OTHER = {0: 0x00220005, 1: 0x800, 2: 1, 3: 0x800, 4: 0x0013000d, 6: 0x0000000f}
# the conv plan's own chain addends (S = 32*16*18 = 9216): [S, 3S+512, S, 2S+512]
CHAIN_5 = [9216, 28160, 9216, 18944]
CHAIN_3 = [9216, 20992]


def _burst(addr: int, n: int, words: dict) -> dict:
    return {"kind": "v", "addr": addr, "words": [words.get(i, 0) for i in range(n)]}


def _w(name: str, value: int, src: dict | None = None) -> dict:
    e = {"kind": "w", "addr": cr.addr_of(name), "value": value}
    if src is not None:
        e["src"] = src
    return e


def conv_plan(n_inst: int = 5, channels: int = 16) -> dict:
    """A 20x14 conv plan with n_inst instance blocks (388 words at n_inst=5)."""
    chain = CHAIN_5 if n_inst == 5 else CHAIN_3
    t = [_w("DDMA+0x004", 0x3baa4), _w("DDMA+0x008", 0x30030000), _w("DDMA+0x04c", 0x801c000),
         _w("abs0x70", 0x3), _w("DDMA+0x004", 0x2aaa4), _w("DDMA+0x008", 0),
         _w("CNA+0x010", 0x7007), _w("DPU_RDMA+0x010", 0x700), _w("PC+0x018", 0),
         _w("CNA+0x004", 0x3e), _w("CORE+0x004", 0x3e), _w("DPU+0x004", 0x3e),
         _w("DPU_RDMA+0x004", 0x3e)]
    # the CNA/CORE front-end; it also declares the geometry the tool cross-checks
    t.append(_burst(cr.addr_of("CNA+0x020"), 32,
                    {3: 0x02020000 | (channels - 1), 4: 0x000d0013, 5: 0x000d0007,
                     6: 0x00000117, 7: 0x18000200, 14: 0x120,
                     29: 0x00070000 if channels < 16 else 0x000f0000}))
    t.append(_burst(cr.addr_of("CORE+0x020"), 4, {0: 0x10220a00, 1: 0x0013000d, 2: 0x0f}))
    for inst in range(n_inst):
        t.append(_burst(cr.addr_of("DPU+0x010"), 32, DPU0 if inst == 0 else DPU_OTHER))
        t.append(_burst(cr.addr_of("DPU+0x090"), 4, {}))
        t.append(_burst(cr.addr_of("DPU_RDMA+0x020"), 28, RDMA0 if inst == 0 else RDMA_OTHER))
        if inst < len(chain):
            t.append(_w("DPU+0x030", I_BASE + chain[inst],
                        {"slot": "internal_addr", "addend": chain[inst]}))
        else:
            t.append(_w("DPU+0x030", IO1_BASE, {"slot": "io_addr1", "addend": 0}))
        if inst == 0:
            t.append(_w("CNA+0x06c", 0x02220000))
            t.append(_w("CNA+0x070", 0x01110200))
            t.append(_w("DPU_RDMA+0x058", 0x01110000, {"slot": "const_addr", "addend": 0}))
            t.append(_w("PC+0x808", 0x1d))
        else:
            t.append(_w("DPU_RDMA+0x054", I_BASE + chain[inst - 1],
                        {"slot": "internal_addr", "addend": chain[inst - 1]}))
            t.append(_w("PC+0x808", 0x18))
    t.append(_w("abs0x1c", 0))
    t.append(_w("abs0x20", 0xcaffe000))
    return {"trace": t}


def run(plan: dict, op: str, skeleton: bool = True, channels: int = 16) -> tuple:
    shape = dict(ih=20, iw=14, channels=channels, k=3, s=1, p=1, ic=8)
    return ew.rewrite(plan, op, shape, skeleton=skeleton)


def slot_table():
    return ew.parse_slots(SLOTS)


class OrderedComparisonTest(unittest.TestCase):
    def test_repeated_writes_are_compared_positionally(self):
        base_stream = [(0xFFF04010, 0x1), (0xFFF04010, 0x2), (0xFFF04014, 0x3)]
        swapped = [(0xFFF04010, 0x2), (0xFFF04010, 0x1), (0xFFF04014, 0x3)]

        def dedup(s):
            """the address-keyed comparison: group by address, ignore the order"""
            out = {}
            for a, v in s:
                out.setdefault(a, []).append(v)
            return {a: sorted(v) for a, v in out.items()}

        self.assertEqual(dedup(base_stream), dedup(swapped))    # identical by address
        self.assertEqual(len(ew.compare_ordered(base_stream, swapped)), 2)
        self.assertEqual(ew.compare_ordered(base_stream, list(base_stream)), [])

    def test_length_difference_is_reported(self):
        diffs = ew.compare_ordered([(0xFFF04010, 1)], [(0xFFF04010, 1), (0xFFF04014, 2)])
        self.assertEqual([d["kind"] for d in diffs], ["length"])

    def test_src_words_resolve_only_with_a_slot_table(self):
        plan = {"trace": [_w("DPU+0x030", 0x04442400,
                             {"slot": "internal_addr", "addend": 9216})]}
        self.assertEqual(ew.stream(plan), [(cr.addr_of("DPU+0x030"), 0x04442400)])
        self.assertEqual(ew.stream(plan, slot_table()),
                         [(cr.addr_of("DPU+0x030"), 0x06662400)])


class SkeletonTest(unittest.TestCase):
    def test_elementwise_length_matches_the_vendor_stream(self):
        plan = conv_plan()
        self.assertEqual(len(ew.flatten(plan)), 388)
        for op, want in (("relu", 348), ("mul", 351), ("add", 351), ("mul2", 351)):
            out, rec = run(plan, op)
            self.assertEqual(len(ew.flatten(out)), want, op)
            self.assertEqual(rec["n_dropped"], 40, op)
            self.assertEqual(rec["n_inserted"], 0 if op == "relu" else 3, op)

    def test_conv_front_end_is_gone_and_the_header_survives(self):
        out, _ = run(conv_plan(), "relu")
        names = {cr.name_of(w["addr"]) for w in ew.flatten(out)}
        self.assertTrue(ew.CNA_CORE_KEEP <= names)
        self.assertFalse([n for n in names
                          if (n.startswith("CNA+") or n.startswith("CORE+"))
                          and n not in ew.CNA_CORE_KEEP])
        self.assertFalse(names & ew.TAIL_GUARD)

    def test_operand_group_order_and_values(self):
        out, _ = run(conv_plan(), "add")
        words = ew.flatten(out)
        names = ("DPU_RDMA+0x054", "DPU_RDMA+0x058", "DPU_RDMA+0x05c", "DPU_RDMA+0x050")
        idx = [i for i, w in enumerate(words)
               if w["kind"] == "w" and i < 90 and cr.name_of(w["addr"]) in names]
        self.assertEqual([cr.name_of(words[i]["addr"]) for i in idx][:4], list(names))
        self.assertEqual([words[i]["value"] for i in idx][:4],
                         [0x04440000, 0x05550000, 0x05550000, 0x05550000])
        # POINTERS, so every word stays slot-relative: a literal reads back as 0 on hardware
        self.assertEqual([(words[i].get("src") or {}).get("slot") for i in idx][:4],
                         ["io_addr0", "io_addr1", "io_addr1", "io_addr1"])
        self.assertEqual([(words[i].get("src") or {}).get("addend") for i in idx][:4],
                         [0, 0, 0, 0])
        mwords = ew.flatten(run(conv_plan(), "mul")[0])
        bnames = ("DPU_RDMA+0x058", "DPU_RDMA+0x05c", "DPU_RDMA+0x050")
        midx = [i for i, w in enumerate(mwords)
                if w["kind"] == "w" and i < 90 and cr.name_of(w["addr"]) in bnames]
        self.assertEqual([mwords[i]["value"] for i in midx][:3],
                         [0x04440000, 0x04440000, 0x04440000])
        self.assertEqual([(mwords[i].get("src") or {}).get("slot") for i in midx][:3],
                         ["io_addr0", "io_addr0", "io_addr0"])   # mul: B is the same tensor


class OperatorFamilyTest(unittest.TestCase):
    def test_mul_and_add_are_distinguished(self):
        mul_occ = ew.occurrences(ew.flatten(run(conv_plan(), "mul")[0]))
        add_occ = ew.occurrences(ew.flatten(run(conv_plan(), "add")[0]))
        self.assertEqual(mul_occ["DPU+0x050"][0]["value"], 0x0090001a)
        self.assertEqual(add_occ["DPU+0x050"][0]["value"], 0x0090021c)
        self.assertEqual(mul_occ["DPU+0x054"][0]["value"], 0x1a)
        self.assertEqual(add_occ["DPU+0x054"][0]["value"], 0x21c)
        self.assertEqual(mul_occ["DPU_RDMA+0x024"][0]["value"], 0x202)
        self.assertEqual(add_occ["DPU_RDMA+0x024"][0]["value"], 0x101)
        self.assertEqual(mul_occ["DPU_RDMA+0x02c"][0]["value"], 0x202)
        self.assertEqual(add_occ["DPU_RDMA+0x02c"][0]["value"], 0x101)

    def test_relu_is_unary_and_carries_no_second_operand(self):
        occ = ew.occurrences(ew.flatten(run(conv_plan(), "relu")[0]))
        self.assertEqual(occ["DPU+0x010"][0]["value"], 0x40802211)   # bit2 clear
        self.assertEqual(occ["DPU+0x064"][0]["value"], 0x1)
        self.assertEqual(occ["DPU_RDMA+0x028"][0]["value"], 0x1)
        self.assertEqual(occ["DPU_RDMA+0x034"][0]["value"], 0x0)
        self.assertEqual(occ["DPU_RDMA+0x04c"][0]["value"], 0x0)
        mul = ew.occurrences(ew.flatten(run(conv_plan(), "mul")[0]))
        self.assertEqual(mul["DPU+0x010"][0]["value"], 0x40802215)   # bit2 set
        self.assertEqual(mul["DPU_RDMA+0x034"][0]["value"], 0x0013000d)
        self.assertEqual(mul["DPU_RDMA+0x04c"][0]["value"], 280)

    def test_low_window_0x70_is_not_a_plan_field(self):
        """0x3 (conv) vs 0x0 (elementwise) at word 0x70 is the emulator's model of device
        register 0x04, not the program: both graphs run lw 0x04 >> 16 then sw 0x70."""
        for op in ("relu", "mul", "add"):
            out, rec = run(conv_plan(), op)
            self.assertEqual(ew.occurrences(ew.flatten(out))["abs0x70"][0]["value"], 0x3, op)
            self.assertNotIn("abs0x70", {r["word"] for r in rec["rewritten"]}, op)


class ChainTest(unittest.TestCase):
    def test_chain_addends_follow_the_fitted_formula(self):
        expect = {"relu": [0, 28160, 0, 18944], "mul": [9216, 28160, 9216, 18944],
                  "add": [18432, 9216, 18432, 27648]}
        for op, want in expect.items():
            out, rec = run(conv_plan(), op)
            occ = ew.occurrences(ew.flatten(out))
            F = [w for w in occ["DPU+0x030"] if w["kind"] == "w"]
            R = [w for w in occ["DPU_RDMA+0x054"] if w["kind"] == "w"]
            # slot-relative, never a literal: the emitter writes exec_params[slot] + addend
            self.assertEqual({w["src"]["slot"] for w in F[:4]}, {"internal_addr"}, op)
            self.assertEqual([w["src"]["addend"] for w in F[:4]], want, op)
            self.assertEqual({w["src"]["slot"] for w in R[1:5]}, {"internal_addr"}, op)
            self.assertEqual(R[0]["value"], ew.OPERAND_BASE_A, op)
            self.assertEqual((R[0].get("src") or {}).get("slot"), ew.OPERAND_SLOT_A, op)
            self.assertEqual([w["src"]["addend"] for w in R[1:5]], want, op)
            slot = ew.CHAIN_FLUSH[op]
            self.assertEqual(F[4]["value"], ew.SLOT_BASE[slot] if slot else 0, op)
            self.assertEqual((F[4].get("src") or {}).get("slot"), slot, op)
            self.assertEqual(len(rec["unfitted"]), 0, op)

    def test_three_instance_layout_truncates_the_sequence(self):
        for op, want in (("relu", [0, 18944]), ("mul", [9216, 18944]),
                         ("add", [18432, 27648])):
            out, _ = run(conv_plan(n_inst=3), op)
            occ = ew.occurrences(ew.flatten(out))
            F = [w for w in occ["DPU+0x030"] if w["kind"] == "w"]
            self.assertEqual([w["src"]["addend"] for w in F[:2]], want, op)
            slot = ew.CHAIN_FLUSH[op]
            self.assertEqual(F[2]["value"], ew.SLOT_BASE[slot] if slot else 0, op)

    def test_chain_round_trips_into_device_space(self):
        out, _ = run(conv_plan(), "add")
        flat, s = ew.flatten(out), ew.stream(out, slot_table())
        idx = [i for i, w in enumerate(flat)
               if w["kind"] == "w" and cr.name_of(w["addr"]) == "DPU+0x030"]
        self.assertEqual([s[i][1] for i in idx],
                         [0x6660000 + a for a in (18432, 9216, 18432, 27648)] + [0x0])


class UnfittedTest(unittest.TestCase):
    def test_below_sixteen_channels_the_chain_is_reported_and_kept(self):
        plan = conv_plan(channels=8)
        before = ew.occurrences(ew.flatten(plan))
        out, rec = run(plan, "relu", channels=8)
        after = ew.occurrences(ew.flatten(out))
        self.assertEqual(rec["status"], "partial")
        self.assertEqual({u["word"] for u in rec["unfitted"]},
                         {"DPU+0x030", "DPU_RDMA+0x054"})
        self.assertEqual(len(rec["unfitted"]), 8)    # 4 write + 4 read pointers, C>=16 only
        for u in rec["unfitted"]:
            self.assertIn("needs", u)
        F_before = [w for w in before["DPU+0x030"] if w["kind"] == "w"]
        F_after = [w for w in after["DPU+0x030"] if w["kind"] == "w"]
        self.assertEqual([w["value"] for w in F_after[:4]], [w["value"] for w in F_before[:4]])
        # the flush pointer does not depend on the channel count, so it is still rewritten
        self.assertEqual(F_after[4]["value"], ew.SLOT_BASE[ew.CHAIN_FLUSH["relu"]])
        self.assertEqual((F_after[4].get("src") or {}).get("slot"), ew.CHAIN_FLUSH["relu"])

    def test_strict_refuses_to_write(self):
        tmp = tempfile.mkdtemp()
        src, out = os.path.join(tmp, "conv.json"), os.path.join(tmp, "ew.json")
        with open(src, "w") as f:
            f.write(json.dumps(conv_plan(channels=8), indent=1))
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_plan_elementwise.py"),
               "--plan", src, "--op", "relu", "--ih", "20", "--iw", "14",
               "--channels", "8", "--ic", "8", "--out", out, "--strict"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 4, r.stdout[-400:] + r.stderr[-400:])
        self.assertFalse(os.path.exists(out))
        self.assertIn("unfitted", r.stdout)


class IdentityTest(unittest.TestCase):
    def test_relu_on_an_elementwise_plan_changes_nothing(self):
        first, _ = run(conv_plan(), "relu")
        body = json.loads(json.dumps(first))
        body.pop("rewrite", None)
        raw = json.dumps(body, indent=1).encode()
        second, rec = run(json.loads(raw), "relu")
        self.assertEqual((rec["n_rewritten"], rec["n_dropped"], rec["n_inserted"]), (0, 0, 0))
        self.assertEqual(rec["skeleton"], [])
        body2 = json.loads(json.dumps(second))
        body2.pop("rewrite", None)
        self.assertEqual(json.dumps(body2, indent=1).encode(), raw)

    def test_cli_output_body_round_trips(self):
        tmp = tempfile.mkdtemp()
        src, out = os.path.join(tmp, "conv.json"), os.path.join(tmp, "ew.json")
        with open(src, "w") as f:
            f.write(json.dumps(conv_plan(), indent=1))
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_plan_elementwise.py"),
               "--plan", src, "--op", "relu", "--ih", "20", "--iw", "14",
               "--channels", "16", "--ic", "8", "--out", out]
        self.assertEqual(subprocess.run(cmd, capture_output=True, text=True).returncode, 0)
        with open(out) as f:
            written = json.load(f)
        self.assertEqual(sorted(set(written) - set(conv_plan())), ["rewrite"])
        self.assertEqual(sorted(set(conv_plan()) - set(written)), [])
        body = dict(written)
        record = body.pop("rewrite")
        self.assertGreater(record["n_rewritten"], 0)
        self.assertEqual(body, run(conv_plan(), "relu")[0])


def R_first(occ):
    """the pointer group's first word (operand A), i.e. the first scalar DPU_RDMA+0x054"""
    return [w for w in occ["DPU_RDMA+0x054"] if w["kind"] == "w"][0]


class OutSlotTest(unittest.TestCase):
    """The output tensor is the container's LAST io slot: io_addr1 for [input, output],
    io_addr2 for a two-input container [x, y, out]."""

    def test_add_outputs_to_the_third_slot(self):
        out, rec = run(conv_plan(), "add")
        self.assertEqual(rec["out_slot"], 2)
        occ = ew.occurrences(ew.flatten(out))
        F = [w for w in occ["DPU+0x030"] if w["kind"] == "w"]
        self.assertEqual((F[-1].get("src") or {}).get("slot"), "io_addr2")   # the output
        self.assertEqual((R_first(occ).get("src") or {}).get("slot"), "io_addr0")  # operand A
        B = [w for n in ("DPU_RDMA+0x058", "DPU_RDMA+0x05c", "DPU_RDMA+0x050")
             for w in occ[n] if w["kind"] == "w" and w.get("src")]
        self.assertEqual([(w.get("src") or {}).get("slot") for w in B],
                         ["io_addr1", "io_addr1", "io_addr1"])            # operand B = y
        self.assertIn("--out-slot 2", rec["emitter_hint"])

    def test_unary_and_mul_stay_on_the_first_output_slot(self):
        for op in ("relu", "mul"):
            out, rec = run(conv_plan(), op)
            self.assertEqual(rec["out_slot"], 1, op)
            occ = ew.occurrences(ew.flatten(out))
            F = [w for w in occ["DPU+0x030"] if w["kind"] == "w"]
            self.assertEqual((F[-1].get("src") or {}).get("slot"), "io_addr1", op)
            self.assertNotIn("--out-slot", rec["emitter_hint"], op)


class Mul2Test(unittest.TestCase):
    """mul2 = Mul(x, y): mul's instance-0 descriptor on add's two-operand layout."""

    def test_two_distinct_operands_and_a_third_slot_output(self):
        out, rec = run(conv_plan(), "mul2")
        self.assertEqual(rec["out_slot"], 2)
        occ = ew.occurrences(ew.flatten(out))
        self.assertEqual((R_first(occ).get("src") or {}).get("slot"), "io_addr0")
        B = [w for n in ("DPU_RDMA+0x058", "DPU_RDMA+0x05c", "DPU_RDMA+0x050")
             for w in occ[n] if w["kind"] == "w" and w.get("src")]
        self.assertEqual([(w.get("src") or {}).get("slot") for w in B],
                         ["io_addr1", "io_addr1", "io_addr1"])
        F = [w for w in occ["DPU+0x030"] if w["kind"] == "w"]
        self.assertEqual((F[-1].get("src") or {}).get("slot"), "io_addr2")
        self.assertIn("--out-slot 2", rec["emitter_hint"])

    def test_chain_allocates_like_add(self):
        """two distinct operands need two staging buffers: [2S, S, 2S, 3S] like add"""
        add_out, _ = run(conv_plan(), "add")
        mul2_out, _ = run(conv_plan(), "mul2")
        a = ew.occurrences(ew.flatten(add_out))["DPU+0x030"]
        m = ew.occurrences(ew.flatten(mul2_out))["DPU+0x030"]
        self.assertEqual([w["src"]["addend"] for w in m if w["kind"] == "w"][:4],
                         [w["src"]["addend"] for w in a if w["kind"] == "w"][:4])

    def test_descriptor_is_the_multiplication_one(self):
        occ = ew.occurrences(ew.flatten(run(conv_plan(), "mul2")[0]))
        self.assertEqual(occ["DPU+0x010"][0]["value"], 0x40802215)   # two operands
        self.assertEqual(occ["DPU+0x050"][0]["value"], 0x0090001a)
        self.assertEqual(occ["DPU+0x054"][0]["value"], 0x1a)
        self.assertEqual(occ["DPU_RDMA+0x024"][0]["value"], 0x202)
        self.assertEqual(occ["DPU_RDMA+0x02c"][0]["value"], 0x202)
        self.assertEqual(occ["DPU+0x064"][0]["value"], 0x801)

    def test_the_operator_descriptor_is_instance_zero_only(self):
        """Instances 1..n-1 keep the vendor's continuation descriptor; rewriting them (a
        global replacement) leaves 17 ordered differences and Inf on the device."""
        for op in ("relu", "mul", "add", "mul2"):
            out, rec = run(conv_plan(), op)
            flat = ew.flatten(out)
            for name, cont in (("DPU+0x050", 0x0090001f), ("DPU+0x054", 0x1f),
                               ("DPU_RDMA+0x024", 0x800), ("DPU_RDMA+0x02c", 0x800)):
                occ = ew.occurrences(flat)[name]
                self.assertEqual([w["value"] for w in occ],
                                 [occ[0]["value"]] + [cont] * (len(occ) - 1),
                                 "%s %s" % (op, name))
                # never an instance >= 1: their continuation value must survive untouched
                self.assertTrue(all(r["occurrence"] == 0 for r in rec["rewritten"]
                                    if r["word"] == name), "%s %s" % (op, name))


VENDOR = {op: "/tmp/ew2/%s/trace-dev4.json" % op for op in ("relu", "mul", "add")}
MUL2_TRACE = "/tmp/ew5/mul2-20x14-c16/trace-dev4.json"
BTYPE = os.path.join(ROOT, "results", "2026-11-24-minconv", "e37-btype14x14",
                     "vendor-trace-14x14.json")


def real_conv_plan() -> dict:
    import rk1828_gen_config as gc
    g = {"ih": 20, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1}
    tpl = cr.resolve_path(BTYPE)
    with open(tpl) as f:
        trace = json.load(f)
    gen, _ = cr.retarget(trace, gc.build_spec(g, "B", tpl))
    return gen


@unittest.skipUnless(all(os.path.exists(p) for p in VENDOR.values())
                     and os.path.exists(BTYPE),
                     "vendor elementwise traces (re-emulated with dev[0x04]=0x30067) or the "
                     "conv template are not present")
class VendorTraceTest(unittest.TestCase):
    def test_whole_stream_matches_in_device_space(self):
        """plan vs vendor trace: 0 differences, the pointer chain included.

        The reference traces must be re-emulated with the emitter's own device model
        (register 0x04 = 0x00030067); a trace taken with 0x04 = 0 differs at exactly one word,
        #3 -- see OperatorFamilyTest.test_low_window_0x70_is_not_a_plan_field.
        """
        plan = real_conv_plan()
        self.assertEqual(len(ew.flatten(plan)), 388)
        for op in ("relu", "mul", "add"):
            out, rec = run(plan, op)
            diffs = ew.compare_ordered(ew.stream(out, slot_table()),
                                       ew.stream(VENDOR[op], slot_table()))
            self.assertEqual(diffs, [], op)
            self.assertEqual(len(rec["unfitted"]), 0, op)

    @unittest.skipUnless(os.path.exists(MUL2_TRACE), "vendor Mul(x,y) trace absent")
    def test_two_input_multiply_matches_its_vendor_trace(self):
        """Mul(x[1,16,20,14], y[1,16,20,14]): 0 differences, per-instance descriptors included."""
        out, rec = run(real_conv_plan(), "mul2")
        self.assertEqual(rec["out_slot"], 2)
        diffs = ew.compare_ordered(ew.stream(out, slot_table()),
                                   ew.stream(MUL2_TRACE, slot_table()))
        self.assertEqual(diffs, [])
        self.assertEqual(len(rec["unfitted"]), 0)


TRACE_SUB = os.path.join(ROOT, "results", "2026-11-24-minconv", "trace-sub.json")
MODEL = os.path.join(ROOT, "results", "2026-11-23-onboard", "02-conv3x3-relu", "model.rknn")
DEFAULT_SHA256 = "7e5ea3a22b95969dc9eea1ca530f2dd65f0341bc19b1118a27d97b91c24d9eb6"
# the slot sentinels the elementwise reference traces were taken with (offsets from
# exec_params -> value); the tool prints this as rewrite.emitter_hint
VERIFY_SLOTS = "0x10=0x06660000,0x88=0x04440000,0x90=0x05550000"


@unittest.skipUnless(os.path.exists(TRACE_SUB) and os.path.exists(MODEL),
                     "archived conv trace/model not present on this checkout")
class EmitterReplayTailTest(unittest.TestCase):
    def _emit(self, out, *extra):
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_emit_minconv.py"),
               "--trace", TRACE_SUB, "--model", MODEL, "--out", out,
               "--vector", "--code-sub", "0x1502c"] + list(extra)
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_default_path_uses_pinned_aligned_layout(self):
        import hashlib
        tmp = tempfile.mkdtemp()
        out = os.path.join(tmp, "default.rknn")
        r = self._emit(out)
        self.assertEqual(r.returncode, 0, r.stdout[-400:] + r.stderr[-400:])
        self.assertIn("self_check=pass", r.stdout)
        with open(out, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), DEFAULT_SHA256)

    def test_replay_tail_refuses_a_trace_that_has_the_pair(self):
        tmp = tempfile.mkdtemp()
        r = self._emit(os.path.join(tmp, "notail.rknn"), "--no-mailbox-tail")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("SELF-CHECK FAILED", r.stdout)
        self.assertIn("word-write count differs", r.stdout)

    def test_kept_pair_builds_with_the_default_epilogue(self):
        """--keep-mailbox-tail keeps the 0x1c/0x20 pair, so the DEFAULT epilogue (which reports
        completion) reproduces the trace: the on-device-compatible path."""
        tmp = tempfile.mkdtemp()
        plan, rec = ew.rewrite(real_conv_plan(), "relu",
                               dict(ih=20, iw=14, channels=16, k=3, s=1, p=1, ic=8),
                               keep_mailbox=True)
        self.assertEqual(len(ew.flatten(plan)), 350)
        self.assertEqual(rec["n_dropped"], 38)
        ppath = os.path.join(tmp, "ew-pair.json")
        with open(ppath, "w") as f:
            f.write(json.dumps(plan, indent=1))
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_emit_minconv.py"),
               "--trace", ppath, "--model", MODEL, "--out", os.path.join(tmp, "pair.rknn"),
               "--vector", "--code-sub", "0x1502c", "--verify-slots", VERIFY_SLOTS]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
        self.assertIn("self_check=pass", r.stdout)

    def test_out_slot_default_is_the_explicit_one(self):
        """--out-slot must not change a single byte unless it is asked for."""
        import hashlib
        tmp = tempfile.mkdtemp()
        out = os.path.join(tmp, "explicit1.rknn")
        r = self._emit(out, "--out-slot", "1")
        self.assertEqual(r.returncode, 0, r.stdout[-400:] + r.stderr[-400:])
        self.assertIn("self_check=pass", r.stdout)
        with open(out, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), DEFAULT_SHA256)

    def test_out_slot_two_moves_the_diagnostic_base(self):
        """a two-input container is [x, y, out]: the output slot and the --post-submit-wait
        block base both move to io_addr2."""
        tmp = tempfile.mkdtemp()
        plan, _rec = ew.rewrite(real_conv_plan(), "add",
                                dict(ih=20, iw=14, channels=16, k=3, s=1, p=1, ic=8),
                                keep_mailbox=True)
        ppath, jpath = os.path.join(tmp, "add.json"), os.path.join(tmp, "add-emit.json")
        with open(ppath, "w") as f:
            f.write(json.dumps(plan, indent=1))
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_emit_minconv.py"),
               "--trace", ppath, "--model", MODEL, "--out", os.path.join(tmp, "a.rknn"),
               "--json", jpath, "--vector", "--code-sub", "0x1502c",
               "--post-submit-wait", "--diag-out-bytes", "8960",
               "--input-capacity", "9216", "--input-logical", "8960",
               "--verify-slots", VERIFY_SLOTS]
        r = subprocess.run(cmd + ["--out-slot", "2"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
        self.assertIn("diag_block=io_addr2+8960", r.stdout)
        with open(jpath) as fq:
            rec = json.load(fq)
        self.assertEqual(rec["out_slot"], 2)
        self.assertEqual(rec["post_submit_wait_layout"]["diag_base_register"], "a2")
        d = subprocess.run(cmd + ["--out", os.path.join(tmp, "b.rknn")],
                           capture_output=True, text=True)
        self.assertNotEqual(d.returncode, 0)          # io_addr2 words need --out-slot 2
        self.assertIn("--out-slot 2", d.stdout + d.stderr)

    def test_elementwise_plan_self_checks_with_the_replay_tail(self):
        tmp = tempfile.mkdtemp()
        out_plan, _rec = ew.rewrite(real_conv_plan(), "relu",
                                    dict(ih=20, iw=14, channels=16, k=3, s=1, p=1, ic=8))
        ppath = os.path.join(tmp, "ew.json")
        with open(ppath, "w") as f:
            f.write(json.dumps(out_plan, indent=1))
        out = os.path.join(tmp, "ew.rknn")
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_emit_minconv.py"),
               "--trace", ppath, "--model", MODEL, "--out", out, "--vector",
               "--code-sub", "0x1502c", "--no-mailbox-tail", "--verify-slots", VERIFY_SLOTS]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
        self.assertIn("self_check=pass", r.stdout)
        self.assertIn("device_writes=%d" % len(ew.flatten(out_plan)), r.stdout)

    def test_verify_slots_decides_the_self_check(self):
        """The emitted program resolves the operand pointers from exec_params at run time.

        With the default verification model (io_addr0 = 0x02220000) the same plan must FAIL:
        a build that wrote the pointers as literals would pass under either model.
        """
        tmp = tempfile.mkdtemp()
        plan, _rec = ew.rewrite(real_conv_plan(), "relu",
                                dict(ih=20, iw=14, channels=16, k=3, s=1, p=1, ic=8))
        ppath = os.path.join(tmp, "ew.json")
        with open(ppath, "w") as f:
            f.write(json.dumps(plan, indent=1))
        base_cmd = [sys.executable, os.path.join(TOOLS, "rk1828_emit_minconv.py"),
                    "--trace", ppath, "--model", MODEL, "--vector", "--code-sub", "0x1502c",
                    "--no-mailbox-tail"]
        bad = subprocess.run(base_cmd + ["--out", os.path.join(tmp, "bad.rknn")],
                             capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("SELF-CHECK FAILED", bad.stdout)
        good = subprocess.run(base_cmd + ["--out", os.path.join(tmp, "good.rknn"),
                                          "--verify-slots", VERIFY_SLOTS],
                              capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stdout[-600:] + good.stderr[-600:])
        self.assertIn("self_check=pass", good.stdout)

VENV = os.path.join(ROOT, "tmp", "rk3env", "bin", "python")
WEIGHT = os.path.join(ROOT, "results", "2026-11-23-onboard", "02-conv3x3-relu",
                      "model.weight")
CONTAINER_OK = all(os.path.exists(p) for p in (VENV, MODEL, WEIGHT))
FAULT_ADDRS = (0xfff00040, 0xfff00804)   # a --post-submit-wait build owns these itself


def make_container(tmp, emit_json, rknn, name):
    """Wrap an emitted program into our own single-Task container (offline, toolkit python)."""
    out = os.path.join(tmp, name)
    r = subprocess.run([VENV, os.path.join(TOOLS, "rk1828_own_llm_model.py"),
                        "--program-from", rknn, "--emit-json", emit_json,
                        "--weight", WEIGHT, "--out-dir", out,
                        "--ih", "20", "--iw", "14", "--ic", "16", "--oc", "16",
                        "--k", "1", "--s", "1", "--pad", "0",
                        "--io-bytes", "9216", "--output-bytes", "9216"],
                       capture_output=True, text=True,
                       env=dict(os.environ, HOME="/tmp/rk3home"))
    return os.path.join(out, "model.rknn"), r


def emulate(model, out, *extra):
    return subprocess.run([VENV, os.path.join(TOOLS, "rk1828_emulate.py"),
                           "--model", model, "--out", out] + list(extra),
                          capture_output=True, text=True,
                          env=dict(os.environ, HOME="/tmp/rk3home"))


@unittest.skipUnless(CONTAINER_OK, "toolkit venv, archived model or weight missing")
class OwnContainerTest(unittest.TestCase):
    """Our program inside OUR container, run through rk1828_emulate."""

    def _build(self, tmp, op, keep_mailbox, extra=()):
        plan, _rec = ew.rewrite(real_conv_plan(), op,
                                dict(ih=20, iw=14, channels=16, k=3, s=1, p=1, ic=8),
                                keep_mailbox=keep_mailbox)
        ppath, jpath = os.path.join(tmp, "plan.json"), os.path.join(tmp, "emit.json")
        with open(ppath, "w") as f:
            f.write(json.dumps(plan, indent=1))
        rknn = os.path.join(tmp, "prog.rknn")
        cmd = [sys.executable, os.path.join(TOOLS, "rk1828_emit_minconv.py"),
               "--trace", ppath, "--model", MODEL, "--out", rknn, "--json", jpath,
               "--vector", "--code-sub", "0x1502c", "--verify-slots", VERIFY_SLOTS,
               ] + list(extra)
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout[-600:] + r.stderr[-600:])
        model, cr = make_container(tmp, jpath, rknn, "own")
        self.assertEqual(cr.returncode, 0, cr.stdout[-400:] + cr.stderr[-400:])
        return plan, model

    def test_pointer_words_follow_the_injected_slot_sentinels(self):
        """Proof the program reads exec_params, not a constant: inject distinguishable
        sentinels and the operand pointers must follow them."""
        tmp = tempfile.mkdtemp()
        plan, model = self._build(tmp, "add", False, ["--no-mailbox-tail", "--out-slot", "2"])
        base_ep = 0xa50                       # this container's exec_params
        seen = {}
        for tag, inj in (("default", None),
                         ("injected", {0xad8: 0x11110000, 0xae0: 0x22220000})):
            extra = []
            if inj:
                table = {0xa54: 0x0, 0xa58: 0x22220000, 0xa60: 0x6660000, 0xa68: 0x6660000,
                         0xaa0: 0x3330000, 0xad8: 0x4440000, 0xae0: 0x5550000}
                table.update(inj)
                extra = ["--slots", ",".join("%#x=%#x" % kv for kv in sorted(table.items()))]
            out = os.path.join(tmp, "t-%s.json" % tag)
            r = emulate(model, out, *(extra + ["--dev-0x04", "0x00030067"]))
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-400:])
            got = ew.stream(out)
            names = ("DPU_RDMA+0x054", "DPU_RDMA+0x058", "DPU_RDMA+0x05c", "DPU_RDMA+0x050")
            addrs = {cr.addr_of(n) for n in names}
            seen[tag] = [v for a, v in got if a in addrs and v]
        self.assertEqual(seen["default"][:4],
                         [0x04440000, 0x05550000, 0x05550000, 0x05550000])
        self.assertEqual(seen["injected"][:4],
                         [0x11110000, 0x22220000, 0x22220000, 0x22220000])

    def test_add_outputs_through_the_injected_output_slot(self):
        """add + --out-slot 2: the final stage points at io_addr2, not at y."""
        self._check_two_input_output_slot("add")

    def test_mul2_outputs_through_the_injected_output_slot(self):
        """Mul(x,y) walks the same operand layout, so it needs the same output slot."""
        self._check_two_input_output_slot("mul2")

    def _check_two_input_output_slot(self, op):
        tmp = tempfile.mkdtemp()
        plan, model = self._build(tmp, op, False,
                                  ["--no-mailbox-tail", "--out-slot", "2"])
        out2 = 0x00100000
        table = {0xa54: 0x0, 0xa58: 0x2220000, 0xa60: 0x6660000, 0xa68: 0x6660000,
                 0xaa0: 0x3330000, 0xad8: 0x4440000, 0xae0: 0x5550000, 0xae8: out2}
        slots = ",".join(("0x%x=0x%x") % kv for kv in sorted(table.items()))
        out = os.path.join(tmp, "t.json")
        r = emulate(model, out, "--dev-0x04", "0x00030067", "--slots", slots)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-500:])
        self.assertIn("status=ok", r.stdout)
        got = ew.stream(out)
        F = [v for a, v in got if a == cr.addr_of("DPU+0x030") and v >= 0x1000]
        self.assertEqual(F[-1], out2)                        # the output slot
        self.assertIn(0x05550000, [v for a, v in got[:90]
                                   if a in {cr.addr_of(n) for n in ("DPU_RDMA+0x058",
                                                                 "DPU_RDMA+0x05c",
                                                                 "DPU_RDMA+0x050")}])   # y untouched-state
        ref = ew.stream(plan, ew.parse_slots(
            "internal_addr=0x6660000,io_addr0=0x4440000,io_addr1=0x5550000,"
            "io_addr2=0x100000"))
        self.assertEqual(ew.compare_ordered(got, ref), [], op)

    def test_post_submit_wait_build_matches_the_plan(self):
        """--keep-mailbox-tail + --post-submit-wait: normal exit and the plan's stream.

        The wait contract owns the vendor fault writes and appends its diagnostic block plus
        the completion report, so the comparison is: drop those two words, the first
        len(plan) words must equal the plan exactly, and the only trailing word is
        PC+0x60 = 1 (the emitter's own expect_extra).
        """
        tmp = tempfile.mkdtemp()
        plan, model = self._build(tmp, "relu", True,
                                  ["--post-submit-wait", "--diag-out-bytes", "8960",
                                   "--input-capacity", "9216", "--input-logical", "8960"])
        out = os.path.join(tmp, "psw.json")
        r = emulate(model, out, "--dev-0x04", "0x00030067", "--csr-seq", "0,0x01000000")
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-500:])
        self.assertIn("status=ok", r.stdout)
        got = [w for w in ew.stream(out) if w[0] not in FAULT_ADDRS]
        ref = ew.stream(plan, slot_table())
        sub = plan["header"]["sub_base"]
        diffs = ew.compare_ordered(got[:len(ref)], ref, sub, FAULT_ADDRS)
        self.assertEqual(diffs, [])
        self.assertEqual([w for w in got[len(ref):] if w[0] != 0xfff00040],
                         [(0xfff00060, 1)])


EMU_PIN = "db41ed7df9847d28dc6df83b79dd6a830a23036f3cc25b5f968c8f6670de6775"


@unittest.skipUnless(CONTAINER_OK, "toolkit venv or archived model missing")
class EmulatorModelTest(unittest.TestCase):
    def test_dev_0x04_default_is_pinned_and_overridable(self):
        import hashlib
        tmp = tempfile.mkdtemp()
        out, raw = os.path.join(tmp, "d.json"), os.path.join(tmp, "d4.json")
        r = emulate(MODEL, out)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-400:])
        with open(out, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), EMU_PIN)
        r = emulate(MODEL, raw, "--dev-0x04", "0x00030067")
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-400:])
        with open(raw) as fq:
            rec = json.load(fq)
        self.assertIn("device_0x04", rec["assumptions"])
        low = [v for a, v in ew.stream(raw) if a == 0x70]
        self.assertEqual(low[:1], [0x3])      # the DDMA handshake now stores 0x04 >> 16


if __name__ == "__main__":
    unittest.main()
