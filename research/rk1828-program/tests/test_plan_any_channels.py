#!/usr/bin/env python3
"""Regression for the any-channel plan post-processor (rk1828_plan_any_channels.py).

The expected numbers below are NOT recomputed from the tool: they are the words the vendor
compiler itself emitted for those geometries (18x16 / k3s1p1 / Conv->Relu, emulated with
tools/rk1828_emulate.py), so each test pins the fitted table against vendor truth.

1. Word targeting: a ruled word inside a vector burst is addressed as addr + 4*i and only
   that word is replaced; the burst keeps its length and its neighbours.
2. src consistency: a rewritten w event carrying src{slot, addend} keeps value - addend (the
   slot sentinel) intact, because the emitter recomputes exec_params[slot] + addend.
3. --const-addr-addend moves only src.slot == 'const_addr' words.
4. --self-check: a plan that disagrees with the declared geometry fails with exit 2; a
   consistent one passes.
5. Fitted-domain regression: at (ic=8, oc=16) the plan is left byte-identical.
6+ The round-2 additions: per-instance expressions of DPU+0x024 / DPU_RDMA+0x038, the
   CNA+0x040/0x044 step in ic, the 1024-byte quantization of CNA+0x084, the halving and
   ic-exemption conditions, and the explicit reporting of the one unfitted field.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

def _find_root() -> str:
    """Locate the program root regardless of the CWD / discovery top-level dir."""
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, "tools", "rk1828_plan_any_channels.py")):
            return d
        d = os.path.dirname(d)
    raise RuntimeError("cannot locate the rk1828-program root from %r" % __file__)


ROOT = _find_root()
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)

import rk1828_cfg_retarget as cr                  # noqa: E402
import rk1828_plan_any_channels as pac            # noqa: E402

TOOL = os.path.join(TOOLS, "rk1828_plan_any_channels.py")
# emulated vendor write stream at the fitted geometry (offline sample, results/ is local only)
FITTED_TRACE = os.path.join(ROOT, "results", "2026-12-02-llm-ic-oc-ladder", "trace-ic8_oc16.json")

# (ic, oc) -> the words the vendor emitted for that geometry, for the ruled addresses that
# carry a channel dimension.  Single values are the unique occurrence, lists are per instance.
VENDOR = {
    (40, 40): {"CNA+0x02c": [0x02020027], "CNA+0x034": [0x000F0027],
               "CNA+0x040": [0x18000200], "CNA+0x044": [0x01010000],
               "CNA+0x084": [0x5A0], "CNA+0x090": [0x18], "CNA+0x094": [0x18],
               "CORE+0x028": [0x27], "DPU+0x024": [0x270027, 0x170017, 0x2CFF2CFF],
               "DPU+0x02c": [0x360], "DPU_RDMA+0x038": [0x17, 0x2CFF]},
    (120, 20): {"CNA+0x02c": [0x02020013], "CNA+0x034": [0x000F0077],
                "CNA+0x040": [0x18000600], "CNA+0x044": [0x03030000],
                "CNA+0x084": [0x5A0], "CNA+0x090": [0x40], "CNA+0x094": [0x40],
                "CORE+0x028": [0x13], "DPU+0x024": [0x130013, 0x0F000F, 0x167F167F],
                "DPU+0x02c": [0x240], "DPU_RDMA+0x038": [0x0F, 0x167F]},
    (16, 64): {"CNA+0x084": [0x240], "CNA+0x090": [0x08], "DPU+0x02c": [0x480],
               "DPU+0x030": [0x06662400]},
    (80, 64): {"CNA+0x084": [0xB40], "CNA+0x090": [0x28], "DPU+0x02c": [0x480]},
    (24, 72): {"CNA+0x084": [0x520]},
    (72, 48): {"CNA+0x084": [0xA20], "CNA+0x040": [0x18000400], "CNA+0x044": [0x02020000],
               "DPU+0x030": [0x0666B400]},
}


def make_plan(ic: int, oc: int, ih: int = 18, iw: int = 16, k: int = 3, s: int = 1,
              p: int = 1) -> dict:
    """A plan with the A-type skeleton: one 32-word CNA burst, one 4-word CORE burst, three
    DPU instances, two RDMA instances and the pointer writes that carry src provenance.
    Every ruled word is seeded with the formula value at (ic, oc), i.e. a valid source plan."""
    env = pac.geometry_env({"ih": ih, "iw": iw, "ic": ic, "oc": oc, "k": k, "s": s, "p": p})
    ev = lambda v: pac.cr.evaluate(v, env) & pac.MAX32
    rules = pac.RULES

    cna = [0] * 32
    for idx, name in ((3, "CNA+0x02c"), (5, "CNA+0x034"), (8, "CNA+0x040"),
                      (9, "CNA+0x044"), (25, "CNA+0x084"), (28, "CNA+0x090"),
                      (29, "CNA+0x094")):
        cna[idx] = ev(rules[name])
    core = [0] * 4
    core[2] = ev(rules["CORE+0x028"])

    def dpu(inst: int) -> dict:
        words = [0] * 32
        words[5] = ev(rules["DPU+0x024"][inst])
        words[7] = ev(rules["DPU+0x02c"]) if inst == 1 else 0
        if inst == 0:
            words[8] = ev(rules["DPU+0x030"])            # the fitted (instance-1) addend
        elif inst == 2:
            words[8] = 0x06664A00                        # instance-2 addend: NOT fitted
        return {"kind": "v", "addr": 0xFFF04010, "words": words}

    def rdma(inst: int) -> dict:
        words = [0] * 28
        words[6] = ev(rules["DPU_RDMA+0x038"][inst])
        words[13] = ev(rules["DPU_RDMA+0x054"]) if inst == 0 else 0x06664A00
        return {"kind": "v", "addr": 0xFFF05020, "words": words}

    return {"model": "synthetic", "counts": {"events": 10},
            "trace": [
                {"kind": "v", "addr": 0xFFF01020, "words": cna},
                {"kind": "v", "addr": 0xFFF03020, "words": core},
                {"kind": "r", "addr": 0xFFF01000, "value": 0},
                dpu(0),
                {"kind": "w", "addr": 0xFFF01070, "value": 0x1110200,
                 "src": {"slot": "const_addr", "addend": 512}},
                {"kind": "w", "addr": 0xFFF0106c, "value": 0x2220000,
                 "src": {"slot": "io_addr0", "addend": 0}},
                {"kind": "w", "addr": 0xFFF04064, "value": 0x6662400,
                 "src": {"slot": "internal_addr", "addend": 0x2400}},
                dpu(1),
                rdma(0),
                {"kind": "poll", "addr": 0x7D0, "value": 0},
                dpu(2),
                rdma(1),
            ]}


TARGET = {"ih": 18, "iw": 16, "k": 3, "s": 1, "p": 1}


def target(ic: int, oc: int) -> dict:
    return dict(TARGET, ic=ic, oc=oc)


def words_by_name(plan: dict) -> dict:
    """name -> list of values in plan order (the same view the record uses)."""
    out = {}
    for w in cr.flatten(plan):
        out.setdefault(cr.name_of(w["addr"]), []).append(w["value"])
    return out


def claimed(rec: dict) -> dict:
    """name -> the values the rewrite claims for the occurrences it recognised."""
    out = {}
    for c in rec["claimed"]:
        out.setdefault(c["word"], []).append(int(c["expected"], 16))
    return out


class WordTargetingTests(unittest.TestCase):
    def test_v_event_word_located_by_addr_plus_4i(self):
        plan = make_plan(8, 16)
        before = [list(e["words"]) for e in plan["trace"] if e["kind"] == "v"]
        out, rec = pac.rewrite(plan, target(8, 32), pac.RULES)
        after = [list(e["words"]) for e in out["trace"] if e["kind"] == "v"]
        self.assertEqual([len(w) for w in before], [len(w) for w in after])
        wi = 3                                   # 0xFFF01020 + 4*3 = CNA+0x02c
        self.assertEqual(after[0][wi], 0x0202001F)          # oc=32 -> 0x02020000 | 31
        self.assertEqual([v for i, v in enumerate(after[0]) if i != wi],
                         [v for i, v in enumerate(before[0]) if i != wi])
        entry = [r for r in rec["rewritten"] if r["word"] == "CNA+0x02c"][0]
        self.assertEqual((entry["addr"], entry["kind"], entry["sub"]),
                         ("%#010x" % 0xFFF0102C, "v", wi))
        self.assertEqual((entry["old"], entry["new"]), ("%#010x" % 0x0202000F,
                                                        "%#010x" % 0x0202001F))
        self.assertEqual(entry["rule"], pac.RULES["CNA+0x02c"])

    def test_other_words_are_not_touched(self):
        plan = make_plan(8, 16)
        out, rec = pac.rewrite(plan, target(40, 40), pac.RULES)
        touched = {(r["event"], r["sub"]) for r in rec["rewritten"]}
        self.assertTrue(touched)
        for ei, ev in enumerate(out["trace"]):
            ref = plan["trace"][ei]
            self.assertEqual(ev.get("addr"), ref.get("addr"))
            if ev["kind"] == "v":
                changed = {i for i, (a, b) in enumerate(zip(ref["words"], ev["words"])) if a != b}
                self.assertEqual(changed, {s for (e, s) in touched if e == ei})


class SrcProvenanceTests(unittest.TestCase):
    def test_src_addend_moves_with_the_value(self):
        plan = make_plan(8, 16)
        plan["trace"][2] = {"kind": "w", "addr": 0xFFF0102C, "value": 0x0202000F,
                            "src": {"slot": "io_addr0", "addend": 0x0F}}
        out, rec = pac.rewrite(plan, target(8, 64), pac.RULES)
        ev = out["trace"][2]
        self.assertEqual(ev["value"], 0x0202003F)
        self.assertEqual(ev["src"]["addend"], 0x3F)
        self.assertEqual(ev["src"]["slot"], "io_addr0")
        self.assertEqual(ev["value"] - ev["src"]["addend"],
                         plan["trace"][2]["value"] - plan["trace"][2]["src"]["addend"])
        entry = [r for r in rec["rewritten"]
                 if r["word"] == "CNA+0x02c" and r["kind"] == "w"][0]
        self.assertEqual(entry["src"]["slot"], "io_addr0")
        self.assertEqual(entry["src"]["addend_after"], "%#010x" % 0x3F)

    def test_const_addr_addend_only_touches_const_addr(self):
        plan = make_plan(8, 16)
        before = json.loads(json.dumps(plan))
        out, rec = pac.rewrite(plan, target(8, 16), pac.RULES, const_addr_addend=0)
        self.assertEqual(out["trace"][4]["src"], {"slot": "const_addr", "addend": 0})
        self.assertEqual(out["trace"][4]["value"], 0x1110200 - 512)
        self.assertEqual(out["trace"][5], before["trace"][5])       # io_addr0 untouched
        self.assertEqual(out["trace"][6], before["trace"][6])       # internal_addr too
        self.assertEqual([r["word"] for r in rec["rewritten"]], ["CNA+0x070"])
        self.assertEqual(rec["rewritten"][0]["rule"], "const_addr addend")


class FittedTableTests(unittest.TestCase):
    def test_rewritten_words_match_the_vendor_traces(self):
        for (ic, oc), expect in VENDOR.items():
            with self.subTest(geom=(ic, oc)):
                out, rec = pac.rewrite(make_plan(8, 16), target(ic, oc), pac.RULES)
                got = claimed(rec)
                for name, values in expect.items():
                    self.assertEqual(got[name], values,
                                     "%s at (%d,%d)" % (name, ic, oc))
                # ... and the output plan really carries them
                written = words_by_name(out)
                for name, values in expect.items():
                    for v in values:
                        self.assertIn(v, written[name])

    def test_cna_040_044_step_in_ic(self):
        # n = 1 + (ic + 8) // 64 : 48 -> 1, 56 -> 2, 112 -> 2, 128 -> 3 (vendor points)
        for ic, n in ((8, 1), (48, 1), (56, 2), (72, 2), (112, 2), (120, 3), (128, 3)):
            with self.subTest(ic=ic):
                env = pac.geometry_env({"ih": 18, "iw": 16, "ic": ic, "oc": 16,
                                        "k": 3, "s": 1, "p": 1})
                self.assertEqual(
                    pac.cr.evaluate(pac.RULES["CNA+0x040"], env) & pac.MAX32,
                    0x18000000 | (512 * n))
                self.assertEqual(
                    pac.cr.evaluate(pac.RULES["CNA+0x044"], env) & pac.MAX32,
                    n * 0x1010000)

    def test_weight_count_quantizes_and_pads(self):
        # (ic, oc) -> (ic_eff, oc_eff, CNA+0x084) exactly as the vendor emitted it
        cases = {(8, 16): (32, 16, 0x120), (24, 72): (32, 72, 0x520),
                 (16, 64): (32, 32, 0x240), (80, 64): (80, 64, 0xB40),
                 (48, 32): (48, 32, 0x360), (48, 48): (64, 48, 0x6C0),
                 (72, 48): (96, 48, 0xA20), (120, 20): (128, 20, 0x5A0)}
        for (ic, oc), (ic_eff, oc_eff, count) in cases.items():
            with self.subTest(geom=(ic, oc)):
                env = pac.geometry_env({"ih": 18, "iw": 16, "ic": ic, "oc": oc,
                                        "k": 3, "s": 1, "p": 1})
                self.assertEqual((env["ic_eff"], env["oc_eff"]), (ic_eff, oc_eff))
                self.assertEqual(env["wcount"], count)
                self.assertEqual(env["payload"] % 512, 0)

    def test_unfitted_occurrence_is_reported_not_guessed(self):
        plan = make_plan(8, 16)
        out, rec = pac.rewrite(plan, target(40, 40), pac.RULES)
        self.assertEqual([(u["word"], u["occurrence"]) for u in rec["unfitted"]],
                         [("DPU+0x030", 2), ("DPU_RDMA+0x054", 1)])
        # the instance-1 addend IS fitted, the instance-2 addend keeps the plan's value
        got = words_by_name(out)
        self.assertEqual(got["DPU+0x030"], [0x06666C00, 0, 0x06664A00])
        self.assertEqual(got["DPU_RDMA+0x054"], [0x06666C00, 0x06664A00])


class SelfCheckTests(unittest.TestCase):
    def _run(self, plan_path, out_path, ic, oc, extra=()):
        cmd = [sys.executable, TOOL, "--plan", plan_path, "--ih", "18", "--iw", "16",
               "--ic", str(ic), "--oc", str(oc), "--k", "3", "--s", "1", "--p", "1",
               "--self-check"] + list(extra)
        if out_path:
            cmd += ["--out", out_path]
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_self_check_accepts_a_consistent_plan(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.json")
            with open(src, "w") as f:
                json.dump(make_plan(8, 16), f)
            r = self._run(src, os.path.join(d, "out.json"), 64, 128)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("self-check", r.stdout)

    def test_self_check_rejects_a_plan_that_disagrees(self):
        plan = make_plan(8, 16)
        out, _rec = pac.rewrite(plan, target(64, 128), pac.RULES)
        out["trace"][0]["words"][25] = 0x1234          # CNA+0x084, should be 0x1200
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "w") as f:
                json.dump(out, f)
            r = self._run(bad, None, 64, 128)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("SELF-CHECK FAILED", r.stdout)
            self.assertIn("CNA+0x084", r.stdout)

    def test_self_check_rejects_a_wrong_channel_declaration(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "w") as f:
                json.dump(make_plan(8, 16), f)
            r = self._run(bad, None, 8, 32)            # the plan still declares oc=16
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("plan declares oc=16", r.stdout)

    def test_strict_unfitted_fails_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.json")
            with open(src, "w") as f:
                json.dump(make_plan(8, 16), f)
            r = self._run(src, os.path.join(d, "out.json"), 40, 40, ["--strict-unfitted"])
            self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertIn("WARNING", r.stdout)


class FittedDomainTests(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(FITTED_TRACE), "fitted-geometry trace not on disk")
    def test_fitted_geometry_is_rewritten_byte_for_byte(self):
        with open(FITTED_TRACE, "rb") as f:
            raw = f.read()
        plan = json.loads(raw)
        out, rec = pac.rewrite(plan, target(8, 16), pac.RULES)
        self.assertEqual(rec["n_rewritten"], 0)
        self.assertEqual(out["trace"], plan["trace"])
        # json.dump(indent=1) round-trips the input, so "unchanged" is a byte-level claim:
        # the output minus the added "rewrite" record is the input file, byte for byte.
        self.assertEqual(raw, json.dumps(plan, indent=1).encode())
        self.assertEqual(raw, json.dumps(out, indent=1).encode())
        self.assertEqual([(u["word"], u["occurrence"]) for u in rec["unfitted"]],
                         [("DPU+0x030", 3), ("DPU_RDMA+0x054", 3)])

    def test_synthetic_fitted_geometry_is_unchanged(self):
        plan = make_plan(8, 16)
        out, rec = pac.rewrite(plan, target(8, 16), pac.RULES)
        self.assertEqual(rec["n_rewritten"], 0)
        self.assertEqual(out["trace"], plan["trace"])


if __name__ == "__main__":
    unittest.main()
