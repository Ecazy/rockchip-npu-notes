#!/usr/bin/env python3
"""Regression for the config retarget tool (reviewer R44 P2-3 and the E30 methodology).

Three things are pinned here:

1. **Block windows.**  `DDMA` sits at 0xFFF02400 and the CORE block starts at 0xFFF03000.
   With a 0x1000 window DDMA swallowed CORE, so 0xFFF03024 was reported as "DDMA+0xc24"
   although it is `CORE+0x024` -- i.e. the `CORE w1 = (oh-1)<<16 | (ow-1)` field of the
   field map.  A spec that "freezes" the wrong name freezes the wrong attribution.
   `--legacy-blocks` keeps the old naming so already-frozen specs still replay.

2. **src/addend words.**  Some trace words carry `src = {slot, addend}` provenance and the
   emitter recomputes `exec_params[slot] + addend`, IGNORING the literal value.  A retarget
   that only rewrites `value` is silently a no-op on the device (E30c's first build was
   rejected by the write-stream self-check for exactly this).

3. **Self-consistency.**  Retargeting a template onto its own geometry must change nothing,
   and every formula must reproduce the template's own value.
"""
import json
import os
import sys
import tempfile
import unittest

def _find_root() -> str:
    """Locate the program root regardless of the CWD / discovery top-level dir."""
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, "tools", "rk1828_cfg_retarget.py")):
            return d
        d = os.path.dirname(d)
    raise RuntimeError("cannot locate the rk1828-program root from %r" % __file__)


ROOT = _find_root()
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_cfg_retarget as cr      # noqa: E402

SPEC = os.path.join(ROOT, "results", "2026-11-24-minconv", "e30-blind", "spec-16x14-v4.json")


class BlockWindowTests(unittest.TestCase):
    def tearDown(self):
        cr._LEGACY["on"] = False

    def test_core_is_not_swallowed_by_ddma(self):
        self.assertEqual(cr.name_of(0xFFF03024), "CORE+0x024")
        self.assertEqual(cr.name_of(0xFFF03020), "CORE+0x020")
        self.assertEqual(cr.addr_of("CORE+0x024"), 0xFFF03024)

    def test_ddma_window_is_its_own(self):
        self.assertEqual(cr.name_of(0xFFF02404), "DDMA+0x004")
        self.assertEqual(cr.name_of(0xFFF0244C), "DDMA+0x04c")

    def test_legacy_naming_still_replays_frozen_specs(self):
        cr._LEGACY["on"] = True
        self.assertEqual(cr.name_of(0xFFF03024), "DDMA+0xc24")

    def test_other_blocks_unchanged(self):
        self.assertEqual(cr.name_of(0xFFF04030), "DPU+0x030")
        self.assertEqual(cr.name_of(0xFFF05030), "DPU_RDMA+0x030")
        self.assertEqual(cr.name_of(0xFFF01038), "CNA+0x038")

    def test_round_trip(self):
        for addr in (0xFFF03024, 0xFFF02404, 0xFFF04030, 0xFFF05054):
            self.assertEqual(cr.addr_of(cr.name_of(addr)), addr)


class EvaluatorTests(unittest.TestCase):
    def test_geometry_env_derives_output_size(self):
        env = cr.geometry_env({"ih": 16, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})
        self.assertEqual((env["oh"], env["ow"], env["N"]), (16, 14, 224))

    def test_factor_pair_is_most_balanced(self):
        self.assertEqual(cr.evaluate("fac_a(18)", {}), 3)
        self.assertEqual(cr.evaluate("fac_b(18)", {}), 6)
        self.assertEqual(cr.evaluate("fac_b(14)", {}), 7)
        self.assertEqual(cr.evaluate("fac_b(9)", {}), 3)

    def test_unknown_name_rejected(self):
        with self.assertRaises(cr.SpecError):
            cr.evaluate("ih * nope", {"ih": 16})

    def test_calls_outside_whitelist_rejected(self):
        with self.assertRaises(cr.SpecError):
            cr.evaluate("__import__('os')", {})


class SpecFileTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.load(open(SPEC))

    def test_v4_spec_self_consistent(self):
        """Retarget onto the template's own geometry: no word may change."""
        spec = dict(self.spec)
        spec["target_geometry"] = spec["template_geometry"]
        trace = json.load(open(cr.resolve_path(self.spec["template_trace"])))
        _, rec = cr.retarget(trace, spec)
        self.assertEqual(rec["n_diff"], 0)

    def test_v4_spec_retargets_the_expected_words(self):
        trace = json.load(open(cr.resolve_path(self.spec["template_trace"])))
        _, rec = cr.retarget(trace, self.spec)
        words = {d["word"] for d in rec["diff"]}
        self.assertIn("CORE+0x024", words)          # the field renamed by R44 P2-3
        self.assertNotIn("DDMA+0xc24", words)
        # 19 distinct words; several occur in more than one instance -> 25 writes change
        self.assertEqual(len(words), 19)
        self.assertEqual(rec["n_diff"], 25)

    def test_src_words_have_their_addend_moved(self):
        """A `src` word must not be retargeted by rewriting `value` alone."""
        trace = json.load(open(cr.resolve_path(self.spec["template_trace"])))
        out, rec = cr.retarget(trace, self.spec)
        moved = [d for d in rec["diff"] if "src_addend" in d]
        self.assertTrue(moved, "expected at least one src/addend word in this spec")
        for d in moved:
            before = int(d["before"], 16)
            after = int(d["after"], 16)
            add_before = int(d["src_addend"]["before"], 16)
            add_after = int(d["src_addend"]["after"], 16)
            self.assertEqual((add_after - add_before) & 0xFFFFFFFF,
                             (after - before) & 0xFFFFFFFF)

    def test_missing_word_is_refused(self):
        spec = json.loads(json.dumps(self.spec))
        spec["formula_words"].append({"word": "CORE+0x3fc", "name": "bogus",
                                      "expr": "N", "occ": "all"})
        trace = json.load(open(cr.resolve_path(spec["template_trace"])))
        with self.assertRaises(cr.SpecError):
            cr.retarget(trace, spec)

    def test_wrong_formula_is_refused_by_the_template_check(self):
        spec = json.loads(json.dumps(self.spec))
        for e in spec["formula_words"]:
            if e["word"] == "CNA+0x030":
                e["expr"] = "iw + 1"          # does not reproduce the template
        trace = json.load(open(cr.resolve_path(spec["template_trace"])))
        with self.assertRaises(cr.SpecError):
            cr.retarget(trace, spec)


class ComparePlansTests(unittest.TestCase):
    """R56 P2: `src` must be compared per FLATTENED write, not per raw event."""

    def test_burst_vs_scalars_with_src_is_not_silently_equal(self):
        gen = {"trace": [{"kind": "v", "addr": 0xFFF04010, "words": [0x11, 0x22]}]}
        ref = {"trace": [{"kind": "w", "addr": 0xFFF04010, "value": 0x11},
                         {"kind": "w", "addr": 0xFFF04014, "value": 0x22,
                          "src": {"slot": "internal_addr", "addend": 4}}]}
        diffs = cr.compare_plans(gen, ref)
        kinds = {d["kind"] for d in diffs}
        self.assertIn("src", kinds, "a runtime-address binding must not be dropped")
        self.assertIn("grouping", kinds, "burst-vs-scalar layout differences must be flagged")

    def test_identical_plans_have_no_differences(self):
        t = {"trace": [{"kind": "v", "addr": 0xFFF04010, "words": [1, 2]},
                       {"kind": "w", "addr": 0xFFF02404, "value": 7,
                        "src": {"slot": "const_addr", "addend": 8}}]}
        self.assertEqual(cr.compare_plans(t, json.loads(json.dumps(t))), [])

    def test_src_addend_difference_is_reported(self):
        a = {"trace": [{"kind": "w", "addr": 0xFFF02404, "value": 7,
                        "src": {"slot": "const_addr", "addend": 8}}]}
        b = {"trace": [{"kind": "w", "addr": 0xFFF02404, "value": 7,
                        "src": {"slot": "const_addr", "addend": 12}}]}
        diffs = cr.compare_plans(a, b)
        self.assertEqual([d["kind"] for d in diffs], ["src"])

    def test_value_and_address_differences_are_reported(self):
        a = {"trace": [{"kind": "w", "addr": 0xFFF02404, "value": 7}]}
        b = {"trace": [{"kind": "w", "addr": 0xFFF02408, "value": 9}]}
        kinds = {d["kind"] for d in cr.compare_plans(a, b)}
        self.assertEqual(kinds, {"addr", "value"})


if __name__ == "__main__":
    unittest.main()
