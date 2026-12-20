#!/usr/bin/env python3
"""Offline tests for Stage-D dispatch/grouping/weighted combine and fault injection."""
import copy
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402

D_ROOT = Path(ROOT) / "results/2026-12-19-moe-stage-d"


@unittest.skipUnless((D_ROOT / "prepare_manifest.json").exists(), "Stage-D archive not prepared")
class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.root = D_ROOT
        self.budget = json.loads((self.root / "budget/frozen_budget.json").read_text())
        self.atol = self.budget["expert_F"]["atol"]
        self.rtol = self.budget["expert_F"]["rtol"]

    def _route(self, name):
        d = self.root / "routes" / name
        return (np.load(d / "X.npy"), np.load(d / "ids.npy"), np.load(d / "alpha.npy"),
                np.load(d / "reference/slot_F.npy"), np.load(d / "reference/fused_fp32.npy"))

    def _fake_task_outputs(self, plan, slot_F):
        outs = {}
        for tid, task in plan["tasks"].items():
            rows = []
            for rec in task["rows"]:
                rows.append(slot_F[int(rec["token"]), int(rec["slot"])].astype(np.float32))
            outs[tid] = np.asarray(rows, dtype=np.float16).astype(np.float32)
        return outs

    def test_routes_and_dispatch_cover_every_token_slot_once(self):
        for name in ("T1_basic", "T4_rotation", "T8_rotation"):
            with self.subTest(route=name):
                X, ids, alpha, slot_ref, fused_ref = self._route(name)
                T = X.shape[0]
                self.assertEqual(ids.shape, (T, 8))
                self.assertEqual(alpha.shape, (T, 8))
                self.assertTrue(np.allclose(alpha.astype(np.float64).sum(axis=1), 1.0, atol=1e-5))
                for t in range(T):
                    self.assertEqual(len(set(ids[t].tolist())), 8)
                plan = MD.dispatch_plan(X, ids, alpha)
                self.assertEqual(plan["rows"], 8 * T)
                seen = set()
                for tid, task in plan["tasks"].items():
                    self.assertGreaterEqual(task["valid_rows"], 1)
                    self.assertLessEqual(task["valid_rows"], 8)
                    for rec in task["rows"]:
                        key = (int(rec["token"]), int(rec["slot"]))
                        self.assertNotIn(key, seen)
                        seen.add(key)
                        self.assertEqual(rec["expert"], int(ids[key]))
                        self.assertEqual(rec["core"], int(ids[key]) // 64)
                self.assertEqual(len(seen), 8 * T)
                self.assertEqual(len(plan["rounds"]), 2)
                for r in plan["rounds"]:
                    self.assertEqual(r["active_cores"], [0, 1, 2, 3])
                # Independent reference slot map agrees with ids and route spec.
                shift_mul = 0 if name == "T1_basic" else (2 if name == "T4_rotation" else 1)
                for t in range(T):
                    for s in range(8):
                        exp = MD.TOP8_BASE[s] if name == "T1_basic" else MD.TOP8_BASE[(s + shift_mul * t) % 8]
                        self.assertEqual(int(ids[t, s]), exp)
                fused = MD.combine_fp32(slot_ref, alpha)
                self.assertTrue(np.allclose(fused, fused_ref, atol=1e-6, rtol=1e-6))

    def test_assemble_verify_and_fusion_pass_on_reference_like_outputs(self):
        X, ids, alpha, slot_ref, fused_ref = self._route("T8_rotation")
        plan = MD.dispatch_plan(X, ids, alpha)
        # Use exact FP16-rounded slot outputs (as device would return) to test mapping and combine.
        task_outputs = {}
        for tid, task in plan["tasks"].items():
            task_outputs[tid] = np.asarray(
                [slot_ref[r["token"], r["slot"]].astype(np.float16) for r in task["rows"]],
                dtype=np.float16)
        assembled = MD.assemble_slot_outputs(plan, task_outputs)
        self.assertEqual(assembled["coverage_count"], 64)
        v = MD.verify_unfused_outputs(assembled["slot_F"], slot_ref, atol=self.atol, rtol=self.rtol)
        self.assertTrue(v["ok"], v["errors"][:2])
        Y32 = MD.combine_fp32(assembled["slot_F"], alpha)
        f = MD.verify_fusion_with_ref_slots(
            Y32, assembled["slot_F"], alpha, fused_ref, slot_ref,
            fp32_vs_fp64_atol=self.budget["fusion"]["fp32_vs_fp64_device_outputs_atol"],
            fp32_vs_fp64_rtol=self.budget["fusion"]["fp32_vs_fp64_device_outputs_rtol"],
            expert_F_atol=self.atol, expert_F_rtol=self.rtol)
        self.assertTrue(f["ok"], f)

    def test_synchronized_expert_id_and_weight_permutation_preserves_result(self):
        rdir = self.root / "routes/T8_rotation"
        X = np.load(rdir / "X.npy")
        ids = np.load(rdir / "ids.npy")
        alpha = np.load(rdir / "alpha.npy")
        ref = rdir / "reference"
        base = MD.TOP8_BASE
        perm = {e: base[(i + 3) % 8] for i, e in enumerate(base)}
        inv = {v: k for k, v in perm.items()}
        per_expert = {int(e): np.load(ref / f"expert{e}_F.npy") for e in base}
        # New weights W'[perm[e]] = W[e] (simulated via F' arrays), ids' = perm[ids].
        Fp = {perm[e]: arr for e, arr in per_expert.items()}
        T, K = ids.shape
        ids2 = np.vectorize(lambda e: perm[int(e)])(ids).astype(np.int32)
        slots2 = np.zeros((T, K, 2048), dtype=np.float32)
        for t in range(T):
            for s in range(K):
                slots2[t, s] = Fp[int(ids2[t, s])][t]
        slots1 = np.load(ref / "slot_F.npy")
        self.assertTrue(np.array_equal(slots1, slots2))
        plan1 = MD.dispatch_plan(X, ids, alpha)
        plan2 = MD.dispatch_plan(X, ids2, alpha)
        self.assertEqual(len(plan1["tasks"]), len(plan2["tasks"]))
        Y1 = MD.combine_fp32(slots1, alpha)
        Y2 = MD.combine_fp32(slots2, alpha)
        self.assertTrue(np.array_equal(Y1, Y2))

    def test_fault_injection_rejects_missing_duplicate_bounds_core_expert_and_stale(self):
        X, ids, alpha, slot_ref, fused_ref = self._route("T1_basic")
        plan = MD.dispatch_plan(X, ids, alpha)
        outs = self._fake_task_outputs(plan, slot_ref)
        first_tid = next(iter(plan["tasks"]))
        # missing task
        missing = dict(outs); missing.pop(first_tid)
        with self.assertRaises(KeyError):
            MD.assemble_slot_outputs(plan, missing)
        # duplicate token/slot mapping
        pdup = copy.deepcopy(plan)
        tids = list(pdup["tasks"])
        src = pdup["tasks"][tids[0]]["rows"][0]
        pdup["tasks"][tids[1]]["rows"][0].update({"token": src["token"], "slot": src["slot"]})
        with self.assertRaises(ValueError):
            MD.assemble_slot_outputs(pdup, outs)
        # out of range token
        poob = copy.deepcopy(plan)
        poob["tasks"][tids[0]]["rows"][0]["token"] = 99
        with self.assertRaises(ValueError):
            MD.assemble_slot_outputs(poob, outs)
        # wrong core / expert
        pwrong = copy.deepcopy(plan)
        pwrong["tasks"][tids[0]]["core"] = (int(pwrong["tasks"][tids[0]]["core"]) + 1) % 4
        with self.assertRaises(ValueError):
            MD.assemble_slot_outputs(pwrong, outs)
        pwrong2 = copy.deepcopy(plan)
        pwrong2["tasks"][tids[0]]["expert"] = (int(pwrong2["tasks"][tids[0]]["expert"]) + 1) % 256
        with self.assertRaises(ValueError):
            MD.assemble_slot_outputs(pwrong2, outs)
        # wrong weight: corrupted output
        bad = {k: (np.zeros_like(v) if k == first_tid else v) for k, v in outs.items()}
        with self.assertRaises(ValueError):
            MD.assemble_and_verify_unfused(plan, bad, slot_ref, atol=self.atol, rtol=self.rtol)
        # stale output: previous task's output reused for another expert
        stale = dict(outs)
        stale[tids[1]] = np.full_like(outs[tids[1]], 7.0)
        with self.assertRaises(ValueError):
            MD.assemble_and_verify_unfused(plan, stale, slot_ref, atol=self.atol, rtol=self.rtol)

    def test_queue_rounds_skip_empty_cores_and_split_large_groups(self):
        rounds = MD.build_rounds_for_queues({0: ["a1", "a2"], 1: [], 2: ["c1"], 3: []})
        self.assertEqual([r["active_cores"] for r in rounds], [[0, 2], [0]])
        self.assertEqual([r["tasks"] for r in rounds], [["a1", "c1"], ["a2"]])
        # 9 tokens routed to all 8 resident experts -> each expert splits 8+1 rows.
        X = np.zeros((9, 2048), dtype=np.float16)
        ids = np.tile(np.array(MD.TOP8_BASE, dtype=np.int32), (9, 1))
        alpha = np.full((9, 8), 0.125, dtype=np.float32)
        plan = MD.dispatch_plan(X, ids, alpha)
        self.assertEqual(plan["rows"], 72)
        self.assertEqual(len(plan["tasks"]), 16)
        for task in plan["tasks"].values():
            self.assertEqual(task["valid_rows"], 8 if task["block_index"] == 0 else 1)
        self.assertEqual(len(plan["rounds"]), 4)
        self.assertTrue(all(r["active_cores"] == [0, 1, 2, 3] for r in plan["rounds"]))

    def test_route_validation_rejects_bad_routes(self):
        X = np.zeros((2, 2048), dtype=np.float16)
        ids = np.tile(np.array(MD.TOP8_BASE, dtype=np.int32), (2, 1))
        alpha = np.full((2, 8), 0.125, dtype=np.float32)
        MD.validate_route(X, ids, alpha)
        bad = ids.copy(); bad[0, 1] = bad[0, 0]
        with self.assertRaises(ValueError):
            MD.validate_route(X, bad, alpha)
        bad = ids.copy(); bad[0, 0] = 63  # non-resident
        with self.assertRaises(ValueError):
            MD.validate_route(X, bad, alpha)
        bad_a = alpha.copy(); bad_a[0, 0] = -0.1
        with self.assertRaises(ValueError):
            MD.validate_route(X, ids, bad_a)
        bad_a = alpha.copy(); bad_a[0, 0] = np.nan
        with self.assertRaises(ValueError):
            MD.validate_route(X, ids, bad_a)
        bad_a = alpha.copy(); bad_a[0] *= 0.5
        with self.assertRaises(ValueError):
            MD.validate_route(X, ids, bad_a)
        with self.assertRaises(ValueError):
            MD.validate_route(X.astype(np.float32), ids, alpha)


if __name__ == "__main__":
    unittest.main()
