#!/usr/bin/env python3
"""Offline checks for Stage-E 256-expert routes/dispatch and cross-core exchange config."""
import json, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_exchange as EX  # noqa: E402

E = ROOT / "results/2026-12-19-moe-stage-e"

@unittest.skipUnless((E / "prepare_manifest.json").exists(), "Stage-E archive not prepared")
class FullStageTests(unittest.TestCase):
    def test_full_coverage_routes_and_dispatch(self):
        m = json.loads((E / "prepare_manifest.json").read_text())
        self.assertEqual(len(m["experts"]), 256)
        for name in ("E_T32_coverage", "E_T128_coverage"):
            d = E / "routes" / name
            X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
            plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MF.FULL_RESIDENT_BY_CORE)
            self.assertEqual(plan["rows"], X.shape[0] * 8)
            experts = {int(t["expert"]) for t in plan["tasks"].values()}
            self.assertEqual(experts, set(range(256)))
            self.assertEqual(len(plan["rounds"]), 64 if name == "E_T32_coverage" else 64)
            for r in plan["rounds"]:
                self.assertEqual(r["active_cores"], [0, 1, 2, 3])
        d = E / "routes/E_T32_coverage"
        X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
        counts = np.bincount(ids.reshape(-1), minlength=256)
        self.assertTrue(np.all(counts == 1))

    def test_skew_and_boundary_empty_core_skipping(self):
        d = E / "routes/skew_T4_all_core0"
        X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
        plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MF.FULL_RESIDENT_BY_CORE)
        self.assertTrue(all(r["active_cores"] == [0] for r in plan["rounds"]))
        self.assertEqual(len(plan["rounds"]), 8)
        d = E / "routes/boundary_T1"
        X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
        plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MF.FULL_RESIDENT_BY_CORE)
        self.assertEqual([r["active_cores"] for r in plan["rounds"]], [[0, 1, 2, 3], [1, 2, 3], [3]])

    def test_cross_core_axi_fields(self):
        # RCCL remote-read mode: only RD_DPU=3 + DPURD=1 + ADDR1.
        v = EX.cross_axi_values(0, 1, "read")
        self.assertEqual(v["axi_sel"], 0x2ABA4)
        self.assertEqual(v["addr_sel"], 0x00001000)
        self.assertEqual(v["addr1"], 0x04000000)
        self.assertEqual(v["addr2"], 0x04400000)
        # RCCL remote-write mode: only WR_DPU=3 + DPUWR=2 + ADDR2.
        v = EX.cross_axi_values(0, 1, "write")
        self.assertEqual(v["axi_sel"], 0x2EAA4)
        self.assertEqual(v["addr_sel"], 0x02000000)
        # Simultaneous RD+WR extended path is retained only as failure control.
        v = EX.cross_axi_values(3, 2, "both")
        self.assertEqual(v["axi_sel"], 0x2EBA4)
        self.assertEqual(v["addr_sel"], 0x02001000)
        self.assertEqual(v["addr1"], 0x04000000 + (3 << 22))
        self.assertEqual(v["addr2"], 0x04000000 + (2 << 22))
        with self.assertRaises(ValueError):
            EX.cross_axi_values(0, 1, "bogus")

if __name__ == "__main__":
    unittest.main()
