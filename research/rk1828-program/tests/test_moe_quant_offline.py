#!/usr/bin/env python3
"""Offline validation for the 2026-12-20 quantization feasibility archive."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_quant_report as RPT  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-quant-offline"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "runs/quant_compile/result.json").exists(),
                     "quant offline archive not present")
class QuantOfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = _load("runs/quant_compile/result.json")
        cls.summary = _load("analysis/quant_summary.json")

    def test_matrix_sizes_and_io(self):
        r = self.r
        self.assertTrue(r["ok"])
        self.assertEqual(r["device_calls"], 0)
        m = r["matrix"]
        self.assertEqual(set(m), {"up_gate_8x2048x512", "down_8x512x2048"})
        for shape, variants in m.items():
            self.assertEqual(set(variants), {"fp16", "w4a16_g32", "w4a16_g128", "w8a8"})
            self.assertEqual(variants["fp16"]["task_weight_payload_bytes"], 2097152)
            self.assertEqual(variants["w4a16_g32"]["task_weight_payload_bytes"], 606208)
            self.assertEqual(variants["w4a16_g128"]["task_weight_payload_bytes"], 544768)
            expected_w8 = 1052160 if shape.startswith("up") else 1062912
            self.assertEqual(variants["w8a8"]["task_weight_payload_bytes"], expected_w8)
            for v in ("fp16", "w4a16_g32", "w4a16_g128"):
                self.assertEqual([x["qtype"] for x in variants[v]["io"]],
                                 ["float16", "float16"])
            self.assertEqual([x["qtype"] for x in variants["w8a8"]["io"]],
                             ["int8", "int8"])
            self.assertEqual(variants["fp16"]["command_size"], 126976)
            self.assertEqual(variants["w4a16_g32"]["command_size"], 126976)
            self.assertEqual(variants["w4a16_g32"]["internal_size"],
                             variants["fp16"]["internal_size"])
            self.assertLess(variants["w8a8"]["internal_size"],
                            variants["fp16"]["internal_size"])
        up = m["up_gate_8x2048x512"]
        self.assertEqual(up["w4a16_g32"]["prefix_trace"]["group_diffs_count"], 3)
        self.assertEqual(up["w4a16_g128"]["prefix_trace"]["group_diffs_count"], 3)

    def test_projections(self):
        p = self.r["projections"]
        self.assertEqual(p["fp16"]["expert_3_matrices_bytes"], 6291456)
        self.assertEqual(p["w4a16_g32"]["expert_3_matrices_bytes"], 1818624)
        self.assertEqual(p["w4a16_g128"]["expert_3_matrices_bytes"], 1634304)
        self.assertEqual(p["w8a8"]["expert_3_matrices_bytes"], 3167232)
        self.assertAlmostEqual(p["fp16"]["expert_3_matrices_mib"], 6.0)
        self.assertAlmostEqual(p["w4a16_g32"]["pct_of_fp16_expert"], 28.91, places=2)
        self.assertAlmostEqual(p["w4a16_g128"]["pct_of_fp16_expert"], 25.98, places=2)
        self.assertAlmostEqual(p["w8a8"]["pct_of_fp16_expert"], 50.34, places=2)
        self.assertAlmostEqual(p["fp16"]["three_layers_768_experts_mib"], 4608.0)
        self.assertAlmostEqual(p["w4a16_g32"]["three_layers_768_experts_mib"], 1332.0)
        self.assertAlmostEqual(p["w4a16_g128"]["three_layers_768_experts_mib"], 1197.0)
        self.assertAlmostEqual(p["w8a8"]["three_layers_768_experts_mib"], 2319.75)
        for v in ("w4a16_g32", "w4a16_g128", "w8a8"):
            self.assertLess(p[v]["three_layers_768_experts_mib"], 0.5 * 5051.8)
        self.assertEqual(p["fp16"]["approx_max_layers_in_heap_no_overhead"], 3)
        self.assertGreaterEqual(p["w4a16_g32"]["approx_max_layers_in_heap_no_overhead"], 10)

    def test_artifacts_and_report_manifest(self):
        rebuilt = RPT.build(ARCH)
        self.assertTrue(rebuilt["ok"])
        self.assertEqual(rebuilt["projections"]["w4a16_g32"]["expert_3_matrices_bytes"], 1818624)
        self.assertEqual(rebuilt["matrix"]["up_gate_8x2048x512"]["w4a16_g32"]
                         ["task_weight_payload_bytes"], 606208)
        for name in ("README.md", "DECISION.md", "analysis/quant_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreater(man["file_count"], 20)
        for rel in ("README.md", "DECISION.md", "analysis/quant_summary.json",
                    "runs/quant_compile/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)


if __name__ == "__main__":
    unittest.main()
