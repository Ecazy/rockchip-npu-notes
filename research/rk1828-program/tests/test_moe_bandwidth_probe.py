#!/usr/bin/env python3
"""Offline validation for the 2026-12-20 bandwidth probe archive."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_bandwidth_report as RPT  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-bandwidth-probe"


def _load(rel: str) -> dict:
    return json.loads((ARCH / rel).read_text(encoding="utf-8"))


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "runs/bandwidth_probe/result.json").exists(),
                     "bandwidth probe archive not present")
class BandwidthProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = _load("runs/bandwidth_probe/result.json")
        cls.summary = _load("analysis/bandwidth_summary.json")

    def test_run_health_cleanup_and_link(self):
        r = self.r
        self.assertTrue(r["ok"])
        self.assertIsNone(r.get("failure_class"))
        self.assertTrue(r["leak_ok"])
        self.assertTrue(r["err_event_zero"])
        self.assertEqual(r["free_errors"], [])
        self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(r["pcie_link"]["current_link_speed"], "5.0 GT/s PCIe")
        self.assertEqual(r["pcie_link"]["current_link_width"], "1")
        self.assertEqual(r["target_bytes"], 6 * 1024 * 1024)
        self.assertTrue(r["verify_direct_6mib_write"]["ok"])
        self.assertTrue(r["verify_after_chunk_sweep"]["ok"])
        self.assertTrue(r["direct_read_6mib_single"]["verify_ok"])
        self.assertTrue(r["direct_read_6mib_2mib_chunks"]["verify_ok"])
        self.assertEqual(r["leak_bytes_banks_decoded"], {str(b): 0 for b in range(8)})

    def test_phase_decomposition(self):
        r = self.r
        d = r["direct_6mib_single"]
        self.assertAlmostEqual(d["xfer_ioctl_ms"]["median"], 15.768, places=2)
        self.assertAlmostEqual(d["host_copy_ms"]["median"], 1.155, places=2)
        self.assertLess(d["cache_flush_ms"]["median"], 0.1)
        self.assertAlmostEqual(d["total_ms"]["median"], 16.941, places=2)
        self.assertAlmostEqual(d["xfer_only_mbps"], 398.99, places=1)
        self.assertAlmostEqual(d["effective_mbps"], 371.38, places=1)
        self.assertAlmostEqual(r["wrapper_raw_dma_write_6mib_ms"]["median"], 19.100, places=2)
        self.assertAlmostEqual(r["c_lib_dma_write_only_6mib_ms"]["median"], 17.784, places=2)
        # xfer is >90% of direct single total; link efficiency near practical ceiling
        self.assertGreater(d["xfer_ioctl_ms"]["median"] / d["total_ms"]["median"], 0.90)
        self.assertGreater(d["xfer_only_mbps"], 390.0)
        self.assertLess(d["xfer_only_mbps"], 500.0)
        self.assertAlmostEqual(r["direct_read_6mib_single"]["effective_mbps"], 459.96, places=1)
        self.assertAlmostEqual(r["direct_read_6mib_2mib_chunks"]["effective_mbps"], 456.87, places=1)

    def test_chunk_sweep(self):
        sw = self.r["chunk_sweep"]
        exp_chunks = {"4096": 1536, "65536": 96, "262144": 24, "1048576": 6,
                      "2097152": 3, "3145728": 2, "6291456": 1}
        self.assertEqual(set(sw), set(exp_chunks))
        for k, n in exp_chunks.items():
            v = sw[k]
            self.assertEqual(v["chunks_per_6mib"], n, k)
            self.assertEqual(v["total_ms"]["n"], 4, k)
            self.assertEqual(v["xfer_ioctl_ms"]["n"], 4, k)
            self.assertTrue(v["total_ms"]["min"] > 0, k)
        self.assertLess(sw["4096"]["effective_mbps"], 250.0)
        self.assertGreater(sw["65536"]["effective_mbps"], 380.0)
        self.assertGreater(sw["6291456"]["xfer_only_mbps"], 390.0)
        # best effective chunk is far below theoretical 500 MB/s link rate
        self.assertLess(max(v["effective_mbps"] for v in sw.values()), 450.0)

    def test_report_manifest_and_docs(self):
        rebuilt = RPT.build(ARCH)
        self.assertTrue(rebuilt["ok"])
        self.assertEqual(rebuilt["pcie_link"], self.r["pcie_link"])
        self.assertEqual(rebuilt["direct_6mib_single"]["xfer_only_mbps"],
                         self.r["direct_6mib_single"]["xfer_only_mbps"])
        for name in ("README.md", "DECISION.md", "PREDICTION.md",
                     "analysis/bandwidth_summary.json", "manifest.json"):
            self.assertTrue((ARCH / name).exists(), name)
        man = _load("manifest.json")
        self.assertGreaterEqual(man["file_count"], 12)
        for rel in ("README.md", "DECISION.md", "PREDICTION.md",
                    "analysis/bandwidth_summary.json", "runs/bandwidth_probe/result.json"):
            self.assertIn(rel, man["files"])
            self.assertEqual(_sha(ARCH / rel), man["files"][rel]["sha256"], rel)


if __name__ == "__main__":
    unittest.main()
