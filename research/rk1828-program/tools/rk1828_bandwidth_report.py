#!/usr/bin/env python3
"""Offline summary/manifest builder for the 2026-12-20 bandwidth probe archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "results/2026-12-20-moe-bandwidth-probe"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def build(root: Path) -> dict:
    r = _read(root, "runs/bandwidth_probe/result.json")
    sweep = {}
    for cs, v in r.get("chunk_sweep", {}).items():
        sweep[cs] = {
            "chunk_bytes": v["chunk_bytes"],
            "chunks_per_6mib": v["chunks_per_6mib"],
            "host_copy_ms_median": v["host_copy_ms"]["median"],
            "cache_flush_ms_median": v["cache_flush_ms"]["median"],
            "xfer_ioctl_ms_median": v["xfer_ioctl_ms"]["median"],
            "total_ms_median": v["total_ms"]["median"],
            "effective_mbps": v["effective_mbps"],
            "xfer_only_mbps": v["xfer_only_mbps"],
        }
    summary = {
        "schema": "rk1828-bandwidth-probe-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary_by": "tools/rk1828_bandwidth_report.py",
        "stock_fw_sha256": "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5",
        "ok": bool(r.get("ok")),
        "failure_class": r.get("failure_class"),
        "pcie_link": r.get("pcie_link"),
        "target_bytes": r.get("target_bytes"),
        "payload": r.get("payload"),
        "wrapper_create_buffer_ms": r.get("wrapper_create_buffer_ms", {}).get("median"),
        "wrapper_raw_dma_write_6mib_ms": r.get("wrapper_raw_dma_write_6mib_ms", {}).get("median"),
        "c_lib_dma_write_only_6mib_ms": r.get("c_lib_dma_write_only_6mib_ms", {}).get("median"),
        "host_copy_bytearray_6mib_ms": r.get("host_copy_bytearray_6mib_ms", {}).get("median"),
        "direct_6mib_single": {
            k: (v.get("median") if isinstance(v, dict) else v)
            for k, v in (r.get("direct_6mib_single") or {}).items()
        },
        "direct_read_6mib_single": r.get("direct_read_6mib_single"),
        "direct_read_6mib_2mib_chunks": r.get("direct_read_6mib_2mib_chunks"),
        "chunk_sweep": sweep,
        "verify_direct_6mib_write": r.get("verify_direct_6mib_write"),
        "verify_after_chunk_sweep": r.get("verify_after_chunk_sweep"),
        "leak_ok": r.get("leak_ok"),
        "leak_bytes_banks_decoded": r.get("leak_bytes_banks_decoded"),
        "err_event_zero": r.get("err_event_zero"),
        "health_timing": r.get("health_timing"),
        "free_errors": r.get("free_errors"),
        "interpretation": {
            "link_theoretical_mbps_gen2x1": 500.0,
            "single_6mib_xfer_only_mbps": (r.get("direct_6mib_single") or {}).get("xfer_only_mbps"),
            "single_6mib_xfer_only_pct_of_link": round(
                100.0 * ((r.get("direct_6mib_single") or {}).get("xfer_only_mbps") or 0) / 500.0, 2),
            "read_6mib_mbps": (r.get("direct_read_6mib_single") or {}).get("effective_mbps"),
            "host_copy_fraction_of_single_total_pct": round(
                100.0 * ((r.get("direct_6mib_single") or {}).get("host_copy_ms", {}).get("median", 0) or 0)
                / ((r.get("direct_6mib_single") or {}).get("total_ms", {}).get("median", 1) or 1), 2),
            "best_chunk_effective_mbps": max((v["effective_mbps"] for v in sweep.values()), default=None),
            "worst_chunk_effective_mbps": min((v["effective_mbps"] for v in sweep.values()), default=None),
            "note": "6 MiB upload is dominated by blocking DMA xfer time (~15.8 ms, ~399 MB/s) "
                    "against a PCIe Gen2 x1 link rated 500 MB/s raw. Host copy ~1.2 ms, cache flush "
                    "~0.01 ms; wrapper/chunk choices add up to ~2-3 ms. Software tuning can only "
                    "recover a small fraction; reducing bytes is the major lever.",
        },
    }
    return summary


def write_manifest(root: Path) -> dict:
    files = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(root).as_posix()
        files[rel] = {"bytes": p.stat().st_size, "sha256": _sha_file(p)}
    man = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "file_count": len(files), "files": files}
    (root / "manifest.json").write_text(
        json.dumps(man, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    root = a.root.resolve()
    if not a.manifest_only:
        s = build(root)
        path = root / "analysis/bandwidth_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                        encoding="utf-8")
        print(json.dumps({"summary": str(path), "ok": s["ok"]}))
    m = write_manifest(root)
    print(json.dumps({"manifest": str(root / "manifest.json"), "file_count": m["file_count"]}))


if __name__ == "__main__":
    main()
