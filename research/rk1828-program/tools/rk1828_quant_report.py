#!/usr/bin/env python3
"""Offline summary/manifest builder for the 2026-12-20 quantization feasibility archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "results/2026-12-20-moe-quant-offline"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(root: Path) -> dict:
    r = json.loads((root / "runs/quant_compile/result.json").read_text(encoding="utf-8"))
    matrix = {}
    for shape, variants in r.get("matrix", {}).items():
        matrix[shape] = {}
        for vname, v in variants.items():
            matrix[shape][vname] = {
                "task_weight_payload_bytes": v["task_weight_payload_bytes"],
                "weight_file_bytes": v["weight_file_bytes"],
                "rknn_bytes": v["rknn_bytes"],
                "command_size": v["command_size"],
                "internal_size": v["internal_size"],
                "io": v["io"],
                "rknn_sha256": v["rknn_sha256"],
                "weight_sha256": v["weight_file_sha256"],
                "compile_wall_s": v["compile_wall_s"],
                "prefix_trace": v.get("prefix_trace"),
            }
    return {
        "schema": "rk1828-quant-feasibility-offline-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary_by": "tools/rk1828_quant_report.py",
        "ok": bool(r.get("ok")),
        "device_calls": 0,
        "toolkit": r.get("toolkit"),
        "scope": r.get("scope"),
        "shapes": r.get("shapes"),
        "variants": r.get("variants"),
        "matrix": matrix,
        "projections": r.get("projections"),
        "notes": [
            "toolkit 1.2.0 public config supports w4a16 and w8a8 for these MatMul shapes",
            "w4a16 keeps float16 input/output and the same 126976-byte command size; "
            "observed trace prefix differs only in CNA/CORE/DPU words (3 groups) plus metadata pointers",
            "w8a8 changes IO to int8, internal/output plan size, and a larger set of CNA/CORE/DPU/RDMA words",
            "footprints are weight-payload projections from compile output; no accuracy/device check",
        ],
    }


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
        path = root / "analysis/quant_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                        encoding="utf-8")
        print(json.dumps({"summary": str(path), "ok": s["ok"]}))
    m = write_manifest(root)
    print(json.dumps({"manifest": str(root / "manifest.json"), "file_count": m["file_count"]}))


if __name__ == "__main__":
    main()
