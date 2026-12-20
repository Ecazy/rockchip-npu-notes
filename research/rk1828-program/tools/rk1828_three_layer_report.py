#!/usr/bin/env python3
"""Offline summary/manifest builder for the 2026-12-20 three-layer archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "results/2026-12-20-moe-three-layer"
LAYER2_ROOT_DEFAULT = HERE.parent / "results/2026-12-20-moe-layer2-validation"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8")


def build(root: Path, layer2_root: Path) -> dict:
    r = _read(root / "runs/three_layer_full/result.json")
    prep2 = _read(layer2_root / "stage_e_prepare_manifest.json")
    tmeta = _read(layer2_root / "source/layer2_tensors_meta.json")
    rman = _read(layer2_root / "routes_manifest.json")
    reqs = r.get("requests", [])
    by_layer = {}
    for lay in ("L0", "L1", "L2"):
        qs = [q for q in reqs if q.get("layer_label") == lay]
        vals = []
        for q in qs:
            ver = q.get("verification", {})
            if "final_Y" in ver and ver["final_Y"].get("max_tolerance_ratio") is not None:
                vals.append(float(ver["final_Y"]["max_tolerance_ratio"]))
        by_layer[lay] = {
            "count_including_coverage": len(qs),
            "sublayer_request_count": sum(1 for q in qs if q.get("variant") != "direct_routed_coverage"),
            "all_verification_ok": all(q.get("verification_ok") for q in qs),
            "all_weight_dma_zero": all(q.get("weight_dma_zero_verified") for q in qs),
            "max_final_Y_ratio": max(vals) if vals else None,
            "total_ms_median": (
                sorted(float(q["total_ms"]) for q in qs if q.get("variant") != "direct_routed_coverage")[
                    len([q for q in qs if q.get("variant") != "direct_routed_coverage"]) // 2]
                if any(q.get("variant") != "direct_routed_coverage" for q in qs) else None),
        }
    # repeat consistency of identical route/layer/variant requests (excluding coverage)
    groups = {}
    for q in reqs:
        if q.get("variant") == "direct_routed_coverage":
            continue
        key = (q.get("layer_label"), q.get("route"), q.get("variant"))
        groups.setdefault(key, set()).add(q.get("Y_sha256"))
    counts = {}
    for q in reqs:
        if q.get("variant") == "direct_routed_coverage":
            continue
        key = (q.get("layer_label"), q.get("route"), q.get("variant"))
        counts[key] = counts.get(key, 0) + 1
    repeat_consistent = all(len(v) == 1 for k, v in groups.items() if counts[k] > 1)
    banks = {}
    for b, v in r.get("combined_intervals", {}).get("banks", {}).items():
        banks[b] = {
            "buffer_count": v["buffer_count"],
            "allocated_bytes": v["allocated_bytes"],
            "max_local_end": v["max_local_end"],
            "headroom_to_heap_end": v["headroom_to_heap_end"],
            "overlap_count": v["overlap_count"],
            "layer_counts": v["layer_counts"],
            "kind_counts": v["kind_counts"],
        }
    # task record counts / executed routed experts by layer
    tr = root / "runs/three_layer_full/task_records.jsonl"
    executed = {"L0": set(), "L1": set(), "L2": set()}
    record_counts = {"L0": 0, "L1": 0, "L2": 0}
    if tr.exists():
        with tr.open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                lay = row.get("layer_label")
                if lay in record_counts:
                    record_counts[lay] += 1
                if row.get("kernel") == "routed" and row.get("expert") is not None and lay in executed:
                    executed[lay].add(int(row["expert"]))
    summary = {
        "schema": "rk1828-three-layer-full-residency-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary_by": "tools/rk1828_three_layer_report.py",
        "ok": bool(r.get("ok")),
        "failure_class": r.get("failure_class"),
        "stock_fw_sha256": "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5",
        "layer2_prepare": {
            "experts": len(prep2.get("experts", {})),
            "non_expert_tensors": tmeta.get("count"),
            "non_expert_bytes": tmeta.get("total_bytes"),
            "raw_routed_expert_bytes": 256 * (4 * 1024 * 1024 + 2 * 1024 * 1024),
            "packed_routed_expert_bytes": 256 * 6 * 1024 * 1024,
            "routes": rman.get("routes"),
            "refs_build_ms": rman.get("refs_build_ms"),
            "source": "pinned ModelScope mirror; Layer2 download explicitly authorized by user selection",
        },
        "setup_ms": {
            "L0": r.get("setup_layer0_ms_wall"),
            "L1": r.get("setup_layer1_ms_wall"),
            "L2": r.get("setup_layer2_ms_wall"),
            "total": sum(float(r.get(k) or 0) for k in (
                "setup_layer0_ms_wall", "setup_layer1_ms_wall", "setup_layer2_ms_wall")),
        },
        "placement": r.get("placement"),
        "resident_experts": r.get("resident_experts"),
        "weight_integrity": {
            "L0_readback": r.get("weight_integrity", {}).get("L0_readback"),
            "L1_readback": r.get("weight_integrity", {}).get("L1_readback"),
            "L2_readback": r.get("weight_integrity", {}).get("L2_readback"),
            "total_routed_experts_verified": r.get("weight_integrity", {}).get("total_routed_experts_verified"),
            "total_routed_matrices_verified": r.get("weight_integrity", {}).get("total_routed_matrices_verified"),
            "total_routed_weight_bytes_verified": r.get("weight_integrity", {}).get("total_routed_weight_bytes_verified"),
        },
        "combined_intervals": {
            "ok": r.get("combined_intervals", {}).get("ok"),
            "banks": banks,
            "min_headroom_bank": min(banks.items(), key=lambda kv: kv[1]["headroom_to_heap_end"])[0]
            if banks else None,
            "min_headroom_bytes": min(v["headroom_to_heap_end"] for v in banks.values()) if banks else None,
            "total_headroom_bytes": sum(v["headroom_to_heap_end"] for v in banks.values()) if banks else None,
        },
        "used_delta_bytes_bank": r.get("used_delta_bytes_bank"),
        "request_summary": {
            "total_requests_including_coverage": r.get("request_summary", {}).get("total_requests"),
            "sublayer_requests": sum(v["sublayer_request_count"] for v in by_layer.values()),
            "all_ok": r.get("request_summary", {}).get("all_ok"),
            "all_verification_ok": r.get("request_summary", {}).get("all_verification_ok"),
            "all_weight_dma_zero": r.get("request_summary", {}).get("all_weight_dma_zero"),
            "weight_dma_write_overlap_bytes_total": r.get("request_summary", {}).get("weight_dma_write_overlap_bytes_total"),
            "weight_dma_read_overlap_bytes_total": r.get("request_summary", {}).get("weight_dma_read_overlap_bytes_total"),
            "variants": r.get("request_summary", {}).get("variants"),
            "routes": r.get("request_summary", {}).get("routes"),
            "repeat_same_route_Y_sha_consistent": bool(repeat_consistent),
            "by_layer": by_layer,
            "coverage_L2": r.get("request_summary", {}).get("coverage_L2"),
        },
        "task_records": {
            "total": sum(record_counts.values()),
            "by_layer": record_counts,
            "executed_routed_experts_by_layer": {k: len(v) for k, v in executed.items()},
            "executed_routed_experts_pairs_total": sum(len(v) for v in executed.values()),
            "L2_executed_all_256": len(executed.get("L2", set())) == 256,
        },
        "leak_ok": r.get("leak_ok"),
        "leak_bytes_banks_decoded": r.get("leak_bytes_banks_decoded"),
        "err_event_zero": r.get("err_event_zero"),
        "free_errors": r.get("free_errors"),
        "health_timing": r.get("health_timing"),
        "boundary": "three real MoE sublayers with 768 routed experts resident; Layer2 MoE input derived "
                    "by CPU BF16 Layer1 full block + Layer2 prefix, not a full device Transformer chain; "
                    "no Layer3 weights downloaded; scheduling deferred",
    }
    return summary


def build_layer2_prep(root: Path) -> dict:
    prep = _read(root / "stage_e_prepare_manifest.json")
    tmeta = _read(root / "source/layer2_tensors_meta.json")
    rman = _read(root / "routes_manifest.json")
    hm = _read(root / "source/hidden/encyclopedia_dev/meta.json")
    weights_ok = sum(1 for m in prep["experts"].values()
                     if all((root / m["weights"][wn]["path"]).exists()
                            and _sha_file(root / m["weights"][wn]["path"]) == m["weights"][wn]["sha256"]
                            for wn in ("Wg", "Wu", "Wd")))
    return {
        "schema": "rk1828-layer2-prep-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": 2,
        "experts": len(prep["experts"]),
        "packed_experts_verified": weights_ok,
        "raw_routed_expert_bytes": 256 * (4 * 1024 * 1024 + 2 * 1024 * 1024),
        "packed_routed_expert_bytes": 256 * 6 * 1024 * 1024,
        "non_expert_tensors": tmeta["count"],
        "non_expert_bytes": tmeta["total_bytes"],
        "router_meta": _read(root / "router/router_weight_metadata.json"),
        "shared_meta_layer": _read(root / "shared/shared_weight_metadata.json").get("layer"),
        "hidden_meta": hm,
        "routes_manifest": rman,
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
    _write(root / "manifest.json", man)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--layer2-root", type=Path, default=LAYER2_ROOT_DEFAULT)
    ap.add_argument("--manifest-only", action="store_true")
    a = ap.parse_args()
    root = a.root.resolve(); l2 = a.layer2_root.resolve()
    if not a.manifest_only:
        s = build(root, l2)
        _write(root / "analysis/three_layer_summary.json", s)
        l2s = build_layer2_prep(l2)
        _write(l2 / "analysis/layer2_prep_summary.json", l2s)
        print(json.dumps({"summary": str(root / "analysis/three_layer_summary.json"),
                          "ok": s["ok"]}))
    m = write_manifest(root)
    m2 = write_manifest(l2)
    print(json.dumps({"manifest": str(root / "manifest.json"), "file_count": m["file_count"],
                      "layer2_manifest": str(l2 / "manifest.json"),
                      "layer2_file_count": m2["file_count"]}))


if __name__ == "__main__":
    main()
