#!/usr/bin/env python3
"""Offline summary/manifest builder for the 2026-12-20 eight-bank two-layer archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "results/2026-12-20-moe-eight-bank-two-layer"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _ratio_max(ver: dict, key: str):
    d = ver.get(key, {})
    return d.get("max_tolerance_ratio", d.get("max_ratio"))


def build(root: Path) -> dict:
    tlf = _read(root, "runs/two_layer_full/result.json")
    failed = _read(root, "runs/two_layer_full_failed_manifest_key/result.json")
    cont = _read(root, "runs/contention_scan/result.json")
    cont_init = _read(root, "runs/contention_scan_initial/result.json")
    reqs = tlf.get("requests", [])
    by_layer = {}
    for lay in ("L0", "L1"):
        qs = [q for q in reqs if q.get("layer_label") == lay]
        tots = [float(q["total_ms"]) for q in qs]
        metrics = {}
        for key in ("routed_unfused", "routed_fusion", "shared_F", "gate_sigmoid",
                    "gate_logit", "gated_shared", "final_Y"):
            vals = [_ratio_max(q.get("verification", {}), key) for q in qs]
            vals = [float(v) for v in vals if v is not None]
            metrics[key] = {"max_ratio": max(vals) if vals else None}
        by_layer[lay] = {
            "count": len(qs),
            "all_verification_ok": all(q.get("verification_ok") for q in qs),
            "all_weight_dma_zero": all(q.get("weight_dma_zero_verified") for q in qs),
            "total_ms": {
                "median": statistics.median(tots) if tots else None,
                "min": min(tots) if tots else None,
                "max": max(tots) if tots else None,
            },
            "max_verification_ratios": metrics,
        }
    # Repeated mixed_cpu_shared route requests must have identical Y sha.
    groups = {}
    for q in reqs:
        key = (q["layer_label"], q["route"], q["variant"])
        groups.setdefault(key, set()).add(q.get("Y_sha256"))
    counts = Counter((q["layer_label"], q["route"], q["variant"]) for q in reqs)
    repeat_consistent = all(len(v) == 1 for k, v in groups.items() if counts[k] > 1)
    # Count executed experts from task_records.jsonl if present.
    tr_path = root / "runs/two_layer_full/task_records.jsonl"
    executed = {"L0": set(), "L1": set()}
    task_record_count = 0
    if tr_path.exists():
        with tr_path.open(encoding="utf-8") as fh:
            for line in fh:
                task_record_count += 1
                row = json.loads(line)
                if row.get("kernel") == "routed" and row.get("expert") is not None:
                    executed.setdefault(row.get("layer_label"), set()).add(int(row["expert"]))
    intervals = tlf.get("combined_intervals", {})
    summary = {
        "schema": "rk1828-eight-bank-two-layer-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary_by": "tools/rk1828_eight_bank_report.py",
        "stock_fw_sha256": "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5",
        "placement": tlf.get("placement"),
        "two_layer_full": {
            "ok": bool(tlf.get("ok")),
            "failure_class": tlf.get("failure_class"),
            "setup_layer0_ms": tlf.get("setup_layer0_ms_wall"),
            "setup_layer1_ms": tlf.get("setup_layer1_ms_wall"),
            "resident_experts": tlf.get("resident_experts"),
            "weight_integrity": tlf.get("weight_integrity"),
            "combined_intervals_ok": bool(intervals.get("ok")),
            "bank_intervals": {
                b: {k: v[k] for k in ("buffer_count", "allocated_bytes", "max_local_end",
                                      "headroom_to_heap_end", "overlap_count", "layer_counts", "kind_counts")}
                for b, v in intervals.get("banks", {}).items()
            },
            "used_delta_bytes_bank": tlf.get("used_delta_bytes_bank"),
            "bank_stats_after_free": tlf.get("bank_stats_after_free"),
            "request_summary": {k: v for k, v in (tlf.get("request_summary") or {}).items()
                                if k != "Y_sha256"},
            "request_by_layer": by_layer,
            "repeat_same_route_Y_sha_consistent": bool(repeat_consistent),
            "task_record_count": task_record_count,
            "executed_routed_experts": {
                "L0": len(executed.get("L0", set())),
                "L1": len(executed.get("L1", set())),
                "union": len(executed.get("L0", set()) | executed.get("L1", set())),
            },
            "leak_bytes_banks_decoded": tlf.get("leak_bytes_banks_decoded"),
            "leak_ok": tlf.get("leak_ok"),
            "err_event_zero": tlf.get("err_event_zero"),
            "health_timing": tlf.get("health_timing"),
        },
        "failure_history": {
            "two_layer_full_failed_manifest_key": {
                "ok": bool(failed.get("ok")),
                "failure_class": failed.get("failure_class"),
                "exception_message": (failed.get("exception") or {}).get("message"),
                "cause": "first attempt loaded cross-corpus layer0 prepare_manifest (no 'experts' key); "
                         "fixed to use stage-e layer0 prepare_manifest; cleanup/leak/health were clean",
                "health_timing": failed.get("health_timing"),
                "leak_ok": failed.get("leak_ok"),
                "err_event_zero": failed.get("err_event_zero"),
            },
        },
        "contention": {
            "canonical_run": "runs/contention_scan",
            "ok": bool(cont.get("ok")),
            "contention_summary": cont.get("contention_summary"),
            "modes": {
                k: {"active_cores": v["active_cores"], "weight_banks": v["weight_banks"],
                    "median_card_elapsed_us": v["card_elapsed_us"]["median"],
                    "min_card_elapsed_us": v["card_elapsed_us"]["min"],
                    "max_card_elapsed_us": v["card_elapsed_us"]["max"],
                    "warmup_card_elapsed_us": v["warmup"]["card_elapsed_us"],
                    "all_ok": v["all_ok"]}
                for k, v in cont.get("modes", {}).items()
            },
            "leak_ok": cont.get("leak_ok"),
            "err_event_zero": cont.get("err_event_zero"),
            "health_timing": cont.get("health_timing"),
            "initial_run_preserved": {
                "dir": "runs/contention_scan_initial",
                "ok": bool(cont_init.get("ok")),
                "median_card_elapsed_us": {
                    k: v["card_elapsed_us"]["median"]
                    for k, v in cont_init.get("modes", {}).items()
                },
                "note": "First contention run showed a ~2x bimodal/low-state anomaly on one/two-core modes "
                        "(e.g. one_core_bank4 652 us, two_cores_distinct bimodal 299/649 us) while health "
                        "and outputs passed; preserved, and rerun with extra one-core local/repeat modes "
                        "gave stable values (one_core 296 us) used as canonical.",
            },
        },
        "firmware_note": "Disk firmware unchanged fb911b6d...; RAM patch c69fb622... reloaded after earlier "
                         "perf cleanup failure; residual bank0 used 8832 B (8736 B leak above 96 B baseline) "
                         "from that preserved failure remained before this batch and is included in baselines; "
                         "this batch added zero leaks.",
    }
    return summary


def write_manifest(root: Path) -> dict:
    files = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        rel = p.relative_to(root).as_posix()
        files[rel] = {"bytes": p.stat().st_size, "sha256": _sha_file(p)}
    man = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "file_count": len(files), "files": files}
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
        path = root / "analysis/eight_bank_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"summary": str(path), "ok": s["two_layer_full"]["ok"] and s["contention"]["ok"]}))
    m = write_manifest(root)
    print(json.dumps({"manifest": str(root / "manifest.json"), "file_count": m["file_count"]}))


if __name__ == "__main__":
    main()
