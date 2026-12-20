#!/usr/bin/env python3
"""Offline summary/manifest builder for the 2026-12-20 multilayer follow-up archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "results/2026-12-20-moe-multilayer-followup"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def build(root: Path) -> dict:
    dep = _read(root, "runs/dependency_capacity/result.json")
    fail_key = _read(root, "runs/dependency_capacity_failed_router_ratio_key/result.json")
    fail_flag = _read(root, "runs/dependency_capacity_failed_verification_flag/result.json")
    ov = _read(root, "runs/upload_compute_overlap/result.json")
    idep = dep["interlayer_dependency"]
    cap = dep["three_layer_capacity_placeholders"]
    windows = {}
    for T, w in sorted(idep["windows"].items(), key=lambda kv: int(kv[0])):
        windows[str(T)] = {
            "layer0_request": {
                "ok": w["layer0_request"]["ok"],
                "total_ms": w["layer0_request"]["total_ms"],
                "Y_sha256": w["layer0_request"]["Y_sha256"],
                "final_Y_max_ratio": w["layer0_request"]["verification"]["final_Y"]["max_tolerance_ratio"],
                "weight_dma_monitor": w["layer0_request"]["weight_dma_monitor"],
            },
            "layer1_derived_request": {
                "ok": w["layer1_derived_request"]["ok"],
                "verification_ok": w["layer1_derived_request"]["verification"]["ok"],
                "total_ms": w["layer1_derived_request"]["total_ms"],
                "Y_sha256": w["layer1_derived_request"]["Y_sha256"],
                "max_ratios": {
                    k: w["layer1_derived_request"]["verification"][k]["max_ratio"]
                    for k in ("routed_unfused", "routed_fusion", "shared_F",
                              "gate_sigmoid", "gate_logit", "gated_shared")
                },
                "final_Y_max_ratio": w["layer1_derived_request"]["verification"]["final_Y"]["max_tolerance_ratio"],
                "weight_dma_monitor": w["layer1_derived_request"]["weight_dma_monitor"],
            },
            "X1_from_device_L0_vs_frozen_X1": w["X1_from_device_L0_vs_frozen_X1"],
            "derived_X1_sha256": w["derived_X1_sha256"],
        }
    per_bank = {}
    for b, v in cap["per_bank"].items():
        per_bank[b] = {k: v[k] for k in (
            "placeholder_count", "placeholder_bytes", "max_local_end",
            "combined_max_local_end", "combined_headroom_to_heap_end",
            "combined_overlap_count", "combined_overlaps")}
    summary = {
        "schema": "rk1828-multilayer-followup-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary_by": "tools/rk1828_multilayer_report.py",
        "stock_fw_sha256": "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5",
        "scope": dep.get("scope"),
        "interlayer_dependency": {
            "ok": idep["ok"],
            "chain_type": "hybrid: device Layer0 MoE -> CPU Layer0 prefix/PLE/GDN/hyper/residual "
                         "-> derived Layer1 FP16 input -> CPU router/references -> device Layer1 MoE",
            "setup_layer0_ms_wall": dep.get("setup_layer0_ms_wall"),
            "setup_layer1_ms_wall": dep.get("setup_layer1_ms_wall"),
            "setup_layer0_readback_ok": dep.get("setup_layer0_readback_ok"),
            "setup_layer1_readback_ok": dep.get("setup_layer1_readback_ok"),
            "windows": windows,
            "negative_control_zero_T8": idep.get("negative_control_zero_T8"),
            "derived_route_meta": idep.get("derived_route_meta"),
            "leak_ok": dep.get("leak_ok"),
            "err_event_zero": dep.get("err_event_zero"),
            "health_timing": dep.get("health_timing"),
        },
        "three_layer_capacity_placeholders": {
            "ok": cap["ok"],
            "placeholder_only_no_layer2_weights_downloaded": cap["placeholder_only_no_layer2_weights_downloaded"],
            "allocation_ok": cap["allocation_ok"],
            "freed_clean": cap["freed_clean"],
            "alloc_ms": cap["alloc_ms"],
            "free_ms": cap["free_ms"],
            "placeholder_counts": cap["placeholder_counts"],
            "planned_bytes": cap["planned_bytes"],
            "planned_total_bytes": sum(cap["planned_bytes"].values()),
            "placement": "Layer2 routed: 32 experts (192 MiB) per bank across banks 0-7; "
                         "Layer2 shared 6 MiB in bank 4; per-core scratch and 64 local + 64 external "
                         "descriptor placeholders in core banks 0-3; one shared descriptor in bank 0",
            "per_bank": per_bank,
            "used_before": cap["used_before"],
            "used_after_alloc": cap["used_after_alloc"],
            "used_after_free": cap["used_after_free"],
            "min_combined_headroom_to_heap_end": min(
                v["combined_headroom_to_heap_end"] for v in per_bank.values()),
            "total_combined_headroom_to_heap_end": sum(
                v["combined_headroom_to_heap_end"] for v in per_bank.values()),
            "free_errors": cap["free_errors"],
            "boundary": "capacity footprint probe only; no Layer2 weights downloaded, no compute "
                        "addressability or execution of Layer2 placeholders tested",
            "leak_ok": dep.get("leak_ok"),
            "err_event_zero": dep.get("err_event_zero"),
            "health_timing": dep.get("health_timing"),
        },
        "upload_compute_overlap": {
            "ok": ov.get("ok"),
            "workload": "Core0 4x repeated full-plan M8 expert0 compute (4337 ops, 78848-byte "
                        "descriptor) reading resident bank0 weights; host eDMA upload of 6 MiB "
                        "(3x 2 MiB packed Wg/Wu/Wd) into spare bank4 buffer",
            "descriptor_bytes": ov.get("descriptor_bytes"),
            "descriptor_op_count": ov.get("descriptor_op_count"),
            "descriptor_compile_ms": ov.get("descriptor_compile_ms"),
            "compute_verify_outputs": ov.get("compute_verify", {}).get("outputs"),
            "isolated": {
                k: {kk: v[kk] for kk in ("n", "min", "median", "mean", "max")}
                for k, v in (ov.get("isolated") or {}).items()
            },
            "single_6mib": {
                k: v for k, v in (ov.get("single_6mib") or {}).items()
                if k not in ("serial", "overlap")
            },
            "single_6mib_samples": {
                "serial": ov.get("single_6mib", {}).get("serial"),
                "overlap": ov.get("single_6mib", {}).get("overlap"),
            },
            "chunked_3x2mib": {
                k: v for k, v in (ov.get("chunked_3x2mib") or {}).items()
                if k not in ("serial", "overlap")
            },
            "chunked_3x2mib_samples": {
                "serial": ov.get("chunked_3x2mib", {}).get("serial"),
                "overlap": ov.get("chunked_3x2mib", {}).get("overlap"),
            },
            "final_compute_outputs": ov.get("final_compute_outputs"),
            "target_readback": ov.get("target_readback"),
            "leak_ok": ov.get("leak_ok"),
            "err_event_zero": ov.get("err_event_zero"),
            "health_timing": ov.get("health_timing"),
            "interpretation_boundary": "End-to-end host-wall saving is modest (single 6 MiB "
                                       "median 0.73 ms / 3.5%, chunked 3x2 MiB median 1.56 ms / "
                                       "6.6%; single arm min paired saving -0.99 ms over 8 trials). "
                                       "Overlapped-arm job card_elapsed_us rose to ~19.3 ms vs "
                                       "1.16 ms isolated, so these data do NOT prove independent "
                                       "compute/DMA hardware concurrency; they measure only "
                                       "host-visible end-to-end overlap scheduling with correct outputs.",
        },
        "failure_history": {
            "dependency_capacity_failed_router_ratio_key": {
                "ok": bool(fail_key.get("ok")),
                "failure_class": fail_key.get("failure_class"),
                "exception_message": (fail_key.get("exception") or {}).get("message"),
                "cause": "first dependency/capacity run failed after device requests while building "
                         "derived CPU references: router comparison key is max_ratio, not "
                         "max_tolerance_ratio; cleanup/leak/health were clean",
                "health_timing": fail_key.get("health_timing"),
                "leak_ok": fail_key.get("leak_ok"),
                "err_event_zero": fail_key.get("err_event_zero"),
            },
            "dependency_capacity_failed_verification_flag": {
                "ok": bool(fail_flag.get("ok")),
                "failure_class": fail_flag.get("failure_class"),
                "exception_message": (fail_flag.get("exception") or {}).get("message"),
                "cause": "second run completed all requests and capacity probe but wrapper failed to "
                         "propagate nested verification.ok into clean record; fixed wrapper and reran",
                "health_timing": fail_flag.get("health_timing"),
                "leak_ok": fail_flag.get("leak_ok"),
                "err_event_zero": fail_flag.get("err_event_zero"),
            },
        },
        "firmware_note": "Disk firmware unchanged fb911b6d...; RAM patch c69fb622...; residual bank0 "
                         "used 8832 B from earlier preserved perf failure was present before this "
                         "batch and included in baselines; this batch added zero leaks.",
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
        path = root / "analysis/multilayer_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                        encoding="utf-8")
        print(json.dumps({"summary": str(path),
                          "ok": s["interlayer_dependency"]["ok"]
                          and s["three_layer_capacity_placeholders"]["ok"]
                          and s["upload_compute_overlap"]["ok"]}))
    m = write_manifest(root)
    print(json.dumps({"manifest": str(root / "manifest.json"), "file_count": m["file_count"]}))


if __name__ == "__main__":
    main()
