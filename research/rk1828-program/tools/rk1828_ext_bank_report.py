#!/usr/bin/env python3
"""Offline report/manifest builder for the 2026-12-20 extended-bank archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parent / "results/2026-12-20-moe-extended-banks"
HEAP_END = 0x28000000
NOMINAL_LIMIT = 1 << 30


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def _decode_bank(ping: dict) -> dict:
    out = {}
    for b in ping.get("dram_banks", []):
        bid = int(b["bank_id"])
        raw_t = int(b["total_bytes"])
        raw_u = int(b["used_bytes"])
        total = raw_t >> 32
        out[str(bid)] = {
            "raw_total_bytes": raw_t,
            "raw_used_bytes": raw_u,
            "total_bytes_decoded": total,
            "used_bytes_decoded": raw_u >> 32,
            "total_MiB_decoded": round(total / 1048576.0, 6),
            "heap_origin_derived": "0x%x" % (HEAP_END - total) if total else None,
            "shortfall_vs_nominal_MiB": round(NOMINAL_LIMIT / 1048576.0 - total / 1048576.0, 6),
        }
    return out


def build(root: Path) -> dict:
    alloc = _read(root, "runs/alloc_probe/result.json")
    copy = _read(root, "runs/dpu_copy_probe/result.json")
    scan = _read(root, "runs/cna_selector_scan/result.json")
    confirm = _read(root, "runs/cna_confirm/result.json")
    confirm_failed = _read(root, "runs/cna_confirm_failed_wg_bug/result.json")
    perf = _read(root, "runs/perf_swap/result.json")
    perf_fail1 = _read(root, "runs/perf_swap_failed_cleanup_timeout/result.json")
    perf_fail2 = _read(root, "runs/perf_swap_failed_f_size_overflow/result.json")
    multi = _read(root, "runs/multicore/result.json")
    boot = _read(root, "runs/boot_prepare_after_perf_reset/boot_prepare_result.json")
    p3probe = HERE.parent / "results/2026-12-20-moe-layer1-validation/runs/p3_capacity_probe/result.json"
    p3 = json.loads(p3probe.read_text(encoding="utf-8")) if p3probe.exists() else None

    decoded = _decode_bank(alloc["raw_ping_before"])
    starts = {}
    for b, v in alloc.get("per_bank", {}).items():
        starts[str(b)] = int(v["min_local_addr"], 16) if isinstance(v.get("min_local_addr"), str) else None
    if p3:
        for b, v in p3.get("per_bank_6mib_blocks", {}).items():
            la = v.get("min_local_addr")
            if la is not None:
                starts.setdefault(str(b), int(la))
    max_blocks = {}
    for b in range(8):
        if str(b) in alloc.get("per_bank", {}):
            max_blocks[str(b)] = {
                "blocks": int(alloc["per_bank"][str(b)]["blocks_allocated"]),
                "weights_MiB": float(alloc["per_bank"][str(b)]["bytes_allocated_MiB"]),
                "max_local_end": int(alloc["per_bank"][str(b)]["max_local_end"]),
                "host_dma_roundtrip_ok": bool(alloc["per_bank"][str(b)]["host_dma_roundtrip_ok"]),
            }
        elif p3 and str(b) in p3.get("per_bank_6mib_blocks", {}):
            max_blocks[str(b)] = {
                "blocks": int(p3["per_bank_6mib_blocks"][str(b)]["blocks_allocated"]),
                "weights_MiB": round(int(p3["per_bank_6mib_blocks"][str(b)]["bytes_allocated"]) / 1048576.0, 3),
                "max_local_end": int(p3["per_bank_6mib_blocks"][str(b)]["max_local_end"]),
            }
    for b in range(8):
        if str(b) in decoded:
            decoded[str(b)]["first_alloc_local"] = (
                "0x%x" % starts[str(b)] if starts.get(str(b)) is not None else None
            )
            decoded[str(b)]["max_6mib_blocks"] = max_blocks.get(str(b), {}).get("blocks")
            decoded[str(b)]["max_6mib_blocks_MiB"] = max_blocks.get(str(b), {}).get("weights_MiB")
            decoded[str(b)]["max_local_end"] = max_blocks.get(str(b), {}).get("max_local_end")

    def _swap_event(ev: dict) -> dict:
        return {
            "step": ev["step"],
            "upload_total_ms": ev["upload"]["total_ms"],
            "upload_per_matrix_ms": ev["upload"]["per_matrix_ms"],
            "card_elapsed_us": ev["card_elapsed_us"],
            "descriptor_sha256_unchanged": ev["descriptor_sha256_unchanged"],
            "all_budget_ok": ev.get("all_budget_ok_vs_expert1", ev.get("all_budget_ok_vs_expert0")),
            "bitwise_equal": ev.get("bitwise_equal_slot1_outputs", ev.get("bitwise_equal_initial_slot0")),
        }

    summary = {
        "schema": "rk1828-extended-banks-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary_by": "tools/rk1828_ext_bank_report.py",
        "device": "/dev/pcie-rkep-0000:02:00.0",
        "stock_fw_sha256": "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5",
        "heap_capacity": {
            "decoded_ping_semantics": (
                "Observed RAW_PING_INFO fields: raw_total_bytes = (real_total_bytes << 32) | bank_id; "
                "raw_used_bytes = (real_used_bytes << 32). Decode real value with >> 32. "
                "Confirmed by RAW_MEM_ALLOC pool_free_after and allocation address ranges."
            ),
            "nominal_local_window_bytes": NOMINAL_LIMIT,
            "nominal_local_window_MiB": 1024.0,
            "heap_end_local": "0x%x" % HEAP_END,
            "heap_end_MiB": 640.0,
            "upper_gap_per_bank_MiB": 384.0,
            "banks": decoded,
            "allocation_probe": {
                "ok": bool(alloc.get("ok")),
                "banks_tested": alloc.get("banks"),
                "block_bytes": int(alloc.get("block_bytes", 0)),
                "per_bank": alloc.get("per_bank"),
                "health_timing": alloc.get("health_timing"),
                "leak_ok": alloc.get("leak_ok"),
                "err_event_zero": alloc.get("err_event_zero"),
            },
            "explanation": (
                "Each n0..n7_heap raw heap ends at local 0x28000000 (640 MiB); the top 384 MiB of the "
                "nominal 1 GiB local window [0x28000000,0x40000000) is outside every raw heap and is "
                "not allocatable via RAW_MEM_ALLOC. Banks 0/1/3/6/7 have heap origin 0x80000 (0.5 MiB); "
                "banks 2/4 origin 0x141a2c0 (about 20.1 MiB); bank 5 origin 0x1980000 (25.5 MiB). "
                "The remaining shortfall per bank is heap-construction/reserved space, not fragmentation "
                "or a leak; exact ownership of the upper gap was not tested with unmanaged writes."
            ),
        },
        "dpu_copy_probe": {
            "ok": bool(copy.get("ok")),
            "all_cases_match": bool(copy.get("all_cases_match")),
            "cases": len(copy.get("cases", [])),
            "case_summary": [
                {"bank": c["bank"], "direction": c["direction"],
                 "all_bytes_match": c["all_bytes_match"], "payload_ok": c["payload_ok"],
                 "guards_ok": c["guards_ok"], "src_unchanged": c["src_unchanged"]}
                for c in copy.get("cases", [])
            ],
            "health_timing": copy.get("health_timing"),
            "leak_ok": copy.get("leak_ok"),
            "err_event_zero": copy.get("err_event_zero"),
        },
        "cna_access": {
            "selector_scan": {
                "ok": bool(scan.get("ok")),
                "baseline_ok": bool(scan.get("baseline_ok")),
                "any_extended_cna_match": bool(scan.get("any_extended_cna_match")),
                "cases": [{"name": c["name"], "budget_ok_0p01_0p01": c["budget_ok_0p01_0p01"],
                           "max_abs_vs_ref": c["max_abs_vs_ref"],
                           "output_std": c["output_std"]} for c in scan.get("cases", [])],
                "matching_selector_fields": [
                    c["name"] for c in scan.get("cases", [])[1:] if c.get("budget_ok_0p01_0p01")
                ],
            },
            "confirm": {
                "ok": bool(confirm.get("ok")),
                "expectations_all_ok": bool(confirm.get("expectations_all_ok")),
                "cases": [{"name": c["name"], "kind": c["kind"],
                           "expectation_ok": c["expectation_ok"],
                           "bitwise_equal_baseline": c["bitwise_equal_baseline"],
                           "all_budget_ok": all(v["budget_ok_0p01_0p01"] for v in c["outputs"].values())}
                          for c in confirm.get("cases", [])],
                "failed_attempt_preserved": {
                    "dir": "runs/cna_confirm_failed_wg_bug",
                    "ok": bool(confirm_failed.get("ok")),
                    "failure_class": confirm_failed.get("failure_class"),
                    "cause": "first confirmation script reused bank0 Wg local address in full_bank4 arm "
                             "and mislabeled bank0 path3 diagnostic as expected success; hardware findings "
                             "G_bank4..7 and full_bank4 were already valid; fixed script passed",
                },
                "health_timing": confirm.get("health_timing"),
                "leak_ok": confirm.get("leak_ok"),
                "err_event_zero": confirm.get("err_event_zero"),
            },
        },
        "perf_swap": {
            "ok": bool(perf.get("ok")),
            "baseline_correctness_ok": bool(perf.get("baseline_correctness_ok")),
            "swap_ok": bool(perf.get("swap_ok")),
            "compute_latency_card_elapsed_us": {
                k: {"median": v["card_elapsed_us"]["median"],
                    "min": v["card_elapsed_us"]["min"],
                    "max": v["card_elapsed_us"]["max"],
                    "n": v["card_elapsed_us"]["n"]}
                for k, v in perf.get("compute_latency", {}).items()
            },
            "latency_ratio_bank4_over_bank0": {
                kind: perf["compute_latency"][f"{kind}_bank4"]["card_elapsed_us"]["median"] /
                      perf["compute_latency"][f"{kind}_bank0"]["card_elapsed_us"]["median"]
                for kind in ("G", "full")
                if f"{kind}_bank0" in perf.get("compute_latency", {})
            },
            "host_upload_6mib": {
                k: {"median_ms": v["median_ms"], "median_MBps": v["median_MBps"],
                    "min_ms": v["min_ms"], "max_ms": v["max_ms"]}
                for k, v in perf.get("host_upload_6mib", {}).items()
            },
            "host_upload_readback_ok": {k: v["ok"] for k, v in perf.get("host_upload_readback", {}).items()},
            "swap": [_swap_event(ev) for ev in perf.get("swap", [])],
            "descriptor_relocation": {
                "slot_descriptor_diff": perf.get("slot_descriptor_diff"),
                "compile_ms": perf.get("compile_ms"),
                "note": "slot0 and slot1 descriptors share scratch and same length; only weight-address bytes differ; "
                        "swap reuses an unchanged precompiled slot0 descriptor.",
            },
            "bank_stats_before_decoded": perf.get("bank_stats_before_decoded"),
            "bank_stats_after_free_decoded": perf.get("bank_stats_after_free_decoded"),
            "leak_bytes_banks_decoded": perf.get("leak_bytes_banks_decoded"),
            "leak_ok": perf.get("leak_ok"),
            "err_event_zero": perf.get("err_event_zero"),
            "health_timing": perf.get("health_timing"),
        },
        "multicore": {
            "ok": bool(multi.get("ok")),
            "modes": {
                mode: {
                    "all_trials_ok": bool(v["all_trials_ok"]),
                    "median_card_elapsed_us": v["median_card_elapsed_us"],
                    "median_wall_ms": v["median_wall_ms"],
                    "trials": [
                        {"trial": t["trial"], "card_elapsed_us": t["card_elapsed_us"],
                         "wall_ms": t["wall_ms"], "all_ok": t["all_ok"],
                         "cross_core_bitwise_equal": t["cross_core_bitwise_equal"],
                         "bitwise_stable_vs_first_trial": t["bitwise_stable_vs_first_trial"],
                         "weight_banks": [t["cores"][str(c)]["weight_bank"] for c in range(4)]}
                        for t in v["trials"]
                    ],
                    "max_abs_vs_ref": {
                        k: max(t["cores"][str(c)]["outputs"][k]["max_abs_vs_ref"]
                               for t in v["trials"] for c in range(4))
                        for k in ("S", "Z", "F")
                    },
                }
                for mode, v in multi.get("modes", {}).items()
            },
            "leak_ok": multi.get("leak_ok"),
            "err_event_zero": multi.get("err_event_zero"),
            "health_timing": multi.get("health_timing"),
        },
        "failure_history": [
            {
                "dir": "runs/perf_swap_failed_cleanup_timeout",
                "ok": bool(perf_fail1.get("ok")),
                "failure_class": perf_fail1.get("failure_class"),
                "cause": "probe allocated F scratch as M*INTER*2 (8192 B) although full F output is M*HIDDEN*2 "
                         "(32768 B); overflow corrupted the adjacent G allocation metadata, causing raw_free "
                         "bridge timeout and health_after timeout; preserved after user power cycle.",
                "health_after_error": perf_fail1.get("health_after_error"),
                "leak_bytes_banks_decoded": perf_fail1.get("leak_bytes_banks_decoded"),
                "free_errors": perf_fail1.get("free_errors"),
            },
            {
                "dir": "runs/perf_swap_failed_f_size_overflow",
                "ok": bool(perf_fail2.get("ok")),
                "failure_class": perf_fail2.get("failure_class"),
                "cause": "same F-size bug after first power cycle; health passed but raw_free of corrupted G "
                         "metadata returned -22 and raised bank0 used 96 -> 8832 B (leak 8736 B); fixed script "
                         "rerun passed with that prior used as baseline (before/after delta 0).",
                "health_timing": perf_fail2.get("health_timing"),
                "leak_bytes_banks_decoded": perf_fail2.get("leak_bytes_banks_decoded"),
                "free_errors": perf_fail2.get("free_errors"),
            },
        ],
        "recovery_and_firmware": {
            "boot_prepare_after_perf_reset": {
                "ok": bool(boot.get("ok")),
                "already_loaded": boot.get("already_loaded"),
                "boot_patch_sha256": boot.get("boot_patch_sha256"),
                "patch_version_hex": boot.get("patch_version_hex"),
                "health_ok": boot.get("health_ok"),
                "ping_ok": boot.get("ping_ok"),
            },
            "stock_disk_fw_unchanged": True,
            "note": "No disk firmware flashing. After first failed perf run the user power-cycled; "
                    "boot_prepare reloaded the same RAM patch c69fb622...; health recovered. "
                    "A second failed run raised bank0 used from 96 to 8832 B (leak 8736 B; preserved failure); later clean probes "
                    "passed with zero new leaks and health >=0.93 ratio. A final power cycle would clear "
                    "the residual 8832 B absolute used (8736 B above the 96 B baseline).",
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
    man = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "file_count": len(files),
        "files": files,
    }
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
        summary = build(root)
        path = root / "analysis/extended_banks_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                        encoding="utf-8")
        print(json.dumps({"summary": str(path), "ok": summary["perf_swap"]["ok"] and
                          summary["multicore"]["ok"]}, ensure_ascii=False))
    man = write_manifest(root)
    print(json.dumps({"manifest": str(root / "manifest.json"), "file_count": man["file_count"]}))


if __name__ == "__main__":
    main()
