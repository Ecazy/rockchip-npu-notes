#!/usr/bin/env python3
"""Aggregate the W4A16 MoE sublayer archive (priorities 1-5) into JSON summary."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
ARCHIVE = WORKSPACE / "results/2026-12-20-moe-w4a16-sublayer"
RUNS = ARCHIVE / "runs"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _stats(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)) if a.size else None,
        "min": float(a.min()) if a.size else None,
        "max": float(a.max()) if a.size else None,
        "mean": float(a.mean()) if a.size else None,
    }


def _verification_max_ratio(v: dict) -> float:
    vals = []
    for k in ("routed_unfused", "routed_fusion", "shared_F", "gate_sigmoid",
              "gate_logit", "gated_shared"):
        vals.append(float(v[k]["max_ratio"]))
    vals.append(float(v["final_Y"]["max_tolerance_ratio"]))
    return max(vals)


def summarize_route_conditions(runs: dict) -> list[dict]:
    conds = []
    for layer, run_name in ((0, "bench_L0"), (1, "bench_L1"), (2, "bench_L2")):
        r = runs[run_name]
        subs = r["sublayer"]
        routes = sorted({c["route"] for c in subs})
        for route in routes:
            for variant in ("fp16", "w4a16_g32", "w4a16_g128"):
                for shared in ("mixed_cpu_shared", "device_shared"):
                    rr = [c for c in subs if c["route"] == route and c["variant"] == variant
                          and c["shared_variant"] == shared]
                    if not rr:
                        continue
                    fp = [c for c in subs if c["route"] == route and c["variant"] == "fp16"
                          and c["shared_variant"] == shared]
                    fp_tot = statistics.median([x["total_ms"] for x in fp]) if fp else None
                    fp_card = statistics.median([x["routed"]["compute_card_us_sum"] for x in fp]) if fp else None
                    fp_routed = statistics.median([x["routed"]["duration_ms"] for x in fp]) if fp else None
                    tot = statistics.median([x["total_ms"] for x in rr])
                    card = statistics.median([x["routed"]["compute_card_us_sum"] for x in rr])
                    routed = statistics.median([x["routed"]["duration_ms"] for x in rr])
                    yacc = rr[0]["accuracy_vs_fp16_reference"]
                    comp = {
                        "layer": layer, "route": route, "T": int(rr[0]["T"]),
                        "variant": variant, "shared_variant": shared, "trials": len(rr),
                        "total_ms": _stats([x["total_ms"] for x in rr]),
                        "routed_ms": _stats([x["routed"]["duration_ms"] for x in rr]),
                        "compute_card_us": _stats([x["routed"]["compute_card_us_sum"] for x in rr]),
                        "router_ms": _stats([x["timing_breakdown_ms"]["router_cpu"] for x in rr]),
                        "dispatch_ms": _stats([x["timing_breakdown_ms"]["dispatch_cpu"] for x in rr]),
                        "shared_ms": _stats([x["timing_breakdown_ms"]["shared_branch"] for x in rr]),
                        "final_mul_add_ms": _stats([x["timing_breakdown_ms"]["final_gate_mul_add_cpu"] for x in rr]),
                        "h2d_ms": _stats([x["routed"]["h2d_ms"] for x in rr]),
                        "d2h_ms": _stats([x["routed"]["d2h_ms"] for x in rr]),
                        "completion_reset_ms": _stats([x["routed"]["completion_reset_ms"] for x in rr]),
                        "completion_postcheck_ms": _stats([x["routed"]["completion_postcheck_ms"] for x in rr]),
                        "param_write_ms": _stats([x["routed"]["param_write_ms"] for x in rr]),
                        "speedup_vs_fp16_total": (fp_tot / tot) if fp_tot else None,
                        "speedup_vs_fp16_routed": (fp_routed / routed) if fp_routed else None,
                        "speedup_vs_fp16_card": (fp_card / card) if fp_card else None,
                        "descriptor_m_histogram": {
                            k: int(sum(x["routed"]["descriptor_m_histogram"][k] for x in rr
                                       if x["trial"] == 0))
                            for k in ("M4", "M8")
                        },
                        "round_count": int(rr[0]["routed"]["round_count"]),
                        "task_count": int(rr[0]["routed"]["task_count"]),
                        "task_submission_count": int(rr[0]["routed"]["task_submission_count"]),
                        "router_ids_exact": bool(all(x["router_alignment"]["ids_exact"] for x in rr)),
                        "router_ok": bool(all(x["router_alignment"]["router_ok"] for x in rr)),
                        "verification_all_ok": bool(all(x["verification"]["ok"] for x in rr)),
                        "verification_max_tolerance_ratio": float(
                            max(_verification_max_ratio(x["verification"]) for x in rr)),
                        "accuracy_vs_fp16": {
                            "Y": {k: float(np.median([x["accuracy_vs_fp16_reference"]["Y_vs_fp16_ref"][k]
                                                      for x in rr if x["accuracy_vs_fp16_reference"]["Y_vs_fp16_ref"][k] is not None]))
                                  for k in ("max_abs", "rel_l2", "cosine", "rmse")},
                            "routed_Y": {k: float(np.median([x["accuracy_vs_fp16_reference"]["routed_Y_vs_fp16_ref"][k]
                                                             for x in rr if x["accuracy_vs_fp16_reference"]["routed_Y_vs_fp16_ref"][k] is not None]))
                                         for k in ("max_abs", "rel_l2", "cosine", "rmse")},
                            "slot_F": {k: float(np.median([x["accuracy_vs_fp16_reference"]["slot_F_vs_fp16_ref"][k]
                                                           for x in rr if x["accuracy_vs_fp16_reference"]["slot_F_vs_fp16_ref"][k] is not None]))
                                       for k in ("max_abs", "rel_l2", "cosine", "rmse")},
                        },
                        "traffic": rr[0]["traffic"],
                        "shared_execution_location": rr[0]["shared"]["execution_location"],
                    }
                    conds.append(comp)
    return conds


def aggregate_accuracy(conds: list[dict]) -> dict:
    out = {}
    for variant in ("fp16", "w4a16_g32", "w4a16_g128"):
        for shared in ("mixed_cpu_shared", "device_shared"):
            cs = [c for c in conds if c["variant"] == variant and c["shared_variant"] == shared]
            if not cs:
                continue
            rel = [c["accuracy_vs_fp16"]["Y"]["rel_l2"] for c in cs]
            cos = [c["accuracy_vs_fp16"]["Y"]["cosine"] for c in cs]
            ma = [c["accuracy_vs_fp16"]["Y"]["max_abs"] for c in cs]
            rrel = [c["accuracy_vs_fp16"]["routed_Y"]["rel_l2"] for c in cs]
            srel = [c["accuracy_vs_fp16"]["slot_F"]["rel_l2"] for c in cs]
            out[f"{variant}__{shared}"] = {
                "condition_count": len(cs),
                "Y_rel_l2": _stats(rel), "Y_cosine": _stats(cos), "Y_max_abs": _stats(ma),
                "routed_Y_rel_l2": _stats(rrel), "slot_F_rel_l2": _stats(srel),
                "verification_max_tolerance_ratio_max": max(
                    c["verification_max_tolerance_ratio"] for c in cs),
            }
    return out


def aggregate_speedup(conds: list[dict]) -> dict:
    out = {}
    for variant in ("w4a16_g32", "w4a16_g128"):
        for shared in ("mixed_cpu_shared", "device_shared"):
            cs = [c for c in conds if c["variant"] == variant and c["shared_variant"] == shared]
            out[f"{variant}__{shared}"] = {
                "total_speedup": _stats([c["speedup_vs_fp16_total"] for c in cs]),
                "routed_speedup": _stats([c["speedup_vs_fp16_routed"] for c in cs]),
                "card_speedup": _stats([c["speedup_vs_fp16_card"] for c in cs]),
            }
    return out


def layer_trend(conds: list[dict]) -> list[dict]:
    rows = []
    for T in (1, 8, 32):
        route = f"encyclopedia_dev_T{T}"
        for layer in (0, 1, 2):
            for variant in ("fp16", "w4a16_g32", "w4a16_g128"):
                for shared in ("mixed_cpu_shared", "device_shared"):
                    c = [x for x in conds if x["layer"] == layer and x["route"] == route
                         and x["variant"] == variant and x["shared_variant"] == shared]
                    if not c:
                        continue
                    c = c[0]
                    rows.append({
                        "layer": layer, "route": route, "T": T,
                        "variant": variant, "shared_variant": shared,
                        "Y_rel_l2": c["accuracy_vs_fp16"]["Y"]["rel_l2"],
                        "Y_cosine": c["accuracy_vs_fp16"]["Y"]["cosine"],
                        "routed_Y_rel_l2": c["accuracy_vs_fp16"]["routed_Y"]["rel_l2"],
                        "slot_F_rel_l2": c["accuracy_vs_fp16"]["slot_F"]["rel_l2"],
                        "total_ms_p50": c["total_ms"]["p50"],
                        "card_us_p50": c["compute_card_us"]["p50"],
                        "speedup_total": c["speedup_vs_fp16_total"],
                        "speedup_card": c["speedup_vs_fp16_card"],
                    })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ARCHIVE / "analysis/sublayer_summary.json")
    a = ap.parse_args()
    runs = {}
    for d in sorted(RUNS.iterdir()):
        rp = d / "result.json"
        if rp.exists():
            runs[d.name] = json.loads(rp.read_text())
    summary = {
        "schema": "rk1828-w4a16-sublayer-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "archive": str(ARCHIVE.relative_to(WORKSPACE)),
        "priority1_bank4_7": {
            "selector_ok": runs["bank4_7_selector"]["ok"],
            "selector_passing_ports": runs["bank4_7_selector"]["passing_ports"],
            "selector_cases": [{
                "name": c["name"], "ports": c["path3_ports"], "ok": c["ok"],
                "max_abs_vs_ref": c["max_abs_vs_ref"],
                "max_tolerance_ratio": c["max_tolerance_ratio"],
            } for c in runs["bank4_7_selector"]["cases"]],
            "selector_health_ratio": runs["bank4_7_selector"]["health_timing"]["ratio_post_over_pre"],
            "ext_ok": runs["bank4_7_ext"]["ok"],
            "ext_health_ratio": runs["bank4_7_ext"]["health_timing"]["ratio_post_over_pre"],
            "ext_g_banks_ok": runs["bank4_7_ext"]["all_g_ok"],
            "ext_full_ok": runs["bank4_7_ext"]["full_ok"],
            "ext_g_bank_scan": [{
                "name": g.get("name", g.get("bank")), "ok": g["ok"],
                "bitwise_equal_bank0": g["bitwise_equal_bank0"],
                "max_abs_vs_ref": g["max_abs_vs_ref"],
            } for g in runs["bank4_7_ext"]["g_bank_scan"]],
            "ext_full_scan": {
                b: {k: v[k] for k in ("ok", "ref_ok", "F_ref_ok", "F_max_abs_vs_ref",
                                      "F_max_ratio_vs_ref", "S_max_ratio_vs_ref",
                                      "Z_max_ratio_vs_ref", "descriptor_completion_ok")}
                for b, v in runs["bank4_7_ext"]["full_scan"].items() if b in ("0", "4")
            },
            "ext_full_bitwise_equal_bank4_vs_bank0": runs["bank4_7_ext"]["full_scan"]["bitwise_equal_bank4_vs_bank0"],
        },
        "priority2_param_chain": {
            "chain_bucket_ok": runs["chain_bucket"]["ok"],
            "health_ratio": runs["chain_bucket"]["health_timing"]["ratio_post_over_pre"],
            "single_records": [{
                "tag": r["tag"], "ok": r["ok"], "group": r["group"], "M": r["M"],
                "expert": r["expert"], "valid_rows": r["valid_rows"],
                "max_abs_vs_ref": r["max_abs_vs_ref"],
                "max_tolerance_ratio_vs_ref": r["max_tolerance_ratio_vs_ref"],
                "card_elapsed_us": r["card_elapsed_us"],
            } for r in runs["chain_bucket"]["single_records"]],
            "chain_records": [{
                "tag": r["tag"], "ok": r["ok"], "group": r["group"],
                "M_pair": r["M_pair"], "marker_all_ok": r["marker_all_ok"],
                "stage_a_max_ratio": r["stage_a_max_ratio"],
                "stage_b_max_ratio": r["stage_b_max_ratio"],
                "card_elapsed_us": r["job"]["card_elapsed_us"],
                "descriptors_sha256": r["descriptor_sha256"],
            } for r in runs["chain_bucket"]["chain_records"]],
            "single_determinism_ok": runs["chain_bucket"]["single_determinism_repeat_ok"],
            "chain_determinism_ok": runs["chain_bucket"]["chain_repeat_ok"],
        },
        "priority3_coverage": {},
        "priority4_5_sublayer": {},
        "runs_index": {k: {
            "ok": v.get("ok"), "failure_class": v.get("failure_class"),
            "mode": v.get("mode"), "layer": v.get("layer"),
            "health_ratio": (v.get("health_timing") or {}).get("ratio_post_over_pre"),
            "leak_ok": v.get("leak_ok"), "err_event_zero": v.get("err_event_zero"),
            "setup_outer_ms": v.get("setup_outer_ms"),
            "completion_records": v.get("completion_records"),
        } for k, v in runs.items()},
    }
    # Coverage summaries.
    for run_name in ("coverage_256", "bench_L2"):
        r = runs[run_name]
        for c in r.get("coverage", []):
            key = f"L{c['layer']}_{c['variant']}"
            summary["priority3_coverage"][key] = {
                "run": run_name, "layer": c["layer"], "variant": c["variant"],
                "route": c["route"], "T": c["T"], "ok": c["ok"],
                "experts": c["validation"]["expert_count"],
                "missing_experts": c["validation"]["missing_experts"],
                "duplicates": c["validation"]["duplicate_experts"],
                "unique_output_sha256": c["validation"]["unique_output_sha256"],
                "max_abs_vs_ref": c["validation"]["max_abs_vs_ref"],
                "max_ratio_vs_ref": c["validation"]["max_ratio_vs_ref"],
                "vs_fp16_accuracy": c["validation"]["vs_fp16_accuracy"],
                "descriptor_m_histogram": c["routed"]["descriptor_m_histogram"],
                "card_us_sum": c["routed"]["compute_card_us_sum"],
                "wall_ms": c["routed"]["duration_ms"],
                "completion_record_count": c["completion_record_count"],
            }
    conds = summarize_route_conditions(runs)
    summary["priority4_5_sublayer"] = {
        "timer_contract": runs["bench_L0"]["timer_contract"],
        "route_conditions": conds,
        "aggregate_accuracy_vs_fp16": aggregate_accuracy(conds),
        "aggregate_speedups_vs_fp16": aggregate_speedup(conds),
        "encyclopedia_layer_trend": layer_trend(conds),
        "router_weight": runs["bench_L1"].get("router_weight"),
        "setup_outer_ms": {str(l): runs[f"bench_L{l}"].get("setup_outer_ms") for l in (0, 1, 2)},
        "resource_summary": {str(l): runs[f"bench_L{l}"].get("allocator_summary") for l in (0, 1, 2)},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                     encoding="utf-8")
    print(json.dumps({
        "out": str(a.out), "bytes": a.out.stat().st_size,
        "sha256": _sha(a.out.read_bytes()),
        "conditions": len(conds),
        "coverage": len(summary["priority3_coverage"]),
    }, indent=2))


if __name__ == "__main__":
    main()
