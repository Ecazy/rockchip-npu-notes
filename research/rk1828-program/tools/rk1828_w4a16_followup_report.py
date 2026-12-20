#!/usr/bin/env python3
"""Q1 performance differential + Q3 quantization/chain2 stacking analysis."""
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
OLD = WORKSPACE / "results/2026-12-20-moe-w4a16-sublayer/runs"
NEW = WORKSPACE / "results/2026-12-20-moe-w4a16-followup"
ARCH = NEW / "runs"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _med(vals):
    return float(np.median(np.asarray(vals, dtype=np.float64))) if len(vals) else None


def _stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "p50": float(np.percentile(a, 50)),
            "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _old_phases(rec: dict) -> dict:
    """Non-overlapping phase decomposition from the prior sublayer benchmark."""
    ro = rec["routed"]
    sh = rec["shared"]
    tb = rec["timing_breakdown_ms"]
    shared_mode = rec["shared_variant"]
    if shared_mode == "mixed_cpu_shared":
        shared_ffn = float(sh.get("shared_ffn_ms", sh.get("duration_ms", 0.0)))
        shared_dur_in_total = float(sh.get("duration_ms", shared_ffn + sh.get("gate_ms", 0.0)))
        shared_gate = float(sh.get("gate_ms", 0.0))
        # duration_ms already includes gate for mixed; avoid double counting.
        shared_total = shared_dur_in_total
    else:
        shared_ffn = float(sh.get("shared_ffn_device_ms", sh.get("duration_ms", 0.0)))
        shared_gate = float(sh.get("gate_ms", 0.0))
        shared_total = shared_ffn + shared_gate
    param = float(ro.get("param_write_ms", 0.0))
    reset_all = float(ro.get("completion_reset_ms", 0.0))
    phases = {
        "router_cpu": float(tb.get("router_cpu", 0.0)),
        "dispatch_cpu": float(tb.get("dispatch_cpu", 0.0)),
        "routed_h2d": float(ro.get("h2d_ms", 0.0)),
        "routed_param_write": param,
        "routed_reset_other": max(0.0, reset_all - param),
        "routed_card_compute": float(ro.get("compute_card_us_sum", 0.0)) / 1000.0,
        "routed_submit_wait_host_overhead": max(
            0.0, float(ro.get("compute_wall_ms", 0.0)) - float(ro.get("compute_card_us_sum", 0.0)) / 1000.0),
        "routed_completion_postcheck": float(ro.get("completion_postcheck_ms", 0.0)),
        "routed_d2h": float(ro.get("d2h_ms", 0.0)),
        "routed_reorder": float(ro.get("reorder_ms", 0.0)),
        "routed_combine_reduce": float(ro.get("combine_ms", 0.0)),
        "routed_completion_validate": float(ro.get("completion_validate_ms", 0.0)),
        "shared_expert_ffn": shared_ffn,
        "shared_gate_cpu": shared_gate if shared_mode != "mixed_cpu_shared" else 0.0,
        "final_gate_mul_add_cpu": float(tb.get("final_gate_mul_add_cpu", 0.0)),
    }
    # For mixed, shared_total includes ffn+gate; shared_expert_ffn already ffn only.
    # Add gate separately only for mixed to reconcile.
    if shared_mode == "mixed_cpu_shared":
        phases["shared_gate_cpu"] = float(sh.get("gate_ms", 0.0))
    total = float(rec["total_ms"])
    accounted = sum(phases.values())
    phases["unaccounted"] = total - accounted
    phases["total_ms"] = total
    phases["routed_total_ms"] = float(ro["duration_ms"])
    phases["shared_total_ms"] = shared_total
    phases["routed_submit_wait_wall_ms"] = float(ro.get("compute_wall_ms", 0.0))
    phases["submit_call_ms"] = float(ro.get("submit_call_ms", 0.0))
    phases["wait_call_ms"] = float(ro.get("wait_call_ms", 0.0))
    phases["telemetry_reset_ms"] = float(ro.get("telemetry_reset_ms", 0.0))
    phases["reset_loop_overhead_ms"] = float(ro.get("reset_loop_overhead_ms", 0.0))
    return phases


def _new_phases(rec: dict) -> dict:
    """Fine-grained decomposition including split submit/wait and marker reset."""
    ro = rec["routed"]
    sh = rec["shared"]
    tb = rec["timing_breakdown_ms"]
    shared_ffn = float(sh.get("shared_ffn_ms", sh.get("duration_ms", 0.0)))
    shared_gate = float(sh.get("gate_ms", 0.0))
    phases = {
        "router_cpu": float(tb.get("router_cpu", 0.0)),
        "dispatch_cpu": float(tb.get("dispatch_cpu", 0.0)),
        "routed_h2d": float(ro.get("h2d_ms", 0.0)),
        "routed_param_write": float(ro.get("param_write_ms", 0.0)),
        "routed_marker_reset": float(ro.get("marker_reset_ms", 0.0)),
        "routed_telemetry_reset": float(ro.get("telemetry_reset_ms", 0.0)),
        "routed_reset_loop_overhead": float(ro.get("reset_loop_overhead_ms", 0.0)),
        "routed_submit_call": float(ro.get("submit_call_ms", 0.0)),
        "routed_wait_call": float(ro.get("wait_call_ms", 0.0)),
        "routed_card_compute": float(ro.get("compute_card_us_sum", 0.0)) / 1000.0,
        "routed_submit_wait_host_overhead": float(ro.get("submit_wait_host_overhead_ms", 0.0)),
        "routed_completion_postcheck": float(ro.get("completion_postcheck_ms", 0.0)),
        "routed_d2h": float(ro.get("d2h_ms", 0.0)),
        "routed_reorder": float(ro.get("reorder_ms", 0.0)),
        "routed_combine_reduce": float(ro.get("combine_ms", 0.0)),
        "routed_completion_validate": float(ro.get("completion_validate_ms", 0.0)),
        "shared_expert_ffn": shared_ffn,
        "shared_gate_cpu": shared_gate,
        "final_gate_mul_add_cpu": float(tb.get("final_gate_mul_add_cpu", 0.0)),
    }
    # Note: submit_call + wait_call = routed_submit_wait_wall_ms, and card compute is
    # a sub-part of wait/submit wall.  For reconciliation use split values:
    # routed_compute_wall = submit_call + wait_call is already accounted by
    # submit_call + wait_call; do not add card separately for sum accounting.
    phases["routed_compute_wall_ms"] = float(ro.get("compute_wall_ms", 0.0))
    phases["routed_job_count"] = int(ro.get("job_count", 0))
    phases["routed_group_count"] = int(ro.get("group_count", ro.get("job_count", 0)))
    phases["routed_descriptor_submissions"] = int(ro.get("descriptor_submission_count",
                                                          ro.get("task_submission_count", 0)))
    phases["routed_pair_count"] = int(ro.get("chain2_pair_count", 0))
    phases["routed_single_count"] = int(ro.get("single_count", 0))
    phases["total_ms"] = float(rec["total_ms"])
    phases["routed_total_ms"] = float(ro["duration_ms"])
    phases["shared_total_ms"] = float(tb.get("shared_branch", shared_ffn + shared_gate))
    # Reconciliation uses submit_call+wait_call (card is nested inside wall).
    phases["unaccounted"] = phases["total_ms"] - (
        phases["router_cpu"] + phases["dispatch_cpu"] + phases["routed_h2d"]
        + phases["routed_param_write"] + phases["routed_marker_reset"]
        + phases["routed_telemetry_reset"] + phases["routed_reset_loop_overhead"]
        + phases["routed_submit_call"] + phases["routed_wait_call"]
        + phases["routed_completion_postcheck"] + phases["routed_d2h"]
        + phases["routed_reorder"] + phases["routed_combine_reduce"]
        + phases["routed_completion_validate"] + phases["shared_expert_ffn"]
        + phases["shared_gate_cpu"] + phases["final_gate_mul_add_cpu"])
    return phases


def build_q1():
    results = {}
    for layer in (0, 1, 2):
        results[layer] = json.loads((OLD / f"bench_L{layer}/result.json").read_text())
    conditions = []
    for layer in (0, 1, 2):
        records = results[layer]["sublayer"]
        for route in sorted({c["route"] for c in records}):
            for shared in ("mixed_cpu_shared", "device_shared"):
                med = {}
                for variant in ("fp16", "w4a16_g32"):
                    recs = [c for c in records if c["route"] == route
                            and c["variant"] == variant and c["shared_variant"] == shared]
                    if not recs:
                        continue
                    phase_samples = [_old_phases(c) for c in recs]
                    keys = [k for k in phase_samples[0] if k not in
                            ("submit_call_ms", "wait_call_ms", "telemetry_reset_ms",
                             "reset_loop_overhead_ms")]
                    med[variant] = {k: _med([p[k] for p in phase_samples]) for k in keys}
                if len(med) != 2:
                    continue
                delta = {k: med["w4a16_g32"][k] - med["fp16"][k]
                         for k in med["fp16"] if k in med["w4a16_g32"]}
                conditions.append({
                    "layer": layer, "route": route, "T": int(recs[0]["T"]),
                    "shared_variant": shared, "fp16": med["fp16"],
                    "w4a16_g32": med["w4a16_g32"], "delta_g32_minus_fp16": delta,
                })
    # Aggregates over route conditions.
    phase_keys = [k for k in conditions[0]["fp16"] if k in (
        "router_cpu", "dispatch_cpu", "routed_h2d", "routed_param_write",
        "routed_reset_other", "routed_card_compute",
        "routed_submit_wait_host_overhead", "routed_completion_postcheck",
        "routed_d2h", "routed_reorder", "routed_combine_reduce",
        "routed_completion_validate", "shared_expert_ffn", "shared_gate_cpu",
        "final_gate_mul_add_cpu", "unaccounted", "total_ms", "routed_total_ms",
        "shared_total_ms")]

    def agg(rows):
        out = {"n": len(rows)}
        for k in phase_keys:
            out[k] = {
                "fp16_mean": float(np.mean([r["fp16"][k] for r in rows])),
                "g32_mean": float(np.mean([r["w4a16_g32"][k] for r in rows])),
                "delta_mean": float(np.mean([r["delta_g32_minus_fp16"][k] for r in rows])),
                "delta_median": float(np.median([r["delta_g32_minus_fp16"][k] for r in rows])),
            }
        return out

    old = {
        "schema": "rk1828-w4a16-perf-differential-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_old_archive": "results/2026-12-20-moe-w4a16-sublayer/runs/bench_L0|L1|L2",
        "phase_notes": {
            "routed_card_compute": "sum of per-job card_elapsed_us/1000",
            "routed_submit_wait_host_overhead": "compute_wall_ms - card_compute",
            "routed_reset_other": "completion_reset_ms - param_write_ms (old archive lumps telemetry reset + loop)",
            "shared_total_ms": "shared.duration_ms (+ gate for device_shared where duration excludes gate)",
            "delta_sign": "g32 - fp16; negative is a saving",
        },
        "by_condition": conditions,
        "aggregate_all": agg(conditions),
        "aggregate_mixed_cpu_shared": agg([c for c in conditions
                                           if c["shared_variant"] == "mixed_cpu_shared"]),
        "aggregate_device_shared": agg([c for c in conditions
                                        if c["shared_variant"] == "device_shared"]),
        "aggregate_by_layer_mixed": {
            str(l): agg([c for c in conditions if c["layer"] == l
                         and c["shared_variant"] == "mixed_cpu_shared"]) for l in (0, 1, 2)},
    }
    # Detailed split from combo L1 single arms (fine phase timers).
    combo = json.loads((ARCH / "chain_combo_L1/result.json").read_text())
    detailed = []
    for route in sorted({c["route"] for c in combo["records"]}):
        arms_med = {}
        for arm in ("fp16_single", "fp16_chain2", "g32_single", "g32_chain2"):
            recs = [c for c in combo["records"] if c["route"] == route and c["arm"] == arm]
            if not recs:
                continue
            p0 = _new_phases(recs[0])
            arms_med[arm] = {k: _med([_new_phases(c)[k] for c in recs]) for k in p0}
        detailed.append({
            "route": route, "T": int(recs[0]["T"]),
            "arms": arms_med,
            "delta_g32_single_minus_fp16_single": {
                k: arms_med["g32_single"][k] - arms_med["fp16_single"][k]
                for k in arms_med["fp16_single"]
                if isinstance(arms_med["fp16_single"][k], (int, float))
                and k in arms_med["g32_single"]},
            "delta_g32_chain2_minus_fp16_single": {
                k: arms_med["g32_chain2"][k] - arms_med["fp16_single"][k]
                for k in arms_med["fp16_single"]
                if isinstance(arms_med["fp16_single"][k], (int, float))
                and k in arms_med["g32_chain2"]},
        })
    # Aggregate across L1 routes for detailed arms.
    detailed_agg = {}
    for arm in ("fp16_single", "fp16_chain2", "g32_single", "g32_chain2"):
        rows = [d["arms"][arm] for d in detailed]
        detailed_agg[arm] = {k: _stats([r[k] for r in rows]) for k in rows[0]
                             if k != "shared_d2h_bytes"}
    old["chain_combo_L1_detailed_split"] = {
        "source": "results/2026-12-20-moe-w4a16-followup/runs/chain_combo_L1",
        "phase_notes": {
            "routed_submit_call": "host wall around raw_submit_descriptors_multi",
            "routed_wait_call": "host wall around wait_job (includes card completion wait)",
            "routed_card_compute": "sum of job card_elapsed_us/1000 (nested inside wait/submit wall)",
            "routed_telemetry_reset": "MC.reset_descriptor_telemetry_fast",
            "routed_marker_reset": "chain2 marker buffer zeroing",
        },
        "by_route": detailed,
        "aggregate_by_arm": detailed_agg,
    }
    return old


def build_q3():
    combo = json.loads((ARCH / "chain_combo_L1/result.json").read_text())
    routes = sorted({c["route"] for c in combo["records"]})
    arms = ("fp16_single", "fp16_chain2", "g32_single", "g32_chain2")
    by_route = []
    all_ok = True
    y_equal = True
    for route in routes:
        arms_med = {}
        for arm in arms:
            recs = [c for c in combo["records"] if c["route"] == route and c["arm"] == arm]
            if not recs:
                continue
            p0 = _new_phases(recs[0])
            arms_med[arm] = {k: _med([_new_phases(c)[k] for c in recs]) for k in p0}
            all_ok = all_ok and all(c["ok"] and c["verification"]["ok"] for c in recs)
            all_ok = all_ok and all(c["router_alignment"]["ids_exact"] for c in recs)
        ysha = {}
        for v in ("fp16", "g32"):
            a = sorted([c for c in combo["records"] if c["route"] == route
                        and c["arm"] == v + "_single"], key=lambda z: z["trial"])
            b = sorted([c for c in combo["records"] if c["route"] == route
                        and c["arm"] == v + "_chain2"], key=lambda z: z["trial"])
            eq = all(x["Y_sha256"] == y["Y_sha256"] for x, y in zip(a, b))
            ysha[v] = {"single_chain_Y_sha_equal": bool(eq),
                       "single_Y_sha256": a[0]["Y_sha256"],
                       "chain_Y_sha256": b[0]["Y_sha256"]}
            y_equal = y_equal and eq
        m = arms_med
        gains = {
            "quantization_g32_single_vs_fp16_single": m["fp16_single"]["total_ms"] / m["g32_single"]["total_ms"],
            "chain2_on_fp16_single_vs_chain2": m["fp16_single"]["total_ms"] / m["fp16_chain2"]["total_ms"],
            "chain2_on_g32_single_vs_chain2": m["g32_single"]["total_ms"] / m["g32_chain2"]["total_ms"],
            "combined_g32_chain2_vs_fp16_single": m["fp16_single"]["total_ms"] / m["g32_chain2"]["total_ms"],
            "combined_g32_chain2_vs_fp16_chain2": m["fp16_chain2"]["total_ms"] / m["g32_chain2"]["total_ms"],
        }
        gains["standalone_product_quant_x_chain2_on_fp16"] = (
            gains["quantization_g32_single_vs_fp16_single"]
            * gains["chain2_on_fp16_single_vs_chain2"])
        gains["synergy_vs_standalone_product"] = (
            gains["combined_g32_chain2_vs_fp16_single"]
            / gains["standalone_product_quant_x_chain2_on_fp16"])
        by_route.append({
            "route": route, "T": int([c for c in combo["records"]
                                      if c["route"] == route][0]["T"]),
            "arms": arms_med, "gains": gains, "Y_sha_checks": ysha,
            "pair_count": int(m["g32_chain2"]["routed_pair_count"]),
            "single_fallback_count": int(m["g32_chain2"]["routed_single_count"]),
            "descriptor_submissions_single": int(m["g32_single"]["routed_descriptor_submissions"]),
            "descriptor_submissions_chain2": int(m["g32_chain2"]["routed_descriptor_submissions"]),
            "jobs_single": int(m["g32_single"]["routed_job_count"]),
            "jobs_chain2": int(m["g32_chain2"]["routed_job_count"]),
        })
    # Aggregate over routes (ratio of route-specific medians; also stats of gains).
    gain_keys = list(by_route[0]["gains"])
    gain_agg = {k: {
        "mean": float(np.mean([r["gains"][k] for r in by_route])),
        "median": float(np.median([r["gains"][k] for r in by_route])),
        "min": float(np.min([r["gains"][k] for r in by_route])),
        "max": float(np.max([r["gains"][k] for r in by_route])),
    } for k in gain_keys}
    return {
        "schema": "rk1828-w4a16-chain-combo-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run": "results/2026-12-20-moe-w4a16-followup/runs/chain_combo_L1",
        "layer": int(combo["layer"]),
        "setup_outer_ms": combo.get("setup_outer_ms"),
        "chain_setup": {v: {k: s[k] for k in ("chain_descriptor_count",
                                              "chain_descriptor_bytes",
                                              "chain_setup_outer_ms")}
                        for v, s in combo.get("chain_setup", {}).items()},
        "chain_branch_audit_all_ok": all(
            all(core["branch_audit_all_ok"] for core in setup["per_core"].values())
            for setup in combo.get("chain_setup", {}).values()),
        "device_run_ok": bool(combo.get("ok")),
        "health_ratio": (combo.get("health_timing") or {}).get("ratio_post_over_pre"),
        "leak_ok": combo.get("leak_ok"), "err_event_zero": combo.get("err_event_zero"),
        "all_requests_verified": bool(all_ok),
        "all_single_chain_Y_sha_equal": bool(y_equal),
        "route_records": by_route,
        "aggregate_gains": gain_agg,
        "record_count": len(combo["records"]),
        "completion_records": combo.get("completion_records"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=NEW / "analysis")
    a = ap.parse_args()
    q1 = build_q1()
    q3 = build_q3()
    _write(a.out_dir / "perf_differential.json", q1)
    _write(a.out_dir / "chain_combo_summary.json", q3)
    chain3 = json.loads((a.out_dir / "chain3_summary.json").read_text())
    agg = q1["aggregate_mixed_cpu_shared"]
    detailed = q1["chain_combo_L1_detailed_split"]["aggregate_by_arm"]
    consolidated = {
        "schema": "rk1828-w4a16-followup-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "q1_performance": {
            "prior_archive_mixed_route_conditions": int(agg["n"]),
            "fp16_total_ms_mean": agg["total_ms"]["fp16_mean"],
            "g32_total_ms_mean": agg["total_ms"]["g32_mean"],
            "delta_total_ms_mean": agg["total_ms"]["delta_mean"],
            "delta_card_ms_mean": agg["routed_card_compute"]["delta_mean"],
            "card_share_of_mean_wall_saving": (
                -agg["routed_card_compute"]["delta_mean"] / -agg["total_ms"]["delta_mean"]),
            "delta_submit_wait_host_overhead_mean": agg["routed_submit_wait_host_overhead"]["delta_mean"],
            "delta_router_mean": agg["router_cpu"]["delta_mean"],
            "delta_dma_h2d_plus_d2h_mean": (
                agg["routed_h2d"]["delta_mean"] + agg["routed_d2h"]["delta_mean"]),
            "delta_reorder_plus_combine_mean": (
                agg["routed_reorder"]["delta_mean"] + agg["routed_combine_reduce"]["delta_mean"]),
            "delta_shared_plus_gate_mean": (
                agg["shared_expert_ffn"]["delta_mean"] + agg["shared_gate_cpu"]["delta_mean"]),
            "detailed_L1_submit_call_ms_mean": {
                arm: detailed[arm]["routed_submit_call"]["mean"]
                for arm in ("fp16_single", "fp16_chain2", "g32_single", "g32_chain2")},
            "detailed_L1_wait_call_ms_mean": {
                arm: detailed[arm]["routed_wait_call"]["mean"]
                for arm in ("fp16_single", "fp16_chain2", "g32_single", "g32_chain2")},
            "detailed_L1_card_ms_mean": {
                arm: detailed[arm]["routed_card_compute"]["mean"]
                for arm in ("fp16_single", "fp16_chain2", "g32_single", "g32_chain2")},
        },
        "q2_propagation": {
            "ok": chain3["ok"],
            "device_health_ratio": chain3["device_health_ratio"],
            "all_stage_verification_ok": chain3["all_stage_verification_ok"],
            "hidden_rel_l2": {
                "X1": chain3["hidden_deviation"]["X1_g32_vs_fp16"]["rel_l2"],
                "X2": chain3["hidden_deviation"]["X2_g32_vs_fp16"]["rel_l2"],
            },
            "output_rel_l2": {
                "Y0": chain3["output_deviation"]["Y0_g32_vs_fp16"]["rel_l2"],
                "Y1": chain3["output_deviation"]["Y1_g32_vs_fp16"]["rel_l2"],
                "Y2": chain3["output_deviation"]["Y2_g32_vs_fp16"]["rel_l2"],
            },
            "router_changed_tokens": {
                "L1": chain3["router_propagation"]["L1_g32_vs_fp16"]["tokens_changed_set"],
                "L2": chain3["router_propagation"]["L2_g32_vs_fp16"]["tokens_changed_set"],
            },
            "router_same_slots": {
                "L1": chain3["router_propagation"]["L1_g32_vs_fp16"]["same_slot_count"],
                "L2": chain3["router_propagation"]["L2_g32_vs_fp16"]["same_slot_count"],
            },
            "tokens_64": 64, "slots_512": 512,
            "Y2_rel_l2_changed_vs_unchanged": {
                "changed_mean": chain3["final_output_error"]["L2_router_changed_tokens"]["Y2_rel_l2_mean_changed"],
                "unchanged_mean": chain3["final_output_error"]["L2_router_changed_tokens"]["Y2_rel_l2_mean_unchanged"],
                "changed_max": chain3["final_output_error"]["L2_router_changed_tokens"]["Y2_rel_l2_max_changed"],
            },
        },
        "q3_stacking": {
            "all_requests_verified": q3["all_requests_verified"],
            "all_single_chain_Y_sha_equal": q3["all_single_chain_Y_sha_equal"],
            "aggregate_gains": q3["aggregate_gains"],
            "descriptor_submission_reduction": {
                r["route"]: [r["descriptor_submissions_single"],
                             r["descriptor_submissions_chain2"],
                             r["jobs_single"], r["jobs_chain2"]]
                for r in q3["route_records"]
            },
        },
    }
    _write(a.out_dir / "followup_summary.json", consolidated)
    print(json.dumps({
        "perf_differential": str(a.out_dir / "perf_differential.json"),
        "chain_combo_summary": str(a.out_dir / "chain_combo_summary.json"),
        "followup_summary": str(a.out_dir / "followup_summary.json"),
        "perf_conditions": len(q1["by_condition"]),
        "combo_routes": len(q3["route_records"]),
        "combo_all_verified": q3["all_requests_verified"],
        "combo_y_equal": q3["all_single_chain_Y_sha_equal"],
    }, indent=2))


if __name__ == "__main__":
    main()
