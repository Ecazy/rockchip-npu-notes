#!/usr/bin/env python3
"""Offline aggregation and cross-layer comparison for the layer-1 matrix (P2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_cross_corpus_report as CR  # noqa: E402
import rk1828_moe_cost_model as CM  # noqa: E402

ROOT = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
L0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
DEEP = WORKSPACE / "results/2026-12-20-moe-deep"
SESSIONS = ["matrix_s0", "matrix_s1"]
ARMS = ["A", "B", "C"]
COMP = ["A_minus_B", "B_minus_C", "A_minus_C"]
T_NAMES = [1, 8, 16, 32, 128]


def _sha_file(p: Path) -> str:
    return CR._sha_file(p)


def _write_json(p: Path, o):
    CR._write_json(p, o)


def _triple_sessions(windows, docs, sessions, field_fn):
    """Doc-equal-weight paired summaries across sessions; returns both-session and mean counts."""
    per_s = {}
    for s in sessions:
        dvals = {d["doc_id"]: field_fn(windows[s][d["routes"][f"T{T}"]]) for d in docs for T in []}
    return per_s


def _summarize_comp(res, sessions, docs, rid_of, comp):
    per_s = {}
    for s in sessions:
        dmed = {d["doc_id"]: res[s]["windows"][rid_of(d["doc_id"])]["paired_diffs_ms"][comp]["p50"]
                for d in docs}
        per_s[s] = {"doc_medians_ms": dmed,
                    "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values()))),
                    "doc_equal_weight_median_ms": float(np.median(list(dmed.values()))),
                    "docs_positive": int(sum(1 for v in dmed.values() if v > 0)),
                    "docs_total": len(dmed)}
    avg = {d["doc_id"]: float(np.mean([per_s[s]["doc_medians_ms"][d["doc_id"]] for s in sessions]))
           for d in docs}
    return {
        "sessions": per_s,
        "two_session_doc_mean_ms": float(np.mean(list(avg.values()))),
        "two_session_doc_median_ms": float(np.median(list(avg.values()))),
        "doc_p50_two_session_mean_ms": avg,
        "docs_positive_both_sessions": int(sum(1 for d in docs if all(per_s[s]["doc_medians_ms"][d["doc_id"]] > 0 for s in sessions))),
        "docs_mean_positive": int(sum(1 for v in avg.values() if v > 0)),
        "docs_total": len(docs),
    }


def _summarize_arm(res, sessions, docs, rid_of, arm):
    per_s = {}
    for s in sessions:
        dmed = {}
        for d in docs:
            w = res[s]["windows"][rid_of(d["doc_id"])]
            dmed[d["doc_id"]] = w["arms"][arm]["total_ms"]["p50"]
        per_s[s] = {"doc_p50_ms": dmed,
                    "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values())))}
    avg = {d["doc_id"]: float(np.mean([per_s[s]["doc_p50_ms"][d["doc_id"]] for s in sessions]))
           for d in docs}
    return {"sessions": per_s,
            "doc_p50_two_session_mean_ms": avg,
            "two_session_doc_equal_weight_mean_ms": float(np.mean(list(avg.values())))}


def _arm_features(rid, arm, feats):
    f = feats[rid]
    if arm in ("A", "B"):
        phys_jobs = f["rounds"]
        pairs = singles = 0
        d2h = f["d2h_bytes_M8"] if arm == "A" else f["d2h_bytes_bucket"]
    else:
        phys_jobs = f["chain2_groups_est"]
        pairs = f["chain2_pairs_est"]
        singles = f["chain2_singles_est"]
        d2h = f["d2h_bytes_bucket"]
    return [1.0, float(f["T"]), float(f["tasks"]), float(phys_jobs), float(f["m4_tasks"]),
            float(f["m8_tasks"]), float(f["valid_rows_total"]), float(d2h) / 1024.0,
            float(pairs), float(singles)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--layer0-root", type=Path, default=L0)
    a = ap.parse_args()
    root = a.root.resolve(); l0 = a.layer0_root.resolve()
    prep = json.loads((root / "prepare_manifest.json").read_text())
    plan = json.loads((root / "experiment_plan.json").read_text())
    res = {s: json.loads((root / "runs" / s / "result.json").read_text()) for s in SESSIONS}
    for s in SESSIONS:
        r = res[s]
        if not r.get("ok") or r.get("layer") != 1:
            raise RuntimeError(f"layer1 session not ok/layer1: {s}")
        if r.get("formal_request_count") != 2700 or r.get("warmup_request_count") != 540:
            raise RuntimeError(f"layer1 request count mismatch {s}")
        if r.get("hash_mismatch_count") != 0 or not r.get("leak_ok") or r.get("free_errors"):
            raise RuntimeError(f"layer1 integrity failure {s}")
        if not all(w["all_checks_ok"] and w["hash_identical"] for w in r["windows"].values()):
            raise RuntimeError(f"layer1 window checks failed {s}")
    if res[SESSIONS[1]]["docs_run"] != list(reversed(res[SESSIONS[0]]["docs_run"])):
        raise RuntimeError("layer1 session 2 document order is not reversed")
    docs = prep["docs"]
    analysis = root / "analysis"; analysis.mkdir(parents=True, exist_ok=True)
    route_meta = {rid: json.loads((root / "routes" / rid / "route_meta.json").read_text()) for rid in prep["routes"]}
    feats1 = {rid: CR.extended_route_features(root / "routes" / rid) for rid in prep["routes"]}
    # layer0 features and results
    l0_window = json.loads((l0 / "analysis/window_summary.json").read_text())
    feats0 = {rid: l0_window[rid]["route_features"] for rid in l0_window}
    l0_result_summary = json.loads((l0 / "result_summary.json").read_text())
    l0_dom = json.loads((l0 / "analysis/domain_summary.json").read_text())
    l0_sched = json.loads((l0 / "analysis/scheduling_upper_bound.json").read_text())
    l0_recal = json.loads((l0 / "analysis/cost_model_recalibration.json").read_text())
    # window summary
    window_summary = {}
    for rid in sorted(prep["routes"], key=lambda r: (route_meta[r]["domain"], route_meta[r]["role"], route_meta[r]["T"], r)):
        meta = route_meta[rid]
        per_s = {}
        for s in SESSIONS:
            w = res[s]["windows"][rid]
            per_s[s] = {
                "arms": {arm: {
                    "total_ms": w["arms"][arm]["total_ms"],
                    "timing_breakdown_ms": w["arms"][arm]["timing_breakdown_ms"],
                    "effective_tokens_per_s": w["arms"][arm]["effective_tokens_per_s"],
                    "max_final_Y_ratio": w["arms"][arm]["max_final_Y_ratio"],
                    "routed": {k: v for k, v in w["arms"][arm]["routed"].items()
                               if isinstance(v, dict) and "p50" in v},
                    "marker_validation_all_ok": w["arms"][arm].get("marker_validation_all_ok"),
                    "config_readback_all_ok": w["arms"][arm]["config_readback_all_ok"],
                } for arm in ARMS},
                "paired_diffs_ms": w["paired_diffs_ms"],
                "faster_pairs": w["faster_pairs"],
                "Y_hash_identical_pairs": w["Y_hash_identical_pairs"],
                "all_checks_ok": w["all_checks_ok"],
                "hash_identical": w["hash_identical"],
                "permutation_indices": w["permutation_indices"],
            }
        window_summary[rid] = {"route_id": rid, "doc_id": meta["doc_id"], "domain": meta["domain"],
                               "role": meta["role"], "T": int(meta["T"]), "layer": 1,
                               "route_meta_load": meta.get("load"),
                               "route_features": feats1[rid], "sessions": per_s}
    _write_json(analysis / "window_summary.json", window_summary)
    # domain/overall/heldout summaries
    by_dom = {}
    for dom in ("encyclopedia", "code", "dialogue"):
        by_dom[dom] = {}
        for T in T_NAMES:
            ddocs = [d for d in docs if d["domain"] == dom]
            rid_of = lambda did, T=T: f"{did}_T{T}"
            by_dom[dom][T] = {
                "arms": {arm: _summarize_arm(res, SESSIONS, ddocs, rid_of, arm) for arm in ARMS},
                "paired_diffs": {comp: _summarize_comp(res, SESSIONS, ddocs, rid_of, comp) for comp in COMP},
            }
    overall = {}; heldout_overall = {}
    for T in T_NAMES:
        rid_of = lambda did, T=T: f"{did}_T{T}"
        overall[T] = {"arms": {arm: _summarize_arm(res, SESSIONS, docs, rid_of, arm) for arm in ARMS},
                      "paired_diffs": {comp: _summarize_comp(res, SESSIONS, docs, rid_of, comp) for comp in COMP}}
        hdocs = [d for d in docs if d["role"] == "validation"]
        heldout_overall[T] = {"arms": {arm: _summarize_arm(res, SESSIONS, hdocs, rid_of, arm) for arm in ARMS},
                              "paired_diffs": {comp: _summarize_comp(res, SESSIONS, hdocs, rid_of, comp) for comp in COMP}}
    _write_json(analysis / "domain_summary.json", {
        "by_domain": by_dom, "overall": overall, "heldout_overall": heldout_overall,
        "metric_definitions": {
            "two_session_doc_mean_ms": "mean over documents of mean(session0 p50 paired diff, session1 p50 paired diff); positive means left arm faster",
            "docs_positive_both_sessions": "documents with session0 p50 > 0 AND session1 p50 > 0",
            "docs_mean_positive": "documents with mean(session0 p50, session1 p50) > 0",
            "heldout_9": "validation-role documents only: 3 per domain, 9 total",
        }})
    # Cross-layer expert activation / feature comparison
    def expert_counts(route_root, rid_list):
        c = np.zeros(256, dtype=np.int64)
        per_route = {}
        for rid in rid_list:
            ids = np.load(route_root / "routes" / rid / "ids.npy")
            h = np.bincount(ids.reshape(-1), minlength=256)
            c += h
            per_route[rid] = h
        return c, per_route
    rids_l1 = [d["routes"][f"T{T}"] for d in docs for T in T_NAMES]
    rids_l0 = [f"encyclopedia_{d['role']}" for d in []]
    # match layer0 route ids by doc id
    l0_docs = {d["doc_id"]: d for d in json.loads((l0 / "prepare_manifest.json").read_text())["docs"]}
    rids_l0 = [l0_docs[d["doc_id"]]["routes"][f"T{T}"] for d in docs for T in T_NAMES]
    c0, per0 = expert_counts(l0, rids_l0)
    c1, per1 = expert_counts(root, rids_l1)
    def cos(a, b):
        a = a.astype(float); b = b.astype(float)
        return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    topk = 16
    top0 = set(np.argsort(-c0)[:topk].tolist()); top1 = set(np.argsort(-c1)[:topk].tolist())
    per_doc_overlap = {}
    for d in docs:
        did = d["doc_id"]
        # activation sets across all tokens of doc's full 512? use route ids union
        u0 = set(); u1 = set()
        for T in T_NAMES:
            u0 |= set(np.load(l0 / "routes" / l0_docs[did]["routes"][f"T{T}"] / "ids.npy").ravel().tolist())
            u1 |= set(np.load(root / "routes" / d["routes"][f"T{T}"] / "ids.npy").ravel().tolist())
        per_doc_overlap[did] = {"active_layer0": len(u0), "active_layer1": len(u1),
                                "intersection": len(u0 & u1),
                                "jaccard": len(u0 & u1) / max(1, len(u0 | u1))}
    act = {
        "schema": "rk1828-layer-activation-comparison-v1",
        "window_count": len(rids_l0),
        "layer0_active_experts": int((c0 > 0).sum()), "layer1_active_experts": int((c1 > 0).sum()),
        "slot_histogram_layer0": {"min": int(c0.min()), "max": int(c0.max()), "mean": float(c0.mean())},
        "slot_histogram_layer1": {"min": int(c1.min()), "max": int(c1.max()), "mean": float(c1.mean())},
        "cosine_similarity_256": cos(c0, c1),
        "top16_overlap": len(top0 & top1), "top16_jaccard": len(top0 & top1) / len(top0 | top1),
        "layer0_top16": sorted(int(x) for x in top0), "layer1_top16": sorted(int(x) for x in top1),
        "per_doc_active_overlap": per_doc_overlap,
        "mean_doc_jaccard": float(np.mean([v["jaccard"] for v in per_doc_overlap.values()])),
    }
    _write_json(analysis / "activation_comparison.json", act)
    # Cross-layer dispatch/feature and timing comparison
    def agg_features(feats, rid_list, key):
        vals = [feats[r][key] for r in rid_list]
        return {"mean": float(np.mean(vals)), "median": float(np.median(vals)),
                "min": float(np.min(vals)), "max": float(np.max(vals))}
    feat_keys = ["T", "tasks", "rounds", "max_core_tasks", "ideal_min_rounds",
                 "round_reduction_ratio_if_ideal", "load_imbalance_over_mean",
                 "m4_tasks", "m8_tasks", "active_core_slots", "h2d_bytes", "h2d_tx",
                 "d2h_bytes_M8", "d2h_bytes_bucket", "chain2_groups_est", "chain2_pairs_est",
                 "chain2_singles_est", "padding_fraction"]
    feature_comparison = {}
    for T in T_NAMES:
        r0 = [l0_docs[d["doc_id"]]["routes"][f"T{T}"] for d in docs]
        r1 = [d["routes"][f"T{T}"] for d in docs]
        feature_comparison[str(T)] = {
            "layer0": {k: agg_features(feats0, r0, k) for k in feat_keys if k in feats0[r0[0]]},
            "layer1": {k: agg_features(feats1, r1, k) for k in feat_keys if k in feats1[r1[0]]},
        }
    # timing comparison (B path, doc-equal mean of arm breakdown)
    def timing_means(result_dict, rid_of):
        out = {}
        keys = ["total", "router_cpu", "dispatch_cpu", "routed_device", "shared_branch",
                "final_gate_mul_add_cpu", "compute_wall_ms", "compute_card_us_sum",
                "d2h_ms", "h2d_ms", "duration_ms", "complete_ms"]
        for T in T_NAMES:
            vals = {k: [] for k in keys}
            for d in docs:
                for s in (SESSIONS if result_dict is res else l0_result_summary["sessions"]):
                    if result_dict is res:
                        w = result_dict[s]["windows"][rid_of(d["doc_id"], T)]
                    else:
                        w = json.loads((l0 / "runs" / s / "result.json").read_text())["windows"][rid_of(d["doc_id"], T)]
                    a = w["arms"]["B"]
                    vals["total"].append(a["total_ms"]["p50"])
                    for k in ("router_cpu", "dispatch_cpu", "routed_device", "shared_branch", "final_gate_mul_add_cpu"):
                        vals[k].append(a["timing_breakdown_ms"][k]["p50"])
                    for k in ("compute_wall_ms", "compute_card_us_sum", "d2h_ms", "h2d_ms", "duration_ms"):
                        rk = a["routed"].get(k)
                        if rk is not None:
                            vals[k].append(rk["p50"])
            out[str(T)] = {k: float(np.mean(v)) for k, v in vals.items() if v}
        return out
    l0_runs = {s: json.loads((l0 / "runs" / s / "result.json").read_text()) for s in l0_result_summary["sessions"]}
    def timing_compare():
        out = {}
        for T in T_NAMES:
            l0v = {}; l1v = {}
            for d in docs:
                rid0 = l0_docs[d["doc_id"]]["routes"][f"T{T}"]; rid1 = d["routes"][f"T{T}"]
                for s in SESSIONS:
                    for target, rr, rid, sessions_key in ((l0v, l0_runs, rid0, l0_result_summary["sessions"]),
                                                          (l1v, res, rid1, SESSIONS)):
                        ss = s if rr is res else l0_result_summary["sessions"][SESSIONS.index(s)]
                        a = rr[ss]["windows"][rid]["arms"]["B"]
                        target.setdefault("total", []).append(a["total_ms"]["p50"])
                        for k in ("router_cpu", "dispatch_cpu", "routed_device", "shared_branch",
                                  "final_gate_mul_add_cpu"):
                            target.setdefault(k, []).append(a["timing_breakdown_ms"][k]["p50"])
                        for k in ("compute_wall_ms", "compute_card_us_sum", "d2h_ms", "h2d_ms", "duration_ms"):
                            item = a["routed"].get(k)
                            if item is not None:
                                target.setdefault(k, []).append(item["p50"])
            out[str(T)] = {"layer0": {k: float(np.mean(v)) for k, v in l0v.items()},
                           "layer1": {k: float(np.mean(v)) for k, v in l1v.items()}}
            for k in out[str(T)]["layer1"]:
                if k in out[str(T)]["layer0"]:
                    out[str(T)].setdefault("ratio_layer1_over_layer0", {})[k] = (
                        out[str(T)]["layer1"][k] / out[str(T)]["layer0"][k]
                        if out[str(T)]["layer0"][k] else None)
        return out
    timing = timing_compare()
    cross_layer = {
        "schema": "rk1828-cross-layer-performance-v1",
        "feature_comparison": feature_comparison,
        "timing_B_doc_equal_mean": timing,
    }
    _write_json(analysis / "cross_layer_comparison.json", cross_layer)
    # Cost model blind test and refit
    old_model = json.loads((DEEP / "p3_model.json").read_text())
    recal0 = l0_recal
    features_names = recal0["feature_names"]
    cost_blind = {"schema": "rk1828-layer1-cost-model-blind-v1",
                  "layer0_fitted_model": "analysis/cost_model_recalibration.json (dev fit on layer0)",
                  "feature_names": features_names, "arms": {}}
    for arm in ARMS:
        coef = recal0["arms"][arm]["coef"]
        rows_all = []; rows_held = []; rows_dev = []
        for d in docs:
            rid = d["routes"][f"T{d['T']}" ] if "T" in d else None
        for T in T_NAMES:
            for d in docs:
                rid = d["routes"][f"T{T}"]
                x = _arm_features(rid, arm, feats1)
                pred = float(np.dot(coef, x))
                for s in SESSIONS:
                    actual = res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]
                    row = {"route": rid, "doc_id": d["doc_id"], "domain": d["domain"], "role": d["role"],
                           "T": T, "session": s, "actual": actual, "pred": pred}
                    rows_all.append(row)
                    (rows_held if d["role"] == "validation" else rows_dev).append(row)
        cost_blind["arms"][arm] = {
            "blind_all_metrics": CR._metrics(rows_all),
            "blind_heldout_metrics": CR._metrics(rows_held),
            "blind_dev_metrics": CR._metrics(rows_dev),
        }
    # old C-1948 p3 model blind vs B/A on layer1
    old_rows = []
    for T in T_NAMES:
        for d in docs:
            rid = d["routes"][f"T{T}"]; f = feats1[rid]
            old_f = {
                "T": f["T"], "tasks": f["tasks"], "rounds": f["rounds"],
                "max_core_tasks": f["max_core_tasks"], "tasks_by_core": f["tasks_by_core"],
                "valid_rows_by_core": f["valid_rows_by_core"], "active_core_slots": f["active_core_slots"],
                "h2d_bytes": f["h2d_bytes"], "h2d_tx": f["h2d_tx"], "d2h_bytes": f["d2h_bytes_M8"],
                "d2h_tx": f["tasks"], "valid_rows_total": f["valid_rows_total"],
                "physical_rows_total": f["physical_rows_total"], "padding_rows": f["padding_rows"],
                "padding_fraction": f["padding_fraction"], "logical_expert_rows": f["logical_expert_rows"],
                "valid_rows_per_task_mean": f["valid_rows_per_task_mean"],
                "N_task_formula": f["N_task_formula"] == f["tasks"],
                "N_task_formula_matches_plan": f["N_task_formula"] == f["tasks"],
            }
            pred = CM.predict_route(old_model, old_f)["total_ms"]
            for s in SESSIONS:
                w = res[s]["windows"][rid]
                old_rows.append({"route": rid, "doc_id": d["doc_id"], "domain": d["domain"],
                                 "role": d["role"], "T": T, "session": s,
                                 "actual_B": w["arms"]["B"]["total_ms"]["p50"],
                                 "actual_A": w["arms"]["A"]["total_ms"]["p50"],
                                 "pred": pred})
    old_held = [r for r in old_rows if r["role"] == "validation"]
    cost_blind["old_C1948_model_blind_vs_B_heldout"] = CR._metrics(
        [{"actual": r["actual_B"], "pred": r["pred"]} for r in old_held])
    cost_blind["old_C1948_model_blind_vs_A_heldout"] = CR._metrics(
        [{"actual": r["actual_A"], "pred": r["pred"]} for r in old_held])
    # refit on layer1 dev (3 docs x5 T x2 sessions)
    cost_refit = {"schema": "rk1828-layer1-cost-model-refit-v1",
                  "feature_names": features_names,
                  "fit": "ridge linear regression on layer1 dev docs x5 T x2 sessions",
                  "arms": {}}
    for arm in ARMS:
        tr = []
        for d in docs:
            if d["role"] != "dev":
                continue
            for T in T_NAMES:
                rid = d["routes"][f"T{T}"]
                x = _arm_features(rid, arm, feats1)
                for s in SESSIONS:
                    tr.append((x, res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]))
        coef = CR._fit_ridge([x for x, y in tr], [y for x, y in tr], lam=1e-4)
        def score(role):
            rows = []
            for d in docs:
                if d["role"] != role:
                    continue
                for T in T_NAMES:
                    rid = d["routes"][f"T{T}"]
                    x = _arm_features(rid, arm, feats1)
                    for s in SESSIONS:
                        rows.append({"actual": res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"],
                                     "pred": float(np.dot(coef, x))})
            return CR._metrics(rows)
        cost_refit["arms"][arm] = {"coef": coef, "train_dev_metrics": score("dev"),
                                   "validation_heldout_metrics": score("validation")}
    _write_json(analysis / "cost_model_cross_layer.json",
                {"blind_with_layer0_model": cost_blind, "refit_on_layer1_dev": cost_refit})
    # Scheduling optimistic upper bound on layer1
    sched_routes = {}
    for T in T_NAMES:
        for d in docs:
            rid = d["routes"][f"T{T}"]; f = feats1[rid]
            per_s = {}
            for s in SESSIONS:
                w = res[s]["windows"][rid]
                b = w["arms"]["B"]
                total = b["total_ms"]["p50"]
                cw = b["routed"]["compute_wall_ms"]["p50"]
                frac = f["round_reduction_ratio_if_ideal"]
                per_s[s] = {"B_total_ms": total, "B_compute_wall_ms": cw,
                            "optimistic_saving_ms_wall": frac * cw,
                            "optimistic_saving_pct_total": frac * cw / total * 100.0 if total else 0.0}
            sched_routes[rid] = {"route_id": rid, "doc_id": d["doc_id"], "domain": d["domain"],
                                 "role": d["role"], "T": T, "features": f, "sessions": per_s,
                                 "two_session_optimistic_saving_ms_wall": float(np.mean([per_s[s]["optimistic_saving_ms_wall"] for s in SESSIONS])),
                                 "two_session_optimistic_saving_pct_wall": float(np.mean([per_s[s]["optimistic_saving_pct_total"] for s in SESSIONS]))}
    vals = [v["two_session_optimistic_saving_pct_wall"] for v in sched_routes.values()]
    gt1 = [v for v in sched_routes.values() if v["T"] > 1]
    t1 = [v for v in sched_routes.values() if v["T"] == 1]
    sched = {"schema": "rk1828-layer1-scheduling-upper-bound-v1",
             "method": "fixed B path measured compute_wall_ms p50 scaled by (rounds-ideal_min_rounds)/rounds; optimistic only; no per-core timestamps",
             "routes": sched_routes,
             "overall": {
                 "windows": len(vals),
                 "windows_over_5pct": int(sum(1 for x in vals if x > 5.0)),
                 "mean_optimistic_pct": float(np.mean(vals)),
                 "median_optimistic_pct": float(np.median(vals)),
                 "max_optimistic_pct": float(np.max(vals)),
                 "T1_windows": len(t1),
                 "T1_mean_optimistic_ms": float(np.mean([v["two_session_optimistic_saving_ms_wall"] for v in t1])),
                 "T1_mean_optimistic_pct": float(np.mean([v["two_session_optimistic_saving_pct_wall"] for v in t1])),
                 "T_gt1_windows": len(gt1),
                 "T_gt1_windows_over_5pct": int(sum(1 for v in gt1 if v["two_session_optimistic_saving_pct_wall"] > 5.0)),
                 "T_gt1_mean_optimistic_pct": float(np.mean([v["two_session_optimistic_saving_pct_wall"] for v in gt1])),
                 "T_gt1_median_optimistic_pct": float(np.median([v["two_session_optimistic_saving_pct_wall"] for v in gt1])),
                 "T_gt1_max_optimistic_pct": float(np.max([v["two_session_optimistic_saving_pct_wall"] for v in gt1])),
                 "T_gt1_mean_optimistic_ms": float(np.mean([v["two_session_optimistic_saving_ms_wall"] for v in gt1])),
             }}
    _write_json(analysis / "scheduling_upper_bound.json", sched)
    # summary
    max_ratio = max(w["arms"][arm]["max_final_Y_ratio"] for s in SESSIONS
                    for w in res[s]["windows"].values() for arm in ARMS)
    summary = {
        "schema": "rk1828-cross-corpus-layer1-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": 1, "sessions": SESSIONS,
        "formal_requests": sum(res[s]["formal_request_count"] for s in SESSIONS),
        "warmup_requests": sum(res[s]["warmup_request_count"] for s in SESSIONS),
        "documents": 12, "domains": {"encyclopedia": 4, "code": 4, "dialogue": 4},
        "all_checks_ok": True, "hash_mismatches": 0, "max_final_Y_ratio": round(max_ratio, 6),
        "health": {s: res[s]["health_timing"] for s in SESSIONS},
        "overall_by_T": {str(T): {
            comp: {"two_session_doc_mean_ms": overall[T]["paired_diffs"][comp]["two_session_doc_mean_ms"],
                   "two_session_doc_median_ms": overall[T]["paired_diffs"][comp]["two_session_doc_median_ms"],
                   "docs_positive_both_sessions": overall[T]["paired_diffs"][comp]["docs_positive_both_sessions"],
                   "docs_mean_positive": overall[T]["paired_diffs"][comp]["docs_mean_positive"],
                   "docs_total": overall[T]["paired_diffs"][comp]["docs_total"]}
            for comp in COMP} | {
            f"arm_{arm}_doc_equal_weight_mean_ms": overall[T]["arms"][arm]["two_session_doc_equal_weight_mean_ms"]
            for arm in ARMS}
            for T in T_NAMES},
        "heldout_9_by_T": {str(T): {
            comp: {"two_session_doc_mean_ms": heldout_overall[T]["paired_diffs"][comp]["two_session_doc_mean_ms"],
                   "two_session_doc_median_ms": heldout_overall[T]["paired_diffs"][comp]["two_session_doc_median_ms"],
                   "docs_positive_both_sessions": heldout_overall[T]["paired_diffs"][comp]["docs_positive_both_sessions"],
                   "docs_mean_positive": heldout_overall[T]["paired_diffs"][comp]["docs_mean_positive"],
                   "docs_total": heldout_overall[T]["paired_diffs"][comp]["docs_total"]}
            for comp in COMP}
            for T in T_NAMES},
        "by_domain": {dom: {str(T): {comp: {
            "two_session_doc_mean_ms": by_dom[dom][T]["paired_diffs"][comp]["two_session_doc_mean_ms"],
            "docs_positive_both_sessions": by_dom[dom][T]["paired_diffs"][comp]["docs_positive_both_sessions"],
            "docs_mean_positive": by_dom[dom][T]["paired_diffs"][comp]["docs_mean_positive"],
            "docs_total": by_dom[dom][T]["paired_diffs"][comp]["docs_total"]}
            for comp in COMP} for T in T_NAMES} for dom in by_dom},
        "cross_layer": {"activation": act, "feature_comparison": feature_comparison,
                        "timing_B": timing},
        "cost_model": {"blind_with_layer0_model": {arm: cost_blind["arms"][arm] for arm in ARMS},
                       "old_C1948_blind": {"vs_B_heldout": cost_blind["old_C1948_model_blind_vs_B_heldout"],
                                           "vs_A_heldout": cost_blind["old_C1948_model_blind_vs_A_heldout"]},
                       "refit_layer1_dev": {arm: cost_refit["arms"][arm] for arm in ARMS}},
        "scheduling_upper_bound_layer1": sched["overall"],
        "metric_definitions": {
            "two_session_doc_mean_ms": "mean over documents of mean(session0 p50 paired diff, session1 p50 paired diff); positive means left arm faster",
            "docs_positive_both_sessions": "documents with session0 p50 > 0 AND session1 p50 > 0",
            "docs_mean_positive": "documents with mean(session0 p50, session1 p50) > 0",
            "heldout_9": "validation-role documents only: 3 per domain, 9 total",
        },
        "raw_archive": {
            "prepare_manifest_sha256": _sha_file(root / "prepare_manifest.json"),
            "experiment_plan_sha256": _sha_file(root / "experiment_plan.json"),
            "eval_plan_sha256": _sha_file(root / "eval_plan.json"),
            "sessions": [f"runs/{s}" for s in SESSIONS],
        },
    }
    _write_json(root / "result_summary.json", summary)
    print(json.dumps({"ok": True, "overall": {str(T): {comp: overall[T]["paired_diffs"][comp]["two_session_doc_mean_ms"] for comp in COMP} for T in T_NAMES},
                      "heldout_BC": {str(T): heldout_overall[T]["paired_diffs"]["B_minus_C"]["two_session_doc_mean_ms"] for T in T_NAMES},
                      "activation_cosine": act["cosine_similarity_256"],
                      "cost_blind_mape": {arm: cost_blind["arms"][arm]["blind_heldout_metrics"]["mape_pct"] for arm in ARMS},
                      "cost_refit_mape": {arm: cost_refit["arms"][arm]["validation_heldout_metrics"]["mape_pct"] for arm in ARMS},
                      "sched_overall": sched["overall"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
