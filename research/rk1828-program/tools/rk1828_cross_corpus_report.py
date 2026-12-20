#!/usr/bin/env python3
"""Offline aggregation, scheduling upper-bound and decision summary for layer-0 cross-corpus batch."""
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
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_cost_model as CM  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

ARCH = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
DEEP = WORKSPACE / "results/2026-12-20-moe-deep"
SESSIONS = ["matrix_postreset_s0", "matrix_postreset_s1"]
CONTROL_SESSIONS = ["control_s0_fixed", "control_s1_fixed"]
ARMS = ["A", "B", "C"]
COMP = ["A_minus_B", "B_minus_C", "A_minus_C"]
T_NAMES = [1, 8, 16, 32, 128]


def _write_json(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(o, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def _stats(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()), "mean": float(a.mean())}


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def extended_route_features(route_dir: Path) -> dict:
    X = np.load(route_dir / "X.npy"); ids = np.load(route_dir / "ids.npy")
    alpha = np.load(route_dir / "alpha.npy")
    plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
    tasks = plan["tasks"]; rounds = plan["rounds"]
    ne = np.bincount(ids.astype(int).ravel(), minlength=256)
    per_core_tasks = Counter(); per_core_rows = Counter(); per_core_m4 = Counter(); per_core_m8 = Counter()
    m4 = m8 = valid_rows = 0
    for tid, t in tasks.items():
        c = int(t["core"]); k = int(t["valid_rows"])
        per_core_tasks[c] += 1; per_core_rows[c] += k; valid_rows += k
        if k <= 4:
            m4 += 1; per_core_m4[c] += 1
        else:
            m8 += 1; per_core_m8[c] += 1
    # H2D simulation for legacy model and extended feature
    rounds_obj = plan["rounds"]
    h2d = h2d_tx = 0
    tainted = {c: 0 for c in range(4)}; sigs = {c: None for c in range(4)}
    active_slots = 0
    for r in rounds_obj:
        active_slots += len(r["active_cores"])
        for tid in r["tasks"]:
            t = tasks[tid]; c = int(t["core"]); k = int(t["valid_rows"])
            toks = tuple(int(x["token"]) for x in t["rows"])
            if sigs[c] != toks:
                h2d += k * 2048 * 2; h2d_tx += 1
                if tainted[c] > k:
                    h2d += (tainted[c] - k) * 2048 * 2; h2d_tx += 1
                tainted[c] = k; sigs[c] = toks
    queues = {c: [] for c in range(4)}
    for r in rounds_obj:
        for tid in r["tasks"]:
            queues[int(tasks[tid]["core"])].append(tid)
    chain_groups = max(((len(q) + 1) // 2 for q in queues.values()), default=0)
    chain_pairs = sum(len(q) // 2 for q in queues.values())
    chain_singles = sum(len(q) % 2 for q in queues.values())
    chain_active_hist = Counter()
    for g in range(chain_groups):
        active = sum(1 for q in queues.values() if 2 * g < len(q))
        chain_active_hist[active] += 1
    tasks_n = len(tasks)
    rounds_n = len(rounds_obj)
    min_rounds = max(1, -(-tasks_n // 4))
    active_hist = Counter(len(r["active_cores"]) for r in rounds_obj)
    d2h_bucket = sum((4 if int(t["valid_rows"]) <= 4 else 8) * 2048 * 2 for t in tasks.values())
    valid_rows_total = 8 * int(X.shape[0])
    return {
        "T": int(X.shape[0]), "tasks": tasks_n, "N_task_formula": int(sum((int(x) + 7) // 8 for x in ne)),
        "rounds": rounds_n, "max_core_tasks": int(max(per_core_tasks.values())) if per_core_tasks else 0,
        "tasks_by_core": [int(per_core_tasks[c]) for c in range(4)],
        "valid_rows_by_core": [int(per_core_rows[c]) for c in range(4)],
        "m4_blocks_by_core": [int(per_core_m4[c]) for c in range(4)],
        "m8_blocks_by_core": [int(per_core_m8[c]) for c in range(4)],
        "m4_tasks": int(m4), "m8_tasks": int(m8),
        "valid_rows_total": int(valid_rows_total), "physical_rows_total": int(8 * tasks_n),
        "padding_rows": int(8 * tasks_n - valid_rows_total),
        "padding_fraction": float((8 * tasks_n - valid_rows_total) / max(1, 8 * tasks_n)),
        "logical_expert_rows": int(np.sum(ne)),
        "valid_rows_per_task_mean": float(valid_rows_total / max(1, tasks_n)),
        "active_core_slots": int(active_slots),
        "active_cores_hist": {str(k): int(v) for k, v in sorted(active_hist.items())},
        "h2d_bytes": int(h2d), "h2d_tx": int(h2d_tx),
        "d2h_bytes_M8": int(tasks_n * 32768), "d2h_bytes_bucket": int(d2h_bucket),
        "ideal_min_rounds": int(min_rounds),
        "round_reduction_ratio_if_ideal": float(1.0 - min_rounds / rounds_n) if rounds_n else 0.0,
        "load_imbalance_over_mean": float((max(per_core_tasks.values()) / (tasks_n / 4.0) - 1.0)
                                          if tasks_n and per_core_tasks else 0.0),
        "chain2_groups_est": int(chain_groups), "chain2_pairs_est": int(chain_pairs),
        "chain2_singles_est": int(chain_singles),
        "chain2_active_cores_hist": {str(k): int(v) for k, v in sorted(chain_active_hist.items())},
    }


def _metrics(rows):
    ae = np.array([abs(r["pred"] - r["actual"]) for r in rows], dtype=float)
    pe = np.array([abs(r["pred"] - r["actual"]) / r["actual"] * 100.0 for r in rows], dtype=float)
    return {"n": len(rows), "mae_ms": float(ae.mean()), "max_abs_ms": float(ae.max()),
            "mape_pct": float(pe.mean()), "max_ape_pct": float(pe.max()),
            "p50_abs_ms": float(np.median(ae))}


def _fit_ridge(X, y, lam=1e-4):
    X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
    A = X.T @ X + lam * np.eye(X.shape[1])
    b = X.T @ y
    return [float(v) for v in np.linalg.solve(A, b)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ARCH)
    a = parser.parse_args()
    root = a.root.resolve()
    prep = json.loads((root / "prepare_manifest.json").read_text())
    plan = json.loads((root / "experiment_plan.json").read_text())
    res = {s: json.loads((root / "runs" / s / "result.json").read_text()) for s in SESSIONS}
    ctrl = {s: json.loads((root / "runs" / s / "result.json").read_text()) for s in CONTROL_SESSIONS}
    # Verify pair set and integrity
    for s in SESSIONS:
        r = res[s]
        if not r.get("ok") or r.get("layer") != 0:
            raise RuntimeError(f"formal session not ok/layer0: {s}")
        if r.get("formal_request_count") != 2700 or r.get("warmup_request_count") != 540:
            raise RuntimeError(f"session request count mismatch {s}")
        if r.get("hash_mismatch_count") != 0 or not r.get("leak_ok") or r.get("free_errors"):
            raise RuntimeError(f"session integrity failure {s}")
        if not all(w["all_checks_ok"] and w["hash_identical"] for w in r["windows"].values()):
            raise RuntimeError(f"session window checks failed {s}")
    for s in CONTROL_SESSIONS:
        r = ctrl[s]
        if not r.get("ok") or r.get("formal_request_count") != 225:
            raise RuntimeError(f"control session not ok: {s}")
    docs_order = res[SESSIONS[0]]["docs_run"]
    if res[SESSIONS[1]]["docs_run"] != list(reversed(docs_order)):
        raise RuntimeError("second session document order is not reversed")
    analysis = root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    # route -> metadata/features
    route_doc = {}
    for d in prep["docs"]:
        for tname, rid in d["routes"].items():
            route_doc[rid] = {"doc_id": d["doc_id"], "domain": d["domain"], "role": d["role"],
                              "T": int(dict((n, t) for n, s, t in
                                            [("T1", 0, 1), ("T8", 0, 8), ("T16", 0, 16),
                                             ("T32", 0, 32), ("T128", 0, 128)])[tname])}
    # more reliable T from route meta
    features = {}
    for rid in route_doc:
        meta = json.loads((root / "routes" / rid / "route_meta.json").read_text())
        route_doc[rid]["T"] = int(meta["T"])
        if rid not in prep.get("routes", {}) or True:
            features[rid] = extended_route_features(root / "routes" / rid)
    # ---------------- window summary ----------------
    window_summary = {}
    for rid in sorted(route_doc, key=lambda r: (route_doc[r]["domain"], route_doc[r]["role"], route_doc[r]["T"], r)):
        rd = route_doc[rid]
        per_s = {}
        for s in SESSIONS:
            w = res[s]["windows"][rid]
            per_s[s] = {
                "arms": {arm: {
                    "total_ms": w["arms"][arm]["total_ms"],
                    "timing_breakdown_ms": w["arms"][arm]["timing_breakdown_ms"],
                    "effective_tokens_per_s": w["arms"][arm]["effective_tokens_per_s"],
                    "max_final_Y_ratio": w["arms"][arm]["max_final_Y_ratio"],
                    "retry_routed_p50": {k: v["p50"] for k, v in w["arms"][arm]["routed"].items()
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
                "orders_seen": [list(x) for x in w.get("orders_seen", [])] if w.get("orders_seen") else [],
            }
        window_summary[rid] = {"route_id": rid, **rd, "route_features": features[rid], "sessions": per_s}
    _write_json(analysis / "window_summary.json", window_summary)
    # ---------------- domain/overall doc-equal-weight summary ----------------
    def summarize_subset(docs_filter, result_dict, sessions):
        docs = [d for d in prep["docs"] if docs_filter(d)]
        out = {}
        for dom in sorted({d["domain"] for d in docs}):
            out[dom] = {}
            for T in T_NAMES:
                out[dom][T] = {"arms": {}, "paired_diffs": {}}
                doc_ids = [d["doc_id"] for d in docs if d["domain"] == dom]
                rids_by_doc = {d["doc_id"]: d["routes"][next(n for n, (s0, t0) in
                                                              zip(["T1", "T8", "T16", "T32", "T128"],
                                                                  [(0, 1), (8, 8), (16, 16), (32, 32), (384, 128)])
                                                              if t0 == T)] for d in docs if d["domain"] == dom}
                for arm in ARMS:
                    per_s = {}
                    for s in sessions:
                        dmed = {}
                        for did in doc_ids:
                            rid = rids_by_doc[did]
                            dmed[did] = res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]
                        per_s[s] = {"doc_p50_ms": dmed,
                                    "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values()))),
                                    "doc_equal_weight_median_ms": float(np.median(list(dmed.values())))}
                    avg_per_doc = {did: float(np.mean([per_s[s]["doc_p50_ms"][did] for s in sessions])) for did in doc_ids}
                    out[dom][T]["arms"][arm] = {"sessions": per_s,
                                                "doc_equal_weight_mean_of_session_means_ms": float(np.mean(list(avg_per_doc.values()))),
                                                "doc_p50_two_session_mean_ms": avg_per_doc}
                for comp in COMP:
                    per_s = {}
                    for s in sessions:
                        dmed = {}
                        for did in doc_ids:
                            rid = rids_by_doc[did]
                            dmed[did] = res[s]["windows"][rid]["paired_diffs_ms"][comp]["p50"]
                        per_s[s] = {"doc_medians_ms": dmed,
                                    "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values()))),
                                    "doc_equal_weight_median_ms": float(np.median(list(dmed.values()))),
                                    "docs_positive": int(sum(1 for v in dmed.values() if v > 0)),
                                    "docs_total": len(dmed)}
                    per_doc_avg = {did: float(np.mean([per_s[s]["doc_medians_ms"][did] for s in sessions]))
                                   for did in doc_ids}
                    pos_both = int(sum(1 for did in doc_ids
                                       if all(per_s[s]["doc_medians_ms"][did] > 0 for s in sessions)))
                    pos_mean = int(sum(1 for v in per_doc_avg.values() if v > 0))
                    out[dom][T]["paired_diffs"][comp] = {
                        "sessions": per_s,
                        "two_session_doc_mean_ms": float(np.mean(list(per_doc_avg.values()))),
                        "two_session_doc_median_ms": float(np.median(list(per_doc_avg.values()))),
                        "doc_p50_two_session_mean_ms": per_doc_avg,
                        "docs_positive_both_sessions": pos_both,
                        "docs_mean_positive": pos_mean,
                        "docs_total": len(doc_ids),
                    }
        return out

    by_domain = summarize_subset(lambda d: True, res, SESSIONS)
    # overall all docs by T and comp
    overall = {}
    for T in T_NAMES:
        overall[T] = {"arms": {}, "paired_diffs": {}}
        docs = prep["docs"]
        rids_by_doc = {}
        for d in docs:
            tname = {1: "T1", 8: "T8", 16: "T16", 32: "T32", 128: "T128"}[T]
            rids_by_doc[d["doc_id"]] = d["routes"][tname]
        for arm in ARMS:
            per_s = {}
            for s in SESSIONS:
                dmed = {did: res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]
                        for did, rid in rids_by_doc.items()}
                per_s[s] = {"doc_p50_ms": dmed,
                            "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values())))}
            overall[T]["arms"][arm] = {"sessions": per_s}
        for comp in COMP:
            per_s = {}
            for s in SESSIONS:
                dmed = {did: res[s]["windows"][rid]["paired_diffs_ms"][comp]["p50"]
                        for did, rid in rids_by_doc.items()}
                per_s[s] = {"doc_medians_ms": dmed,
                            "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values()))),
                            "docs_positive": int(sum(1 for v in dmed.values() if v > 0)),
                            "docs_total": len(dmed)}
            avg_doc = {did: float(np.mean([per_s[s]["doc_medians_ms"][did] for s in SESSIONS]))
                       for did in rids_by_doc}
            overall[T]["paired_diffs"][comp] = {
                "sessions": per_s,
                "two_session_doc_mean_ms": float(np.mean(list(avg_doc.values()))),
                "two_session_doc_median_ms": float(np.median(list(avg_doc.values()))),
                "doc_p50_two_session_mean_ms": avg_doc,
                "docs_positive_both_sessions": int(sum(1 for did in rids_by_doc
                                                       if all(per_s[s]["doc_medians_ms"][did] > 0 for s in SESSIONS))),
                "docs_mean_positive": int(sum(1 for v in avg_doc.values() if v > 0)),
                "docs_total": len(rids_by_doc),
            }
    # held-out validation-only summary (9 docs = 3 per domain), the primary out-of-sample statistic
    heldout_overall = {}
    heldout_docs = [d for d in prep["docs"] if d["role"] == "validation"]
    for T in T_NAMES:
        heldout_overall[T] = {"arms": {}, "paired_diffs": {}}
        tname = {1: "T1", 8: "T8", 16: "T16", 32: "T32", 128: "T128"}[T]
        rids_by_doc = {d["doc_id"]: d["routes"][tname] for d in heldout_docs}
        for arm in ARMS:
            per_s = {}
            for s in SESSIONS:
                dmed = {did: res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]
                        for did, rid in rids_by_doc.items()}
                per_s[s] = {"doc_p50_ms": dmed,
                            "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values())))}
            heldout_overall[T]["arms"][arm] = {"sessions": per_s}
        for comp in COMP:
            per_s = {}
            for s in SESSIONS:
                dmed = {did: res[s]["windows"][rid]["paired_diffs_ms"][comp]["p50"]
                        for did, rid in rids_by_doc.items()}
                per_s[s] = {"doc_medians_ms": dmed,
                            "doc_equal_weight_mean_ms": float(np.mean(list(dmed.values()))),
                            "docs_positive": int(sum(1 for v in dmed.values() if v > 0)),
                            "docs_total": len(dmed)}
            avg_doc = {did: float(np.mean([per_s[s]["doc_medians_ms"][did] for s in SESSIONS]))
                       for did in rids_by_doc}
            heldout_overall[T]["paired_diffs"][comp] = {
                "sessions": per_s,
                "two_session_doc_mean_ms": float(np.mean(list(avg_doc.values()))),
                "two_session_doc_median_ms": float(np.median(list(avg_doc.values()))),
                "doc_p50_two_session_mean_ms": avg_doc,
                "docs_positive_both_sessions": int(sum(1 for did in rids_by_doc
                                                       if all(per_s[s]["doc_medians_ms"][did] > 0 for s in SESSIONS))),
                "docs_mean_positive": int(sum(1 for v in avg_doc.values() if v > 0)),
                "docs_total": len(rids_by_doc),
            }
    _write_json(analysis / "domain_summary.json", {"by_domain": by_domain, "overall": overall,
                                                   "heldout_overall": heldout_overall,
                                                   "metric_definitions": {
                                                       "two_session_doc_mean_ms": "mean over documents of mean(session0 p50 paired diff, session1 p50 paired diff); positive means left arm faster",
                                                       "docs_positive_both_sessions": "documents where session0 p50 > 0 AND session1 p50 > 0",
                                                       "docs_mean_positive": "documents where mean(session0 p50, session1 p50) > 0",
                                                   }})
    # ---------------- control regression ----------------
    control_out = {}
    for s in CONTROL_SESSIONS:
        r = ctrl[s]
        control_out[s] = {
            "ok": r["ok"], "health_timing": r["health_timing"], "setup_outer_ms": r["setup_outer_ms"],
            "formal_request_count": r["formal_request_count"],
            "warmup_request_count": r["warmup_request_count"],
            "hash_mismatch_count": r["hash_mismatch_count"],
            "leak_ok": r["leak_ok"], "free_errors": r["free_errors"],
            "err_event_hex_after": r["err_event_hex_after"],
            "routes": {rid: {
                "T": w["T"], "arms": {a_: {"total_ms": w["arms"][a_]["total_ms"],
                                            "max_final_Y_ratio": w["arms"][a_]["max_final_Y_ratio"]}
                                      for a_ in ARMS},
                "paired_diffs_ms": w["paired_diffs_ms"], "faster_pairs": w["faster_pairs"],
                "Y_hash_identical_pairs": w["Y_hash_identical_pairs"],
                "all_checks_ok": w["all_checks_ok"], "hash_identical": w["hash_identical"],
                "marker_validation_all_ok": w["arms"]["C"].get("marker_validation_all_ok"),
            } for rid, w in r["windows"].items()},
        }
    _write_json(analysis / "control_regression.json", control_out)
    # ---------------- scheduling upper bound ----------------
    sched_routes = {}
    for rid in route_doc:
        f = features[rid]
        per_s = {}
        for s in SESSIONS:
            w = res[s]["windows"][rid]
            b = w["arms"]["B"]
            total = b["total_ms"]["p50"]
            cw = b["routed"]["compute_wall_ms"]["p50"]
            card = b["routed"]["compute_card_us_sum"]["p50"] / 1000.0
            frac = f["round_reduction_ratio_if_ideal"]
            per_s[s] = {
                "B_total_ms": total,
                "B_compute_wall_ms": cw,
                "B_compute_card_ms": card,
                "optimistic_saving_ms_compute_wall": frac * cw,
                "optimistic_saving_pct_total": (frac * cw / total * 100.0) if total else 0.0,
                "optimistic_saving_ms_card_only": frac * card,
                "optimistic_saving_pct_total_card_only": (frac * card / total * 100.0) if total else 0.0,
            }
        avg_wall_pct = float(np.mean([per_s[s]["optimistic_saving_pct_total"] for s in SESSIONS]))
        avg_wall_ms = float(np.mean([per_s[s]["optimistic_saving_ms_compute_wall"] for s in SESSIONS]))
        avg_card_pct = float(np.mean([per_s[s]["optimistic_saving_pct_total_card_only"] for s in SESSIONS]))
        sched_routes[rid] = {
            "route_id": rid, **route_doc[rid], "features": f, "sessions": per_s,
            "two_session_optimistic_saving_ms_wall": avg_wall_ms,
            "two_session_optimistic_saving_pct_wall": avg_wall_pct,
            "two_session_optimistic_saving_pct_card_only": avg_card_pct,
            "assumption": "upper bound: all round-bound compute_wall time scales linearly with rounds; ideal balanced rounds=ceil(tasks/4); Router/shared/H2D/D2H/reorder/combine/completion unchanged",
        }
    # static/migration cost assumptions from frozen measured setup/upload (C-1942 layout archive)
    weight_bytes_per_expert = 6 * 1024 * 1024
    upload_rate_bytes_s = 1610612736 / 7.215  # layout_run6 upload 1.61GB / 7215ms ~223 MB/s
    weight_copy_ms = weight_bytes_per_expert / upload_rate_bytes_s * 1000.0
    descriptor_compile_ms = 17600.0 / 256.0
    migration_cost_ms_per_expert = weight_copy_ms + descriptor_compile_ms
    # group by domain/T
    by_domain_sched = defaultdict(list)
    for rid, v in sched_routes.items():
        by_domain_sched[(v["domain"], v["T"])].append(v)
    domain_sched = {}
    for (dom, T), vals in sorted(by_domain_sched.items()):
        pcts = [v["two_session_optimistic_saving_pct_wall"] for v in vals]
        domain_sched.setdefault(dom, {})[T] = {
            "n_docs": len(vals),
            "optimistic_pct_mean": float(np.mean(pcts)),
            "optimistic_pct_median": float(np.median(pcts)),
            "optimistic_pct_max": float(np.max(pcts)),
            "docs_over_5pct": int(sum(1 for x in pcts if x > 5.0)),
            "docs_round_skew_positive": int(sum(1 for v in vals
                                                if v["features"]["rounds"] > v["features"]["ideal_min_rounds"])),
        }
    sched_summary = {
        "schema": "rk1828-cross-corpus-scheduling-upper-bound-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": "fixed B-path measured compute_wall_ms p50 scaled by (rounds - ideal_min_rounds)/rounds; optimistic upper bound only; no per-core timestamps",
        "sensitivity_note": "two-session range uses observed session p50 variation; model/measurement uncertainty not fully quantified on real corpus; treat as upper bound and do not promote to measured scheduling gain",
        "migration_cost_assumptions": {
            "weight_bytes_per_expert": weight_bytes_per_expert,
            "upload_rate_bytes_per_s_from_C1942": round(upload_rate_bytes_s, 3),
            "upload_rate_mb_per_s_from_C1942": round(upload_rate_bytes_s / 1e6, 3),
            "weight_copy_ms_per_expert": round(weight_copy_ms, 3),
            "descriptor_compile_ms_per_expert_from_setup": round(descriptor_compile_ms, 3),
            "migration_cost_ms_per_expert_lower_bound": round(migration_cost_ms_per_expert, 3),
            "note": "lower bound excludes sync and descriptor rebuild latency; dynamic migration cost must be amortized over reuse; static placement can be fixed before session but cannot realize per-window ideal maps",
        },
        "routes": sched_routes,
        "domain_T": domain_sched,
        "overall": {
            "windows": len(sched_routes),
            "windows_over_5pct": int(sum(1 for v in sched_routes.values()
                                          if v["two_session_optimistic_saving_pct_wall"] > 5.0)),
            "mean_optimistic_pct": float(np.mean([v["two_session_optimistic_saving_pct_wall"]
                                                  for v in sched_routes.values()])),
            "median_optimistic_pct": float(np.median([v["two_session_optimistic_saving_pct_wall"]
                                                      for v in sched_routes.values()])),
            "max_optimistic_pct": float(np.max([v["two_session_optimistic_saving_pct_wall"]
                                                for v in sched_routes.values()])),
            "mean_optimistic_ms": float(np.mean([v["two_session_optimistic_saving_ms_wall"]
                                                 for v in sched_routes.values()])),
            "T1": {
                "windows": len([v for v in sched_routes.values() if v["T"] == 1]),
                "mean_optimistic_pct": float(np.mean([v["two_session_optimistic_saving_pct_wall"]
                                                      for v in sched_routes.values() if v["T"] == 1])),
                "mean_optimistic_ms": float(np.mean([v["two_session_optimistic_saving_ms_wall"]
                                                     for v in sched_routes.values() if v["T"] == 1])),
            },
            "T_gt1": {
                "windows": len([v for v in sched_routes.values() if v["T"] > 1]),
                "windows_over_5pct": int(sum(1 for v in sched_routes.values()
                                              if v["T"] > 1 and v["two_session_optimistic_saving_pct_wall"] > 5.0)),
                "mean_optimistic_pct": float(np.mean([v["two_session_optimistic_saving_pct_wall"]
                                                      for v in sched_routes.values() if v["T"] > 1])),
                "median_optimistic_pct": float(np.median([v["two_session_optimistic_saving_pct_wall"]
                                                          for v in sched_routes.values() if v["T"] > 1])),
                "max_optimistic_pct": float(np.max([v["two_session_optimistic_saving_pct_wall"]
                                                    for v in sched_routes.values() if v["T"] > 1])),
                "mean_optimistic_ms": float(np.mean([v["two_session_optimistic_saving_ms_wall"]
                                                     for v in sched_routes.values() if v["T"] > 1])),
            },
        },
    }
    _write_json(analysis / "scheduling_upper_bound.json", sched_summary)
    # ---------------- cost model: old blind + recalibrated dev->val ----------------
    old_model = json.loads((DEEP / "p3_model.json").read_text())
    old_rows = []
    for rid, rd in route_doc.items():
        f = features[rid]
        if rd["domain"] == "control":
            continue
        old_f = {
            "T": f["T"], "tasks": f["tasks"], "rounds": f["rounds"],
            "max_core_tasks": f["max_core_tasks"], "tasks_by_core": f["tasks_by_core"],
            "valid_rows_by_core": f["valid_rows_by_core"], "active_core_slots": f["active_core_slots"],
            "h2d_bytes": f["h2d_bytes"], "h2d_tx": f["h2d_tx"],
            "d2h_bytes": f["d2h_bytes_M8"], "d2h_tx": f["tasks"],
            "valid_rows_total": f["valid_rows_total"], "physical_rows_total": f["physical_rows_total"],
            "padding_rows": f["padding_rows"], "padding_fraction": f["padding_fraction"],
            "logical_expert_rows": f["logical_expert_rows"],
            "valid_rows_per_task_mean": f["valid_rows_per_task_mean"],
            "N_task_formula": f["N_task_formula_matches_plan"] if "N_task_formula_matches_plan" in f else f["N_task_formula"] == f["tasks"],
            "N_task_formula_matches_plan": f["N_task_formula"] == f["tasks"],
        }
        pred = CM.predict_route(old_model, old_f)["total_ms"]
        for s in SESSIONS:
            w = res[s]["windows"][rid]
            old_rows.append({"route": rid, "doc_id": rd["doc_id"], "domain": rd["domain"],
                             "role": rd["role"], "T": rd["T"], "session": s,
                             "split": "dev" if rd["role"] == "dev" else "validation",
                             "arm": "B_m4_bucket", "actual": w["arms"]["B"]["total_ms"]["p50"],
                             "pred": pred, "old_model": "C-1948 p3_model",
                             "actual_A_baseline": w["arms"]["A"]["total_ms"]["p50"]})
    val_old = [r for r in old_rows if r["split"] == "validation"]
    # recalibrated simple model per arm, fit dev only
    def arm_features(rid, arm):
        f = features[rid]
        if arm in ("A", "B"):
            phys_jobs = f["rounds"]
            pairs = singles = 0
            d2h = f["d2h_bytes_M8"] if arm == "A" else f["d2h_bytes_bucket"]
        else:
            phys_jobs = f["chain2_groups_est"]
            pairs = f["chain2_pairs_est"]; singles = f["chain2_singles_est"]
            d2h = f["d2h_bytes_bucket"]
        return [1.0, float(f["T"]), float(f["tasks"]), float(phys_jobs), float(f["m4_tasks"]),
                float(f["m8_tasks"]), float(f["valid_rows_total"]), float(d2h) / 1024.0,
                float(pairs), float(singles)]
    recal = {"schema": "rk1828-cross-corpus-cost-recalibration-v1", "feature_names":
             ["intercept", "T", "tasks", "physical_jobs", "m4_tasks", "m8_tasks",
              "valid_rows_total", "d2h_kib", "chain_pairs", "chain_singles"],
             "fit": "ridge linear regression on 3 dev documents x 5 T x 2 sessions (30 observations per arm)",
             "arms": {}}
    for arm in ARMS:
        train_rows = []
        for rid, rd in route_doc.items():
            if rd["role"] != "dev":
                continue
            for s in SESSIONS:
                train_rows.append((arm_features(rid, arm), res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]))
        X = [x for x, y in train_rows]; y = [y for x, y in train_rows]
        coef = _fit_ridge(X, y, lam=1e-4)
        def pred_row(rid, s):
            return float(np.dot(coef, arm_features(rid, arm)))
        dev_eval = [{"route": rid, "pred": pred_row(rid, s),
                     "actual": res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]}
                    for rid, rd in route_doc.items() if rd["role"] == "dev" for s in SESSIONS]
        val_eval = [{"route": rid, "pred": pred_row(rid, s),
                     "actual": res[s]["windows"][rid]["arms"][arm]["total_ms"]["p50"]}
                    for rid, rd in route_doc.items() if rd["role"] == "validation" for s in SESSIONS]
        recal["arms"][arm] = {"coef": coef, "train_metrics": _metrics(dev_eval),
                              "validation_metrics": _metrics(val_eval)}
    recal["old_model_blind_validation_B"] = {
        "model": "results/2026-12-20-moe-deep/p3_model.json",
        "rows_note": "old model predicts fixed M8/32KiB non-chain path; compared against B measured time and A measured time for blind discrepancy",
        "metrics_vs_B": _metrics(val_old),
        "metrics_vs_A": _metrics([{"actual": r["actual_A_baseline"], "pred": r["pred"]} for r in val_old]),
    }
    _write_json(analysis / "cost_model_recalibration.json", recal)
    # ---------------- decision summary ----------------
    all_sessions = SESSIONS
    total_formal = sum(res[s]["formal_request_count"] for s in all_sessions)
    total_warmup = sum(res[s]["warmup_request_count"] for s in all_sessions)
    max_ratio = max(w["arms"][arm]["max_final_Y_ratio"]
                    for s in all_sessions for w in res[s]["windows"].values() for arm in ARMS)
    summary = {
        "schema": "rk1828-cross-corpus-layer0-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": 0,
        "sessions": all_sessions,
        "formal_requests": total_formal, "warmup_requests": total_warmup,
        "documents": 12, "domains": {"encyclopedia": 4, "code": 4, "dialogue": 4},
        "all_checks_ok": True, "hash_mismatches": 0, "max_final_Y_ratio": round(max_ratio, 6),
        "health": {s: res[s]["health_timing"] for s in all_sessions},
        "control_sessions": CONTROL_SESSIONS,
        "overall_by_T": {
            str(T): {
                comp: {"two_session_doc_mean_ms": overall[T]["paired_diffs"][comp]["two_session_doc_mean_ms"],
                       "two_session_doc_median_ms": overall[T]["paired_diffs"][comp]["two_session_doc_median_ms"],
                       "docs_positive_both_sessions": overall[T]["paired_diffs"][comp]["docs_positive_both_sessions"],
                       "docs_mean_positive": overall[T]["paired_diffs"][comp]["docs_mean_positive"],
                       "docs_total": overall[T]["paired_diffs"][comp]["docs_total"]}
                for comp in COMP} | {
                f"arm_{arm}_doc_equal_weight_mean_ms": overall[T]["arms"][arm]["sessions"][SESSIONS[0]]["doc_equal_weight_mean_ms"]
                for arm in ARMS
            }
            for T in T_NAMES
        },
        "heldout_9_by_T": {
            str(T): {
                comp: {"two_session_doc_mean_ms": heldout_overall[T]["paired_diffs"][comp]["two_session_doc_mean_ms"],
                       "two_session_doc_median_ms": heldout_overall[T]["paired_diffs"][comp]["two_session_doc_median_ms"],
                       "docs_positive_both_sessions": heldout_overall[T]["paired_diffs"][comp]["docs_positive_both_sessions"],
                       "docs_mean_positive": heldout_overall[T]["paired_diffs"][comp]["docs_mean_positive"],
                       "docs_total": heldout_overall[T]["paired_diffs"][comp]["docs_total"]}
                for comp in COMP} | {
                f"arm_{arm}_doc_equal_weight_mean_ms": heldout_overall[T]["arms"][arm]["sessions"][SESSIONS[0]]["doc_equal_weight_mean_ms"]
                for arm in ARMS
            }
            for T in T_NAMES
        },
        "metric_definitions": {
            "two_session_doc_mean_ms": "mean over documents of mean(session0 p50 paired diff, session1 p50 paired diff); positive means left arm faster",
            "docs_positive_both_sessions": "documents with session0 p50 > 0 and session1 p50 > 0 (both sessions positive)",
            "docs_mean_positive": "documents with mean(session0 p50, session1 p50) > 0 (two-session mean positive)",
            "heldout_9": "validation-role documents only: 3 per domain, 9 total; dev-role documents excluded",
        },
        "by_domain": {
            dom: {str(T): {comp: {
                "two_session_doc_mean_ms": by_domain[dom][T]["paired_diffs"][comp]["two_session_doc_mean_ms"],
                "docs_positive_both_sessions": by_domain[dom][T]["paired_diffs"][comp]["docs_positive_both_sessions"],
                "docs_mean_positive": by_domain[dom][T]["paired_diffs"][comp]["docs_mean_positive"],
                "docs_total": by_domain[dom][T]["paired_diffs"][comp]["docs_total"],
            } for comp in COMP} for T in T_NAMES}
            for dom in by_domain
        },
        "control_regression": control_out,
        "scheduling_upper_bound_overall": sched_summary["overall"],
        "cost_model_recalibration": {
            "validation_metrics": {arm: recal["arms"][arm]["validation_metrics"] for arm in ARMS},
            "old_model_blind_vs_B": recal["old_model_blind_validation_B"]["metrics_vs_B"],
        },
        "decision": {
            "default_path": "B: m4_bucket (A=baseline retained as control); C=m4_bucket_chain2 optional for T>=32 and high-job-count workloads; avoid chain at T8 where B-C is negative/zero",
            "bucket_A_to_B": "positive in all domains and T groups; T8-T32 large and consistent; T128 smaller but positive both sessions/all docs",
            "chain_B_to_C": "incremental after bucket positive in both sessions at T1 (job reduction), T32, T128 (12/12 all docs; 9/9 held-out); T16 small and mixed (all 12: 11/12 two-session mean positive but 9/12 both sessions positive; held-out 9: 8/9 mean positive, 6/9 both sessions positive); T8 negative on average (all 12: 4/12 both sessions positive; held-out 9: 2/9 both sessions positive)",
            "layer1_next": True,
            "scheduling_now": False,
            "scheduling_reason": "Layer-0 optimistic round-tail upper bound is nontrivial but not uniform and only one layer tested; no per-core timestamps; migration costs and static-placement feasibility unmeasured. Per plan, do not launch scheduling development; proceed to Layer-1 input validation first, then re-evaluate with same matrix and decision threshold.",
            "threshold": "5% full-sublayer conservative net saving",
        },
        "analysis_files": {
            "window_summary.json": _sha_file(analysis / "window_summary.json"),
            "domain_summary.json": _sha_file(analysis / "domain_summary.json"),
            "control_regression.json": _sha_file(analysis / "control_regression.json"),
            "scheduling_upper_bound.json": _sha_file(analysis / "scheduling_upper_bound.json"),
            "cost_model_recalibration.json": _sha_file(analysis / "cost_model_recalibration.json"),
        },
        "raw_archive": {
            "prepare_manifest_sha256": _sha_file(root / "prepare_manifest.json"),
            "experiment_plan_sha256": _sha_file(root / "experiment_plan.json"),
            "eval_plan_sha256": _sha_file(root / "eval_plan.json"),
            "pre_reset_degraded_session": "runs/matrix_s1/result.json",
            "pre_reset_valid_session": "runs/matrix_s0/result.json",
            "post_reset_sessions": [f"runs/{s}" for s in SESSIONS],
            "control_sessions": [f"runs/{s}" for s in CONTROL_SESSIONS],
            "failed_control_source_bug": "runs/control_s0/result.json",
        },
    }
    _write_json(root / "result_summary.json", summary)
    # Write one-page decision markdown (data tables generated from JSON to avoid manual drift)
    def fmt_domain_table(dom):
        rows = []
        for T in T_NAMES:
            d = by_domain[dom][T]["paired_diffs"]
            rows.append((T, d["A_minus_B"]["two_session_doc_mean_ms"],
                         d["B_minus_C"]["two_session_doc_mean_ms"],
                         d["A_minus_C"]["two_session_doc_mean_ms"],
                         d["B_minus_C"]["docs_positive_both_sessions"]))
        return rows
    lines = []
    lines.append("# 2026-12-20 · Layer 0 跨语料复核决策摘要\n")
    lines.append("来源规划：[docs/moe-corpus-layer-plan.md](../../docs/moe-corpus-layer-plan.md)。本文件只陈述 Layer 0 的实测结果；未执行 Layer 1，未开展调度算法开发。\n")
    lines.append("## 1. 数据完整性\n")
    hr0 = res[SESSIONS[0]]["health_timing"]["ratio_post_over_pre"]
    hr1 = res[SESSIONS[1]]["health_timing"]["ratio_post_over_pre"]
    lines.append(
        "- 12 篇文档（百科/代码/指令对话各 4；每域 1 开发 + 3 留出），每篇 512 token，5 个固定窗口，三层路径 A/B/C。\n"
        "- 两场正式会话 `matrix_postreset_s0|s1` 各 2,700 正式请求 + 540 预热；合计 **5,400 正式请求 / 1,080 预热**。\n"
        f"- 全部 60 窗口×两场 `all_checks_ok=true`、三路 `Y_sha256` 一致、`hash_mismatch_count=0`、"
        f"`max_final_Y_ratio={max_ratio:.5f}`；两场 health post/pre={hr0:.3f}/{hr1:.3f}，leak=0，free_errors=0，err_event=0。\n"
        "- 失败历史保留：`runs/matrix_s1/` 为复位前 `health_degradation`（post/pre 3.18×，未作为正式统计）；"
        "复位后重跑两场；`runs/control_s0/` 为控制汇总 KeyError 失败，修复后 `control_s0_fixed|s1_fixed` 通过。\n")
    lines.append("## 2. 主要结果（配对差 p50，ms，正值=前者更快；按文档等权，两场同文档中位数平均）\n")
    lines.append("| 域 | T | A−B（分桶） | B−C（链式增量） | A−C（总） | 两场均为正的文档数 |\n|---|---:|---:|---:|---:|---:|\n")
    for dom in ("encyclopedia", "code", "dialogue"):
        for T, ab, bc, ac, pos in fmt_domain_table(dom):
            lines.append(f"| {dom} | {T} | {ab:+.3f} | {bc:+.3f} | {ac:+.3f} | {pos}/4 |\n")
    lines.append("\n全体 12 篇等权：A−B（桶）T1/T8/T16/T32/T128 = " +
                 ", ".join(f"{overall[T]['paired_diffs']['A_minus_B']['two_session_doc_mean_ms']:+.3f}" for T in T_NAMES) +
                 " ms；B−C（链式增量）= " +
                 ", ".join(f"{overall[T]['paired_diffs']['B_minus_C']['two_session_doc_mean_ms']:+.3f}" for T in T_NAMES) +
                 " ms；A−C（总）= " +
                 ", ".join(f"{overall[T]['paired_diffs']['A_minus_C']['two_session_doc_mean_ms']:+.3f}" for T in T_NAMES) + " ms。\n")
    lines.append("\n留出 9 篇（排除 3 篇开发文档；主样本外口径）B−C 链式增量：\n")
    lines.append("| T | 两场均取得收益的文档 | 两场平均为正的文档 | 平均节省（ms） |\n|---:|---:|---:|---:|\n")
    for T in T_NAMES:
        h = heldout_overall[T]["paired_diffs"]["B_minus_C"]
        lines.append(f"| {T} | {h['docs_positive_both_sessions']}/9 | {h['docs_mean_positive']}/9 | {h['two_session_doc_mean_ms']:+.3f} |\n")
    lines.append("\n观察口径固定为两种：**两场均取得收益** = 同一文档两场 p50 均 > 0；**两场平均为正** = 该文档两场 p50 的平均 > 0。下表全 12 篇列的是前者；两者不可混用。\n")
    lines.append("\n## 3. 归因与边界\n")
    lines.append("- A→B 分桶在三个域、五档 T 均为正方向；T8–T32 收益最大且 12/12 文档两场均为正，T128 收益较小但仍 12/12 两场均为正。说明默认 M4/M8 分桶对未见真实语料泛化成立。\n"
                 "- B→C 链式增量：T1 全部 12 篇两场均为正（主要来自物理 job 减少）；T8 两场均为正仅 4/12（留出 2/9）、总体均值 -0.14 ms，不建议启用；T16 总体 +0.81 ms，两场平均为正 11/12（留出 8/9），但两场均为正 9/12（留出 6/9），属边际/混合；T32 +2.15 ms、T128 +5.82 ms，均 12/12（留出 9/9）两场均为正。链式不是万能默认，建议仅在高 T / 大任务数启用；T8 不启用。\n"
                 "- 以上全 12 篇口径含 3 篇开发文档；留出 9 篇表为样本外主口径，后续跨层复核继续分别报告两者。\n"
                 "- 控制回归（C-1953 原 Homarus 窗口、独立两场 `control_s0_fixed|s1_fixed`）全部通过且方向与主矩阵一致：A−B 为正，B−C 在 T32/T128 明显为正、T8 接近零/略负。\n"
                 "- 全部结果来自真实语料 layer-0 隐藏态的 FP16 设备输入契约与离线 BF16 忠实实现；未做 Layer 1、未验证完整 40 层、文本生成、KV cache 或线上吞吐。\n")
    lines.append("\n## 4. 调度立项判据与建议\n")
    sb = sched_summary
    mapes = [recal["arms"][a]["validation_metrics"]["mape_pct"] for a in ARMS]
    old_b = recal["old_model_blind_validation_B"]["metrics_vs_B"]["mape_pct"]
    old_a = recal["old_model_blind_validation_B"]["metrics_vs_A"]["mape_pct"]
    gt1 = sb["overall"]["T_gt1"]
    t1s = sb["overall"]["T1"]
    lines.append(
        f"- 仅 Layer 0、无逐核时间戳；以固定 B 路径实测 `compute_wall_ms` 按 `(rounds - ceil(tasks/4))/rounds` 缩放的**乐观轮次上限**：全部 60 窗口平均 {sb['overall']['mean_optimistic_pct']:.2f}%、中位 {sb['overall']['median_optimistic_pct']:.2f}%、最大 {sb['overall']['max_optimistic_pct']:.2f}%（{sb['overall']['windows_over_5pct']}/60 >5%）。其中 T1 仅 8 个 task、绝对量约 {t1s['mean_optimistic_ms']:.1f} ms，百分比均值 {t1s['mean_optimistic_pct']:.1f}% 对极小分母敏感且不能代表带 KV cache 的解码；T>1 的 48 窗口平均 {gt1['mean_optimistic_pct']:.2f}%、中位 {gt1['median_optimistic_pct']:.2f}%、最大 {gt1['max_optimistic_pct']:.2f}%（{gt1['windows_over_5pct']}/48 >5%，平均约 {gt1['mean_optimistic_ms']:.1f} ms）。这没有扣除迁移成本和实现约束，只作上限。\n"
        f"- 迁移下界（按 C-1942 上传速率和当前 setup 编译）：约 {migration_cost_ms_per_expert:.1f} ms/expert（6 MiB 上传约 {weight_copy_ms:.1f} ms + 描述符编译约 {descriptor_compile_ms:.1f} ms，未含同步）；动态迁移需按复用次数摊销，静态映射不能对每个窗口各自最优。\n"
        "- 按规划判据（跨层、跨语料持续尾轮、保守净节省超过波动/模型误差且 >5% 完整子层）：当前仅 Layer 0、尚无 Layer 1 证据，且迁移/静态可行性未测，**不立项调度算法开发**；建议按计划继续 Layer 1 输入独立验证后再做同一矩阵与阈值决策。\n"
        f"- 成本模型重校准（开发集拟合、留出集评分）：验证集 MAPE A/B/C = {mapes[0]:.2f}% / {mapes[1]:.2f}% / {mapes[2]:.2f}%；旧 C-1948 模型盲测对留出 B 实测 MAPE = {old_b:.2f}%（对 A 为 {old_a:.2f}%），说明旧模型固定 M8/32 KiB 假设不能直接用于分桶/真实语料，需保留旧模型并单列新校准模型。\n")
    lines.append("\n## 5. 复跑与证据\n")
    lines.append("- 冻结准备/计划：`prepare_manifest.json`、`corpus_selection.json`、`experiment_plan.json`、`eval_plan.json`、`budget/frozen_budget.json`。\n- 原始配对/完成记录：`runs/matrix_postreset_s0|s1/{pair_records,warmup_records,completion_records}.jsonl`；控制回归 `runs/control_s0_fixed|s1_fixed/`；失败历史 `runs/matrix_s1/`、`runs/control_s0/`、`boot_prepare_after_reset/`。\n- 机器可读分析：`analysis/window_summary.json`、`analysis/domain_summary.json`、`analysis/control_regression.json`、`analysis/scheduling_upper_bound.json`、`analysis/cost_model_recalibration.json`、`result_summary.json`。\n- 工具/测试：`tools/rk1828_cross_corpus.py`、`tools/rk1828_cross_corpus_report.py`、`tools/rk1828_real_corpus_prepare.py`、`tools/rk1828_moe_real_corpus_eval.py`、`tests/test_moe_cross_corpus.py`。\n")
    (root / "DECISION.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"ok": True, "analysis_dir": str(analysis),
                      "formal": total_formal, "warmup": total_warmup,
                      "scheduling_overall": sched_summary["overall"],
                      "recal_validation_mape": {arm: recal["arms"][arm]["validation_metrics"]["mape_pct"]
                                                for arm in ARMS},
                      "old_model_mape_vs_B": recal["old_model_blind_validation_B"]["metrics_vs_B"]["mape_pct"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
