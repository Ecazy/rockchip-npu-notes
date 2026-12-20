#!/usr/bin/env python3
"""P3: route-distribution MoE cost model with held-out validation.

Features are derived from the frozen route plan only:
  N_task = sum_e ceil(n_e / 8)  (equals dispatch plan task count)
  per-core task counts, rounds = max core tasks, H2D bytes/transactions from
  the exact upload reuse simulator, D2H bytes = tasks*32768, padding rows.
Components calibrated on primary-route runs (p1+p2 route medians for top-level
CPU components; token_eval_full primary 5 internal routed components), then
validated on a held-out session (p3) and held-out alt route distributions.
"""
from __future__ import annotations
import argparse, json, sys, time, pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_dispatch as MD

WORKSPACE = HERE.parent
DEEP_ROOT = WORKSPACE / "results/2026-12-20-moe-deep"
OPT_ROOT = WORKSPACE / "results/2026-12-20-moe-opt"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
PRIMARY = ["R_T1_sample", "R_T8_sample", "R_T16_validation", "R_T32_calibration",
           "R_T128_seed2026121910"]
ALT = ["R_T8_alt", "R_T16_alt", "R_T32_alt", "R_T128_alt"]
ALL_ROUTES = PRIMARY + ALT
TOP_KEYS = ["router_cpu", "dispatch_cpu", "shared_branch", "final_gate_mul_add_cpu"]
INTERNAL_KEYS = ["h2d_ms", "compute_wall_ms", "compute_card_ms", "completion_reset_ms",
                 "completion_postcheck_ms", "d2h_ms", "reorder_ms", "combine_ms",
                 "completion_validate_ms"]


def _write_json(p: pathlib.Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(o, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def route_features(name: str) -> dict:
    d = B2_ROOT / "routes" / name
    X = np.load(d / "X.npy"); ids = np.load(d / "ids.npy"); alpha = np.load(d / "alpha.npy")
    plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
    T = int(X.shape[0]); tasks = plan["tasks"]; rounds = plan["rounds"]
    ne = np.bincount(ids.astype(int).ravel(), minlength=256)
    n_task_formula = int(sum((int(x) + 7) // 8 for x in ne))
    h2d = 0; h2d_tx = 0
    tainted = {c: 0 for c in range(4)}; sigs = {c: None for c in range(4)}
    per_core_tasks = {c: 0 for c in range(4)}; per_core_rows = {c: 0 for c in range(4)}
    active_slots = 0
    for r in rounds:
        active_slots += len(r["active_cores"])
        for tid in r["tasks"]:
            t = tasks[tid]; c = int(t["core"]); k = int(t["valid_rows"])
            toks = tuple(int(x["token"]) for x in t["rows"])
            per_core_tasks[c] += 1; per_core_rows[c] += k
            if sigs[c] != toks:
                h2d += k * 2048 * 2; h2d_tx += 1
                if tainted[c] > k:
                    h2d += (tainted[c] - k) * 2048 * 2; h2d_tx += 1
                tainted[c] = k; sigs[c] = toks
    n_tasks = len(tasks)
    physical_rows = n_tasks * 8
    valid_rows = 8 * T
    return {
        "route": name, "T": T, "tasks": n_tasks, "N_task_formula": n_task_formula,
        "N_task_formula_matches_plan": n_task_formula == n_tasks,
        "rounds": len(rounds), "max_core_tasks": max(per_core_tasks.values()),
        "tasks_by_core": [per_core_tasks[c] for c in range(4)],
        "valid_rows_by_core": [per_core_rows[c] for c in range(4)],
        "active_core_slots": active_slots,
        "h2d_bytes": h2d, "h2d_tx": h2d_tx,
        "d2h_bytes": n_tasks * 32768, "d2h_tx": n_tasks,
        "valid_rows_total": valid_rows, "physical_rows_total": physical_rows,
        "padding_rows": physical_rows - valid_rows,
        "padding_fraction": round((physical_rows - valid_rows) / max(1, physical_rows), 4),
        "logical_expert_rows": int(np.sum(ne)),
        "valid_rows_per_task_mean": round(valid_rows / max(1, n_tasks), 3),
    }


def _load_session_medians():
    sessions = {}
    for s in ["p1", "p2", "p3"]:
        d = json.loads((OPT_ROOT / f"runs/completion_bench_{s}/result.json").read_text())
        sessions[s] = {}
        for rn, c in d["conditions"].items():
            ss = c["formal"]["token"]
            med = {k: float(np.median([x["timing_breakdown_ms"][k] for x in ss])) for k in TOP_KEYS}
            med["routed_device"] = float(np.median([x["timing_breakdown_ms"]["routed_device"] for x in ss]))
            med["total_ms"] = float(np.median([x["total_ms"] for x in ss]))
            sessions[s][rn] = med
    return sessions


def _load_token_eval():
    te = json.loads((OPT_ROOT / "runs/token_eval_full/result.json").read_text())
    obs = {}
    for r in te["requests"]:
        if r["variant"] != "mixed_cpu_shared":
            continue
        q = r["routed"]
        obs[r["route"]] = {
            "T": r["T"], "total_ms": r["total_ms"],
            "top": {k: r["timing_breakdown_ms"][k] for k in TOP_KEYS},
            "routed_device": r["timing_breakdown_ms"]["routed_device"],
            "internal": {
                "h2d_ms": q["h2d_ms"], "compute_wall_ms": q["compute_wall_ms"],
                "compute_card_ms": q["compute_card_us_sum"] / 1000.0,
                "completion_reset_ms": q["completion_reset_ms"],
                "completion_postcheck_ms": q["completion_postcheck_ms"],
                "d2h_ms": q["d2h_ms"], "reorder_ms": q["reorder_ms"],
                "combine_ms": q["combine_ms"],
                "completion_validate_ms": q["completion_validate_ms"],
            },
            "h2d_bytes_observed": q["h2d_bytes"], "d2h_bytes": q["d2h_bytes"],
            "round_count": q["round_count"], "task_count": q["task_count"],
        }
    return obs


def load_measured():
    te = _load_token_eval()
    return te


def fit(model_path: pathlib.Path) -> dict:
    feats = {rn: route_features(rn) for rn in ALL_ROUTES}
    for rn, f in feats.items():
        if not f["N_task_formula_matches_plan"]:
            raise RuntimeError(f"N_task formula mismatch for {rn}")
        if f["rounds"] != f["max_core_tasks"]:
            raise RuntimeError(f"rounds != max core tasks for {rn}")
    sess = _load_session_medians()
    te = _load_token_eval()
    train = PRIMARY
    # top-level components fit on p1+p2 route medians
    train_med = {rn: {k: float(np.median([sess[s][rn][k] for s in ("p1", "p2")])) for k in TOP_KEYS}
                 for rn in train}
    coeffs = {}
    def fit_linear(keys, y):
        X = np.array([[1.0] + [feats[rn][k] for k in keys] for rn in train], dtype=float)
        p, *_ = np.linalg.lstsq(X, np.asarray(y, dtype=float), rcond=None)
        return [float(v) for v in p]
    for k, keys in [("router_cpu", ["T"]), ("shared_branch", ["T"]), ("final_gate_mul_add_cpu", ["T"]),
                    ("dispatch_cpu", ["T", "tasks"])]:
        coeffs[k] = {"keys": keys, "coef": fit_linear(keys, [train_med[rn][k] for rn in train]), "scale": 1.0}
    internal_specs = {
        "h2d_ms": (["h2d_bytes", "h2d_tx"], 1000.0),
        "compute_wall_ms": (["rounds", "tasks"], 1.0),
        "compute_card_ms": (["rounds"], 1.0),
        "completion_reset_ms": (["tasks"], 1.0),
        "completion_postcheck_ms": (["tasks"], 1.0),
        "d2h_ms": (["tasks"], 1.0),
        "reorder_ms": (["T"], 1.0),
        "combine_ms": (["T"], 1.0),
        "completion_validate_ms": (["tasks"], 1.0),
    }
    for k, (keys, scale) in internal_specs.items():
        X = np.array([[1.0] + [feats[rn][k2] for k2 in keys] for rn in train], dtype=float)
        y = np.array([te[rn]["internal"][k] for rn in train], dtype=float) * scale
        p, *_ = np.linalg.lstsq(X, y, rcond=None)
        coeffs[k] = {"keys": keys, "coef": [float(v) for v in p], "scale": scale}
    model = {
        "schema": "rk1828-moe-cost-model-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "target": "mixed_cpu_shared token-mode routed+shared+router complete request total_ms",
        "training": {"top_level_sessions": ["p1", "p2"], "route_medians": train,
                     "internal_source": "token_eval_full mixed_cpu_shared primary 5"},
        "validation": {"heldout_session": "p3", "heldout_distributions": ALT,
                       "token_eval_routes": ALL_ROUTES},
        "M": 8, "features_definition": {
            "N_task_formula": "sum_{e=0..255} ceil(n_e / 8)",
            "rounds": "max_core_tasks (one non-empty task per active core per round)",
            "h2d_bytes_h2d_tx": "exact upload reuse+zero-tail simulation from the dispatch plan",
            "d2h_bytes": "tasks * 32768 (full physical M=8 compact16 output)",
            "padding_fraction": "1 - (8*T) / (8*tasks)",
        },
        "route_features": feats, "coeffs": coeffs,
    }
    _write_json(model_path, model)
    return model


def predict_route(model: dict, feat: dict) -> dict:
    def eval_comp(name):
        spec = model["coeffs"][name]
        x = [1.0] + [feat[k] for k in spec["keys"]]
        return float(np.dot(spec["coef"], x)) / float(spec["scale"])
    top = {k: eval_comp(k) for k in TOP_KEYS}
    inter = {k: eval_comp(k) for k in INTERNAL_KEYS}
    # compute_card_ms is a sub-breakdown of compute_wall_ms, not an additive component.
    routed = sum(inter[k] for k in INTERNAL_KEYS if k != "compute_card_ms")
    total = sum(top.values()) + routed
    host_overhead = inter["compute_wall_ms"] - inter["compute_card_ms"]
    return {"top": top, "routed_internal": inter, "T_routed_device": routed,
            "T_execution_card": inter["compute_card_ms"],
            "T_host_submit_wait": host_overhead,
            "T_completion": inter["completion_reset_ms"] + inter["completion_postcheck_ms"] + inter["completion_validate_ms"],
            "total_ms": total}


def validate(model_path: pathlib.Path, out_path: pathlib.Path) -> dict:
    model = json.loads(model_path.read_text())
    feats = model["route_features"]
    sess = _load_session_medians()
    te = _load_token_eval()
    report = {"schema": "rk1828-moe-cost-model-validation-v1", "model_path": str(model_path),
              "validation": {}}
    def metrics(rows):
        ae = np.array([abs(r["pred_ms"] - r["actual_ms"]) for r in rows])
        pe = np.array([abs(r["pred_ms"] - r["actual_ms"]) / r["actual_ms"] * 100.0 for r in rows])
        return {"n": len(rows), "mae_ms": float(ae.mean()), "max_abs_ms": float(ae.max()),
                "mape_pct": float(pe.mean()), "max_ape_pct": float(pe.max()),
                "p50_abs_ms": float(np.median(ae))}
    # held-out session p3 route medians (primary 5)
    rows_p3 = []
    for rn in PRIMARY:
        pr = predict_route(model, feats[rn]); act = sess["p3"][rn]["total_ms"]
        rows_p3.append({"route": rn, "T": feats[rn]["T"], "actual_ms": act, "pred_ms": pr["total_ms"],
                        "error_ms": pr["total_ms"] - act,
                        "error_pct": (pr["total_ms"] - act) / act * 100.0,
                        "components": pr})
    rows_p3_gt1 = [r for r in rows_p3 if r["T"] > 1]
    report["validation"]["heldout_p3_session"] = {"rows": rows_p3, "metrics": metrics(rows_p3),
                                                  "metrics_T_gt1": metrics(rows_p3_gt1)}
    # token_eval_full all routes (mixed); alt4 are distribution held-out
    rows_te = []
    for rn in ALL_ROUTES:
        pr = predict_route(model, feats[rn]); act = te[rn]["total_ms"]
        rows_te.append({"route": rn, "T": feats[rn]["T"], "split": "primary" if rn in PRIMARY else "alt",
                        "actual_ms": act, "pred_ms": pr["total_ms"],
                        "error_ms": pr["total_ms"] - act,
                        "error_pct": (pr["total_ms"] - act) / act * 100.0,
                        "actual_routed_device_ms": te[rn]["routed_device"],
                        "pred_routed_device_ms": pr["T_routed_device"],
                        "components": pr})
    rows_alt = [r for r in rows_te if r["split"] == "alt"]
    rows_te_gt1 = [r for r in rows_te if r["T"] > 1]
    rows_alt_gt1 = [r for r in rows_alt if r["T"] > 1]
    report["validation"]["token_eval_full_all_routes"] = {"rows": rows_te, "metrics_all": metrics(rows_te),
                                                          "metrics_T_gt1": metrics(rows_te_gt1),
                                                          "metrics_alt": metrics(rows_alt),
                                                          "metrics_alt_T_gt1": metrics(rows_alt_gt1)}
    # internal component MAE on token_eval_full primary+alt (descriptive)
    comp_errs = {}
    for k in INTERNAL_KEYS:
        errs = []
        for rn in ALL_ROUTES:
            pr = predict_route(model, feats[rn])
            errs.append(pr["routed_internal"][k] - te[rn]["internal"][k])
        comp_errs[k] = {"mae_ms": float(np.mean(np.abs(errs))), "max_abs_ms": float(np.max(np.abs(errs)))}
    report["validation"]["internal_component_errors_token_eval"] = comp_errs
    # route feature/table summary with N_task formula and padding
    report["route_table"] = {rn: {"T": feats[rn]["T"], "N_task_formula": feats[rn]["N_task_formula"],
                                  "plan_tasks": feats[rn]["tasks"], "rounds": feats[rn]["rounds"],
                                  "tasks_by_core": feats[rn]["tasks_by_core"],
                                  "valid_rows_total": feats[rn]["valid_rows_total"],
                                  "physical_rows_total": feats[rn]["physical_rows_total"],
                                  "padding_fraction": feats[rn]["padding_fraction"],
                                  "h2d_bytes": feats[rn]["h2d_bytes"], "d2h_bytes": feats[rn]["d2h_bytes"]}
                              for rn in ALL_ROUTES}
    _write_json(out_path, report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fp = sub.add_parser("fit"); fp.add_argument("--model", type=pathlib.Path, default=DEEP_ROOT / "p3_model.json")
    vp = sub.add_parser("validate"); vp.add_argument("--model", type=pathlib.Path, default=DEEP_ROOT / "p3_model.json")
    vp.add_argument("--out", type=pathlib.Path, default=DEEP_ROOT / "p3_validation.json")
    pp = sub.add_parser("predict"); pp.add_argument("--model", type=pathlib.Path, default=DEEP_ROOT / "p3_model.json")
    pp.add_argument("--route", required=False)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        m = fit(a.model)
        print(json.dumps({"ok": True, "model": str(a.model), "routes": len(m["route_features"]),
                          "coeffs": {k: v["coef"] for k, v in m["coeffs"].items()}}, indent=2)); return 0
    if a.cmd == "validate":
        r = validate(a.model, a.out)
        print(json.dumps({"ok": True, "validation": {
            "p3_heldout": r["validation"]["heldout_p3_session"]["metrics"],
            "token_eval_all": r["validation"]["token_eval_full_all_routes"]["metrics_all"],
            "token_eval_alt": r["validation"]["token_eval_full_all_routes"]["metrics_alt"]}}, indent=2)); return 0
    m = json.loads(a.model.read_text())
    routes = [a.route] if a.route else ALL_ROUTES
    out = {rn: {"features": m["route_features"][rn], "prediction": predict_route(m, m["route_features"][rn])}
           for rn in routes}
    print(json.dumps(out, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
