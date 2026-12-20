#!/usr/bin/env python3
"""Offline verification and four-arm decomposition analysis for route_decomp."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_w4a16_chain3_verify as V3  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402
import rk1828_w4a16_sublayer_refs as REF  # noqa: E402

ARCHIVE = WORKSPACE / "results/2026-12-20-moe-w4a16-route-error"
RUN = ARCHIVE / "runs/route_decomp"
STAGES = RUN / "stages"
OLD_CHAIN3 = WORKSPACE / "results/2026-12-20-moe-w4a16-followup/runs/chain3_dev/stages"
ARMS = ("A", "B", "C", "D")
ARM_VARIANT = {"A": "fp16", "B": "w4a16_g32", "C": "w4a16_g32", "D": "w4a16_g32"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _id_alpha_diff(a: dict, b: dict) -> dict:
    ids_a, ids_b = a["ids"], b["ids"]
    al_a, al_b = a["alpha"], b["alpha"]
    T = int(ids_a.shape[0])
    same_slots = int(np.count_nonzero(ids_a == ids_b))
    ordered = int(np.sum([np.array_equal(ids_a[t], ids_b[t]) for t in range(T)]))
    set_eq = 0; top1_eq = 0; jac = []; changed = []
    for t in range(T):
        sa = set(int(x) for x in ids_a[t]); sb = set(int(x) for x in ids_b[t])
        if sa == sb:
            set_eq += 1
        else:
            changed.append(t)
        jac.append(len(sa & sb) / len(sa | sb))
        if int(ids_a[t, 0]) == int(ids_b[t, 0]):
            top1_eq += 1
    return {
        "T": T, "slots": int(ids_a.size),
        "same_slot_count": same_slots, "same_slot_fraction": same_slots / int(ids_a.size),
        "tokens_identical_ordered": ordered,
        "tokens_identical_set": set_eq,
        "tokens_changed_set": T - set_eq,
        "changed_token_indices": changed,
        "top1_identical_tokens": top1_eq,
        "set_jaccard_mean": float(np.mean(jac)),
        "alpha_max_abs": float(np.max(np.abs(al_a.astype(np.float64) - al_b.astype(np.float64)))),
        "alpha_rel_l2": float(np.linalg.norm((al_a - al_b).astype(np.float64)) /
                              max(1e-30, np.linalg.norm(al_b.astype(np.float64)))),
        "alpha_token_changed_gt_1e-5": int(np.sum(
            np.max(np.abs(al_a - al_b), axis=1) > 1e-5)),
    }


def _full_router_diff(a: dict, b: dict) -> dict:
    d = V3._router_diff(a["ids_dynamic"], b["ids_dynamic"], a["alpha_dynamic"], b["alpha_dynamic"],
                        a["logits_current"], b["logits_current"], a["probs_current"], b["probs_current"])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=RUN)
    ap.add_argument("--out", type=Path, default=ARCHIVE / "analysis/route_decomp_summary.json")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve(); stages = run_dir / "stages"
    r = json.loads((run_dir / "result.json").read_text())
    summary = {
        "schema": "rk1828-w4a16-route-decomp-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run_dir.relative_to(WORKSPACE)),
        "device_run_ok": bool(r.get("ok")),
        "device_health_ratio": (r.get("health_timing") or {}).get("ratio_post_over_pre"),
        "device_leak_ok": r.get("leak_ok"), "device_err_event_zero": r.get("err_event_zero"),
        "glue_baseline_check": r.get("glue_baseline_check"),
        "X1_B_eq_C_eq_D": r.get("X1_B_eq_C_eq_D"),
        "stage_verification": {}, "router_checks": {},
        "reproducibility_vs_prev_chain3": {},
        "hidden_deviation": {}, "output_deviation": {},
        "routing_differences": {}, "pairwise_used_route_diff": {},
        "layer_local_l1_same_input": {}, "final_output_error": {},
    }
    caches = {"w4a16_g32": REF._open_cache("w4a16_g32")}
    sw_by_layer = {l: SC.load_shared_weights_layer(l) for l in (0, 1, 2)}
    sw_eff = {}
    for l in (0, 1, 2):
        for v in ("fp16", "w4a16_g32"):
            _b, _o, deq = SC.shared_payloads_for_variant(sw_by_layer[l], v)
            sw_eff[(l, v)] = {"wg_fp32": deq["wg_fp32"], "wu_fp32": deq["wu_fp32"],
                              "wd_fp32": deq["wd_fp32"], "gate_w32": sw_by_layer[l]["gate_w32"]}
    # Load all stage data.
    data = {}
    for l in (0, 1, 2):
        for arm in ARMS:
            X = np.load(stages / f"X_L{l}_{arm}.npy").astype(np.float16)
            Y = np.load(stages / f"Y_L{l}_{arm}.npy")
            Yr = np.load(stages / f"Yrouted_L{l}_{arm}.npy")
            slotF = np.load(stages / f"slotF_L{l}_{arm}.npy")
            sharedF = np.load(stages / f"sharedF_L{l}_{arm}.npy")
            gate_sig = np.load(stages / f"gate_sig_L{l}_{arm}.npy")
            gate_logit = np.load(stages / f"gate_logit_L{l}_{arm}.npy")
            rz = np.load(stages / f"route_L{l}_{arm}.npz")
            route = {k: rz[k] for k in rz.files}
            data[(l, arm)] = {"X": X, "Y": Y, "Yr": Yr, "slotF": slotF,
                              "sharedF": sharedF, "gate_sig": gate_sig,
                              "gate_logit": gate_logit, "route": route}
    all_verify = True
    # Per-stage offline verification + router consistency.
    for l in (0, 1, 2):
        root = SC.ROOTS[l]
        budget = json.loads((root / "budget/frozen_budget.json").read_text())
        W32, _ = MB._load_router_weight(root)
        a_route = data[(l, "A")]["route"]
        for arm in ARMS:
            d = data[(l, arm)]
            X, Y, Yr = d["X"], d["Y"], d["Yr"]
            slotF, sharedF = d["slotF"], d["sharedF"]
            gate_sig, gate_logit = d["gate_sig"], d["gate_logit"]
            ru = d["route"]
            ids_u = ru["ids_used"]; alpha_u = ru["alpha_used"]
            variant = ARM_VARIANT[arm]
            # Router checks on current hidden.
            cur = RT.independent_router_fp32(X, W32)
            current_router_exact = {
                "logits": bool(np.array_equal(ru["logits_current"],
                                              np.asarray(cur["logits"]).astype(ru["logits_current"].dtype))),
                "probs": bool(np.array_equal(ru["probs_current"],
                                             np.asarray(cur["probs"]).astype(ru["probs_current"].dtype))),
                "ids_dynamic": bool(np.array_equal(ru["ids_dynamic"], cur["ids"])),
                "alpha_dynamic": bool(np.array_equal(ru["alpha_dynamic"], cur["alpha"])),
            }
            router_check = {
                "current_recompute_exact": current_router_exact,
                "ids_used_shape": list(ids_u.shape), "alpha_used_shape": list(alpha_u.shape),
                "ids_used_alpha_row_sums_ok": bool(
                    np.allclose(alpha_u.sum(axis=1), 1.0, atol=1e-5)),
                "ids_used_unique_per_row": bool(all(len(set(ids_u[t].tolist())) == 8
                                                   for t in range(ids_u.shape[0]))),
            }
            if arm in ("A", "D"):
                router_check["ids_used_equals_dynamic"] = bool(
                    np.array_equal(ids_u, ru["ids_dynamic"])
                    and np.array_equal(alpha_u, ru["alpha_dynamic"]))
                tfp = RT.torch_router_reference(X, W32, bf16=False)
                rb = budget["router"]
                lr = MR.compare_tensors(ru["logits_current"], tfp["logits"],
                                        rb["logits"]["atol"], rb["logits"]["rtol"])
                pr = MR.compare_tensors(ru["probs_current"], tfp["probs"],
                                        rb["probs"]["atol"], rb["probs"]["rtol"])
                ar = MR.compare_tensors(alpha_u, tfp["alpha"],
                                        rb["top8_weights"]["atol"], rb["top8_weights"]["rtol"])
                router_check["torch_alignment"] = {
                    "ids_exact": bool(np.array_equal(ids_u, tfp["ids"])),
                    "logits_max_ratio": lr.get("max_tolerance_ratio"),
                    "logits_ok": bool(lr["ok"]),
                    "probs_max_ratio": pr.get("max_tolerance_ratio"),
                    "probs_ok": bool(pr["ok"]),
                    "alpha_max_ratio": ar.get("max_tolerance_ratio"),
                    "alpha_ok": bool(ar["ok"]),
                    "router_ok": bool(np.array_equal(ids_u, tfp["ids"])
                                      and lr["ok"] and pr["ok"] and ar["ok"]),
                }
                router_ok = router_check["torch_alignment"]["router_ok"]
            elif arm == "B":
                router_check["ids_used_equals_A_used"] = bool(np.array_equal(ids_u, a_route["ids_used"]))
                router_check["alpha_used_equals_A_used"] = bool(np.array_equal(alpha_u, a_route["alpha_used"]))
                router_ok = (router_check["ids_used_equals_A_used"]
                             and router_check["alpha_used_equals_A_used"])
            else:
                probs = cur["probs"].astype(np.float32)
                vals = np.take_along_axis(probs, a_route["ids_used"].astype(np.int64), axis=1)
                alpha_calc = (vals / vals.sum(axis=1, keepdims=True).astype(np.float32)).astype(np.float32)
                router_check["ids_used_equals_A_used"] = bool(np.array_equal(ids_u, a_route["ids_used"]))
                router_check["alpha_recompute_max_diff"] = float(np.max(np.abs(alpha_calc - alpha_u)))
                router_check["alpha_recompute_exact"] = bool(np.array_equal(alpha_calc, alpha_u))
                router_check["fixed_ids_vs_current_dynamic_ids"] = _id_alpha_diff(
                    {"ids": ids_u, "alpha": alpha_u},
                    {"ids": ru["ids_dynamic"], "alpha": ru["alpha_dynamic"]})
                router_ok = (router_check["ids_used_equals_A_used"]
                             and router_check["alpha_recompute_max_diff"] <= 1e-6)
            router_check["router_ok"] = bool(router_ok and all(current_router_exact.values()))
            # CPU reference for actual (ids_used, alpha_used).
            t0 = time.monotonic()
            if variant == "fp16":
                slot_ref = V3._routed_slot_ref_fp16(X, ids_u, l)
            else:
                slot_ref = REF._routed_slot_ref(X, ids_u, variant, l, caches[variant])
            shared_ref = V3._shared_ref(X, variant, sw_by_layer[l], sw_eff[(l, variant)])
            gate_ref = SL.shared_gate_cpu(X, sw_eff[(l, variant)]["gate_w32"])
            gate_sig_ref = gate_ref["gate_sigmoid"]; gate_logit_ref = gate_ref["gate_logit"]
            gated_ref = (gate_sig_ref * shared_ref).astype(np.float32)
            routed_Y_ref = MD.combine_fp32(slot_ref, alpha_u)
            Y_ref = (routed_Y_ref + gated_ref).astype(np.float32)
            ver = SL.verify_full_sublayer(
                variant="mixed_cpu_shared", alpha=alpha_u, slot_F=slotF, Y_routed=Yr,
                shared_F=sharedF, gate_logit=gate_logit, gate_sig=gate_sig,
                gated_shared=(gate_sig * sharedF).astype(np.float32), Y_actual=Y,
                ref_slot=slot_ref, ref_routed_Y=routed_Y_ref, ref_shared_F=shared_ref,
                ref_gate_logit=gate_logit_ref, ref_gate_sig=gate_sig_ref,
                ref_gated=gated_ref, ref_Y=Y_ref, budget=budget)
            ref_ms = (time.monotonic() - t0) * 1000.0
            max_ratio = float(max(
                ver["routed_unfused"]["max_ratio"], ver["routed_fusion"]["max_ratio"],
                ver["shared_F"]["max_ratio"], ver["gate_sigmoid"]["max_ratio"],
                ver["gate_logit"]["max_ratio"], ver["gated_shared"]["max_ratio"],
                ver["final_Y"]["max_tolerance_ratio"]))
            summary["stage_verification"][f"L{l}_{arm}"] = {
                "layer": l, "arm": arm, "variant": variant,
                "route_mode": ru["mode"] if "mode" in ru else None,
                "verify_ok": bool(ver["ok"]),
                "verification_max_tolerance_ratio": max_ratio,
                "verification": ver,
                "reference_ms": round(ref_ms, 3),
            }
            summary["router_checks"].setdefault(f"L{l}_{arm}", router_check)
            all_verify = all_verify and ver["ok"] and router_check["router_ok"]
            print(f"[verify] L{l} {arm}: verify={ver['ok']} max_ratio={max_ratio:.4f} "
                  f"router_ok={router_check['router_ok']}", flush=True)
    summary["all_stage_verification_ok"] = bool(all_verify)
    # Reproducibility vs previous chain3_dev (A/D should be bitwise equal).
    repro = {}
    for l in (0, 1, 2):
        for arm, old_v in (("A", "fp16"), ("D", "w4a16_g32")):
            oldp = OLD_CHAIN3 / f"Y_L{l}_{old_v}.npy"
            if oldp.exists():
                old = np.load(oldp)
                new = data[(l, arm)]["Y"]
                repro[f"L{l}_{arm}_vs_old_{old_v}"] = {
                    "exact_equal": bool(np.array_equal(old, new)),
                    "old_sha256": _sha(np.ascontiguousarray(old, dtype="<f4").tobytes()),
                    "new_sha256": _sha(np.ascontiguousarray(new, dtype="<f4").tobytes()),
                }
    summary["reproducibility_vs_prev_chain3"] = repro
    # Hidden deviations relative A and pairwise.
    for l_in, lbl in ((1, "X1"), (2, "X2")):
        base = data[(l_in, "A")]["X"]
        summary["hidden_deviation"][lbl] = {}
        for arm in ("B", "C", "D"):
            x = data[(l_in, arm)]["X"]
            summary["hidden_deviation"][lbl][f"{arm}_vs_A"] = {
                **V3._error_stats(x, base),
                "exact_equal": bool(np.array_equal(x, base)),
                "changed_elements": int(np.count_nonzero(x != base)),
                "elements": int(x.size),
                "per_token_rel_l2": [float(np.linalg.norm(x[t].astype(np.float64) - base[t].astype(np.float64)) /
                                           max(1e-30, np.linalg.norm(base[t].astype(np.float64))))
                                     for t in range(x.shape[0])],
            }
        for a, b in (("B", "C"), ("C", "D"), ("B", "D")):
            xa = data[(l_in, a)]["X"]; xb = data[(l_in, b)]["X"]
            summary["hidden_deviation"][lbl][f"{b}_vs_{a}"] = {
                **V3._error_stats(xb, xa),
                "exact_equal": bool(np.array_equal(xa, xb)),
                "changed_elements": int(np.count_nonzero(xa != xb)),
                "elements": int(xa.size),
            }
    # Output deviations: per layer, relative A and pairwise; final metrics.
    for l in (0, 1, 2):
        base = data[(l, "A")]["Y"]
        summary["output_deviation"][f"Y{l}"] = {}
        for arm in ("B", "C", "D"):
            y = data[(l, arm)]["Y"]
            summary["output_deviation"][f"Y{l}"][f"{arm}_vs_A"] = {
                **V3._error_stats(y, base),
                "exact_equal": bool(np.array_equal(y, base)),
                "changed_elements": int(np.count_nonzero(y != base)),
                "elements": int(y.size),
            }
        for a, b in (("B", "C"), ("C", "D"), ("B", "D")):
            ya = data[(l, a)]["Y"]; yb = data[(l, b)]["Y"]
            summary["output_deviation"][f"Y{l}"][f"{b}_vs_{a}"] = {
                **V3._error_stats(yb, ya),
                "exact_equal": bool(np.array_equal(ya, yb)),
                "changed_elements": int(np.count_nonzero(ya != yb)),
                "elements": int(ya.size),
            }
    # Routing differences: used route pairs and current dynamic router pairs.
    for l in (0, 1, 2):
        routes = {a: data[(l, a)]["route"] for a in ARMS}
        pair_used = {}
        for a, b in (("B", "A"), ("C", "B"), ("D", "C"), ("D", "A"), ("C", "A"), ("D", "B")):
            ra = routes[a]; rb = routes[b]
            pair_used[f"{a}_vs_{b}_used"] = _id_alpha_diff(
                {"ids": ra["ids_used"], "alpha": ra["alpha_used"]},
                {"ids": rb["ids_used"], "alpha": rb["alpha_used"]})
        current = {}
        for a, b in (("B", "A"), ("C", "B"), ("D", "C"), ("D", "A")):
            current[f"{a}_vs_{b}_current_dynamic"] = _full_router_diff(routes[a], routes[b])
        summary["pairwise_used_route_diff"][f"L{l}"] = pair_used
        summary["routing_differences"][f"L{l}"] = {
            "used_route_pairs": pair_used,
            "current_dynamic_router_pairs": current,
            "C_current_fixed_ids_vs_dynamic": summary["router_checks"][f"L{l}_C"]["fixed_ids_vs_current_dynamic_ids"],
        }
    # L1 same-input factorial (B/C/D inputs equal) and L0 pure weight effect.
    x_l1 = {a: data[(1, a)]["X"] for a in ARMS}
    inputs_eq = {
        "B_eq_C": bool(np.array_equal(x_l1["B"], x_l1["C"])),
        "B_eq_D": bool(np.array_equal(x_l1["B"], x_l1["D"])),
        "A_eq_B": bool(np.array_equal(x_l1["A"], x_l1["B"])),
    }
    l1_pair = {}
    for arm, ref in (("B", "A"), ("C", "B"), ("D", "C"), ("D", "B"), ("D", "A")):
        l1_pair[f"{arm}_vs_{ref}"] = V3._error_stats(data[(1, arm)]["Y"], data[(1, ref)]["Y"])
    summary["layer_local_l1_same_input"] = {
        "inputs_equal": inputs_eq,
        "Y1_pairwise": l1_pair,
        "L0_pure_weight_effect_B_vs_A": V3._error_stats(data[(0, "B")]["Y"], data[(0, "A")]["Y"]),
        "L0_C_eq_B": bool(np.array_equal(data[(0, "C")]["Y"], data[(0, "B")]["Y"])),
        "L0_D_eq_B": bool(np.array_equal(data[(0, "D")]["Y"], data[(0, "B")]["Y"])),
    }
    # Final output error decomposition with per-token analysis.
    y2 = {a: data[(2, a)]["Y"] for a in ARMS}
    final = {"pairwise": {}}
    for arm, ref in (("B", "A"), ("C", "A"), ("D", "A"),
                     ("C", "B"), ("D", "C"), ("D", "B")):
        final["pairwise"][f"{arm}_vs_{ref}"] = V3._error_stats(y2[arm], y2[ref])
    per_tok = {
        "D_vs_A": [float(np.linalg.norm(y2["D"][t].astype(np.float64) - y2["A"][t].astype(np.float64)) /
                        max(1e-30, np.linalg.norm(y2["A"][t].astype(np.float64))))
                   for t in range(y2["D"].shape[0])],
        "C_vs_A": [float(np.linalg.norm(y2["C"][t].astype(np.float64) - y2["A"][t].astype(np.float64)) /
                        max(1e-30, np.linalg.norm(y2["A"][t].astype(np.float64))))
                   for t in range(y2["C"].shape[0])],
        "B_vs_A": [float(np.linalg.norm(y2["B"][t].astype(np.float64) - y2["A"][t].astype(np.float64)) /
                        max(1e-30, np.linalg.norm(y2["A"][t].astype(np.float64))))
                   for t in range(y2["B"].shape[0])],
        "D_vs_C": [float(np.linalg.norm(y2["D"][t].astype(np.float64) - y2["C"][t].astype(np.float64)) /
                        max(1e-30, np.linalg.norm(y2["C"][t].astype(np.float64))))
                   for t in range(y2["D"].shape[0])],
    }
    final["per_token_rel_l2"] = per_tok
    # Split D-vs-A error by L2 D-vs-C used route changed tokens.
    d_vs_c_route = summary["pairwise_used_route_diff"]["L2"]["D_vs_C_used"]
    changed = set(d_vs_c_route["changed_token_indices"])
    if changed:
        final["D_vs_A_on_L2_route_changed_tokens"] = {
            "count": len(changed),
            "mean_rel_l2": float(np.mean([per_tok["D_vs_A"][t] for t in changed])),
            "max_rel_l2": float(max(per_tok["D_vs_A"][t] for t in changed)),
            "mean_rel_l2_unchanged": float(np.mean([per_tok["D_vs_A"][t] for t in range(len(per_tok["D_vs_A"])) if t not in changed])),
        }
    summary["final_output_error"] = final
    summary["ok"] = bool(summary["device_run_ok"] and all_verify
                         and summary["device_leak_ok"] and summary["device_err_event_zero"]
                         and all(v["exact_equal"] for v in repro.values()))
    _write_json(args.out, summary)
    print(json.dumps({
        "out": str(args.out), "ok": summary["ok"],
        "stage_verification_ok": all_verify,
        "L0_A_vs_B_rel_l2": summary["layer_local_l1_same_input"]["L0_pure_weight_effect_B_vs_A"]["rel_l2"],
        "L1_C_vs_B_rel_l2": summary["layer_local_l1_same_input"]["Y1_pairwise"]["C_vs_B"]["rel_l2"],
        "L1_D_vs_C_rel_l2": summary["layer_local_l1_same_input"]["Y1_pairwise"]["D_vs_C"]["rel_l2"],
        "Y2_B_vs_A_rel_l2": final["pairwise"]["B_vs_A"]["rel_l2"],
        "Y2_C_vs_A_rel_l2": final["pairwise"]["C_vs_A"]["rel_l2"],
        "Y2_D_vs_A_rel_l2": final["pairwise"]["D_vs_A"]["rel_l2"],
        "Y2_C_vs_B_rel_l2": final["pairwise"]["C_vs_B"]["rel_l2"],
        "Y2_D_vs_C_rel_l2": final["pairwise"]["D_vs_C"]["rel_l2"],
        "Y2_D_vs_B_rel_l2": final["pairwise"]["D_vs_B"]["rel_l2"],
        "router_checks_all_ok": all(v["router_ok"] for v in summary["router_checks"].values()),
    }, indent=2))


if __name__ == "__main__":
    main()
