#!/usr/bin/env python3
"""Offline CPU verification + propagation analysis for chain3 device outputs."""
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
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402
import rk1828_w4a16_sublayer_refs as REF  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402

ARCHIVE = WORKSPACE / "results/2026-12-20-moe-w4a16-followup"
RUN = ARCHIVE / "runs/chain3_dev"
STAGES = RUN / "stages"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _blas(a, b):
    return (np.ascontiguousarray(a, dtype=np.float32) @
            np.ascontiguousarray(b, dtype=np.float32)).astype(np.float32)


def _routed_slot_ref_fp16(X: np.ndarray, ids: np.ndarray, layer: int) -> np.ndarray:
    root = SC.ROOTS[int(layer)]
    x32 = np.asarray(X, dtype=np.float32)
    T, K = ids.shape
    slot = np.zeros((T, K, x32.shape[1]), dtype=np.float32)
    by_e: dict[int, list[tuple[int, int]]] = {}
    for t in range(T):
        for s in range(K):
            by_e.setdefault(int(ids[t, s]), []).append((t, s))
    shapes = {"Wg": (2048, 512), "Wu": (2048, 512), "Wd": (512, 2048)}
    for e, occ in sorted(by_e.items()):
        wdir = root / f"experts/expert{e}/weights/packed"
        w = {}
        for name in ("Wg", "Wu", "Wd"):
            arr = np.frombuffer((wdir / f"{name}.packed.bin").read_bytes(), dtype="<f2")
            w[name] = WP.unpack_matrix(arr, *shapes[name]).astype(np.float32)
        tokens = [t for t, _s in occ]
        x = x32[tokens]
        g = _blas(x, w["Wg"])
        u = _blas(x, w["Wu"])
        z = (MR.silu_fp32(g) * u).astype(np.float32)
        f = _blas(z, w["Wd"])
        for ri, (t, s) in enumerate(occ):
            slot[t, s] = f[ri]
    return slot


def _shared_ref(X: np.ndarray, variant: str, sw: dict, sw_eff: dict) -> np.ndarray:
    x32 = np.asarray(X, dtype=np.float32)
    g = _blas(x32, sw_eff["wg_fp32"])
    u = _blas(x32, sw_eff["wu_fp32"])
    z = (MR.silu_fp32(g) * u).astype(np.float32)
    return _blas(z, sw_eff["wd_fp32"])


def _error_stats(actual, ref):
    return SC._error_stats(np.asarray(actual), np.asarray(ref))


def _router_diff(ids_a, ids_b, alpha_a, alpha_b, logits_a, logits_b, probs_a, probs_b) -> dict:
    T = int(ids_a.shape[0])
    same_slots = int(np.count_nonzero(ids_a == ids_b))
    total_slots = int(ids_a.size)
    ordered = int(np.sum([np.array_equal(ids_a[t], ids_b[t]) for t in range(T)]))
    set_equal = 0
    top1_equal = 0
    jac = []
    changed_tokens = []
    for t in range(T):
        sa = set(int(x) for x in ids_a[t])
        sb = set(int(x) for x in ids_b[t])
        if sa == sb:
            set_equal += 1
        else:
            changed_tokens.append(t)
        jac.append(len(sa & sb) / len(sa | sb))
        if int(ids_a[t, 0]) == int(ids_b[t, 0]):
            top1_equal += 1
    return {
        "T": T, "slots": total_slots,
        "same_slot_count": same_slots,
        "same_slot_fraction": same_slots / total_slots,
        "tokens_identical_ordered": ordered,
        "tokens_identical_set": set_equal,
        "tokens_changed_set": T - set_equal,
        "changed_token_indices": changed_tokens,
        "top1_identical_tokens": top1_equal,
        "set_jaccard_mean": float(np.mean(jac)), "set_jaccard_min": float(np.min(jac)),
        "alpha_max_abs": float(np.max(np.abs(alpha_a.astype(np.float64) - alpha_b.astype(np.float64)))),
        "alpha_rel_l2": float(np.linalg.norm((alpha_a - alpha_b).astype(np.float64)) /
                              max(1e-30, np.linalg.norm(alpha_b.astype(np.float64)))),
        "logits_max_abs": float(np.max(np.abs(logits_a - logits_b))),
        "logits_rel_l2": float(np.linalg.norm((logits_a - logits_b).astype(np.float64)) /
                               max(1e-30, np.linalg.norm(logits_b.astype(np.float64)))),
        "probs_max_abs": float(np.max(np.abs(probs_a - probs_b))),
        "probs_rel_l2": float(np.linalg.norm((probs_a - probs_b).astype(np.float64)) /
                              max(1e-30, np.linalg.norm(probs_b.astype(np.float64)))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=RUN)
    ap.add_argument("--out", type=Path, default=ARCHIVE / "analysis/chain3_summary.json")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve(); stages = run_dir / "stages"
    r = json.loads((run_dir / "result.json").read_text())
    summary = {
        "schema": "rk1828-w4a16-chain3-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run_dir.relative_to(WORKSPACE)),
        "device_run_ok": bool(r.get("ok")),
        "device_health_ratio": (r.get("health_timing") or {}).get("ratio_post_over_pre"),
        "device_leak_ok": r.get("leak_ok"),
        "device_err_event_zero": r.get("err_event_zero"),
        "glue_baseline_check": r.get("glue_baseline_check"),
        "stages": {}, "hidden_deviation": {}, "router_propagation": {},
        "output_deviation": {}, "final_output_error": {},
    }
    variants = ("fp16", "w4a16_g32")
    caches = {v: REF._open_cache(v) for v in variants if v != "fp16"}
    sw_by_layer = {l: SC.load_shared_weights_layer(l) for l in (0, 1, 2)}
    sw_eff = {}
    for l in (0, 1, 2):
        for v in variants:
            _b, _o, deq = SC.shared_payloads_for_variant(sw_by_layer[l], v)
            sw_eff[(l, v)] = {"wg_fp32": deq["wg_fp32"], "wu_fp32": deq["wu_fp32"],
                              "wd_fp32": deq["wd_fp32"], "gate_w32": sw_by_layer[l]["gate_w32"]}
    router_saved = {}
    stage_ok = True
    for layer in (0, 1, 2):
        root = SC.ROOTS[layer]
        budget = json.loads((root / "budget/frozen_budget.json").read_text())
        W32, _ = MB._load_router_weight(root)
        for variant in variants:
            X = np.load(stages / f"X_L{layer}_{variant}.npy").astype(np.float16)
            Y = np.load(stages / f"Y_L{layer}_{variant}.npy")
            Yr = np.load(stages / f"Yrouted_L{layer}_{variant}.npy")
            slotF = np.load(stages / f"slotF_L{layer}_{variant}.npy")
            sharedF = np.load(stages / f"sharedF_L{layer}_{variant}.npy")
            gate_sig = np.load(stages / f"gate_sig_L{layer}_{variant}.npy")
            gate_logit = np.load(stages / f"gate_logit_L{layer}_{variant}.npy")
            rz = np.load(stages / f"router_L{layer}_{variant}.npz")
            saved = {k: rz[k] for k in rz.files}
            router_saved[(layer, variant)] = saved
            # Independent router recompute + torch FP32 comparison.
            ind = RT.independent_router_fp32(X, W32)
            router_recompute_exact = {
                k: bool(np.array_equal(saved[k], np.asarray(ind[k]).astype(saved[k].dtype)))
                for k in ("ids", "alpha", "logits", "probs")
            }
            tfp = RT.torch_router_reference(X, W32, bf16=False)
            rb = budget["router"]
            logits_rep = MR.compare_tensors(saved["logits"], tfp["logits"],
                                            rb["logits"]["atol"], rb["logits"]["rtol"])
            probs_rep = MR.compare_tensors(saved["probs"], tfp["probs"],
                                           rb["probs"]["atol"], rb["probs"]["rtol"])
            alpha_rep = MR.compare_tensors(saved["alpha"], tfp["alpha"],
                                           rb["top8_weights"]["atol"], rb["top8_weights"]["rtol"])
            router_alignment = {
                "ids_exact": bool(np.array_equal(saved["ids"], tfp["ids"])),
                "slot_mismatches": int(np.count_nonzero(saved["ids"] != tfp["ids"])),
                "logits_max_ratio": logits_rep.get("max_tolerance_ratio"),
                "logits_ok": bool(logits_rep["ok"]),
                "probs_max_ratio": probs_rep.get("max_tolerance_ratio"),
                "probs_ok": bool(probs_rep["ok"]),
                "alpha_max_ratio": alpha_rep.get("max_tolerance_ratio"),
                "alpha_ok": bool(alpha_rep["ok"]),
                "router_ok": bool(np.array_equal(saved["ids"], tfp["ids"])
                                  and logits_rep["ok"] and probs_rep["ok"] and alpha_rep["ok"]),
            }
            # Variant-matched CPU references.
            t0 = time.monotonic()
            if variant == "fp16":
                slot_ref = _routed_slot_ref_fp16(X, saved["ids"], layer)
            else:
                slot_ref = REF._routed_slot_ref(X, saved["ids"], variant, layer, caches[variant])
            shared_ref = _shared_ref(X, variant, sw_by_layer[layer], sw_eff[(layer, variant)])
            gate = SL.shared_gate_cpu(X, sw_layer_gate := sw_by_layer[layer]["gate_w32"])
            gate_sig_ref = gate["gate_sigmoid"]
            gate_logit_ref = gate["gate_logit"]
            gated_ref = (gate_sig_ref * shared_ref).astype(np.float32)
            routed_Y_ref = MD.combine_fp32(slot_ref, saved["alpha"])
            Y_ref = (routed_Y_ref + gated_ref).astype(np.float32)
            ver = SL.verify_full_sublayer(
                variant="mixed_cpu_shared", alpha=saved["alpha"], slot_F=slotF,
                Y_routed=Yr, shared_F=sharedF, gate_logit=gate_logit,
                gate_sig=gate_sig, gated_shared=(gate_sig * sharedF).astype(np.float32),
                Y_actual=Y, ref_slot=slot_ref, ref_routed_Y=routed_Y_ref,
                ref_shared_F=shared_ref, ref_gate_logit=gate_logit_ref,
                ref_gate_sig=gate_sig_ref, ref_gated=gated_ref, ref_Y=Y_ref,
                budget=budget)
            ref_ms = (time.monotonic() - t0) * 1000.0
            stage_ok = stage_ok and ver["ok"] and router_alignment["router_ok"] and all(
                router_recompute_exact.values())
            summary["stages"][f"L{layer}_{variant}"] = {
                "layer": layer, "variant": variant,
                "X_shape": list(X.shape), "T": int(X.shape[0]),
                "X_sha256": _sha(X.tobytes()),
                "Y_sha256": _sha(np.ascontiguousarray(Y, dtype="<f4").tobytes()),
                "used_experts": int(np.count_nonzero(
                    np.bincount(saved["ids"].reshape(-1), minlength=256))),
                "router_recompute_exact": router_recompute_exact,
                "router_alignment": router_alignment,
                "verification": ver,
                "verification_max_tolerance_ratio": float(max(
                    ver["routed_unfused"]["max_ratio"], ver["routed_fusion"]["max_ratio"],
                    ver["shared_F"]["max_ratio"], ver["gate_sigmoid"]["max_ratio"],
                    ver["gate_logit"]["max_ratio"], ver["gated_shared"]["max_ratio"],
                    ver["final_Y"]["max_tolerance_ratio"])),
                "reference_ms": round(ref_ms, 3),
            }
            print(f"[verify] L{layer} {variant}: verify={ver['ok']} router={router_alignment['router_ok']} "
                  f"max_ratio={summary['stages'][f'L{layer}_{variant}']['verification_max_tolerance_ratio']:.4f}",
                  flush=True)
    # Hidden-state deviations.
    for layer_in, label in ((1, "X1"), (2, "X2")):
        a = np.load(stages / f"X_L{layer_in}_w4a16_g32.npy")
        b = np.load(stages / f"X_L{layer_in}_fp16.npy")
        summary["hidden_deviation"][f"{label}_g32_vs_fp16"] = {
            **_error_stats(a, b),
            "exact_equal": bool(np.array_equal(a, b)),
            "changed_elements": int(np.count_nonzero(a != b)),
            "elements": int(a.size),
            "per_token_rel_l2": [float(np.linalg.norm(a[t].astype(np.float64) - b[t].astype(np.float64)) /
                                       max(1e-30, np.linalg.norm(b[t].astype(np.float64))))
                                 for t in range(a.shape[0])],
        }
    # Output-layer deviations and router changes.
    for layer in (0, 1, 2):
        ya = np.load(stages / f"Y_L{layer}_w4a16_g32.npy")
        yb = np.load(stages / f"Y_L{layer}_fp16.npy")
        summary["output_deviation"][f"Y{layer}_g32_vs_fp16"] = {
            **_error_stats(ya, yb),
            "exact_equal": bool(np.array_equal(ya, yb)),
            "changed_elements": int(np.count_nonzero(ya != yb)),
            "elements": int(ya.size),
            "per_token_rel_l2": [float(np.linalg.norm(ya[t].astype(np.float64) - yb[t].astype(np.float64)) /
                                       max(1e-30, np.linalg.norm(yb[t].astype(np.float64))))
                                 for t in range(ya.shape[0])],
        }
    for layer in (0, 1, 2):
        a = router_saved[(layer, "w4a16_g32")]
        b = router_saved[(layer, "fp16")]
        diff = _router_diff(a["ids"], b["ids"], a["alpha"], b["alpha"],
                            a["logits"], b["logits"], a["probs"], b["probs"])
        summary["router_propagation"][f"L{layer}_g32_vs_fp16"] = diff
        print(f"[router] L{layer}: ids_same_slots={diff['same_slot_count']}/{diff['slots']} "
              f"tokens_same_set={diff['tokens_identical_set']}/{diff['T']} "
              f"jaccard_mean={diff['set_jaccard_mean']:.4f} "
              f"logits_rel_l2={diff['logits_rel_l2']:.4g}", flush=True)
    # Final output error + split by router-changed tokens at L1/L2.
    y2a = np.load(stages / "Y_L2_w4a16_g32.npy")
    y2b = np.load(stages / "Y_L2_fp16.npy")
    final = _error_stats(y2a, y2b)
    per_tok = summary["output_deviation"]["Y2_g32_vs_fp16"]["per_token_rel_l2"]
    tok_abs = [float(np.max(np.abs(y2a[t].astype(np.float64) - y2b[t].astype(np.float64))))
               for t in range(y2a.shape[0])]
    r1_changed = set(summary["router_propagation"]["L1_g32_vs_fp16"]["changed_token_indices"])
    r2_changed = set(summary["router_propagation"]["L2_g32_vs_fp16"]["changed_token_indices"])
    summary["final_output_error"] = {
        **final,
        "per_token_rel_l2": per_tok,
        "per_token_max_abs": tok_abs,
        "tokens_router_L1_changed": sorted(r1_changed),
        "tokens_router_L2_changed": sorted(r2_changed),
        "L2_router_changed_tokens": {
            "count": len(r2_changed),
            "Y2_rel_l2_mean_changed": float(np.mean([per_tok[t] for t in r2_changed])) if r2_changed else None,
            "Y2_rel_l2_max_changed": float(max(per_tok[t] for t in r2_changed)) if r2_changed else None,
            "Y2_rel_l2_mean_unchanged": float(np.mean([per_tok[t] for t in range(len(per_tok)) if t not in r2_changed])),
        },
    }
    summary["all_stage_verification_ok"] = bool(stage_ok)
    summary["ok"] = bool(summary["device_run_ok"] and stage_ok
                         and summary["device_leak_ok"] and summary["device_err_event_zero"])
    _write_json(args.out, summary)
    print(json.dumps({
        "out": str(args.out), "ok": summary["ok"],
        "stage_verification_ok": summary["all_stage_verification_ok"],
        "X1_rel_l2": summary["hidden_deviation"]["X1_g32_vs_fp16"]["rel_l2"],
        "X2_rel_l2": summary["hidden_deviation"]["X2_g32_vs_fp16"]["rel_l2"],
        "Y0_rel_l2": summary["output_deviation"]["Y0_g32_vs_fp16"]["rel_l2"],
        "Y1_rel_l2": summary["output_deviation"]["Y1_g32_vs_fp16"]["rel_l2"],
        "Y2_rel_l2": summary["output_deviation"]["Y2_g32_vs_fp16"]["rel_l2"],
        "router_L1_tokens_changed": summary["router_propagation"]["L1_g32_vs_fp16"]["tokens_changed_set"],
        "router_L2_tokens_changed": summary["router_propagation"]["L2_g32_vs_fp16"]["tokens_changed_set"],
    }, indent=2))


if __name__ == "__main__":
    main()
