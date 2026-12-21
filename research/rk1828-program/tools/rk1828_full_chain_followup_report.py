#!/usr/bin/env python3
"""Verify and summarize expanded-corpus/length, precision decomposition,
three-layer-resident performance and end-to-end overhead breakdown."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from statistics import mean, median

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
HERE = Path(__file__).resolve().parent; WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_dispatch as MD
import rk1828_moe_reference as MR
import rk1828_w4a16_sublayer_core as SC
import rk1828_independent_fp16_model as B
import rk1828_layer1_prepare as L1
import rk1828_nonquant_followup_plan as FP

PRIOR_ARCH = WORKSPACE / "results/2026-12-21-moe-nonquant-full-chain"
CPU_PATHS = ("A", "A16", "B")
CONTRASTS = [
    ("B_vs_A", "B", "A", "independent CPU FP16 vs official BF16 (total)"),
    ("A16_vs_A", "A16", "A", "official FP16 vs official BF16 (conversion only)"),
    ("B_vs_A16", "B", "A16", "independent CPU FP16 vs official FP16 (reimplementation only)"),
    ("C_vs_B", "C", "B", "RK1828 resident FP16 vs independent CPU FP16 (device mechanism)"),
    ("C_vs_A", "C", "A", "RK1828 resident FP16 system vs official BF16 (total)"),
    ("C_vs_A16", "C", "A16", "RK1828 resident FP16 system vs official FP16"),
]
TIMING_KEYS = [
    "cpu_ple_forward", "cpu_hyper_attn_mix", "cpu_gdn_linear_attention",
    "cpu_attn_inject_residual", "cpu_hyper_mlp_mix", "cpu_non_moe_total",
    "cpu_router", "cpu_dispatch", "device_routed_total", "device_routed_call_wall",
    "cpu_shared_ffn", "cpu_shared_gate", "cpu_routed_combine", "cpu_moe_gate_add",
    "cpu_moe_residual_injection", "layer_total_wall",
]
ROUTED_KEYS = [
    "h2d_ms", "compute_wall_ms", "compute_card_us_sum", "completion_reset_ms",
    "completion_postcheck_ms", "completion_validate_ms", "d2h_ms", "reorder_ms",
    "combine_ms",
]

def _sha(b): return hashlib.sha256(b).hexdigest()
def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
def _load_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def _stats(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    d = a - b; nb = np.linalg.norm(b.ravel()); na = np.linalg.norm(a.ravel())
    return {"max_abs": float(np.max(np.abs(d))), "mean_abs": float(np.mean(np.abs(d))),
            "rmse": float(np.sqrt(np.mean(d * d))),
            "rel_l2": float(np.linalg.norm(d.ravel()) / nb) if nb > 0 else None,
            "cosine": float(np.sum(a * b) / (na * nb)) if na * nb > 0 else None,
            "exact_equal": bool(np.array_equal(a, b)),
            "changed_elements": int(np.count_nonzero(a != b))}
def _route_diff(a, b, include_indices=True):
    ia, ib = a["ids"], b["ids"]; aa, ab = a["alpha"], b["alpha"]
    T = int(ia.shape[0]); same = int(np.count_nonzero(ia == ib))
    set_eq = ordered = top1 = 0; jac = []; changed = []
    for t in range(T):
        sa = set(int(x) for x in ia[t]); sb = set(int(x) for x in ib[t])
        if sa == sb: set_eq += 1
        else: changed.append(t)
        if np.array_equal(ia[t], ib[t]): ordered += 1
        if int(ia[t, 0]) == int(ib[t, 0]): top1 += 1
        jac.append(len(sa & sb) / len(sa | sb))
    out = {"same_slot_count": same, "slots": int(ia.size), "tokens_ordered": ordered,
           "tokens_same_set": set_eq, "tokens_changed_set": T - set_eq,
           "top1_identical_tokens": top1, "set_jaccard_mean": float(np.mean(jac)),
           "alpha_max_abs": float(np.max(np.abs(aa.astype(np.float64) - ab.astype(np.float64)))),
           "alpha_rel_l2": float(np.linalg.norm((aa - ab).astype(np.float64)) /
                                 max(1e-30, np.linalg.norm(ab.astype(np.float64)))),
           "logits_max_abs": float(np.max(np.abs(a["logits"].astype(np.float64) -
                                                   b["logits"].astype(np.float64)))),
           "logits_rel_l2": float(np.linalg.norm((a["logits"] - b["logits"]).astype(np.float64)) /
                                  max(1e-30, np.linalg.norm(b["logits"].astype(np.float64)))),
           "probs_max_abs": float(np.max(np.abs(a["probs"].astype(np.float64) -
                                                  b["probs"].astype(np.float64))))}
    if include_indices:
        out["changed_token_indices"] = changed
    out["changed_token_fraction"] = float((T - set_eq) / T) if T else 0.0
    return out
def _cpu_load(root: Path, path: str, doc: str, T: int):
    d = root / path / f"{doc}_T{T}"
    res = _load_json(d / "result.json") if (d / "result.json").exists() else {}
    st = d / "stages"; data = {}
    for l in range(3):
        for k in ("hidden_in", "hidden_out", "moe_in", "moe_out",
                  "router_logits", "router_ids", "router_alpha", "router_probs"):
            p = st / f"{k}_L{l}.npy"
            if p.exists(): data[(k, l)] = np.load(p)
        if ("router_ids", l) in data: data[("router_ids", l)] = data[("router_ids", l)].astype(np.int32)
        if ("router_alpha", l) in data: data[("router_alpha", l)] = data[("router_alpha", l)].astype(np.float32)
    return res, data
def _dev_load(chain_dir: Path):
    st = chain_dir / "stages"; data = {}
    for l in range(3):
        for k in ("hidden_in", "hidden_out", "moe_in", "moe_out", "routedY", "sharedF"):
            p = st / f"{k}_L{l}.npy"
            if p.exists(): data[(k, l)] = np.load(p)
        z = st / f"router_L{l}.npz"
        if z.exists():
            zz = np.load(z)
            data[("router_ids", l)] = zz["ids"].astype(np.int32)
            data[("router_alpha", l)] = zz["alpha"].astype(np.float32)
            data[("router_logits", l)] = zz["logits"].astype(np.float32)
            data[("router_probs", l)] = zz["probs"].astype(np.float32)
    return data
def _items_for_route(d, l):
    return {"ids": d[("router_ids", l)], "alpha": d[("router_alpha", l)],
            "logits": d[("router_logits", l)], "probs": d[("router_probs", l)]}
def _agg(vals):
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not vals: return None
    return {"count": len(vals), "mean": float(mean(vals)), "median": float(median(vals)),
            "min": float(min(vals)), "max": float(max(vals))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=Path("/tmp/opencode/moe_nonquant_followup_work"))
    ap.add_argument("--device-dir", type=Path,
                    default=Path("/tmp/opencode/moe_nonquant_followup_work/runs/device_C_resident_fp16"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--prior-archive", type=Path, default=PRIOR_ARCH)
    args = ap.parse_args()
    work = args.work_root.resolve(); device_dir = args.device_dir.resolve()
    archive = WORKSPACE / "results/2026-12-21-moe-nonquant-followup"
    out_path = args.out or (archive / "analysis/summary.json")
    prior = args.prior_archive.resolve()

    dev_res = _load_json(device_dir / "result.json")
    summary = {
        "schema": "rk1828-nonquant-followup-summary-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "plan": [{"doc_id": d, "tokens": T, "key": FP.chain_key(d, T)} for d, T in FP.PLAN],
        "path_definitions": {
            "A": "official pinned Qwen4MoeTextDecoderLayer BF16 (transformers 5.27.1 runtime + archived pinned modeling); layers 0-2 from token IDs",
            "A16": "official pinned Qwen4MoeTextDecoderLayer FP16 (same official code; BF16 checkpoint values converted to FP16)",
            "B": "independent CPU FP16 implementation (FP16 tensors/weights; routed/shared/router FP32 accumulation from exact FP16 values)",
            "C": "C_resident_fp16: RK1828 FP16 routed experts with all three layers (768 experts) resident simultaneously; independent CPU FP16 non-MoE glue + CPU router/shared/gate; continuous hidden propagation",
        },
        "cpu_thread_contract": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                                "MKL_NUM_THREADS": "1",
                                "note": "CPU paths A/A16/B and device-chain CPU glue/reference contract all use single-thread BLAS/OpenMP; prior archive B was generated with default BLAS threading"},
        "cpu_runs": {}, "device_run": {}, "device_verification": {},
        "chains": {}, "aggregates": {}, "baseline_equivalence": {},
        "overhead_breakdown": {}, "ok": False,
    }
    # CPU run metadata
    all_ok = True
    for path in CPU_PATHS:
        summary["cpu_runs"][path] = {}
        for doc, T in FP.PLAN:
            res, _ = _cpu_load(work, path, doc, T)
            key = FP.chain_key(doc, T)
            ok = bool(res.get("ok"))
            all_ok = all_ok and ok
            summary["cpu_runs"][path][key] = {
                "ok": ok, "failure_class": res.get("failure_class"),
                "doc_id": doc, "tokens": T, "wall_ms": res.get("wall_ms"),
                "layer_ms": res.get("layer_ms"), "dtype": res.get("dtype"),
                "token_ids_sha256": res.get("token_ids_sha256"),
            }
            if not ok:
                print(f"[cpu] FAIL {path} {key} {res.get('failure_class')}", flush=True)
    summary["device_run"] = {
        "ok": dev_res.get("ok"), "failure_class": dev_res.get("failure_class"),
        "setup_total_wall_ms": dev_res.get("setup_total_wall_ms"),
        "setup_layer_ms": [dev_res.get("setup_layer0_ms_wall"), dev_res.get("setup_layer1_ms_wall"),
                           dev_res.get("setup_layer2_ms_wall")],
        "cpu_preload_ms": dev_res.get("cpu_preload_ms"),
        "chain_count": dev_res.get("chain_count"),
        "leak_ok": dev_res.get("leak_ok"), "err_event_zero": dev_res.get("err_event_zero"),
        "free_errors": dev_res.get("free_errors"),
        "health_ratio": (dev_res.get("health_timing") or {}).get("ratio_post_over_pre"),
        "resident_experts": dev_res.get("resident_experts"),
        "weight_integrity": dev_res.get("weight_integrity"),
        "setup_layers": {k: {kk: (dev_res.get(k) or {}).get(kk) for kk in
                             ("setup_ms", "alloc_ms", "readback", "descriptor_count",
                              "m4_descriptor_count", "m4_descriptor_compile_ms",
                              "resident_weight_bytes_total", "routed_weight_bytes")}
                         for k in ("setup_layer0", "setup_layer1", "setup_layer2")},
        "combined_intervals": dev_res.get("combined_intervals"),
        "used_delta_bytes_bank": dev_res.get("used_delta_bytes_bank"),
        "layer_types": dev_res.get("layer_types"),
        "cpu_attention_note": dev_res.get("cpu_attention_note"),
    }
    all_ok = all_ok and bool(dev_res.get("ok")) and bool(dev_res.get("leak_ok")) \
        and bool(dev_res.get("err_event_zero")) and not dev_res.get("free_errors")

    # Device verification caches.
    lw_cache = {l: B.load_layer_weights_fp16(l) for l in (0, 1, 2)}
    shared_ref = {}
    for l in (0, 1, 2):
        sw = SC.load_shared_weights_layer(l)
        _b, _o, deq = SC.shared_payloads_for_variant(sw, "fp16")
        shared_ref[l] = {"wg": np.asarray(deq["wg_fp32"], dtype=np.float32),
                         "wu": np.asarray(deq["wu_fp32"], dtype=np.float32),
                         "wd": np.asarray(deq["wd_fp32"], dtype=np.float32),
                         "gate": np.ascontiguousarray(
                             lw_cache[l]["mlp"]["shared_expert_gate.weight"].float().numpy(),
                             dtype=np.float32)}
    ecache = {0: {}, 1: {}, 2: {}}
    dev_chains = {FP.chain_key(c["doc_id"], c["tokens"]): c for c in (dev_res.get("chains") or [])}
    ver_all_ok = True
    for doc, T in FP.PLAN:
        key = FP.chain_key(doc, T)
        chain = dev_chains.get(key)
        if chain is None:
            print(f"[device] MISSING chain {key}", flush=True)
            all_ok = False; continue
        cdir = device_dir / "chains" / key
        dev = _dev_load(cdir)
        summary["chains"][key] = {"doc_id": doc, "tokens": T, "domain": FP.domain_of(doc),
                                  "device_ok": bool(chain.get("ok")),
                                  "device_wall_ms": chain.get("wall_ms"),
                                  "device_tokens_per_s": chain.get("steady_state_tokens_per_s"),
                                  "verification": {}, "pairwise": {}}
        all_ok = all_ok and bool(chain.get("ok"))
        # CPU data loaded per layer only to save memory.
        cpu_data = {p: _cpu_load(work, p, doc, T)[1] for p in CPU_PATHS}
        dev_ver = {}
        for l in range(3):
            # Device verification against exact CPU reference on saved moe_in/routes.
            X = np.ascontiguousarray(dev[("moe_in", l)].astype(np.float16))
            ids = dev[("router_ids", l)]; alpha = dev[("router_alpha", l)]
            slot = B.cpu_routed_slots_fp16(l, X, ids, ecache[l])
            ref_routed = MD.combine_fp32(slot, alpha)
            x32 = X.astype(np.float32)
            sr = shared_ref[l]
            g = (x32 @ sr["wg"]).astype(np.float32)
            u = (x32 @ sr["wu"]).astype(np.float32)
            z = (B.RP_silu(g) * u).astype(np.float32)
            ref_shared = (z @ sr["wd"]).astype(np.float32)
            gem = MR.compare_tensors(dev[("routedY", l)], ref_routed, 0.01, 0.002)
            gsh = MR.compare_tensors(dev[("sharedF", l)], ref_shared, 0.01, 0.002)
            gate_logit = (x32 @ sr["gate"].T).astype(np.float32)
            gate_sig = (1.0 / (1.0 + np.exp(-np.clip(gate_logit, -80, 80)))).astype(np.float32)
            ref_moe = (ref_routed + gate_sig * ref_shared).astype(np.float32).astype(np.float16).astype(np.float32)
            gmo = MR.compare_tensors(dev[("moe_out", l)], ref_moe, 0.01, 0.002)
            v_ok = bool(gem["ok"] and gsh["ok"] and gmo["ok"])
            ver_all_ok = ver_all_ok and v_ok
            dev_ver[f"L{l}"] = {
                "routedY_vs_cpu_ref": {k: gem.get(k) for k in
                                       ("ok", "max_abs_error", "max_tolerance_ratio", "exceeds_count")},
                "sharedF_vs_cpu_ref": {k: gsh.get(k) for k in
                                       ("ok", "max_abs_error", "max_tolerance_ratio", "exceeds_count")},
                "moe_out_vs_cpu_ref": {k: gmo.get(k) for k in
                                       ("ok", "max_abs_error", "max_tolerance_ratio", "exceeds_count")},
                "ok": v_ok,
            }
            summary["chains"][key]["verification"][f"L{l}"] = dev_ver[f"L{l}"]
            # Pairwise contrasts on arrays of this chain/layer.
            paths = {"A": cpu_data["A"], "A16": cpu_data["A16"],
                     "B": cpu_data["B"], "C": dev}
            for cname, lhs, rhs, desc in CONTRASTS:
                da, db = paths[lhs], paths[rhs]
                entry = {
                    "labels": f"{lhs} relative to {rhs}", "layer": l, "description": desc,
                    "hidden_out": _stats(da[("hidden_out", l)], db[("hidden_out", l)]),
                    "moe_in": _stats(da[("moe_in", l)], db[("moe_in", l)]),
                    "moe_out": _stats(da[("moe_out", l)], db[("moe_out", l)]),
                    "route": _route_diff(_items_for_route(da, l), _items_for_route(db, l),
                                         include_indices=(T <= 64 or l == 2)),
                }
                summary["chains"][key]["pairwise"].setdefault(cname, {})[f"L{l}"] = entry
            print(f"[verify] {key} L{l}: ok={v_ok} routed_ratio={gem.get('max_tolerance_ratio'):.5g} "
                  f"shared={gsh.get('max_tolerance_ratio'):.5g} moe={gmo.get('max_tolerance_ratio'):.5g}", flush=True)
        summary["device_verification"][key] = dev_ver
        del cpu_data, dev
    summary["device_verification_all_ok"] = bool(ver_all_ok)
    all_ok = all_ok and ver_all_ok

    # Aggregates by domain/length/layer.
    agg = {"by_domain_T64": {}, "by_length": {}, "all_chains": {}, "by_layer": {}}
    for cname, _lhs, _rhs, _desc in CONTRASTS:
        agg["by_domain_T64"][cname] = {}
        for dom in ("encyclopedia", "code", "dialogue"):
            chains = [k for k, v in summary["chains"].items()
                      if v["domain"] == dom and v["tokens"] == 64
                      and ("L2" in v["pairwise"].get(cname, {}))]
            agg["by_domain_T64"][cname][dom] = {
                "n": len(chains),
                "hidden_rel_l2": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["hidden_out"]["rel_l2"] for k in chains]),
                "moe_out_rel_l2": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["moe_out"]["rel_l2"] for k in chains]),
                "route_changed_fraction": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["route"]["changed_token_fraction"] for k in chains]),
                "route_jaccard_mean": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["route"]["set_jaccard_mean"] for k in chains]),
                "alpha_max_abs": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["route"]["alpha_max_abs"] for k in chains]),
            }
        agg["by_length"][cname] = {}
        for T in (64, 128, 256, 512):
            chains = [k for k, v in summary["chains"].items() if v["tokens"] == T
                      and ("L2" in v["pairwise"].get(cname, {}))]
            if not chains: continue
            agg["by_length"][cname][f"T{T}"] = {
                "n": len(chains),
                "hidden_rel_l2": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["hidden_out"]["rel_l2"] for k in chains]),
                "moe_out_rel_l2": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["moe_out"]["rel_l2"] for k in chains]),
                "route_changed_fraction": _agg([summary["chains"][k]["pairwise"][cname]["L2"]["route"]["changed_token_fraction"] for k in chains]),
            }
        all_chains = [k for k in summary["chains"]]
        agg["all_chains"][cname] = {}
        for l in range(3):
            agg["all_chains"][cname][f"L{l}"] = {
                "hidden_rel_l2": _agg([summary["chains"][k]["pairwise"][cname][f"L{l}"]["hidden_out"]["rel_l2"] for k in all_chains]),
                "max_abs": _agg([summary["chains"][k]["pairwise"][cname][f"L{l}"]["hidden_out"]["max_abs"] for k in all_chains]),
                "moe_out_rel_l2": _agg([summary["chains"][k]["pairwise"][cname][f"L{l}"]["moe_out"]["rel_l2"] for k in all_chains]),
                "route_changed_fraction": _agg([summary["chains"][k]["pairwise"][cname][f"L{l}"]["route"]["changed_token_fraction"] for k in all_chains]),
                "route_same_slot_fraction": _agg([
                    summary["chains"][k]["pairwise"][cname][f"L{l}"]["route"]["same_slot_count"] /
                    summary["chains"][k]["pairwise"][cname][f"L{l}"]["route"]["slots"] for k in all_chains]),
                "alpha_max_abs": _agg([summary["chains"][k]["pairwise"][cname][f"L{l}"]["route"]["alpha_max_abs"] for k in all_chains]),
            }
        for l in range(3):
            agg["by_layer"].setdefault(f"L{l}", {})[cname] = agg["all_chains"][cname][f"L{l}"]
    summary["aggregates"] = agg

    # Baseline equivalence against prior 64-token layer-by-layer archive and CPU reproduction.
    base_key = "encyclopedia_dev_T64"
    baseline = {"prior_archive": str(prior), "resident_vs_prior_layer_by_layer_C": {}}
    try:
        prior_dev = _dev_load(prior / "runs/device_C_fp16")
        new_dev = _dev_load(device_dir / "chains" / base_key)
        for l in range(3):
            baseline["resident_vs_prior_layer_by_layer_C"][f"L{l}"] = {
                "hidden_out": _stats(new_dev[("hidden_out", l)], prior_dev[("hidden_out", l)]),
                "moe_in": _stats(new_dev[("moe_in", l)], prior_dev[("moe_in", l)]),
                "moe_out": _stats(new_dev[("moe_out", l)], prior_dev[("moe_out", l)]),
                "routedY": _stats(new_dev[("routedY", l)], prior_dev[("routedY", l)]),
                "sharedF": _stats(new_dev[("sharedF", l)], prior_dev[("sharedF", l)]),
                "route": _route_diff(_items_for_route(new_dev, l), _items_for_route(prior_dev, l)),
            }
        baseline["cpu_A_reproduction_vs_prior"] = {}
        baseline["cpu_B_reproduction_vs_prior"] = {}
        for path, prior_rel in (("A", "official_A_bf16"), ("B", "independent_B_fp16")):
            _, new_cpu = _cpu_load(work, path, "encyclopedia_dev", 64)
            old_st = prior / "runs" / prior_rel / "stages"
            checks = {}
            for l in range(3):
                for k in ("hidden_out", "moe_in", "moe_out"):
                    old = np.load(old_st / f"{k}_L{l}.npy")
                    new = new_cpu[(k, l)]
                    checks[f"{k}_L{l}"] = {
                        "max_abs": float(np.max(np.abs(
                            np.asarray(new, dtype=np.float64) - np.asarray(old, dtype=np.float64)))),
                        "exact_equal": bool(np.array_equal(new, old)),
                        "rel_l2": _stats(new, old)["rel_l2"]}
            baseline[f"cpu_{path}_reproduction_vs_prior"] = checks
        baseline["cpu_B_reproduction_vs_prior_note"] = (
            "New B corpus runs use explicit single-thread BLAS/OpenMP contract matching the "
            "device-chain CPU glue; prior archive B used default BLAS threading, so B differs "
            "only by deterministic rounding (~0.27% final hidden rel_l2 on base 64 tokens). A is exact.")
    except Exception as exc:
        baseline["error"] = f"{type(exc).__name__}: {exc}"
    summary["baseline_equivalence"] = baseline

    # Overhead breakdown from all resident chains.
    timings_by_layer = {0: [], 1: [], 2: []}
    timings_all = []
    routed_by_layer = {0: [], 1: [], 2: []}
    per_chain_perf = {}
    for c in (dev_res.get("chains") or []):
        key = FP.chain_key(c["doc_id"], c["tokens"])
        per_chain_perf[key] = {
            "doc_id": c["doc_id"], "tokens": c["tokens"], "domain": FP.domain_of(c["doc_id"]),
            "wall_ms": c.get("wall_ms"), "tokens_per_s": c.get("steady_state_tokens_per_s"),
            "chain_prep_ms": c.get("chain_prep_ms"),
            "layers": [{"layer": b["layer"],
                        "timing_ms": b.get("timing_ms"),
                        "routed": {k: (b.get("routed") or {}).get(k) for k in ROUTED_KEYS},
                        "task_count": (b.get("routed") or {}).get("task_count"),
                        "round_count": (b.get("routed") or {}).get("round_count"),
                        "descriptor_m_histogram": (b.get("routed") or {}).get("descriptor_m_histogram"),
                        "weight_dma_zero_verified": b.get("weight_dma_zero_verified")}
                       for b in (c.get("layer_breakdowns") or [])],
        }
        for b in (c.get("layer_breakdowns") or []):
            l = int(b["layer"])
            timings_by_layer[l].append(b.get("timing_ms") or {})
            timings_all.append(b.get("timing_ms") or {})
            routed_by_layer[l].append(b.get("routed") or {})
    def _timing_agg(list_of_dicts):
        out = {}
        for k in TIMING_KEYS:
            vals = [d.get(k) for d in list_of_dicts if d.get(k) is not None]
            if vals: out[k] = _agg(vals)
        return out
    layer_means = {f"L{l}": {k: (v.get("mean") if isinstance(v, dict) else None)
                             for k, v in _timing_agg(timings_by_layer[l]).items()}
                   for l in range(3)}
    all_means = {k: (v.get("mean") if isinstance(v, dict) else None)
                 for k, v in _timing_agg(timings_all).items()}
    # Explicit component roll-up (mean per layer, ms and % of layer_total_wall).
    def _pct(ms):
        tot = all_means.get("layer_total_wall") or 0.0
        return float(100.0 * ms / tot) if tot else None
    cpu_attn = 0.0
    cpu_gdn = all_means.get("cpu_gdn_linear_attention") or 0.0
    cpu_ple = all_means.get("cpu_ple_forward") or 0.0
    cpu_hyper = (all_means.get("cpu_hyper_attn_mix") or 0.0) + \
                (all_means.get("cpu_hyper_mlp_mix") or 0.0)
    cpu_attn_inject = all_means.get("cpu_attn_inject_residual") or 0.0
    cpu_router = all_means.get("cpu_router") or 0.0
    cpu_shared = all_means.get("cpu_shared_ffn") or 0.0
    cpu_gate = all_means.get("cpu_shared_gate") or 0.0
    cpu_moe_host = (all_means.get("cpu_routed_combine") or 0.0) + \
                   (all_means.get("cpu_moe_gate_add") or 0.0) + \
                   (all_means.get("cpu_moe_residual_injection") or 0.0)
    cpu_dispatch = all_means.get("cpu_dispatch") or 0.0
    dev_total = all_means.get("device_routed_total") or 0.0
    cpu_total = cpu_attn + cpu_gdn + cpu_ple + cpu_hyper + cpu_attn_inject + cpu_router + \
        cpu_shared + cpu_gate + cpu_moe_host + cpu_dispatch
    components = [
        ("CPU full attention", cpu_attn, _pct(cpu_attn), "absent in layers 0-2 (all linear_attention)"),
        ("CPU GDN linear attention", cpu_gdn, _pct(cpu_gdn), "gated_delta_net"),
        ("CPU PLE", cpu_ple, _pct(cpu_ple), "layer 1 only"),
        ("CPU hyper connection mixes", cpu_hyper, _pct(cpu_hyper), "attn + mlp gated_residual"),
        ("CPU attention output injection", cpu_attn_inject, _pct(cpu_attn_inject), "residual multiply/add"),
        ("CPU Router", cpu_router, _pct(cpu_router), "FP32 router matmul/softmax/top8"),
        ("CPU Shared Expert FFN", cpu_shared, _pct(cpu_shared), "gate/up/silu/down"),
        ("CPU Shared Expert gate", cpu_gate, _pct(cpu_gate), "sigmoid gate"),
        ("CPU MoE host combine/residual", cpu_moe_host, _pct(cpu_moe_host), "gate add + residual injection"),
        ("CPU dispatch planning", cpu_dispatch, _pct(cpu_dispatch), "dispatch_plan"),
        ("RK1828 Routed Expert (device total)", dev_total, _pct(dev_total),
         "includes H2D/reset/submit/wait/completion/D2H/reorder/combine"),
    ]
    overhead = {
        "per_chain": per_chain_perf,
        "timing_ms_by_layer": {f"L{l}": _timing_agg(timings_by_layer[l]) for l in range(3)},
        "timing_ms_all_layers": _timing_agg(timings_all),
        "routed_internal_ms_by_layer": {
            f"L{l}": {k: _agg([d.get(k) for d in routed_by_layer[l] if d.get(k) is not None])
                      for k in ROUTED_KEYS}
            for l in range(3)},
        "routed_compute_card_us_sum_note": "compute_card_us_sum is recorded per layer in device run result (microseconds)",
        "component_means_ms": {
            "cpu_full_attention": cpu_attn, "cpu_gdn_linear_attention": cpu_gdn,
            "cpu_ple": cpu_ple, "cpu_hyper": cpu_hyper,
            "cpu_attn_inject_residual": cpu_attn_inject, "cpu_router": cpu_router,
            "cpu_shared_ffn": cpu_shared, "cpu_shared_gate": cpu_gate,
            "cpu_moe_host_combine_residual": cpu_moe_host, "cpu_dispatch": cpu_dispatch,
            "cpu_total_components": cpu_total, "device_routed_total": dev_total,
            "layer_total_wall": all_means.get("layer_total_wall"),
        },
        "components": [{"component": n, "mean_ms": m,
                        "percent_of_layer_total": p, "note": note}
                       for n, m, p, note in components],
        "cpu_attention_note": "layers 0-2 layer_types are linear_attention only; full attention cost is zero/absent",
        "steady_state_by_length": {
            f"T{T}": {
                "chains": len([v for v in per_chain_perf.values() if v["tokens"] == T]),
                "wall_ms": _agg([v["wall_ms"] for v in per_chain_perf.values() if v["tokens"] == T]),
                "tokens_per_s": _agg([v["tokens_per_s"] for v in per_chain_perf.values() if v["tokens"] == T]),
            } for T in (64, 128, 256, 512)
            if any(v["tokens"] == T for v in per_chain_perf.values())
        },
        "setup_amortization": {
            "setup_total_wall_ms": dev_res.get("setup_total_wall_ms"),
            "cpu_preload_ms": dev_res.get("cpu_preload_ms"),
            "chain_count": dev_res.get("chain_count"),
            "setup_ms_per_chain": (dev_res.get("setup_total_wall_ms") or 0.0) /
                                  max(1, int(dev_res.get("chain_count") or 1)),
            "prior_layer_by_layer_setup_ms_per_layer": [13611.379, 14518.411, 14461.125],
            "prior_layer_by_layer_setup_ms_per_chain": 13611.379 + 14518.411 + 14461.125,
            "note": "resident setup loads 768 experts once; steady-state chains incur no device weight reload",
        },
    }
    summary["overhead_breakdown"] = overhead

    summary["ok"] = bool(all_ok and ver_all_ok and dev_res.get("ok"))
    _write(out_path, summary)
    print(json.dumps({
        "out": str(out_path), "ok": summary["ok"],
        "cpu_runs_ok": all(bool(v["ok"]) for p in summary["cpu_runs"].values() for v in p.values()),
        "device_ok": dev_res.get("ok"), "verification_all_ok": ver_all_ok,
        "overhead_component_means_ms": overhead["component_means_ms"],
        "steady_state_by_length": overhead["steady_state_by_length"],
    }, indent=2))

if __name__ == "__main__":
    main()
