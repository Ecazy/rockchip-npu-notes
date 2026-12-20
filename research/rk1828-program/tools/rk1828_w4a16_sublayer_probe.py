#!/usr/bin/env python3
"""RK1828 W4A16 MoE sublayer coverage + full dynamic-sublayer device probe.

Modes:
  coverage  - Layer1 256-expert balanced static route; every expert among all
              256 is executed on device and its output compared with a CPU
              reference computed from the exact dequantized weight payload.
  sublayer  - Online CPU Router -> dispatch -> parameterized M4/M8 device
              routed experts -> shared expert (CPU or device, variant-matched)
              -> CPU gate -> add, with full frozen-budget verification and
              FP16-reference accuracy metrics.

All allocations are tracked per bank; the probe always frees all buffers,
checks both unmapped-bank leak and err_event, and runs the MobileNet health
oracle before and after.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
DEFAULT_VARIANTS = ("fp16", "w4a16_g32", "w4a16_g128")
DEFAULT_SHARED_MODES = ("mixed_cpu_shared", "device_shared")
COVERAGE = {1: "layer1_coverage_T32", 2: "layer2_coverage_T32"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__array_shape__": list(obj.shape), "dtype": str(obj.dtype),
                "sha256": _sha(np.ascontiguousarray(obj, dtype="<f4").tobytes())}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, bytes):
        return {"__bytes__": len(obj), "sha256": _sha(obj)}
    return obj


def _health(out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    return {str(b): {"total_bytes": int(ping["dram_banks"][b]["total_bytes"]) >> 32,
                     "used_bytes": int(ping["dram_banks"][b]["used_bytes"]) >> 32}
            for b in range(8)}


def _compact_request(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in ("Y_actual", "Y_routed", "slot_F", "records")}
    out["record_count_returned"] = len(rec.get("records") or [])
    out["Y_actual_sha256"] = rec.get("Y_sha256")
    return out


def _strip_setup(summary: dict) -> dict:
    return summary


def _coverage_validate(slot_F: np.ndarray, ref_slot: np.ndarray, fp16_slot: np.ndarray,
                       ids: np.ndarray, budget: dict) -> dict:
    atol = float(budget["expert_F"]["atol"])
    rtol = float(budget["expert_F"]["rtol"])
    T, K, H = slot_F.shape
    expert_records = []
    failures = []
    seen = {}
    max_abs = 0.0
    max_ratio = 0.0
    for t in range(T):
        for s in range(K):
            e = int(ids[t, s])
            cmp = MR.compare_tensors(slot_F[t, s], ref_slot[t, s], atol, rtol)
            acc = SC._error_stats(slot_F[t, s], fp16_slot[t, s])
            seen[e] = seen.get(e, 0) + 1
            rec = {
                "expert": e, "token": t, "slot": s,
                "max_abs_vs_ref": float(cmp.get("max_abs_error") or 0.0),
                "max_ratio_vs_ref": float(cmp.get("max_tolerance_ratio") or 0.0),
                "exceeds_count": int(cmp.get("exceeds_count") or 0),
                "ok": bool(cmp["ok"]),
                "vs_fp16_max_abs": acc["max_abs"],
                "vs_fp16_rel_l2": acc["rel_l2"],
                "vs_fp16_cosine": acc["cosine"],
                "output_sha256": _sha(np.ascontiguousarray(slot_F[t, s], dtype="<f4").tobytes()),
            }
            expert_records.append(rec)
            max_abs = max(max_abs, rec["max_abs_vs_ref"])
            max_ratio = max(max_ratio, rec["max_ratio_vs_ref"])
            if not cmp["ok"]:
                failures.append({"expert": e, "token": t, "slot": s,
                                 "reasons": cmp.get("reasons")})
    covered = sorted(seen)
    missing = sorted(set(range(256)) - set(covered))
    duplicates = sorted({e for e, n in seen.items() if n != 1})
    unique_hash = len({r["output_sha256"] for r in expert_records})
    all_ok = bool(not failures and not missing and not duplicates
                  and np.isfinite(slot_F).all())
    # Accuracy aggregates vs FP16 slot reference.
    rel = np.asarray([r["vs_fp16_rel_l2"] for r in expert_records], dtype=np.float64)
    ma = np.asarray([r["vs_fp16_max_abs"] for r in expert_records], dtype=np.float64)
    cos = np.asarray([r["vs_fp16_cosine"] for r in expert_records
                      if r["vs_fp16_cosine"] is not None], dtype=np.float64)
    return {
        "ok": all_ok,
        "expert_count": len(covered),
        "missing_experts": missing,
        "duplicate_experts": duplicates,
        "slot_count": len(expert_records),
        "unique_output_sha256": unique_hash,
        "max_abs_vs_ref": max_abs,
        "max_ratio_vs_ref": max_ratio,
        "failures": failures[:16],
        "vs_fp16_accuracy": {
            "max_abs_max": float(ma.max()) if ma.size else 0.0,
            "max_abs_mean": float(ma.mean()) if ma.size else 0.0,
            "rel_l2_max": float(rel.max()) if rel.size else 0.0,
            "rel_l2_mean": float(rel.mean()) if rel.size else 0.0,
            "cosine_min": float(cos.min()) if cos.size else None,
            "cosine_mean": float(cos.mean()) if cos.size else None,
        },
        "expert_records": expert_records,
    }


def _run_coverage(raw, layer_bundle: dict, layer: int, variants: list[str], out: Path,
                  refs_root: Path, token_source: MC.SubmissionTokenSource,
                  timeout_ms: int, result: dict) -> list[dict]:
    root = SC.ROOTS[int(layer)]
    name = COVERAGE[int(layer)]
    route_dir = root / "routes" / name
    X = np.ascontiguousarray(np.load(route_dir / "X.npy"), dtype=np.float16)
    ids = np.load(route_dir / "ids.npy").astype(np.int32)
    alpha = np.load(route_dir / "alpha.npy").astype(np.float32)
    # Verify the route is a balanced all-256-expert coverage route.
    flat = ids.ravel().tolist()
    if sorted(flat) != list(range(256)):
        raise RuntimeError(f"{name} is not balanced 256-expert coverage (n={len(flat)})")
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    summaries = []
    for variant in variants:
        z = np.load(refs_root / f"layer{layer}" / f"{name}__{variant}.npz")
        ref_slot = z["slot_F"]
        if variant == "fp16":
            fp16_slot = ref_slot
        else:
            fp16_slot = np.load(refs_root / f"layer{layer}" / f"{name}__fp16.npz")["slot_F"]
        plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
        ctx = {"session_id": "coverage", "request_id": f"L{layer}_{name}__{variant}",
               "route": name, "variant": variant, "group": SC.GROUP_BY_VARIANT[variant]}
        core_items = layer_bundle["core_items"][variant]
        routed = SC.run_routed_param_fast(
            raw, core_items, plan, X, alpha, ctx, out, timeout_ms=timeout_ms,
            token_source=token_source, m4_bucket=True)
        val = _coverage_validate(routed["slot_F"], ref_slot, fp16_slot, ids, budget)
        rec = {
            "variant": variant, "layer": layer, "route": name,
            "T": int(X.shape[0]), "rows": int(X.shape[0] * 8),
            "validation": val,
            "routed": {k: v for k, v in routed.items() if k not in ("slot_F", "Y_routed", "records")},
            "completion_record_count": len(routed["records"]),
            "completion_first_record_keys": sorted((routed["records"][0] if routed["records"] else {}).keys()),
            "Y_routed_sha256": _sha(np.ascontiguousarray(routed["Y_routed"], dtype="<f4").tobytes()),
            "slot_F_sha256": _sha(np.ascontiguousarray(routed["slot_F"], dtype="<f4").tobytes()),
            "ok": bool(val["ok"] and routed["completion_validation"]["ok"]
                       and routed["err_event_hex"] == "00" * 32),
        }
        # Archive all completion records for this coverage run.
        rec_path = out / f"completion_records_{variant}.jsonl"
        with rec_path.open("w", encoding="utf-8") as fh:
            for r in routed["records"]:
                fh.write(json.dumps(_jsonable(r), ensure_ascii=False) + "\n")
        rec["completion_records_file"] = rec_path.name
        rec["completion_records_sha256"] = _sha(rec_path.read_bytes())
        summaries.append(rec)
        print(f"[coverage] L{layer} {variant}: ok={rec['ok']} experts={val['expert_count']} "
              f"max_abs={val['max_abs_vs_ref']:.3g} ratio={val['max_ratio_vs_ref']:.3g} "
              f"vs_fp16 rel_l2_mean={val['vs_fp16_accuracy']['rel_l2_mean']:.4g} "
              f"card={routed['compute_card_us_sum']:.1f}us wall={routed['duration_ms']:.1f}ms",
              flush=True)
    result["coverage"] = summaries
    return summaries


def _load_route_variant(layer: int, name: str, variant: str, refs_root: Path) -> dict:
    root = SC.ROOTS[int(layer)]
    rd = SC.load_route(root, name)
    z = np.load(refs_root / f"layer{layer}" / f"{name}__{variant}.npz")
    # Keep frozen FP16 references for accuracy metrics; override pass/fail refs
    # with the variant-matched quantized references.
    rd["ref_slot"] = z["slot_F"]
    rd["ref_routed_Y"] = z["routed_Y"]
    rd["ref_shared_F"] = z["shared_F"]
    rd["ref_gate_logit"] = z["gate_logit"]
    rd["ref_gate_sig"] = z["gate_sig"]
    rd["ref_gated"] = z["gated"]
    rd["ref_Y"] = z["Y_full"]
    return rd


def _run_sublayer(raw, layer_bundle: dict, layer: int, routes: list[str], variants: list[str],
                  shared_modes: list[str], trials: int, warmup: int, out: Path,
                  refs_root: Path, token_source: MC.SubmissionTokenSource,
                  timeout_ms: int, result: dict, save_arrays: bool = True) -> list[dict]:
    root = SC.ROOTS[int(layer)]
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    W32, wmeta = MB._load_router_weight(root)
    layer_bundle["W32"] = W32
    result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"],
                               "key": wmeta["key"]}
    all_records = []
    completion_fh = (out / "completion_records.jsonl").open("w", encoding="utf-8")
    try:
        for route_name in routes:
            route_datas = {
                v: _load_route_variant(layer, route_name, v, refs_root) for v in variants
            }
            for trial in range(warmup):
                for vi, variant in enumerate(variants):
                    for si, shared_mode in enumerate(shared_modes):
                        rid = (f"L{layer}_{route_name}__{variant}__{shared_mode}"
                               f"__warm{trial}")
                        ctx = {"session_id": "sublayer", "request_id": rid,
                               "route": route_name, "variant": variant,
                               "shared_variant": shared_mode,
                               "group": SC.GROUP_BY_VARIANT[variant]}
                        rec = SC.execute_variant_request(
                            raw, layer_bundle, variant, shared_mode, route_datas[variant],
                            budget, ctx, out, timeout_ms=timeout_ms,
                            token_source=token_source, online_router=True)
                        for r in rec.get("records") or []:
                            completion_fh.write(json.dumps(_jsonable(
                                {"request_id": rid, "entry": r}), ensure_ascii=False) + "\n")
                        print(f"[sublayer] warm {rid}: ok={rec['ok']} total={rec['total_ms']}ms "
                              f"routed={rec['routed']['duration_ms']}ms "
                              f"shared={rec['shared']['duration_ms']}ms", flush=True)
            for trial in range(trials):
                pairs = [(v, s) for v in variants for s in shared_modes]
                rot = trial % max(1, len(pairs))
                order = pairs[rot:] + pairs[:rot]
                for variant, shared_mode in order:
                    rid = (f"L{layer}_{route_name}__{variant}__{shared_mode}__t{trial}")
                    ctx = {"session_id": "sublayer", "request_id": rid,
                           "route": route_name, "variant": variant,
                           "shared_variant": shared_mode,
                           "group": SC.GROUP_BY_VARIANT[variant]}
                    save_dir = None
                    if save_arrays and trial == 0:
                        save_dir = out / "outputs"
                    rec = SC.execute_variant_request(
                        raw, layer_bundle, variant, shared_mode, route_datas[variant],
                        budget, ctx, out, timeout_ms=timeout_ms,
                        token_source=token_source, online_router=True,
                        save_arrays_dir=save_dir)
                    for r in rec.get("records") or []:
                        completion_fh.write(json.dumps(_jsonable(
                            {"request_id": rid, "entry": r}), ensure_ascii=False) + "\n")
                    compact = _compact_request(rec)
                    compact["trial"] = int(trial)
                    compact["order"] = order.index((variant, shared_mode))
                    all_records.append(compact)
                    print(f"[sublayer] {rid} order={compact['order']} "
                          f"total={compact['total_ms']}ms "
                          f"routed={compact['routed']['duration_ms']}ms "
                          f"shared={compact['shared']['duration_ms']}ms "
                          f"verify={compact['verification']['ok']} "
                          f"vs_fp16_Y_rel_l2="
                          f"{(compact.get('accuracy_vs_fp16_reference') or {}).get('Y_vs_fp16_ref', {}).get('rel_l2')}",
                          flush=True)
    finally:
        completion_fh.close()
    result["sublayer"] = all_records
    result["completion_records"] = {
        "path": "completion_records.jsonl",
        "bytes": (out / "completion_records.jsonl").stat().st_size,
        "sha256": _sha((out / "completion_records.jsonl").read_bytes()),
    }
    return all_records


def run(out: Path, *, mode: str, layer: int, routes: list[str], variants: list[str],
        shared_modes: list[str], trials: int, warmup: int, device: str,
        refs_root: Path, timeout_ms: int, save_arrays: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-sublayer-probe-v1",
        "out_dir": str(out), "mode": mode, "layer": layer, "variants": list(variants),
        "shared_modes": list(shared_modes), "trials": int(trials), "warmup": int(warmup),
        "timer_contract": "single host monotonic total_ms from before online Router to after final routed+gate*shared add; verification and archive I/O outside total_ms; per-submission completion reset/postchecks inside total_ms",
        "ok": False, "device": device,
    }
    raw = None; allocator = None; session_state = {"safe_to_free": True}; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4_sublayer")
        raw.open()
        ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        allocator = SC.Allocator(raw)
        t_setup0 = time.monotonic()
        layer_bundle = SC.setup_layer_variants(
            raw, allocator, layer, out, variants=variants, m4_bucket=True,
            verify_weight_readback=True, include_shared=True)
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["setup"] = layer_bundle["summary"]
        result["allocator_records_count"] = len(allocator.records)
        result["allocator_records_sha256"] = _sha(
            json.dumps(allocator.records, sort_keys=True).encode())
        token_source = MC.SubmissionTokenSource()
        if mode in ("coverage", "both"):
            _run_coverage(raw, layer_bundle, layer, variants, out, refs_root,
                          token_source, timeout_ms, result)
        if mode in ("sublayer", "both"):
            if not routes:
                routes = list(SC_ROUTE_SETS_HINT.get(int(layer), []))
            _run_sublayer(raw, layer_bundle, layer, routes, variants, shared_modes,
                          trials, warmup, out, refs_root, token_source, timeout_ms,
                          result, save_arrays=save_arrays)
        # Cleanup and leak check while still holding raw handle.
        free_errors = allocator.free_all()
        result["free_errors"] = free_errors
        p_after = raw.ping(); result["raw_ping_after_free"] = p_after
        result["bank_stats_after_free"] = _decode_ping(p_after)
        result["leak_bytes_banks_decoded"] = {
            str(b): (int(p_after["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
            for b in range(8)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
        result["err_event_hex_after"] = raw.read_err_event().hex()
        result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
        result["allocator_summary"] = allocator.summary()
        result["ok"] = bool(
            not free_errors and result["leak_ok"] and result["err_event_zero"]
            and (not result.get("coverage") or all(c["ok"] for c in result["coverage"]))
            and (not result.get("sublayer") or all(
                c["verification"]["ok"] for c in result["sublayer"]))
        )
        if not result["ok"] and not result.get("failure_class"):
            result["failure_class"] = "verification_or_cleanup"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if allocator is not None and not allocator.freed:
            try:
                fe = allocator.free_all()
                result["emergency_free_errors"] = fe
            except BaseException as exc:
                result["emergency_free_exception"] = str(exc)
        if raw is not None:
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_final"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)}
                    result["leak_ok"] = result.get("leak_ok", True) and all(
                        v == 0 for v in result["leak_bytes_banks_final"].values())
                result["err_event_hex_after_final"] = raw.read_err_event().hex()
                result["err_event_zero"] = (result.get("err_event_zero", True)
                                            and result["err_event_hex_after_final"] == "00" * 32)
            except BaseException as exc:
                result["ping_after_error"] = str(exc)
                result["ok"] = False
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors"):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    cov = result.get("coverage") or []
    sub = result.get("sublayer") or []
    print(json.dumps({
        "ok": result.get("ok"), "failure_class": result.get("failure_class"),
        "mode": mode, "layer": layer,
        "coverage_all_ok": all(c["ok"] for c in cov) if cov else None,
        "sublayer_count": len(sub),
        "sublayer_all_verify_ok": all(c["verification"]["ok"] for c in sub) if sub else None,
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
        "setup_outer_ms": result.get("setup_outer_ms"),
    }, indent=2))
    return 0 if result.get("ok") else 2


# Filled from the core module/route sets without importing the heavy scripts.
SC_ROUTE_SETS_HINT = {
    0: ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32",
        "code_dev_T8", "dialogue_dev_T8"],
    1: ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32",
        "code_dev_T8", "dialogue_dev_T8"],
    2: ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--mode", choices=["coverage", "sublayer", "both"], default="sublayer")
    ap.add_argument("--routes", default="")
    ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    ap.add_argument("--shared-modes", default=",".join(DEFAULT_SHARED_MODES))
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--refs-root", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--timeout-ms", type=int, default=4000)
    ap.add_argument("--no-save-arrays", action="store_true")
    ap.add_argument("--purpose", required=True)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") \
        if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    routes = [x for x in a.routes.split(",") if x]
    variants = [x for x in a.variants.split(",") if x]
    shared_modes = [x for x in a.shared_modes.split(",") if x]
    return run(a.out_dir.resolve(), mode=a.mode, layer=a.layer, routes=routes,
               variants=variants, shared_modes=shared_modes, trials=a.trials,
               warmup=a.warmup, device=a.device, refs_root=a.refs_root.resolve(),
               timeout_ms=a.timeout_ms, save_arrays=not a.no_save_arrays)


if __name__ == "__main__":
    raise SystemExit(main())
