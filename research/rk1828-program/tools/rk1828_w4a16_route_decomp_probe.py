#!/usr/bin/env python3
"""Four-arm continuous 3-layer routing-error decomposition probe.

Arms (per layer):
  A: FP16 expert weights + FP16 dynamic CPU Router route ids/alpha (baseline)
  B: W4A16 G32 weights + fixed A-layer route ids and fixed A-layer alpha
  C: W4A16 G32 weights + fixed A-layer ids, alpha recomputed from current hidden
  D: W4A16 G32 weights + fully dynamic route ids/alpha from current hidden

Continuous chain: device L0 MoE -> CPU BF16 glue -> device L1 -> CPU glue -> device L2
on the real 64-token encyclopedia_dev prefix.  A's per-layer route is computed
from A's current hidden and frozen for B/C at the same layer.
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
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_three_layer_chain as TLC  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ARMS = ("A", "B", "C", "D")
ARM_VARIANT = {"A": "fp16", "B": "w4a16_g32", "C": "w4a16_g32", "D": "w4a16_g32"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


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


def _route_digest(ids: np.ndarray, alpha: np.ndarray) -> dict:
    return {
        "ids_shape": list(ids.shape), "alpha_shape": list(alpha.shape),
        "ids_sha256": _sha(np.ascontiguousarray(ids, dtype="<i4").tobytes()),
        "alpha_sha256": _sha(np.ascontiguousarray(alpha, dtype="<f4").tobytes()),
        "used_experts": int(np.count_nonzero(
            np.bincount(ids.reshape(-1).astype(np.int64), minlength=256))),
        "alpha_row_sum_min": float(alpha.sum(axis=1).min()),
        "alpha_row_sum_max": float(alpha.sum(axis=1).max()),
    }


def run(out: Path, *, tokens: int, device: str, timeout_ms: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    stages_dir = out / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-route-decomp-probe-v1", "out_dir": str(out),
        "tokens": int(tokens), "arms": {
            "A": "fp16 weights + FP16 dynamic Router route ids/alpha",
            "B": "w4a16_g32 weights + fixed A-layer ids and fixed A-layer alpha",
            "C": "w4a16_g32 weights + fixed A-layer ids, alpha recomputed from current hidden",
            "D": "w4a16_g32 weights + full dynamic ids/alpha from current hidden",
        },
        "ok": False, "device": device,
        "scope": "continuous 3-layer device MoE chain with CPU BF16 non-MoE glue on "
                 "64-token encyclopedia_dev prefix; four routing/quantization arms",
    }
    raw = None; allocator = None; used_initial = None; layer_cleanups = []
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        chain_ctx = TLC.ThreeLayerChainContext(tokens=tokens)
        result["glue_baseline_check"] = chain_ctx.baseline_full64_check()
        prefix_ctx = chain_ctx.prefix_context(tokens)
        X0 = prefix_ctx["X0"]
        np.save(stages_dir / "X_L0.npy", X0)
        result["X0_sha256"] = _sha(np.ascontiguousarray(X0, dtype="<f2").tobytes())
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out,
                              phase_prefix="w4_route_decomp")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used_initial = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        token_source = MC.SubmissionTokenSource()
        stage_inputs = {0: {arm: X0 for arm in ARMS}}
        stage_vis1 = {}
        a_routes = {}
        stage_records = []
        for layer in (0, 1, 2):
            root = SC.ROOTS[layer]
            W32, wmeta = MB._load_router_weight(root)
            allocator = SC.Allocator(raw)
            before_ping = raw.ping()
            before_used = {b: int(before_ping["dram_banks"][b]["used_bytes"]) >> 32
                           for b in range(8)}
            t_setup0 = time.monotonic()
            bundle = SC.setup_layer_variants(
                raw, allocator, layer, out, variants=["fp16", "w4a16_g32"],
                m4_bucket=True, verify_weight_readback=True, include_shared=True)
            result[f"layer{layer}_setup_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
            result[f"layer{layer}_setup"] = {
                "weight_verified": bundle["summary"]["weight_verified"],
                "allocator": bundle["summary"]["allocator"],
                "descriptors_core0": bundle["summary"]["descriptors"].get("0"),
            }
            # Compute current-hidden router for every arm (for analysis + dynamic arms).
            routers_cur = {}
            for arm in ARMS:
                X = np.ascontiguousarray(stage_inputs[layer][arm], dtype=np.float16)
                t0 = time.monotonic()
                ind = RT.independent_router_fp32(X, W32)
                routers_cur[arm] = (ind, round((time.monotonic() - t0) * 1000.0, 3))
            ind_A = routers_cur["A"][0]
            ids_A = np.ascontiguousarray(ind_A["ids"], dtype=np.int32)
            alpha_A = np.ascontiguousarray(ind_A["alpha"], dtype=np.float32)
            a_routes[layer] = {"ids": ids_A.copy(), "alpha": alpha_A.copy(),
                               "logits": np.ascontiguousarray(ind_A["logits"], dtype=np.float32),
                               "probs": np.ascontiguousarray(ind_A["probs"], dtype=np.float32)}
            # Construct used routes per arm.
            used_routes = {}
            for arm in ARMS:
                ind, _rms = routers_cur[arm]
                X = np.ascontiguousarray(stage_inputs[layer][arm], dtype=np.float16)
                if arm == "A":
                    ids_u, alpha_u = ids_A.copy(), alpha_A.copy()
                    mode = "dynamic_fp16_router"
                elif arm == "B":
                    ids_u, alpha_u = ids_A.copy(), alpha_A.copy()
                    mode = "fixed_A_ids_and_alpha"
                elif arm == "C":
                    probs = ind["probs"].astype(np.float32)
                    vals = np.take_along_axis(probs, ids_A.astype(np.int64), axis=1)
                    denom = vals.sum(axis=1, keepdims=True).astype(np.float32)
                    if np.any(denom <= 0):
                        raise RuntimeError("non-positive fixed-id probability sum in arm C")
                    alpha_u = (vals / denom).astype(np.float32)
                    if alpha_u.shape != ids_A.shape or not np.isfinite(alpha_u).all():
                        raise RuntimeError("bad alpha_C")
                    ids_u = ids_A.copy()
                    mode = "fixed_A_ids_alpha_recomputed_on_current_hidden"
                else:
                    ids_u = np.ascontiguousarray(ind["ids"], dtype=np.int32)
                    alpha_u = np.ascontiguousarray(ind["alpha"], dtype=np.float32)
                    mode = "dynamic_g32_router"
                used_routes[arm] = {
                    "ids": ids_u, "alpha": alpha_u, "mode": mode,
                    "current_logits": np.ascontiguousarray(ind["logits"], dtype=np.float32),
                    "current_probs": np.ascontiguousarray(ind["probs"], dtype=np.float32),
                    "current_ids_dynamic": np.ascontiguousarray(ind["ids"], dtype=np.int32),
                    "current_alpha_dynamic": np.ascontiguousarray(ind["alpha"], dtype=np.float32),
                    "router_current_ms": routers_cur[arm][1],
                }
            for arm in ARMS:
                variant = ARM_VARIANT[arm]
                X = np.ascontiguousarray(stage_inputs[layer][arm], dtype=np.float16)
                ur = used_routes[arm]
                ids_u, alpha_u = ur["ids"], ur["alpha"]
                t_req0 = time.monotonic()
                t_d0 = time.monotonic()
                plan = MD.dispatch_plan(X, ids_u, alpha_u,
                                        resident_by_core=MB.FULL_RESIDENT_BY_CORE)
                dispatch_ms = (time.monotonic() - t_d0) * 1000.0
                rid = f"route_decomp_L{layer}_{arm}"
                rctx = {"session_id": "route_decomp", "request_id": rid,
                        "route": rid, "variant": variant, "arm": arm, "layer": layer,
                        "group": SC.GROUP_BY_VARIANT[variant]}
                routed = SC.run_routed_param_fast(
                    raw, bundle["core_items"][variant], plan, X, alpha_u, rctx, out,
                    timeout_ms=timeout_ms, token_source=token_source, m4_bucket=True)
                sw_eff = bundle["shared_weights_by_variant"][variant]
                t_s0 = time.monotonic()
                shared_F = SL.shared_ffn_runtime_cpu(X, sw_eff)
                shared_ms = (time.monotonic() - t_s0) * 1000.0
                t_g0 = time.monotonic()
                gate = SL.shared_gate_cpu(X, sw_eff["gate_w32"])
                gate_ms = (time.monotonic() - t_g0) * 1000.0
                gated = (gate["gate_sigmoid"] * shared_F).astype(np.float32)
                Y = (routed["Y_routed"] + gated).astype(np.float32)
                total_ms = (time.monotonic() - t_req0) * 1000.0
                # Archive arrays and routing details.
                np.save(stages_dir / f"X_L{layer}_{arm}.npy", X)
                np.save(stages_dir / f"Y_L{layer}_{arm}.npy", Y)
                np.save(stages_dir / f"Yrouted_L{layer}_{arm}.npy", routed["Y_routed"])
                np.save(stages_dir / f"slotF_L{layer}_{arm}.npy", routed["slot_F"])
                np.save(stages_dir / f"sharedF_L{layer}_{arm}.npy", shared_F)
                np.save(stages_dir / f"gate_sig_L{layer}_{arm}.npy", gate["gate_sigmoid"])
                np.save(stages_dir / f"gate_logit_L{layer}_{arm}.npy", gate["gate_logit"])
                np.savez(stages_dir / f"route_L{layer}_{arm}.npz",
                         ids_used=np.ascontiguousarray(ids_u, dtype=np.int32),
                         alpha_used=np.ascontiguousarray(alpha_u, dtype=np.float32),
                         logits_current=ur["current_logits"],
                         probs_current=ur["current_probs"],
                         ids_dynamic=ur["current_ids_dynamic"],
                         alpha_dynamic=ur["current_alpha_dynamic"])
                rec_path = stages_dir / f"records_L{layer}_{arm}.jsonl"
                with rec_path.open("w", encoding="utf-8") as fh:
                    for rr in routed["records"]:
                        fh.write(json.dumps(_jsonable(rr), ensure_ascii=False) + "\n")
                rec_summary = {
                    "layer": layer, "arm": arm, "variant": variant, "request_id": rid,
                    "route_mode": ur["mode"],
                    "X_shape": list(X.shape), "X_sha256": _sha(X.tobytes()),
                    "Y_sha256": _sha(np.ascontiguousarray(Y, dtype="<f4").tobytes()),
                    "route_digest": _route_digest(ids_u, alpha_u),
                    "current_dynamic_route_digest": _route_digest(
                        ur["current_ids_dynamic"], ur["current_alpha_dynamic"]),
                    "timing_ms": {
                        "total": round(total_ms, 4),
                        "router_current": ur["router_current_ms"],
                        "dispatch": round(dispatch_ms, 4),
                        "routed": routed["duration_ms"],
                        "shared_ffn": round(shared_ms, 4),
                        "gate": round(gate_ms, 4),
                    },
                    "routed": {k: v for k, v in routed.items()
                               if k not in ("slot_F", "Y_routed", "records")},
                    "completion_record_count": len(routed["records"]),
                    "completion_records_file": rec_path.name,
                    "completion_records_sha256": _sha(rec_path.read_bytes()),
                    "completion_validation_ok": bool(routed["completion_validation"]["ok"]),
                    "descriptor_m_histogram": routed["descriptor_m_histogram"],
                    "task_count": routed["task_count"],
                    "round_count": routed["round_count"],
                    "ok": bool(routed["completion_validation"]["ok"]
                               and routed["err_event_hex"] == "00" * 32
                               and np.isfinite(Y).all()),
                }
                stage_records.append(rec_summary)
                print(f"[route-decomp] L{layer} {arm} ({ur['mode']}): tasks={routed['task_count']} "
                      f"total={total_ms:.2f}ms Y_sha={rec_summary['Y_sha256'][:12]} "
                      f"ok={rec_summary['ok']}", flush=True)
                stage_inputs.setdefault(layer + 1, {})[arm] = Y
            free_errors = allocator.free_all()
            after_ping = raw.ping()
            after_used = {b: int(after_ping["dram_banks"][b]["used_bytes"]) >> 32
                          for b in range(8)}
            delta = {str(b): after_used[b] - before_used[b] for b in range(8)}
            cleanup = {
                "layer": layer, "free_errors": free_errors,
                "used_before": {str(b): before_used[b] for b in range(8)},
                "used_after": {str(b): after_used[b] for b in range(8)},
                "delta": delta, "leak_ok": all(v == 0 for v in delta.values()),
                "allocator_summary": allocator.summary(),
            }
            layer_cleanups.append(cleanup)
            print(f"[route-decomp] L{layer} freed leak_ok={cleanup['leak_ok']}", flush=True)
            if layer == 0:
                X1s = {}
                for arm in ARMS:
                    t0 = time.monotonic()
                    X1, vis1 = chain_ctx.derive_x1(prefix_ctx, stage_inputs[1][arm])
                    X1s[arm] = X1
                    stage_vis1[arm] = vis1
                    np.save(stages_dir / f"X_L1_{arm}.npy", X1)
                    result[f"glue_L0_to_L1_{arm}_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
                    result[f"X1_{arm}_sha256"] = _sha(X1.tobytes())
                result["X1_B_eq_C_eq_D"] = bool(
                    np.array_equal(X1s["B"], X1s["C"]) and np.array_equal(X1s["B"], X1s["D"]))
                stage_inputs[1] = X1s
            elif layer == 1:
                X2s = {}
                for arm in ARMS:
                    t0 = time.monotonic()
                    X2 = chain_ctx.derive_x2(stage_vis1[arm], stage_inputs[2][arm])
                    X2s[arm] = X2
                    np.save(stages_dir / f"X_L2_{arm}.npy", X2)
                    result[f"glue_L1_to_L2_{arm}_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
                    result[f"X2_{arm}_sha256"] = _sha(X2.tobytes())
                stage_inputs[2] = X2s
        result["stages"] = stage_records
        result["layer_cleanups"] = layer_cleanups
        result["leak_ok"] = all(c["leak_ok"] for c in layer_cleanups)
        result["err_event_hex_after"] = raw.read_err_event().hex()
        result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
        result["ok"] = bool(
            result["leak_ok"] and result["err_event_zero"]
            and all(s["ok"] for s in stage_records)
            and len(stage_records) == 3 * len(ARMS))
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
                result["emergency_free_errors"] = allocator.free_all()
            except BaseException as exc:
                result["emergency_free_exception"] = str(exc)
        if raw is not None:
            try:
                p = raw.ping(); result["raw_ping_after"] = p
                result["bank_stats_after"] = _decode_ping(p)
                if used_initial is not None:
                    result["leak_bytes_banks_final"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used_initial[b]
                        for b in range(8)}
                    result["leak_ok"] = result.get("leak_ok", True) and all(
                        v == 0 for v in result["leak_bytes_banks_final"].values())
                result["err_event_hex_after_final"] = raw.read_err_event().hex()
                result["err_event_zero"] = (result.get("err_event_zero", True)
                                            and result["err_event_hex_after_final"] == "00" * 32)
            except BaseException as exc:
                result["ping_after_error"] = str(exc); result["ok"] = False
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
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("layer_cleanups") and (not result.get("leak_ok")
                                             or result.get("err_event_zero") is False):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False:
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "stages": len(result.get("stages") or []),
                      "leak_ok": result.get("leak_ok"),
                      "err_event_zero": result.get("err_event_zero"),
                      "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--timeout-ms", type=int, default=4000)
    ap.add_argument("--purpose", required=True)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") \
        if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), tokens=a.tokens, device=a.device,
               timeout_ms=a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
