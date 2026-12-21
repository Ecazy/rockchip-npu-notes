#!/usr/bin/env python3
"""Independent FP16 / W4A16 RK1828 full 3-layer chain probe from token IDs.

Starts from the same initial token IDs as paths A/B, computes non-MoE glue
(embedding/PLE/attention/GDN/hyper) with the shared independent FP16 CPU
implementation, and executes each layer's routed MoE experts on RK1828.
The device MoE output feeds directly into the next layer's CPU glue (no
reference replacement).  Weights are loaded layer-by-layer in one device session.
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
import torch

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_layer1_prepare as L1  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402
import rk1828_independent_fp16_model as B  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = B.ROOT1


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


def run(out: Path, *, variant: str, tokens: int, device: str, timeout_ms: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    stages = out / "stages"
    stages.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-full-chain-device-v1", "out_dir": str(out),
        "variant": variant, "tokens": int(tokens), "ok": False, "device": device,
        "path": {"fp16": "C (FP16 RK1828)", "w4a16_g32": "D (W4A16 G32 RK1828)"}.get(variant, variant),
        "scope": "independent FP16 CPU non-MoE glue + RK1828 device routed experts; "
                 "continuous 3-layer hidden propagation from token IDs",
    }
    raw = None; allocator = None; used0 = None; layer_cleanups = []
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        token_ids = L1._doc_token_ids(B.ROOT1, "encyclopedia_dev")[:int(tokens)]
        result["token_ids"] = token_ids
        result["token_ids_sha256"] = _sha(np.asarray(token_ids, dtype="<i4").tobytes())
        # Initial hidden streams identical to path B (FP16 embeddings repeated hc_count).
        emb = B.load_embed_fp16(token_ids)
        config = json.loads((B.ROOT2 / "source/config.json").read_text())["text_config"]
        hidden = emb.repeat(1, 1, int(config["hc_count"]))
        ple_emb = B.load_ple_emb_fp16(token_ids)
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out,
                              phase_prefix="full_chain_" + variant)
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        token_source = MC.SubmissionTokenSource()
        stage_records = []
        for layer in (0, 1, 2):
            root = SC.ROOTS[layer]
            W32_meta = None
            t_lw0 = time.monotonic()
            lw = B.load_layer_weights_fp16(layer)
            lw_ms = round((time.monotonic() - t_lw0) * 1000.0, 3)
            sw = SC.load_shared_weights_layer(layer)
            _blobs, _offs, deq = SC.shared_payloads_for_variant(sw, variant if variant == "w4a16_g32" else "fp16")
            sw_eff = {"wg_fp32": deq["wg_fp32"], "wu_fp32": deq["wu_fp32"],
                      "wd_fp32": deq["wd_fp32"], "gate_w32": sw["gate_w32"]}
            router_w = lw["mlp"]["gate.weight"]
            gate_w = lw["mlp"]["shared_expert_gate.weight"]
            allocator = SC.Allocator(raw)
            before_ping = raw.ping()
            before_used = {b: int(before_ping["dram_banks"][b]["used_bytes"]) >> 32
                           for b in range(8)}
            t_setup0 = time.monotonic()
            bundle = SC.setup_layer_variants(
                raw, allocator, layer, out, variants=[variant], m4_bucket=True,
                verify_weight_readback=True, include_shared=False)
            setup_ms = round((time.monotonic() - t_setup0) * 1000.0, 3)
            # Non-MoE glue on CPU FP16 (same implementation as path B).
            t_glue0 = time.monotonic()
            cap = {}
            hyper_mlp, inject_mlp, moe_in = B.non_moe_step_fp16(
                hidden, layer, lw, config, ple_emb if layer == 1 else None, cap)
            glue_ms = round((time.monotonic() - t_glue0) * 1000.0, 3)
            # Router + device routed experts.
            t_r0 = time.monotonic()
            llm = B.cpu_router_fp16(moe_in, router_w)
            ids = np.ascontiguousarray(llm["ids"], dtype=np.int32)
            alpha = np.ascontiguousarray(llm["alpha"], dtype=np.float32)
            router_ms = round((time.monotonic() - t_r0) * 1000.0, 3)
            X_moe = np.ascontiguousarray(moe_in[0].to(torch.float16).numpy(), dtype=np.float16)
            t_d0 = time.monotonic()
            plan = MD.dispatch_plan(X_moe, ids, alpha,
                                    resident_by_core=MB.FULL_RESIDENT_BY_CORE)
            dispatch_ms = round((time.monotonic() - t_d0) * 1000.0, 3)
            rid = f"full_chain_L{layer}_{variant}"
            rctx = {"session_id": "full_chain", "request_id": rid, "route": rid,
                    "variant": variant, "layer": layer, "group": "full_chain"}
            routed = SC.run_routed_param_fast(
                raw, bundle["core_items"][variant], plan, X_moe, alpha, rctx, out,
                timeout_ms=timeout_ms, token_source=token_source, m4_bucket=True)
            if not routed["completion_validation"]["ok"] or routed["err_event_hex"] != "00" * 32:
                raise RuntimeError(f"device full chain completion failure L{layer} {variant}")
            # Shared/gate + combine, matching B helper exactly with device routed Y.
            moe = B.cpu_shared_gate_moe_fp16(
                moe_in, sw_eff, gate_w, router_w,
                routed_combine=np.ascontiguousarray(routed["Y_routed"], dtype=np.float32))
            if not np.array_equal(moe["ids"], ids) or not np.array_equal(moe["alpha"], alpha):
                raise RuntimeError("router recompute mismatch in full chain helper")
            hidden_out = B.apply_moe_residual_fp16(hyper_mlp, inject_mlp, moe["moe_out"])
            # Archive arrays and completion evidence.
            np.save(stages / f"hidden_in_L{layer}.npy", hidden[0].float().numpy())
            np.save(stages / f"hidden_out_L{layer}.npy", hidden_out[0].float().numpy())
            np.save(stages / f"moe_in_L{layer}.npy", moe_in[0].float().numpy())
            np.save(stages / f"moe_out_L{layer}.npy", moe["moe_out"][0].float().numpy())
            np.save(stages / f"routedY_L{layer}.npy", moe["routed_Y"])
            np.save(stages / f"sharedF_L{layer}.npy", moe["shared_F"])
            np.savez(stages / f"router_L{layer}.npz",
                     ids=ids, alpha=alpha, logits=np.ascontiguousarray(moe["logits"], dtype=np.float32),
                     probs=np.ascontiguousarray(moe["probs"], dtype=np.float32))
            rec_path = stages / f"records_L{layer}.jsonl"
            with rec_path.open("w", encoding="utf-8") as fh:
                for rr in routed["records"]:
                    fh.write(json.dumps(_jsonable(rr), ensure_ascii=False) + "\n")
            rec = {
                "layer": layer, "variant": variant, "request_id": rid,
                "token_count": int(X_moe.shape[0]),
                "hidden_in_sha256": _sha(np.ascontiguousarray(hidden[0].float().numpy(), dtype="<f4").tobytes()),
                "hidden_out_sha256": _sha(np.ascontiguousarray(hidden_out[0].float().numpy(), dtype="<f4").tobytes()),
                "moe_in_sha256": _sha(np.ascontiguousarray(moe_in[0].float().numpy(), dtype="<f4").tobytes()),
                "moe_out_sha256": _sha(np.ascontiguousarray(moe["moe_out"][0].float().numpy(), dtype="<f4").tobytes()),
                "router_ids_sha256": _sha(np.ascontiguousarray(ids, dtype="<i4").tobytes()),
                "router_alpha_sha256": _sha(np.ascontiguousarray(alpha, dtype="<f4").tobytes()),
                "timing_ms": {"lw_load": lw_ms, "setup": setup_ms, "glue": glue_ms,
                              "router": router_ms, "dispatch": dispatch_ms,
                              "routed": routed["duration_ms"]},
                "routed": {k: v for k, v in routed.items()
                           if k not in ("slot_F", "Y_routed", "records")},
                "completion_record_count": len(routed["records"]),
                "completion_records_file": rec_path.name,
                "completion_records_sha256": _sha(rec_path.read_bytes()),
                "descriptor_m_histogram": routed["descriptor_m_histogram"],
                "task_count": routed["task_count"], "round_count": routed["round_count"],
                "ok": bool(routed["completion_validation"]["ok"]
                           and routed["err_event_hex"] == "00" * 32
                           and np.isfinite(hidden_out.float().numpy()).all()),
            }
            stage_records.append(rec)
            print(f"[full-{variant}] L{layer}: setup={setup_ms}ms glue={glue_ms}ms "
                  f"router={router_ms}ms routed={routed['duration_ms']}ms tasks={routed['task_count']} "
                  f"hidden_out_sha={rec['hidden_out_sha256'][:12]} ok={rec['ok']}", flush=True)
            hidden = hidden_out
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
                "setup_summary": {
                    "weight_verified": bundle["summary"]["weight_verified"],
                    "descriptors_core0": bundle["summary"]["descriptors"].get("0"),
                },
            }
            layer_cleanups.append(cleanup)
            print(f"[full-{variant}] L{layer} freed leak_ok={cleanup['leak_ok']}", flush=True)
        result["stages"] = stage_records
        result["layer_cleanups"] = layer_cleanups
        result["leak_ok"] = all(c["leak_ok"] for c in layer_cleanups)
        result["err_event_hex_after"] = raw.read_err_event().hex()
        result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
        result["ok"] = bool(result["leak_ok"] and result["err_event_zero"]
                            and all(s["ok"] for s in stage_records)
                            and len(stage_records) == 3)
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
        if result.get("leak_ok") is False or result.get("err_event_zero") is False:
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "variant": variant, "stages": len(result.get("stages") or []),
                      "leak_ok": result.get("leak_ok"),
                      "err_event_zero": result.get("err_event_zero"),
                      "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--variant", default="fp16", choices=["fp16", "w4a16_g32"])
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
    return run(a.out_dir.resolve(), variant=a.variant, tokens=a.tokens,
               device=a.device, timeout_ms=a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
