#!/usr/bin/env python3
"""Full MoE sublayer arm comparison: FP16/G32 x M4/M8 single vs parameterized Chain2."""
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
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
DEFAULT_ROUTES = ["encyclopedia_dev_T1", "encyclopedia_dev_T8", "encyclopedia_dev_T32",
                  "code_dev_T8", "dialogue_dev_T8"]
ARMS = [
    {"arm": "fp16_single", "variant": "fp16", "chain_mode": False},
    {"arm": "fp16_chain2", "variant": "fp16", "chain_mode": True},
    {"arm": "g32_single", "variant": "w4a16_g32", "chain_mode": False},
    {"arm": "g32_chain2", "variant": "w4a16_g32", "chain_mode": True},
]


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


def _compact(rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in ("Y_actual", "Y_routed", "slot_F", "records")}
    out["record_count_returned"] = len(rec.get("records") or [])
    out["Y_actual_sha256"] = rec.get("Y_sha256")
    return out


def _load_route_variant(layer: int, name: str, variant: str, refs_root: Path) -> dict:
    root = SC.ROOTS[int(layer)]
    rd = SC.load_route(root, name)
    z = np.load(refs_root / f"layer{layer}" / f"{name}__{variant}.npz")
    rd["ref_slot"] = z["slot_F"]
    rd["ref_routed_Y"] = z["routed_Y"]
    rd["ref_shared_F"] = z["shared_F"]
    rd["ref_gate_logit"] = z["gate_logit"]
    rd["ref_gate_sig"] = z["gate_sig"]
    rd["ref_gated"] = z["gated"]
    rd["ref_Y"] = z["Y_full"]
    return rd


def run(out: Path, *, layer: int, routes: list[str], trials: int, warmup: int,
        refs_root: Path, device: str, timeout_ms: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-chain-combo-probe-v1", "out_dir": str(out),
        "layer": int(layer), "routes": list(routes), "trials": int(trials),
        "warmup": int(warmup), "arms": ARMS, "variant": "mixed_cpu_shared",
        "ok": False, "device": device,
        "timer_contract": "single host monotonic total_ms from before online Router to after final routed+gate*shared add; verification and archive I/O outside total_ms; per-submission completion reset/postchecks inside total_ms",
    }
    raw = None; allocator = None; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        root = SC.ROOTS[int(layer)]
        budget = json.loads((root / "budget/frozen_budget.json").read_text())
        W32, wmeta = MB._load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"],
                                   "key": wmeta["key"]}
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out,
                              phase_prefix="w4_chain_combo")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        allocator = SC.Allocator(raw)
        t_setup0 = time.monotonic()
        variants = ["fp16", "w4a16_g32"]
        layer_bundle = SC.setup_layer_variants(
            raw, allocator, layer, out, variants=variants, m4_bucket=True,
            verify_weight_readback=True, include_shared=True)
        layer_bundle["W32"] = W32
        chain_setup = {}
        for v in variants:
            chain_setup[v] = SC.setup_chain_for_variant(raw, allocator, layer_bundle, v)
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["setup"] = layer_bundle["summary"]
        result["chain_setup"] = chain_setup
        result["allocator_records_count"] = len(allocator.records)
        result["allocator_records_sha256"] = _sha(
            json.dumps(allocator.records, sort_keys=True).encode())
        result["allocator_summary"] = allocator.summary()
        token_source = MC.SubmissionTokenSource()
        all_records = []
        completion_fh = (out / "completion_records.jsonl").open("w", encoding="utf-8")
        try:
            for route_name in routes:
                route_datas = {
                    v: _load_route_variant(layer, route_name, v, refs_root) for v in variants
                }
                for trial in range(warmup):
                    for arm in ARMS:
                        rid = f"L{layer}_{route_name}__{arm['arm']}__warm{trial}"
                        ctx = {"session_id": "combo", "request_id": rid,
                               "route": route_name, "variant": arm["variant"],
                               "shared_variant": "mixed_cpu_shared",
                               "arm": arm["arm"],
                               "group": SC.GROUP_BY_VARIANT[arm["variant"]]}
                        rec = SC.execute_variant_request(
                            raw, layer_bundle, arm["variant"], "mixed_cpu_shared",
                            route_datas[arm["variant"]], budget, ctx, out,
                            timeout_ms=timeout_ms, token_source=token_source,
                            online_router=True, chain_mode=arm["chain_mode"])
                        for rr in rec.get("records") or []:
                            completion_fh.write(json.dumps(_jsonable(
                                {"request_id": rid, "arm": arm["arm"], "entry": rr}),
                                ensure_ascii=False) + "\n")
                        print(f"[combo] warm {rid}: total={rec['total_ms']}ms "
                              f"routed={rec['routed']['duration_ms']}ms ok={rec['ok']}",
                              flush=True)
                for trial in range(trials):
                    rot = trial % len(ARMS)
                    order = ARMS[rot:] + ARMS[:rot]
                    for arm in order:
                        rid = f"L{layer}_{route_name}__{arm['arm']}__t{trial}"
                        ctx = {"session_id": "combo", "request_id": rid,
                               "route": route_name, "variant": arm["variant"],
                               "shared_variant": "mixed_cpu_shared",
                               "arm": arm["arm"],
                               "group": SC.GROUP_BY_VARIANT[arm["variant"]]}
                        rec = SC.execute_variant_request(
                            raw, layer_bundle, arm["variant"], "mixed_cpu_shared",
                            route_datas[arm["variant"]], budget, ctx, out,
                            timeout_ms=timeout_ms, token_source=token_source,
                            online_router=True, chain_mode=arm["chain_mode"])
                        for rr in rec.get("records") or []:
                            completion_fh.write(json.dumps(_jsonable(
                                {"request_id": rid, "arm": arm["arm"], "entry": rr}),
                                ensure_ascii=False) + "\n")
                        compact = _compact(rec)
                        compact["trial"] = int(trial)
                        compact["arm"] = arm["arm"]
                        compact["order"] = order.index(arm)
                        all_records.append(compact)
                        print(f"[combo] {rid} order={compact['order']} "
                              f"total={compact['total_ms']}ms "
                              f"routed={compact['routed']['duration_ms']}ms "
                              f"verify={compact['verification']['ok']} "
                              f"pairs={compact['routed'].get('chain2_pair_count')} "
                              f"single={compact['routed'].get('single_count')}",
                              flush=True)
        finally:
            completion_fh.close()
        result["records"] = all_records
        result["completion_records"] = {
            "path": "completion_records.jsonl",
            "bytes": (out / "completion_records.jsonl").stat().st_size,
            "sha256": _sha((out / "completion_records.jsonl").read_bytes()),
        }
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
        result["ok"] = bool(
            not free_errors and result["leak_ok"] and result["err_event_zero"]
            and all(c["verification"]["ok"] for c in all_records)
            and all(c["ok"] for c in all_records)
            and len(all_records) == len(routes) * trials * len(ARMS))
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
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors"):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "records": len(result.get("records") or []),
                      "leak_ok": result.get("leak_ok"),
                      "err_event_zero": result.get("err_event_zero"),
                      "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--routes", default=",".join(DEFAULT_ROUTES))
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--refs-root", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--timeout-ms", type=int, default=4000)
    ap.add_argument("--purpose", required=True)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") \
        if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    routes = [x for x in a.routes.split(",") if x]
    return run(a.out_dir.resolve(), layer=a.layer, routes=routes, trials=a.trials,
               warmup=a.warmup, refs_root=a.refs_root.resolve(), device=a.device,
               timeout_ms=a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
