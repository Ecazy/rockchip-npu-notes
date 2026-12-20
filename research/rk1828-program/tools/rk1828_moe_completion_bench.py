#!/usr/bin/env python3
"""Paired token-reset vs precheck completion benchmark on the complete MoE sublayer.

Same resident session, same inputs/router/variant, alternating mode order per pair.
Measures total host monotonic request latency and per-task completion overhead while
verifying numerical/router checks and byte-identical Y hashes for both modes.
"""
from __future__ import annotations
import argparse, json, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_completion as MC
import rk1828_moe_sublayer as SL
import rk1828_raw_device as RD

DEVICE_DEFAULT = SL.DEVICE_DEFAULT
EXPECTED_ORACLE = SL.EXPECTED_ORACLE
ROOT_DEFAULT = SL.S_ROOT_DEFAULT
MODE_ROUTES = SL.CONDITION_ROUTES
VARIANT = "mixed_cpu_shared"


def _write_json(path: Path, obj) -> None:
    SL._write_json(path, obj)


def run(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    session_id = str(args.session_id)
    prep_manifest = json.loads((root / "prepare_manifest.json").read_text())
    stage_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    sw = SL.load_shared_weights(root)
    routes = args.routes.split(",") if args.routes else list(MODE_ROUTES)
    result = {
        "schema": "rk1828-moe-completion-bench-v1",
        "session_id": session_id, "warmup": int(args.warmup), "pairs": int(args.pairs),
        "variant": VARIANT, "routes": routes, "out_dir": str(out),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
        "timer_contract": ("one host monotonic total_ms per request from before online Router to after "
                           "final routed + sigmoid(gate)*shared add; verification, paired-diff bookkeeping "
                           "and JSONL archive writes are outside total_ms; per-submission completion "
                           "reset/pre/post checks are inside total_ms; paired order alternates by parity."),
    }
    raw = None; allocs = {}; safe_state = {"safe_to_free": True}
    completion_fh = None; samples_fh = None; used0 = None
    try:
        hb = MB._health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        hash_check = MB.verify_all_weights_hashes(root, stage_manifest)
        result["routed_weights_hash_check"] = hash_check
        if not hash_check["ok"]:
            raise RuntimeError(f"routed weight hash check failed: {hash_check['mismatch_count']}")
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out,
                              phase_prefix=f"completion_bench_{session_id}")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        t_setup0 = time.monotonic()
        core_items, allocs, setup_report = SL._setup_baseline2_session(raw, root, stage_manifest, sw)
        result["setup"] = setup_report
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        W32, wmeta = MB._load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]}
        completion_path = out / "completion_records.jsonl"
        samples_path = out / "bench_samples.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        samples_fh = open(samples_path, "w", encoding="utf-8")
        token_source = MC.SubmissionTokenSource()
        conditions_out = {}
        for route_name in routes:
            rd = SL._load_sublayer_route(root, route_name)
            cond_rec = {"route": route_name, "T": int(rd["X"].shape[0]), "warmup_samples": [],
                        "formal": {"token": [], "precheck": []}, "pairs": []}
            for w in range(int(args.warmup)):
                order = ("token", "precheck") if w % 2 == 0 else ("precheck", "token")
                for mode in order:
                    req_id = f"{session_id}_{route_name}_warm{w}_{mode}"
                    ctx = {"session_id": session_id, "request_id": req_id, "route": route_name,
                           "group": "warmup", "variant": VARIANT}
                    rec = SL.execute_sublayer_request(
                        raw, core_items, sw, W32, rd, VARIANT, budget, ctx, out,
                        timeout_ms=args.timeout_ms, session_state=safe_state,
                        fast_precheck_io="dma", fast_post_io="dma",
                        completion_mode=mode, token_source=token_source, save_arrays_dir=None)
                    nrec = SL._record_to_jsonl(completion_fh, ctx, rec)
                    warm = {k: rec[k] for k in ("request_id", "variant", "T", "total_ms",
                                                 "timing_breakdown_ms", "effective_tokens_per_s",
                                                 "completion", "traffic", "Y_sha256",
                                                 "verification", "router_alignment")}
                    warm["completion_mode"] = mode
                    warm["completion_records_written"] = nrec
                    cond_rec["warmup_samples"].append(warm)
                    MB._append_jsonl(samples_fh, {"kind": "warmup", "session_id": session_id,
                                                  "condition": route_name,
                                                  "completion_mode": mode, **warm})
            for p in range(int(args.pairs)):
                order = ("token", "precheck") if p % 2 == 0 else ("precheck", "token")
                pair = {"pair": p, "order": list(order)}
                for mode in order:
                    req_id = f"{session_id}_{route_name}_p{p:02d}_{mode}"
                    ctx = {"session_id": session_id, "request_id": req_id, "route": route_name,
                           "group": f"pair_{p:02d}", "variant": VARIANT}
                    rec = SL.execute_sublayer_request(
                        raw, core_items, sw, W32, rd, VARIANT, budget, ctx, out,
                        timeout_ms=args.timeout_ms, session_state=safe_state,
                        fast_precheck_io="dma", fast_post_io="dma",
                        completion_mode=mode, token_source=token_source, save_arrays_dir=None)
                    nrec = SL._record_to_jsonl(completion_fh, ctx, rec)
                    sample = {
                        "request_id": req_id, "completion_mode": mode, "variant": VARIANT,
                        "T": rec["T"], "pair": p, "order_position": order.index(mode),
                        "total_ms": rec["total_ms"],
                        "timing_breakdown_ms": rec["timing_breakdown_ms"],
                        "router_alignment": rec["router_alignment"],
                        "verification": rec["verification"],
                        "completion": rec["completion"],
                        "traffic": rec["traffic"],
                        "effective_tokens_per_s": rec["effective_tokens_per_s"],
                        "Y_sha256": rec["Y_sha256"],
                        "completion_records_written": nrec,
                    }
                    cond_rec["formal"][mode].append(sample)
                    pair[mode] = sample["total_ms"]
                    pair[f"{mode}_Y_sha256"] = sample["Y_sha256"]
                    pair[f"{mode}_completion"] = sample["completion"]
                    MB._append_jsonl(samples_fh, {"kind": "formal", "session_id": session_id,
                                                  "condition": route_name, **sample})
                pair["diff_precheck_minus_token_ms"] = round(pair["precheck"] - pair["token"], 4)
                pair["Y_hash_identical"] = pair["token_Y_sha256"] == pair["precheck_Y_sha256"]
                cond_rec["pairs"].append(pair)
                if (p + 1) == int(args.pairs):
                    print(f"completion_bench {session_id} {route_name} T={cond_rec['T']} "
                          f"pairs={args.pairs} done", file=sys.stderr, flush=True)
            summ = {"T": cond_rec["T"], "route": route_name}
            for mode in ("token", "precheck"):
                ss = cond_rec["formal"][mode]
                summ[mode] = {
                    "n": len(ss),
                    "total_ms": SL._sublayer_stats([x["total_ms"] for x in ss]),
                    "routed_device_ms": SL._sublayer_stats([x["timing_breakdown_ms"]["routed_device"] for x in ss]),
                    "router_cpu_ms": SL._sublayer_stats([x["timing_breakdown_ms"]["router_cpu"] for x in ss]),
                    "shared_branch_ms": SL._sublayer_stats([x["timing_breakdown_ms"]["shared_branch"] for x in ss]),
                    "effective_tokens_per_s": SL._sublayer_stats([x["effective_tokens_per_s"] for x in ss]),
                    "completion_reset_ms_per_task": SL._sublayer_stats([x["completion"]["reset_ms_per_task"] for x in ss]),
                    "completion_postcheck_ms_per_task": SL._sublayer_stats([x["completion"]["postcheck_ms_per_task"] for x in ss]),
                    "completion_total_submissions": sorted({x["completion"]["total_submissions"] for x in ss}),
                    "all_checks_ok": all(x["verification"]["ok"] and x["router_alignment"]["router_ok"] for x in ss),
                    "unique_Y_hashes": sorted({x["Y_sha256"] for x in ss}),
                }
            diffs = [x["diff_precheck_minus_token_ms"] for x in cond_rec["pairs"]]
            summ["paired_diff_precheck_minus_token_ms"] = SL._sublayer_stats(diffs)
            summ["token_faster_pairs"] = int(sum(1 for d in diffs if d > 0))
            summ["all_pair_Y_hashes_identical"] = all(x["Y_hash_identical"] for x in cond_rec["pairs"])
            summ["all_checks_ok"] = bool(summ["token"]["all_checks_ok"] and
                                         summ["precheck"]["all_checks_ok"] and
                                         summ["all_pair_Y_hashes_identical"])
            cond_rec["summary"] = summ
            conditions_out[route_name] = cond_rec
        result["conditions"] = conditions_out
        completion_fh.close(); completion_fh = None
        samples_fh.close(); samples_fh = None
        result["completion_records"] = {
            "path": completion_path.name, "bytes": completion_path.stat().st_size,
            "sha256": SL._sha_file(completion_path),
            "line_count": sum(1 for _ in open(completion_path, "rb")),
        }
        result["bench_samples_jsonl"] = {
            "path": samples_path.name, "bytes": samples_path.stat().st_size,
            "sha256": SL._sha_file(samples_path),
            "line_count": sum(1 for _ in open(samples_path, "rb")),
        }
        result["summary"] = {name: rec["summary"] for name, rec in conditions_out.items()}
        result["all_formal_checks_ok"] = all(
            rec["summary"]["all_checks_ok"] for rec in conditions_out.values())
        if not result["all_formal_checks_ok"]:
            raise RuntimeError("some formal benchmark sample failed checks or Y hash mismatch")
        free_report = MB.free_resident_session(raw, allocs, used0)
        result.update(free_report)
        if not result["leak_ok"] or result["err_event_hex_after"] != "00" * 32:
            raise RuntimeError(f"cleanup/leak failure: {result['leak_bytes_banks']} {result['err_event_hex_after']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and safe_state.get("safe_to_free", False) and used0 is not None:
            try:
                result.update(MB.free_resident_session(raw, allocs, used0))
            except Exception as exc2:
                result["cleanup_exception"] = str(exc2)
    finally:
        for fh in (completion_fh, samples_fh):
            if fh is not None:
                try: fh.close()
                except Exception: pass
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = MB._health(args.device, out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["health_degradation"] = True
                if not result.get("failure_class"):
                    result["failure_class"] = "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "session_id": session_id,
                      "ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "all_formal_checks_ok": result.get("all_formal_checks_ok")},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--session-id", required=True)
    rp.add_argument("--warmup", type=int, default=5)
    rp.add_argument("--pairs", type=int, default=30)
    rp.add_argument("--routes", default="")
    rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    args = ap.parse_args(argv)
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={args.purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
