#!/usr/bin/env python3
"""P1 route-level prototype: return only compact16 M=4 output for tasks with valid_rows<=4.

Baseline uses the existing M=8 descriptor and reads 32 KiB/task. Bucket arm
precompiles an M=4 full-expert descriptor per expert (same packed weights,
scratch addresses and task plan) and selects it for k<=4 tasks, reading 16 KiB
instead of 32 KiB; tasks with k>4 remain M=8/32 KiB. Both arms use the same
dispatch plan, input upload, per-task token completion checks, reorder/combine
and numerical verification.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_completion as MC
import rk1828_moe_dispatch as MD
import rk1828_moe_expert as ME
import rk1828_moe_layout as ML
import rk1828_moe_reference as MR
import rk1828_moe_sublayer as SL
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
WORKSPACE = HERE.parent
DEEP_ROOT = WORKSPACE / "results/2026-12-20-moe-deep"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
HIDDEN = 2048
M8 = 8
M4 = 4
ROUTES_DEFAULT = "R_T32_calibration,R_T128_seed2026121910"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(o, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def _health(out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()), "mean": float(a.mean())}


def _compile_m4_descriptor(scratch: dict, waddrs: dict):
    base = dict(scratch)
    base["Wg"] = int(waddrs["Wg"]); base["Wu"] = int(waddrs["Wu"]); base["Wd"] = int(waddrs["Wd"])
    events, _ = ME.plan_buffers_and_events("full", base, M=M4)
    img = ME.compile_plan(events)
    meta = MC.descriptor_meta_from_image(img)
    if meta["op_count"] != 1094:
        raise RuntimeError(f"M4 op_count {meta['op_count']}")
    return img, meta


def run_routed_request(raw, core_items, plan, X, alpha, ctx, out, token_source, *, use_bucket: bool,
                       timeout_ms=4000):
    t_start = time.monotonic()
    x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes(order="C"))
    for c in range(4):
        core_items[c]["upload_sig"] = None
    h2d_ms = 0.0; d2h_ms = 0.0; compute_wall_ms = 0.0; compute_card_us = 0.0
    reset_ms = 0.0; post_ms = 0.0; val_ms = 0.0
    h2d_bytes = 0; d2h_bytes = 0; zero_tail_bytes = 0; reuse_skips = 0
    task_outputs = {}; records = []
    zeros_row = np.zeros((1, HIDDEN), dtype=np.float16).tobytes(order="C")
    descriptor_m_hist = {"M4": 0, "M8": 0}
    for r in plan["rounds"]:
        active = [int(c) for c in r["active_cores"]]
        t_h0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            tokens = tuple(int(rec["token"]) for rec in task["rows"]); k = int(task["valid_rows"])
            st = core_items[core]; sig = (x_sha, tokens)
            if st["upload_sig"] == sig:
                reuse_skips += 1
            else:
                rows_bytes = np.ascontiguousarray(X[list(tokens)], dtype="<f2").tobytes(order="C")
                raw.dma_write(st["bufs"]["x_row"].ep_paddr, rows_bytes)
                h2d_bytes += len(rows_bytes)
                if st["tainted_rows"] > k:
                    n = int(st["tainted_rows"]) - k
                    raw.dma_write(st["bufs"]["x_row"].ep_paddr, zeros_row * n,
                                  offset=k * HIDDEN * 2)
                    zero_tail_bytes += n * HIDDEN * 2; h2d_bytes += n * HIDDEN * 2
                st["tainted_rows"] = k; st["upload_sig"] = sig
        h2d_ms += (time.monotonic() - t_h0) * 1000.0
        t_r0 = time.monotonic(); tokens_r = {}
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"]); k = int(task["valid_rows"])
            use_m4 = bool(use_bucket and k <= 4)
            db = core_items[core]["desc_bufs_m4"][e] if use_m4 else core_items[core]["desc_bufs"][e]
            meta = core_items[core]["descriptor_meta_m4"][e] if use_m4 else core_items[core]["descriptor_meta"][e]
            tok = token_source.next(); tokens_r[tid] = tok
            MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
        reset_ms += (time.monotonic() - t_r0) * 1000.0
        pairs = []
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"]); k = int(task["valid_rows"])
            use_m4 = bool(use_bucket and k <= 4)
            db = core_items[core]["desc_bufs_m4"][e] if use_m4 else core_items[core]["desc_bufs"][e]
            pairs.append((core, db))
        t_c0 = time.monotonic()
        jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
        compute_wall_ms += (time.monotonic() - t_c0) * 1000.0
        compute_card_us += float(jr_d.card_elapsed_us)
        t_p0 = time.monotonic(); err_hex = raw.read_err_event().hex()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"]); k = int(task["valid_rows"])
            use_m4 = bool(use_bucket and k <= 4)
            db = core_items[core]["desc_bufs_m4"][e] if use_m4 else core_items[core]["desc_bufs"][e]
            meta = core_items[core]["descriptor_meta_m4"][e] if use_m4 else core_items[core]["descriptor_meta"][e]
            hdr, blob = MC.read_descriptor_header_dma(raw, db)
            tok = tokens_r[tid]
            v = MC.validate_completion_header(hdr, expected_core=core, meta=meta, expected_token=tok)
            rec = {
                "kernel": "routed", "request_id": ctx["request_id"], "route": ctx.get("route"),
                "variant": ctx.get("variant"), "round": int(r["round"]), "job_id": int(jr_s.job_id),
                "core": core, "expert": e, "block_index": int(task["block_index"]), "task_id": tid,
                "valid_rows": k, "tokens": [int(x["token"]) for x in task["rows"]],
                "slots": [int(x["slot"]) for x in task["rows"]],
                "descriptor_M": M4 if use_m4 else M8,
                "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == tok),
                "freshness_mode": "token_reset", "submission_token": tok,
                "pre_submit_header": None, "post_submit_header": hdr,
                "completion_validation": v,
                "job": {"submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                        "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us)},
                "err_event_hex": err_hex,
            }
            records.append(rec)
            if not v["ok"] or err_hex != "00" * 32:
                _write_json(out / f"failure_{ctx['request_id']}.json",
                            {"context": ctx, "record": rec, "raw_header_hex": blob.hex()})
                raise RuntimeError(f"completion fail {ctx['request_id']} {tid} {v['reasons']} err={err_hex}")
        post_ms += (time.monotonic() - t_p0) * 1000.0
        t_d0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); k = int(task["valid_rows"])
            use_m4 = bool(use_bucket and k <= 4)
            out_m = M4 if use_m4 else M8
            want_rows = out_m
            raw_bytes = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr,
                                     want_rows * HIDDEN * 2)
            arr = ME.unpack_compact16(raw_bytes, want_rows, HIDDEN)
            d2h_bytes += len(raw_bytes); descriptor_m_hist[f"M{out_m}"] += 1
            task_outputs[tid] = np.ascontiguousarray(arr[:k])
        d2h_ms += (time.monotonic() - t_d0) * 1000.0
    t_re0 = time.monotonic(); assembled = MD.assemble_slot_outputs(plan, task_outputs)
    slot_F = assembled["slot_F"]; reorder_ms = (time.monotonic() - t_re0) * 1000.0
    t_cmb0 = time.monotonic(); Y = MD.combine_fp32(slot_F, alpha); combine_ms = (time.monotonic() - t_cmb0) * 1000.0
    t_v0 = time.monotonic()
    cv = MC.validate_submission_records(records, plan, request_id=ctx["request_id"], require_complete=True)
    val_ms = (time.monotonic() - t_v0) * 1000.0
    if not cv["ok"]:
        _write_json(out / f"failure_{ctx['request_id']}_records.json", {"context": ctx, "validation": cv})
        raise RuntimeError(f"record validation fail {ctx['request_id']}: {cv['failures'][:3]}")
    err_after = raw.read_err_event().hex()
    if err_after != "00" * 32:
        raise RuntimeError(f"err_event nonzero {ctx['request_id']}: {err_after}")
    t_end = time.monotonic()
    return {"duration_ms": round((t_end - t_start) * 1000.0, 4),
            "h2d_ms": round(h2d_ms, 4), "h2d_bytes": h2d_bytes,
            "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(compute_card_us, 3),
            "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
            "completion_validate_ms": round(val_ms, 4),
            "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes,
            "reorder_ms": round(reorder_ms, 4), "combine_ms": round(combine_ms, 4),
            "round_count": len(plan["rounds"]), "task_count": len(plan["tasks"]),
            "task_submission_count": len(records),
            "descriptor_m_histogram": descriptor_m_hist,
            "h2d_zero_tail_bytes": zero_tail_bytes, "h2d_reuse_skips": reuse_skips,
            "completion_validation": cv, "err_event_hex": err_after,
            "slot_F": slot_F, "Y_routed": Y, "records": records}


def run(args):
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    b2 = Path(args.b2_root).resolve()
    prep = json.loads((b2 / "prepare_manifest.json").read_text())
    stage = json.loads((b2 / "stage_e_prepare_manifest.json").read_text())
    budget = json.loads((b2 / "budget/frozen_budget.json").read_text())
    routes = args.routes.split(",") if args.routes else ROUTES_DEFAULT.split(",")
    result = {"schema": "rk1828-moe-output-bucket-v1", "routes": routes,
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "warmup": int(args.warmup), "pairs": int(args.pairs), "ok": False}
    raw = None; allocs = {}; used0 = None; hb = ha = None; completion_fh = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="output_bucket")
        raw.open(); ping0 = raw.ping(); used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before bucket run")
        t0 = time.monotonic()
        core_items, allocs, setup = MB.setup_resident_session(raw, b2, stage, do_weight_readback=False,
                                                              shared_weights=None)
        setup["setup_m8_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        # compile/add M4 descriptors per expert using same scratch/weights
        t_m4 = time.monotonic(); m4_count = 0; m4_audit_bad = []; m4_sha = {}
        for c in range(4):
            d4 = {}; m4_meta = {}; m4_shas = {}
            for e in range(64 * c, 64 * (c + 1)):
                img, meta = _compile_m4_descriptor(core_items[c]["scratch"], core_items[c]["weights"][e]["addrs"])
                dsize = ((len(img) + 255) // 256) * 256
                db = raw.alloc_dram(dsize, bank_id=c, align=256, zero=True, track=False)
                if db.bank_id != c:
                    raise RuntimeError("M4 descriptor bank mismatch")
                audit = ML._branch_audit(img, int(db.local_addr))
                if not audit["ok"]:
                    m4_audit_bad.append({"core": c, "expert": e, "audit": audit})
                    raise RuntimeError(f"M4 branch audit fail core{c} e{e}: {audit}")
                raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                allocs[c].append(db)
                d4[e] = db; m4_meta[e] = meta; m4_shas[e] = _sha(img); m4_count += 1
            core_items[c]["desc_bufs_m4"] = d4
            core_items[c]["descriptor_meta_m4"] = m4_meta
            core_items[c]["descriptors_m4"] = m4_shas
            m4_sha[str(c)] = m4_shas
        setup["m4_descriptors"] = {"count": m4_count,
                                   "compile_upload_ms": round((time.monotonic() - t_m4) * 1000.0, 3),
                                   "branch_audit_ok": len(m4_audit_bad) == 0,
                                   "sample_sha256": {str(c): core_items[c]["descriptors_m4"][64 * c] for c in range(4)}}
        result["setup"] = setup
        result["setup_outer_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        result["m8_descriptor_sample"] = {str(c): core_items[c]["descriptors"][64 * c] for c in range(4)}
        # pre-load route data
        completion_fh = open(out / "completion_records.jsonl", "w", encoding="utf-8")
        tokens = MC.SubmissionTokenSource()
        routes_out = {}
        for rn in routes:
            rd = b2 / "routes" / rn
            X = np.load(rd / "X.npy"); ids = np.load(rd / "ids.npy"); alpha = np.load(rd / "alpha.npy")
            ref_slot = np.load(rd / "reference/slot_F.npy")
            ref_fused = np.load(rd / "reference/fused_fp32.npy")
            plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
            valid_hist = {}
            for t in plan["tasks"].values():
                k = str(int(t["valid_rows"])); valid_hist[k] = valid_hist.get(k, 0) + 1
            # warmup requests (not recorded as formal pairs) + formal alternating pairs
            for w in range(int(args.warmup)):
                order = ("baseline", "bucket") if w % 2 == 0 else ("bucket", "baseline")
                for var in order:
                    ctx = {"session_id": "bucket", "request_id": f"w{w}_{rn}_{var}",
                           "route": rn, "variant": var}
                    use_bucket = var == "bucket"
                    rr = run_routed_request(raw, core_items, plan, X, alpha, ctx, out, tokens,
                                            use_bucket=use_bucket, timeout_ms=args.timeout_ms)
                    u = MD.verify_unfused_outputs(rr["slot_F"], ref_slot, atol=0.01, rtol=0.002)
                    f = MD.verify_fusion_with_ref_slots(rr["Y_routed"], rr["slot_F"], alpha, ref_fused, ref_slot,
                                                        fp32_vs_fp64_atol=1e-5, fp32_vs_fp64_rtol=1e-5,
                                                        expert_F_atol=0.01, expert_F_rtol=0.002)
                    if not u["ok"] or not f["ok"]:
                        raise RuntimeError(f"warmup verify fail {rn} {var}: {u} {f}")
                    for rec in rr["records"]:
                        row = dict(rec); row["session_id"] = "bucket"; row["variant"] = var
                        MB._append_jsonl(completion_fh, row)
            pairs = []
            for p in range(int(args.pairs)):
                order = ("baseline", "bucket") if p % 2 == 0 else ("bucket", "baseline")
                pair = {"pair": p, "order": list(order)}
                for var in order:
                    ctx = {"session_id": "bucket", "request_id": f"p{p:02d}_{rn}_{var}",
                           "route": rn, "variant": var}
                    rr = run_routed_request(raw, core_items, plan, X, alpha, ctx, out, tokens,
                                            use_bucket=(var == "bucket"), timeout_ms=args.timeout_ms)
                    u = MD.verify_unfused_outputs(rr["slot_F"], ref_slot, atol=0.01, rtol=0.002)
                    f = MD.verify_fusion_with_ref_slots(rr["Y_routed"], rr["slot_F"], alpha, ref_fused, ref_slot,
                                                        fp32_vs_fp64_atol=1e-5, fp32_vs_fp64_rtol=1e-5,
                                                        expert_F_atol=0.01, expert_F_rtol=0.002)
                    if not u["ok"] or not f["ok"]:
                        raise RuntimeError(f"verify fail {rn} {var}: {u} {f}")
                    for rec in rr["records"]:
                        row = dict(rec); row["session_id"] = "bucket"; row["variant"] = var
                        MB._append_jsonl(completion_fh, row)
                    rec = {k: rr[k] for k in ("duration_ms", "h2d_ms", "h2d_bytes", "compute_wall_ms",
                                               "compute_card_us_sum", "completion_reset_ms", "completion_postcheck_ms",
                                               "completion_validate_ms", "d2h_ms", "d2h_bytes", "reorder_ms",
                                               "combine_ms", "round_count", "task_count", "task_submission_count",
                                               "descriptor_m_histogram", "h2d_zero_tail_bytes", "h2d_reuse_skips")}
                    rec["Y_sha256"] = _sha(np.ascontiguousarray(rr["Y_routed"], dtype="<f4").tobytes())
                    rec["verification_unfused_max_ratio"] = u["max_tolerance_ratio"]
                    rec["verification_fusion_max_ratio"] = f["max_tolerance_ratio"]
                    rec["completion_all_ok"] = bool(rr["completion_validation"]["ok"])
                    pair[var] = rec
                pair["diff_baseline_minus_bucket_ms"] = round(
                    pair["baseline"]["duration_ms"] - pair["bucket"]["duration_ms"], 4)
                pair["Y_hash_identical"] = pair["baseline"]["Y_sha256"] == pair["bucket"]["Y_sha256"]
                pairs.append(pair)
                if (p + 1) == int(args.pairs):
                    print(f"bucket {rn} pairs={args.pairs} done", flush=True)
            summ = {}
            for var in ("baseline", "bucket"):
                ss = [p[var] for p in pairs]
                summ[var] = {k: _stats([s[k] for s in ss]) for k in
                             ("duration_ms", "h2d_ms", "compute_wall_ms", "compute_card_us_sum",
                              "completion_reset_ms", "completion_postcheck_ms", "d2h_ms", "reorder_ms",
                              "combine_ms")}
                summ[var]["d2h_bytes"] = sorted({s["d2h_bytes"] for s in ss})
                summ[var]["h2d_bytes"] = sorted({s["h2d_bytes"] for s in ss})
                summ[var]["descriptor_m_histogram"] = [s["descriptor_m_histogram"] for s in ss][0]
                summ[var]["unique_Y_hashes"] = sorted({s["Y_sha256"] for s in ss})
                summ[var]["all_checks_ok"] = all(s["completion_all_ok"] for s in ss)
            diffs = [p["diff_baseline_minus_bucket_ms"] for p in pairs]
            summ["paired_diff_baseline_minus_bucket_ms"] = _stats(diffs)
            summ["bucket_faster_pairs"] = int(sum(1 for d in diffs if d > 0))
            summ["Y_hash_identical_pairs"] = int(sum(1 for p in pairs if p["Y_hash_identical"]))
            routes_out[rn] = {"T": int(X.shape[0]), "route": rn, "round_count": len(plan["rounds"]),
                              "task_count": len(plan["tasks"]), "valid_rows_histogram": valid_hist,
                              "summary": summ, "pairs": pairs}
        completion_fh.close(); completion_fh = None
        result["routes_out"] = routes_out
        result["completion_records"] = {"path": "completion_records.jsonl",
                                        "bytes": (out / "completion_records.jsonl").stat().st_size,
                                        "sha256": SL._sha_file(out / "completion_records.jsonl"),
                                        "line_count": sum(1 for _ in open(out / "completion_records.jsonl", "rb"))}
        free = MB.free_resident_session(raw, allocs, used0); result.update(free)
        if not result.get("leak_ok") or result.get("err_event_hex_after") != "00" * 32:
            raise RuntimeError(f"cleanup/leak/err: {result.get('leak_bytes_banks')} {result.get('err_event_hex_after')}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and allocs and used0 is not None:
            try: result.update(MB.free_resident_session(raw, allocs, used0))
            except Exception as exc2: result["cleanup_exception"] = str(exc2)
    finally:
        if completion_fh is not None:
            try: completion_fh.close()
            except Exception: pass
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"]["wall_monotonic_ms"]; post = result["health_after"]["wall_monotonic_ms"]
            result["health_timing"] = {"pre_ms": pre, "post_ms": post, "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "exception": (result.get("exception") or {}).get("message")}, indent=2)[:1500])
    return 0 if result.get("ok") else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run"); rp.add_argument("--root", type=Path, default=DEEP_ROOT)
    rp.add_argument("--b2-root", type=Path, default=B2_ROOT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--routes", default=ROUTES_DEFAULT)
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--pairs", type=int, default=20)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
