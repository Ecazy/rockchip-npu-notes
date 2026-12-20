#!/usr/bin/env python3
"""P1: effective valid-row output return study.

Measures host eDMA read latency by size, device-side compact16 row compaction
post-asm for valid_rows k=1..7 vs baseline full 8-row D2H, and natural M=4
physical descriptors (minimum supported M granularity from P0) as an
alternative without compaction compute.  Every device output is checked against
the independent expert0 sequential-FP32 reference.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_completion as MC
import rk1828_moe_expert as ME
import rk1828_moe_layout as ML
import rk1828_moe_reference as MR
import rk1828_moe_small_m as P0
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
WORKSPACE = HERE.parent
DEEP_ROOT = WORKSPACE / "results/2026-12-20-moe-deep"
E_ROOT = WORKSPACE / "results/2026-12-19-moe-stage-e"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
HIDDEN = 2048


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


def build_compact_asm(F_base: int, packed_base: int, k: int) -> str:
    """Copy first k compact16 rows of each 16-col panel to contiguous packed buffer."""
    if not (1 <= k <= 8):
        raise ValueError(f"k must be 1..8, got {k}")
    lines = ["    li t1, 16",
             "    vsetvli zero, t1, e16, m8, ta, ma",
             "    li t0, 128",
             f"    li t1, {F_base}",
             f"    li t2, {packed_base}",
             "compact_loop:"]
    for _ in range(k):
        lines += ["    vle16.v v8, (t1)", "    vse16.v v8, (t2)",
                  "    addi t1, t1, 32", "    addi t2, t2, 32"]
    if 8 - k > 0:
        lines.append(f"    addi t1, t1, {(8 - k) * 32}")
    lines += ["    addi t0, t0, -1", "    bnez t0, compact_loop"]
    return "\n".join(lines) + "\n"


def _alloc(raw, core, name, size, live, *, zero=False):
    b = raw.alloc_dram(int(size), bank_id=core, align=256, zero=zero, track=False)
    if b.bank_id != core:
        raise RuntimeError("bank mismatch")
    live.append(b)
    return b


def _free(raw, live):
    for b in reversed(list(live)):
        try: raw.free(b.ep_paddr)
        except Exception: pass
    live.clear()


def route_output_budget_stats():
    out = {}
    for name in ["R_T1_sample", "R_T8_sample", "R_T16_validation", "R_T32_calibration",
                 "R_T128_seed2026121910", "R_T8_alt", "R_T16_alt", "R_T32_alt", "R_T128_alt"]:
        rdir = B2_ROOT / "routes" / name
        if not rdir.exists():
            continue
        X = np.load(rdir / "X.npy"); ids = np.load(rdir / "ids.npy"); alpha = np.load(rdir / "alpha.npy")
        import rk1828_moe_dispatch as MD, rk1828_moe_baseline as MB
        plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
        vs = [int(t["valid_rows"]) for t in plan["tasks"].values()]
        T = int(X.shape[0])
        cur = len(vs) * 32768
        valid_bytes = sum(vs) * 4096
        bucket4 = sum(16384 if int(k) <= 4 else 32768 for k in vs)
        from collections import Counter
        out[name] = {
            "T": T, "tasks": len(vs), "rounds": len(plan["rounds"]),
            "valid_rows_histogram": {str(k): int(v) for k, v in sorted(Counter(vs).items())},
            "total_valid_rows": int(sum(vs)),
            "theoretical_valid_bytes": int(valid_bytes),
            "current_full8_d2h_bytes": int(cur),
            "bucket_M4_or_M8_d2h_bytes": int(bucket4),
            "bucket_reduction_fraction": round(1.0 - bucket4 / cur, 4),
            "current_bytes_per_valid_row": round(cur / max(1, sum(vs)), 1),
            "theoretical_bytes_per_valid_row": 4096,
        }
    return out


def run(args):
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((root / "p0_prepare.json").read_text())
    X = np.load(root / prep["input"]["path"])
    refF = np.load(root / prep["reference"]["files"]["F"]["path"]).astype(np.float32)
    atol = float(prep["budget"]["expert_F"]["atol"]); rtol = float(prep["budget"]["expert_F"]["rtol"])
    result = {"schema": "rk1828-moe-output-return-v1", "out_dir": str(out),
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
              "warmup": int(args.warmup), "samples": int(args.samples),
              "route_output_budget_stats": route_output_budget_stats()}
    raw = None; live = []; used0 = None; hb = ha = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="output_return")
        raw.open(); ping0 = raw.ping(); used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event")
        tokens = MC.SubmissionTokenSource()
        # host DMA read latency sweep (outside card execution)
        dbuf = _alloc(raw, 0, "dma_buf", 131072, live)
        raw.dma_write(dbuf.ep_paddr, bytes([0x5A]) * 131072)
        dma_cases = {}
        for sz in [32, 1024, 4096, 8192, 16384, 24576, 32768, 65536]:
            vals = []
            for i in range(int(args.dma_samples)):
                t0 = time.monotonic(); data = raw.dma_read(dbuf.ep_paddr, sz, offset=256); t1 = time.monotonic()
                if len(data) != sz:
                    raise RuntimeError("short dma read")
                vals.append((t1 - t0) * 1000.0)
            dma_cases[str(sz)] = _stats(vals)
        result["dma_read_latency_ms"] = dma_cases
        # weights
        wb = _alloc(raw, 0, "expert0_weights", 6 * 1024 * 1024, live)
        waddrs = {}
        for j, wn in enumerate(("Wg", "Wu", "Wd")):
            data = (E_ROOT / "experts/expert0/weights/packed" / f"{wn}.packed.bin").read_bytes()
            if _sha(data) != prep["packed_sha256"][wn]:
                raise RuntimeError("weight hash mismatch")
            raw.dma_write(wb.ep_paddr, data, offset=j * 2097152)
            waddrs[wn] = int(wb.local_addr) + j * 2097152

        def pad_rows(k, M):
            arr = np.zeros((M, HIDDEN), dtype=np.float16)
            arr[:k] = X[:k]
            return arr

        def run_case(name, M, k, mode):
            # mode: baseline_read_full (M=8 full 32KiB), compact_post (M=8 + postasm compact k),
            #       natural_M4 (M=4 no postasm 16KiB)
            local = []
            try:
                sizes = ME.required_buffer_sizes("full", M=M)
                base = {}; bufs = {}
                for nm, sz in sizes.items():
                    if nm in ("Wg", "Wu", "Wd"):
                        base[nm] = waddrs[nm]; continue
                    b = _alloc(raw, 0, f"{name}_{nm}", sz, local)
                    bufs[nm] = b; base[nm] = int(b.local_addr)
                packed_buf = None
                if mode == "compact_post":
                    packed_buf = _alloc(raw, 0, f"{name}_Fpacked", 8 * HIDDEN * 2, local)
                raw.dma_write(bufs["x_row"].ep_paddr, pad_rows(k, M).tobytes())
                events, outputs = ME.plan_buffers_and_events("full", base, M=M)
                post = None
                if mode == "compact_post":
                    post = build_compact_asm(base["F"], int(packed_buf.local_addr), k)
                t_c0 = time.monotonic()
                img = RD.compile_events_to_l1(events, prepend_init_prefix=True, append_final_poll=False,
                                              poll_limit=25_000_000, avoid_branch_512b_end=True,
                                              post_asm=post, enable_zvfh=(post is not None),
                                              tail_core_reg=("t2" if post is not None else "a2"))
                compile_ms = (time.monotonic() - t_c0) * 1000.0
                meta = MC.descriptor_meta_from_image(img)
                dsize = ((len(img) + 255) // 256) * 256
                db = _alloc(raw, 0, f"{name}_desc", dsize, local, zero=True)
                audit = ML._branch_audit(img, int(db.local_addr))
                if not audit["ok"]:
                    raise RuntimeError(f"branch audit fail {name}: {audit}")
                raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                out_buf_name = "F"
                out_bytes = (k * HIDDEN * 2) if mode == "compact_post" else (M * HIDDEN * 2)
                out_rows = k if mode == "compact_post" else M
                samples = []; rep_last = None; hash_last = None
                for i in range(int(args.warmup) + int(args.samples)):
                    tok = tokens.next()
                    t_r0 = time.monotonic()
                    MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
                    t_r1 = time.monotonic()
                    jr_s = raw.raw_submit_descriptors_multi([(0, db)], sync=False, timeout_ms=args.timeout_ms)
                    RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
                    t_s1 = time.monotonic()
                    jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
                    t_w1 = time.monotonic()
                    RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
                    hdr, blob = MC.read_descriptor_header_dma(raw, db)
                    v = MC.validate_completion_header(hdr, expected_core=0, meta=meta, expected_token=tok)
                    t_p1 = time.monotonic()
                    if not v["ok"]:
                        _write_json(out / f"failure_{name}.json", {"header": hdr, "reasons": v["reasons"], "raw": blob.hex()})
                        raise RuntimeError(f"completion fail {name}: {v['reasons']}")
                    # host readback of compact/logical output (timed)
                    ep = packed_buf.ep_paddr if mode == "compact_post" else bufs[out_buf_name].ep_paddr
                    t_d0 = time.monotonic()
                    rb = raw.dma_read(ep, out_bytes)
                    t_d1 = time.monotonic()
                    arr = ME.unpack_compact16(rb, out_rows, HIDDEN).astype(np.float32)
                    t_u1 = time.monotonic()
                    rep = MR.compare_tensors(arr[:k], refF[:k], atol, rtol)
                    t_v1 = time.monotonic()
                    if not rep["ok"]:
                        _write_json(out / f"failure_{name}_numeric.json", {"compare": rep, "k": k, "M": M, "mode": mode})
                        raise RuntimeError(f"numeric fail {name}: {rep}")
                    rep_last = rep; hash_last = _sha(np.ascontiguousarray(arr[:k], dtype="<f4").tobytes())
                    if i >= int(args.warmup):
                        samples.append({
                            "i": i,
                            "reset_ms": (t_r1 - t_r0) * 1000.0,
                            "submit_ms": (t_s1 - t_r1) * 1000.0,
                            "wait_ms": (t_w1 - t_s1) * 1000.0,
                            "job_wall_ms": (t_w1 - t_r1) * 1000.0,
                            "card_elapsed_us": float(jr_d.card_elapsed_us),
                            "postcheck_ms": (t_p1 - t_w1) * 1000.0,
                            "d2h_read_ms": (t_d1 - t_d0) * 1000.0,
                            "unpack_ms": (t_u1 - t_d1) * 1000.0,
                            "verify_ms": (t_v1 - t_u1) * 1000.0,
                            "output_sha256": hash_last,
                        })
                summ = {k2: _stats([s[k2] for s in samples])
                        for k2 in ("reset_ms", "submit_ms", "wait_ms", "job_wall_ms", "card_elapsed_us",
                                   "postcheck_ms", "d2h_read_ms", "unpack_ms", "verify_ms")}
                rec = {"name": name, "mode": mode, "M": M, "valid_rows": k,
                       "d2h_bytes": out_bytes, "d2h_rows_read": out_rows,
                       "descriptor": {"bytes": len(img), "op_count": meta["op_count"],
                                      "branch_audit": audit, "compile_ms": round(compile_ms, 3)},
                       "verification": {"ok": True, "max_abs_error": rep_last["max_abs_error"],
                                        "max_tolerance_ratio": rep_last["max_tolerance_ratio"],
                                        "exceeds_count": rep_last["exceeds_count"],
                                        "output_sha256_valid_rows": hash_last},
                       "summary": summ, "samples": samples}
                return rec
            finally:
                _free(raw, local)

        comp_cases = []; natural_cases = []
        # baseline full M=8 32KiB D2H for each valid row count; compacted version; natural M4.
        for k in range(1, 8):
            b = run_case(f"baseline_k{k}", 8, k, "baseline_full")
            c = run_case(f"compact_k{k}", 8, k, "compact_post")
            comp_cases.append({"k": k, "baseline": b, "compact": c})
            print(f"compact k={k} base_card={b['summary']['card_elapsed_us']['p50']:.2f} "
                  f"compact_card={c['summary']['card_elapsed_us']['p50']:.2f} "
                  f"base_d2h={b['summary']['d2h_read_ms']['p50']:.4f} "
                  f"compact_d2h={c['summary']['d2h_read_ms']['p50']:.4f}", flush=True)
        for k in (1, 2, 3, 4):
            n = run_case(f"natural_M4_k{k}", 4, k, "natural_M4")
            natural_cases.append(n)
            print(f"natural_M4 k={k} card={n['summary']['card_elapsed_us']['p50']:.2f} "
                  f"d2h={n['summary']['d2h_read_ms']['p50']:.4f}", flush=True)
        result["compaction_cases"] = comp_cases
        result["natural_M4_cases"] = natural_cases
        # computed comparisons
        b0 = comp_cases[0]["baseline"]
        base_card = float(np.median([x["baseline"]["summary"]["card_elapsed_us"]["p50"] for x in comp_cases]))
        result["summary"] = {
            "baseline_M8_card_elapsed_us_median_p50": base_card,
            "baseline_M8_d2h_bytes": 32768,
            "compaction": {
                str(x["k"]): {
                    "valid_bytes": x["compact"]["d2h_bytes"],
                    "compact_card_us_p50": x["compact"]["summary"]["card_elapsed_us"]["p50"],
                    "compact_card_delta_us": round(x["compact"]["summary"]["card_elapsed_us"]["p50"] - base_card, 2),
                    "compact_d2h_read_ms_p50": x["compact"]["summary"]["d2h_read_ms"]["p50"],
                    "baseline_d2h_read_ms_p50": x["baseline"]["summary"]["d2h_read_ms"]["p50"],
                    "d2h_saved_ms": round(x["baseline"]["summary"]["d2h_read_ms"]["p50"] - x["compact"]["summary"]["d2h_read_ms"]["p50"], 4),
                    "net_card_plus_d2h_delta_ms": round(((x["compact"]["summary"]["card_elapsed_us"]["p50"] - base_card) / 1000.0)
                                                        + (x["compact"]["summary"]["d2h_read_ms"]["p50"] - x["baseline"]["summary"]["d2h_read_ms"]["p50"]), 4),
                } for x in comp_cases},
            "natural_M4": {str(x["valid_rows"]): {
                "M": x["M"], "d2h_bytes": x["d2h_bytes"],
                "card_us_p50": x["summary"]["card_elapsed_us"]["p50"],
                "d2h_read_ms_p50": x["summary"]["d2h_read_ms"]["p50"],
                "max_abs_error": x["verification"]["max_abs_error"],
            } for x in natural_cases},
            "strided_host_read_est_ms_k1": round(128 * result["dma_read_latency_ms"]["32"]["p50"], 4),
            "strided_host_read_est_ms_k4": round(4 * 128 * result["dma_read_latency_ms"]["32"]["p50"], 4),
        }
        _free(raw, live)
        result["live_allocations_after_cases"] = len(live)
        result["err_event_hex"] = raw.read_err_event().hex()
        result["leak_ok"] = bool(len(live) == 0 and result["err_event_hex"] == "00" * 32)
        if not result["leak_ok"]:
            raise RuntimeError("pending live allocations or err_event")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
    finally:
        if raw is not None:
            _free(raw, live)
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
                      "exception": (result.get("exception") or {}).get("message")}, indent=2)[:1600])
    return 0 if result.get("ok") else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run"); rp.add_argument("--root", type=Path, default=DEEP_ROOT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--samples", type=int, default=15)
    rp.add_argument("--dma-samples", type=int, default=30)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
