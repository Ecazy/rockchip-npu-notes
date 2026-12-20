#!/usr/bin/env python3
"""P0: native small-M expert execution study (M=1..32).

Builds the same full expert descriptor for different physical row counts M,
verifies outputs against independent sequential-FP32 references, measures card
job / host submit+wait scaling, and decomposes G and down stages at selected M.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_completion as MC
import rk1828_moe_expert as ME
import rk1828_moe_full as MF
import rk1828_moe_reference as MR
import rk1828_moe_layout as ML  # branch audit helper reuse
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
WORKSPACE = HERE.parent
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
A_ROOT = WORKSPACE / "results/2026-12-19-moe-ep-A"
E_ROOT = WORKSPACE / "results/2026-12-19-moe-stage-e"
DEEP_ROOT = WORKSPACE / "results/2026-12-20-moe-deep"
M_LIST_DEFAULT = "1,2,3,4,5,6,7,8,16,32"
STAGE_M_DEFAULT = "1,8,32"
HIDDEN = 2048
INTERMEDIATE = 512


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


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


def prepare(root: Path, ms: list[int]) -> dict:
    root = root.resolve()
    (root / "refs").mkdir(parents=True, exist_ok=True)
    Xall = np.load(B2_ROOT / "routes/R_T32_calibration/X.npy")  # [32,2048] fp16 frozen input
    if Xall.shape != (32, HIDDEN) or Xall.dtype != np.float16:
        raise RuntimeError(f"unexpected calibration X {Xall.shape} {Xall.dtype}")
    wg, wu, wd = MF._load_expert_weight_fp16(E_ROOT, 0)
    wg32, wu32, wd32 = wg.astype(np.float32), wu.astype(np.float32), wd.astype(np.float32)
    t0 = time.monotonic()
    out = MR.routed_expert_forward(Xall.astype(np.float32), wg32, wu32, wd32)
    ref_ms = (time.monotonic() - t0) * 1000.0
    ref_files = {}
    for key in ("G", "U", "Z", "F"):
        arr = np.ascontiguousarray(out[key].astype(np.float32))
        p = root / "refs" / f"reference_{key}_T32.npy"
        np.save(p, arr)
        ref_files[key] = {"path": str(p.relative_to(root)), "shape": list(arr.shape),
                          "sha256": _sha_file(p), "finite": bool(np.isfinite(arr).all())}
    xp = root / "refs/input_X_T32.npy"; np.save(xp, Xall)
    a_budget = json.loads((A_ROOT / "budget/frozen_budget.json").read_text())
    e_budget = json.loads((B2_ROOT / "stage_e_prepare_manifest.json").read_text())
    stage_e_manifest = json.loads((B2_ROOT / "stage_e_prepare_manifest.json").read_text())
    e0_manifest = stage_e_manifest["experts"]["0"]
    # verify packed weight hashes before freeze
    packed_shas = {}
    for wn in ("Wg", "Wu", "Wd"):
        p = E_ROOT / "experts/expert0/weights/packed" / f"{wn}.packed.bin"
        if not p.exists():
            p = root / "experts/expert0/weights/packed" / f"{wn}.packed.bin"
        h = _sha_file(p)
        want = e0_manifest["weights"][wn]["sha256"]
        if h != want:
            raise RuntimeError(f"expert0 packed {wn} hash mismatch {h} != {want}")
        packed_shas[wn] = h
    meta = {
        "schema": "rk1828-moe-small-m-prepare-v1",
        "frozen_before_device_run": True,
        "experts": 0,
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION,
        "input": {"path": str(xp.relative_to(root)), "sha256": _sha_file(xp),
                  "shape": [32, HIDDEN], "dtype": "float16",
                  "source": "frozen B2 R_T32_calibration X rows 0..31"},
        "reference": {"kind": "converted-FP16 expert0 weights promoted FP32; independent sequential FP32 matmul",
                      "files": ref_files, "elapsed_ms": round(ref_ms, 3)},
        "budget": {
            "expert_F": a_budget["stages"]["F"],
            "G": a_budget["stages"]["G"],
            "note": "frozen Stage-A budgets applied to all M; no device tuning; F budget same as Stage-E/B2 expert_F",
        },
        "packed_sha256": packed_shas,
        "m_list": ms,
        "stage_m_list": [1, 8, 32],
        "plans": {"full": "full expert FFN: load + G(SiLU)+U(A*B)+down",
                  "G": "load + gate GEMM only (Wg, 2MiB packed)",
                  "down": "load Z + down GEMM only (Wd, 2MiB packed)"},
        "logical_model": {
            "full_weight_bytes": 6 * 1024 * 1024,
            "stage_weight_bytes": 2 * 1024 * 1024,
            "full_flops_per_row": 3 * 2 * HIDDEN * INTERMEDIATE,
            "stage_flops_per_row": 2 * HIDDEN * INTERMEDIATE,
        },
    }
    _write_json(root / "p0_prepare.json", meta)
    return meta


def _alloc(raw, core, name, size, *, zero=True, live=None):
    b = raw.alloc_dram(int(size), bank_id=core, align=256, zero=zero, track=False)
    if b.bank_id != core:
        raise RuntimeError("bank mismatch")
    if live is not None:
        live.append(b)
    return b


def _free_list(raw, live):
    for b in reversed(list(live)):
        try:
            raw.free(b.ep_paddr)
        except Exception:
            pass
    live.clear()


def run(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((root / "p0_prepare.json").read_text())
    Xall = np.load(root / prep["input"]["path"])
    refs = {k: np.load(root / prep["reference"]["files"][k]["path"]) for k in ("G", "U", "Z", "F")}
    budgets = prep["budget"]
    F_atol = float(budgets["expert_F"]["atol"]); F_rtol = float(budgets["expert_F"]["rtol"])
    G_atol = float(budgets["G"]["atol"]); G_rtol = float(budgets["G"]["rtol"])
    ms = [int(x) for x in args.m_list.split(",")]
    stage_ms = [int(x) for x in args.stage_m_list.split(",") if x.strip()]
    result = {"schema": "rk1828-moe-small-m-run-v1", "m_list": ms, "stage_m_list": stage_ms,
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
              "warmup": int(args.warmup), "samples": int(args.samples)}
    raw = None; live = []; hb = ha = None; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="small_m")
        raw.open(); ping0 = raw.ping(); result["ping_before"] = ping0
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before small-M")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        # Load real expert 0 packed weights once on core 0.
        wb = _alloc(raw, 0, "expert0_weights", 6 * 1024 * 1024, zero=False, live=live)
        waddrs = {}
        for j, wn in enumerate(("Wg", "Wu", "Wd")):
            data = (E_ROOT / "experts/expert0/weights/packed" / f"{wn}.packed.bin").read_bytes()
            if _sha(data) != prep["packed_sha256"][wn]:
                raise RuntimeError(f"packed weight changed {wn}")
            raw.dma_write(wb.ep_paddr, data, offset=j * 2097152)
            waddrs[wn] = int(wb.local_addr) + j * 2097152
        result["weights"] = {"local": hex(int(wb.local_addr)), "ep": hex(int(wb.ep_paddr)),
                             "packed_sha256": prep["packed_sha256"]}
        tokens = MC.SubmissionTokenSource()

        def run_case(plan: str, M: int, tag: str) -> dict:
            # allocate per-case buffers, using full required names
            req_sizes = ME.required_buffer_sizes(plan, M=M)
            local_live = []
            base = {}
            bufs = {}
            try:
                for name, size in req_sizes.items():
                    if name in ("Wg", "Wu", "Wd"):
                        base[name] = waddrs[name]
                        continue
                    b = _alloc(raw, 0, f"{tag}_{name}", size, zero=False, live=local_live)
                    bufs[name] = b; base[name] = int(b.local_addr)
                # upload input row-major fp16
                if plan == "down":
                    zfin = np.ascontiguousarray(refs["Z"][:M].astype(np.float16))
                    raw.dma_write(bufs["z_row"].ep_paddr, zfin.tobytes())
                else:
                    xfin = np.ascontiguousarray(Xall[:M])
                    raw.dma_write(bufs["x_row"].ep_paddr, xfin.tobytes())
                events, outputs = ME.plan_buffers_and_events(plan, base, M=M)
                t_c0 = time.monotonic()
                img = ME.compile_plan(events)
                compile_ms = (time.monotonic() - t_c0) * 1000.0
                meta = MC.descriptor_meta_from_image(img)
                dsize = ((len(img) + 255) // 256) * 256
                db = _alloc(raw, 0, f"{tag}_desc", dsize, zero=True, live=local_live)
                audit = ML._branch_audit(img, int(db.local_addr))
                if not audit["ok"]:
                    raise RuntimeError(f"vulnerable branch {plan} M={M}: {audit}")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                out_name = "F" if plan in ("full", "down") else "G"
                out_rows, out_cols = outputs[out_name]
                out_bytes = out_rows * out_cols * 2
                ref = refs[out_name][:M].astype(np.float32)
                atol, rtol = (G_atol, G_rtol) if out_name == "G" else (F_atol, F_rtol)
                samples = []
                eval_rep = None; eval_hash = None
                for i in range(int(args.warmup) + int(args.samples)):
                    tok = tokens.next()
                    t_r0 = time.monotonic()
                    MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok,
                                                       dcache_maint=False)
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
                        _write_json(out / f"failure_{tag}.json",
                                    {"plan": plan, "M": M, "task_records": [{"header": hdr, "reasons": v["reasons"]}],
                                     "raw_header_hex": blob.hex()})
                        raise RuntimeError(f"completion fail {tag}: {v['reasons']}")
                    raw_bytes = raw.dma_read(bufs[out_name].ep_paddr, out_bytes)
                    arr = ME.unpack_compact16(raw_bytes, out_rows, out_cols).astype(np.float32)
                    rep = MR.compare_tensors(arr, ref, atol, rtol)
                    t_v1 = time.monotonic()
                    if not rep["ok"]:
                        _write_json(out / f"failure_{tag}_numeric.json",
                                    {"plan": plan, "M": M, "compare": rep})
                        raise RuntimeError(f"numeric fail {tag}: {rep}")
                    eval_rep = rep; eval_hash = _sha(np.ascontiguousarray(arr, dtype="<f4").tobytes())
                    if i >= int(args.warmup):
                        samples.append({
                            "i": i,
                            "reset_ms": (t_r1 - t_r0) * 1000.0,
                            "submit_ms": (t_s1 - t_r1) * 1000.0,
                            "wait_ms": (t_w1 - t_s1) * 1000.0,
                            "job_wall_ms": (t_w1 - t_r1) * 1000.0,
                            "card_elapsed_us": float(jr_d.card_elapsed_us),
                            "postcheck_ms": (t_p1 - t_w1) * 1000.0,
                            "d2h_verify_ms": (t_v1 - t_p1) * 1000.0,
                            "verify_ok": True,
                            "output_sha256": eval_hash,
                            "job_id": int(jr_s.job_id),
                        })
                summ = {}
                for k in ("reset_ms", "submit_ms", "wait_ms", "job_wall_ms", "card_elapsed_us",
                          "postcheck_ms", "d2h_verify_ms"):
                    summ[k] = _stats([s[k] for s in samples if k in s])
                rec = {
                    "name": tag, "plan": plan, "M": int(M),
                    "descriptor": {"bytes": len(img), "op_count": meta["op_count"],
                                   "expected_polls": meta["expected_polls"],
                                   "image_sha256": meta["image_sha256"],
                                   "compile_ms": round(compile_ms, 3),
                                   "branch_audit": audit,
                                   "descriptor_local": hex(int(db.local_addr))},
                    "output": {"name": out_name, "shape": [out_rows, out_cols],
                               "bytes": out_bytes, "sha256_eval": eval_hash},
                    "verification": {"ok": bool(eval_rep["ok"]),
                                     "atol": atol, "rtol": rtol,
                                     "max_abs_error": eval_rep["max_abs_error"],
                                     "max_tolerance_ratio": eval_rep["max_tolerance_ratio"],
                                     "exceeds_count": eval_rep["exceeds_count"],
                                     "finite": eval_rep["finite"],
                                     "all_samples_verified": True},
                    "summary": summ, "samples": samples,
                    "logical": {
                        "flops": (3 if plan == "full" else 1) * 2 * M * HIDDEN * INTERMEDIATE,
                        "weight_bytes": 6 * 1024 * 1024 if plan == "full" else 2 * 1024 * 1024,
                        "valid_rows": M, "padding_rows": 0,
                    },
                }
                return rec
            finally:
                _free_list(raw, local_live)

        cases = []
        result["cases"] = cases
        # full plan across all M
        for M in ms:
            rec = run_case("full", M, f"full_M{M}")
            cases.append(rec)
            print(f"full M={M} card_p50={rec['summary']['card_elapsed_us']['p50']:.2f}us "
                  f"job_p50={rec['summary']['job_wall_ms']['p50']:.3f}ms "
                  f"max_abs={rec['verification']['max_abs_error']:.6g}", flush=True)
        # G and down stage decomposition at selected M (helps separate weight-read vs compute)
        for M in stage_ms:
            for plan in ("G", "down"):
                rec = run_case(plan, M, f"{plan}_M{M}")
                cases.append(rec)
                print(f"{plan} M={M} card_p50={rec['summary']['card_elapsed_us']['p50']:.2f}us "
                      f"max_abs={rec['verification']['max_abs_error']:.6g}", flush=True)
        result["cases"] = cases
        _free_list(raw, live)
        result["summary"] = {c["name"]: {"plan": c["plan"], "M": c["M"],
                                          "card_elapsed_us": c["summary"]["card_elapsed_us"],
                                          "job_wall_ms": c["summary"]["job_wall_ms"],
                                          "submit_ms": c["summary"]["submit_ms"],
                                          "wait_ms": c["summary"]["wait_ms"],
                                          "max_abs_error": c["verification"]["max_abs_error"],
                                          "max_tolerance_ratio": c["verification"]["max_tolerance_ratio"]}
                              for c in cases}
        ping1 = raw.ping(); used1 = {c: int(ping1["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["ping_used_bytes_diff_info"] = {str(c): used1[c] - used0[c] for c in range(4)}
        result["live_allocations_after_cases"] = len(live)
        result["err_event_hex"] = raw.read_err_event().hex()
        result["leak_ok"] = bool(len(live) == 0 and result["err_event_hex"] == "00" * 32)
        if not result["leak_ok"]:
            raise RuntimeError(f"pending live or err: {len(live)} {result['err_event_hex']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
    finally:
        if raw is not None:
            _free_list(raw, live)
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
                      "exception": (result.get("exception") or {}).get("message")}, indent=2)[:2000])
    return 0 if result.get("ok") else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare"); pp.add_argument("--root", type=Path, default=DEEP_ROOT)
    pp.add_argument("--m-list", default=M_LIST_DEFAULT)
    rp = sub.add_parser("run"); rp.add_argument("--root", type=Path, default=DEEP_ROOT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--m-list", default=M_LIST_DEFAULT)
    rp.add_argument("--stage-m-list", default=STAGE_M_DEFAULT)
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--samples", type=int, default=15)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        m = prepare(a.root, [int(x) for x in a.m_list.split(",")])
        print(json.dumps({"ok": True, "refs": list(m["reference"]["files"]),
                          "reference_ms": m["reference"]["elapsed_ms"],
                          "m_list": m["m_list"]}, indent=2)); return 0
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
