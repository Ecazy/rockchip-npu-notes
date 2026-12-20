#!/usr/bin/env python3
"""P2: submit/wait fixed cost, sequential multi-expert descriptor chaining,
multi-core task batching and sync-vs-async submission.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_completion as MC
import rk1828_moe_expert as ME
import rk1828_moe_full as MF
import rk1828_moe_layout as ML
import rk1828_moe_reference as MR
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
WORKSPACE = HERE.parent
DEEP_ROOT = WORKSPACE / "results/2026-12-20-moe-deep"
E_ROOT = WORKSPACE / "results/2026-12-19-moe-stage-e"
HIDDEN = 2048
M = 8


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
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


def prepare(root: Path) -> dict:
    root = root.resolve()
    p0 = json.loads((root / "p0_prepare.json").read_text())
    X = np.load(root / p0["input"]["path"])[:M].copy()
    refs = {}
    for e in (0, 1):
        wg, wu, wd = MF._load_expert_weight_fp16(E_ROOT, e)
        out = MR.routed_expert_forward(X.astype(np.float32), wg.astype(np.float32),
                                       wu.astype(np.float32), wd.astype(np.float32))
        arr = np.ascontiguousarray(out["F"].astype(np.float32))
        p = root / "refs" / f"p2_expert{e}_F_T8.npy"; np.save(p, arr)
        refs[e] = {"path": str(p.relative_to(root)), "sha256": _sha_file(p), "shape": list(arr.shape)}
    xp = root / "refs/p2_input_X_T8.npy"; np.save(xp, X)
    packed = {}
    for e in (0, 1):
        packed[e] = {}
        for wn in ("Wg", "Wu", "Wd"):
            p = E_ROOT / "experts" / f"expert{e}/weights/packed" / f"{wn}.packed.bin"
            packed[e][wn] = {"path": str(p), "bytes": p.stat().st_size, "sha256": _sha_file(p)}
    meta = {"schema": "rk1828-moe-submit-batch-prepare-v1", "frozen_before_device_run": True,
            "input": {"path": str(xp.relative_to(root)), "sha256": _sha_file(xp), "shape": [M, HIDDEN]},
            "refs": refs, "packed": packed,
            "budget": p0["budget"]["expert_F"],
            "descriptor_expect": {"single_op_count": 1094, "single_polls": 8,
                                  "chain2_op_count": 2175, "chain2_polls": 16}}
    _write_json(root / "p2_prepare.json", meta)
    return meta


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


def _compile_full(M_rows, scratch, waddrs):
    base = dict(scratch)
    base["Wg"] = int(waddrs["Wg"]); base["Wu"] = int(waddrs["Wu"]); base["Wd"] = int(waddrs["Wd"])
    events, _ = ME.plan_buffers_and_events("full", base, M=M_rows)
    return events, ME.compile_plan(events)


def run(args):
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((root / "p2_prepare.json").read_text())
    X = np.load(root / prep["input"]["path"])
    ref0 = np.load(root / prep["refs"]["0"]["path"]).astype(np.float32)
    ref1 = np.load(root / prep["refs"]["1"]["path"]).astype(np.float32)
    atol = float(prep["budget"]["atol"]); rtol = float(prep["budget"]["rtol"])
    result = {"schema": "rk1828-moe-submit-batch-v1", "out_dir": str(out),
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
              "warmup": int(args.warmup), "samples": int(args.samples)}
    raw = None; live = []; hb = ha = None; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="submit_batch")
        raw.open(); ping0 = raw.ping(); used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event")
        tokens = MC.SubmissionTokenSource()

        def setup_core(core: int, expert: int, out_tag: str):
            local = []
            sizes = ME.required_buffer_sizes("full", M=M)
            bufs = {}; scratch = {}
            for nm, sz in sizes.items():
                if nm in ("Wg", "Wu", "Wd"):
                    continue
                b = _alloc(raw, core, f"c{core}_{out_tag}_{nm}", sz, local)
                bufs[nm] = b; scratch[nm] = int(b.local_addr)
            wb = _alloc(raw, core, f"c{core}_{out_tag}_weights_e{expert}", 6 * 1024 * 1024, local)
            waddrs = {}
            for j, wn in enumerate(("Wg", "Wu", "Wd")):
                data = (E_ROOT / f"experts/expert{expert}/weights/packed/{wn}.packed.bin").read_bytes()
                if _sha(data) != prep["packed"][str(expert)][wn]["sha256"]:
                    raise RuntimeError("packed hash mismatch")
                raw.dma_write(wb.ep_paddr, data, offset=j * 2097152)
                waddrs[wn] = int(wb.local_addr) + j * 2097152
            raw.dma_write(bufs["x_row"].ep_paddr, X.tobytes())
            return local, bufs, scratch, waddrs

        # Core0: expert0 and expert1 scratch/buffers (F1/F2) and weights.
        local0, bufs0, scratch0, w0 = setup_core(0, 0, "e0")
        live.extend(local0)
        # add F2 for expert1 on core0
        F2 = _alloc(raw, 0, "c0_e1_F2", M * HIDDEN * 2, live)
        scratch1 = dict(scratch0); scratch1["F"] = int(F2.local_addr)
        w1 = {}
        # expert1 weights as second 6MiB block on core0
        wb1 = _alloc(raw, 0, "c0_e1_weights", 6 * 1024 * 1024, live)
        for j, wn in enumerate(("Wg", "Wu", "Wd")):
            data = (E_ROOT / f"experts/expert1/weights/packed/{wn}.packed.bin").read_bytes()
            if _sha(data) != prep["packed"]["1"][wn]["sha256"]:
                raise RuntimeError("packed hash mismatch e1")
            raw.dma_write(wb1.ep_paddr, data, offset=j * 2097152)
            w1[wn] = int(wb1.local_addr) + j * 2097152
        # expert0 baseline descriptor F=F0 buf
        ev0, img0 = _compile_full(M, scratch0, w0)
        meta0 = MC.descriptor_meta_from_image(img0); db0 = _alloc(raw, 0, "c0_e0_desc", ((len(img0)+255)//256)*256, live, zero=True)
        if not ML._branch_audit(img0, int(db0.local_addr))["ok"]: raise RuntimeError("branch audit e0")
        raw.dma_write(db0.ep_paddr, img0); raw.backend.dcache_maint(db0.ep_paddr, len(img0), 2)
        ev1, img1 = _compile_full(M, scratch1, w1)
        meta1 = MC.descriptor_meta_from_image(img1); db1 = _alloc(raw, 0, "c0_e1_desc", ((len(img1)+255)//256)*256, live, zero=True)
        if not ML._branch_audit(img1, int(db1.local_addr))["ok"]: raise RuntimeError("branch audit e1")
        raw.dma_write(db1.ep_paddr, img1); raw.backend.dcache_maint(db1.ep_paddr, len(img1), 2)
        # chained descriptor: expert0 F1 -> expert1 F2
        t_ch0 = time.monotonic()
        events_chain = ev0 + ev1
        img_chain = ME.compile_plan(events_chain)
        chain_compile_ms = (time.monotonic() - t_ch0) * 1000.0
        meta_chain = MC.descriptor_meta_from_image(img_chain)
        db_chain = _alloc(raw, 0, "c0_chain_desc", ((len(img_chain)+255)//256)*256, live, zero=True)
        audit_chain = ML._branch_audit(img_chain, int(db_chain.local_addr))
        if not audit_chain["ok"]: raise RuntimeError(f"chain branch audit {audit_chain}")
        raw.dma_write(db_chain.ep_paddr, img_chain); raw.backend.dcache_maint(db_chain.ep_paddr, len(img_chain), 2)
        result["descriptors"] = {
            "single": {"bytes": len(img0), "op_count": meta0["op_count"], "expected_polls": meta0["expected_polls"]},
            "chain2": {"bytes": len(img_chain), "op_count": meta_chain["op_count"],
                       "expected_polls": meta_chain["expected_polls"], "compile_ms": round(chain_compile_ms, 3),
                       "branch_audit": audit_chain,
                       "sha256": meta_chain["image_sha256"]},
        }
        # 4-core batch setup (cores 1,2,3 extra expert0 copies; core0 reuses db0)
        batch_cores = []
        for c in (1, 2, 3):
            lc, bc, sc, wc = setup_core(c, 0, "batch")
            live.extend(lc)
            evc, imgc = _compile_full(M, sc, wc)
            metac = MC.descriptor_meta_from_image(imgc)
            dbc = _alloc(raw, c, f"c{c}_batch_desc", ((len(imgc)+255)//256)*256, live, zero=True)
            if not ML._branch_audit(imgc, int(dbc.local_addr))["ok"]: raise RuntimeError("branch audit batch")
            raw.dma_write(dbc.ep_paddr, imgc); raw.backend.dcache_maint(dbc.ep_paddr, len(imgc), 2)
            batch_cores.append((c, dbc, metac, bc))
        core0_batch = (0, db0, meta0, bufs0)

        def reset_descs(descs):
            toks = []
            for core, db, meta in descs:
                tok = tokens.next(); toks.append(tok)
                MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
            return toks

        def postcheck(descs, toks):
            recs = []
            for (core, db, meta), tok in zip(descs, toks):
                hdr, blob = MC.read_descriptor_header_dma(raw, db)
                v = MC.validate_completion_header(hdr, expected_core=core, meta=meta, expected_token=tok)
                recs.append({"core": core, "ok": bool(v["ok"]), "reasons": v["reasons"],
                             "header": hdr, "token": tok})
                if not v["ok"]:
                    raise RuntimeError(f"completion fail core{core}: {v['reasons']} header={hdr}")
            return recs

        def read_verify(arr_specs, expected_arrs, budget=0.0):
            # arr_specs list of (buf, rows, cols, ref, name)
            rep_all = []
            for buf, rows, cols, ref, name in arr_specs:
                rb = raw.dma_read(buf.ep_paddr, rows * cols * 2)
                arr = ME.unpack_compact16(rb, rows, cols).astype(np.float32)
                rep = MR.compare_tensors(arr, ref, atol, rtol)
                if not rep["ok"]:
                    _write_json(out / f"failure_{name}_numeric.json", {"compare": rep})
                    raise RuntimeError(f"numeric fail {name}: {rep}")
                rep_all.append({"name": name, "max_abs": rep["max_abs_error"],
                                "max_ratio": rep["max_tolerance_ratio"],
                                "sha256": _sha(np.ascontiguousarray(arr, dtype="<f4").tobytes())})
            return rep_all

        def run_single_job_case(name, desc, arr_specs, sync: bool):
            samples = []
            core, db, meta = desc
            for i in range(int(args.warmup) + int(args.samples)):
                tok = reset_descs([desc])[0]
                t0 = time.monotonic()
                if sync:
                    jr = raw.raw_submit_descriptors_multi([(core, db)], sync=True, timeout_ms=args.timeout_ms)
                    t1 = time.monotonic()
                    RD.validate_job_result(jr, expected_cores=[core], expected_status=0)
                    submit_ms = (t1 - t0) * 1000.0; wait_ms = 0.0; job_wall_ms = submit_ms
                    card_us = float(jr.card_elapsed_us); job_id = int(jr.job_id)
                else:
                    jr_s = raw.raw_submit_descriptors_multi([(core, db)], sync=False, timeout_ms=args.timeout_ms)
                    RD.validate_job_result(jr_s, expected_cores=[core], allow_running=True)
                    t1 = time.monotonic()
                    jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
                    RD.validate_job_result(jr_d, expected_cores=[core], expected_status=0)
                    t2 = time.monotonic()
                    submit_ms = (t1 - t0) * 1000.0; wait_ms = (t2 - t1) * 1000.0
                    job_wall_ms = (t2 - t0) * 1000.0; card_us = float(jr_d.card_elapsed_us); job_id = int(jr_s.job_id)
                t_p0 = time.monotonic(); recs = postcheck([desc], [tok]); post_ms = (time.monotonic() - t_p0) * 1000.0
                t_v0 = time.monotonic(); ver = read_verify(arr_specs, None); verify_ms = (time.monotonic() - t_v0) * 1000.0
                if i >= int(args.warmup):
                    samples.append({"i": i, "submit_ms": submit_ms, "wait_ms": wait_ms,
                                    "job_wall_ms": job_wall_ms, "card_elapsed_us": card_us,
                                    "host_overhead_ms": job_wall_ms - card_us / 1000.0,
                                    "postcheck_ms": post_ms, "verify_ms": verify_ms,
                                    "job_id": job_id, "verification": ver})
            return _summarize(name, "single_job", sync, {"tasks_in_job": 1, "jobs_per_sample": 1}, samples)

        def _summarize(name, kind, sync, extra, samples):
            summ = {}
            for k in ("submit_ms", "wait_ms", "job_wall_ms", "card_elapsed_us", "host_overhead_ms",
                      "postcheck_ms", "verify_ms"):
                summ[k] = _stats([s[k] for s in samples])
            return {"name": name, "kind": kind, "sync": bool(sync), **extra,
                    "verification": samples[0]["verification"], "summary": summ, "samples": samples}

        cases = []
        F0buf = bufs0["F"]; F2buf = F2
        cases.append(run_single_job_case("single_async", (0, db0, meta0),
                                         [(F0buf, M, HIDDEN, ref0, "e0")], sync=False))
        cases.append(run_single_job_case("single_sync", (0, db0, meta0),
                                         [(F0buf, M, HIDDEN, ref0, "e0")], sync=True))
        cases.append(run_single_job_case("chain2_async", (0, db_chain, meta_chain),
                                         [(F0buf, M, HIDDEN, ref0, "e0"), (F2buf, M, HIDDEN, ref1, "e1")], sync=False))
        cases.append(run_single_job_case("chain2_sync", (0, db_chain, meta_chain),
                                         [(F0buf, M, HIDDEN, ref0, "e0"), (F2buf, M, HIDDEN, ref1, "e1")], sync=True))
        # two separate single-expert jobs sequentially within each sample
        samples = []
        descs2 = [(0, db0, meta0), (0, db1, meta1)]
        for i in range(int(args.warmup) + int(args.samples)):
            toks = reset_descs(descs2)
            ws = []; waits = []; subs = []; cards = []; jobs = []
            for core, db, meta in descs2:
                t0 = time.monotonic()
                jr_s = raw.raw_submit_descriptors_multi([(core, db)], sync=False, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_s, expected_cores=[core], allow_running=True)
                t1 = time.monotonic()
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_d, expected_cores=[core], expected_status=0)
                t2 = time.monotonic()
                subs.append((t1 - t0) * 1000.0); waits.append((t2 - t1) * 1000.0)
                ws.append((t2 - t0) * 1000.0); cards.append(float(jr_d.card_elapsed_us)); jobs.append(int(jr_s.job_id))
            t_p0 = time.monotonic(); recs = postcheck(descs2, toks); post_ms = (time.monotonic() - t_p0) * 1000.0
            t_v0 = time.monotonic(); ver = read_verify([(F0buf, M, HIDDEN, ref0, "e0"), (F2buf, M, HIDDEN, ref1, "e1")], None)
            verify_ms = (time.monotonic() - t_v0) * 1000.0
            if i >= int(args.warmup):
                samples.append({"i": i, "submit_ms": sum(subs), "wait_ms": sum(waits),
                                "job_wall_ms": sum(ws), "card_elapsed_us": sum(cards),
                                "host_overhead_ms": sum(ws) - sum(cards) / 1000.0,
                                "postcheck_ms": post_ms, "verify_ms": verify_ms,
                                "job_ids": jobs, "verification": ver})
        cases.append(_summarize("two_single_async", "multi_job_sequence", False,
                                {"tasks_in_job": 1, "jobs_per_sample": 2}, samples))
        # four-core batch one job
        batch_tasks = [core0_batch] + [(c, db, meta, bc) for c, db, meta, bc in batch_cores]
        descs4 = [(t[0], t[1], t[2]) for t in batch_tasks]

        def run_batch(name, sync):
            samples = []
            for i in range(int(args.warmup) + int(args.samples)):
                toks = reset_descs(descs4)
                t0 = time.monotonic()
                if sync:
                    jr = raw.raw_submit_descriptors_multi([(c, db) for c, db, m in descs4], sync=True,
                                                          timeout_ms=args.timeout_ms)
                    t1 = time.monotonic()
                    RD.validate_job_result(jr, expected_cores=[c for c, db, m in descs4], expected_status=0)
                    submit_ms = (t1 - t0) * 1000.0; wait_ms = 0.0; job_wall_ms = submit_ms
                    card_us = float(jr.card_elapsed_us); jid = int(jr.job_id)
                else:
                    jr_s = raw.raw_submit_descriptors_multi([(c, db) for c, db, m in descs4], sync=False,
                                                            timeout_ms=args.timeout_ms)
                    RD.validate_job_result(jr_s, expected_cores=[c for c, db, m in descs4], allow_running=True)
                    t1 = time.monotonic()
                    jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
                    RD.validate_job_result(jr_d, expected_cores=[c for c, db, m in descs4], expected_status=0)
                    t2 = time.monotonic()
                    submit_ms = (t1 - t0) * 1000.0; wait_ms = (t2 - t1) * 1000.0
                    job_wall_ms = (t2 - t0) * 1000.0; card_us = float(jr_d.card_elapsed_us); jid = int(jr_s.job_id)
                t_p0 = time.monotonic(); recs = postcheck(descs4, toks); post_ms = (time.monotonic() - t_p0) * 1000.0
                t_v0 = time.monotonic()
                specs = [(t[3]["F"], M, HIDDEN, ref0, f"core{t[0]}") for t in batch_tasks]
                ver = read_verify(specs, None); verify_ms = (time.monotonic() - t_v0) * 1000.0
                if i >= int(args.warmup):
                    samples.append({"i": i, "submit_ms": submit_ms, "wait_ms": wait_ms,
                                    "job_wall_ms": job_wall_ms, "card_elapsed_us": card_us,
                                    "host_overhead_ms": job_wall_ms - card_us / 1000.0,
                                    "host_overhead_per_task_ms": (job_wall_ms - card_us / 1000.0) / 4.0,
                                    "postcheck_ms": post_ms, "verify_ms": verify_ms,
                                    "job_id": jid, "verification": ver})
            return _summarize(name, "multi_core_batch", sync, {"tasks_in_job": 4, "jobs_per_sample": 1}, samples)

        cases.append(run_batch("batch4_async", False))
        cases.append(run_batch("batch4_sync", True))
        # four separate single-core jobs sequentially (same four descriptors) for host overhead comparison
        samples = []
        for i in range(int(args.warmup) + int(args.samples)):
            toks = reset_descs(descs4)
            subs = []; waits = []; ws = []; cards = []; jids = []
            for core, db, meta in descs4:
                t0 = time.monotonic()
                jr_s = raw.raw_submit_descriptors_multi([(core, db)], sync=False, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_s, expected_cores=[core], allow_running=True)
                t1 = time.monotonic()
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_d, expected_cores=[core], expected_status=0)
                t2 = time.monotonic()
                subs.append((t1 - t0) * 1000.0); waits.append((t2 - t1) * 1000.0)
                ws.append((t2 - t0) * 1000.0); cards.append(float(jr_d.card_elapsed_us)); jids.append(int(jr_s.job_id))
            t_p0 = time.monotonic(); recs = postcheck(descs4, toks); post_ms = (time.monotonic() - t_p0) * 1000.0
            t_v0 = time.monotonic()
            specs = [(t[3]["F"], M, HIDDEN, ref0, f"core{t[0]}") for t in batch_tasks]
            ver = read_verify(specs, None); verify_ms = (time.monotonic() - t_v0) * 1000.0
            if i >= int(args.warmup):
                samples.append({"i": i, "submit_ms": sum(subs), "wait_ms": sum(waits),
                                "job_wall_ms": sum(ws), "card_elapsed_us": sum(cards),
                                "host_overhead_ms": sum(ws) - sum(cards) / 1000.0,
                                "host_overhead_per_task_ms": (sum(ws) - sum(cards) / 1000.0) / 4.0,
                                "postcheck_ms": post_ms, "verify_ms": verify_ms,
                                "job_ids": jids, "verification": ver})
        cases.append(_summarize("four_single_async", "multi_job_sequence", False,
                                {"tasks_in_job": 1, "jobs_per_sample": 4}, samples))
        # two independent async jobs queued before waiting (distinct cores)
        samples = []
        q_descs = [descs4[0], descs4[1]]
        for i in range(int(args.warmup) + int(args.samples)):
            toks = reset_descs(q_descs)
            t0 = time.monotonic()
            jr_a = raw.raw_submit_descriptors_multi([(q_descs[0][0], q_descs[0][1])], sync=False,
                                                    timeout_ms=args.timeout_ms)
            RD.validate_job_result(jr_a, expected_cores=[q_descs[0][0]], allow_running=True)
            jr_b = raw.raw_submit_descriptors_multi([(q_descs[1][0], q_descs[1][1])], sync=False,
                                                    timeout_ms=args.timeout_ms)
            RD.validate_job_result(jr_b, expected_cores=[q_descs[1][0]], allow_running=True)
            t1 = time.monotonic()
            jr_ad = raw.wait_job(jr_a.job_id, timeout_ms=args.timeout_ms)
            RD.validate_job_result(jr_ad, expected_cores=[q_descs[0][0]], expected_status=0)
            jr_bd = raw.wait_job(jr_b.job_id, timeout_ms=args.timeout_ms)
            RD.validate_job_result(jr_bd, expected_cores=[q_descs[1][0]], expected_status=0)
            t2 = time.monotonic()
            recs = postcheck(q_descs, toks)
            specs = [(batch_tasks[0][3]["F"], M, HIDDEN, ref0, "core0"),
                     (batch_tasks[1][3]["F"], M, HIDDEN, ref0, "core1")]
            ver = read_verify(specs, None)
            cards = float(jr_ad.card_elapsed_us) + float(jr_bd.card_elapsed_us)
            if i >= int(args.warmup):
                samples.append({"i": i, "submit_ms": (t1 - t0) * 1000.0,
                                "wait_ms": (t2 - t1) * 1000.0,
                                "job_wall_ms": (t2 - t0) * 1000.0,
                                "card_elapsed_us": cards,
                                "host_overhead_ms": (t2 - t0) * 1000.0 - cards / 1000.0,
                                "postcheck_ms": 0.0, "verify_ms": 0.0,
                                "job_ids": [int(jr_a.job_id), int(jr_b.job_id)],
                                "card_elapsed_us_each": [float(jr_ad.card_elapsed_us), float(jr_bd.card_elapsed_us)],
                                "verification": ver})
        cases.append(_summarize("two_jobs_async_queued", "multi_job_queued", False,
                                {"tasks_in_job": 1, "jobs_per_sample": 2}, samples))
        result["cases"] = cases
        result["summary"] = {c["name"]: {"kind": c["kind"], "sync": c["sync"],
                                          **{k: c["summary"][k]["p50"] for k in
                                             ("submit_ms", "wait_ms", "job_wall_ms", "card_elapsed_us",
                                              "host_overhead_ms", "postcheck_ms")},
                                          "tasks_per_sample": int(c["tasks_in_job"] * c["jobs_per_sample"]),
                                          "host_overhead_per_task_ms": round(c["summary"]["host_overhead_ms"]["p50"] / (c["tasks_in_job"] * c["jobs_per_sample"]), 4)}
                              for c in cases}
        _free(raw, live)
        result["live_allocations_after_cases"] = len(live)
        result["err_event_hex"] = raw.read_err_event().hex()
        result["leak_ok"] = bool(len(live) == 0 and result["err_event_hex"] == "00" * 32)
        if not result["leak_ok"]:
            raise RuntimeError("pending live or err_event")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if "cases" in locals():
            result["cases"] = cases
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
                      "exception": (result.get("exception") or {}).get("message")}, indent=2)[:1800])
    return 0 if result.get("ok") else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare"); pp.add_argument("--root", type=Path, default=DEEP_ROOT)
    rp = sub.add_parser("run"); rp.add_argument("--root", type=Path, default=DEEP_ROOT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--samples", type=int, default=20)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        m = prepare(a.root); print(json.dumps({"ok": True, "refs": m["refs"]}, indent=2)); return 0
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
