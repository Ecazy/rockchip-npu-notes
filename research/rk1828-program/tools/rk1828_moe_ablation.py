#!/usr/bin/env python3
"""Complete MoE sublayer ablation under one online Router/shared/verification harness.

Arms (selected by --arms):
  baseline    : M8 descriptors, one batched job per round (current token-mode baseline)
  unbatched   : same M8 data path, one async job per task (negative control for batch submission)
  m4_bucket   : M4 descriptors for valid_rows<=4 (16 KiB D2H) else M8 (32 KiB)
  dynreduce   : per-core FP16 rowmap-weighted P accumulation + host partial sum (C-1943)
  chain2      : pair consecutive tasks per core into one sequential 2-expert descriptor (C-1947;
                pair-level combined completion header; precompiled pair cache cold cost reported)

Unified inputs: frozen B2 routes, online CPU Router, CPU shared FFN/gate, independent references,
single frozen budget. Verification and JSONL record writing occur outside the outer timer.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time, traceback
from collections import OrderedDict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB
import rk1828_moe_completion as MC
import rk1828_moe_cost_model as CM
import rk1828_moe_dispatch as MD
import rk1828_moe_dynreduce as DR
import rk1828_moe_expert as ME
import rk1828_moe_layout as ML
import rk1828_moe_reference as MR
import rk1828_moe_router as RT
import rk1828_moe_sublayer as SL
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
WORKSPACE = HERE.parent
ABL_ROOT = WORKSPACE / "results/2026-12-20-moe-ablation"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
HIDDEN = 2048; M8 = 8; M4 = 4
ROUTES_DEFAULT = ",".join(SL.CONDITION_ROUTES)
ARMS_ALL = ["unbatched", "m4_bucket", "dynreduce", "chain2"]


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
    if a.size == 0: return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()), "mean": float(a.mean())}


def prepare(root: Path) -> dict:
    root = root.resolve(); root.mkdir(parents=True, exist_ok=True)
    b2_budget = json.loads((B2_ROOT / "budget/frozen_budget.json").read_text())
    budget = {
        "schema": "rk1828-moe-ablation-budget-v1",
        "frozen_before_device_run": True,
        "source": "unified frozen budget for all full-sublayer ablation arms; baseline expert_F/shared/gate/router from B2 frozen budget, reduced routed envelope from C-1943 dynreduce budget",
        "baseline_routed": {"atol": float(b2_budget["expert_F"]["atol"]),
                            "rtol": float(b2_budget["expert_F"]["rtol"]),
                            "criterion": "finite and abs(F-Fref)<=atol+rtol*abs(Fref) per slot; fusion criterion same as B2"},
        "reduced_routed": {"atol": 0.02, "rtol": 0.004,
                           "criterion": "finite and abs(Y_routed-Y_ref_routed)<=atol+rtol*abs(ref); per-core FP16 accumulation + host FP32 sum"},
        "fusion": {k: v for k, v in b2_budget["routed_fusion"].items()},
        "shared_cpu": {k: v for k, v in b2_budget["shared_F_cpu"].items()},
        "gate_cpu": {k: v for k, v in b2_budget["gate_cpu"].items()},
        "router": {k: v for k, v in b2_budget["router"].items()},
        "final_Y": {
            "criterion": "finite and |Y_actual-ref_Y| <= routed_env + |s_act|*(sh_atol+sh_rtol*|F_ref|) + |F_ref|*(g_atol+g_rtol*|s_ref|)",
            "baseline_arm_routed_env": "sum_{s=0..7} alpha_s*(0.01+0.002*|ref_slot_F[s]|)",
            "dynreduce_arm_routed_env": "0.02+0.004*|ref_Y_routed|",
        },
        "arms": ["baseline", "unbatched", "m4_bucket", "dynreduce", "chain2"],
        "notes": {
            "chain2_completion_scope": "one combined descriptor header per pair of logical tasks; pair-level op_count=2175/polls=16; output per task verified, coverage checked",
            "dynreduce_precision": "device per-core FP16 accumulation then host FP32 sum; separate frozen envelope above",
            "timer": "outer host monotonic from before online Router to after final routed + sigmoid(gate)*shared add; verification and JSONL writes outside",
        },
    }
    route_paths = {}
    for rn in SL.CONDITION_ROUTES:
        rp = B2_ROOT / "routes" / rn
        route_paths[rn] = {"X_sha256": _sha_file(rp / "X.npy"),
                           "slot_F_sha256": _sha_file(rp / "reference/slot_F.npy"),
                           "fused_sha256": _sha_file(rp / "reference/fused_fp32.npy"),
                           "Y_full_sha256": _sha_file(rp / "reference/Y_full_fp32.npy")}
    prep = {"schema": "rk1828-moe-ablation-prepare-v1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "budget": budget, "routes": route_paths}
    _write_json(root / "ablation_budget.json", budget)
    _write_json(root / "ablation_prepare.json", prep)
    return prep


def _alloc(raw, core, name, size, allocs, *, zero=True):
    b = raw.alloc_dram(int(size), bank_id=core, align=256, zero=zero, track=False)
    if b.bank_id != core:
        raise RuntimeError("bank mismatch")
    allocs[core].append(b)
    return b


def _compile_m4(scratch, waddrs, x_row_addr, f_addr):
    base = dict(scratch); base["Wg"] = int(waddrs["Wg"]); base["Wu"] = int(waddrs["Wu"]); base["Wd"] = int(waddrs["Wd"])
    base["x_row"] = int(x_row_addr); base["F"] = int(f_addr)
    events, _ = ME.plan_buffers_and_events("full", base, M=M4)
    img = ME.compile_plan(events)
    meta = MC.descriptor_meta_from_image(img)
    if meta["op_count"] != 1094: raise RuntimeError("M4 op_count")
    return img, meta


def _compile_reduced(scratch, waddrs, x_row_addr, f_addr, P_addr, rowmap_addr):
    base = dict(scratch); base["Wg"] = int(waddrs["Wg"]); base["Wu"] = int(waddrs["Wu"]); base["Wd"] = int(waddrs["Wd"])
    base["x_row"] = int(x_row_addr); base["F"] = int(f_addr)
    events, _ = ME.plan_buffers_and_events("full", base, M=M8)
    post = DR.build_reduce_asm(int(f_addr), int(P_addr), int(rowmap_addr))
    img = RD.compile_events_to_l1(events, prepend_init_prefix=True, append_final_poll=False,
                                  poll_limit=25_000_000, avoid_branch_512b_end=True, post_asm=post,
                                  enable_zvfh=True, tail_core_reg="t2")
    meta = MC.descriptor_meta_from_image(img)
    if meta["op_count"] != 1094: raise RuntimeError("reduced op_count")
    return img, meta


def _upload_task(raw, buf, state, X, task, x_sha, acc):
    tokens = tuple(int(r["token"]) for r in task["rows"]); k = int(task["valid_rows"])
    sig = (x_sha, tokens)
    if state["upload_sig"] == sig:
        acc["reuse"] += 1
        return
    t0 = time.monotonic()
    rows_bytes = np.ascontiguousarray(X[list(tokens)], dtype="<f2").tobytes(order="C")
    raw.dma_write(buf.ep_paddr, rows_bytes)
    acc["h2d_bytes"] += len(rows_bytes)
    if state["tainted_rows"] > k:
        n = int(state["tainted_rows"]) - k
        zeros = np.zeros((n, HIDDEN), dtype=np.float16).tobytes(order="C")
        raw.dma_write(buf.ep_paddr, zeros, offset=k * HIDDEN * 2)
        acc["h2d_bytes"] += n * HIDDEN * 2; acc["zero_tail_bytes"] += n * HIDDEN * 2
    state["tainted_rows"] = k; state["upload_sig"] = sig
    acc["h2d_ms"] += (time.monotonic() - t0) * 1000.0


def run_unbatched(raw, core_items, plan, X, alpha, ctx, out, token_source, timeout_ms):
    t_start = time.monotonic(); x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes())
    for c in range(4): core_items[c]["upload_sig"] = None
    acc = {"h2d_ms": 0.0, "h2d_bytes": 0, "zero_tail_bytes": 0, "reuse": 0}
    compute_wall_ms = 0.0; card_us = 0.0; reset_ms = 0.0; post_ms = 0.0; d2h_ms = 0.0; d2h_bytes = 0
    records = []; task_outputs = {}
    for r in plan["rounds"]:
        active = [int(c) for c in r["active_cores"]]
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            _upload_task(raw, core_items[core]["bufs"]["x_row"], core_items[core], X, task, x_sha, acc)
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            db = core_items[core]["desc_bufs"][e]; meta = core_items[core]["descriptor_meta"][e]
            tok = token_source.next()
            t_r = time.monotonic(); MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
            reset_ms += (time.monotonic() - t_r) * 1000.0
            t_c = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(core, db)], sync=False, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[core], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[core], expected_status=0)
            compute_wall_ms += (time.monotonic() - t_c) * 1000.0; card_us += float(jr_d.card_elapsed_us)
            t_p = time.monotonic(); err = raw.read_err_event().hex()
            hdr, blob = MC.read_descriptor_header_dma(raw, db)
            v = MC.validate_completion_header(hdr, expected_core=core, meta=meta, expected_token=tok)
            post_ms += (time.monotonic() - t_p) * 1000.0
            rec = {"kernel": "routed", "request_id": ctx["request_id"], "arm": "unbatched",
                   "round": int(r["round"]), "job_id": int(jr_s.job_id), "core": core, "expert": e,
                   "block_index": int(task["block_index"]), "task_id": tid, "valid_rows": int(task["valid_rows"]),
                   "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == tok),
                   "freshness_mode": "token_reset", "submission_token": tok, "pre_submit_header": None,
                   "post_submit_header": hdr, "completion_validation": v,
                   "job": {"submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                           "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us)},
                   "err_event_hex": err, "descriptor_M": M8}
            records.append(rec)
            if not v["ok"] or err != "00" * 32:
                _write_json(out / f"failure_{ctx['request_id']}.json", {"record": rec, "raw": blob.hex()})
                raise RuntimeError(f"unbatched completion fail {ctx['request_id']} {tid}: {v['reasons']}")
        t_d = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            rb = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, M8 * HIDDEN * 2)
            arr = ME.unpack_compact16(rb, M8, HIDDEN)
            d2h_bytes += len(rb); task_outputs[tid] = np.ascontiguousarray(arr[:int(task["valid_rows"])])
        d2h_ms += (time.monotonic() - t_d) * 1000.0
    t_re = time.monotonic(); assembled = MD.assemble_slot_outputs(plan, task_outputs); slot_F = assembled["slot_F"]
    reorder_ms = (time.monotonic() - t_re) * 1000.0
    t_cb = time.monotonic(); Y = MD.combine_fp32(slot_F, alpha); combine_ms = (time.monotonic() - t_cb) * 1000.0
    cv = MC.validate_submission_records(records, plan, request_id=ctx["request_id"], require_complete=True)
    if not cv["ok"]: raise RuntimeError(f"unbatched records fail {cv['failures'][:3]}")
    if raw.read_err_event() != b"\x00" * 32: raise RuntimeError("err_event nonzero unbatched")
    return {"duration_ms": round((time.monotonic() - t_start) * 1000.0, 4), "h2d_ms": round(acc["h2d_ms"], 4),
            "h2d_bytes": acc["h2d_bytes"], "h2d_reuse_skips": acc["reuse"], "h2d_zero_tail_bytes": acc["zero_tail_bytes"],
            "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(card_us, 3),
            "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
            "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes, "reorder_ms": round(reorder_ms, 4),
            "combine_ms": round(combine_ms, 4), "round_count": len(plan["rounds"]), "job_count": len(plan["tasks"]),
            "task_count": len(plan["tasks"]), "task_submission_count": len(records),
            "completion_validation": cv, "slot_F": slot_F, "Y_routed": Y, "records": records,
            "err_event_hex": raw.read_err_event().hex(), "descriptor_m_histogram": {"M8": len(records)}}


def run_m4_bucket(raw, core_items, plan, X, alpha, ctx, out, token_source, timeout_ms):
    t_start = time.monotonic(); x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes())
    for c in range(4):
        core_items[c]["m4"]["upload_sig"] = None
        core_items[c]["upload_sig"] = None
    acc = {"h2d_ms": 0.0, "h2d_bytes": 0, "zero_tail_bytes": 0, "reuse": 0}
    compute_wall_ms = 0.0; card_us = 0.0; reset_ms = 0.0; post_ms = 0.0; d2h_ms = 0.0; d2h_bytes = 0
    records = []; task_outputs = {}; hist = {"M4": 0, "M8": 0}
    for r in plan["rounds"]:
        active = [int(c) for c in r["active_cores"]]
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); k = int(task["valid_rows"])
            if k <= 4:
                _upload_task(raw, core_items[core]["m4"]["buf"], core_items[core]["m4"], X, task, x_sha, acc)
            else:
                _upload_task(raw, core_items[core]["bufs"]["x_row"], core_items[core], X, task, x_sha, acc)
        tokens_r = {}; t_r = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"]); k = int(task["valid_rows"])
            use_m4 = k <= 4
            db = core_items[core]["m4"]["descs"][e] if use_m4 else core_items[core]["desc_bufs"][e]
            meta = core_items[core]["m4"]["metas"][e] if use_m4 else core_items[core]["descriptor_meta"][e]
            tok = token_source.next(); tokens_r[tid] = tok
            MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
        reset_ms += (time.monotonic() - t_r) * 1000.0
        pairs = []
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"]); k = int(task["valid_rows"])
            use_m4 = k <= 4
            db = core_items[core]["m4"]["descs"][e] if use_m4 else core_items[core]["desc_bufs"][e]
            pairs.append((core, db))
        t_c = time.monotonic()
        jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
        compute_wall_ms += (time.monotonic() - t_c) * 1000.0; card_us += float(jr_d.card_elapsed_us)
        t_p = time.monotonic(); err = raw.read_err_event().hex()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"]); k = int(task["valid_rows"])
            use_m4 = k <= 4
            db = core_items[core]["m4"]["descs"][e] if use_m4 else core_items[core]["desc_bufs"][e]
            meta = core_items[core]["m4"]["metas"][e] if use_m4 else core_items[core]["descriptor_meta"][e]
            hdr, blob = MC.read_descriptor_header_dma(raw, db); tok = tokens_r[tid]
            v = MC.validate_completion_header(hdr, expected_core=core, meta=meta, expected_token=tok)
            rec = {"kernel": "routed", "request_id": ctx["request_id"], "arm": "m4_bucket",
                   "round": int(r["round"]), "job_id": int(jr_s.job_id), "core": core, "expert": e,
                   "block_index": int(task["block_index"]), "task_id": tid, "valid_rows": k,
                   "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == tok),
                   "freshness_mode": "token_reset", "submission_token": tok, "pre_submit_header": None,
                   "post_submit_header": hdr, "completion_validation": v,
                   "job": {"submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                           "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us)},
                   "err_event_hex": err, "descriptor_M": M4 if use_m4 else M8}
            records.append(rec)
            if not v["ok"] or err != "00" * 32:
                _write_json(out / f"failure_{ctx['request_id']}.json", {"record": rec, "raw": blob.hex()})
                raise RuntimeError(f"m4_bucket completion fail {ctx['request_id']} {tid}: {v['reasons']}")
        post_ms += (time.monotonic() - t_p) * 1000.0
        t_d = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); k = int(task["valid_rows"]); use_m4 = k <= 4
            out_m = M4 if use_m4 else M8
            rb = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, out_m * HIDDEN * 2)
            arr = ME.unpack_compact16(rb, out_m, HIDDEN)
            d2h_bytes += len(rb); hist[f"M{out_m}"] += 1
            task_outputs[tid] = np.ascontiguousarray(arr[:k])
        d2h_ms += (time.monotonic() - t_d) * 1000.0
    t_re = time.monotonic(); assembled = MD.assemble_slot_outputs(plan, task_outputs); slot_F = assembled["slot_F"]
    reorder_ms = (time.monotonic() - t_re) * 1000.0
    t_cb = time.monotonic(); Y = MD.combine_fp32(slot_F, alpha); combine_ms = (time.monotonic() - t_cb) * 1000.0
    cv = MC.validate_submission_records(records, plan, request_id=ctx["request_id"], require_complete=True)
    if not cv["ok"]: raise RuntimeError(f"m4 records fail {cv['failures'][:3]}")
    if raw.read_err_event() != b"\x00" * 32: raise RuntimeError("err_event nonzero m4")
    return {"duration_ms": round((time.monotonic() - t_start) * 1000.0, 4), "h2d_ms": round(acc["h2d_ms"], 4),
            "h2d_bytes": acc["h2d_bytes"], "h2d_reuse_skips": acc["reuse"], "h2d_zero_tail_bytes": acc["zero_tail_bytes"],
            "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(card_us, 3),
            "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
            "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes, "reorder_ms": round(reorder_ms, 4),
            "combine_ms": round(combine_ms, 4), "round_count": len(plan["rounds"]), "job_count": len(plan["rounds"]),
            "task_count": len(plan["tasks"]), "task_submission_count": len(records),
            "descriptor_m_histogram": hist, "completion_validation": cv, "slot_F": slot_F,
            "Y_routed": Y, "records": records, "err_event_hex": raw.read_err_event().hex()}


def run_dynreduce(raw, core_items, plan, X, alpha, ctx, out, token_source, timeout_ms):
    t_start = time.monotonic(); T = int(X.shape[0]); x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes())
    zero_bytes = 0; zero_ms = 0.0; tz = time.monotonic(); z = bytes(T * HIDDEN * 2)
    for c in range(4):
        raw.dma_write(core_items[c]["red"]["P"].ep_paddr, z); zero_bytes += len(z)
        core_items[c]["red"]["upload_sig"] = None
    zero_ms = (time.monotonic() - tz) * 1000.0
    acc = {"h2d_ms": 0.0, "h2d_bytes": 0, "zero_tail_bytes": 0, "reuse": 0}
    compute_wall_ms = 0.0; card_us = 0.0; reset_ms = 0.0; post_ms = 0.0; d2h_ms = 0.0; d2h_bytes = 0
    rowmap_bytes = 0; records = []
    for r in plan["rounds"]:
        active = [int(c) for c in r["active_cores"]]
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            st = core_items[core]["red"]
            _upload_task(raw, st["buf"], st, X, task, x_sha, acc)
            rm = DR.build_rowmap(task)
            t0 = time.monotonic(); raw.dma_write(st["rowmap"].ep_paddr, rm); acc["h2d_ms"] += (time.monotonic() - t0) * 1000.0
            rowmap_bytes += len(rm); acc["h2d_bytes"] += len(rm)
        tokens_r = {}; t_r = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            db = core_items[core]["red"]["descs"][e]; meta = core_items[core]["red"]["metas"][e]
            tok = token_source.next(); tokens_r[tid] = tok
            MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
        reset_ms += (time.monotonic() - t_r) * 1000.0
        pairs = []
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            pairs.append((core, core_items[core]["red"]["descs"][e]))
        t_c = time.monotonic()
        jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
        compute_wall_ms += (time.monotonic() - t_c) * 1000.0; card_us += float(jr_d.card_elapsed_us)
        t_p = time.monotonic(); err = raw.read_err_event().hex()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            db = core_items[core]["red"]["descs"][e]; meta = core_items[core]["red"]["metas"][e]
            hdr, blob = MC.read_descriptor_header_dma(raw, db); tok = tokens_r[tid]
            v = MC.validate_completion_header(hdr, expected_core=core, meta=meta, expected_token=tok)
            rec = {"kernel": "routed_reduced", "request_id": ctx["request_id"], "arm": "dynreduce",
                   "round": int(r["round"]), "job_id": int(jr_s.job_id), "core": core, "expert": e,
                   "block_index": int(task["block_index"]), "task_id": tid, "valid_rows": int(task["valid_rows"]),
                   "tokens": [int(x["token"]) for x in task["rows"]], "slots": [int(x["slot"]) for x in task["rows"]],
                   "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == tok),
                   "freshness_mode": "token_reset", "submission_token": tok, "pre_submit_header": None,
                   "post_submit_header": hdr, "completion_validation": v,
                   "job": {"submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                           "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us)},
                   "err_event_hex": err, "descriptor_M": M8}
            records.append(rec)
            if not v["ok"] or err != "00" * 32:
                _write_json(out / f"failure_{ctx['request_id']}.json", {"record": rec, "raw": blob.hex()})
                raise RuntimeError(f"dynreduce completion fail {ctx['request_id']} {tid}: {v['reasons']}")
        post_ms += (time.monotonic() - t_p) * 1000.0
    t_d = time.monotonic(); partials = {}
    for c in range(4):
        rb = raw.dma_read(core_items[c]["red"]["P"].ep_paddr, T * HIDDEN * 2)
        partials[c] = np.frombuffer(rb, dtype="<f2").reshape(T, HIDDEN).astype(np.float32)
        d2h_bytes += len(rb)
    d2h_ms = (time.monotonic() - t_d) * 1000.0
    t_sum = time.monotonic(); Y = np.zeros((T, HIDDEN), dtype=np.float32)
    for c in range(4): Y = (Y + partials[c]).astype(np.float32)
    host_sum_ms = (time.monotonic() - t_sum) * 1000.0
    cv = MC.validate_submission_records(records, plan, request_id=ctx["request_id"], require_complete=True)
    if not cv["ok"]: raise RuntimeError(f"dynreduce records fail {cv['failures'][:3]}")
    if raw.read_err_event() != b"\x00" * 32: raise RuntimeError("err_event nonzero dynreduce")
    return {"duration_ms": round((time.monotonic() - t_start) * 1000.0, 4), "zero_P_ms": round(zero_ms, 4),
            "zero_P_bytes": zero_bytes, "h2d_ms": round(acc["h2d_ms"], 4), "h2d_bytes": acc["h2d_bytes"] + zero_bytes,
            "input_rowmap_h2d_bytes": acc["h2d_bytes"], "rowmap_h2d_bytes": rowmap_bytes,
            "h2d_reuse_skips": acc["reuse"], "h2d_zero_tail_bytes": acc["zero_tail_bytes"],
            "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(card_us, 3),
            "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
            "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes, "host_sum_ms": round(host_sum_ms, 4),
            "round_count": len(plan["rounds"]), "job_count": len(plan["rounds"]), "task_count": len(plan["tasks"]),
            "task_submission_count": len(records), "completion_validation": cv,
            "slot_F": None, "Y_routed": Y, "records": records, "err_event_hex": raw.read_err_event().hex(),
            "descriptor_m_histogram": {"M8_reduced": len(records)}}


def _chain_get_desc(raw, core_items, allocs, core, ea, eb):
    ci = core_items[core]; ch = ci["chain"]; key = (int(ea), int(eb))
    if key in ch["cache"]:
        return ch["cache"][key]
    t0 = time.monotonic(); scratch = ci["scratch"]; waddrs = ci["weights"]
    def base_for(e, x_row_buf, f_buf):
        b = dict(scratch); b["Wg"] = int(waddrs[e]["addrs"]["Wg"]); b["Wu"] = int(waddrs[e]["addrs"]["Wu"])
        b["Wd"] = int(waddrs[e]["addrs"]["Wd"]); b["x_row"] = int(x_row_buf.local_addr); b["F"] = int(f_buf.local_addr)
        return b
    ev1, _ = ME.plan_buffers_and_events("full", base_for(ea, ch["slots"][0]["buf"], ci["bufs"]["F"]), M=M8)
    ev2, _ = ME.plan_buffers_and_events("full", base_for(eb, ch["slots"][1]["buf"], ch["F1"]), M=M8)
    img = ME.compile_plan(ev1 + ev2)
    meta = MC.descriptor_meta_from_image(img)
    if meta["op_count"] != 2175 or meta["expected_polls"] != 16:
        raise RuntimeError(f"chain meta unexpected {meta}")
    dsize = ((len(img) + 255) // 256) * 256
    db = _alloc(raw, core, f"chain_c{core}_e{ea}_e{eb}", dsize, allocs, zero=True)
    audit = ML._branch_audit(img, int(db.local_addr))
    if not audit["ok"]: raise RuntimeError(f"chain branch audit fail {core} {key}: {audit}")
    raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
    compile_upload_ms = (time.monotonic() - t0) * 1000.0
    rec = {"desc": db, "meta": meta, "sha256": _sha(img), "bytes": len(img),
           "compile_upload_ms": compile_upload_ms}
    ch["cache"][key] = rec; ch["pairs_compiled"] += 1; ch["compile_ms_total"] += compile_upload_ms
    return rec


def run_chain2(raw, core_items, allocs, plan, X, alpha, ctx, out, token_source, timeout_ms):
    t_start = time.monotonic(); x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes())
    for c in range(4):
        ch = core_items[c]["chain"]
        for sl in ch["slots"]: sl["upload_sig"] = None
        core_items[c]["upload_sig"] = None
    acc = {"h2d_ms": 0.0, "h2d_bytes": 0, "zero_tail_bytes": 0, "reuse": 0}
    compute_wall_ms = 0.0; card_us = 0.0; reset_ms = 0.0; post_ms = 0.0; d2h_ms = 0.0; d2h_bytes = 0
    records = []; task_outputs = {}; covered = {}; n_jobs = 0; n_chain_desc = 0; n_single_desc = 0
    queues = {c: [] for c in range(4)}
    for r in plan["rounds"]:
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; queues[int(task["core"])].append(tid)
    n_groups = max((len(q) + 1) // 2 for q in queues.values()) if queues else 0
    for g in range(n_groups):
        group = {}
        for c, q in queues.items():
            if 2 * g < len(q):
                group[c] = [q[2 * g]] + ([q[2 * g + 1]] if 2 * g + 1 < len(q) else [])
        # upload inputs for all tasks in group: pairs use chain slots 0/1;
        # an unpaired single task uses the baseline x_row/baseline descriptor.
        for c, tids in group.items():
            ci = core_items[c]; ch = ci["chain"]
            if len(tids) == 2:
                for si, tid in enumerate(tids):
                    task = plan["tasks"][tid]
                    _upload_task(raw, ch["slots"][si]["buf"], ch["slots"][si], X, task, x_sha, acc)
            else:
                task = plan["tasks"][tids[0]]
                _upload_task(raw, ci["bufs"]["x_row"], ci, X, task, x_sha, acc)
        # reset descriptors
        tokens_map = {}; desc_map = {}; t_r = time.monotonic()
        for c, tids in group.items():
            ci = core_items[c]
            if len(tids) == 2:
                ea = int(plan["tasks"][tids[0]]["expert"]); eb = int(plan["tasks"][tids[1]]["expert"])
                cd = _chain_get_desc(raw, core_items, allocs, c, ea, eb)
                db, meta = cd["desc"], cd["meta"]; n_chain_desc += 1
                tok = token_source.next(); tokens_map[(c, "pair")] = tok
                desc_map[c] = ("pair", db, meta, tids)
                MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
            else:
                tid = tids[0]; e = int(plan["tasks"][tid]["expert"])
                db = ci["desc_bufs"][e]; meta = ci["descriptor_meta"][e]; n_single_desc += 1
                tok = token_source.next(); tokens_map[(c, "single")] = tok
                desc_map[c] = ("single", db, meta, tids)
                MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=False, token=tok, dcache_maint=False)
        reset_ms += (time.monotonic() - t_r) * 1000.0
        active = sorted(group.keys()); pairs = [(c, desc_map[c][1]) for c in active]
        t_c = time.monotonic()
        jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
        compute_wall_ms += (time.monotonic() - t_c) * 1000.0; card_us += float(jr_d.card_elapsed_us)
        n_jobs += 1
        t_p = time.monotonic(); err = raw.read_err_event().hex()
        for c in active:
            kind, db, meta, tids = desc_map[c]
            tok = tokens_map[(c, kind)]
            hdr, blob = MC.read_descriptor_header_dma(raw, db)
            v = MC.validate_completion_header(hdr, expected_core=c, meta=meta, expected_token=tok)
            rec = {"kernel": "routed_chain2" if kind == "pair" else "routed", "request_id": ctx["request_id"],
                   "arm": "chain2", "core": c, "descriptor_M": M8,
                   "descriptor_kind": "chain2" if kind == "pair" else "single",
                   "covered_task_ids": list(tids),
                   "covered_tasks": [{"task_id": tid, "expert": int(plan["tasks"][tid]["expert"]),
                                      "block_index": int(plan["tasks"][tid]["block_index"]),
                                      "valid_rows": int(plan["tasks"][tid]["valid_rows"])} for tid in tids],
                   "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == tok),
                   "freshness_mode": "token_reset", "submission_token": tok, "pre_submit_header": None,
                   "post_submit_header": hdr, "completion_validation": v,
                   "job": {"submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                           "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us)},
                   "err_event_hex": err}
            records.append(rec)
            if not v["ok"] or err != "00" * 32:
                _write_json(out / f"failure_{ctx['request_id']}.json", {"record": rec, "raw": blob.hex()})
                raise RuntimeError(f"chain completion fail {ctx['request_id']} core{c} {kind}: {v['reasons']}")
            for tid in tids:
                if tid in covered: raise RuntimeError(f"chain duplicate coverage {tid}")
                covered[tid] = True
        post_ms += (time.monotonic() - t_p) * 1000.0
        t_d = time.monotonic()
        for c in active:
            ci = core_items[c]; kind, db, meta, tids = desc_map[c]
            rb0 = raw.dma_read(ci["bufs"]["F"].ep_paddr, M8 * HIDDEN * 2); d2h_bytes += len(rb0)
            arr0 = ME.unpack_compact16(rb0, M8, HIDDEN)
            task_outputs[tids[0]] = np.ascontiguousarray(arr0[:int(plan["tasks"][tids[0]]["valid_rows"])])
            if len(tids) == 2:
                rb1 = raw.dma_read(ci["chain"]["F1"].ep_paddr, M8 * HIDDEN * 2); d2h_bytes += len(rb1)
                arr1 = ME.unpack_compact16(rb1, M8, HIDDEN)
                task_outputs[tids[1]] = np.ascontiguousarray(arr1[:int(plan["tasks"][tids[1]]["valid_rows"])])
        d2h_ms += (time.monotonic() - t_d) * 1000.0
    if set(covered.keys()) != set(plan["tasks"].keys()):
        raise RuntimeError(f"chain coverage mismatch: missing {set(plan['tasks']) - set(covered)}")
    t_re = time.monotonic(); assembled = MD.assemble_slot_outputs(plan, task_outputs); slot_F = assembled["slot_F"]
    reorder_ms = (time.monotonic() - t_re) * 1000.0
    t_cb = time.monotonic(); Y = MD.combine_fp32(slot_F, alpha); combine_ms = (time.monotonic() - t_cb) * 1000.0
    if raw.read_err_event() != b"\x00" * 32: raise RuntimeError("err_event nonzero chain")
    cv = {"ok": True, "scope": "chain_pair_combined_header", "covered_tasks": len(covered),
          "expected_tasks": len(plan["tasks"]), "descriptors": len(records),
          "chain_descriptors": n_chain_desc, "single_descriptors": n_single_desc,
          "unique_tokens": len({r["submission_token"] for r in records})}
    return {"duration_ms": round((time.monotonic() - t_start) * 1000.0, 4), "h2d_ms": round(acc["h2d_ms"], 4),
            "h2d_bytes": acc["h2d_bytes"], "h2d_reuse_skips": acc["reuse"], "h2d_zero_tail_bytes": acc["zero_tail_bytes"],
            "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(card_us, 3),
            "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
            "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes, "reorder_ms": round(reorder_ms, 4),
            "combine_ms": round(combine_ms, 4), "round_count": len(plan["rounds"]), "job_count": n_jobs,
            "task_count": len(plan["tasks"]), "task_submission_count": len(plan["tasks"]),
            "descriptor_submission_count": len(records),
            "completion_validation": cv, "slot_F": slot_F, "Y_routed": Y, "records": records,
            "err_event_hex": raw.read_err_event().hex(),
            "descriptor_m_histogram": {"M8_chain2": n_chain_desc, "M8_single": n_single_desc}}


def verify_full_arm(arm, *, alpha, slot_F, Y_routed, shared_F, gate_logit, gate_sig, gated_shared, Y_actual,
                    route_data, budget):
    ro = budget["baseline_routed"]; red = budget["reduced_routed"]
    sh = budget["shared_cpu"]; gate = budget["gate_cpu"]; fus = budget["fusion"]
    shared_rep = MR.compare_tensors(shared_F, route_data["ref_shared_F"], float(sh["atol"]), float(sh["rtol"]))
    gate_rep = MR.compare_tensors(gate_sig, route_data["ref_gate_sig"], float(gate["atol"]), float(gate["rtol"]))
    gate_logit_rep = MR.compare_tensors(gate_logit, route_data["ref_gate_logit"], float(gate["atol"]), float(gate["rtol"]))
    gated_rep = MR.compare_tensors(gated_shared, route_data["ref_gated"], float(sh["atol"]) + float(gate["atol"]),
                                   float(sh["rtol"]) + float(gate["rtol"]))
    if arm == "dynreduce":
        routed_rep = MR.compare_tensors(Y_routed, route_data["ref_routed_Y"], float(red["atol"]), float(red["rtol"]))
        routed_info = {"ok": routed_rep["ok"], "max_abs": routed_rep["max_abs_error"],
                       "max_ratio": routed_rep["max_tolerance_ratio"], "exceeds": routed_rep["exceeds_count"],
                       "criterion": red["criterion"]}
        a64 = np.asarray(alpha, dtype=np.float64); ref_yr = np.asarray(route_data["ref_routed_Y"], dtype=np.float64)
        routed_env = float(red["atol"]) + float(red["rtol"]) * np.abs(ref_yr)
        routed_ok = routed_rep["ok"]
    else:
        F_atol = float(ro["atol"]); F_rtol = float(ro["rtol"])
        uverify = MD.verify_unfused_outputs(slot_F, route_data["ref_slot"], atol=F_atol, rtol=F_rtol)
        rfuse = MD.verify_fusion_with_ref_slots(Y_routed, slot_F, alpha, route_data["ref_routed_Y"],
                                                route_data["ref_slot"],
                                                fp32_vs_fp64_atol=float(fus["fp32_vs_fp64_device_outputs_atol"]),
                                                fp32_vs_fp64_rtol=float(fus["fp32_vs_fp64_device_outputs_rtol"]),
                                                expert_F_atol=F_atol, expert_F_rtol=F_rtol)
        routed_info = {"unfused": {"ok": uverify["ok"], "max_abs": uverify["max_abs_error"],
                                   "max_ratio": uverify["max_tolerance_ratio"], "exceeds": uverify["exceeds_count"]},
                       "fusion": {"ok": rfuse["ok"], "max_abs": rfuse["max_abs_error"],
                                  "max_ratio": rfuse["max_tolerance_ratio"], "exceeds": rfuse["exceeds_count"]}}
        a64 = np.asarray(alpha, dtype=np.float64); ref_slots64 = np.asarray(route_data["ref_slot"], dtype=np.float64)
        routed_env = np.sum(a64[:, :, None] * (F_atol + F_rtol * np.abs(ref_slots64)), axis=1)
        routed_ok = bool(uverify["ok"] and rfuse["ok"])
    s_act = np.asarray(gate_sig, dtype=np.float64); s_ref = np.asarray(route_data["ref_gate_sig"], dtype=np.float64)
    F_ref = np.asarray(route_data["ref_shared_F"], dtype=np.float64)
    shared_bound = np.abs(s_act) * (float(sh["atol"]) + float(sh["rtol"]) * np.abs(F_ref)) + \
                   np.abs(F_ref) * (float(gate["atol"]) + float(gate["rtol"]) * np.abs(s_ref))
    denom = routed_env + shared_bound
    Y64 = np.asarray(Y_actual, dtype=np.float64); ref64 = np.asarray(route_data["ref_Y"], dtype=np.float64)
    err = np.abs(Y64 - ref64); over = (~np.isfinite(Y64)) | (err > denom)
    ex = int(np.count_nonzero(over)); finite = bool(np.isfinite(Y64).all())
    first = None
    if ex:
        idx = tuple(int(x) for x in np.argwhere(over)[0])
        first = {"index": list(idx), "actual": float(Y64[idx]), "reference": float(ref64[idx]),
                 "abs_error": float(err[idx]), "limit": float(denom[idx])}
    final_rep = {"ok": bool(finite and ex == 0), "finite": finite, "exceeds_count": ex,
                 "first_exceed": first, "max_abs_error": float(err.max()) if err.size else 0.0,
                 "max_tolerance_ratio": float((err / np.maximum(denom, 1e-30)).max()) if err.size else 0.0,
                 "criterion": budget["final_Y"]["criterion"]}
    ok = bool(routed_ok and shared_rep["ok"] and gate_rep["ok"] and gate_logit_rep["ok"]
              and gated_rep["ok"] and final_rep["ok"])
    return {"ok": ok, "arm": arm,
            "routed": routed_info,
            "shared_F": {"ok": shared_rep["ok"], "max_abs": shared_rep.get("max_abs_error"),
                         "max_ratio": shared_rep.get("max_tolerance_ratio"), "exceeds": shared_rep.get("exceeds_count")},
            "gate_sigmoid": {"ok": gate_rep["ok"], "max_abs": gate_rep.get("max_abs_error"),
                             "max_ratio": gate_rep.get("max_tolerance_ratio"), "exceeds": gate_rep.get("exceeds_count")},
            "gate_logit": {"ok": gate_logit_rep["ok"], "max_abs": gate_logit_rep.get("max_abs_error"),
                           "max_ratio": gate_logit_rep.get("max_tolerance_ratio"), "exceeds": gate_logit_rep.get("exceeds_count")},
            "gated_shared": {"ok": gated_rep["ok"], "max_abs": gated_rep.get("max_abs_error"),
                             "max_ratio": gated_rep.get("max_tolerance_ratio"), "exceeds": gated_rep.get("exceeds_count")},
            "final_Y": final_rep}


def execute_full_arm(raw, core_items, allocs, sw, W32, route_data, arm, budget, ctx, out, token_source, timeout_ms):
    X = route_data["X"]; t0 = time.monotonic()
    t_r = time.monotonic(); ind = RT.independent_router_fp32(X, W32); router_ms = (time.monotonic() - t_r) * 1000.0
    t_d = time.monotonic(); plan = MD.dispatch_plan(X, ind["ids"], ind["alpha"], resident_by_core=MB.FULL_RESIDENT_BY_CORE)
    dispatch_ms = (time.monotonic() - t_d) * 1000.0
    rctx = dict(ctx); rctx["request_id"] = f"{ctx['request_id']}__{arm}"; rctx["variant"] = arm
    if arm == "baseline":
        routed = SL.run_routed_device_fast(raw, core_items, plan, X, ind["alpha"], rctx, out,
                                           timeout_ms=timeout_ms, completion_mode="token", token_source=token_source, m4_bucket=False)
    elif arm == "unbatched":
        routed = run_unbatched(raw, core_items, plan, X, ind["alpha"], rctx, out, token_source, timeout_ms)
    elif arm == "m4_bucket":
        routed = run_m4_bucket(raw, core_items, plan, X, ind["alpha"], rctx, out, token_source, timeout_ms)
    elif arm == "dynreduce":
        routed = run_dynreduce(raw, core_items, plan, X, ind["alpha"], rctx, out, token_source, timeout_ms)
    elif arm == "chain2":
        routed = run_chain2(raw, core_items, allocs, plan, X, ind["alpha"], rctx, out, token_source, timeout_ms)
    else:
        raise ValueError(arm)
    t_s = time.monotonic(); shared_F = SL.shared_ffn_runtime_cpu(X, sw); shared_ffn_ms = (time.monotonic() - t_s) * 1000.0
    t_g = time.monotonic(); gate = SL.shared_gate_cpu(X, sw["gate_w32"]); gate_ms = (time.monotonic() - t_g) * 1000.0
    t_m = time.monotonic(); gated = (gate["gate_sigmoid"] * shared_F).astype(np.float32)
    Y_actual = (routed["Y_routed"] + gated).astype(np.float32); final_ms = (time.monotonic() - t_m) * 1000.0
    t1 = time.monotonic(); total_ms = (t1 - t0) * 1000.0
    # verification outside timer
    ver = verify_full_arm(arm, alpha=ind["alpha"], slot_F=routed.get("slot_F"), Y_routed=routed["Y_routed"],
                          shared_F=shared_F, gate_logit=gate["gate_logit"], gate_sig=gate["gate_sigmoid"],
                          gated_shared=gated, Y_actual=Y_actual, route_data=route_data, budget=budget)
    logits_rep = MR.compare_tensors(ind["logits"], route_data["torch_logits"],
                                    budget["router"]["logits"]["atol"], budget["router"]["logits"]["rtol"])
    probs_rep = MR.compare_tensors(ind["probs"], route_data["torch_probs"],
                                   budget["router"]["probs"]["atol"], budget["router"]["probs"]["rtol"])
    alpha_rep = MR.compare_tensors(ind["alpha"], route_data["torch_alpha"],
                                   budget["router"]["top8_weights"]["atol"], budget["router"]["top8_weights"]["rtol"])
    ids_exact = bool(np.array_equal(ind["ids"], route_data["torch_ids"]))
    router_ok = bool(ids_exact and logits_rep["ok"] and probs_rep["ok"] and alpha_rep["ok"])
    if not ver["ok"] or not router_ok:
        _write_json(out / f"failure_{ctx['request_id']}__{arm}_verify.json",
                    {"ctx": rctx, "verification": ver, "router_ok": router_ok,
                     "ids_exact": ids_exact, "logits": logits_rep, "probs": probs_rep, "alpha": alpha_rep})
        raise RuntimeError(f"ablation verify fail {ctx['request_id']} {arm} ver={ver['ok']} router={router_ok}")
    clean_routed = {k: v for k, v in routed.items() if k not in ("slot_F", "Y_routed", "records")}
    rec = {"arm": arm, "request_id": ctx["request_id"], "route": ctx.get("route"), "T": int(X.shape[0]),
           "total_ms": round(total_ms, 4),
           "timing_breakdown_ms": {"router_cpu": round(router_ms, 4), "dispatch_cpu": round(dispatch_ms, 4),
                                   "routed_device": routed["duration_ms"], "shared_branch": round(shared_ffn_ms + gate_ms, 4),
                                   "final_gate_mul_add_cpu": round(final_ms, 4)},
           "routed": clean_routed, "shared": {"execution_location": "host_cpu", "shared_ffn_ms": round(shared_ffn_ms, 4),
                                               "gate_ms": round(gate_ms, 4), "duration_ms": round(shared_ffn_ms + gate_ms, 4)},
           "router_alignment": {"ids_exact": ids_exact, "logits_max_abs": logits_rep["max_abs_error"],
                                "logits_max_ratio": logits_rep["max_tolerance_ratio"],
                                "probs_max_abs": probs_rep["max_abs_error"], "alpha_max_abs": alpha_rep["max_abs_error"],
                                "router_ok": router_ok},
           "verification": ver, "Y_sha256": _sha(np.ascontiguousarray(Y_actual, dtype="<f4").tobytes()),
           "effective_tokens_per_s": float(X.shape[0] / (total_ms / 1000.0)) if total_ms > 0 else None}
    return rec, routed["records"]


def run(args):
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    b2 = Path(args.b2_root).resolve()
    prep_dir = json.loads((ABL_ROOT / "ablation_prepare.json").read_text())
    budget = prep_dir["budget"]
    prep_manifest = json.loads((b2 / "prepare_manifest.json").read_text())
    stage_manifest = json.loads((b2 / "stage_e_prepare_manifest.json").read_text())
    routes = args.routes.split(",") if args.routes else ROUTES_DEFAULT.split(",")
    arms = args.arms.split(",") if args.arms else list(ARMS_ALL)
    result = {"schema": "rk1828-moe-ablation-run-v1", "routes": routes, "arms_vs_baseline": arms,
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "warmup": int(args.warmup), "pairs": int(args.pairs), "ok": False,
              "timer_contract": "single host monotonic total_ms from before online Router to after final add; verification and JSONL writes outside; per-task completion checks inside"}
    raw = None; allocs = {}; used0 = None; hb = ha = None; completion_fh = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="moe_ablation")
        raw.open(); ping0 = raw.ping(); used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        if raw.read_err_event() != b"\x00" * 32: raise RuntimeError("non-zero err_event before ablation")
        t_setup0 = time.monotonic()
        core_items, allocs, setup = MB.setup_resident_session(raw, b2, stage_manifest, do_weight_readback=False,
                                                              shared_weights=None, m4_bucket=False)
        result["base_setup"] = setup
        setup_extra = {"m4": {"count": 0, "compile_upload_ms": 0.0, "branch_audit_ok": True},
                       "reduced": {"count": 0, "compile_upload_ms": 0.0, "branch_audit_ok": True}}
        # extra buffers per core
        t0 = time.monotonic()
        for c in range(4):
            m4_x = _alloc(raw, c, f"c{c}_m4_x_row", 32768, allocs, zero=True)
            red_x = _alloc(raw, c, f"c{c}_red_x_row", 32768, allocs, zero=True)
            P = _alloc(raw, c, f"c{c}_P", int(args.max_t * HIDDEN * 2), allocs, zero=True)
            rowmap = _alloc(raw, c, "rowmap", 512, allocs, zero=True)
            x0 = _alloc(raw, c, f"c{c}_chain_x0", 32768, allocs, zero=True)
            x1 = _alloc(raw, c, f"c{c}_chain_x1", 32768, allocs, zero=True)
            F1 = _alloc(raw, c, f"c{c}_chain_F1", 32768, allocs, zero=True)
            core_items[c]["m4"] = {"buf": m4_x, "descs": {}, "metas": {}, "upload_sig": None, "tainted_rows": 0}
            core_items[c]["red"] = {"buf": red_x, "descs": {}, "metas": {}, "P": P, "rowmap": rowmap,
                                    "upload_sig": None, "tainted_rows": 0}
            core_items[c]["chain"] = {"slots": [{"buf": x0, "upload_sig": None, "tainted_rows": 0},
                                                {"buf": x1, "upload_sig": None, "tainted_rows": 0}],
                                      "F1": F1, "cache": {}, "compile_ms_total": 0.0, "pairs_compiled": 0}
        result["extra_alloc_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        # compile M4 descriptors
        t_m4 = time.monotonic()
        for c in range(4):
            ci = core_items[c]
            for e in range(64 * c, 64 * (c + 1)):
                img, meta = _compile_m4(ci["scratch"], ci["weights"][e]["addrs"],
                                        ci["m4"]["buf"].local_addr, ci["scratch"]["F"])
                dsize = ((len(img) + 255) // 256) * 256
                db = _alloc(raw, c, f"m4_desc_e{e}", dsize, allocs, zero=True)
                audit = ML._branch_audit(img, int(db.local_addr))
                if not audit["ok"]: raise RuntimeError(f"M4 branch audit fail core{c} e{e}: {audit}")
                raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                ci["m4"]["descs"][e] = db; ci["m4"]["metas"][e] = meta; setup_extra["m4"]["count"] += 1
        setup_extra["m4"]["compile_upload_ms"] = round((time.monotonic() - t_m4) * 1000.0, 3)
        # compile reduced descriptors
        t_red = time.monotonic()
        for c in range(4):
            ci = core_items[c]
            for e in range(64 * c, 64 * (c + 1)):
                img, meta = _compile_reduced(ci["scratch"], ci["weights"][e]["addrs"],
                                             ci["red"]["buf"].local_addr, ci["scratch"]["F"],
                                             ci["red"]["P"].local_addr, ci["red"]["rowmap"].local_addr)
                dsize = ((len(img) + 255) // 256) * 256
                db = _alloc(raw, c, f"red_desc_e{e}", dsize, allocs, zero=True)
                audit = ML._branch_audit(img, int(db.local_addr))
                if not audit["ok"]: raise RuntimeError(f"reduced branch audit fail core{c} e{e}: {audit}")
                raw.dma_write(db.ep_paddr, img); raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                ci["red"]["descs"][e] = db; ci["red"]["metas"][e] = meta; setup_extra["reduced"]["count"] += 1
        setup_extra["reduced"]["compile_upload_ms"] = round((time.monotonic() - t_red) * 1000.0, 3)
        result["setup"] = {"outer_ms": round((time.monotonic() - t_setup0) * 1000.0, 3),
                           "base_m8_setup": setup, "extra": setup_extra}
        sw = SL.load_shared_weights(b2)
        W32, wmeta = MB._load_router_weight(b2)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"]}
        route_data = {rn: SL._load_sublayer_route(b2, rn) for rn in routes}
        # optional hash checks all weights
        hc = MB.verify_all_weights_hashes(b2, stage_manifest)
        result["routed_weights_hash_check"] = hc
        if not hc["ok"]: raise RuntimeError("routed weight hash check failed")
        completion_path = out / "completion_records.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        token_source = MC.SubmissionTokenSource()
        routes_out = {}
        for rn in routes:
            rd = route_data[rn]
            route_out = {"T": int(rd["X"].shape[0]), "arms": {}}
            # chain cold prewarm if chain arm and route in selected chain routes? handle for all routes selected
            if "chain2" in arms:
                # prewarm chain requests until pair cache populated? one request with all pairs triggers compile of all used pairs
                pre_pairs = sum(core_items[c]["chain"]["pairs_compiled"] for c in range(4))
                pre_compile_ms = sum(core_items[c]["chain"]["compile_ms_total"] for c in range(4))
                t_cold = time.monotonic()
                ctx = {"session_id": "ablation", "request_id": f"cold_{rn}_chain2", "route": rn, "group": "cold", "variant": "chain2"}
                rec_cold, recs = execute_full_arm(raw, core_items, allocs, sw, W32, rd, "chain2", budget, ctx, out,
                                                  token_source, args.timeout_ms)
                for rr in recs:
                    row = dict(rr); row["session_id"] = "ablation"; row["group"] = "cold"; MB._append_jsonl(completion_fh, row)
                route_out["chain_cache_cold"] = {
                    "request_total_ms": rec_cold["total_ms"],
                    "cold_lifetime_ms": round((time.monotonic() - t_cold) * 1000.0, 3),
                    "pairs_compiled_cumulative": sum(core_items[c]["chain"]["pairs_compiled"] for c in range(4)),
                    "new_pairs_compiled": sum(core_items[c]["chain"]["pairs_compiled"] for c in range(4)) - pre_pairs,
                    "compile_upload_ms_total_cumulative": round(sum(core_items[c]["chain"]["compile_ms_total"] for c in range(4)), 3),
                    "route_compile_upload_ms": round(sum(core_items[c]["chain"]["compile_ms_total"] for c in range(4)) - pre_compile_ms, 3),
                    "descriptor_cache_pairs": {str(c): len(core_items[c]["chain"]["cache"]) for c in range(4)},
                }
                print(f"chain cache cold {rn}: {route_out['chain_cache_cold']}", flush=True)
            for arm in arms:
                # warmup pairs
                for w in range(int(args.warmup)):
                    order = ("baseline", arm) if w % 2 == 0 else (arm, "baseline")
                    for var in order:
                        ctx = {"session_id": "ablation", "request_id": f"w{w}_{rn}_{var}",
                               "route": rn, "group": "warmup", "variant": var}
                        rec, recs = execute_full_arm(raw, core_items, allocs, sw, W32, rd, var, budget, ctx, out,
                                                     token_source, args.timeout_ms)
                        for rr in recs:
                            row = dict(rr); row["session_id"] = "ablation"; row["variant"] = var
                            row["group"] = f"warmup_{w}"; MB._append_jsonl(completion_fh, row)
                pairs = []
                for p in range(int(args.pairs)):
                    order = ("baseline", arm) if p % 2 == 0 else (arm, "baseline")
                    pair = {"pair": p, "order": list(order)}
                    for var in order:
                        ctx = {"session_id": "ablation", "request_id": f"p{p:02d}_{rn}_{var}",
                               "route": rn, "group": f"pair_{p:02d}", "variant": var}
                        rec, recs = execute_full_arm(raw, core_items, allocs, sw, W32, rd, var, budget, ctx, out,
                                                     token_source, args.timeout_ms)
                        for rr in recs:
                            row = dict(rr); row["session_id"] = "ablation"; row["variant"] = var
                            row["group"] = f"pair_{p:02d}"; MB._append_jsonl(completion_fh, row)
                        pair[var] = rec
                    pair["diff_baseline_minus_arm_ms"] = round(pair["baseline"]["total_ms"] - pair[arm]["total_ms"], 4)
                    pair["Y_hash_identical"] = pair["baseline"]["Y_sha256"] == pair[arm]["Y_sha256"]
                    pairs.append(pair)
                    if (p + 1) == int(args.pairs):
                        print(f"ablation {rn} {arm} pairs={args.pairs} done", flush=True)
                # summaries
                summ = {}
                for var in ("baseline", arm):
                    ss = [p[var] for p in pairs]
                    bt = {k: _stats([s["timing_breakdown_ms"][k] for s in ss]) for k in
                          ("router_cpu", "dispatch_cpu", "routed_device", "shared_branch", "final_gate_mul_add_cpu")}
                    rdkeys = ("duration_ms", "h2d_ms", "h2d_bytes", "compute_wall_ms", "compute_card_us_sum",
                              "completion_reset_ms", "completion_postcheck_ms", "d2h_ms", "d2h_bytes",
                              "reorder_ms", "combine_ms", "round_count", "job_count", "task_submission_count")
                    rds = {k: _stats([s["routed"][k] for s in ss]) for k in rdkeys if k in ss[0]["routed"]}
                    # byte fields are constant; keep sorted sets
                    for kb in ("h2d_bytes", "d2h_bytes"):
                        if kb in ss[0]["routed"]:
                            rds[kb] = sorted({s["routed"][kb] for s in ss})
                    summ[var] = {"total_ms": _stats([s["total_ms"] for s in ss]),
                                 "timing_breakdown_ms": bt,
                                 "effective_tokens_per_s": _stats([s["effective_tokens_per_s"] for s in ss]),
                                 "routed": rds,
                                 "verification_all_ok": all(s["verification"]["ok"] for s in ss),
                                 "router_all_ok": all(s["router_alignment"]["router_ok"] for s in ss),
                                 "max_final_Y_ratio": max(s["verification"]["final_Y"]["max_tolerance_ratio"] for s in ss),
                                 "hashes": sorted({s["Y_sha256"] for s in ss})}
                diffs = [p["diff_baseline_minus_arm_ms"] for p in pairs]
                summ["paired_diff_baseline_minus_arm_ms"] = _stats(diffs)
                summ["arm_faster_pairs"] = int(sum(1 for d in diffs if d > 0))
                summ["Y_hash_identical_pairs"] = int(sum(1 for p in pairs if p["Y_hash_identical"]))
                summ["all_checks_ok"] = bool(summ["baseline"]["verification_all_ok"] and summ[arm]["verification_all_ok"]
                                             and summ["baseline"]["router_all_ok"] and summ[arm]["router_all_ok"])
                if not summ["all_checks_ok"]:
                    raise RuntimeError(f"ablation checks failed {rn} {arm}")
                route_out["arms"][arm] = {"summary": summ, "pairs": pairs,
                                           "chain_cache_after": {
                                               "pairs_compiled": sum(core_items[c]["chain"]["pairs_compiled"] for c in range(4)),
                                               "compile_upload_ms_total": round(sum(core_items[c]["chain"]["compile_ms_total"] for c in range(4)), 3),
                                               "descriptors_in_cache": {str(c): len(core_items[c]["chain"]["cache"]) for c in range(4)}} if arm == "chain2" else None}
                print(f"ablation {rn} {arm} baseline_p50={summ['baseline']['total_ms']['p50']:.3f} "
                      f"arm_p50={summ[arm]['total_ms']['p50']:.3f} diff_p50={summ['paired_diff_baseline_minus_arm_ms']['p50']:.3f} "
                      f"faster={summ['arm_faster_pairs']}/{args.pairs}", flush=True)
            routes_out[rn] = route_out
        completion_fh.close(); completion_fh = None
        result["routes_out"] = routes_out
        result["completion_records"] = {"path": "completion_records.jsonl",
                                        "bytes": completion_path.stat().st_size,
                                        "sha256": _sha_file(completion_path),
                                        "line_count": sum(1 for _ in open(completion_path, "rb"))}
        result["chain_cache_final"] = {str(c): {"pairs": len(core_items[c]["chain"]["cache"]),
                                                "compile_ms_total": round(core_items[c]["chain"]["compile_ms_total"], 3)}
                                       for c in range(4)}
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
                      "exception": (result.get("exception") or {}).get("message")}, indent=2)[:1800])
    return 0 if result.get("ok") else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare"); pp.add_argument("--root", type=Path, default=ABL_ROOT)
    rp = sub.add_parser("run"); rp.add_argument("--root", type=Path, default=ABL_ROOT)
    rp.add_argument("--b2-root", type=Path, default=B2_ROOT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--routes", default=ROUTES_DEFAULT)
    rp.add_argument("--arms", default=",".join(ARMS_ALL))
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--pairs", type=int, default=15)
    rp.add_argument("--max-t", type=int, default=128)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        p = prepare(a.root); print(json.dumps({"ok": True, "budget": p["budget"]["schema"], "routes": list(p["routes"])}, indent=2)); return 0
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
