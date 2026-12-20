#!/usr/bin/env python3
"""Parameterized 2-expert chained descriptors with per-expert completion markers.

One generic descriptor image per core and per physical-M pair (M4/M4, M4/M8,
M8/M4, M8/M8) replaces per-expert-pair compilation.  Dynamic weight and input
local addresses are read from unused bytes +0x1c..+0x3b of the RV32 boot header
(the first 64 B of every descriptor are cleaned/invalidated by RAW_SUBMIT).
After each expert stage the descriptor stores an independent completion marker
record (completed_ops, polls_done, submission token, magic, core_id_seen) in a
per-core DRAM marker buffer, so each logical task has its own proof of stage
completion and freshness.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

import rk1828_moe_completion as MC
import rk1828_moe_dispatch as MD
import rk1828_moe_expert as ME
import rk1828_raw_device as RD

HIDDEN = 2048
M4 = 4
M8 = 8
M_PAD = M8

PARAM_TABLE_DWORDS = 8
PARAM_TABLE_OFFSETS = (0, 4, 8, 12, 16, 20, 24, 28)
PARAM_TABLE_BYTES = PARAM_TABLE_DWORDS * 4
MARKER_STRIDE = 32
MARKER_TOTAL_BYTES = 64
CHAIN_SHAPES = ((4, 4), (4, 8), (8, 4), (8, 8))

# Distinct placeholder local addresses replaced by w_header table loads.
_SENT_WG = 0x3F000010
_SENT_WU = 0x3F000020
_SENT_WD = 0x3F000030
_SENT_X = 0x3F000040

_SINGLE_STAGE_OP_COUNT = 1094
_SINGLE_STAGE_POLLS = 8
_CHAIN_OP_COUNT = 2175
_CHAIN_POLLS = 16


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _failure(out: Path, ctx: dict, stage: str, extra: dict) -> None:
    _write_json(out / f"failure_scene_{ctx.get('request_id', 'unknown')}_{ctx.get('variant', 'x')}.json",
                {"context": ctx, "stage": stage, **extra})


def branch_audit(img: bytes, base_local: int) -> dict:
    code_len = struct.unpack_from("<4I", img, 0x60)[1]
    controls = 0
    bad = []
    for off in range(0x100, 0x100 + code_len, 4):
        word = struct.unpack_from("<I", img, off)[0]
        if (word & 0x7F) in (0x63, 0x67, 0x6F):
            controls += 1
            if off % 512 in (0xFC, 0x1FC):
                bad.append(hex(off))
            if (int(base_local) + off) % 512 in (0xFC, 0x1FC):
                bad.append("abs:" + hex(int(base_local) + off))
    return {"control_count": controls, "bad": bad, "ok": not bad, "code_len": code_len}


def _parameterize_stage(events: list[dict], offsets: dict[str, int],
                        param_table_local: int) -> list[dict]:
    """Replace stage weight/x_row absolute writes with per-core parameter-table loads."""
    placeholder_to_role = {
        _SENT_WG: "Wg",
        _SENT_WU: "Wu",
        _SENT_WD: "Wd",
        _SENT_X: "x_row",
    }
    out: list[dict] = []
    seen_roles: set[str] = set()
    for ev in events:
        if ev.get("kind") == "w" and int(ev.get("addr", 0)) in (0xFFF01070, 0xFFF05054):
            val = int(ev.get("value", 0)) & 0xFFFFFFFF
            if val in placeholder_to_role:
                addr = int(ev["addr"])
                role = placeholder_to_role[val]
                if addr == 0xFFF01070 and role == "x_row":
                    raise RuntimeError("unexpected x_row placeholder in weight slot")
                if addr == 0xFFF05054 and role != "x_row":
                    raise RuntimeError("unexpected weight placeholder in x_row slot")
                out.append({"kind": "w_table", "addr": addr,
                            "table_local": int(param_table_local),
                            "offset": int(offsets[role])})
                seen_roles.add(role)
                continue
        out.append(dict(ev))
    missing = {"Wg", "Wu", "Wd", "x_row"} - seen_roles
    if missing:
        raise RuntimeError(f"missing parameterized stage roles: {sorted(missing)}")
    return out


def build_chain_events(scratch: dict, *, f0_local: int, f1_local: int, marker_local: int,
                       param_table_local: int, M0: int = M8, M1: int = M8) -> list[dict]:
    base0 = dict(scratch)
    base0.update({"F": int(f0_local), "Wg": _SENT_WG, "Wu": _SENT_WU, "Wd": _SENT_WD,
                  "x_row": _SENT_X})
    ev0, _ = ME.plan_buffers_and_events("full", base0, M=int(M0))
    ev0p = _parameterize_stage(ev0, {"Wg": 0, "Wu": 4, "Wd": 8, "x_row": 12},
                               int(param_table_local))
    base1 = dict(scratch)
    base1.update({"F": int(f1_local), "Wg": _SENT_WG, "Wu": _SENT_WU, "Wd": _SENT_WD,
                  "x_row": _SENT_X})
    ev1, _ = ME.plan_buffers_and_events("full", base1, M=int(M1))
    ev1p = _parameterize_stage(ev1, {"Wg": 16, "Wu": 20, "Wd": 24, "x_row": 28},
                               int(param_table_local))
    return (ev0p + [{"kind": "marker", "addr": int(marker_local), "offset": 0}] +
            ev1p + [{"kind": "marker", "addr": int(marker_local), "offset": MARKER_STRIDE}])


def compile_chain_descriptor(scratch: dict, *, f0_local: int, f1_local: int,
                             marker_local: int, param_table_local: int,
                             M0: int = M8, M1: int = M8) -> tuple[bytes, dict]:
    events = build_chain_events(scratch, f0_local=f0_local, f1_local=f1_local,
                                marker_local=marker_local,
                                param_table_local=param_table_local, M0=M0, M1=M1)
    meta_out: dict = {}
    img = RD.compile_events_to_l1(
        events,
        prepend_init_prefix=True,
        append_final_poll=False,
        poll_limit=25_000_000,
        avoid_branch_512b_end=True,
        metadata_out=meta_out,
    )
    meta = MC.descriptor_meta_from_image(img)
    if int(meta["op_count"]) != _CHAIN_OP_COUNT or int(meta["expected_polls"]) != _CHAIN_POLLS:
        raise RuntimeError(f"chain descriptor unexpected meta {meta}")
    exp = meta_out.get("marker_expected") or []
    if len(exp) != 2:
        raise RuntimeError(f"chain descriptor expected 2 markers, got {exp}")
    if [int(x["completed_ops"]) for x in exp] != [_SINGLE_STAGE_OP_COUNT, _CHAIN_OP_COUNT]:
        raise RuntimeError(f"chain marker completed_ops expectations unexpected: {exp}")
    if [int(x["polls_done"]) for x in exp] != [_SINGLE_STAGE_POLLS, _CHAIN_POLLS]:
        raise RuntimeError(f"chain marker polls expectations unexpected: {exp}")
    meta = dict(meta)
    meta.update({
        "descriptor_kind": "chain2_param",
        "M_pair": [int(M0), int(M1)],
        "marker_expected": exp,
        "param_table_offsets": list(PARAM_TABLE_OFFSETS),
        "param_table_bytes": PARAM_TABLE_BYTES,
        "param_table_local": int(param_table_local),
        "events_len": len(events),
    })
    return img, meta


def setup_chain_session(raw, core_items: dict, *, alloc_fn, shapes=CHAIN_SHAPES) -> dict:
    """Allocate slots/F1/marker buffers and compile generic chain descriptors per core."""
    t_all = time.monotonic()
    total_bytes = 0
    total_ms = 0.0
    desc_count = 0
    per_core = {}
    for core in range(4):
        ci = core_items[core]
        t0 = time.monotonic()
        x0 = alloc_fn(core, "chain_x0", 32768, "scratch")
        x1 = alloc_fn(core, "chain_x1", 32768, "scratch")
        f1 = alloc_fn(core, "chain_F1", 32768, "scratch")
        marker = alloc_fn(core, "chain_marker", 256, "scratch")
        param = alloc_fn(core, "chain_params", 256, "scratch")
        slots = [
            {"buf": x0, "upload_sig": None, "tainted_rows": 0, "local": int(x0.local_addr)},
            {"buf": x1, "upload_sig": None, "tainted_rows": 0, "local": int(x1.local_addr)},
        ]
        descriptors = {}
        core_ms = 0.0
        core_bytes = 0
        for ma, mb in shapes:
            tc = time.monotonic()
            img, meta = compile_chain_descriptor(
                ci["scratch"],
                f0_local=int(ci["scratch"]["F"]),
                f1_local=int(f1.local_addr),
                marker_local=int(marker.local_addr),
                param_table_local=int(param.local_addr),
                M0=int(ma), M1=int(mb),
            )
            dsize = ((len(img) + 255) // 256) * 256
            db = alloc_fn(core, f"chain_desc_M{ma}{mb}", dsize, "descriptor")
            audit = branch_audit(img, int(db.local_addr))
            if not audit["ok"]:
                raise RuntimeError(f"chain branch audit fail core{core} M{ma}M{mb}: {audit}")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            descriptors[(int(ma), int(mb))] = {
                "desc": db,
                "meta": meta,
                "sha256": _sha(img),
                "bytes": len(img),
                "branch_audit": audit,
            }
            core_ms += (time.monotonic() - tc) * 1000.0
            core_bytes += len(img)
            desc_count += 1
        ci["chain"] = {
            "slots": slots,
            "F1": f1,
            "marker": marker,
            "marker_bytes": 256,
            "param": param,
            "param_bytes": 256,
            "param_local": int(param.local_addr),
            "param_ep": int(param.ep_paddr),
            "descriptors": descriptors,
            "compile_ms_total": core_ms,
            "compile_upload_bytes": core_bytes,
            "F1_local": int(f1.local_addr),
            "F1_ep": int(f1.ep_paddr),
            "marker_local": int(marker.local_addr),
            "marker_ep": int(marker.ep_paddr),
            "setup_ms": round((time.monotonic() - t0) * 1000.0, 3),
        }
        total_ms += core_ms
        total_bytes += core_bytes
        per_core[str(core)] = {
            "descriptors": len(descriptors),
            "compile_upload_ms": round(core_ms, 3),
            "descriptor_bytes": core_bytes,
            "descriptor_local": {f"M{ma}M{mb}": hex(int(d["desc"].local_addr))
                                 for (ma, mb), d in descriptors.items()},
            "descriptor_sha256": {f"M{ma}M{mb}": d["sha256"] for (ma, mb), d in descriptors.items()},
            "branch_audit_all_ok": all(d["branch_audit"]["ok"] for d in descriptors.values()),
            "slots_local": [hex(s["local"]) for s in slots],
            "F1_local": hex(int(f1.local_addr)),
            "marker_local": hex(int(marker.local_addr)),
            "param_table_local": hex(int(param.local_addr)),
        }
    return {
        "chain_descriptor_count": desc_count,
        "chain_descriptor_bytes": total_bytes,
        "chain_compile_upload_ms": round(total_ms, 3),
        "chain_setup_outer_ms": round((time.monotonic() - t_all) * 1000.0, 3),
        "chain_per_core": per_core,
        "chain_cold_pair_compile_count": 0,
        "chain_descriptor_families": [f"M{ma}M{mb}" for ma, mb in shapes],
    }


def pack_chain_header_params(core_items: dict, core: int, ea: int, eb: int,
                             x0_local: int, x1_local: int) -> tuple[list[int], bytes]:
    weights = core_items[int(core)]["weights"]
    if int(ea) not in weights or int(eb) not in weights:
        raise RuntimeError(f"chain experts {ea},{eb} not resident on core {core}")
    wa = weights[int(ea)]["addrs"]
    wb = weights[int(eb)]["addrs"]
    # Table layout must match build_chain_events stage offsets:
    # stage A {0,4,8,12} = WgA,WuA,WdA,xA; stage B {16,20,24,28} = WgB,WuB,WdB,xB.
    vals = [int(wa["Wg"]) & 0xFFFFFFFF, int(wa["Wu"]) & 0xFFFFFFFF, int(wa["Wd"]) & 0xFFFFFFFF,
            int(x0_local) & 0xFFFFFFFF,
            int(wb["Wg"]) & 0xFFFFFFFF, int(wb["Wu"]) & 0xFFFFFFFF, int(wb["Wd"]) & 0xFFFFFFFF,
            int(x1_local) & 0xFFFFFFFF]
    return vals, struct.pack("<8I", *vals)


def write_chain_params(raw, param_buf, blob: bytes, *, use_inline_write: bool = False) -> dict:
    """Write 8 u32 dynamic addresses for the RV32 descriptor.

    Default is plain host eDMA write (no extra dcache_maint RPC).  Device probe
    chain_diag5 confirmed that the RV32 scalar loads observe both first writes and
    subsequent dma_write-only updates (~7.4 us/call vs ~169 us/call for inline_write).
    """
    if len(blob) != PARAM_TABLE_BYTES:
        raise ValueError(f"chain parameter blob must be {PARAM_TABLE_BYTES} B, got {len(blob)}")
    ep = param_buf.ep_paddr if hasattr(param_buf, "ep_paddr") else int(param_buf)
    if use_inline_write:
        raw.inline_write(param_buf, blob)
        mode = "inline_write_dcache_clean_inv"
    else:
        raw.dma_write(ep, blob)
        mode = "dma_write_only"
    return {"offset": 0, "bytes": len(blob), "sha256": _sha(blob), "write_mode": mode}


def _upload_task(raw, buf, state: dict, X: np.ndarray, task: dict, x_sha: str, acc: dict) -> None:
    tokens = tuple(int(r["token"]) for r in task["rows"])
    k = int(task["valid_rows"])
    sig = (x_sha, tokens)
    if state["upload_sig"] == sig:
        acc["reuse"] += 1
        return
    t0 = time.monotonic()
    rows_bytes = np.ascontiguousarray(X[list(tokens)], dtype="<f2").tobytes(order="C")
    raw.dma_write(buf.ep_paddr, rows_bytes)
    acc["h2d_bytes"] += len(rows_bytes)
    if int(state["tainted_rows"]) > k:
        n = int(state["tainted_rows"]) - k
        zeros = np.zeros((n, HIDDEN), dtype=np.float16).tobytes(order="C")
        raw.dma_write(buf.ep_paddr, zeros, offset=k * HIDDEN * 2)
        acc["h2d_bytes"] += n * HIDDEN * 2
        acc["zero_tail_bytes"] += n * HIDDEN * 2
    state["tainted_rows"] = k
    state["upload_sig"] = sig
    acc["h2d_ms"] += (time.monotonic() - t0) * 1000.0


def run_chain_device_fast(raw, core_items: dict, plan: dict, X: np.ndarray, alpha: np.ndarray,
                          ctx: dict, out: Path, *, timeout_ms: int = 4000,
                          token_source: MC.SubmissionTokenSource | None = None,
                          m4_bucket: bool = True,
                          session_state: dict | None = None) -> dict:
    """Execute routed expert plan with parameterized chain2 descriptors and M4/M8 bucket.

    Pairs consecutive tasks per core into one descriptor; unpaired tasks use the
    ordinary single-expert M4/M8 descriptor.  Every pair checks both the combined
    descriptor header and two independent per-expert marker records.
    """
    t_start = time.monotonic()
    if token_source is None:
        raise RuntimeError("chain execution requires token_source")
    x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes(order="C"))
    for c in range(4):
        ci = core_items[c]
        if "chain" not in ci:
            raise RuntimeError(f"core {c} chain session not initialized")
        if m4_bucket and "m4" not in ci:
            raise RuntimeError("m4_bucket=True requires M4 descriptors in core_items")
        for sl in ci["chain"]["slots"]:
            sl["upload_sig"] = None
        ci["upload_sig"] = None
        if "m4" in ci:
            ci["m4"]["upload_sig"] = None
    acc = {"h2d_ms": 0.0, "h2d_bytes": 0, "zero_tail_bytes": 0, "reuse": 0}
    compute_wall_ms = 0.0
    card_us = 0.0
    reset_ms = 0.0
    param_write_ms = 0.0
    marker_reset_ms = 0.0
    post_ms = 0.0
    val_ms = 0.0
    d2h_ms = 0.0
    d2h_bytes = 0
    records: list[dict] = []
    task_outputs: dict[int, np.ndarray] = {}
    hist = {"M4": 0, "M8": 0, "M4_chain2": 0, "M8_chain2": 0}
    n_jobs = 0
    n_pairs = 0
    n_singles = 0
    queues: dict[int, list[int]] = {c: [] for c in range(4)}
    for r in plan["rounds"]:
        for tid in r["tasks"]:
            task = plan["tasks"][tid]
            queues[int(task["core"])].append(tid)
    n_groups = max(((len(q) + 1) // 2 for q in queues.values()), default=0)
    for g in range(n_groups):
        group: dict[int, list[int]] = {}
        for c, q in queues.items():
            if 2 * g < len(q):
                tids = [q[2 * g]]
                if 2 * g + 1 < len(q):
                    tids.append(q[2 * g + 1])
                group[c] = tids
        if not group:
            continue
        active = sorted(group.keys())
        # Input upload
        for c, tids in group.items():
            ci = core_items[c]
            if len(tids) == 2:
                ch = ci["chain"]
                for si, tid in enumerate(tids):
                    task = plan["tasks"][tid]
                    _upload_task(raw, ch["slots"][si]["buf"], ch["slots"][si], X, task, x_sha, acc)
            else:
                tid = tids[0]
                task = plan["tasks"][tid]
                k = int(task["valid_rows"])
                use_m4 = bool(m4_bucket and k <= 4)
                if use_m4:
                    st = ci["m4"]
                    _upload_task(raw, st["buf"], st, X, task, x_sha, acc)
                else:
                    _upload_task(raw, ci["bufs"]["x_row"], ci, X, task, x_sha, acc)
        # Descriptor parameterization / marker clear / telemetry token reset
        pending: dict[int, dict] = {}
        t_r = time.monotonic()
        for c in active:
            ci = core_items[c]
            tids = group[c]
            tok = token_source.next()
            if len(tids) == 2:
                tid0, tid1 = tids
                ta, tb = plan["tasks"][tid0], plan["tasks"][tid1]
                ea, eb = int(ta["expert"]), int(tb["expert"])
                ka, kb = int(ta["valid_rows"]), int(tb["valid_rows"])
                ma = M4 if (m4_bucket and ka <= 4) else M8
                mb = M4 if (m4_bucket and kb <= 4) else M8
                cd = ci["chain"]["descriptors"][(ma, mb)]
                db, meta = cd["desc"], cd["meta"]
                vals, blob = pack_chain_header_params(
                    core_items, c, ea, eb,
                    ci["chain"]["slots"][0]["local"], ci["chain"]["slots"][1]["local"])
                tp = time.monotonic()
                param_write = write_chain_params(raw, ci["chain"]["param"], blob,
                                                 use_inline_write=False)
                if os.environ.get("RK1828_CHAIN_DIAG") == "1":
                    rb = raw.inline_read(ci["chain"]["param"], PARAM_TABLE_BYTES)
                    param_write["diag_readback_hex"] = rb.hex()
                    param_write["diag_readback_match"] = bool(rb == blob)
                param_write_ms += (time.monotonic() - tp) * 1000.0
                tm = time.monotonic()
                marker_reset = MC.reset_marker_buffer(
                    raw, ci["chain"]["marker"], total_bytes=MARKER_TOTAL_BYTES,
                    dcache_maint=False)
                marker_reset_ms += (time.monotonic() - tm) * 1000.0
                MC.reset_descriptor_telemetry_fast(
                    raw, db, meta, verify=False, token=tok, dcache_maint=False)
                pending[c] = {
                    "kind": "pair", "db": db, "meta": meta, "tids": [tid0, tid1],
                    "tok": tok, "Ma": ma, "Mb": mb, "param_vals": vals,
                    "param_write": param_write, "marker_reset": marker_reset,
                }
                n_pairs += 1
            else:
                tid = tids[0]
                task = plan["tasks"][tid]
                e = int(task["expert"])
                k = int(task["valid_rows"])
                use_m4 = bool(m4_bucket and k <= 4)
                if use_m4:
                    db = ci["m4"]["descs"][e]
                    meta = ci["m4"]["metas"][e]
                    dm = M4
                else:
                    db = ci["desc_bufs"][e]
                    meta = ci["descriptor_meta"][e]
                    dm = M8
                MC.reset_descriptor_telemetry_fast(
                    raw, db, meta, verify=False, token=tok, dcache_maint=False)
                pending[c] = {
                    "kind": "single", "db": db, "meta": meta, "tids": [tid],
                    "tok": tok, "descriptor_M": dm,
                }
                n_singles += 1
        reset_ms += (time.monotonic() - t_r) * 1000.0
        pairs = [(c, pending[c]["db"]) for c in active]
        t_c = time.monotonic()
        if session_state is not None:
            session_state["safe_to_free"] = False
        jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
        if session_state is not None:
            session_state["safe_to_free"] = True
        compute_wall_ms += (time.monotonic() - t_c) * 1000.0
        card_us += float(jr_d.card_elapsed_us)
        n_jobs += 1
        t_p = time.monotonic()
        err = raw.read_err_event().hex()
        for c in active:
            ci = core_items[c]
            p = pending[c]
            hdr, hblob = MC.read_descriptor_header_dma(raw, p["db"])
            v = MC.validate_completion_header(
                hdr, expected_core=c, meta=p["meta"], expected_token=p["tok"])
            job = {
                "submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us),
            }
            if p["kind"] == "pair":
                mrecs, mblob = MC.read_marker_records(
                    raw, ci["chain"]["marker"], count=2)
                mvs = []
                for mi in range(2):
                    exp_i = p["meta"]["marker_expected"][mi]
                    mv = MC.validate_marker_record(
                        mrecs[mi], expected_core=c, expected_token=p["tok"],
                        expected_completed_ops=int(exp_i["completed_ops"]),
                        expected_polls_done=int(exp_i["polls_done"]))
                    mv["offset"] = int(mi * MARKER_STRIDE)
                    mvs.append(mv)
                covered = []
                for mi, tid in enumerate(p["tids"]):
                    task = plan["tasks"][tid]
                    dm = p["Ma"] if mi == 0 else p["Mb"]
                    covered.append({
                        "task_id": tid, "core": c, "expert": int(task["expert"]),
                        "block_index": int(task["block_index"]),
                        "valid_rows": int(task["valid_rows"]),
                        "descriptor_M": int(dm),
                        "marker_index": int(mi),
                        "tokens": [int(r["token"]) for r in task["rows"]],
                        "slots": [int(r["slot"]) for r in task["rows"]],
                        "marker_expected": p["meta"]["marker_expected"][mi],
                    })
                rec = {
                    "kernel": "routed_chain2_param",
                    "descriptor_kind": "chain2",
                    "request_id": ctx["request_id"], "route": ctx.get("route"),
                    "variant": ctx.get("variant"), "arm": ctx.get("arm"),
                    "core": c, "descriptor_M": int(p["Ma"]),
                    "descriptor_M_pair": [int(p["Ma"]), int(p["Mb"])],
                    "descriptor_template_sha256": p["meta"]["image_sha256"],
                    "covered_task_ids": list(p["tids"]), "covered_tasks": covered,
                    "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == p["tok"]),
                    "freshness_mode": "token_reset", "submission_token": p["tok"],
                    "pre_submit_header": None, "post_submit_header": hdr,
                    "completion_validation": v, "marker_validations": mvs,
                    "marker_reset": p["marker_reset"],
                    "marker_buffer": {
                        "local": hex(ci["chain"]["marker_local"]),
                        "ep": hex(ci["chain"]["marker_ep"]),
                        "raw_sha256": _sha(mblob),
                    },
                    "param_table": {
                        "local": hex(ci["chain"]["param_local"]),
                        "ep": hex(ci["chain"]["param_ep"]),
                        "values": p["param_vals"],
                        "write": p["param_write"],
                    },
                    "job": job, "err_event_hex": err,
                }
                records.append(rec)
                ok_markers = all(mv["ok"] for mv in mvs)
                if not v["ok"] or not ok_markers or err != "00" * 32:
                    _failure(out, ctx, "post_submit_chain_marker", {
                        "record": rec, "raw_header_hex": hblob.hex(),
                        "raw_marker_hex": mblob.hex(),
                        "job_submit": jr_s.to_diagnostic_dict(),
                        "job_wait": jr_d.to_diagnostic_dict(),
                    })
                    raise RuntimeError(
                        f"chain completion fail request={ctx['request_id']} core={c} "
                        f"header_ok={v['ok']} header_reasons={v['reasons']} "
                        f"marker_ok={[mv['ok'] for mv in mvs]} "
                        f"marker_reasons={[mv['reasons'] for mv in mvs]} err={err}")
            else:
                tid = p["tids"][0]
                task = plan["tasks"][tid]
                rec = {
                    "kernel": "routed", "descriptor_kind": "single",
                    "request_id": ctx["request_id"], "route": ctx.get("route"),
                    "variant": ctx.get("variant"), "arm": ctx.get("arm"),
                    "core": c, "expert": int(task["expert"]),
                    "block_index": int(task["block_index"]), "task_id": tid,
                    "valid_rows": int(task["valid_rows"]),
                    "tokens": [int(r["token"]) for r in task["rows"]],
                    "slots": [int(r["slot"]) for r in task["rows"]],
                    "descriptor_M": int(p["descriptor_M"]),
                    "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == p["tok"]),
                    "freshness_mode": "token_reset", "submission_token": p["tok"],
                    "pre_submit_header": None, "post_submit_header": hdr,
                    "completion_validation": v,
                    "job": job, "err_event_hex": err,
                }
                records.append(rec)
                if not v["ok"] or err != "00" * 32:
                    _failure(out, ctx, "post_submit_single_in_chain", {
                        "record": rec, "raw_header_hex": hblob.hex(),
                        "job_submit": jr_s.to_diagnostic_dict(),
                        "job_wait": jr_d.to_diagnostic_dict(),
                    })
                    raise RuntimeError(
                        f"single-in-chain completion fail request={ctx['request_id']} "
                        f"core={c} task={tid} reasons={v['reasons']} err={err}")
        post_ms += (time.monotonic() - t_p) * 1000.0
        # Output readback
        t_d = time.monotonic()
        for c in active:
            ci = core_items[c]
            p = pending[c]
            if p["kind"] == "pair":
                for mi, tid in enumerate(p["tids"]):
                    task = plan["tasks"][tid]
                    dm = p["Ma"] if mi == 0 else p["Mb"]
                    k = int(task["valid_rows"])
                    if mi == 0:
                        ep = ci["bufs"]["F"].ep_paddr
                    else:
                        ep = ci["chain"]["F1"].ep_paddr
                    rb = raw.dma_read(ep, int(dm) * HIDDEN * 2)
                    d2h_bytes += len(rb)
                    arr = ME.unpack_compact16(rb, int(dm), HIDDEN)
                    task_outputs[tid] = np.ascontiguousarray(arr[:k])
                    hist[f"M{dm}"] += 1
                    hist[f"M{dm}_chain2"] += 1
            else:
                tid = p["tids"][0]
                task = plan["tasks"][tid]
                dm = int(p["descriptor_M"])
                k = int(task["valid_rows"])
                rb = raw.dma_read(ci["bufs"]["F"].ep_paddr, dm * HIDDEN * 2)
                d2h_bytes += len(rb)
                arr = ME.unpack_compact16(rb, dm, HIDDEN)
                task_outputs[tid] = np.ascontiguousarray(arr[:k])
                hist[f"M{dm}"] += 1
        d2h_ms += (time.monotonic() - t_d) * 1000.0
    if set(task_outputs.keys()) != set(plan["tasks"].keys()):
        missing = set(plan["tasks"].keys()) - set(task_outputs.keys())
        raise RuntimeError(f"chain coverage mismatch: missing tasks {sorted(missing)[:8]}")
    bad_outputs = {}
    for tid, arr in task_outputs.items():
        nf = int(np.count_nonzero(~np.isfinite(arr)))
        if nf:
            task = plan["tasks"][tid]
            bad_outputs[str(tid)] = {
                "task_id": tid, "core": int(task["core"]), "expert": int(task["expert"]),
                "valid_rows": int(task["valid_rows"]), "rows_shape": list(arr.shape),
                "nonfinite_count": nf, "total_count": int(arr.size),
                "sample_row0": [float(x) for x in arr.reshape(-1)[:8]],
            }
    if bad_outputs:
        _failure(out, ctx, "task_output_nonfinite", {
            "bad_outputs": bad_outputs, "records": records,
            "records_summary": [{
                "core": r.get("core"), "descriptor_kind": r.get("descriptor_kind"),
                "covered_task_ids": r.get("covered_task_ids"),
                "task_id": r.get("task_id"),
                "param_table": r.get("param_table"),
                "marker_validations": [{k: mv.get(k) for k in ("ok", "reasons", "record", "expected")}
                                       for mv in (r.get("marker_validations") or [])],
            } for r in records],
        })
        raise RuntimeError(f"chain task output non-finite for {len(bad_outputs)} tasks: "
                           f"{sorted(bad_outputs)[:8]}")
    t_re = time.monotonic()
    assembled = MD.assemble_slot_outputs(plan, task_outputs)
    slot_F = assembled["slot_F"]
    reorder_ms = (time.monotonic() - t_re) * 1000.0
    t_cb = time.monotonic()
    Y = MD.combine_fp32(slot_F, alpha)
    combine_ms = (time.monotonic() - t_cb) * 1000.0
    t_v = time.monotonic()
    cv = MC.validate_submission_records(
        records, plan, request_id=ctx["request_id"], require_complete=True)
    val_ms = (time.monotonic() - t_v) * 1000.0
    if not cv["ok"]:
        _failure(out, ctx, "completion_record_validation", {"validation": cv})
        raise RuntimeError(f"chain record validation fail request={ctx['request_id']}: "
                           f"{cv['failures'][:4]}")
    err_after = raw.read_err_event().hex()
    if err_after != "00" * 32:
        _failure(out, ctx, "final_err_event", {"err_event_hex": err_after})
        raise RuntimeError(f"err_event nonzero chain request={ctx['request_id']}: {err_after}")
    return {
        "duration_ms": round((time.monotonic() - t_start) * 1000.0, 4),
        "h2d_ms": round(acc["h2d_ms"], 4), "h2d_bytes": acc["h2d_bytes"],
        "baseline_h2d_bytes": len(plan["tasks"]) * 32768,
        "h2d_reuse_skips": acc["reuse"], "h2d_zero_tail_bytes": acc["zero_tail_bytes"],
        "compute_wall_ms": round(compute_wall_ms, 4),
        "compute_card_us_sum": round(card_us, 3),
        "completion_reset_ms": round(reset_ms, 4),
        "param_write_ms": round(param_write_ms, 4),
        "marker_reset_ms": round(marker_reset_ms, 4),
        "completion_postcheck_ms": round(post_ms, 4),
        "completion_validate_ms": round(val_ms, 4),
        "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes,
        "reorder_ms": round(reorder_ms, 4), "combine_ms": round(combine_ms, 4),
        "round_count": len(plan["rounds"]), "job_count": n_jobs,
        "task_count": len(plan["tasks"]),
        "task_submission_count": len(plan["tasks"]),
        "descriptor_submission_count": len(records),
        "chain2_pair_count": n_pairs, "single_count": n_singles,
        "completion_validation": cv,
        "marker_validation_all_ok": all(
            all(mv.get("ok") for mv in (r.get("marker_validations") or []))
            for r in records if r.get("descriptor_kind") == "chain2"),
        "descriptor_m_histogram": hist,
        "slot_F": slot_F, "Y_routed": Y, "records": records,
        "err_event_hex": err_after,
    }
