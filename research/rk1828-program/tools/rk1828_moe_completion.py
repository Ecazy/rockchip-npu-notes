#!/usr/bin/env python3
"""Per-submission descriptor completion evidence helpers for RK1828 L1DS descriptors.

Each submission resets only the 32-byte L1DS telemetry header (+0x40) to a fresh
zero-status header and verifies the reset before submit.  After the job wait the
header is read immediately and validated with the expected core/op/poll counts;
records are bound to (request, round, job, task) and cannot mask an earlier
failure with a later success of the same expert descriptor.
"""
from __future__ import annotations

import hashlib
import struct
from typing import Any

import rk1828_raw_device as RD

TELEMETRY_OFF = 0x40
TELEMETRY_BYTES = 32
L1DS_MAGIC_HEX = "0x4c314453"
MARKER_MAGIC = 0x57415443  # "WATC" per-expert stage completion marker
MARKER_RECORD_SIZE = 32
MARKER_RECORD_DWORDS = 5


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def descriptor_meta_from_image(img: bytes) -> dict:
    if len(img) < 0x100 or img[:4] != b"RV32":
        raise ValueError("descriptor image is not a self-contained RV32 L1DS image")
    meta_magic, code_len, poll_count, action_count = struct.unpack_from("<4I", img, 0x60)
    if meta_magic != RD.L1_META_MAGIC:
        raise ValueError(f"bad L1 metadata magic 0x{meta_magic:08x}")
    hdr = RD.parse_l1_descriptor_header(img[:0x60])
    if hdr["magic_hex"] != L1DS_MAGIC_HEX:
        raise ValueError(f"bad descriptor magic {hdr['magic_hex']}")
    if hdr["status"] != 0 or hdr["completed_ops"] != 0 or hdr["polls_done"] != 0:
        raise ValueError("compiled descriptor is expected to start with fresh zero telemetry")
    return {
        "magic_hex": hdr["magic_hex"],
        "op_count": int(hdr["op_count"]),
        "poll_limit": int(hdr["poll_limit"]),
        "expected_polls": int(poll_count),
        "code_len": int(code_len),
        "action_count": int(action_count),
        "image_sha256": _sha(img),
    }


def fresh_telemetry_bytes(meta: dict, *, poll_limit_override: int | None = None) -> bytes:
    plim = int(meta["poll_limit"]) if poll_limit_override is None else int(poll_limit_override)
    return struct.pack(
        "<8I",
        int(meta["magic_hex"], 16),
        int(meta["op_count"]),
        0,
        0,
        0,
        plim,
        0,
        0,
    )


class SubmissionTokenSource:
    """Monotonic unique 32-bit submission tokens stored in L1DS poll_limit field.

    Tokens start above the normal 25,000,000 poll limit and stay far above the
    observed ~1.6k poll iterations, so polling semantics are unchanged while the
    token uniquely binds post-read telemetry to this submission.
    """
    def __init__(self, start: int = 25_000_000) -> None:
        self.value = int(start)
        if self.value < 25_000_000:
            raise ValueError("token start must be >= 25,000,000")

    def next(self) -> int:
        self.value += 1
        if self.value >= 2_000_000_000:
            raise OverflowError("submission token space exhausted")
        return self.value


def reset_descriptor_telemetry(raw, desc_buf, meta: dict, *, verify: bool = True) -> dict:
    """Reset L1DS telemetry in-place before a submission and prove freshness.

    Only bytes +0x40..+0x5f are written; the executable code/payload are untouched.
    A pre-submit readback must show status=0, completed_ops=0, polls_done=0,
    core_id_seen=0 and last_csr7d0=0, so a stale success header from a previous
    submission cannot survive into this submission's post-wait check.
    """
    fresh = fresh_telemetry_bytes(meta)
    ep = desc_buf.ep_paddr if hasattr(desc_buf, "ep_paddr") else int(desc_buf)
    raw.dma_write(ep, fresh, offset=TELEMETRY_OFF)
    raw.backend.dcache_maint(ep + TELEMETRY_OFF, 64, 2)
    rec = {
        "fresh_header_sha256": _sha(fresh),
        "reset_verified": False,
        "pre_submit_header": None,
        "reset_error": None,
    }
    if not verify:
        return rec
    blob = raw.inline_read(ep, 0x60)
    try:
        pre = RD.parse_l1_descriptor_header(blob)
    except Exception as exc:  # pragma: no cover - hardware fault path
        rec["reset_error"] = f"parse_pre_header: {exc}"
        raise RuntimeError(f"fresh reset readback parse failed: {exc}") from exc
    rec["pre_submit_header"] = pre
    ok = (
        pre.get("magic_hex") == meta["magic_hex"]
        and pre.get("op_count") == meta["op_count"]
        and pre.get("status") == 0
        and pre.get("completed_ops") == 0
        and pre.get("polls_done") == 0
        and pre.get("core_id_seen") == 0
        and pre.get("last_csr7d0_hex") == "0x00000000"
        and pre.get("poll_limit") == meta["poll_limit"]
    )
    rec["reset_verified"] = bool(ok)
    if not ok:
        rec["reset_error"] = "pre_submit_header_not_fresh"
        raise RuntimeError(f"descriptor telemetry reset not visible before submit: {pre}")
    return rec


def read_descriptor_header(raw, desc_buf) -> tuple[dict, bytes]:
    ep = desc_buf.ep_paddr if hasattr(desc_buf, "ep_paddr") else int(desc_buf)
    blob = raw.inline_read(ep, 0x60)
    return RD.parse_l1_descriptor_header(blob), blob


def validate_completion_header(header: dict, *, expected_core: int, meta: dict,
                               require_nonzero_csr: bool = True,
                               expected_token: int | None = None) -> dict:
    reasons: list[str] = []
    if not isinstance(header, dict):
        return {"ok": False, "reasons": ["missing_header"]}
    if header.get("magic_hex") != meta.get("magic_hex"):
        reasons.append("magic")
    if header.get("op_count") != meta.get("op_count"):
        reasons.append("op_count")
    if header.get("status") != 4:
        reasons.append("status_not_4")
    if header.get("completed_ops") != meta.get("op_count"):
        reasons.append("completed_ops_not_all")
    if header.get("core_id_seen") != int(expected_core):
        reasons.append("core_id_seen")
    if header.get("polls_done") != meta.get("expected_polls"):
        reasons.append("polls_done")
    if expected_token is not None:
        if header.get("poll_limit") != int(expected_token):
            reasons.append("submission_token")
    elif header.get("poll_limit") != meta.get("poll_limit"):
        reasons.append("poll_limit")
    if require_nonzero_csr and header.get("last_csr7d0_hex") == "0x00000000":
        reasons.append("last_csr7d0_zero")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "magic_ok": header.get("magic_hex") == meta.get("magic_hex"),
        "status": header.get("status"),
        "completed_ops": header.get("completed_ops"),
        "op_count": header.get("op_count"),
        "core_id_seen": header.get("core_id_seen"),
        "polls_done": header.get("polls_done"),
        "expected_polls": meta.get("expected_polls"),
    }


def validate_submission_records(records: list[dict], plan: dict, *,
                                request_id: str | None = None,
                                require_complete: bool = True) -> dict:
    """Validate per-submission records against a dispatch plan.

    Supports both ordinary single-task descriptor records and chained descriptor
    records (``descriptor_kind == "chain2"``) that cover two logical tasks with one
    combined descriptor header plus one independent stage marker per expert.
    Detects duplicate/partial coverage, missing markers, stale marker tokens,
    wrong marker ops/polls/core, stale/unfresh headers, short completion,
    non-zero err_event, failed jobs, and missing/unexpected submissions.
    """
    task_map = plan["tasks"]
    expected_keys = {
        (tid, int(task["block_index"]), int(task["core"]), int(task["expert"]))
        for tid, task in task_map.items()
    }
    seen: dict[tuple, list[dict]] = {}
    seen_tokens: dict[int, int] = {}
    seen_logical_tasks: dict[object, int] = {}
    failures: list[dict] = []
    for idx, rec in enumerate(records):
        if request_id is not None and rec.get("request_id") != request_id:
            failures.append({"index": idx, "reason": "request_id_mismatch",
                             "expected": request_id, "got": rec.get("request_id")})
            continue
        is_chain = (rec.get("descriptor_kind") in ("chain2", "chain") or
                    "covered_tasks" in rec)
        cts: list[dict] = []
        rec_tid = rec.get("task_id")
        if is_chain:
            raw_cts = rec.get("covered_tasks")
            if not isinstance(raw_cts, list) or not raw_cts:
                failures.append({"index": idx, "reason": "chain_missing_covered_tasks"})
                raw_cts = []
            cts = [c for c in raw_cts if isinstance(c, dict)]
            if len(cts) != len(raw_cts):
                failures.append({"index": idx, "reason": "chain_invalid_covered_tasks"})
            if rec.get("descriptor_kind") == "chain2" and len(cts) != 2:
                failures.append({"index": idx, "reason": "chain2_covered_task_count",
                                 "got": len(cts), "expected": 2})
            ctids = rec.get("covered_task_ids")
            actual_ctids = [c.get("task_id") for c in cts]
            if not isinstance(ctids, list) or ctids != actual_ctids:
                failures.append({"index": idx, "reason": "covered_task_ids_mismatch",
                                 "expected": actual_ctids, "got": ctids})
            if len(actual_ctids) != len(set(actual_ctids)):
                failures.append({"index": idx, "reason": "duplicate_covered_task_id",
                                 "task_ids": actual_ctids})
            rec_tid = actual_ctids[0] if actual_ctids else None
            core = int(rec.get("core", -1))
            for ct in cts:
                tid = ct.get("task_id")
                if "core" in ct and int(ct.get("core", -1)) != core:
                    failures.append({"index": idx, "reason": "covered_task_core_mismatch",
                                     "task_id": tid, "record_core": core, "covered_core": ct.get("core")})
                key = (tid, int(ct.get("block_index", -1)), core, int(ct.get("expert", -1)))
                if tid in seen_logical_tasks:
                    failures.append({"index": idx, "reason": "duplicate_task_coverage",
                                     "task_id": tid, "first_index": seen_logical_tasks[tid],
                                     "key": list(key)})
                else:
                    seen_logical_tasks[tid] = idx
                if key in seen:
                    if tid not in seen_logical_tasks:
                        failures.append({"index": idx, "reason": "duplicate_task_coverage", "key": list(key)})
                    seen[key].append(rec)
                else:
                    seen[key] = [rec]
                task = task_map.get(tid)
                if task is None:
                    failures.append({"index": idx, "reason": "unknown_task", "task_id": tid})
                    continue
                if core != int(task["core"]):
                    failures.append({"index": idx, "reason": "wrong_core", "task_id": tid})
                if int(ct.get("expert", -1)) != int(task["expert"]):
                    failures.append({"index": idx, "reason": "wrong_expert", "task_id": tid})
                if int(ct.get("block_index", -1)) != int(task["block_index"]):
                    failures.append({"index": idx, "reason": "wrong_block_index", "task_id": tid,
                                     "expected": int(task["block_index"]), "got": ct.get("block_index")})
                if int(ct.get("valid_rows", -1)) != int(task["valid_rows"]):
                    failures.append({"index": idx, "reason": "wrong_valid_rows", "task_id": tid})
            mvs = rec.get("marker_validations")
            if not isinstance(mvs, list) or len(mvs) != len(cts):
                failures.append({"index": idx, "reason": "missing_per_expert_marker",
                                 "expected": len(cts),
                                 "got": len(mvs) if isinstance(mvs, list) else None})
                mvs = list(mvs) if isinstance(mvs, list) else []
            hv = rec.get("completion_validation") or {}
            exp_values = []
            for mi, ct in enumerate(cts):
                tid = ct.get("task_id")
                if mi >= len(mvs):
                    failures.append({"index": idx, "reason": "missing_per_expert_marker",
                                     "task_id": tid, "marker_index": mi})
                    continue
                mv = mvs[mi] if isinstance(mvs[mi], dict) else {}
                m = mv.get("record") or mv.get("marker_header") or {}
                exp = mv.get("expected") if isinstance(mv.get("expected"), dict) else {}
                exp_values.append(exp)
                marker_reasons: list[str] = []
                if not isinstance(m, dict) or not m:
                    marker_reasons.append("missing_marker_record")
                else:
                    if m.get("magic_hex") != f"0x{MARKER_MAGIC:08x}":
                        marker_reasons.append("magic")
                    if m.get("core_id_seen") != core:
                        marker_reasons.append("core_id_seen")
                    tok = rec.get("submission_token")
                    if tok is None or m.get("poll_limit") != tok:
                        marker_reasons.append("submission_token")
                    if m.get("completed_ops") != exp.get("completed_ops"):
                        marker_reasons.append("completed_ops")
                    if m.get("polls_done") != exp.get("polls_done"):
                        marker_reasons.append("polls_done")
                if mv.get("ok") is not True:
                    marker_reasons.append("reported_not_ok")
                if exp.get("core") != core:
                    marker_reasons.append("expected_core")
                if exp.get("submission_token") != rec.get("submission_token"):
                    marker_reasons.append("expected_token")
                if not isinstance(exp.get("completed_ops"), int) or exp.get("completed_ops", 0) <= 0:
                    marker_reasons.append("expected_completed_ops")
                if not isinstance(exp.get("polls_done"), int) or exp.get("polls_done", 0) <= 0:
                    marker_reasons.append("expected_polls_done")
                if marker_reasons:
                    failures.append({"index": idx, "reason": "marker_completion_invalid",
                                     "task_id": tid, "marker_index": mi,
                                     "reasons": marker_reasons, "record": m})
                    if "submission_token" in marker_reasons:
                        failures.append({"index": idx, "reason": "stale_marker_token_mismatch",
                                         "task_id": tid, "marker_index": mi,
                                         "expected_token": rec.get("submission_token"),
                                         "got_poll_limit": (m or {}).get("poll_limit")})
            if len(mvs) == len(cts) and cts:
                ops = [e.get("completed_ops") for e in exp_values]
                polls = [e.get("polls_done") for e in exp_values]
                if all(isinstance(x, int) for x in ops) and any(
                        ops[i] >= ops[i + 1] for i in range(len(ops) - 1)):
                    failures.append({"index": idx, "reason": "marker_expectations_not_increasing",
                                     "task_id": rec_tid, "completed_ops": ops})
                if all(isinstance(x, int) for x in polls) and any(
                        polls[i] >= polls[i + 1] for i in range(len(polls) - 1)):
                    failures.append({"index": idx, "reason": "marker_polls_not_increasing",
                                     "task_id": rec_tid, "polls_done": polls})
                if ops and isinstance(ops[-1], int) and hv.get("op_count") is not None and ops[-1] != hv.get("op_count"):
                    failures.append({"index": idx, "reason": "last_marker_not_descriptor_end",
                                     "task_id": rec_tid, "expected": hv.get("op_count"), "got": ops[-1]})
                if polls and isinstance(polls[-1], int) and hv.get("expected_polls") is not None and polls[-1] != hv.get("expected_polls"):
                    failures.append({"index": idx, "reason": "last_marker_polls_not_descriptor_end",
                                     "task_id": rec_tid, "expected": hv.get("expected_polls"), "got": polls[-1]})
        else:
            tid = rec.get("task_id")
            rec_tid = tid
            key = (tid, int(rec.get("block_index", -1)),
                   int(rec.get("core", -1)), int(rec.get("expert", -1)))
            if key in seen:
                seen[key].append(rec)
                failures.append({"index": idx, "reason": "duplicate_submission", "key": list(key)})
            else:
                seen[key] = [rec]
            task = task_map.get(tid)
            if task is None:
                failures.append({"index": idx, "reason": "unknown_task", "task_id": tid})
            else:
                if int(rec.get("block_index", -1)) != int(task["block_index"]):
                    failures.append({"index": idx, "reason": "wrong_block_index", "task_id": tid,
                                     "expected": int(task["block_index"]), "got": rec.get("block_index")})
                if int(rec.get("core", -1)) != int(task["core"]):
                    failures.append({"index": idx, "reason": "wrong_core", "task_id": tid})
                if int(rec.get("expert", -1)) != int(task["expert"]):
                    failures.append({"index": idx, "reason": "wrong_expert", "task_id": tid})
                if int(rec.get("valid_rows", -1)) != int(task["valid_rows"]):
                    failures.append({"index": idx, "reason": "wrong_valid_rows", "task_id": tid})
        # Record-level freshness / job / header / err_event checks (once per descriptor submission)
        if not rec.get("fresh_reset_verified"):
            failures.append({"index": idx, "reason": "freshness_not_verified", "task_id": rec_tid,
                             "pre_submit_header": rec.get("pre_submit_header")})
        mode = rec.get("freshness_mode")
        if mode == "token_reset":
            tok = rec.get("submission_token")
            if not isinstance(tok, int) or tok <= 25_000_000:
                failures.append({"index": idx, "reason": "missing_or_small_submission_token", "task_id": rec_tid})
            elif tok in seen_tokens:
                failures.append({"index": idx, "reason": "duplicate_submission_token", "task_id": rec_tid,
                                 "token": tok, "first_index": seen_tokens[tok]})
            else:
                seen_tokens[tok] = idx
            post = rec.get("post_submit_header") or {}
            if post.get("poll_limit") != tok:
                failures.append({"index": idx, "reason": "stale_success_header_token_mismatch",
                                 "task_id": rec_tid, "expected_token": tok,
                                 "got_poll_limit": post.get("poll_limit")})
        else:
            pre = rec.get("pre_submit_header")
            if not isinstance(pre, dict) or pre.get("status") != 0 or pre.get("completed_ops") != 0:
                failures.append({"index": idx, "reason": "stale_or_missing_pre_header", "task_id": rec_tid,
                                 "pre_submit_header": pre})
        job = rec.get("job") or {}
        if job.get("submit_status") not in (0, 1) or job.get("wait_status") != 0:
            failures.append({"index": idx, "reason": "job_status_failed", "task_id": rec_tid, "job": job})
        if rec.get("err_event_hex") != "00" * 32:
            failures.append({"index": idx, "reason": "err_event_nonzero", "task_id": rec_tid,
                             "err_event_hex": rec.get("err_event_hex")})
        v = rec.get("completion_validation") or {}
        if not v.get("ok"):
            failures.append({"index": idx, "reason": "descriptor_completion_invalid", "task_id": rec_tid,
                             "reasons": v.get("reasons"), "header": rec.get("post_submit_header")})
    if require_complete:
        got = set(seen.keys())
        missing = sorted(expected_keys - got)
        extra = sorted(got - expected_keys)
        for key in missing:
            failures.append({"reason": "missing_submission", "key": list(key)})
        for key in extra:
            failures.append({"reason": "unexpected_submission", "key": list(key)})
    return {
        "ok": not failures,
        "failure_count": len(failures),
        "failures": failures[:64],
        "submitted_records": len(records),
        "unique_submissions": len(seen),
        "expected_unique_submissions": len(expected_keys),
        "record_count": len(records),
        "logical_task_coverage": len(seen),
    }

# ---------------------------------------------------------------------------
# Fast completion I/O path for batch-2 baselines
# ---------------------------------------------------------------------------
def parse_telemetry_bytes(hdr32: bytes) -> dict:
    if len(hdr32) < 32:
        raise ValueError(f"short L1DS telemetry header: {len(hdr32)} bytes")
    magic, op_cnt, status, done_ops, csr_last, plim, cid, polls = struct.unpack("<8I", hdr32[:32])
    return {
        "magic_hex": f"0x{magic:08x}",
        "op_count": op_cnt,
        "status": status,
        "completed_ops": done_ops,
        "last_csr7d0_hex": f"0x{csr_last:08x}",
        "poll_limit": plim,
        "core_id_seen": cid,
        "polls_done": polls,
    }


def read_descriptor_header_dma(raw, desc_buf) -> tuple[dict, bytes]:
    """Read only the 32-byte L1DS telemetry header through host eDMA."""
    ep = desc_buf.ep_paddr if hasattr(desc_buf, "ep_paddr") else int(desc_buf)
    blob = raw.dma_read(ep, TELEMETRY_BYTES, offset=TELEMETRY_OFF)
    return parse_telemetry_bytes(blob), blob


def fresh_marker_bytes(total_bytes: int = 64) -> bytes:
    if total_bytes <= 0 or total_bytes % MARKER_RECORD_SIZE:
        raise ValueError("marker buffer size must be a positive multiple of 32")
    return bytes(int(total_bytes))


def reset_marker_buffer(raw, marker_buf, *, total_bytes: int = 64,
                        dcache_maint: bool = False) -> dict:
    """Clear per-expert marker records before submitting a chained descriptor."""
    ep = marker_buf.ep_paddr if hasattr(marker_buf, "ep_paddr") else int(marker_buf)
    zeros = fresh_marker_bytes(total_bytes)
    raw.dma_write(ep, zeros)
    if dcache_maint:
        raw.backend.dcache_maint(ep, total_bytes, 2)
    return {
        "cleared_bytes": int(total_bytes),
        "fresh_sha256": _sha(zeros),
        "dcache_maint_used": bool(dcache_maint),
    }


def parse_marker_records(blob: bytes, count: int = 2) -> list[dict]:
    if count <= 0:
        raise ValueError("marker count must be positive")
    if len(blob) < count * MARKER_RECORD_SIZE:
        raise ValueError(f"short marker buffer: {len(blob)} < {count * MARKER_RECORD_SIZE}")
    out = []
    for i in range(count):
        off = i * MARKER_RECORD_SIZE
        ops, polls, token, magic, cid = struct.unpack_from("<5I", blob, off)
        out.append({
            "index": int(i),
            "offset": int(off),
            "completed_ops": int(ops),
            "polls_done": int(polls),
            "poll_limit": int(token),
            "magic_hex": f"0x{magic:08x}",
            "core_id_seen": int(cid),
        })
    return out


def read_marker_records(raw, marker_buf, *, count: int = 2) -> tuple[list[dict], bytes]:
    ep = marker_buf.ep_paddr if hasattr(marker_buf, "ep_paddr") else int(marker_buf)
    blob = raw.dma_read(ep, int(count) * MARKER_RECORD_SIZE)
    return parse_marker_records(blob, count), blob


def validate_marker_record(rec: dict, *, expected_core: int, expected_token: int,
                           expected_completed_ops: int, expected_polls_done: int) -> dict:
    reasons: list[str] = []
    if not isinstance(rec, dict):
        return {"ok": False, "reasons": ["missing_marker_record"], "record": None}
    if rec.get("magic_hex") != f"0x{MARKER_MAGIC:08x}":
        reasons.append("magic")
    if rec.get("completed_ops") != int(expected_completed_ops):
        reasons.append("completed_ops")
    if rec.get("polls_done") != int(expected_polls_done):
        reasons.append("polls_done")
    if rec.get("poll_limit") != int(expected_token):
        reasons.append("submission_token")
    if rec.get("core_id_seen") != int(expected_core):
        reasons.append("core_id_seen")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "record": rec,
        "expected": {
            "core": int(expected_core),
            "submission_token": int(expected_token),
            "completed_ops": int(expected_completed_ops),
            "polls_done": int(expected_polls_done),
        },
        "magic_ok": rec.get("magic_hex") == f"0x{MARKER_MAGIC:08x}",
    }


def reset_descriptor_telemetry_fast(raw, desc_buf, meta: dict, *, verify: bool = True,
                                    precheck_io: str = "dma",
                                    token: int | None = None,
                                    dcache_maint: bool = True) -> dict:
    """Fast in-place telemetry reset + optional freshness proof.

    With ``token`` set, writes a unique token into the poll_limit telemetry field
    and relies on the post-submit header check to prove freshness + execution:
    no pre-submit readback and (when validated by microbenchmark) no per-submit
    dcache_maint call is needed for this 32-byte telemetry line.
    """
    fresh = fresh_telemetry_bytes(meta, poll_limit_override=token)
    ep = desc_buf.ep_paddr if hasattr(desc_buf, "ep_paddr") else int(desc_buf)
    raw.dma_write(ep, fresh, offset=TELEMETRY_OFF)
    if dcache_maint:
        raw.backend.dcache_maint(ep + TELEMETRY_OFF, 64, 2)
    rec = {
        "fresh_header_sha256": _sha(fresh),
        "reset_verified": False,
        "pre_submit_header": None,
        "reset_error": None,
        "precheck_io": precheck_io,
        "submission_token": token,
        "dcache_maint_used": bool(dcache_maint),
    }
    if token is not None:
        rec["fresh_reset_verified"] = True
        rec["freshness_mode"] = "token_reset"
        if not verify:
            return rec
        if precheck_io == "dma":
            pre, _blob = read_descriptor_header_dma(raw, ep)
        else:
            blob = raw.inline_read(ep, 0x60)
            pre = RD.parse_l1_descriptor_header(blob)
        rec["pre_submit_header"] = pre
        ok = (pre.get("magic_hex") == meta["magic_hex"] and
              pre.get("op_count") == meta["op_count"] and
              pre.get("status") == 0 and pre.get("completed_ops") == 0 and
              pre.get("polls_done") == 0 and pre.get("core_id_seen") == 0 and
              pre.get("last_csr7d0_hex") == "0x00000000" and
              pre.get("poll_limit") == int(token))
        rec["reset_verified"] = bool(ok)
        if not ok:
            rec["reset_error"] = "pre_submit_token_header_not_fresh"
            raise RuntimeError(f"descriptor token telemetry not fresh before submit: {pre}")
        return rec
    if not verify:
        return rec
    if precheck_io == "dma":
        pre, _blob = read_descriptor_header_dma(raw, ep)
    elif precheck_io == "inline":
        blob = raw.inline_read(ep, 0x60)
        pre = RD.parse_l1_descriptor_header(blob)
    else:
        raise ValueError(f"unknown precheck_io {precheck_io!r}")
    rec["pre_submit_header"] = pre
    ok = (
        pre.get("magic_hex") == meta["magic_hex"]
        and pre.get("op_count") == meta["op_count"]
        and pre.get("status") == 0
        and pre.get("completed_ops") == 0
        and pre.get("polls_done") == 0
        and pre.get("core_id_seen") == 0
        and pre.get("last_csr7d0_hex") == "0x00000000"
        and pre.get("poll_limit") == meta["poll_limit"]
    )
    rec["reset_verified"] = bool(ok)
    if not ok:
        rec["reset_error"] = "pre_submit_header_not_fresh"
        raise RuntimeError(f"descriptor telemetry reset not visible before submit: {pre}")
    return rec
