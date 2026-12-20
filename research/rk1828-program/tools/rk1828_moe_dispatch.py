#!/usr/bin/env python3
"""Stage D of the RK1828 MoE EP plan: fixed Top-8, two resident experts per core.

Host-side token dispatch / expert grouping / per-core round scheduling, device
execution of the grouped 8-row FFN blocks on the resident experts, and host FP32
weighted combine.  Also contains offline fault-injection helpers/tests and a
preparation command for real checkpoint experts and fixed routes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import traceback
import urllib.request
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

A_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-A"
C_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-c"
D_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-d"
DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
M = 8
HIDDEN = 2048
TOP_K = 8

RESIDENT_BY_CORE = {0: [0, 1], 1: [64, 65], 2: [128, 129], 3: [192, 193]}
TOP8_BASE = [0, 1, 64, 65, 128, 129, 192, 193]
RESIDENT_EXPERTS = sorted(TOP8_BASE)

URL_BASE = f"https://hf-mirror.com/{MR.MODEL_ID}/resolve/{MR.MODEL_REVISION}/"
SHARD_GATE = "model-00011-of-00033.safetensors"
SHARD_DOWN = "model-00012-of-00033.safetensors"
SHARD_GATE_DATA_START = 2544
SHARD_DOWN_DATA_START = 704
TENSOR_GATE_OFF = 16384
TENSOR_DOWN_OFF = 0
EXPERT_GATE_BYTES = 4194304
EXPERT_DOWN_BYTES = 2097152


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Route validation, token dispatch, expert grouping, per-core round queue
# ---------------------------------------------------------------------------
def validate_route(X: np.ndarray, ids: np.ndarray, alpha: np.ndarray, *,
                   resident_experts: list[int] | None = None,
                   top_k: int = TOP_K, tol: float = 1e-5) -> dict:
    resident = set(resident_experts or RESIDENT_EXPERTS)
    x = np.asarray(X)
    e = np.asarray(ids)
    a = np.asarray(alpha)
    if x.ndim != 2 or x.shape[1] != HIDDEN or x.shape[0] <= 0:
        raise ValueError(f"X must be [T,{HIDDEN}] with T>0, got {x.shape}")
    if x.dtype != np.float16:
        raise ValueError(f"X must be float16, got {x.dtype}")
    if not np.isfinite(x.astype(np.float32)).all():
        raise ValueError("X contains non-finite values")
    T = x.shape[0]
    if e.shape != (T, top_k):
        raise ValueError(f"ids must be [{T},{top_k}], got {e.shape}")
    if a.shape != (T, top_k):
        raise ValueError(f"alpha must be [{T},{top_k}], got {a.shape}")
    if not np.issubdtype(e.dtype, np.integer):
        raise ValueError(f"ids must be integer, got {e.dtype}")
    e64 = e.astype(np.int64)
    if (e64 < 0).any() or (e64 > 255).any():
        raise ValueError("ids out of range [0,255]")
    for t in range(T):
        row = e64[t].tolist()
        if len(set(row)) != top_k:
            raise ValueError(f"token {t} ids must be distinct, got {row}")
        missing = [x for x in row if x not in resident]
        if missing:
            raise ValueError(f"token {t} references non-resident experts {missing}")
    a64 = a.astype(np.float64)
    if not np.isfinite(a64).all():
        raise ValueError("alpha contains non-finite values")
    if (a64 < 0).any():
        raise ValueError("alpha contains negative values")
    sums = a64.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > tol):
        raise ValueError(f"alpha rows must sum to 1 (tol={tol}), got {sums.tolist()}")
    return {"T": T, "top_k": top_k, "resident_experts": sorted(resident),
            "ids": e64, "alpha": a64, "rows": T * top_k}


def dispatch_plan(X: np.ndarray, ids: np.ndarray, alpha: np.ndarray, *,
                  resident_by_core: dict[int, list[int]] | None = None,
                  top_k: int = TOP_K, tol: float = 1e-5) -> dict:
    """Token Dispatch + Expert Grouping + per-core round queue.

    Groups rows by (core, resident expert) preserving token order, splits each
    group into blocks of M=8 (padding recorded), and builds rounds taking one
    non-empty expert block from each core queue per round.
    """
    resident_by_core = {int(k): [int(x) for x in v] for k, v in
                        (resident_by_core or RESIDENT_BY_CORE).items()}
    all_experts = [e for c in sorted(resident_by_core) for e in resident_by_core[c]]
    v = validate_route(X, ids, alpha, resident_experts=all_experts, top_k=top_k, tol=tol)
    T = v["T"]
    e = v["ids"]
    a = v["alpha"]
    owner = {}
    local_slot = {}
    for c in sorted(resident_by_core):
        for idx, ex in enumerate(resident_by_core[c]):
            if ex in owner:
                raise ValueError(f"duplicate resident expert {ex}")
            owner[ex] = c
            local_slot[ex] = idx
    tasks: "OrderedDict[str, dict]" = OrderedDict()
    core_queues: dict[int, list[str]] = {c: [] for c in sorted(resident_by_core)}
    # Retrieve per (core, expert) row entries preserving token order.
    entries_by_expert: dict[int, list[dict]] = {ex: [] for ex in all_experts}
    for t in range(T):
        for s in range(top_k):
            ex = int(e[t, s])
            entries_by_expert[ex].append({
                "token": t, "slot": s, "alpha": float(a[t, s]),
                "core": owner[ex], "expert": ex,
                "local_slot": local_slot[ex],
            })
    for c in sorted(resident_by_core):
        per_expert_blocks: dict[int, list[str]] = {}
        max_blocks = 0
        for ex in resident_by_core[c]:
            ents = entries_by_expert[ex]
            ids_for_ex = []
            for b in range(0, len(ents), M):
                block = ents[b:b + M]
                task_id = f"c{c}_e{ex}_b{b // M}"
                rows = []
                for gr, rec in enumerate(block):
                    rr = dict(rec)
                    rr["group_row"] = gr
                    rows.append(rr)
                if len({(r["token"], r["slot"]) for r in rows}) != len(rows):
                    raise ValueError(f"duplicate (token,slot) in task {task_id}")
                tasks[task_id] = {
                    "task_id": task_id,
                    "core": c,
                    "expert": ex,
                    "local_slot": local_slot[ex],
                    "block_index": b // M,
                    "rows": rows,
                    "valid_rows": len(rows),
                    "padding_rows": M - len(rows),
                }
                ids_for_ex.append(task_id)
            per_expert_blocks[ex] = ids_for_ex
            max_blocks = max(max_blocks, len(ids_for_ex))
        # Block-interleaved queue: round-robin across experts per block index so
        # experts sharing the same token rows can reuse the uploaded input block.
        for bi in range(max_blocks):
            for ex in resident_by_core[c]:
                blocks = per_expert_blocks[ex]
                if bi < len(blocks):
                    core_queues[c].append(blocks[bi])
    # Round-robin per-core queue: one task per non-empty core per round.
    queues = {c: list(q) for c, q in core_queues.items()}
    rounds = []
    while any(queues[c] for c in sorted(queues)):
        r_tasks = []
        active = []
        for c in sorted(queues):
            if queues[c]:
                tid = queues[c].pop(0)
                r_tasks.append(tid)
                active.append(c)
        rounds.append({"round": len(rounds), "active_cores": active, "tasks": r_tasks})
    total_rows = sum(t["valid_rows"] for t in tasks.values())
    if total_rows != T * top_k:
        raise AssertionError(f"dispatch row count {total_rows} != {T * top_k}")
    return {
        "schema": "rk1828-moe-dispatch-plan-v1",
        "T": T, "top_k": top_k, "rows": T * top_k,
        "resident_by_core": {str(k): v for k, v in resident_by_core.items()},
        "owner": {str(k): v for k, v in owner.items()},
        "local_slot": {str(k): v for k, v in local_slot.items()},
        "tasks": tasks,
        "core_queues": {str(k): v for k, v in core_queues.items()},
        "rounds": rounds,
    }


def build_rounds_for_queues(core_queues: dict[int, list[str]]) -> list[dict]:
    """Pure queue-round builder; exposes empty-core skipping for tests."""
    queues = {int(c): list(q) for c, q in core_queues.items()}
    rounds = []
    while any(queues[c] for c in sorted(queues)):
        r_tasks, active = [], []
        for c in sorted(queues):
            if queues[c]:
                r_tasks.append(queues[c].pop(0))
                active.append(c)
        rounds.append({"round": len(rounds), "active_cores": active, "tasks": r_tasks})
    return rounds


# ---------------------------------------------------------------------------
# Reference, unfused verification, host weighted combine
# ---------------------------------------------------------------------------
def routed_expert_fp32_reference(X: np.ndarray, weights_by_expert: dict[int, dict[str, np.ndarray]]) -> dict[int, np.ndarray]:
    out = {}
    x32 = np.asarray(X, dtype=np.float16).astype(np.float32)
    for ex, w in sorted(weights_by_expert.items()):
        r = MR.routed_expert_forward(
            x32, np.asarray(w["Wg"], dtype=np.float32),
            np.asarray(w["Wu"], dtype=np.float32), np.asarray(w["Wd"], dtype=np.float32),
        )
        out[int(ex)] = np.ascontiguousarray(r["F"], dtype=np.float32)
    return out


def build_reference(X: np.ndarray, ids: np.ndarray, alpha: np.ndarray,
                    weights_by_expert: dict[int, dict[str, np.ndarray]]) -> dict:
    ids = np.asarray(ids).astype(np.int64)
    alpha = np.asarray(alpha, dtype=np.float64)
    T, K = ids.shape
    per_expert = routed_expert_fp32_reference(X, weights_by_expert)
    slots = np.zeros((T, K, HIDDEN), dtype=np.float32)
    for t in range(T):
        for s in range(K):
            slots[t, s] = per_expert[int(ids[t, s])][t]
    # Independent direct token/slot FP32 weighted sum (no grouping/inverse mapping).
    fused = np.zeros((T, HIDDEN), dtype=np.float32)
    for t in range(T):
        acc = np.zeros(HIDDEN, dtype=np.float32)
        for s in range(K):
            a = np.float32(alpha[t, s])
            acc = (acc + a * slots[t, s]).astype(np.float32)
        fused[t] = acc
    fused64 = np.sum(alpha[:, :, None] * slots.astype(np.float64), axis=1)
    return {"per_expert_F": per_expert, "slot_F": slots, "fused_fp32": fused, "fused_fp64": fused64}


def assemble_slot_outputs(plan: dict, task_outputs: dict[str, np.ndarray]) -> dict:
    """Reconcile unfused expert outputs back to [T,8,H] with strict coverage checks."""
    T = int(plan["T"]); K = int(plan["top_k"])
    slot_F = np.full((T, K, HIDDEN), np.nan, dtype=np.float32)
    seen: dict[tuple[int, int], dict] = {}
    for task_id, task in plan["tasks"].items():
        if task_id not in task_outputs:
            raise KeyError(f"missing task output {task_id}")
        arr = np.asarray(task_outputs[task_id])
        vr = int(task["valid_rows"])
        if arr.shape[0] < vr or arr.shape[1] != HIDDEN:
            raise ValueError(f"task {task_id} output shape {arr.shape} invalid for valid_rows={vr}")
        for rec in task["rows"]:
            t, s, gr = int(rec["token"]), int(rec["slot"]), int(rec["group_row"])
            if not (0 <= t < T and 0 <= s < K):
                raise ValueError(f"out-of-range mapping token={t} slot={s} in {task_id}")
            key = (t, s)
            if key in seen:
                raise ValueError(f"duplicate output for token/slot {key}")
            rec_expert = int(rec["expert"])
            rec_core = int(rec["core"])
            if rec_expert != int(task["expert"]) or rec_core != int(task["core"]):
                raise ValueError(f"wrong expert/core mapping for {key}: {rec} vs task {task_id}")
            if float(rec.get("alpha", 0.0)) < 0:
                raise ValueError(f"negative alpha mapping for {key}")
            if gr >= vr or gr >= M:
                raise ValueError(f"group_row out of range for {task_id}: {gr}")
            val = arr[gr].astype(np.float32)
            if not np.isfinite(val).all():
                raise ValueError(f"non-finite output for {key}")
            slot_F[t, s] = val
            seen[key] = {"task_id": task_id, "core": int(task["core"]), "expert": rec_expert,
                         "group_row": gr}
    expected = {(t, s) for t in range(T) for s in range(K)}
    missing = sorted(expected - set(seen))
    if missing:
        raise ValueError(f"missing token/slot outputs: {missing[:8]} total={len(missing)}")
    if len(seen) != T * K:
        raise ValueError(f"coverage {len(seen)} != {T * K}")
    return {"slot_F": slot_F, "mapping": seen, "coverage_count": len(seen),
            "expected_count": T * K}


def verify_unfused_outputs(slot_F: np.ndarray, ref_slot_F: np.ndarray, *,
                           atol: float, rtol: float) -> dict:
    slot_F = np.asarray(slot_F, dtype=np.float32)
    ref = np.asarray(ref_slot_F, dtype=np.float32)
    if slot_F.shape != ref.shape:
        raise ValueError(f"slot_F shape {slot_F.shape} != reference {ref.shape}")
    T, K, H = slot_F.shape
    errors = []
    max_abs = 0.0
    max_ratio = 0.0
    exceeds = 0
    for t in range(T):
        for s in range(K):
            rep = MR.compare_tensors(slot_F[t, s], ref[t, s], atol, rtol)
            if not rep["ok"]:
                errors.append({"token": t, "slot": s, "ok": False,
                               "max_abs_error": rep.get("max_abs_error"),
                               "max_tolerance_ratio": rep.get("max_tolerance_ratio"),
                               "exceeds_count": rep.get("exceeds_count")})
            max_abs = max(max_abs, float(rep.get("max_abs_error") or 0.0))
            max_ratio = max(max_ratio, float(rep.get("max_tolerance_ratio") or 0.0))
            exceeds += int(rep.get("exceeds_count") or 0)
    return {"ok": not errors, "errors": errors, "max_abs_error": max_abs,
            "max_tolerance_ratio": max_ratio, "exceeds_count": exceeds}


def assemble_and_verify_unfused(plan: dict, task_outputs: dict[str, np.ndarray],
                                ref_slot_F: np.ndarray, *, atol: float, rtol: float) -> dict:
    assembled = assemble_slot_outputs(plan, task_outputs)
    rep = verify_unfused_outputs(assembled["slot_F"], ref_slot_F, atol=atol, rtol=rtol)
    if not rep["ok"]:
        raise ValueError(f"unfused numerical errors: {rep['errors'][:4]}")
    assembled.update({"errors": [], "unfused_verification": rep})
    return assembled


def combine_fp32(slot_F: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Host FP32 weighted combine in token-then-slot order."""
    sf = np.asarray(slot_F, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)
    T, K, H = sf.shape
    Y = np.zeros((T, H), dtype=np.float32)
    for t in range(T):
        acc = np.zeros(H, dtype=np.float32)
        for s in range(K):
            acc = (acc + np.float32(a[t, s]) * sf[t, s]).astype(np.float32)
        Y[t] = acc
    return Y


def verify_fusion_with_ref_slots(Y32: np.ndarray, slot_F: np.ndarray, alpha: np.ndarray,
                                 ref_fused: np.ndarray, ref_slot_F: np.ndarray,
                                 *, fp32_vs_fp64_atol: float, fp32_vs_fp64_rtol: float,
                                 expert_F_atol: float, expert_F_rtol: float) -> dict:
    sf = np.asarray(slot_F, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float64)
    Y32 = np.asarray(Y32, dtype=np.float32)
    Y64 = np.sum(a[:, :, None] * sf.astype(np.float64), axis=1)
    diff64 = np.abs(Y32.astype(np.float64) - Y64)
    lim64 = fp32_vs_fp64_atol + fp32_vs_fp64_rtol * np.abs(Y64)
    fusion_exact = bool(np.isfinite(Y32).all() and (diff64 <= lim64).all())
    ref64 = np.asarray(ref_fused, dtype=np.float64)
    ref_slots = np.asarray(ref_slot_F, dtype=np.float64)
    envelope = np.sum(a[:, :, None] * (expert_F_atol + expert_F_rtol * np.abs(ref_slots)), axis=1)
    err = np.abs(Y32.astype(np.float64) - ref64)
    over = (~np.isfinite(Y32)) | (err > envelope)
    ex = int(np.count_nonzero(over))
    finite = bool(np.isfinite(Y32).all())
    first = None
    if ex:
        idx = tuple(int(x) for x in np.argwhere(over)[0])
        first = {"index": list(idx), "actual": float(Y32[idx]), "reference": float(ref64[idx]),
                 "abs_error": float(err[idx]), "limit": float(envelope[idx])}
    return {
        "ok": bool(fusion_exact and finite and ex == 0),
        "fp32_vs_fp64_ok": fusion_exact,
        "fp32_vs_fp64_max_abs": float(diff64.max()) if diff64.size else 0.0,
        "fp32_vs_fp64_max_ratio": float((diff64 / np.maximum(lim64, 1e-30)).max()),
        "end_to_end_ok": bool(finite and ex == 0),
        "finite": finite,
        "max_abs_error": float(err.max()) if err.size else 0.0,
        "max_tolerance_ratio": float((err / np.maximum(envelope, 1e-30)).max()) if err.size else 0.0,
        "exceeds_count": ex,
        "first_exceed": first,
    }


# ---------------------------------------------------------------------------
# Offline preparation: real experts, fixed routes, independent references, budget
# ---------------------------------------------------------------------------
def _http_range(url: str, start: int, end: int) -> tuple[bytes, dict]:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                               "User-Agent": "curl/8.5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        status = int(getattr(resp, "status", 0))
        headers = {k.lower(): v for k, v in resp.headers.items()}
        data = resp.read()
    if len(data) != (end - start + 1):
        raise RuntimeError(f"short Range response {len(data)} != {end - start + 1} for {url}")
    if status not in (200, 206):
        raise RuntimeError(f"unexpected HTTP status {status} for {url}")
    return data, headers


def _prepare_expert(root: Path, expert: int, c_root: Path) -> dict:
    exp_dir = root / "experts" / f"expert{expert}"
    raw_dir = exp_dir / "raw"
    weights_dir = exp_dir / "weights"
    packed_dir = weights_dir / "packed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)
    gate_path = raw_dir / f"layer0_expert{expert}_gate_up_proj.bf16.bin"
    down_path = raw_dir / f"layer0_expert{expert}_down_proj.bf16.bin"
    meta = {"expert": int(expert), "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION,
            "layer": 0, "raw": {}, "weights": {}}
    c_exp = c_root / "experts" / f"expert{expert}"
    if (c_exp / "raw").exists():
        if not gate_path.exists():
            shutil.copyfile(c_exp / "raw" / gate_path.name, gate_path)
        if not down_path.exists():
            shutil.copyfile(c_exp / "raw" / down_path.name, down_path)
        meta["raw"]["source"] = f"copied from prepared Stage-C archive {c_exp}"
    if not gate_path.exists():
        gate_off = TENSOR_GATE_OFF + expert * EXPERT_GATE_BYTES
        gs = SHARD_GATE_DATA_START + gate_off
        ge = gs + EXPERT_GATE_BYTES - 1
        url = URL_BASE + SHARD_GATE
        data, hdrs = _http_range(url, gs, ge)
        gate_path.write_bytes(data)
        (raw_dir / f"expert{expert}_gate_up_http_headers.json").write_text(
            json.dumps({"url": url, "range": f"bytes={gs}-{ge}", "headers": hdrs}, indent=2) + "\n")
        meta["raw"]["gate_range"] = [gs, ge]
    if not down_path.exists():
        down_off = TENSOR_DOWN_OFF + expert * EXPERT_DOWN_BYTES
        ds = SHARD_DOWN_DATA_START + down_off
        de = ds + EXPERT_DOWN_BYTES - 1
        url = URL_BASE + SHARD_DOWN
        data, hdrs = _http_range(url, ds, de)
        down_path.write_bytes(data)
        (raw_dir / f"expert{expert}_down_http_headers.json").write_text(
            json.dumps({"url": url, "range": f"bytes={ds}-{de}", "headers": hdrs}, indent=2) + "\n")
        meta["raw"]["down_range"] = [ds, de]
    meta["raw"].setdefault("source", "HTTP Range from hf-mirror pinned revision")
    meta["raw"]["gate_up"] = {"path": str(gate_path.relative_to(root)),
                              "bytes": gate_path.stat().st_size, "sha256": _sha_file(gate_path),
                              "shape": [1024, 2048], "dtype": "BF16"}
    meta["raw"]["down"] = {"path": str(down_path.relative_to(root)),
                           "bytes": down_path.stat().st_size, "sha256": _sha_file(down_path),
                           "shape": [2048, 512], "dtype": "BF16"}
    raw_gu = np.fromfile(gate_path, dtype="<u2").reshape(1024, 2048)
    raw_dn = np.fromfile(down_path, dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(raw_gu, raw_dn)
    for name, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)), ("Wd", wd, (512, 2048))):
        if arr.shape != shape or not np.isfinite(arr.astype(np.float32)).all():
            raise RuntimeError(f"bad converted weight {name} for expert {expert}")
        fp16_path = weights_dir / f"{name}.fp16.bin"
        fp16_path.write_bytes(np.ascontiguousarray(arr, dtype="<f2").tobytes())
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        packed_path = packed_dir / f"{name}.packed.bin"
        packed_path.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        if not np.array_equal(back.view("<u2"), arr.view("<u2")):
            raise RuntimeError(f"pack/unpack mismatch {name} expert {expert}")
        meta["weights"][name] = {"shape": list(shape),
                                 "fp16_path": str(fp16_path.relative_to(root)),
                                 "fp16_sha256": _sha_file(fp16_path),
                                 "packed_path": str(packed_path.relative_to(root)),
                                 "packed_sha256": _sha_file(packed_path),
                                 "packed_bytes": packed.nbytes,
                                 "pack_unpack_bitwise_identical": True}
    _write_json(exp_dir / "weights_metadata.json", meta)
    return meta


def _make_routes(a_root: Path, root: Path) -> dict:
    routes = {}
    sample_t1 = np.load(a_root / "inputs/sample_T1.npy")
    sample_t8 = np.load(a_root / "inputs/sample_T8.npy")
    specs = {
        "T1_basic": {
            "X": np.ascontiguousarray(sample_t1.astype(np.float16)),
            "ids": np.array([TOP8_BASE], dtype=np.int32),
            "alpha_raw": np.ones((1, 8), dtype=np.float32),
            "desc": "T=1, ids=TOP8_BASE, alpha=1/8 each",
        },
        "T4_rotation": {
            "X": np.ascontiguousarray(sample_t8[:4].astype(np.float16)),
            "ids": np.array([[TOP8_BASE[(s + 2 * t) % 8] for s in range(8)] for t in range(4)], dtype=np.int32),
            "alpha_raw": np.array([[1 + ((5 * t + 3 * s) % 7) for s in range(8)] for t in range(4)], dtype=np.float32),
            "desc": "T=4, rotated Top-8 ids per token, non-uniform normalized alpha",
        },
        "T8_rotation": {
            "X": np.ascontiguousarray(sample_t8.astype(np.float16)),
            "ids": np.array([[TOP8_BASE[(s + t) % 8] for s in range(8)] for t in range(8)], dtype=np.int32),
            "alpha_raw": np.array([[1 + ((3 * t + 5 * s) % 7) for s in range(8)] for t in range(8)], dtype=np.float32),
            "desc": "T=8, rotated Top-8 slots per token, non-uniform normalized alpha",
        },
    }
    for name, spec in specs.items():
        rdir = root / "routes" / name
        rdir.mkdir(parents=True, exist_ok=True)
        X = spec["X"]
        ids = spec["ids"]
        alpha = (spec["alpha_raw"] / spec["alpha_raw"].sum(axis=1, keepdims=True)).astype(np.float32)
        validate_route(X, ids, alpha)
        np.save(rdir / "X.npy", X)
        np.save(rdir / "ids.npy", ids)
        np.save(rdir / "alpha.npy", alpha)
        meta = {
            "name": name, "T": int(X.shape[0]), "H": HIDDEN, "top_k": TOP_K,
            "description": spec["desc"], "ids": ids.tolist(), "alpha": alpha.tolist(),
            "alpha_row_sums": alpha.astype(np.float64).sum(axis=1).tolist(),
            "files": {f: {"sha256": _sha_file(rdir / f), "bytes": (rdir / f).stat().st_size}
                      for f in ("X.npy", "ids.npy", "alpha.npy")},
        }
        _write_json(rdir / "route_meta.json", meta)
        routes[name] = meta
    return routes


def _load_weights(root: Path, expert: int) -> dict[str, np.ndarray]:
    d = root / "experts" / f"expert{expert}" / "weights"
    return {
        "Wg": np.fromfile(d / "Wg.fp16.bin", dtype="<f2").reshape(2048, 512),
        "Wu": np.fromfile(d / "Wu.fp16.bin", dtype="<f2").reshape(2048, 512),
        "Wd": np.fromfile(d / "Wd.fp16.bin", dtype="<f2").reshape(512, 2048),
    }


def _write_budget(root: Path) -> dict:
    budget = {
        "schema": "rk1828-moe-stage-d-frozen-budget-v1",
        "frozen_before_device_run": True,
        "expert_F": {
            "atol": 0.01, "rtol": 0.002,
            "source": "Stage-A frozen F budget applied unchanged to the same M=8,K=512,N=2048 FP16 FFN geometry (real checkpoint experts)",
        },
        "fusion": {
            "criterion": "finite and abs(Y32 - ref_fused) <= sum_s alpha_s*(expert_F_atol + expert_F_rtol*abs(ref_slot_s))",
            "expert_F_atol": 0.01, "expert_F_rtol": 0.002,
            "fp32_vs_fp64_device_outputs_atol": 1e-5,
            "fp32_vs_fp64_device_outputs_rtol": 1e-5,
            "source": "Conservative envelope from frozen per-expert F budget plus FP32-vs-FP64 combine rounding check; no device results used",
        },
    }
    _write_json(root / "budget/frozen_budget.json", budget)
    return budget


def prepare(root: Path, a_root: Path, c_root: Path) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "rk1828-moe-stage-d-prepare-v1",
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION, "layer": 0,
        "resident_by_core": {str(k): v for k, v in RESIDENT_BY_CORE.items()},
        "top8_base": TOP8_BASE, "experts": {}, "routes": {},
    }
    for ex in RESIDENT_EXPERTS:
        em = _prepare_expert(root, ex, c_root)
        manifest["experts"][str(ex)] = {
            "raw_gate_up_sha256": em["raw"]["gate_up"]["sha256"],
            "raw_down_sha256": em["raw"]["down"]["sha256"],
            "weights": em["weights"],
        }
    routes = _make_routes(a_root, root)
    manifest["routes"] = routes
    budget = _write_budget(root)
    manifest["budget_sha256"] = _sha_file(root / "budget/frozen_budget.json")
    # Independent references per route (per-expert full-X F + slot map + fused).
    weights = {ex: _load_weights(root, ex) for ex in RESIDENT_EXPERTS}
    for name in routes:
        rdir = root / "routes" / name
        X = np.load(rdir / "X.npy")
        ids = np.load(rdir / "ids.npy")
        alpha = np.load(rdir / "alpha.npy")
        ref = build_reference(X, ids, alpha, weights)
        ref_dir = rdir / "reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        files = {}
        for ex, arr in ref["per_expert_F"].items():
            p = ref_dir / f"expert{ex}_F.npy"
            np.save(p, np.ascontiguousarray(arr, dtype=np.float32))
            files[p.name] = _sha_file(p)
        for label, arr in (("slot_F", ref["slot_F"]), ("fused_fp32", ref["fused_fp32"]),
                           ("fused_fp64", ref["fused_fp64"])):
            p = ref_dir / f"{label}.npy"
            np.save(p, np.ascontiguousarray(arr))
            files[p.name] = _sha_file(p)
        manifest["routes"][name]["reference"] = {
            "files": files,
            "fused_fp32_shape": list(ref["fused_fp32"].shape),
            "slot_F_shape": list(ref["slot_F"].shape),
            "fused_fp32_max_abs": float(np.max(np.abs(ref["fused_fp32"]))),
        }
    manifest["budget"] = budget
    _write_json(root / "prepare_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Live Stage-D execution
# ---------------------------------------------------------------------------
def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True)
    rep = dict(rep)
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _compile_core_descriptors(root: Path, core: int, base: dict[str, int],
                              weight_local: dict[int, dict[str, int]],
                              resident_by_core: dict[int, list[int]]) -> dict[int, bytes]:
    out = {}
    for slot, ex in enumerate(resident_by_core[core]):
        b = dict(base)
        b["Wg"] = weight_local[slot]["Wg"]
        b["Wu"] = weight_local[slot]["Wu"]
        b["Wd"] = weight_local[slot]["Wd"]
        events, outputs = ME.plan_buffers_and_events("full", b, M=M)
        img = ME.compile_plan(events)
        hdr = RD.parse_l1_descriptor_header(img[:0x60])
        if hdr.get("op_count") != 1094:
            raise RuntimeError(f"unexpected op_count {hdr.get('op_count')} core {core}")
        code_len = struct.unpack_from("<4I", img, 0x60)[1]
        for off in range(0x100, 0x100 + code_len, 4):
            w = struct.unpack_from("<I", img, off)[0]
            if (w & 0x7F) in (0x63, 0x67, 0x6F) and off % 512 in (0xFC, 0x1FC):
                raise RuntimeError(f"core {core} branch at vulnerable offset {hex(off)}")
        out[slot] = img
    return out


def run_scenario(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev_path = args.device
    purpose = args.purpose
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    if not Path(dev_path).exists():
        print(json.dumps({"ok": False, "failure": "device_missing"}))
        return 5
    route_name = args.route
    schedule = args.scheduling
    rdir = root / "routes" / route_name
    X = np.load(rdir / "X.npy")
    ids = np.load(rdir / "ids.npy")
    alpha = np.load(rdir / "alpha.npy")
    ref_slot_F = np.load(rdir / "reference/slot_F.npy")
    ref_fused = np.load(rdir / "reference/fused_fp32.npy")
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    atol_F = float(budget["expert_F"]["atol"])
    rtol_F = float(budget["expert_F"]["rtol"])
    fp64_atol = float(budget["fusion"]["fp32_vs_fp64_device_outputs_atol"])
    fp64_rtol = float(budget["fusion"]["fp32_vs_fp64_device_outputs_rtol"])
    result: dict = {
        "schema": "rk1828-moe-stage-d-run-v1",
        "route": route_name,
        "scheduling": schedule,
        "warmup": int(args.warmup),
        "samples": int(args.samples),
        "resident_by_core": {str(k): v for k, v in RESIDENT_BY_CORE.items()},
        "out_dir": str(out),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False,
    }
    raw = None
    core_items: dict[int, dict] = {}
    all_allocs: dict[int, list] = {}
    safe_to_free = True
    health_before = None
    health_after = None
    try:
        health_before = _health(dev_path, out, "before")
        result["health_before"] = health_before
        if not health_before.get("exact_match") or health_before.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"
            return 4
        raw = RD.RawNpuDevice(dev_path=dev_path, diagnostic_dir=out,
                              phase_prefix=f"stage_d_{route_name}_{schedule}")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW service magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["used_bytes_bank_before"] = used0

        # Setup: per-core resident scratch + two expert weight sets + two descriptors.
        t_setup0 = time.monotonic()
        scratch_sizes = OrderedDict([
            ("x_row", 32768), ("xnative", 32768), ("S", 8192), ("Z", 8192), ("F", 32768),
        ])
        for core in range(4):
            bufs = OrderedDict()
            alloc_list = []
            base: dict[str, int] = {}
            intervals = []
            for name, size in scratch_sizes.items():
                alloc_size = ((size + 255) // 256) * 256
                buf = raw.alloc_dram(alloc_size, bank_id=core, align=256,
                                     zero=(name in ("S", "Z", "F")), track=False)
                if buf.bank_id != core:
                    raise RuntimeError(f"core {core} {name} landed in bank {buf.bank_id}")
                bufs[name] = buf
                alloc_list.append(buf)
                base[name] = int(buf.local_addr)
                intervals.append((name, buf.local_addr, buf.local_addr + alloc_size))
            weight_local: dict[int, dict[str, int]] = {}
            weight_bufs: dict[int, dict[str, RD.RawBuffer]] = {}
            for slot, ex in enumerate(RESIDENT_BY_CORE[core]):
                wdir = root / "experts" / f"expert{ex}" / "weights/packed"
                wl: dict[str, int] = {}
                wb: dict[str, RD.RawBuffer] = {}
                for wn in ("Wg", "Wu", "Wd"):
                    blob = (wdir / f"{wn}.packed.bin").read_bytes()
                    if len(blob) != 2097152:
                        raise RuntimeError(f"bad packed weight {ex}/{wn} bytes={len(blob)}")
                    buf = raw.alloc_dram(2097152, bank_id=core, align=256, zero=False, track=False)
                    if buf.bank_id != core:
                        raise RuntimeError("weight allocation wrong bank")
                    raw.dma_write(buf.ep_paddr, blob)
                    wl[wn] = int(buf.local_addr)
                    wb[wn] = buf
                    alloc_list.append(buf)
                weight_local[slot] = wl
                weight_bufs[slot] = wb
            imgs = _compile_core_descriptors(root, core, base, weight_local, RESIDENT_BY_CORE)
            desc_bufs = []
            for slot in range(2):
                img = imgs[slot]
                dsize = ((len(img) + 255) // 256) * 256
                db = raw.alloc_dram(dsize, bank_id=core, align=256, zero=True, track=False)
                if db.bank_id != core:
                    raise RuntimeError("descriptor allocation wrong bank")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                desc_bufs.append(db)
                alloc_list.append(db)
            core_items[core] = {
                "base": base, "bufs": bufs, "weight_local": weight_local,
                "weight_bufs": weight_bufs, "desc_bufs": desc_bufs,
                "descriptors": {slot: _sha_bytes(imgs[slot]) for slot in range(2)},
            }
            all_allocs[core] = alloc_list
        result["setup_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["placement"] = {
            str(core): {
                "core": core,
                "experts": RESIDENT_BY_CORE[core],
                "scratch_local": {k: hex(v) for k, v in core_items[core]["base"].items()},
                "weight_local": {str(slot): {k: hex(v) for k, v in wl.items()}
                                 for slot, wl in core_items[core]["weight_local"].items()},
                "descriptor_local": [hex(b.local_addr) for b in core_items[core]["desc_bufs"]],
                "descriptors_sha256": core_items[core]["descriptors"],
            } for core in range(4)
        }
        result["weights_loaded"] = {
            str(ex): _sha_file(root / "experts" / f"expert{ex}" / "weights/packed/Wg.packed.bin")
            for ex in RESIDENT_EXPERTS
        }

        def execute_request() -> dict:
            nonlocal safe_to_free
            t_req0 = time.monotonic()
            t0 = time.monotonic()
            plan = dispatch_plan(X, ids, alpha, resident_by_core=RESIDENT_BY_CORE)
            dispatch_ms = (time.monotonic() - t0) * 1000.0
            # Build scheduling rounds.
            if schedule == "parallel":
                rounds = plan["rounds"]
            elif schedule == "serial":
                rounds = []
                for r in plan["rounds"]:
                    for tid in r["tasks"]:
                        rounds.append({"round": len(rounds),
                                       "active_cores": [int(plan["tasks"][tid]["core"])],
                                       "tasks": [tid]})
            else:
                raise ValueError(f"unknown scheduling {schedule}")
            for r in rounds:
                if not r["active_cores"] or len(set(r["active_cores"])) != len(r["active_cores"]):
                    raise RuntimeError(f"invalid active core set {r['active_cores']}")
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    if int(task["core"]) not in r["active_cores"]:
                        raise RuntimeError("task core not active in round")
                    if int(task["core"]) not in RESIDENT_BY_CORE:
                        raise RuntimeError("empty/non-resident core submitted")
            task_outputs: dict[str, np.ndarray] = {}
            h2d_ms = 0.0
            d2h_ms = 0.0
            compute_wall_ms = 0.0
            compute_card_us = 0.0
            round_records = []
            for r in rounds:
                # H2D: upload each task's padded 8-row input block before submit.
                t_h0 = time.monotonic()
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    xpad = np.zeros((M, HIDDEN), dtype=np.float16)
                    for rec in task["rows"]:
                        xpad[int(rec["group_row"])] = X[int(rec["token"])]
                    raw.dma_write(core_items[int(task["core"])]["bufs"]["x_row"].ep_paddr,
                                  xpad.astype("<f2").tobytes(order="C"))
                h2d_ms += (time.monotonic() - t_h0) * 1000.0
                pairs = []
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    core = int(task["core"])
                    slot = int(task["local_slot"])
                    pairs.append((core, core_items[core]["desc_bufs"][slot]))
                t_c0 = time.monotonic()
                safe_to_free = False
                jr_sub = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_sub, expected_cores=r["active_cores"], allow_running=True)
                jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_done, expected_cores=r["active_cores"], expected_status=0)
                safe_to_free = True
                c_wall = (time.monotonic() - t_c0) * 1000.0
                compute_wall_ms += c_wall
                compute_card_us += float(jr_done.card_elapsed_us)
                round_records.append({
                    "round": int(r["round"]), "active_cores": list(r["active_cores"]),
                    "task_ids": list(r["tasks"]), "job_id": jr_sub.job_id,
                    "card_elapsed_us": float(jr_done.card_elapsed_us),
                    "host_wall_ms": round(c_wall, 4),
                })
                # D2H: read each task's F output (compact16, 8x2048 fp16) before next round reuse.
                t_d0 = time.monotonic()
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    core = int(task["core"])
                    raw_bytes = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, M * HIDDEN * 2)
                    arr = ME.unpack_compact16(raw_bytes, M, HIDDEN)
                    task_outputs[tid] = np.ascontiguousarray(arr[: int(task["valid_rows"])])
                d2h_ms += (time.monotonic() - t_d0) * 1000.0
            # Host reconciliation (inverse mapping) and FP32 weighted combine.
            t_re0 = time.monotonic()
            assembled = assemble_slot_outputs(plan, task_outputs)
            slot_F = assembled["slot_F"]
            reorder_ms = (time.monotonic() - t_re0) * 1000.0
            t_cmb0 = time.monotonic()
            Y32 = combine_fp32(slot_F, alpha)
            combine_ms = (time.monotonic() - t_cmb0) * 1000.0
            end_to_end_ms = (time.monotonic() - t_req0) * 1000.0
            # Protocol/status verification runs after the timed end-to-end request window.
            t_stat0 = time.monotonic()
            for rr, r in zip(round_records, rounds):
                headers = {}
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    core = int(task["core"])
                    slot = int(task["local_slot"])
                    hdr = RD.parse_l1_descriptor_header(
                        raw.inline_read(core_items[core]["desc_bufs"][slot], 0x60))
                    headers[str(core)] = hdr
                    if not ME._descriptor_completion_ok(hdr):
                        raise RuntimeError(f"core {core} descriptor incomplete: {hdr}")
                rr["headers"] = headers
            status_check_ms = (time.monotonic() - t_stat0) * 1000.0
            unfused_verify = verify_unfused_outputs(slot_F, ref_slot_F, atol=atol_F, rtol=rtol_F)
            if not unfused_verify["ok"]:
                raise ValueError(f"unfused numerical errors: {unfused_verify['errors'][:4]}")
            fusion = verify_fusion_with_ref_slots(
                Y32, slot_F, alpha, ref_fused, ref_slot_F,
                fp32_vs_fp64_atol=fp64_atol, fp32_vs_fp64_rtol=fp64_rtol,
                expert_F_atol=atol_F, expert_F_rtol=rtol_F)
            err_after = raw.read_err_event().hex()
            if err_after != "00" * 32:
                raise RuntimeError(f"err_event non-zero after request: {err_after}")
            if not fusion["ok"]:
                raise RuntimeError(f"fusion verification failed: {fusion}")
            return {
                "ok": True,
                "dispatch_ms": round(dispatch_ms, 4),
                "h2d_ms": round(h2d_ms, 4),
                "compute_wall_ms": round(compute_wall_ms, 4),
                "compute_card_us_sum": round(compute_card_us, 3),
                "d2h_ms": round(d2h_ms, 4),
                "reorder_ms": round(reorder_ms, 4),
                "combine_ms": round(combine_ms, 4),
                "end_to_end_ms": round(end_to_end_ms, 4),
                "status_check_ms": round(status_check_ms, 4),
                "round_count": len(rounds),
                "active_cores_per_round": [r["active_cores"] for r in rounds],
                "task_count": len(plan["tasks"]),
                "coverage_count": assembled["coverage_count"],
                "expected_count": assembled["expected_count"],
                "unfused_max_abs": unfused_verify["max_abs_error"],
                "unfused_max_ratio": unfused_verify["max_tolerance_ratio"],
                "fusion": fusion,
                "rounds": round_records,
                "err_event_hex": err_after,
                "_slot_F": slot_F,
                "_Y32": Y32,
            }

        samples = []
        slot_final = None
        y_final = None
        total = int(args.warmup) + int(args.samples)
        for i in range(total):
            rec = execute_request()
            slot_final = rec.pop("_slot_F")
            y_final = rec.pop("_Y32")
            rec["sample"] = i
            rec["measured"] = i >= int(args.warmup)
            samples.append(rec)
            if args.save_arrays and i == total - 1:
                np.save(out / "slot_F_final.npy", slot_final)
                np.save(out / "Y_final.npy", y_final)
        result["samples"] = samples
        measured = [r for r in samples if r["measured"]]
        metrics = ("dispatch_ms", "h2d_ms", "compute_wall_ms", "d2h_ms", "reorder_ms", "combine_ms", "end_to_end_ms", "status_check_ms")
        summary = {}
        for key in metrics:
            vals = np.asarray([r[key] for r in measured], dtype=np.float64)
            summary[key] = {"n": int(vals.size), "min": float(vals.min()), "p50": float(np.percentile(vals, 50)),
                            "p95": float(np.percentile(vals, 95)), "max": float(vals.max()), "mean": float(vals.mean())}
        cc = np.asarray([r["compute_card_us_sum"] for r in measured], dtype=np.float64)
        summary["compute_card_us_sum"] = {"n": int(cc.size), "min": float(cc.min()),
                                          "p50": float(np.percentile(cc, 50)),
                                          "p95": float(np.percentile(cc, 95)),
                                          "max": float(cc.max()), "mean": float(cc.mean())}
        result["summary"] = summary
        # Leak check and explicit resource release only after all jobs confirmed complete.
        for core in range(4):
            for buf in reversed(all_allocs[core]):
                raw.free(buf.ep_paddr)
            all_allocs[core].clear()
        core_items.clear()
        ping_after = raw.ping()
        result["used_bytes_bank_after_free"] = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {str(c): result["used_bytes_bank_after_free"][c] - used0[c] for c in range(4)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        if not result["leak_ok"]:
            raise RuntimeError(f"DRAM leak: {result['leak_bytes_banks']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
        if raw is not None and safe_to_free:
            for core in range(4):
                for buf in reversed(all_allocs.get(core, [])):
                    try:
                        raw.free(buf.ep_paddr)
                    except Exception:
                        pass
                all_allocs[core] = []
            core_items.clear()
    finally:
        if raw is not None:
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = f"{type(exc).__name__}: {exc}"
        try:
            health_after = _health(dev_path, out, "after")
            result["health_after"] = health_after
            if not health_after.get("exact_match") or health_after.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = f"{type(exc).__name__}: {exc}"
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            hb, ha = result["health_before"], result["health_after"]
            pre = hb.get("wall_monotonic_ms") or hb.get("elapsed_ms") or 0.0
            post = ha.get("wall_monotonic_ms") or ha.get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": (post / pre) if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "route": route_name, "scheduling": schedule,
                      "ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "summary": result.get("summary")}, indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else (4 if result.get("failure_class") in ("health_before", "health_after", "health_degradation") else 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=D_ROOT_DEFAULT)
    pp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    pp.add_argument("--c-root", type=Path, default=C_ROOT_DEFAULT)
    rp = sub.add_parser("run")
    rp.add_argument("--root", type=Path, default=D_ROOT_DEFAULT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--route", required=True)
    rp.add_argument("--scheduling", required=True, choices=["parallel", "serial"])
    rp.add_argument("--warmup", type=int, default=3)
    rp.add_argument("--samples", type=int, default=10)
    rp.add_argument("--timeout-ms", type=int, default=2000)
    rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--purpose", required=True)
    rp.add_argument("--save-arrays", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        rep = prepare(args.root, args.a_root, args.c_root)
        print(json.dumps({"ok": True, "experts": list(rep["experts"]), "routes": list(rep["routes"])},
                         indent=2))
        return 0
    return run_scenario(args)


if __name__ == "__main__":
    raise SystemExit(main())
