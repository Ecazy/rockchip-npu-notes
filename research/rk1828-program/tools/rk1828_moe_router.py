#!/usr/bin/env python3
"""Stage G: real Qwen4 layer-0 Router on pinned BF16 gate.weight, dynamic routes,
independent CPU/torch alignment, and real-load placement/scheduling analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402

A_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-A"
E_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-e"
R_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-router"
HIDDEN = 2048
NUM_EXPERTS = 256
TOP_K = 8
LAYER = 0
ROUTER_KEY = "model.language_model.layers.0.mlp.gate.weight"
ROUTER_SHARD = "model-00033-of-00033.safetensors"
ROUTER_DTYPE = "BF16"
ROUTER_SHAPE = [256, 2048]
MS_REV = "be841953a262e728c8cee0ce171d052a070ad512"
MS_URL_BASE = f"https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/{MS_REV}/"
HF_URL_BASE = f"https://hf-mirror.com/{MR.MODEL_ID}/resolve/{MR.MODEL_REVISION}/"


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


def _http_range(url: str, start: int, end: int, *, attempts: int = 4) -> tuple[bytes, dict]:
    last = None
    for k in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "User-Agent": "curl/8.5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = int(getattr(resp, "status", 0))
                headers = {kk.lower(): vv for kk, vv in resp.headers.items()}
                data = resp.read()
            if len(data) != (end - start + 1):
                raise RuntimeError(f"short range {len(data)} != {end - start + 1}")
            if status not in (200, 206):
                raise RuntimeError(f"HTTP status {status}")
            return data, headers
        except BaseException as exc:
            last = exc
            time.sleep(1.0 + k)
    raise RuntimeError(f"range fetch failed {url} [{start},{end}]: {last}")


def fetch_router_weight(root: Path) -> dict:
    rdir = root / "router"
    rdir.mkdir(parents=True, exist_ok=True)
    weight_path = rdir / "layer0_router_gate_weight.bf16.bin"
    meta_path = rdir / "router_weight_metadata.json"
    if weight_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("sha256") == _sha_file(weight_path):
            return meta
    header_recs = {}
    fetched = {}
    for label, base in (("modelscope", MS_URL_BASE), ("hf_mirror", HF_URL_BASE)):
        url = base + ROUTER_SHARD
        h8, h8_hdr = _http_range(url, 0, 7)
        n = struct.unpack("<Q", h8)[0]
        header_bytes, hdr_h = _http_range(url, 8, 8 + n - 1)
        header = json.loads(header_bytes)
        ent = header[ROUTER_KEY]
        if ent["dtype"] != ROUTER_DTYPE or ent["shape"] != ROUTER_SHAPE:
            raise RuntimeError(f"unexpected router tensor header {label}: {ent}")
        data_start = 8 + n
        s, e = ent["data_offsets"]
        abs_s, abs_e = data_start + s, data_start + e - 1
        data, data_hdr = _http_range(url, abs_s, abs_e)
        if len(data) != ROUTER_SHAPE[0] * ROUTER_SHAPE[1] * 2:
            raise RuntimeError(f"bad router weight bytes {len(data)}")
        (rdir / f"shard33_header.{label}.json").write_text(json.dumps(header_bytes.decode(), indent=2) + "\n")
        header_recs[label] = {
            "url": url, "header_len": int(n), "data_start": int(data_start),
            "tensor_entry": ent, "absolute_range": [int(abs_s), int(abs_e)],
            "header_sha256": _sha_bytes(header_bytes), "range_headers": data_hdr,
        }
        fetched[label] = data
    if fetched["modelscope"] != fetched["hf_mirror"]:
        raise RuntimeError("router weight differs between pinned ModelScope and hf-mirror")
    data = fetched["modelscope"]
    weight_path.write_bytes(data)
    meta = {
        "schema": "rk1828-moe-router-weight-v1",
        "model": MR.MODEL_ID, "layer": LAYER, "key": ROUTER_KEY,
        "frozen_hf_revision": MR.MODEL_REVISION, "modelscope_revision": MS_REV,
        "dtype": ROUTER_DTYPE, "shape": ROUTER_SHAPE,
        "bytes": len(data), "sha256": _sha_bytes(data),
        "pinned_local_vs_hf_mirror_byte_identical": True,
        "sources": header_recs,
        "path": str(weight_path.relative_to(root)),
    }
    _write_json(meta_path, meta)
    return meta


def load_router_weight_fp32(root: Path) -> np.ndarray:
    meta = json.loads((root / "router/router_weight_metadata.json").read_text())
    p = root / meta["path"]
    data = p.read_bytes()
    if _sha_bytes(data) != meta["sha256"]:
        raise RuntimeError("router weight sha256 mismatch")
    bits = np.frombuffer(data, dtype="<u2").reshape(ROUTER_SHAPE)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def softmax_fp32(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp((x - m).astype(np.float32)).astype(np.float32)
    return (e / np.sum(e, axis=-1, keepdims=True, dtype=np.float32)).astype(np.float32)


def independent_router_fp32(X_fp16: np.ndarray, W_fp32: np.ndarray) -> dict:
    if X_fp16.ndim != 2 or X_fp16.shape[1] != HIDDEN or X_fp16.dtype != np.float16:
        raise ValueError(f"X must be [T,{HIDDEN}] float16, got {X_fp16.shape}/{X_fp16.dtype}")
    x32 = X_fp16.astype(np.float32)
    # Independent deterministic FP32 K-sequential accumulation against W^T.
    logits = MR.sequential_fp32_matmul(x32, np.ascontiguousarray(W_fp32.T))
    probs = softmax_fp32(logits)
    order = np.argsort(-probs, axis=1, kind="stable")
    top_idx = order[:, :TOP_K].astype(np.int32)
    top_probs = np.take_along_axis(probs, top_idx, axis=1)
    denom = np.sum(top_probs, axis=1, keepdims=True, dtype=np.float32)
    alpha = (top_probs / denom).astype(np.float32)
    margin_prob = (np.take_along_axis(probs, order[:, TOP_K - 1:TOP_K], axis=1)[:, 0] -
                   np.take_along_axis(probs, order[:, TOP_K:TOP_K + 1], axis=1)[:, 0]).astype(np.float32)
    top9 = np.take_along_axis(probs, order[:, :TOP_K + 1], axis=1)
    return {"logits": logits, "probs": probs, "ids": top_idx, "alpha": alpha,
            "top_probs": top_probs, "margin_prob": margin_prob, "top9_probs": top9}


def torch_router_reference(X_fp16: np.ndarray, W_fp32: np.ndarray, *, bf16: bool = False) -> dict:
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(X_fp16.astype(np.float32)))
    w = torch.from_numpy(np.ascontiguousarray(W_fp32))
    if bf16:
        x = x.to(torch.bfloat16)
        w = w.to(torch.bfloat16)
    logits = F.linear(x, w)
    probs = torch.softmax(logits, dtype=torch.float32, dim=-1)
    top_val, top_idx = torch.topk(probs, TOP_K, dim=-1)
    norm = top_val / top_val.sum(dim=-1, keepdim=True)
    out_weights = norm.to(logits.dtype) if bf16 else norm
    return {
        "logits": logits.float().numpy(),
        "logits_dtype": str(logits.dtype),
        "probs": probs.numpy(),
        "ids": top_idx.to(torch.int32).numpy(),
        "alpha": norm.numpy().astype(np.float32),
        "upstream_weights": out_weights.float().numpy().astype(np.float32),
    }


def _compare_array(actual: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> dict:
    rep = MR.compare_tensors(actual, ref, atol, rtol)
    return {"ok": rep["ok"], "max_abs": rep["max_abs_error"],
            "max_ratio": rep["max_tolerance_ratio"], "exceeds": rep["exceeds_count"],
            "atol": atol, "rtol": rtol}


def compare_router_routes(ind: dict, torch_fp32: dict, torch_bf16: dict,
                          budget: dict, X_fp16: np.ndarray, W_fp32: np.ndarray) -> dict:
    T = int(ind["ids"].shape[0])
    ids = ind["ids"]
    logits_diff = np.abs(ind["logits"] - torch_fp32["logits"]).astype(np.float64)
    probs_diff = np.abs(ind["probs"] - torch_fp32["probs"]).astype(np.float64)
    top_idx = np.take_along_axis(ind["probs"], ids, axis=1)
    ref_top = np.take_along_axis(torch_fp32["probs"], torch_fp32["ids"], axis=1)
    top_weight_diff = np.abs(ind["alpha"] - torch_fp32["alpha"]).astype(np.float64)
    fp32_ok = {
        "logits": _compare_array(ind["logits"], torch_fp32["logits"], budget["logits"]["atol"], budget["logits"]["rtol"]),
        "probs": _compare_array(ind["probs"], torch_fp32["probs"], budget["probs"]["atol"], budget["probs"]["rtol"]),
        "top8_weights": _compare_array(ind["alpha"], torch_fp32["alpha"],
                                       budget["top8_weights"]["atol"], budget["top8_weights"]["rtol"]),
        "ids_exact": bool(np.array_equal(ind["ids"], torch_fp32["ids"])),
        "ids_slot_mismatches": int(np.count_nonzero(ind["ids"] != torch_fp32["ids"])),
        "id_mismatch_tokens": [int(t) for t in np.where((ind["ids"] != torch_fp32["ids"]).any(axis=1))[0]],
    }
    # BF16 upstream dtype path: distinguish set changes, order-only changes, and exact order.
    same_id_slots = 0; same_id_tokens = 0
    ordered_mism = []; order_only = []; set_mismatch = []
    weight_diffs = []; matched_set_weight_diffs = []
    for t in range(T):
        a = ind["ids"][t].tolist(); b = torch_bf16["ids"][t].tolist()
        if a == b:
            same_id_tokens += 1; same_id_slots += TOP_K
            weight_diffs.append(float(np.max(np.abs(ind["alpha"][t] - torch_bf16["upstream_weights"][t]))))
        common = set(a) & set(b)
        same_id_slots += len(common)
        if set(a) == set(b):
            # Compare weights by expert id so ordering-only differences do not pollute weight error.
            wa = {a_i: float(ind["alpha"][t, j]) for j, a_i in enumerate(a)}
            wb = {b_i: float(torch_bf16["upstream_weights"][t, j]) for j, b_i in enumerate(b)}
            matched_set_weight_diffs.append(max(abs(wa[e] - wb[e]) for e in common))
            if a != b:
                rec = {"token": t, "fp32_ids": a, "bf16_ids": b,
                       "fp32_margin_prob": float(ind["margin_prob"][t])}
                ordered_mism.append(rec); order_only.append(rec)
        else:
            rec = {"token": t, "fp32_ids": a, "bf16_ids": b,
                   "fp32_margin_prob": float(ind["margin_prob"][t]),
                   "common_slots": len(common),
                   "fp32_only": sorted(set(a) - set(b)),
                   "bf16_only": sorted(set(b) - set(a))}
            ordered_mism.append(rec); set_mismatch.append(rec)
    bf16_logits_f32 = torch_bf16["logits"]
    bf16_compare = {
        "upstream_logits_dtype": torch_bf16["logits_dtype"],
        "logits_fp32_candidate_vs_bf16_ref_max_abs": float(np.max(np.abs(ind["logits"] - bf16_logits_f32))),
        "logits_fp32_route_vs_bf16_ref_path_note": "independent FP32 router vs torch BF16 F.linear output",
        "ids_exact_slot_count": int(same_id_slots),
        "ids_total_slots": int(T * TOP_K),
        "ids_exact_slot_frac": float(same_id_slots / (T * TOP_K)),
        "ids_exact_tokens": int(same_id_tokens),
        "tokens_total": int(T),
        "set_exact_tokens": int(T - len(set_mismatch)),
        "order_only_mismatch_tokens": len(order_only),
        "set_mismatch_tokens": len(set_mismatch),
        "ordered_mismatch_tokens": ordered_mism,
        "order_only_tokens": order_only,
        "set_mismatch_details": set_mismatch,
        "matched_exact_token_weight_max_abs": float(max(weight_diffs)) if weight_diffs else None,
        "matched_exact_token_weight_mean_abs": float(np.mean(weight_diffs)) if weight_diffs else None,
        "matched_set_weight_max_abs": float(max(matched_set_weight_diffs)) if matched_set_weight_diffs else None,
        "matched_set_weight_mean_abs": float(np.mean(matched_set_weight_diffs)) if matched_set_weight_diffs else None,
        "upstream_bf16_weights_row_sum_max_abs_err": float(np.max(np.abs(
            torch_bf16["upstream_weights"].astype(np.float64).sum(axis=1) - 1.0))),
    }
    return {
        "T": T,
        "fp32_upstream_reference": fp32_ok,
        "independent_fp32_detail": {
            "logits_max_abs": float(logits_diff.max()),
            "logits_mean_abs": float(logits_diff.mean()),
            "probs_max_abs": float(probs_diff.max()),
            "top8_weights_max_abs": float(top_weight_diff.max()),
            "alpha_row_sum_max_abs_err": float(np.max(np.abs(
                ind["alpha"].astype(np.float64).sum(axis=1) - 1.0))),
            "min_margin_prob_rank8_rank9": float(ind["margin_prob"].min()),
            "near_tie_tokens_lt_1e-5": int(np.count_nonzero(ind["margin_prob"] < 1e-5)),
            "near_tie_tokens_lt_1e-4": int(np.count_nonzero(ind["margin_prob"] < 1e-4)),
            "logits_min": float(ind["logits"].min()), "logits_max": float(ind["logits"].max()),
        },
        "bf16_upstream_dtype_check": bf16_compare,
    }


def make_routes(a_root: Path) -> dict:
    routes = {}
    sample_t8 = np.load(a_root / "inputs/sample_T8.npy")
    validation_t16 = np.load(a_root / "inputs/validation_T16.npy")
    calibration_t32 = np.load(a_root / "inputs/calibration_T32.npy")
    rng = np.random.default_rng(2026121910)
    t128 = rng.standard_normal((128, HIDDEN)).astype(np.float16)
    rng2 = np.random.default_rng(2026121911)
    t1024 = rng2.standard_normal((1024, HIDDEN)).astype(np.float16)
    routes["router_T8_sample"] = {"X": sample_t8, "device_reference": True,
        "desc": "T=8 frozen Stage-A sample_T8 hidden states through real layer-0 router gate.weight (pinned BF16)"}
    routes["router_T16_validation"] = {"X": validation_t16, "device_reference": True,
        "desc": "T=16 frozen Stage-A validation_T16 hidden states through real layer-0 router gate.weight"}
    routes["router_T32_calibration"] = {"X": calibration_t32, "device_reference": True,
        "desc": "T=32 frozen Stage-A calibration_T32 hidden states through real layer-0 router gate.weight"}
    routes["router_T128_seed2026121910"] = {"X": t128, "device_reference": False,
        "desc": "T=128 deterministic Gaussian FP16 seed 2026121910 through real layer-0 router gate.weight (load/scheduling analysis; no device reference)"}
    routes["router_T1024_seed2026121911"] = {"X": t1024, "device_reference": False,
        "desc": "T=1024 deterministic Gaussian FP16 seed 2026121911 through real layer-0 router gate.weight (load/scheduling analysis; no device reference)"}
    return routes


def placement_simulations(ids: np.ndarray, counts: np.ndarray) -> dict:
    T = int(ids.shape[0])
    experts = list(range(NUM_EXPERTS))
    def owner_contiguous():
        return {e: e // 64 for e in experts}
    def owner_strided():
        return {e: e % 4 for e in experts}
    def owner_balanced():
        # Greedy token-load balance with capacity 64 experts/core; tie by expert id.
        owner = {}
        rem = {c: 64 for c in range(4)}
        loads = {c: 0 for c in range(4)}
        for e in sorted(experts, key=lambda x: (-int(counts[x]), x)):
            cands = [c for c in range(4) if rem[c] > 0]
            c = min(cands, key=lambda c: (loads[c], rem[c], c))
            owner[e] = c; rem[c] -= 1; loads[c] += int(counts[e])
        return owner
    def owner_hotpack():
        order = sorted(experts, key=lambda x: (-int(counts[x]), x))
        return {e: i // 64 for i, e in enumerate(order)}
    policies = {
        "contiguous_e64_current": owner_contiguous(),
        "strided_mod4": owner_strided(),
        "balanced_greedy_count": owner_balanced(),
        "hotpack_sorted_chunks": owner_hotpack(),
    }
    out = {}
    for name, owner in policies.items():
        resident = {c: sorted([e for e in experts if owner[e] == c]) for c in range(4)}
        tok_load = {str(c): int(sum(int(counts[e]) for e in resident[c])) for c in range(4)}
        task_load = {str(c): int(sum((int(counts[e]) + 7) // 8 for e in resident[c])) for c in range(4)}
        rounds = max(task_load.values())
        total_tasks = sum(task_load.values())
        # Validate with actual dispatch_plan when T is manageable.
        plan = MD.dispatch_plan(np.zeros((T, HIDDEN), dtype=np.float16), ids,
                                np.full((T, TOP_K), 1.0 / TOP_K, dtype=np.float32),
                                resident_by_core=resident, tol=1e-5) if T <= 128 else None
        out[name] = {
            "resident_by_core": {str(c): resident[c] for c in range(4)},
            "resident_counts": {str(c): len(resident[c]) for c in range(4)},
            "per_core_token_slots": tok_load,
            "per_core_tasks": task_load,
            "total_tasks": int(total_tasks),
            "rounds_max_core_tasks": int(rounds),
            "core_utilization_tasks_over_4rounds": float(total_tasks / (4.0 * rounds)) if rounds else None,
            "max_over_mean_core_load": float(max(task_load.values()) / (total_tasks / 4.0)) if total_tasks else None,
            "dispatch_plan_rounds": len(plan["rounds"]) if plan else None,
            "dispatch_plan_tasks": len(plan["tasks"]) if plan else None,
            "dispatch_plan_core_task_counts": {
                str(c): sum(1 for t in plan["tasks"].values() if int(t["core"]) == c)
                for c in range(4)} if plan else None,
        }
    return {"T": T, "policies": out}


def prepare(root: Path, a_root: Path, e_root: Path) -> dict:
    root = root.resolve(); a_root = a_root.resolve(); e_root = e_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "routes").mkdir(exist_ok=True)
    # Stage E frozen budget and prepare manifest are reused read-only for device execution.
    (root / "budget").mkdir(exist_ok=True)
    shutil.copyfile(e_root / "budget/frozen_budget.json", root / "budget/frozen_budget.json")
    shutil.copyfile(e_root / "prepare_manifest.json", root / "prepare_manifest.json")
    experts_link = root / "experts"
    if not experts_link.exists():
        rel = Path("../2026-12-19-moe-stage-e/experts")
        experts_link.symlink_to(rel, target_is_directory=True)
    router_budget = {
        "schema": "rk1828-moe-router-frozen-budget-v1",
        "frozen_before_device_run": True,
        "logits": {"atol": 5.0e-4, "rtol": 1.0e-4,
                   "criterion": "finite and |independent_fp32_logits - torch_fp32_linear_logits| <= atol + rtol*|torch|",
                   "source": "FP32 accumulation-order budget for 2048-term dot product; frozen before router route device run"},
        "probs": {"atol": 1.0e-6, "rtol": 1.0e-4,
                  "source": "softmax propagation from FP32 logits budget"},
        "top8_weights": {"atol": 1.0e-6, "rtol": 1.0e-4,
                         "source": "normalized top-8 FP32 probabilities before upstream BF16 output cast"},
        "device_expert_F": json.loads((e_root / "budget/frozen_budget.json").read_text()),
    }
    _write_json(root / "budget/router_budget.json", router_budget)
    t0 = time.time()
    weight_meta = fetch_router_weight(root)
    W = load_router_weight_fp32(root)
    routes = make_routes(a_root)
    compare_all = {}
    route_metas = {}
    ref_routes = {}
    for name, spec in routes.items():
        X = np.ascontiguousarray(spec["X"], dtype=np.float16)
        t_r0 = time.monotonic()
        ind = independent_router_fp32(X, W)
        router_ms_ind = (time.monotonic() - t_r0) * 1000.0
        t_t0 = time.monotonic()
        tf32 = torch_router_reference(X, W, bf16=False)
        torch_fp32_ms = (time.monotonic() - t_t0) * 1000.0
        t_b0 = time.monotonic()
        tbf = torch_router_reference(X, W, bf16=True)
        torch_bf16_ms = (time.monotonic() - t_b0) * 1000.0
        cmp = compare_router_routes(ind, tf32, tbf, router_budget, X, W)
        cmp["timings_ms"] = {"independent_fp32": round(router_ms_ind, 4),
                             "torch_fp32_reference": round(torch_fp32_ms, 4),
                             "torch_bf16_reference": round(torch_bf16_ms, 4)}
        compare_all[name] = cmp
        rdir = root / "routes" / name
        rdir.mkdir(parents=True, exist_ok=True)
        np.save(rdir / "X.npy", X)
        np.save(rdir / "ids.npy", np.ascontiguousarray(ind["ids"], dtype=np.int32))
        np.save(rdir / "alpha.npy", np.ascontiguousarray(ind["alpha"], dtype=np.float32))
        np.save(rdir / "logits.npy", np.ascontiguousarray(ind["logits"], dtype=np.float32))
        np.save(rdir / "router_probs.npy", np.ascontiguousarray(ind["probs"], dtype=np.float32))
        counts = np.bincount(ind["ids"].reshape(-1), minlength=NUM_EXPERTS)
        hist = {
            "expert_counts": counts.tolist(),
            "used_experts": int(np.count_nonzero(counts)),
            "min_count": int(counts.min()), "max_count": int(counts.max()),
            "mean_count": float(counts.mean()), "std_count": float(counts.std()),
            "top12": [{"expert": int(e), "count": int(counts[e])}
                      for e in np.argsort(-counts)[:12]],
            "core_load_current_contiguous": {
                str(c): int(counts[64 * c:64 * (c + 1)].sum()) for c in range(4)},
        }
        meta = {
            "name": name, "description": spec["desc"], "T": int(X.shape[0]),
            "hidden": HIDDEN, "top_k": TOP_K,
            "router_weight_sha256": weight_meta["sha256"],
            "router_key": ROUTER_KEY,
            "dtype_semantics": "Router input is frozen FP16 hidden states promoted to FP32; gate.weight BF16 promoted to FP32; FP32 logits/softmax/topk/normalize pre-BF16-cast used as alpha.",
            "ids_sha256": _sha_bytes(np.ascontiguousarray(ind["ids"], dtype="<i4").tobytes()),
            "alpha_sha256": _sha_bytes(np.ascontiguousarray(ind["alpha"], dtype="<f4").tobytes()),
            "X_sha256": _sha_bytes(X.tobytes()),
            "load": hist,
            "near_tie": {
                "min_margin_prob_rank8_rank9": float(ind["margin_prob"].min()),
                "near_tie_tokens_lt_1e-5": int(np.count_nonzero(ind["margin_prob"] < 1e-5)),
                "near_tie_tokens_lt_1e-4": int(np.count_nonzero(ind["margin_prob"] < 1e-4)),
            },
            "upstream_alignment": {
                "fp32_ids_exact": cmp["fp32_upstream_reference"]["ids_exact"],
                "fp32_ids_slot_mismatches": cmp["fp32_upstream_reference"]["ids_slot_mismatches"],
                "bf16_ids_exact_slots": cmp["bf16_upstream_dtype_check"]["ids_exact_slot_count"],
                "bf16_ids_total_slots": cmp["bf16_upstream_dtype_check"]["ids_total_slots"],
                "bf16_ordered_mismatch_tokens": len(cmp["bf16_upstream_dtype_check"]["ordered_mismatch_tokens"]),
                "bf16_order_only_mismatch_tokens": cmp["bf16_upstream_dtype_check"]["order_only_mismatch_tokens"],
                "bf16_set_mismatch_tokens": cmp["bf16_upstream_dtype_check"]["set_mismatch_tokens"],
                "alpha_row_sum_max_abs_err": cmp["independent_fp32_detail"]["alpha_row_sum_max_abs_err"],
            },
            "device_reference_available": bool(spec["device_reference"]),
        }
        if spec["device_reference"]:
            ref_routes[name] = {"X": X, "ids": ind["ids"], "alpha": ind["alpha"]}
            # Validate route with Stage-E dispatcher immediately.
            v = MD.validate_route(X, ind["ids"], ind["alpha"], resident_experts=list(range(NUM_EXPERTS)), top_k=TOP_K)
            meta["route_validation"] = {"T": v["T"], "rows": v["rows"], "ok": True}
        route_metas[name] = meta
        _write_json(rdir / "route_meta.json", meta)
        print(f"router route {name}: T={X.shape[0]} used={hist['used_experts']} "
              f"max_load={hist['max_count']} min_load={hist['min_count']} fp32_mismatch={cmp['fp32_upstream_reference']['ids_slot_mismatches']} "
              f"bf16_set_mismatch_tokens={cmp['bf16_upstream_dtype_check']['set_mismatch_tokens']} order_only={cmp['bf16_upstream_dtype_check']['order_only_mismatch_tokens']}",
              file=sys.stderr, flush=True)
    _write_json(root / "router_compare.json", compare_all)

    # Independent FP32 CPU expert references for small dynamic routes using Stage-E real weights.
    t_ref0 = time.time()
    MF._build_all_references(root, ref_routes)
    ref_ms = (time.time() - t_ref0) * 1000.0
    for name in ref_routes:
        rdir = root / "routes" / name / "reference"
        route_metas[name]["reference"] = {
            "files": {p.name: _sha_file(p) for p in sorted(rdir.iterdir()) if p.is_file()},
            "slot_F_shape": list(np.load(rdir / "slot_F.npy").shape),
            "fused_fp32_shape": list(np.load(rdir / "fused_fp32.npy").shape),
        }
        _write_json(root / "routes" / name / "route_meta.json", route_metas[name])

    # Load distribution and placement/scheduling simulation on real router routes.
    placement = {}
    for name in ("router_T32_calibration", "router_T128_seed2026121910", "router_T1024_seed2026121911"):
        ids = np.load(root / "routes" / name / "ids.npy")
        counts = np.bincount(ids.reshape(-1), minlength=NUM_EXPERTS)
        placement[name] = placement_simulations(ids, counts)
    _write_json(root / "placement_simulation.json", placement)

    router_manifest = {
        "schema": "rk1828-moe-router-prepare-v1",
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION, "layer": LAYER,
        "router_weight": weight_meta,
        "router_budget": router_budget,
        "router_budget_sha256": _sha_file(root / "budget/router_budget.json"),
        "routes": route_metas,
        "router_compare": compare_all,
        "placement_simulation": placement,
        "experts_source": "symlink to results/2026-12-19-moe-stage-e/experts (frozen real 256 experts)",
        "stage_e_prepare_manifest_sha256": _sha_file(root / "prepare_manifest.json"),
        "stage_e_budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "references_ms": round(ref_ms, 3),
        "total_prepare_ms": round((time.time() - t0) * 1000.0, 3),
    }
    _write_json(root / "router_manifest.json", router_manifest)
    return router_manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=R_ROOT_DEFAULT)
    pp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    pp.add_argument("--e-root", type=Path, default=E_ROOT_DEFAULT)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        rep = prepare(args.root, args.a_root, args.e_root)
        print(json.dumps({"ok": True, "routes": list(rep["routes"]),
                          "router_weight_sha256": rep["router_weight"]["sha256"],
                          "total_prepare_ms": rep["total_prepare_ms"]}, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
