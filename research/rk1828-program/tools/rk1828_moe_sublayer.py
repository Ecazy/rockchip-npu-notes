#!/usr/bin/env python3
"""Batch 2: complete Qwen4 MoE sublayer baseline (routed Top-8 + shared expert FFN + shared gate)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_chain as CH  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
A_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-A"
E_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-e"
B1_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-baseline1"
R_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-router"
S_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-baseline2"
HIDDEN = 2048
INTERMEDIATE = 512
TOP_K = 8
M = 8
ALL_EXPERTS = list(range(256))
FULL_RESIDENT_BY_CORE = {c: list(range(64 * c, 64 * (c + 1))) for c in range(4)}
SHARD32 = "model-00032-of-00033.safetensors"
SHARED_KEYS = {
    "gate_up": "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "up": "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
    "down": "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
    "gate": "model.language_model.layers.0.mlp.shared_expert_gate.weight",
}
CORRECTNESS_ROUTES = [
    "R_T1_sample", "R_T8_sample", "R_T16_validation", "R_T32_calibration",
    "R_T128_seed2026121910", "R_T8_alt", "R_T16_alt", "R_T32_alt", "R_T128_alt",
]
CONDITION_ROUTES = [
    "R_T1_sample", "R_T8_sample", "R_T16_validation", "R_T32_calibration",
    "R_T128_seed2026121910",
]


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


# ---------------------------------------------------------------------------
# Shared expert weights and independent CPU references
# ---------------------------------------------------------------------------
def fetch_shared_weights(root: Path) -> dict:
    sdir = root / "shared"
    rdir = sdir / "raw"
    rdir.mkdir(parents=True, exist_ok=True)
    meta_path = sdir / "shared_weight_metadata.json"
    files = {
        "gate_up": ("layer0_shared_gate_proj.bf16.bin", [512, 2048]),
        "up": ("layer0_shared_up_proj.bf16.bin", [512, 2048]),
        "down": ("layer0_shared_down_proj.bf16.bin", [2048, 512]),
        "gate": ("layer0_shared_expert_gate_weight.bf16.bin", [1, 2048]),
    }
    headers = {}
    fetched = {k: {} for k in files}
    tensor_entries = {}
    for source, base in (("modelscope", MF.MS_URL_BASE), ("hf_mirror", RT.HF_URL_BASE)):
        url = base + SHARD32
        h8, _ = _http_range(url, 0, 7)
        n = struct.unpack("<Q", h8)[0]
        hb, _ = _http_range(url, 8, 8 + n - 1)
        header = json.loads(hb)
        data_start = 8 + n
        headers[source] = {
            "url": url, "header_len": int(n), "data_start": int(data_start),
            "header_sha256": _sha_bytes(hb), "key_entries": {},
        }
        for label, key in SHARED_KEYS.items():
            ent = header[key]
            if ent["dtype"] != "BF16" or ent["shape"] != files[label][1]:
                raise RuntimeError(f"unexpected shared tensor header {source} {key}: {ent}")
            s, e = ent["data_offsets"]
            abs_s, abs_e = data_start + s, data_start + e - 1
            data, rh = _http_range(url, abs_s, abs_e)
            fetched[label][source] = data
            headers[source]["key_entries"][label] = {
                "key": key, "tensor_entry": ent, "absolute_range": [abs_s, abs_e],
                "range_headers": rh,
            }
            tensor_entries.setdefault(label, ent)
    out_files = {}
    for label, (fname, shape) in files.items():
        if fetched[label]["modelscope"] != fetched[label]["hf_mirror"]:
            raise RuntimeError(f"shared tensor {label} differs between ModelScope and hf-mirror")
        data = fetched[label]["modelscope"]
        if len(data) != shape[0] * shape[1] * 2:
            raise RuntimeError(f"bad bytes for shared {label}: {len(data)}")
        p = rdir / fname
        p.write_bytes(data)
        out_files[label] = {"path": str(p.relative_to(root)), "bytes": len(data),
                            "sha256": _sha_bytes(data), "shape": shape, "dtype": "BF16"}
    # Combined gate_up [1024,2048] in upstream gate-then-up row order for existing converter.
    gate_up_bytes = (rdir / files["gate_up"][0]).read_bytes() + (rdir / files["up"][0]).read_bytes()
    p_gu = rdir / "layer0_shared_gate_up_proj.bf16.bin"
    p_gu.write_bytes(gate_up_bytes)
    out_files["gate_up_combined"] = {"path": str(p_gu.relative_to(root)), "bytes": len(gate_up_bytes),
                                     "sha256": _sha_bytes(gate_up_bytes), "shape": [1024, 2048], "dtype": "BF16"}
    bits_gu = np.frombuffer(gate_up_bytes, dtype="<u2").reshape(1024, 2048)
    bits_dn = np.frombuffer((rdir / files["down"][0]).read_bytes(), dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(bits_gu, bits_dn)
    packed_dir = sdir / "weights/packed"
    packed_dir.mkdir(parents=True, exist_ok=True)
    packed_meta = {}
    for wn, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)), ("Wd", wd, (512, 2048))):
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        p = packed_dir / f"{wn}.packed.bin"
        p.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        if not np.array_equal(back.view("<u2"), arr.view("<u2")):
            raise RuntimeError(f"shared pack/unpack mismatch {wn}")
        packed_meta[wn] = {"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                           "sha256": _sha_file(p), "shape": list(shape), "dtype": "FP16",
                           "pack_unpack_bitwise_identical": True}
    gate_bits = np.frombuffer((rdir / files["gate"][0]).read_bytes(), dtype="<u2").reshape(1, 2048)
    gate_fp32 = MR.bf16_bits_to_fp32(gate_bits)
    p_gate = sdir / "gate_weight_fp32.npy"
    np.save(p_gate, gate_fp32)
    meta = {
        "schema": "rk1828-moe-sublayer-shared-weights-v1",
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION, "layer": 0,
        "modelscope_revision": MF.MS_REV, "shard": SHARD32,
        "shared_intermediate_size": INTERMEDIATE,
        "pinned_modelscope_vs_hf_mirror_byte_identical": True,
        "sources": headers,
        "files": out_files,
        "packed_weights": packed_meta,
        "gate_weight_fp32": {"path": str(p_gate.relative_to(root)), "sha256": _sha_file(p_gate),
                             "shape": [1, 2048], "source_bf16_sha256": out_files["gate"]["sha256"]},
        "conversion": "same MR.converted_weights_fp16 (BF16->FP16) and WP.pack_matrix as routed experts; upstream gate_proj rows then up_proj rows",
    }
    _write_json(meta_path, meta)
    return meta


def load_shared_weights(root: Path) -> dict:
    meta = json.loads((root / "shared/shared_weight_metadata.json").read_text())
    sdir = root / "shared"
    layer = int(meta.get("layer", 0))
    gu = np.frombuffer((sdir / f"raw/layer{layer}_shared_gate_up_proj.bf16.bin").read_bytes(),
                       dtype="<u2").reshape(1024, 2048)
    dn = np.frombuffer((sdir / f"raw/layer{layer}_shared_down_proj.bf16.bin").read_bytes(),
                       dtype="<u2").reshape(2048, 512)
    wg_h, wu_h, wd_h = MR.converted_weights_fp16(gu, dn)
    wg_b, wu_b, wd_b = MR.reference_weights_bf16(gu, dn)
    gate_w = np.load(sdir / "gate_weight_fp32.npy")
    return {
        "meta": meta,
        "wg_fp32": wg_h.astype(np.float32), "wu_fp32": wu_h.astype(np.float32), "wd_fp32": wd_h.astype(np.float32),
        "wg_bf32": wg_b.astype(np.float32), "wu_bf32": wu_b.astype(np.float32), "wd_bf32": wd_b.astype(np.float32),
        "gate_w32": gate_w.astype(np.float32),
        "packed": {wn: (sdir / f"weights/packed/{wn}.packed.bin").read_bytes() for wn in ("Wg", "Wu", "Wd")},
        "packed_sha256": {wn: meta["packed_weights"][wn]["sha256"] for wn in ("Wg", "Wu", "Wd")},
    }


def _sigmoid_runtime(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = (1.0 / (1.0 + np.exp(-x[pos]))).astype(np.float32)
    ex = np.exp(x[~pos]).astype(np.float32)
    out[~pos] = (ex / (1.0 + ex)).astype(np.float32)
    return out


def _silu_runtime(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x * _sigmoid_runtime(x)).astype(np.float32)


def shared_forward_runtime_cpu(X_fp16: np.ndarray, sw: dict) -> dict:
    """Runtime CPU shared branch (BLAS FP32 on converted-FP16 weights) used inside timed baseline."""
    x32 = np.ascontiguousarray(X_fp16.astype(np.float32))
    g = x32 @ sw["wg_fp32"]
    u = x32 @ sw["wu_fp32"]
    z = (_silu_runtime(g) * u).astype(np.float32)
    F = (z @ sw["wd_fp32"]).astype(np.float32)
    gate_logit = (x32 @ sw["gate_w32"].T).astype(np.float32)
    gate_sig = _sigmoid_runtime(gate_logit)
    gated = (gate_sig * F).astype(np.float32)
    return {"shared_F": F, "gate_logit": gate_logit, "gate_sigmoid": gate_sig, "gated_shared": gated}


def build_shared_references(root: Path, sw: dict, b1_root: Path) -> tuple[dict, dict]:
    routes_meta = {}
    calibration_stats = {}
    for name in CORRECTNESS_ROUTES:
        src = b1_root / "routes" / name
        dst = root / "routes" / name
        (dst / "reference").mkdir(parents=True, exist_ok=True)
        for fn in ("X.npy", "ids.npy", "alpha.npy", "torch_logits.npy", "torch_probs.npy", "torch_ids.npy", "torch_alpha.npy"):
            shutil.copyfile(src / fn, dst / fn)
        for fn in ("slot_F.npy", "fused_fp32.npy", "fused_fp64.npy"):
            shutil.copyfile(src / "reference" / fn, dst / "reference" / fn)
        meta_src = json.loads((src / "route_meta.json").read_text())
        X = np.load(dst / "X.npy")
        x32 = X.astype(np.float32)
        routed_Y = np.load(dst / "reference/fused_fp32.npy")
        t0 = time.monotonic()
        shared_F = MR.routed_expert_forward(x32, sw["wg_fp32"], sw["wu_fp32"], sw["wd_fp32"])["F"].astype(np.float32)
        shared_F_raw = MR.routed_expert_forward(x32, sw["wg_bf32"], sw["wu_bf32"], sw["wd_bf32"])["F"].astype(np.float32)
        gate_logit = MR.sequential_fp32_matmul(x32, np.ascontiguousarray(sw["gate_w32"].T)).astype(np.float32)
        gate_sig = MR.sigmoid_fp32(gate_logit).astype(np.float32)
        gated = (gate_sig * shared_F).astype(np.float32)
        Y_full = (routed_Y + gated).astype(np.float32)
        gate_sig_raw = MR.sigmoid_fp32(gate_logit).astype(np.float32)
        gated_raw = (gate_sig_raw * shared_F_raw).astype(np.float32)
        Y_full_raw_shared = (routed_Y + gated_raw).astype(np.float32)
        ref_ms = (time.monotonic() - t0) * 1000.0
        # Runtime CPU implementation cross-check (BLAS vs sequential reference).
        cpu_rt = shared_forward_runtime_cpu(X, sw)
        Y_cpu_rt = (routed_Y + cpu_rt["gated_shared"]).astype(np.float32)
        # Torch FP32 upstream formula crosscheck on converted FP16 weights.
        import torch
        import torch.nn.functional as Ftorch
        xt = torch.from_numpy(x32)
        wgt = torch.from_numpy(np.ascontiguousarray(sw["wg_fp32"].T))
        wut = torch.from_numpy(np.ascontiguousarray(sw["wu_fp32"].T))
        wdt = torch.from_numpy(np.ascontiguousarray(sw["wd_fp32"].T))
        gt = Ftorch.linear(xt, wgt); ut = Ftorch.linear(xt, wut)
        zt = torch.nn.functional.silu(gt) * ut
        Ft = Ftorch.linear(zt, wdt).numpy().astype(np.float32)
        gate_lt = Ftorch.linear(xt, torch.from_numpy(np.ascontiguousarray(sw["gate_w32"]))).numpy().astype(np.float32)
        gate_st = torch.nn.functional.sigmoid(torch.from_numpy(gate_lt)).numpy().astype(np.float32)
        Y_torch = (routed_Y + gate_st * Ft).astype(np.float32)
        np.save(dst / "reference/shared_F_fp32.npy", shared_F)
        np.save(dst / "reference/shared_F_raw_bf16_fp32.npy", shared_F_raw)
        np.save(dst / "reference/gate_logit_fp32.npy", gate_logit)
        np.save(dst / "reference/gate_sigmoid_fp32.npy", gate_sig)
        np.save(dst / "reference/gated_shared_fp32.npy", gated)
        np.save(dst / "reference/Y_full_fp32.npy", Y_full)
        np.save(dst / "reference/Y_full_raw_bf16_shared_fp32.npy", Y_full_raw_shared)
        ref_files = {p.name: _sha_file(p) for p in sorted((dst / "reference").iterdir()) if p.is_file()}
        stats = {
            "shared_F_max_abs_cpu_rt_vs_seq": float(np.max(np.abs(cpu_rt["shared_F"] - shared_F))),
            "shared_F_max_ratio_cpu_rt": float(np.max(np.abs(cpu_rt["shared_F"] - shared_F) /
                                                       np.maximum(2e-3 + 2e-4 * np.abs(shared_F), 1e-30))),
            "gate_sig_max_abs_cpu_rt_vs_seq": float(np.max(np.abs(cpu_rt["gate_sigmoid"] - gate_sig))),
            "Y_full_max_abs_cpu_rt_vs_seq": float(np.max(np.abs(Y_cpu_rt - Y_full))),
            "shared_F_max_abs_torch_vs_seq": float(np.max(np.abs(Ft - shared_F))),
            "gate_sig_max_abs_torch_vs_seq": float(np.max(np.abs(gate_st - gate_sig))),
            "Y_full_max_abs_torch_vs_seq": float(np.max(np.abs(Y_torch - Y_full))),
            "shared_F_max_abs_raw_bf16_vs_fp16": float(np.max(np.abs(shared_F_raw - shared_F))),
            "shared_F_max_ratio_raw_bf16_vs_fp16": float(np.max(np.abs(shared_F_raw - shared_F) /
                                                                  np.maximum(0.01 + 0.002 * np.abs(shared_F), 1e-30))),
            "Y_full_max_abs_raw_bf16_shared_vs_fp16_ref": float(np.max(np.abs(Y_full_raw_shared - Y_full))),
            "reference_ms": round(ref_ms, 3),
        }
        if name == "R_T32_calibration":
            calibration_stats = stats
        routes_meta[name] = {
            "name": name, "T": int(X.shape[0]), "source": meta_src.get("description"),
            "X_sha256": _sha_bytes(X.tobytes()), "ids_sha256": _sha_file(dst / "ids.npy"),
            "alpha_sha256": _sha_file(dst / "alpha.npy"),
            "reference_files": ref_files, "stats": stats,
            "definition": "Y_full = routed_top8_fp32 + sigmoid(shared_expert_gate_fp32(X)) * shared_expert_fp32(X); routed uses frozen Stage-E converted-FP16 CPU FP32 reference; shared uses converted-FP16 FP32 sequential reference",
        }
        _write_json(dst / "route_meta.json", routes_meta[name])
        print(f"prepare {name} T={X.shape[0]} ref_ms={stats['reference_ms']} "
              f"cpu_rt_Y_max={stats['Y_full_max_abs_cpu_rt_vs_seq']:.3g} "
              f"torch_Y_max={stats['Y_full_max_abs_torch_vs_seq']:.3g} "
              f"raw_bf16_shared_F_max={stats['shared_F_max_abs_raw_bf16_vs_fp16']:.3g}", file=sys.stderr, flush=True)
    return routes_meta, calibration_stats


# ---------------------------------------------------------------------------
# Offline preparation + frozen budget
# ---------------------------------------------------------------------------
def prepare(root: Path, a_root: Path, e_root: Path, b1_root: Path, router_root: Path) -> dict:
    root = root.resolve(); a_root = a_root.resolve(); e_root = e_root.resolve()
    b1_root = b1_root.resolve(); router_root = router_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "budget").mkdir(exist_ok=True)
    (root / "requests").mkdir(exist_ok=True)
    (root / "routes").mkdir(exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    experts_link = root / "experts"
    if not experts_link.exists():
        experts_link.symlink_to(Path("../2026-12-19-moe-stage-e/experts"), target_is_directory=True)
    t_fetch0 = time.time()
    shared_meta = fetch_shared_weights(root)
    fetch_ms = (time.time() - t_fetch0) * 1000.0
    sw = load_shared_weights(root)
    # Copy router weight/public baseline artifacts from baseline1 (read-only source).
    rdir = root / "router"
    rdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(b1_root / "router/layer0_router_gate_weight.bf16.bin", rdir / "layer0_router_gate_weight.bf16.bin")
    rmeta = json.loads((b1_root / "router/router_weight_metadata.json").read_text())
    rmeta["path"] = "router/layer0_router_gate_weight.bf16.bin"
    _write_json(rdir / "router_weight_metadata.json", rmeta)
    shutil.copyfile(e_root / "budget/frozen_budget.json", root / "budget/stage_e_frozen_budget.json")
    shutil.copyfile(e_root / "prepare_manifest.json", root / "stage_e_prepare_manifest.json")
    shutil.copyfile(b1_root / "budget/frozen_budget.json", root / "budget/baseline1_frozen_budget.json")
    stage_budget = json.loads((root / "budget/stage_e_frozen_budget.json").read_text())
    b1_budget = json.loads((root / "budget/baseline1_frozen_budget.json").read_text())
    router_budget = b1_budget["router"]
    t_routes0 = time.time()
    routes_meta, calib = build_shared_references(root, sw, b1_root)
    routes_ms = (time.time() - t_routes0) * 1000.0
    budget = {
        "schema": "rk1828-moe-sublayer-frozen-budget-v1",
        "frozen_before_device_run": True,
        "expert_F": stage_budget["expert_F"],
        "routed_fusion": stage_budget["fusion"],
        "shared_F_device": {
            "atol": 0.01, "rtol": 0.002,
            "source": "same geometry M=8,K=512,N=2048 FP16 FFN as routed expert; Stage-A frozen F budget envelope",
        },
        "shared_F_cpu": {
            "atol": 0.002, "rtol": 0.0002,
            "source": "offline calibration T32 of runtime BLAS FP32 vs sequential FP32 reference on converted-FP16 shared weights; frozen >4x margin; verified on all routes",
        },
        "gate_cpu": {
            "atol": 0.0005, "rtol": 0.0002,
            "source": "offline calibration T32 of runtime FP32 gate linear+sigmoid vs sequential FP32 reference; frozen >4x margin",
        },
        "final_Y": {
            "criterion": "finite and |Y_actual - Y_ref| <= routed_envelope + |s_act|*(shared_atol + shared_rtol*|F_ref|) + |F_ref|*(gate_atol + gate_rtol*|gate_ref|)",
            "note": "routed_envelope = sum_s alpha_s*(expert_F_atol + expert_F_rtol*|ref_slot_F_s|); shared budget is shared_F_device for device-shared variant and shared_F_cpu for mixed CPU-shared variant",
            "source": "propagated frozen branch envelopes; frozen before first device run",
        },
        "cpu_runtime_calibration_R_T32_calibration": calib,
        "router": router_budget,
        "completion": {
            "require_fresh_zero_header_before_each_submission": True,
            "require_status_4_and_completed_ops_equal_op_count": True,
            "require_core_id_seen_and_polls_done": True,
            "require_err_event_zero_per_round": True,
            "require_per_submission_record_bound_to_request_round_job_task": True,
            "require_unique_final_slot_coverage": True,
            "fast_path": "32-byte DMA telemetry read + reset write + dcache_maint, pre/post checks per task; detailed JSONL archive outside timed window where possible",
        },
    }
    # Assert frozen CPU budgets pass offline calibration with margin.
    if calib.get("shared_F_max_ratio_cpu_rt", 0) > 0.5:
        raise RuntimeError(f"shared CPU calibration uses >50% budget: {calib}")
    if calib.get("gate_sig_max_abs_cpu_rt_vs_seq", 0) > 0.00025:
        raise RuntimeError(f"gate CPU calibration too large: {calib}")
    _write_json(root / "budget/frozen_budget.json", budget)
    _write_json(root / "requests/correctness_routes.json", [
        {"route": name, "kind": "full_sublayer_eval", "description": routes_meta[name]["source"]}
        for name in CORRECTNESS_ROUTES])
    _write_json(root / "requests/condition_routes.json", [
        {"condition": name.replace("R_", ""), "route": name, "T": routes_meta[name]["T"],
         "source": routes_meta[name]["source"]}
        for name in CONDITION_ROUTES])
    manifest = {
        "schema": "rk1828-moe-sublayer-prepare-v1",
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION, "layer": 0,
        "purpose": "Batch 2 complete MoE sublayer baseline (routed Top-8 + shared expert FFN + shared gate)",
        "upstream_contract": {
            "source": "results/2026-12-19-moe-ep-A/source/modeling_qwen4_moe.py Qwen4MoeTextSparseMoeBlock.forward / Qwen4MoeTextMLP.forward",
            "equation": "Y = routed_top8(X) + sigmoid(shared_expert_gate(X)) * shared_expert(X)",
            "order": "shared_expert_output = down_proj(SiLU(gate_proj(X)) * up_proj(X)); shared_gate = sigmoid(linear(X)); expert_output = routed + shared_gate * shared_expert_output",
            "dtype_contract": "frozen FP16 block input X promoted to FP32; routed experts use Stage-E converted-FP16 weights + independent FP32 sequential reference; shared FFN uses same converted-FP16 weights + independent FP32 sequential reference; shared gate uses raw BF16 gate weight promoted to FP32; runtime CPU shared/gate uses FP32 BLAS on converted-FP16 weights; device shared variant uses the same full FFN descriptor geometry as routed experts.",
        },
        "shared_weight_metadata": shared_meta,
        "routes": routes_meta,
        "correctness_routes": CORRECTNESS_ROUTES,
        "condition_routes": CONDITION_ROUTES,
        "budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "router_weight_sha256": rmeta["sha256"],
        "weights_source": "symlink to frozen Stage-E real 256 routed experts",
        "timings_ms": {"shared_fetch_and_pack": round(fetch_ms, 3),
                       "shared_references_and_crosschecks": round(routes_ms, 3)},
        "conversion_error_summary": {
            "shared_F_raw_bf16_vs_fp16_max_ratio": max(r["stats"]["shared_F_max_ratio_raw_bf16_vs_fp16"] for r in routes_meta.values()),
            "Y_full_raw_bf16_shared_vs_fp16_ref_max_abs": max(r["stats"]["Y_full_max_abs_raw_bf16_shared_vs_fp16_ref"] for r in routes_meta.values()),
        },
    }
    _write_json(root / "prepare_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Optimized fast completion execution (per-task guarantee kept)
# ---------------------------------------------------------------------------
def _failure(out: Path, ctx: dict, stage: str, extra: dict) -> None:
    _write_json(out / f"failure_scene_{ctx.get('request_id', 'unknown')}_{ctx.get('variant', 'x')}.json",
                {"context": ctx, "stage": stage, **extra})


def run_routed_device_fast(raw, core_items: dict, plan: dict, X: np.ndarray, alpha: np.ndarray,
                           ctx: dict, out: Path, *, timeout_ms: int = 4000,
                           session_state: dict | None = None,
                           precheck_io: str = "dma", post_io: str = "dma",
                           completion_mode: str = "token",
                           token_source: MC.SubmissionTokenSource | None = None,
                           m4_bucket: bool = True) -> dict:
    t_start = time.monotonic()
    x_sha = _sha_bytes(np.ascontiguousarray(X, dtype="<f2").tobytes(order="C"))
    if m4_bucket and any("m4" not in core_items[c] for c in range(4)):
        raise RuntimeError("m4_bucket=True requires M4 descriptors in core_items (setup_resident_session(..., m4_bucket=True))")
    for c in range(4):
        core_items[c]["upload_sig"] = None
        if m4_bucket:
            core_items[c]["m4"]["upload_sig"] = None
    h2d_ms = 0.0; d2h_ms = 0.0; compute_wall_ms = 0.0; compute_card_us = 0.0
    reset_ms = 0.0; post_ms = 0.0; val_ms = 0.0
    h2d_bytes = 0; baseline_h2d_bytes = 0; reuse_skips = 0; zero_tail_bytes = 0
    d2h_bytes = 0; descriptor_m_hist = {"M4": 0, "M8": 0}
    task_outputs = {}; req_records = []
    zeros_row = np.zeros((1, HIDDEN), dtype=np.float16).tobytes(order="C")
    for r in plan["rounds"]:
        active = [int(c) for c in r["active_cores"]]
        if not active or len(set(active)) != len(active):
            raise RuntimeError(f"invalid active cores {active}")
        t_h0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            tokens = tuple(int(rec["token"]) for rec in task["rows"])
            k = int(task["valid_rows"])
            baseline_h2d_bytes += 32768
            sig = (x_sha, tokens)
            use_m4 = bool(m4_bucket and k <= 4)
            if use_m4:
                st = core_items[core]["m4"]
                buf_x = st["buf"]
            else:
                st = core_items[core]
                buf_x = st["bufs"]["x_row"]
            if st["upload_sig"] == sig:
                reuse_skips += 1
            else:
                rows_bytes = np.ascontiguousarray(X[list(tokens)], dtype="<f2").tobytes(order="C")
                raw.dma_write(buf_x.ep_paddr, rows_bytes)
                h2d_bytes += len(rows_bytes)
                if st["tainted_rows"] > k:
                    n = int(st["tainted_rows"]) - k
                    raw.dma_write(buf_x.ep_paddr, zeros_row * n, offset=k * HIDDEN * 2)
                    zero_tail_bytes += n * HIDDEN * 2; h2d_bytes += n * HIDDEN * 2
                st["tainted_rows"] = k; st["upload_sig"] = sig
        h2d_ms += (time.monotonic() - t_h0) * 1000.0
        t_rst0 = time.monotonic()
        reset_records = {}; reset_tokens = {}
        if completion_mode not in ("token", "precheck"):
            raise ValueError(f"unknown completion_mode {completion_mode!r}")
        try:
            for tid in r["tasks"]:
                task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
                k = int(task["valid_rows"]); use_m4 = bool(m4_bucket and k <= 4)
                if use_m4:
                    db = core_items[core]["m4"]["descs"][e]; meta = core_items[core]["m4"]["metas"][e]
                else:
                    db = core_items[core]["desc_bufs"][e]; meta = core_items[core]["descriptor_meta"][e]
                if completion_mode == "token":
                    if token_source is None:
                        raise RuntimeError("token completion_mode requires token_source")
                    tok = token_source.next()
                    reset_tokens[tid] = tok
                    reset_records[tid] = MC.reset_descriptor_telemetry_fast(
                        raw, db, meta, verify=False, token=tok, dcache_maint=False)
                else:
                    reset_records[tid] = MC.reset_descriptor_telemetry_fast(
                        raw, db, meta, verify=True, precheck_io=precheck_io)
        except BaseException as exc:
            _failure(out, ctx, "pre_submit_reset", {"round": int(r["round"]), "error": str(exc),
                                                   "traceback": traceback.format_exc()})
            raise
        reset_ms += (time.monotonic() - t_rst0) * 1000.0
        pairs = []
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            use_m4 = bool(m4_bucket and int(task["valid_rows"]) <= 4)
            db = (core_items[core]["m4"]["descs"][e] if use_m4
                  else core_items[core]["desc_bufs"][e])
            pairs.append((core, db))
        t_c0 = time.monotonic()
        if session_state is not None:
            session_state["safe_to_free"] = False
        jr_sub = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_sub, expected_cores=active, allow_running=True)
        jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_done, expected_cores=active, expected_status=0)
        if session_state is not None:
            session_state["safe_to_free"] = True
        cwall = (time.monotonic() - t_c0) * 1000.0
        compute_wall_ms += cwall; compute_card_us += float(jr_done.card_elapsed_us)
        t_pc0 = time.monotonic()
        err_hex = raw.read_err_event().hex()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            k = int(task["valid_rows"]); use_m4 = bool(m4_bucket and k <= 4)
            if use_m4:
                db = core_items[core]["m4"]["descs"][e]; meta = core_items[core]["m4"]["metas"][e]
            else:
                db = core_items[core]["desc_bufs"][e]; meta = core_items[core]["descriptor_meta"][e]
            if post_io == "dma":
                hdr, blob = MC.read_descriptor_header_dma(raw, db)
            elif post_io == "inline":
                hdr, blob = MC.read_descriptor_header(raw, db)
            else:
                raise ValueError(f"unknown post_io {post_io!r}")
            if completion_mode == "token":
                tok = reset_tokens[tid]
                v = MC.validate_completion_header(hdr, expected_core=core, meta=meta, expected_token=tok)
                fresh_ok = bool(v["ok"] and hdr.get("poll_limit") == tok)
                freshness_mode = "token_reset"
                pre_hdr = None
                fresh_sha = reset_records[tid]["fresh_header_sha256"]
            else:
                v = MC.validate_completion_header(hdr, expected_core=core, meta=meta)
                fresh_ok = bool(reset_records[tid]["reset_verified"])
                freshness_mode = "precheck"
                pre_hdr = reset_records[tid]["pre_submit_header"]
                fresh_sha = reset_records[tid]["fresh_header_sha256"]
            rec = {
                "kernel": "routed", "request_id": ctx["request_id"], "route": ctx.get("route"),
                "variant": ctx.get("variant"), "round": int(r["round"]), "job_id": int(jr_sub.job_id),
                "core": core, "expert": e, "block_index": int(task["block_index"]),
                "task_id": tid, "valid_rows": int(task["valid_rows"]),
                "tokens": [int(x["token"]) for x in task["rows"]],
                "slots": [int(x["slot"]) for x in task["rows"]],
                "descriptor_M": 4 if use_m4 else 8,
                "output_local": hex(core_items[core]["scratch"]["F"]),
                "output_ep": hex(core_items[core]["bufs"]["F"].ep_paddr),
                "job": {"submit_status": int(jr_sub.status), "wait_status": int(jr_done.status),
                        "job_id": int(jr_sub.job_id), "card_elapsed_us": float(jr_done.card_elapsed_us)},
                "fresh_reset_verified": fresh_ok,
                "freshness_mode": freshness_mode,
                "submission_token": reset_tokens.get(tid),
                "fresh_header_sha256": fresh_sha,
                "pre_submit_header": pre_hdr,
                "post_submit_header": hdr,
                "completion_validation": v,
                "err_event_hex": err_hex,
                "precheck_io": reset_records[tid].get("precheck_io"),
                "post_io": post_io,
            }
            req_records.append(rec)
            if not v["ok"] or err_hex != "00" * 32:
                _failure(out, ctx, "post_submit_completion", {
                    "round": int(r["round"]), "record": rec, "raw_header_blob_hex": blob.hex(),
                    "job_submit": jr_sub.to_diagnostic_dict(), "job_wait": jr_done.to_diagnostic_dict()})
                raise RuntimeError(f"per-submission completion failure request={ctx['request_id']} "
                                   f"round={r['round']} task={tid} core={core} expert={e} "
                                   f"reasons={v['reasons']} err_event={err_hex}")
        post_ms += (time.monotonic() - t_pc0) * 1000.0
        t_d0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); k = int(task["valid_rows"])
            use_m4 = bool(m4_bucket and k <= 4)
            out_m = 4 if use_m4 else M
            raw_bytes = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, out_m * HIDDEN * 2)
            d2h_bytes += len(raw_bytes)
            arr = ME.unpack_compact16(raw_bytes, out_m, HIDDEN)
            task_outputs[tid] = np.ascontiguousarray(arr[:k])
            descriptor_m_hist[f"M{out_m}"] += 1
        d2h_ms += (time.monotonic() - t_d0) * 1000.0
    t_re0 = time.monotonic()
    assembled = MD.assemble_slot_outputs(plan, task_outputs)
    slot_F = assembled["slot_F"]; reorder_ms = (time.monotonic() - t_re0) * 1000.0
    t_cmb0 = time.monotonic(); Y_routed = MD.combine_fp32(slot_F, alpha); combine_ms = (time.monotonic() - t_cmb0) * 1000.0
    t_cv0 = time.monotonic()
    comp_val = MC.validate_submission_records(req_records, plan, request_id=ctx["request_id"], require_complete=True)
    val_ms += (time.monotonic() - t_cv0) * 1000.0
    if not comp_val["ok"]:
        _failure(out, ctx, "completion_record_validation", {"validation": comp_val})
        raise RuntimeError(f"completion record validation failed request={ctx['request_id']}: {comp_val['failures'][:4]}")
    err_after = raw.read_err_event().hex()
    if err_after != "00" * 32:
        _failure(out, ctx, "final_err_event", {"err_event_hex": err_after})
        raise RuntimeError(f"err_event non-zero request={ctx['request_id']}: {err_after}")
    t_end = time.monotonic()
    per_core_tasks = {str(c): sum(1 for t in plan["tasks"].values() if int(t["core"]) == c) for c in range(4)}
    per_core_rows = {str(c): sum(int(t["valid_rows"]) for t in plan["tasks"].values() if int(t["core"]) == c)
                     for c in range(4)}
    return {
        "duration_ms": round((t_end - t_start) * 1000.0, 4),
        "t_start_monotonic": t_start, "t_end_monotonic": t_end,
        "h2d_ms": round(h2d_ms, 4), "h2d_bytes": h2d_bytes,
        "baseline_h2d_bytes": baseline_h2d_bytes, "h2d_reuse_skips": reuse_skips,
        "h2d_zero_tail_bytes": zero_tail_bytes,
        "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(compute_card_us, 3),
        "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
        "completion_validate_ms": round(val_ms, 4),
        "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes,
        "baseline_d2h_bytes": len(plan["tasks"]) * M * HIDDEN * 2,
        "descriptor_m_histogram": descriptor_m_hist,
        "reorder_ms": round(reorder_ms, 4), "combine_ms": round(combine_ms, 4),
        "round_count": len(plan["rounds"]), "task_count": len(plan["tasks"]),
        "task_submission_count": len(req_records),
        "per_core_task_counts": per_core_tasks, "per_core_valid_rows": per_core_rows,
        "active_cores_per_round": [list(map(int, r["active_cores"])) for r in plan["rounds"]],
        "completion_validation": comp_val, "err_event_hex": err_after,
        "weight_dma_bytes_during_request": 0,
        "slot_F": slot_F, "Y_routed": Y_routed, "records": req_records,
    }


def run_shared_device_fast(raw, core_items: dict, X: np.ndarray, ctx: dict, out: Path, *,
                           timeout_ms: int = 4000, session_state: dict | None = None,
                           precheck_io: str = "dma", post_io: str = "dma",
                           completion_mode: str = "token",
                           token_source: MC.SubmissionTokenSource | None = None) -> dict:
    shared = core_items[0]["shared"]
    db = shared["desc_buf"]; meta = shared["descriptor_meta"]; scratch = core_items[0]["scratch"]
    buf = core_items[0]["bufs"]
    T = int(X.shape[0]); blocks = []
    for b in range(0, T, M):
        rows = list(range(b, min(b + M, T))); blocks.append((b // M, rows))
    t_start = time.monotonic()
    h2d_ms = 0.0; h2d_bytes = 0; compute_wall_ms = 0.0; compute_card_us = 0.0
    reset_ms = 0.0; post_ms = 0.0; d2h_ms = 0.0; d2h_bytes = 0
    records = []; outs = []
    zeros_row = np.zeros((1, HIDDEN), dtype=np.float16).tobytes(order="C")
    st = core_items[0]
    for block_idx, tokens in blocks:
        k = len(tokens)
        t_h0 = time.monotonic()
        rows_bytes = np.ascontiguousarray(X[tokens], dtype="<f2").tobytes(order="C")
        raw.dma_write(buf["x_row"].ep_paddr, rows_bytes)
        h2d_bytes += len(rows_bytes)
        if st["tainted_rows"] > k:
            n = int(st["tainted_rows"]) - k
            raw.dma_write(buf["x_row"].ep_paddr, zeros_row * n, offset=k * HIDDEN * 2)
            h2d_bytes += n * HIDDEN * 2
        st["tainted_rows"] = k; st["upload_sig"] = None
        h2d_ms += (time.monotonic() - t_h0) * 1000.0
        t_rst0 = time.monotonic()
        shared_token = None
        if completion_mode not in ("token", "precheck"):
            raise ValueError(f"unknown completion_mode {completion_mode!r}")
        try:
            if completion_mode == "token":
                if token_source is None:
                    raise RuntimeError("token completion_mode requires token_source")
                shared_token = token_source.next()
                reset = MC.reset_descriptor_telemetry_fast(
                    raw, db, meta, verify=False, token=shared_token, dcache_maint=False)
            else:
                reset = MC.reset_descriptor_telemetry_fast(raw, db, meta, verify=True, precheck_io=precheck_io)
        except BaseException as exc:
            _failure(out, ctx, "shared_pre_submit_reset", {"block_index": block_idx, "error": str(exc),
                                                          "traceback": traceback.format_exc()})
            raise
        reset_ms += (time.monotonic() - t_rst0) * 1000.0
        t_c0 = time.monotonic()
        if session_state is not None:
            session_state["safe_to_free"] = False
        jr_sub = raw.raw_submit_descriptors_multi([(0, db)], sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_sub, expected_cores=[0], allow_running=True)
        jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_done, expected_cores=[0], expected_status=0)
        if session_state is not None:
            session_state["safe_to_free"] = True
        compute_wall_ms += (time.monotonic() - t_c0) * 1000.0
        compute_card_us += float(jr_done.card_elapsed_us)
        t_pc0 = time.monotonic()
        err_hex = raw.read_err_event().hex()
        if post_io == "dma":
            hdr, blob = MC.read_descriptor_header_dma(raw, db)
        else:
            hdr, blob = MC.read_descriptor_header(raw, db)
        if completion_mode == "token":
            v = MC.validate_completion_header(hdr, expected_core=0, meta=meta, expected_token=shared_token)
            fresh_ok = bool(v["ok"] and hdr.get("poll_limit") == shared_token)
            freshness_mode = "token_reset"
            pre_hdr = None
        else:
            v = MC.validate_completion_header(hdr, expected_core=0, meta=meta)
            fresh_ok = bool(reset["reset_verified"])
            freshness_mode = "precheck"
            pre_hdr = reset["pre_submit_header"]
        rec = {
            "kernel": "shared", "request_id": ctx["request_id"], "route": ctx.get("route"),
            "variant": ctx.get("variant"), "round": block_idx, "job_id": int(jr_sub.job_id),
            "core": 0, "expert": 256, "block_index": block_idx,
            "task_id": f"shared_b{block_idx}", "valid_rows": k, "tokens": tokens, "slots": [],
            "output_local": hex(scratch["F"]), "output_ep": hex(buf["F"].ep_paddr),
            "job": {"submit_status": int(jr_sub.status), "wait_status": int(jr_done.status),
                    "job_id": int(jr_sub.job_id), "card_elapsed_us": float(jr_done.card_elapsed_us)},
            "fresh_reset_verified": fresh_ok,
            "freshness_mode": freshness_mode,
            "submission_token": shared_token,
            "fresh_header_sha256": reset["fresh_header_sha256"],
            "pre_submit_header": pre_hdr,
            "post_submit_header": hdr, "completion_validation": v, "err_event_hex": err_hex,
            "precheck_io": reset.get("precheck_io"), "post_io": post_io,
        }
        post_ms += (time.monotonic() - t_pc0) * 1000.0
        records.append(rec)
        if not v["ok"] or err_hex != "00" * 32:
            _failure(out, ctx, "shared_post_submit_completion", {
                "record": rec, "raw_header_blob_hex": blob.hex(),
                "job_submit": jr_sub.to_diagnostic_dict(), "job_wait": jr_done.to_diagnostic_dict()})
            raise RuntimeError(f"shared per-submission completion failure {ctx['request_id']} block={block_idx} "
                               f"reasons={v['reasons']} err_event={err_hex}")
        t_d0 = time.monotonic()
        raw_bytes = raw.dma_read(buf["F"].ep_paddr, M * HIDDEN * 2)
        d2h_bytes += len(raw_bytes)
        arr = ME.unpack_compact16(raw_bytes, M, HIDDEN)
        outs.append(arr[:k].astype(np.float32))
        d2h_ms += (time.monotonic() - t_d0) * 1000.0
    shared_F = np.concatenate(outs, axis=0).astype(np.float32) if outs else np.zeros((0, HIDDEN), dtype=np.float32)
    ok_all = all(r["completion_validation"]["ok"] and r["fresh_reset_verified"] and
                 r["job"]["wait_status"] == 0 and r["err_event_hex"] == "00" * 32 for r in records)
    if not ok_all or len({r["task_id"] for r in records}) != len(records):
        _failure(out, ctx, "shared_completion_validation", {"records": records})
        raise RuntimeError(f"shared completion validation failed {ctx['request_id']}")
    err_after = raw.read_err_event().hex()
    if err_after != "00" * 32:
        raise RuntimeError(f"err_event nonzero after shared {ctx['request_id']}: {err_after}")
    t_end = time.monotonic()
    return {
        "duration_ms": round((t_end - t_start) * 1000.0, 4),
        "h2d_ms": round(h2d_ms, 4), "h2d_bytes": h2d_bytes,
        "compute_wall_ms": round(compute_wall_ms, 4), "compute_card_us_sum": round(compute_card_us, 3),
        "completion_reset_ms": round(reset_ms, 4), "completion_postcheck_ms": round(post_ms, 4),
        "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes,
        "block_count": len(blocks), "completion_record_count": len(records),
        "completion_all_ok": ok_all, "err_event_hex": err_after,
        "shared_F": shared_F, "records": records,
    }


def shared_gate_cpu(X_fp16: np.ndarray, gate_w32: np.ndarray) -> dict:
    x32 = np.ascontiguousarray(X_fp16.astype(np.float32))
    logit = (x32 @ gate_w32.T).astype(np.float32)
    sig = _sigmoid_runtime(logit)
    return {"gate_logit": logit, "gate_sigmoid": sig}


def shared_ffn_runtime_cpu(X_fp16: np.ndarray, sw: dict) -> np.ndarray:
    x32 = np.ascontiguousarray(X_fp16.astype(np.float32))
    g = x32 @ sw["wg_fp32"]; u = x32 @ sw["wu_fp32"]
    z = (_silu_runtime(g) * u).astype(np.float32)
    return (z @ sw["wd_fp32"]).astype(np.float32)


def verify_full_sublayer(*, variant: str, alpha: np.ndarray, slot_F: np.ndarray, Y_routed: np.ndarray,
                         shared_F: np.ndarray, gate_logit: np.ndarray, gate_sig: np.ndarray,
                         gated_shared: np.ndarray, Y_actual: np.ndarray,
                         ref_slot: np.ndarray, ref_routed_Y: np.ndarray, ref_shared_F: np.ndarray,
                         ref_gate_logit: np.ndarray, ref_gate_sig: np.ndarray,
                         ref_gated: np.ndarray, ref_Y: np.ndarray, budget: dict) -> dict:
    F_atol = float(budget["expert_F"]["atol"]); F_rtol = float(budget["expert_F"]["rtol"])
    f_atol = float(budget["routed_fusion"]["fp32_vs_fp64_device_outputs_atol"])
    f_rtol = float(budget["routed_fusion"]["fp32_vs_fp64_device_outputs_rtol"])
    shared_budget = budget["shared_F_device"] if variant == "device_shared" else budget["shared_F_cpu"]
    sh_atol = float(shared_budget["atol"]); sh_rtol = float(shared_budget["rtol"])
    g_atol = float(budget["gate_cpu"]["atol"]); g_rtol = float(budget["gate_cpu"]["rtol"])
    uverify = MD.verify_unfused_outputs(slot_F, ref_slot, atol=F_atol, rtol=F_rtol)
    rfuse = MD.verify_fusion_with_ref_slots(Y_routed, slot_F, alpha, ref_routed_Y, ref_slot,
                                             fp32_vs_fp64_atol=f_atol, fp32_vs_fp64_rtol=f_rtol,
                                             expert_F_atol=F_atol, expert_F_rtol=F_rtol)
    shared_rep = MR.compare_tensors(shared_F, ref_shared_F, sh_atol, sh_rtol)
    gate_rep = MR.compare_tensors(gate_sig, ref_gate_sig, g_atol, g_rtol)
    gate_logit_rep = MR.compare_tensors(gate_logit, ref_gate_logit, g_atol, g_rtol)
    gated_rep = MR.compare_tensors(gated_shared, ref_gated,
                                   sh_atol + g_atol, sh_rtol + g_rtol)
    a64 = np.asarray(alpha, dtype=np.float64)
    ref_slots64 = np.asarray(ref_slot, dtype=np.float64)
    routed_env = np.sum(a64[:, :, None] * (F_atol + F_rtol * np.abs(ref_slots64)), axis=1)
    s_act = np.asarray(gate_sig, dtype=np.float64)
    s_ref = np.asarray(ref_gate_sig, dtype=np.float64)
    F_ref = np.asarray(ref_shared_F, dtype=np.float64)
    shared_bound = np.abs(s_act) * (sh_atol + sh_rtol * np.abs(F_ref)) + \
                   np.abs(F_ref) * (g_atol + g_rtol * np.abs(s_ref))
    denom = routed_env + shared_bound
    Y64 = np.asarray(Y_actual, dtype=np.float64); ref64 = np.asarray(ref_Y, dtype=np.float64)
    err = np.abs(Y64 - ref64)
    over = (~np.isfinite(Y64)) | (err > denom)
    ex = int(np.count_nonzero(over))
    finite = bool(np.isfinite(Y64).all())
    first = None
    if ex:
        idx = tuple(int(x) for x in np.argwhere(over)[0])
        first = {"index": list(idx), "actual": float(Y64[idx]), "reference": float(ref64[idx]),
                 "abs_error": float(err[idx]), "limit": float(denom[idx])}
    final_rep = {
        "ok": bool(finite and ex == 0),
        "finite": finite, "exceeds_count": ex, "first_exceed": first,
        "max_abs_error": float(err.max()) if err.size else 0.0,
        "max_tolerance_ratio": float((err / np.maximum(denom, 1e-30)).max()) if err.size else 0.0,
        "criterion": budget["final_Y"]["criterion"],
    }
    ok = bool(uverify["ok"] and rfuse["ok"] and shared_rep["ok"] and gate_rep["ok"] and gate_logit_rep["ok"]
              and final_rep["ok"])
    return {
        "ok": ok, "variant": variant,
        "routed_unfused": {"ok": uverify["ok"], "max_abs": uverify["max_abs_error"],
                           "max_ratio": uverify["max_tolerance_ratio"], "exceeds": uverify["exceeds_count"]},
        "routed_fusion": {"ok": rfuse["ok"], "max_abs": rfuse["max_abs_error"],
                          "max_ratio": rfuse["max_tolerance_ratio"], "exceeds": rfuse["exceeds_count"]},
        "shared_F": {"ok": shared_rep["ok"], "max_abs": shared_rep.get("max_abs_error"),
                     "max_ratio": shared_rep.get("max_tolerance_ratio"), "exceeds": shared_rep.get("exceeds_count")},
        "gate_sigmoid": {"ok": gate_rep["ok"], "max_abs": gate_rep.get("max_abs_error"),
                         "max_ratio": gate_rep.get("max_tolerance_ratio"), "exceeds": gate_rep.get("exceeds_count")},
        "gate_logit": {"ok": gate_logit_rep["ok"], "max_abs": gate_logit_rep.get("max_abs_error"),
                       "max_ratio": gate_logit_rep.get("max_tolerance_ratio"), "exceeds": gate_logit_rep.get("exceeds_count")},
        "gated_shared": {"ok": gated_rep["ok"], "max_abs": gated_rep.get("max_abs_error"),
                         "max_ratio": gated_rep.get("max_tolerance_ratio"), "exceeds": gated_rep.get("exceeds_count")},
        "final_Y": final_rep,
    }


def execute_sublayer_request(raw, core_items: dict, sw: dict, W32: np.ndarray, route_data: dict,
                             variant: str, budget: dict, ctx: dict, out: Path, *,
                             timeout_ms: int = 4000, session_state: dict | None = None,
                             fast_precheck_io: str = "dma", fast_post_io: str = "dma",
                             completion_mode: str = "token",
                             token_source: MC.SubmissionTokenSource | None = None,
                             save_arrays_dir: Path | None = None,
                             m4_bucket: bool = True,
                             chain_mode: bool = False) -> dict:
    """One complete sublayer request from X: online Router -> routed device FFN ->
    shared branch (CPU mixed or device FFN) -> gate -> add -> host Y.  One outer
    monotonic clock measures the total; phase timers are sequential breakdown."""
    X = route_data["X"]
    t_outer0 = time.monotonic()
    # 1) Online Router on CPU (inside unified timer)
    t_r0 = time.monotonic()
    ind = RT.independent_router_fp32(X, W32)
    router_ms = (time.monotonic() - t_r0) * 1000.0
    # 2) Dispatch
    t_d0 = time.monotonic()
    plan = MD.dispatch_plan(X, ind["ids"], ind["alpha"], resident_by_core=FULL_RESIDENT_BY_CORE)
    dispatch_ms = (time.monotonic() - t_d0) * 1000.0
    # 3) Routed 4-core device FFN with per-submission completion evidence
    rctx = dict(ctx); rctx["request_id"] = f"{ctx['request_id']}__{variant}"
    rctx["variant"] = variant
    if chain_mode:
        if completion_mode != "token":
            raise RuntimeError("chain_mode currently supports completion_mode='token' only")
        routed = CH.run_chain_device_fast(
            raw, core_items, plan, X, ind["alpha"], rctx, out,
            timeout_ms=timeout_ms, token_source=token_source,
            m4_bucket=m4_bucket, session_state=session_state)
    else:
        routed = run_routed_device_fast(raw, core_items, plan, X, ind["alpha"], rctx, out,
                                        timeout_ms=timeout_ms, session_state=session_state,
                                        precheck_io=fast_precheck_io, post_io=fast_post_io,
                                        completion_mode=completion_mode, token_source=token_source,
                                        m4_bucket=m4_bucket)
    all_records = list(routed["records"])
    # 4) Shared expert FFN + gate
    if variant == "mixed_cpu_shared":
        t_s0 = time.monotonic()
        shared_F = shared_ffn_runtime_cpu(X, sw)
        shared_ffn_ms = (time.monotonic() - t_s0) * 1000.0
        t_g0 = time.monotonic()
        gate = shared_gate_cpu(X, sw["gate_w32"])
        gate_ms = (time.monotonic() - t_g0) * 1000.0
        shared_metrics = {"execution_location": "host_cpu",
                          "shared_ffn_ms": round(shared_ffn_ms, 4), "gate_ms": round(gate_ms, 4),
                          "shared_F": shared_F, "gate_logit": gate["gate_logit"], "gate_sigmoid": gate["gate_sigmoid"],
                          "records": [], "h2d_bytes": 0, "d2h_bytes": 0,
                          "completion_all_ok": True, "duration_ms": round(shared_ffn_ms + gate_ms, 4)}
    elif variant == "device_shared":
        t_s0 = time.monotonic()
        sctx = dict(ctx); sctx["request_id"] = f"{ctx['request_id']}__{variant}"; sctx["variant"] = variant
        shared_dev = run_shared_device_fast(raw, core_items, X, sctx, out, timeout_ms=timeout_ms,
                                            session_state=session_state,
                                            precheck_io=fast_precheck_io, post_io=fast_post_io,
                                            completion_mode=completion_mode, token_source=token_source)
        shared_F = shared_dev["shared_F"]
        all_records.extend(shared_dev["records"])
        t_g0 = time.monotonic()
        gate = shared_gate_cpu(X, sw["gate_w32"])
        gate_ms = (time.monotonic() - t_g0) * 1000.0
        shared_dev_metrics = {k: v for k, v in shared_dev.items() if k not in ("shared_F", "records")}
        shared_dev_metrics["execution_location"] = "device_core0"
        shared_dev_metrics["shared_ffn_device_ms"] = shared_dev["duration_ms"]
        shared_dev_metrics["gate_ms"] = round(gate_ms, 4)
        shared_dev_metrics["records"] = []
        shared_metrics = shared_dev_metrics
        shared_metrics["shared_F"] = shared_F
        shared_metrics["gate_logit"] = gate["gate_logit"]; shared_metrics["gate_sigmoid"] = gate["gate_sigmoid"]
    else:
        raise ValueError(f"unknown variant {variant!r}")
    t_m0 = time.monotonic()
    gated = (shared_metrics["gate_sigmoid"] * shared_F).astype(np.float32)
    Y_actual = (routed["Y_routed"] + gated).astype(np.float32)
    final_mul_add_ms = (time.monotonic() - t_m0) * 1000.0
    t_outer1 = time.monotonic()
    total_ms = (t_outer1 - t_outer0) * 1000.0
    # 5) Verification outside the unified timer
    ver = verify_full_sublayer(
        variant=variant, alpha=ind["alpha"], slot_F=routed["slot_F"], Y_routed=routed["Y_routed"],
        shared_F=shared_F, gate_logit=shared_metrics["gate_logit"], gate_sig=shared_metrics["gate_sigmoid"],
        gated_shared=gated, Y_actual=Y_actual,
        ref_slot=route_data["ref_slot"], ref_routed_Y=route_data["ref_routed_Y"],
        ref_shared_F=route_data["ref_shared_F"], ref_gate_logit=route_data["ref_gate_logit"],
        ref_gate_sig=route_data["ref_gate_sig"], ref_gated=route_data["ref_gated"],
        ref_Y=route_data["ref_Y"], budget=budget)
    # Router alignment against frozen torch FP32 upstream reference
    logits_rep = MR.compare_tensors(ind["logits"], route_data["torch_logits"],
                                    budget["router"]["logits"]["atol"], budget["router"]["logits"]["rtol"])
    probs_rep = MR.compare_tensors(ind["probs"], route_data["torch_probs"],
                                   budget["router"]["probs"]["atol"], budget["router"]["probs"]["rtol"])
    alpha_rep = MR.compare_tensors(ind["alpha"], route_data["torch_alpha"],
                                   budget["router"]["top8_weights"]["atol"], budget["router"]["top8_weights"]["rtol"])
    ids_exact = bool(np.array_equal(ind["ids"], route_data["torch_ids"]))
    router_ok = bool(ids_exact and logits_rep["ok"] and probs_rep["ok"] and alpha_rep["ok"])
    if not ver["ok"] or not router_ok:
        _failure(out, ctx, "sublayer_verification", {
            "variant": variant, "verification": ver,
            "router_alignment": {"ids_exact": ids_exact, "logits": logits_rep, "probs": probs_rep,
                                 "alpha": alpha_rep}})
        raise RuntimeError(f"sublayer verification failed request={ctx['request_id']} variant={variant} "
                           f"ver_ok={ver['ok']} router_ok={router_ok}")
    if save_arrays_dir is not None:
        save_arrays_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_arrays_dir / f"{ctx['request_id']}__{variant}_Y.npy", Y_actual)
        np.save(save_arrays_dir / f"{ctx['request_id']}__{variant}_Y_routed.npy", routed["Y_routed"])
        np.save(save_arrays_dir / f"{ctx['request_id']}__{variant}_shared_F.npy", shared_F)
        np.save(save_arrays_dir / f"{ctx['request_id']}__{variant}_gate_sigmoid.npy", shared_metrics["gate_sigmoid"])
    # completion count: routed task submissions + shared block submissions
    shared_task_count = int(shared_metrics.get("completion_record_count", 0))
    total_task_submissions = int(routed["task_submission_count"]) + shared_task_count
    routed_completion = routed["completion_validation"]
    return {
        "ok": True, "request_id": ctx["request_id"], "route": ctx.get("route"), "variant": variant,
        "T": int(X.shape[0]), "rows": int(X.shape[0] * TOP_K),
        "total_ms": round(total_ms, 4),
        "timing_breakdown_ms": {
            "router_cpu": round(router_ms, 4), "dispatch_cpu": round(dispatch_ms, 4),
            "routed_device": routed["duration_ms"],
            "shared_branch": shared_metrics["duration_ms"],
            "final_gate_mul_add_cpu": round(final_mul_add_ms, 4),
        },
        "router_alignment": {
            "ids_exact": ids_exact, "ids_slot_mismatches": int(np.count_nonzero(ind["ids"] != route_data["torch_ids"])),
            "logits_max_abs": logits_rep["max_abs_error"], "logits_max_ratio": logits_rep["max_tolerance_ratio"],
            "probs_max_abs": probs_rep["max_abs_error"], "alpha_max_abs": alpha_rep["max_abs_error"],
            "alpha_row_sum_max_abs_err": float(np.max(np.abs(ind["alpha"].astype(np.float64).sum(axis=1) - 1.0))),
            "router_ok": router_ok,
        },
        "routed": {k: v for k, v in routed.items() if k not in ("slot_F", "Y_routed", "records")},
        "shared": {k: v for k, v in shared_metrics.items() if k not in ("shared_F", "gate_logit", "gate_sigmoid", "records")},
        "verification": ver,
        "completion": {
            "routed_submissions": int(routed["task_submission_count"]),
            "shared_submissions": shared_task_count,
            "total_submissions": total_task_submissions,
            "routed_validation_ok": routed_completion["ok"],
            "shared_all_ok": bool(shared_metrics.get("completion_all_ok", True)),
            "reset_ms": routed["completion_reset_ms"],
            "postcheck_ms": routed["completion_postcheck_ms"],
            "validate_ms": routed["completion_validate_ms"],
            "reset_ms_per_task": round(routed["completion_reset_ms"] / max(1, routed["task_submission_count"]), 4),
            "postcheck_ms_per_task": round(routed["completion_postcheck_ms"] / max(1, routed["task_submission_count"]), 4),
        },
        "traffic": {
            "routed_h2d_bytes": routed["h2d_bytes"], "routed_h2d_baseline_bytes": routed["baseline_h2d_bytes"],
            "routed_h2d_reuse_skips": routed["h2d_reuse_skips"],
            "routed_d2h_bytes": routed["d2h_bytes"],
            "shared_h2d_bytes": int(shared_metrics.get("h2d_bytes", 0)),
            "shared_d2h_bytes": int(shared_metrics.get("d2h_bytes", 0)),
            "descriptor_completion_io_bytes_approx": total_task_submissions * (64 if completion_mode == "token" else (32 + 64 + 64)),
            "weight_dma_bytes_during_request": 0,
            "router_and_gate_cpu_bytes": 0,
        },
        "effective_tokens_per_s": float(X.shape[0] / (total_ms / 1000.0)) if total_ms > 0 else None,
        "records": all_records,
        "Y_sha256": _sha_bytes(np.ascontiguousarray(Y_actual, dtype="<f4").tobytes()),
        "Y_actual": Y_actual,
    }

# ---------------------------------------------------------------------------
# Device eval / paired benchmark commands
# ---------------------------------------------------------------------------
def _load_sublayer_route(root: Path, name: str) -> dict:
    d = root / "routes" / name
    return {
        "X": np.load(d / "X.npy"),
        "torch_logits": np.load(d / "torch_logits.npy"),
        "torch_probs": np.load(d / "torch_probs.npy"),
        "torch_ids": np.load(d / "torch_ids.npy"),
        "torch_alpha": np.load(d / "torch_alpha.npy"),
        "ref_slot": np.load(d / "reference/slot_F.npy"),
        "ref_routed_Y": np.load(d / "reference/fused_fp32.npy"),
        "ref_shared_F": np.load(d / "reference/shared_F_fp32.npy"),
        "ref_gate_logit": np.load(d / "reference/gate_logit_fp32.npy"),
        "ref_gate_sig": np.load(d / "reference/gate_sigmoid_fp32.npy"),
        "ref_gated": np.load(d / "reference/gated_shared_fp32.npy"),
        "ref_Y": np.load(d / "reference/Y_full_fp32.npy"),
    }


def _strip_records(rec: dict) -> dict:
    out = dict(rec)
    out.pop("records", None)
    out.pop("Y_actual", None)
    if isinstance(out.get("routed"), dict):
        out["routed"] = dict(out["routed"])
    return out


def _record_to_jsonl(fh, ctx_base: dict, rec: dict) -> int:
    """Write compact per-task completion records after timed window; returns count."""
    count = 0
    for r in rec.get("records", []):
        row = dict(r)
        row["session_id"] = ctx_base.get("session_id")
        row["group"] = ctx_base.get("group")
        MB._append_jsonl(fh, row)
        count += 1
    return count


def _setup_baseline2_session(raw, root: Path, prep_manifest: dict, sw: dict,
                             m4_bucket: bool = True, chain_setup: bool = False) -> tuple:
    core_items, allocs, setup_report = MB.setup_resident_session(
        raw, root, prep_manifest, do_weight_readback=False, shared_weights=sw,
        m4_bucket=m4_bucket, chain_setup=chain_setup)
    return core_items, allocs, setup_report


def run_eval(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    prep_manifest = json.loads((root / "prepare_manifest.json").read_text())
    stage_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    sw = load_shared_weights(root)
    result = {
        "schema": "rk1828-moe-sublayer-eval-run-v1",
        "timer_contract": "single host monotonic total_ms from before online Router to after final routed + sigmoid(gate)*shared add; verification and JSONL archive I/O are outside total_ms; per-submission completion header reset/postchecks are inside total_ms",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
    }
    raw = None; allocs = {}; safe_state = {"safe_to_free": True}; completion_fh = None
    hb = ha = None; used0 = None; core_items = {}
    try:
        hb = MB._health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        hash_check = MB.verify_all_weights_hashes(root, stage_manifest)
        result["routed_weights_hash_check"] = hash_check
        if not hash_check["ok"]:
            raise RuntimeError(f"routed weight hash check failed: {hash_check['mismatch_count']}")
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out, phase_prefix="sublayer_eval")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        t_setup0 = time.monotonic()
        core_items, allocs, setup_report = _setup_baseline2_session(
            raw, root, stage_manifest, sw, m4_bucket=not bool(getattr(args, "no_m4_bucket", False)),
            chain_setup=bool(getattr(args, "chain_mode", False)))
        result["setup"] = setup_report
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["m4_bucket_enabled"] = not bool(getattr(args, "no_m4_bucket", False))
        result["chain_mode_enabled"] = bool(getattr(args, "chain_mode", False))
        W32, wmeta = MB._load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]}
        completion_path = out / "completion_records.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        token_source = MC.SubmissionTokenSource()
        routes = args.routes.split(",") if args.routes else list(CORRECTNESS_ROUTES)
        requests = []
        for route_name in routes:
            rd = _load_sublayer_route(root, route_name)
            for variant in ("mixed_cpu_shared", "device_shared"):
                ctx = {"session_id": "eval", "request_id": f"eval_{route_name}", "route": route_name,
                       "group": None, "variant": variant}
                rec = execute_sublayer_request(
                    raw, core_items, sw, W32, rd, variant, budget, ctx, out,
                    timeout_ms=args.timeout_ms, session_state=safe_state,
                    fast_precheck_io=args.precheck_io, fast_post_io=args.post_io,
                    completion_mode=args.completion_mode, token_source=token_source,
                    save_arrays_dir=out / "outputs",
                    m4_bucket=not bool(getattr(args, "no_m4_bucket", False)),
                    chain_mode=bool(getattr(args, "chain_mode", False)))
                nrec = _record_to_jsonl(completion_fh, ctx, rec)
                clean = _strip_records(rec)
                clean["completion_records_written"] = nrec
                requests.append(clean)
                print(f"eval {route_name} {variant} T={rec['T']} total_ms={rec['total_ms']} "
                      f"verify_ok={rec['verification']['ok']} records={nrec}", file=sys.stderr, flush=True)
        result["requests"] = requests
        completion_fh.close(); completion_fh = None
        result["completion_records"] = {
            "path": completion_path.name, "bytes": completion_path.stat().st_size,
            "sha256": _sha_file(completion_path),
            "line_count": sum(1 for _ in open(completion_path, "rb")),
        }
        result["summary"] = {
            "request_count": len(requests),
            "all_ok": all(r["ok"] and r["verification"]["ok"] for r in requests),
            "all_router_ids_exact": all(r["router_alignment"]["ids_exact"] for r in requests),
            "by_T": {
                str(T): {
                    "mixed_total_ms": [r["total_ms"] for r in requests if r["T"] == T and r["variant"] == "mixed_cpu_shared"],
                    "device_shared_total_ms": [r["total_ms"] for r in requests if r["T"] == T and r["variant"] == "device_shared"],
                } for T in sorted({r["T"] for r in requests})
            },
        }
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
        if completion_fh is not None:
            try: completion_fh.close()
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
                result["ok"] = False
                result["health_degradation"] = True
                if not result.get("failure_class"):
                    result["failure_class"] = "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "summary": result.get("summary")}, indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2


def _sublayer_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "min": float(arr.min()), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "mean": float(arr.mean())}


def run_bench(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    session_id = str(args.session_id)
    prep_manifest = json.loads((root / "prepare_manifest.json").read_text())
    stage_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    sw = load_shared_weights(root)
    result = {
        "schema": "rk1828-moe-sublayer-bench-run-v1",
        "session_id": session_id, "warmup": int(args.warmup), "pairs": int(args.pairs),
        "conditions": list(CONDITION_ROUTES), "out_dir": str(out),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
        "timer_contract": "one host monotonic total_ms per request from before online Router to after final routed + sigmoid(gate)*shared add; verification, paired-diff bookkeeping and JSONL archive writes are outside total_ms; per-submission completion header reset/pre/post checks are inside total_ms; conditions are interleaved in pairs, order alternates by pair parity.",
        "cold_start": {},
    }
    raw = None; allocs = {}; safe_state = {"safe_to_free": True}; completion_fh = None; samples_fh = None
    hb = ha = None; used0 = None; core_items = {}
    try:
        hb = MB._health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        hash_check = MB.verify_all_weights_hashes(root, stage_manifest)
        result["routed_weights_hash_check"] = hash_check
        if not hash_check["ok"]:
            raise RuntimeError(f"routed weight hash check failed: {hash_check['mismatch_count']}")
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out, phase_prefix=f"sublayer_bench_{session_id}")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        t_setup0 = time.monotonic()
        core_items, allocs, setup_report = _setup_baseline2_session(
            raw, root, stage_manifest, sw, m4_bucket=not bool(getattr(args, "no_m4_bucket", False)),
            chain_setup=bool(getattr(args, "chain_mode", False)))
        result["setup"] = setup_report
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["m4_bucket_enabled"] = not bool(getattr(args, "no_m4_bucket", False))
        result["chain_mode_enabled"] = bool(getattr(args, "chain_mode", False))
        W32, wmeta = MB._load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]}
        completion_path = out / "completion_records.jsonl"
        samples_path = out / "bench_samples.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        samples_fh = open(samples_path, "w", encoding="utf-8")
        token_source = MC.SubmissionTokenSource()
        conditions_out = {}
        cold_done = False
        global_sample_index = 0
        for condition in CONDITION_ROUTES:
            rd = _load_sublayer_route(root, condition)
            cond_rec = {"route": condition, "T": int(rd["X"].shape[0]),
                        "warmup_samples": [], "formal": {"mixed_cpu_shared": [], "device_shared": []},
                        "pairs": []}
            # Warmup pairs (both variants), order alternates.
            for w in range(int(args.warmup)):
                order = ("mixed_cpu_shared", "device_shared") if w % 2 == 0 else ("device_shared", "mixed_cpu_shared")
                for variant in order:
                    req_id = f"{session_id}_{condition}_warm{w}_{variant}"
                    ctx = {"session_id": session_id, "request_id": req_id, "route": condition,
                           "group": "warmup", "variant": variant}
                    rec = execute_sublayer_request(
                        raw, core_items, sw, W32, rd, variant, budget, ctx, out,
                        timeout_ms=args.timeout_ms, session_state=safe_state,
                        fast_precheck_io=args.precheck_io, fast_post_io=args.post_io,
                        completion_mode=args.completion_mode, token_source=token_source,
                        save_arrays_dir=None,
                        m4_bucket=not bool(getattr(args, "no_m4_bucket", False)),
                    chain_mode=bool(getattr(args, "chain_mode", False)))
                    nrec = _record_to_jsonl(completion_fh, ctx, rec)
                    if not cold_done and variant == "mixed_cpu_shared":
                        cold_done = True
                        result["cold_start"] = {
                            "session_id": session_id, "condition": condition, "T": rec["T"],
                            "setup_ms": result["setup_outer_ms"],
                            "weight_hash_check_ms": None,
                            "first_request_total_ms": rec["total_ms"],
                            "first_request_breakdown_ms": rec["timing_breakdown_ms"],
                            "prepare_shared_fetch_pack_ms": prep_manifest["timings_ms"]["shared_fetch_and_pack"],
                            "prepare_shared_reference_ms": prep_manifest["timings_ms"]["shared_references_and_crosschecks"],
                        }
                    warm = {k: rec[k] for k in ("request_id", "variant", "T", "total_ms", "timing_breakdown_ms",
                                                 "effective_tokens_per_s", "completion", "traffic")}
                    warm["completion_records_written"] = nrec
                    cond_rec["warmup_samples"].append(warm)
                    MB._append_jsonl(samples_fh, {"kind": "warmup", "session_id": session_id,
                                               "condition": condition, **warm})
            # Formal paired samples.
            for p in range(int(args.pairs)):
                order = ("mixed_cpu_shared", "device_shared") if p % 2 == 0 else ("device_shared", "mixed_cpu_shared")
                pair = {"pair": p, "order": list(order)}
                for variant in order:
                    req_id = f"{session_id}_{condition}_p{p:02d}_{variant}"
                    ctx = {"session_id": session_id, "request_id": req_id, "route": condition,
                           "group": f"pair_{p:02d}", "variant": variant}
                    rec = execute_sublayer_request(
                        raw, core_items, sw, W32, rd, variant, budget, ctx, out,
                        timeout_ms=args.timeout_ms, session_state=safe_state,
                        fast_precheck_io=args.precheck_io, fast_post_io=args.post_io,
                        completion_mode=args.completion_mode, token_source=token_source,
                        save_arrays_dir=None,
                        m4_bucket=not bool(getattr(args, "no_m4_bucket", False)),
                    chain_mode=bool(getattr(args, "chain_mode", False)))
                    nrec = _record_to_jsonl(completion_fh, ctx, rec)
                    sample = {
                        "request_id": req_id, "variant": variant, "T": rec["T"],
                        "pair": p, "order_position": order.index(variant),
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
                    cond_rec["formal"][variant].append(sample)
                    pair[variant] = sample["total_ms"]
                    MB._append_jsonl(samples_fh, {"kind": "formal", "session_id": session_id,
                                               "condition": condition,
                                               **{k: v for k, v in sample.items() if k != "Y_sha256"}})
                    global_sample_index += 1
                diff = pair["mixed_cpu_shared"] - pair["device_shared"]
                pair["diff_mixed_minus_device_ms"] = round(diff, 4)
                cond_rec["pairs"].append(pair)
                if (p + 1) == int(args.pairs):
                    print(f"bench {session_id} {condition} T={cond_rec['T']} pairs={args.pairs} "
                          f"done warmup={len(cond_rec['warmup_samples'])}", file=sys.stderr, flush=True)
            # Summary statistics for this condition.
            summ = {"T": cond_rec["T"], "route": condition}
            for variant in ("mixed_cpu_shared", "device_shared"):
                ss = cond_rec["formal"][variant]
                summ[variant] = {
                    "n": len(ss),
                    "total_ms": _sublayer_stats([x["total_ms"] for x in ss]),
                    "router_cpu_ms": _sublayer_stats([x["timing_breakdown_ms"]["router_cpu"] for x in ss]),
                    "dispatch_cpu_ms": _sublayer_stats([x["timing_breakdown_ms"]["dispatch_cpu"] for x in ss]),
                    "routed_device_ms": _sublayer_stats([x["timing_breakdown_ms"]["routed_device"] for x in ss]),
                    "shared_branch_ms": _sublayer_stats([x["timing_breakdown_ms"]["shared_branch"] for x in ss]),
                    "final_gate_mul_add_cpu_ms": _sublayer_stats([x["timing_breakdown_ms"]["final_gate_mul_add_cpu"] for x in ss]),
                    "effective_tokens_per_s": _sublayer_stats([x["effective_tokens_per_s"] for x in ss]),
                    "routed_h2d_bytes": sorted({x["traffic"]["routed_h2d_bytes"] for x in ss}),
                    "routed_d2h_bytes": sorted({x["traffic"]["routed_d2h_bytes"] for x in ss}),
                    "shared_h2d_bytes": sorted({x["traffic"]["shared_h2d_bytes"] for x in ss}),
                    "shared_d2h_bytes": sorted({x["traffic"]["shared_d2h_bytes"] for x in ss}),
                    "completion_total_submissions": sorted({x["completion"]["total_submissions"] for x in ss}),
                    "completion_reset_ms_per_task": _sublayer_stats([x["completion"]["reset_ms_per_task"] for x in ss]),
                    "completion_postcheck_ms_per_task": _sublayer_stats([x["completion"]["postcheck_ms_per_task"] for x in ss]),
                    "all_parallel_checks_ok": all(x["verification"]["ok"] and x["router_alignment"]["router_ok"] for x in ss),
                }
            diffs = [x["diff_mixed_minus_device_ms"] for x in cond_rec["pairs"]]
            summ["paired_diff_mixed_minus_device_ms"] = _sublayer_stats(diffs)
            summ["device_shared_faster_pairs"] = int(sum(1 for d in diffs if d > 0))
            cond_rec["summary"] = summ
            # Store detailed formal samples (without giant arrays) in result.json.
            conditions_out[condition] = cond_rec
        result["conditions"] = conditions_out
        completion_fh.close(); completion_fh = None
        samples_fh.close(); samples_fh = None
        result["completion_records"] = {
            "path": completion_path.name, "bytes": completion_path.stat().st_size,
            "sha256": _sha_file(completion_path), "line_count": sum(1 for _ in open(completion_path, "rb")),
        }
        result["bench_samples_jsonl"] = {
            "path": samples_path.name, "bytes": samples_path.stat().st_size,
            "sha256": _sha_file(samples_path), "line_count": sum(1 for _ in open(samples_path, "rb")),
        }
        result["summary"] = {name: rec["summary"] for name, rec in conditions_out.items()}
        result["all_formal_checks_ok"] = all(
            rec["summary"][v]["all_parallel_checks_ok"]
            for rec in conditions_out.values() for v in ("mixed_cpu_shared", "device_shared"))
        if not result["all_formal_checks_ok"]:
            raise RuntimeError("some formal benchmark sample failed numerical/router checks")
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
                result["ok"] = False
                result["health_degradation"] = True
                if not result.get("failure_class"):
                    result["failure_class"] = "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "session_id": session_id,
                      "ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "all_formal_checks_ok": result.get("all_formal_checks_ok"),
                      "summary": {k: {vv: {kk: v[kk]["total_ms"] for kk in ("mixed_cpu_shared", "device_shared")}
                                      for vv in ("__x__",)} for k, v in []}},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=S_ROOT_DEFAULT)
    pp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    pp.add_argument("--e-root", type=Path, default=E_ROOT_DEFAULT)
    pp.add_argument("--b1-root", type=Path, default=B1_ROOT_DEFAULT)
    pp.add_argument("--router-root", type=Path, default=R_ROOT_DEFAULT)
    ep = sub.add_parser("eval")
    ep.add_argument("--root", type=Path, default=S_ROOT_DEFAULT)
    ep.add_argument("--out-dir", type=Path, required=True)
    ep.add_argument("--routes", default="")
    ep.add_argument("--device", default=DEVICE_DEFAULT)
    ep.add_argument("--timeout-ms", type=int, default=4000)
    ep.add_argument("--precheck-io", default="dma", choices=["dma", "inline"])
    ep.add_argument("--post-io", default="dma", choices=["dma", "inline"])
    ep.add_argument("--completion-mode", default="token", choices=["token", "precheck"])
    ep.add_argument("--no-m4-bucket", action="store_true")
    ep.add_argument("--chain-mode", action="store_true")
    ep.add_argument("--purpose", required=True)
    bp = sub.add_parser("bench")
    bp.add_argument("--root", type=Path, default=S_ROOT_DEFAULT)
    bp.add_argument("--out-dir", type=Path, required=True)
    bp.add_argument("--session-id", required=True)
    bp.add_argument("--warmup", type=int, default=5)
    bp.add_argument("--pairs", type=int, default=30)
    bp.add_argument("--device", default=DEVICE_DEFAULT)
    bp.add_argument("--timeout-ms", type=int, default=4000)
    bp.add_argument("--precheck-io", default="dma", choices=["dma", "inline"])
    bp.add_argument("--post-io", default="dma", choices=["dma", "inline"])
    bp.add_argument("--completion-mode", default="token", choices=["token", "precheck"])
    bp.add_argument("--no-m4-bucket", action="store_true")
    bp.add_argument("--chain-mode", action="store_true")
    bp.add_argument("--purpose", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        rep = prepare(args.root, args.a_root, args.e_root, args.b1_root, args.router_root)
        print(json.dumps({"ok": True, "routes": len(rep["routes"]),
                          "shared_weight_sha": rep["shared_weight_metadata"]["files"]["gate_up"]["sha256"],
                          "timings_ms": rep["timings_ms"],
                          "conversion_error_summary": rep["conversion_error_summary"]}, indent=2))
        return 0
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={args.purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    if args.cmd == "eval":
        return run_eval(args)
    if args.cmd == "bench":
        return run_bench(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
