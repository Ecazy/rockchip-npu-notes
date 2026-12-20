#!/usr/bin/env python3
"""Offline CPU reference for the first routed expert of Qwen4-35B-A3B text branch.

Phase A of docs/moe-ep-plan.md. No device access, no runtime/firmware change.

Model contract verified against the pinned checkpoint (Qwen/Qwen4-35B-A3B
revision c93e56b88723044caa5fb44d752795e41f7a0cc8) and upstream Transformers
(huggingface/transformers revision 71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405):

  model.language_model.layers.0.mlp.experts.gate_up_proj : BF16 [256, 1024, 2048]
  model.language_model.layers.0.mlp.experts.down_proj    : BF16 [256, 2048, 512]

For expert e, upstream does:
  gate, up = F.linear(x, gate_up_proj[e]).chunk(2, dim=-1)
  y = F.linear(act(gate) * up, down_proj[e])
with act=SiLU and no bias.  In row-vector convention:
  Wg = gate_up_proj[e][:512].T   [2048, 512]
  Wu = gate_up_proj[e][512:].T   [2048, 512]
  Wd = down_proj[e].T            [512, 2048]
  G = X @ Wg, U = X @ Wu, Z = SiLU(G) * U, F = Z @ Wd

The reference uses an explicit sequential K-loop in FP32 (independent of BLAS
blocking) for both the raw-BF16-weight and converted-FP16-weight paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from rk1828_weight_pack import pack_matrix, unpack_matrix  # noqa: E402

MODEL_ID = "Qwen/Qwen4-35B-A3B"
MODEL_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
TRANSFORMERS_REPO = "huggingface/transformers"
TRANSFORMERS_REVISION = "71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405"
DEFAULT_ROOT = WORKSPACE_ROOT / "results" / "2026-12-19-moe-ep-A"

HIDDEN = 2048
INTERMEDIATE = 512
NUM_EXPERTS = 256
TOP_K = 8
LAYER = 0
EXPERT = 0

GATE_UP_KEY = "model.language_model.layers.0.mlp.experts.gate_up_proj"
DOWN_KEY = "model.language_model.layers.0.mlp.experts.down_proj"
SOURCE_SHARD_GATE_UP = "model-00011-of-00033.safetensors"
SOURCE_SHARD_DOWN = "model-00012-of-00033.safetensors"
RAW_GATE_UP_REL = "raw/layer0_expert0_gate_up_proj.bf16.bin"
RAW_DOWN_REL = "raw/layer0_expert0_down_proj.bf16.bin"

# Deterministic frozen inputs (all generated as FP16, then promoted exactly to FP32).
INPUT_SPECS = {
    "zero_T1": {"kind": "zeros", "rows": 1, "seed": None, "scale": 1.0},
    "sample_T1": {"kind": "normal", "rows": 1, "seed": 2026121901, "scale": 1.0},
    "sample_T8": {"kind": "normal", "rows": 8, "seed": 2026121902, "scale": 1.0},
    "calibration_T32": {"kind": "normal", "rows": 32, "seed": 2026121903, "scale": 1.0},
    "validation_T16": {"kind": "normal", "rows": 16, "seed": 2026121904, "scale": 1.0},
}
CALIBRATION_SAMPLE = "calibration_T32"
VALIDATION_SAMPLE = "validation_T16"
DEV_SAMPLES = ("zero_T1", "sample_T1", "sample_T8")

# Frozen before any device run. Criterion for every stage:
#   finite(actual, reference) and |actual-reference| <= atol + rtol*|reference|
# Values are calibrated offline as described in BUDGET_SOURCE.
FROZEN_BUDGET = {
    "G": {"atol": 5.0e-4, "rtol": 1.0e-3},
    "U": {"atol": 5.0e-4, "rtol": 1.0e-3},
    "Z": {"atol": 5.0e-3, "rtol": 2.0e-3},
    "F": {"atol": 1.0e-2, "rtol": 2.0e-3},
}
BUDGET_SOURCE = (
    "Offline FP16 execution-rounding model on calibration_T32: FP16 inputs and "
    "converted-FP16 weights, FP32 accumulation in K-tiles of 128, FP16 output "
    "rounding for G/U, FP16 sigmoid/SiLU/multiply staging for Z, and FP16 final "
    "F output; compared elementwise with the independent sequential-FP32 reference "
    "on converted FP16 weights. Frozen thresholds include margin above the "
    "calibration envelope and are checked unchanged on reserved validation_T16."
)
BUDGET_STAGE_SOURCE = {
    "G": "FP16 GEMM output rounding + FP32 K-tile accumulation order; calibration envelope with >=2x margin",
    "U": "FP16 GEMM output rounding + FP32 K-tile accumulation order; calibration envelope with >=2x margin",
    "Z": "FP16 G/U rounding propagated through FP16-staged sigmoid, SiLU and multiply; calibration envelope with >=2x margin",
    "F": "FP16 Z rounding propagated through 512-term FP32 down projection plus FP16 final output rounding; calibration envelope with >=2x margin",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_to_root(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_bf16_bits(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    bits = np.fromfile(path, dtype="<u2")
    expected = int(np.prod(shape))
    if bits.size != expected:
        raise ValueError(f"{path}: expected {expected} BF16 words for shape {shape}, got {bits.size}")
    return bits.reshape(shape)


def bf16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype="<u2")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def convert_bf16_bits_to_fp16(bits: np.ndarray) -> np.ndarray:
    fp32 = bf16_bits_to_fp32(bits)
    with np.errstate(over="ignore", invalid="ignore"):
        fp16 = fp32.astype(np.float16)
    if not np.isfinite(fp16).all():
        raise ValueError("BF16->FP16 conversion produced non-finite values")
    return np.ascontiguousarray(fp16)


def fp16_to_fp32(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float16).astype(np.float32)


def fp16_bits(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype="<f2")
    return arr.view("<u2")


def fp16_round_fp32(values: np.ndarray) -> np.ndarray:
    """Round FP32 values to nearest-even FP16 and return their exact FP32 values."""
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.asarray(values, dtype=np.float32).astype(np.float16)
    if not np.isfinite(rounded).all():
        raise ValueError("FP16 rounding produced non-finite values")
    return rounded.astype(np.float32)


def split_fused_weights(gate_up: np.ndarray, down: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split upstream fused storage into row-vector Wg, Wu, Wd."""
    gate_up = np.asarray(gate_up)
    down = np.asarray(down)
    if gate_up.shape != (2 * INTERMEDIATE, HIDDEN):
        raise ValueError(f"gate_up expert shape must be {(2 * INTERMEDIATE, HIDDEN)}, got {gate_up.shape}")
    if down.shape != (HIDDEN, INTERMEDIATE):
        raise ValueError(f"down expert shape must be {(HIDDEN, INTERMEDIATE)}, got {down.shape}")
    wg = np.ascontiguousarray(gate_up[:INTERMEDIATE, :].T)
    wu = np.ascontiguousarray(gate_up[INTERMEDIATE:, :].T)
    wd = np.ascontiguousarray(down.T)
    return wg, wu, wd


def converted_weights_fp16(gate_up_bits: np.ndarray, down_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gate_up = convert_bf16_bits_to_fp16(gate_up_bits)
    down = convert_bf16_bits_to_fp16(down_bits)
    return split_fused_weights(gate_up, down)


def reference_weights_bf16(gate_up_bits: np.ndarray, down_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gate_up = bf16_bits_to_fp32(gate_up_bits)
    down = bf16_bits_to_fp32(down_bits)
    return split_fused_weights(gate_up, down)


def validate_forward_shapes(x: np.ndarray, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray):
    x = np.asarray(x)
    wg = np.asarray(wg)
    wu = np.asarray(wu)
    wd = np.asarray(wd)
    if x.ndim != 2 or wg.ndim != 2 or wu.ndim != 2 or wd.ndim != 2:
        raise ValueError("routed_expert_forward requires 2-D X, Wg, Wu, Wd")
    hidden = wg.shape[0]
    inter = wg.shape[1]
    if wu.shape != (hidden, inter):
        raise ValueError(f"Wu shape {wu.shape} must equal Wg shape {(hidden, inter)}")
    if x.shape[1] != hidden:
        raise ValueError(f"X shape {x.shape} does not have hidden dimension {hidden}")
    if wd.shape != (inter, hidden):
        raise ValueError(f"Wd shape {wd.shape} must be {(inter, hidden)} for Wg {wg.shape}")
    return x, wg, wu, wd


def sequential_fp32_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Deterministic FP32 matrix multiply with explicit sequential K accumulation."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
    for k in range(a.shape[1]):
        out += a[:, k : k + 1] * b[k : k + 1, :]
    return out


def chunked_fp32_matmul(a: np.ndarray, b: np.ndarray, chunk: int = 128) -> np.ndarray:
    """FP32 accumulation split into K-tiles, used only by the offline error simulator."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul shape mismatch: {a.shape} @ {b.shape}")
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
    for k0 in range(0, a.shape[1], chunk):
        part = np.zeros_like(out)
        for k in range(k0, min(k0 + chunk, a.shape[1])):
            part += a[:, k : k + 1] * b[k : k + 1, :]
        out += part
    return out


def sigmoid_fp32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def silu_fp32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x * sigmoid_fp32(x)


def routed_expert_forward(
    x: np.ndarray,
    wg: np.ndarray,
    wu: np.ndarray,
    wd: np.ndarray,
    *,
    matmul=sequential_fp32_matmul,
) -> dict[str, np.ndarray]:
    x, wg, wu, wd = validate_forward_shapes(x, wg, wu, wd)
    x32 = np.asarray(x, dtype=np.float32)
    wg32 = np.asarray(wg, dtype=np.float32)
    wu32 = np.asarray(wu, dtype=np.float32)
    wd32 = np.asarray(wd, dtype=np.float32)
    g = matmul(x32, wg32)
    u = matmul(x32, wu32)
    z = silu_fp32(g) * u
    f = matmul(z, wd32)
    return {"G": g, "U": u, "Z": z, "F": f}


def simulated_fp16_execution(
    x: np.ndarray,
    wg: np.ndarray,
    wu: np.ndarray,
    wd: np.ndarray,
    *,
    chunk: int = 128,
) -> dict[str, np.ndarray]:
    """Offline model of a pessimistic FP16 storage / FP32 accumulation chain."""
    x, wg, wu, wd = validate_forward_shapes(x, wg, wu, wd)
    x32 = np.asarray(x, dtype=np.float32)
    wg32 = np.asarray(wg, dtype=np.float32)
    wu32 = np.asarray(wu, dtype=np.float32)
    wd32 = np.asarray(wd, dtype=np.float32)
    g = fp16_round_fp32(chunked_fp32_matmul(x32, wg32, chunk=chunk))
    u = fp16_round_fp32(chunked_fp32_matmul(x32, wu32, chunk=chunk))
    sig16 = fp16_round_fp32(sigmoid_fp32(g))
    silu16 = fp16_round_fp32(sig16 * g)
    z = fp16_round_fp32(silu16 * u)
    f = fp16_round_fp32(chunked_fp32_matmul(z, wd32, chunk=chunk))
    return {"G": g, "U": u, "Z": z, "F": f}


def compute_references_from_bits(
    x_fp16: np.ndarray,
    gate_up_bits: np.ndarray,
    down_bits: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    x = np.asarray(x_fp16)
    if x.dtype != np.float16:
        raise ValueError("frozen inputs must be stored as float16")
    x32 = x.astype(np.float32)
    wg_b, wu_b, wd_b = reference_weights_bf16(gate_up_bits, down_bits)
    wg_h, wu_h, wd_h = converted_weights_fp16(gate_up_bits, down_bits)
    return {
        "raw_bf16_weights": routed_expert_forward(x32, wg_b, wu_b, wd_b),
        "fp16_converted_weights": routed_expert_forward(x32, fp16_to_fp32(wg_h), fp16_to_fp32(wu_h), fp16_to_fp32(wd_h)),
    }


def compare_tensors(actual: np.ndarray, reference: np.ndarray, atol: float, rtol: float) -> dict:
    """Elementwise criterion: finite and |actual-reference| <= atol + rtol*|reference|."""
    if not (np.isfinite(atol) and np.isfinite(rtol) and atol >= 0 and rtol >= 0):
        raise ValueError("atol and rtol must be finite non-negative numbers")
    a = np.asarray(actual)
    r = np.asarray(reference)
    report = {
        "ok": False,
        "shape_actual": list(a.shape),
        "shape_reference": list(r.shape),
        "dtype_actual": str(a.dtype),
        "dtype_reference": str(r.dtype),
        "atol": float(atol),
        "rtol": float(rtol),
        "criterion": "all finite and abs(actual-reference) <= atol + rtol*abs(reference)",
    }
    if a.shape != r.shape:
        report["error"] = f"shape mismatch: {a.shape} != {r.shape}"
        return report
    a64 = a.astype(np.float64)
    r64 = r.astype(np.float64)
    a_finite = np.isfinite(a64)
    r_finite = np.isfinite(r64)
    both_finite = a_finite & r_finite
    diff = np.abs(a64 - r64)
    limit = atol + rtol * np.abs(r64)
    over = np.where(both_finite, diff > limit, True)
    finite = bool(both_finite.all())
    exceed_count = int(np.count_nonzero(over))
    if exceed_count:
        first_idx = tuple(int(v) for v in np.argwhere(over)[0])
        first = {
            "index": list(first_idx),
            "actual": float(a64[first_idx]) if np.isfinite(a64[first_idx]) else None,
            "reference": float(r64[first_idx]) if np.isfinite(r64[first_idx]) else None,
            "abs_error": float(diff[first_idx]) if both_finite[first_idx] else None,
            "limit": float(limit[first_idx]) if np.isfinite(r64[first_idx]) else None,
        }
        first_index = list(first_idx)
    else:
        first = None
        first_index = None
    finite_diff = np.where(both_finite, diff, -np.inf)
    finite_ratio = np.where(both_finite, diff / limit, -np.inf)
    if np.any(both_finite):
        flat_max = int(np.argmax(finite_diff))
        max_idx = tuple(int(v) for v in np.unravel_index(flat_max, diff.shape))
        flat_ratio = int(np.argmax(finite_ratio))
        ratio_idx = tuple(int(v) for v in np.unravel_index(flat_ratio, diff.shape))
        max_abs_error = float(diff[max_idx])
        max_abs_error_index = list(max_idx)
        max_tolerance_ratio = float(finite_ratio[ratio_idx])
        max_tolerance_ratio_index = list(ratio_idx)
    else:
        max_abs_error = None
        max_abs_error_index = None
        max_tolerance_ratio = None
        max_tolerance_ratio_index = None
    report.update(
        {
            "elements": int(a.size),
            "finite": finite,
            "nonfinite_actual_count": int(np.count_nonzero(~a_finite)),
            "nonfinite_reference_count": int(np.count_nonzero(~r_finite)),
            "max_abs_error": max_abs_error,
            "max_abs_error_index": max_abs_error_index,
            "max_tolerance_ratio": max_tolerance_ratio,
            "max_tolerance_ratio_index": max_tolerance_ratio_index,
            "exceeds_count": exceed_count,
            "first_exceed_index": first_index,
            "first_exceed": first,
            "max_reference_abs": float(np.max(np.abs(r64))) if r64.size else 0.0,
        }
    )
    report["ok"] = bool(finite and exceed_count == 0)
    return report


def compact_comparison(report: dict) -> dict:
    keys = (
        "ok",
        "elements",
        "finite",
        "max_abs_error",
        "max_abs_error_index",
        "max_tolerance_ratio",
        "max_tolerance_ratio_index",
        "exceeds_count",
        "first_exceed_index",
        "first_exceed",
        "nonfinite_actual_count",
        "nonfinite_reference_count",
        "atol",
        "rtol",
    )
    return {k: report[k] for k in keys if k in report}


def input_from_spec(spec: dict) -> np.ndarray:
    rows = int(spec["rows"])
    kind = spec["kind"]
    if kind == "zeros":
        return np.zeros((rows, HIDDEN), dtype=np.float16)
    if kind == "normal":
        rng = np.random.default_rng(int(spec["seed"]))
        values = rng.standard_normal((rows, HIDDEN)) * float(spec.get("scale", 1.0))
        return values.astype(np.float16)
    raise ValueError(f"unknown input kind {kind!r}")


def load_archived_weights(root: Path):
    meta = json.loads((root / "source/source_metadata.json").read_text(encoding="utf-8"))
    gate_up_bits = load_bf16_bits(root / RAW_GATE_UP_REL, (2 * INTERMEDIATE, HIDDEN))
    down_bits = load_bf16_bits(root / RAW_DOWN_REL, (HIDDEN, INTERMEDIATE))
    return meta, gate_up_bits, down_bits


def load_frozen_input(root: Path, name: str) -> np.ndarray:
    arr = np.load(root / "inputs" / f"{name}.npy")
    if arr.dtype != np.float16 or arr.shape != (INPUT_SPECS[name]["rows"], HIDDEN):
        raise ValueError(f"archived input {name} has wrong shape/dtype: {arr.shape} {arr.dtype}")
    return arr


def load_frozen_weights(root: Path):
    wg = np.fromfile(root / "weights/Wg.fp16.bin", dtype="<f2").reshape(HIDDEN, INTERMEDIATE)
    wu = np.fromfile(root / "weights/Wu.fp16.bin", dtype="<f2").reshape(HIDDEN, INTERMEDIATE)
    wd = np.fromfile(root / "weights/Wd.fp16.bin", dtype="<f2").reshape(INTERMEDIATE, HIDDEN)
    return wg, wu, wd


def _write_fp16_bin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(arr, dtype="<f2").tobytes(order="C"))


def _read_fp16_bin(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.fromfile(path, dtype="<f2")
    if arr.size != int(np.prod(shape)):
        raise ValueError(f"{path}: expected {int(np.prod(shape))} FP16 values, got {arr.size}")
    return arr.reshape(shape)


def build_weights(root: Path, gate_up_bits: np.ndarray, down_bits: np.ndarray) -> dict:
    gate_up_fp16 = convert_bf16_bits_to_fp16(gate_up_bits)
    down_fp16 = convert_bf16_bits_to_fp16(down_bits)
    wg, wu, wd = split_fused_weights(gate_up_fp16, down_fp16)
    # Transpose must be bit-identical to the converted checkpoint halves.
    if not np.array_equal(fp16_bits(wg.T), fp16_bits(gate_up_fp16[:INTERMEDIATE, :])):
        raise AssertionError("Wg transpose does not match converted gate rows")
    if not np.array_equal(fp16_bits(wu.T), fp16_bits(gate_up_fp16[INTERMEDIATE:, :])):
        raise AssertionError("Wu transpose does not match converted up rows")
    if not np.array_equal(fp16_bits(wd.T), fp16_bits(down_fp16)):
        raise AssertionError("Wd transpose does not match converted down rows")
    for name, arr, shape in (("Wg", wg, (HIDDEN, INTERMEDIATE)), ("Wu", wu, (HIDDEN, INTERMEDIATE)), ("Wd", wd, (INTERMEDIATE, HIDDEN))):
        if arr.shape != shape or arr.dtype != np.float16:
            raise AssertionError(f"{name} shape/dtype mismatch: {arr.shape} {arr.dtype}")
        _write_fp16_bin(root / f"weights/{name}.fp16.bin", arr)
        packed = pack_matrix(arr)
        packed_bytes = np.ascontiguousarray(packed, dtype="<f2").tobytes(order="C")
        (root / f"weights/packed/{name}.packed.bin").write_bytes(packed_bytes)
        unpacked = unpack_matrix(packed, shape[0], shape[1])
        if not np.array_equal(fp16_bits(unpacked), fp16_bits(arr)):
            raise AssertionError(f"{name} pack/unpack roundtrip is not bitwise identical")
    conversion_stats = {}
    for label, raw_bits, converted in (
        ("gate_up_proj", gate_up_bits, gate_up_fp16),
        ("down_proj", down_bits, down_fp16),
    ):
        raw_f32 = bf16_bits_to_fp32(raw_bits)
        conv_f32 = converted.astype(np.float32)
        diff = np.abs(conv_f32 - raw_f32)
        conversion_stats[label] = {
            "shape": list(raw_bits.shape),
            "raw_dtype": "BF16",
            "converted_dtype": "FP16",
            "finite": bool(np.isfinite(converted).all()),
            "nonzero_bf16_count": int(np.count_nonzero(raw_bits)),
            "subnormal_fp16_count": int(np.count_nonzero((converted != 0) & (np.abs(conv_f32) < 2.0 ** -14))),
            "changed_count": int(np.count_nonzero(diff != 0)),
            "max_abs_error": float(diff.max()),
            "max_reference_abs": float(np.abs(raw_f32).max()),
            "raw_min": float(raw_f32.min()),
            "raw_max": float(raw_f32.max()),
            "raw_std": float(raw_f32.std()),
        }
    meta = {
        "schema": "rk1828-moe-ep-a-weights-v1",
        "layout": "row-vector multiplicands",
        "weights": {
            "Wg": {"shape": [HIDDEN, INTERMEDIATE], "dtype": "float16", "endianness": "little", "order": "C", "file": "weights/Wg.fp16.bin", "source_slice": "gate_up_proj[e][:512].T"},
            "Wu": {"shape": [HIDDEN, INTERMEDIATE], "dtype": "float16", "endianness": "little", "order": "C", "file": "weights/Wu.fp16.bin", "source_slice": "gate_up_proj[e][512:].T"},
            "Wd": {"shape": [INTERMEDIATE, HIDDEN], "dtype": "float16", "endianness": "little", "order": "C", "file": "weights/Wd.fp16.bin", "source_slice": "down_proj[e].T"},
        },
        "packed": {
            "packer": "tools/rk1828_weight_pack.py pairwise block layout (COL_TILE=16, ROW_TILE=32)",
            "files": {
                "Wg": {"shape": [HIDDEN, INTERMEDIATE], "file": "weights/packed/Wg.packed.bin", "bytes": (root / "weights/packed/Wg.packed.bin").stat().st_size},
                "Wu": {"shape": [HIDDEN, INTERMEDIATE], "file": "weights/packed/Wu.packed.bin", "bytes": (root / "weights/packed/Wu.packed.bin").stat().st_size},
                "Wd": {"shape": [INTERMEDIATE, HIDDEN], "file": "weights/packed/Wd.packed.bin", "bytes": (root / "weights/packed/Wd.packed.bin").stat().st_size},
            },
            "roundtrip_bitwise_identical": True,
        },
        "conversion": conversion_stats,
        "transpose_checks_bitwise_identical": True,
    }
    write_json(root / "weights/weights_metadata.json", meta)
    return meta


def build_inputs(root: Path) -> dict:
    meta = {"schema": "rk1828-moe-ep-a-inputs-v1", "shape": [None, HIDDEN], "dtype": "float16", "file_format": "numpy .npy", "samples": {}}
    for name, spec in INPUT_SPECS.items():
        arr = input_from_spec(spec)
        path = root / "inputs" / f"{name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
        meta["samples"][name] = {
            "file": f"inputs/{name}.npy",
            "rows": int(arr.shape[0]),
            "shape": list(arr.shape),
            "seed": spec["seed"],
            "kind": spec["kind"],
            "scale": spec["scale"],
            "min": float(arr.min()),
            "max": float(arr.max()),
            "std": float(arr.astype(np.float32).std()),
            "all_zero": bool(np.all(arr == 0)),
        }
    write_json(root / "inputs/inputs_metadata.json", meta)
    return meta


def build_references(root: Path, gate_up_bits: np.ndarray, down_bits: np.ndarray) -> dict:
    summaries = {}
    all_conversion_outputs = {}
    for sample in INPUT_SPECS:
        x = load_frozen_input(root, sample)
        refs = compute_references_from_bits(x, gate_up_bits, down_bits)
        for ref_kind, outputs in refs.items():
            directory = root / "reference" / ref_kind
            directory.mkdir(parents=True, exist_ok=True)
            for stage in ("G", "U", "Z", "F"):
                arr = np.ascontiguousarray(outputs[stage], dtype=np.float32)
                np.save(directory / f"{sample}_{stage}.npy", arr)
        sample_conv = {}
        for stage in ("G", "U", "Z", "F"):
            a = refs["raw_bf16_weights"][stage]
            b = refs["fp16_converted_weights"][stage]
            diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
            sample_conv[stage] = {
                "max_abs_error": float(diff.max()),
                "nonzero_diff_count": int(np.count_nonzero(diff)),
                "max_reference_abs": float(np.abs(b).max()),
            }
        all_conversion_outputs[sample] = sample_conv
        summaries[sample] = {
            stage: {
                "shape": list(refs["fp16_converted_weights"][stage].shape),
                "max_abs": float(np.max(np.abs(refs["fp16_converted_weights"][stage]))),
                "all_finite": bool(np.isfinite(refs["fp16_converted_weights"][stage]).all()),
            }
            for stage in ("G", "U", "Z", "F")
        }
    ref_meta = {
        "schema": "rk1828-moe-ep-a-reference-v1",
        "accumulation": "explicit sequential FP32 over K (independent of BLAS blocking)",
        "weight_paths": {
            "raw_bf16_weights": "BF16 bit patterns promoted exactly to FP32",
            "fp16_converted_weights": "BF16 converted to FP16 (round-to-nearest-even) then promoted to FP32",
        },
        "input": "frozen FP16 inputs promoted exactly to FP32",
        "stages": {
            "G": "X @ Wg",
            "U": "X @ Wu",
            "Z": "SiLU(G) * U",
            "F": "Z @ Wd",
        },
        "array_files": "reference/<weight_path>/{sample}_{stage}.npy, dtype float32",
        "sample_summary_fp16_converted_weights": summaries,
        "conversion_output_diff_raw_vs_fp16": all_conversion_outputs,
    }
    write_json(root / "reference/reference_metadata.json", ref_meta)
    return ref_meta


def build_conversion_error_report(root: Path, weights_meta: dict, ref_meta: dict) -> dict:
    report = {
        "schema": "rk1828-moe-ep-a-conversion-error-v1",
        "definition": "Difference between independent FP32-accumulation reference using raw BF16 weights and using converted FP16 weights.",
        "weight_conversion": weights_meta["conversion"],
        "output_conversion_error": ref_meta["conversion_output_diff_raw_vs_fp16"],
        "summary": {},
    }
    max_abs = 0.0
    for sample, stages in ref_meta["conversion_output_diff_raw_vs_fp16"].items():
        for stage, stats in stages.items():
            max_abs = max(max_abs, stats["max_abs_error"])
    for label, stats in weights_meta["conversion"].items():
        max_abs = max(max_abs, stats["max_abs_error"])
    report["summary"]["max_abs_error_any_stage_or_weight"] = max_abs
    report["note"] = (
        "BF16 has 7 mantissa bits and FP16 has 10, so almost all finite BF16 weights are exactly "
        "representable in FP16; only very small values below the FP16 normal range (2^-14) are rounded "
        "as FP16 subnormals. No overflow or non-finite conversion occurred."
    )
    write_json(root / "errors/conversion_error.json", report)
    return report


def build_budget_report(root: Path, gate_up_bits: np.ndarray, down_bits: np.ndarray) -> dict:
    wg, wu, wd = converted_weights_fp16(gate_up_bits, down_bits)
    wg32, wu32, wd32 = fp16_to_fp32(wg), fp16_to_fp32(wu), fp16_to_fp32(wd)

    sample_reports = {}
    validation = {}
    for sample in INPUT_SPECS:
        x = load_frozen_input(root, sample)
        x32 = x.astype(np.float32)
        ref = routed_expert_forward(x32, wg32, wu32, wd32)
        sim = simulated_fp16_execution(x32, wg32, wu32, wd32)
        sample_report = {"simulation_chunk_k": 128, "stages": {}}
        for stage in ("G", "U", "Z", "F"):
            tol = FROZEN_BUDGET[stage]
            rep = compare_tensors(sim[stage], ref[stage], tol["atol"], tol["rtol"])
            sample_report["stages"][stage] = compact_comparison(rep)
        sample_reports[sample] = sample_report
        if sample == VALIDATION_SAMPLE:
            validation = sample_report

    stages = {}
    for stage in ("G", "U", "Z", "F"):
        tol = FROZEN_BUDGET[stage]
        cal = sample_reports[CALIBRATION_SAMPLE]["stages"][stage]
        val = sample_reports[VALIDATION_SAMPLE]["stages"][stage]
        cal_ratio = cal["max_tolerance_ratio"]
        val_ratio = val["max_tolerance_ratio"]
        stages[stage] = {
            "shape_per_row": [INTERMEDIATE] if stage in ("G", "U", "Z") else [HIDDEN],
            "atol": tol["atol"],
            "rtol": tol["rtol"],
            "source": BUDGET_STAGE_SOURCE[stage],
            "calibration": cal,
            "validation": val,
            "calibration_margin": (1.0 / cal_ratio) if cal_ratio else None,
            "validation_margin": (1.0 / val_ratio) if val_ratio else None,
        }
        if not cal["ok"] or not val["ok"]:
            raise AssertionError(f"frozen budget fails simulated calibration/validation at stage {stage}")
    budget = {
        "schema": "rk1828-moe-ep-a-frozen-budget-v1",
        "frozen_before_device_run": True,
        "criterion": "elementwise: all values finite and abs(actual-reference) <= atol + rtol*abs(reference)",
        "reporting_required": [
            "max_abs_error",
            "max_abs_error_index",
            "max_tolerance_ratio",
            "exceeds_count",
            "first_exceed_index",
            "finite",
        ],
        "reference": {
            "kind": "fp16_converted_weights independent FP32 sequential accumulation",
            "files": "reference/fp16_converted_weights/{sample}_{stage}.npy",
            "conversion_error_separate": "errors/conversion_error.json",
        },
        "source": BUDGET_SOURCE,
        "simulation": {
            "chunk_k": 128,
            "fp16_output_rounding_stages": ["G", "U", "sigmoid", "SiLU", "Z", "F"],
            "fp32_accumulation": True,
            "note": "Pessimistic offline staging model; hardware accumulation/tiling precision must be confirmed in phase B, never hidden by loosening post-hoc budgets.",
        },
        "calibration_set": CALIBRATION_SAMPLE,
        "reserved_validation_set": VALIDATION_SAMPLE,
        "frozen_device_samples": list(DEV_SAMPLES),
        "stages": stages,
        "all_sample_simulations": sample_reports,
    }
    write_json(root / "budget/frozen_budget.json", budget)
    return budget


def build_memory_inventory(root: Path) -> dict:
    wg_bytes = HIDDEN * INTERMEDIATE * 2
    wd_bytes = INTERMEDIATE * HIDDEN * 2
    expert_bytes = wg_bytes * 2 + wd_bytes
    experts_per_core = NUM_EXPERTS // 4
    core_weights = expert_bytes * experts_per_core
    all_core_weights = core_weights * 4
    t8 = 8
    scenario_t8 = {
        "name": "phase_B_core0_single_expert_T8_known_buffers",
        "core": 0,
        "bank_id": 0,
        "experts": [0],
        "packed_weights_bytes": expert_bytes,
        "weights_256B_aligned_bytes": expert_bytes,
        "input_X_bytes_T8_fp16": t8 * HIDDEN * 2,
        "intermediate_G_U_Z_each_bytes_T8_fp16": t8 * INTERMEDIATE * 2,
        "intermediate_G_U_Z_total_bytes_T8_fp16": 3 * t8 * INTERMEDIATE * 2,
        "output_F_bytes_T8_fp16": t8 * HIDDEN * 2,
        "known_fixed_buffers_total_bytes": expert_bytes + t8 * HIDDEN * 2 + 3 * t8 * INTERMEDIATE * 2 + t8 * HIDDEN * 2,
        "program_descriptor_scratch_bytes": None,
        "note": "Program/descriptor/scratch/TCM sizes depend on phase B kernel and are intentionally null here; allocate and measure actual used bytes in B.",
    }
    scenario_64 = {
        "per_core_experts": experts_per_core,
        "per_core_packed_weights_bytes": core_weights,
        "per_core_packed_weights_MiB": core_weights / (1024 * 1024),
        "four_cores_packed_weights_bytes": all_core_weights,
        "four_cores_packed_weights_GiB": all_core_weights / (1024 ** 3),
        "nominal_local_window_bytes_per_core": 1024 ** 3,
        "nominal_remaining_after_64_experts_bytes": 1024 ** 3 - core_weights,
        "full_per_core_double_buffer_bytes": 2 * core_weights,
        "nominal_remaining_after_full_double_buffer_bytes": 1024 ** 3 - 2 * core_weights,
        "actual_allocatable_bytes_measured": None,
        "largest_contiguous_free_bytes_measured": None,
    }
    inventory = {
        "schema": "rk1828-moe-ep-a-memory-inventory-v1",
        "phase_a_device_measurements": False,
        "dimensions": {"H": HIDDEN, "I": INTERMEDIATE, "E": NUM_EXPERTS, "K": TOP_K, "layer": LAYER, "expert": EXPERT},
        "layouts": {
            "checkpoint_gate_up_proj_expert_slice": {"shape": [2 * INTERMEDIATE, HIDDEN], "dtype": "BF16", "bytes": 2 * INTERMEDIATE * HIDDEN * 2},
            "checkpoint_down_proj_expert_slice": {"shape": [HIDDEN, INTERMEDIATE], "dtype": "BF16", "bytes": HIDDEN * INTERMEDIATE * 2},
            "row_vector_fp16": {
                "Wg": {"shape": [HIDDEN, INTERMEDIATE], "bytes": wg_bytes},
                "Wu": {"shape": [HIDDEN, INTERMEDIATE], "bytes": wg_bytes},
                "Wd": {"shape": [INTERMEDIATE, HIDDEN], "bytes": wd_bytes},
                "total_bytes": expert_bytes,
                "total_MiB": expert_bytes / (1024 * 1024),
            },
            "packed_vendor_layout_fp16": {
                "packer": "rk1828_weight_pack.pack_matrix(COL_TILE=16, ROW_TILE=32)",
                "Wg_bytes": wg_bytes,
                "Wu_bytes": wg_bytes,
                "Wd_bytes": wd_bytes,
                "total_bytes_per_expert": expert_bytes,
                "alignment_bytes": 256,
                "extra_padding_bytes_per_expert": 0,
                "note": "2048,512,512 all divisible by tile requirements; no padding needed for these shapes.",
            },
        },
        "single_expert_total_fp16_bytes": expert_bytes,
        "per_token_eight_expert_weight_read_bytes_upper_bound": 8 * expert_bytes,
        "per_token_flops_estimate": {
            "formula": "8 * 2 * (2*H*I + I*H) = 8 * 3 * 2 * H * I",
            "value": 8 * 3 * 2 * HIDDEN * INTERMEDIATE,
            "note": "Matches plan statement ~50.33 MFLOP per token (MAC counted as 2 FLOPs), excludes activation and padding.",
        },
        "phase_B_single_core_scenario": scenario_t8,
        "four_core_64_experts_per_core_planning": scenario_64,
        "raw2_abi_reference": {
            "spec": "specs/raw-direct-firmware-abi.md section 3.1",
            "windows": "Core c DRAM window 1 GiB nominal, bank_id=c, ep_paddr = 0x400000000 + c*0x40000000, local_addr = ep_paddr & 0x3FFFFFFF",
            "capacity_status": "nominal from ABI; actual allocatable and largest contiguous block remain unmeasured offline and must be measured in phase B",
        },
    }
    write_json(root / "memory_inventory.json", inventory)
    return inventory


def write_readme(root: Path) -> None:
    readme = """<!-- claims-header -->
# 2026-12-19 · MoE EP 阶段 A（离线参考与规划）

本目录是 [docs/moe-ep-plan.md](../../docs/moe-ep-plan.md) 阶段 A 的离线归档；唯一台账入口为 [CLAIMS.md](../../CLAIMS.md)，本阶段不新增硬件结论（相关背景仅引用 C-1919 的路线 2 离线/既有基线边界）。阶段 A **未访问设备**、未改运行时或固件，未下载完整模型。

## 模型与映射（真实 checkpoint 权重）

- 模型：`Qwen/Qwen4-35B-A3B`，锁定 revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`，`config.json` 与 `model.safetensors.index.json` 均存 `source/`。
- 上游实现：`huggingface/transformers` revision `71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405`，`modeling_qwen4_moe.py`、`modular_qwen4_moe.py`、`configuration_qwen4_moe.py` 存 `source/`。
- 文本分支首个含 routed experts 的层是 **layer 0**（40 层每层都含 routed experts；`mtp.layers.0` 是 MTP 分支，不选）。
- 选中 **expert 0**。键名与形状：
  - `model.language_model.layers.0.mlp.experts.gate_up_proj`：BF16 `[256, 1024, 2048]`；expert 0 切片 `[1024, 2048]`（4 MiB）。
  - `model.language_model.layers.0.mlp.experts.down_proj`：BF16 `[256, 2048, 512]`；expert 0 切片 `[2048, 512]`（2 MiB）。
- 两个 expert tensor 均**无 bias**（index 与 safetensors header 均只有上述两键）。上游 `Qwen4MoeTextExperts.forward`：
  - `gate, up = F.linear(x, gate_up_proj[e]).chunk(2, dim=-1)`：先 gate 后 up，各 512；
  - `act = SiLU`（config `hidden_act = "silu"`）；`y = F.linear(SiLU(gate) * up, down_proj[e])`；
  - expert 内部**无额外缩放**；router 权重在 expert 外相乘，本阶段排除 Router、共享专家、注意力、残差及其它层。
- 行向量约定下 `Wg = gate_up_proj[e][:512].T`、`Wu = gate_up_proj[e][512:].T`、`Wd = down_proj[e].T`，即 `Wg/Wu: [2048,512]`、`Wd: [512,2048]`。所有转置与拆分均有逐位校验。

## 原始切片获取

只通过 `hf-mirror.com` 读取 safetensors header，并按 HTTP Range 取 expert 0 的连续切片：

| shard | header len | 数据起点 | tensor 切片在 shard 的 data offsets | 绝对 Range（含端点） | 结果 |
|---|---:|---:|---|---|---|
| `model-00011-of-00033.safetensors` | 2536 | 2544 | `gate_up_proj`: `[16384, 4210688)` | `18928-4213231` | HTTP 206，4,194,304 B |
| `model-00012-of-00033.safetensors` | 696 | 704 | `down_proj`: `[0, 2097152)` | `704-2097855` | HTTP 206，2,097,152 B |

完整来源字段、响应 metadata、raw slice SHA256 见 `source/source_metadata.json`；解析后的 shard header 见 `source/shard_headers/`。原始切片为真实 checkpoint 权重，**不是同形合成权重**。

## CPU 参考与冻结预算

- 参考实现：`tools/rk1828_moe_reference.py`。独立 CPU 前向使用**显式按 K 顺序的 FP32 累加**（不依赖 BLAS 分块），`Z = SiLU(G) * U`，分别输出：
  - `reference/raw_bf16_weights/`：原始 BF16 权重精确提升到 FP32；
  - `reference/fp16_converted_weights/`：BF16->FP16（就近偶数舍入）后提升到 FP32。
- 冻结输入（FP16）：`inputs/zero_T1.npy`、`sample_T1.npy`、`sample_T8.npy`；误差预算校准/预留集为 `calibration_T32.npy`、`validation_T16.npy`。
- 每阶段输出 `G,U,Z,F` 均保存为 FP32 `.npy`；同时保存 BF16 与 FP16 权重路径的转换误差 `errors/conversion_error.json`。
- 冻结执行误差预算（逐元素 finite 且 `|err| <= atol + rtol*|ref|`，比较对象为 FP16 转换权重独立 FP32 参考）：

| stage | atol | rtol | 来源 |
|---|---:|---:|---|
| G | 5e-4 | 1e-3 | FP16 输入/权重，FP32 K-tile=128 累加，FP16 输出舍入 |
| U | 5e-4 | 1e-3 | 同上 |
| Z | 5e-3 | 2e-3 | G/U 的 FP16 舍入经 FP16 sigmoid/SiLU/multiply 传播 |
| F | 1e-2 | 2e-3 | Z 的 FP16 舍入经 512 项 down 投影传播与 FP16 输出舍入 |

  预算由离线模拟在 `calibration_T32` 上冻结并在预留 `validation_T16` 上保持不变复核通过；详见 `budget/frozen_budget.json` 及各样本 `max_abs_error / max_tolerance_ratio / exceeds_count / first_exceed_index`。这是阶段 B 上机前的离线数值合同，不声称任何硬件舍入行为已实测。

- 转换误差另计：BF16 与 FP16 尾数位与指数范围不同，只有极小值落入 FP16 subnormal 时发生舍入；具体最大误差、变更计数与 subnormal 计数见 `errors/conversion_error.json`。真实隐藏态（模型实际激活）未提取，标记为未可得；零输入、随机输入均已归档。

## 产物与交接

- 权重：`raw/`（原始 BF16 切片）、`weights/{Wg,Wu,Wd}.fp16.bin`（行向量 FP16）、`weights/packed/`（按 `tools/rk1828_weight_pack.py` 打包，打包再解包与转换后权重逐位一致）。
- 汇总量：`source/source_metadata.json`、`weights/weights_metadata.json`、`inputs/inputs_metadata.json`、`reference/reference_metadata.json`、`budget/frozen_budget.json`、`errors/conversion_error.json`、`memory_inventory.json`、`upstream/upstream_crosscheck.json`、`manifest.json`（所有文件 SHA256）。
- 内存清单：`memory_inventory.json` 给出每专家 6 MiB、每核 64 专家 384 MiB、四核 1.5 GiB、单专家阶段 B 固定缓冲预算与名义 1 GiB 窗口；**实际可分配量、最大连续块和程序/描述符/临时区需在阶段 B 实测，当前为 null，不冒充设备读数**。
- 上游 torch 同源核对：`upstream/upstream_crosscheck.json`（在 `.venv` 下用 torch `F.linear/gate_up.chunk(2,-1)/F.silu` 复算并与此处 NumPy 独立参考逐阶段比较）。
- 复跑测试命令（系统 `python3`，仅依赖 numpy）：

```bash
cd research/rk1828-program
python3 -m unittest tests.test_moe_reference
python3 -m unittest tests.test_claims_ledger
```

- 重新生成 / 校验冻结样本（离线）：

```bash
python3 tools/rk1828_moe_reference.py build --root results/2026-12-19-moe-ep-A
.venv/bin/python tools/rk1828_moe_reference.py torch-crosscheck --root results/2026-12-19-moe-ep-A
python3 tools/rk1828_moe_reference.py manifest --root results/2026-12-19-moe-ep-A
python3 tools/rk1828_moe_reference.py verify --root results/2026-12-19-moe-ep-A
```

## 可证明范围与待办

- 可证明：实际 checkpoint 定位与键名/形状/布局/融合顺序/门控激活核对；真实 expert 0 输出及中间量的独立 FP32 参考；转换误差；权重打包逐位一致与转置/gate-up 对调负例检出；离线误差预算冻结。
- 待办：阶段 B 上机前按实际硬件累加/激活实现复核预算适用性；首次上机按 L0–L6 绑定输入、打包权重、输出与误差报告；实际窗口可分配量、最大连续块及程序/描述符/临时区实测。
"""
    (root / "README.md").write_text(readme, encoding="utf-8")


def write_manifest(root: Path) -> dict:
    files = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = rel_to_root(p, root)
        if rel == "manifest.json":
            continue
        files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    code = {}
    for rel in (
        "tools/rk1828_moe_reference.py",
        "tools/rk1828_weight_pack.py",
        "tests/test_moe_reference.py",
        "docs/moe-ep-plan.md",
        "AGENTS.md",
        "EXECUTION-CONTRACT.md",
    ):
        p = WORKSPACE_ROOT / rel
        if p.exists():
            code[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    meta = json.loads((root / "source/source_metadata.json").read_text(encoding="utf-8"))
    manifest = {
        "schema": "rk1828-moe-ep-a-manifest-v1",
        "date": "2026-12-19",
        "stage": "A",
        "phase": "offline_reference_and_planning",
        "device_access": False,
        "runtime_or_firmware_modified": False,
        "real_checkpoint_weights": True,
        "synthetic_fallback_used": False,
        "model_revision": MODEL_REVISION,
        "transformers_revision": TRANSFORMERS_REVISION,
        "layer": LAYER,
        "expert": EXPERT,
        "dimensions": {"H": HIDDEN, "I": INTERMEDIATE, "E": NUM_EXPERTS, "K": TOP_K},
        "revisions": meta["model"],
        "environment": {
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "files": files,
        "code": code,
        "file_count": len(files),
        "total_file_bytes": sum(v["bytes"] for v in files.values()),
        "excludes": ["manifest.json"],
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def verify_manifest(root: Path) -> dict:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json missing in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = []
    mismatched = []
    unexpected = []
    listed = set(manifest["files"])
    actual = {
        rel_to_root(p, root)
        for p in root.rglob("*")
        if p.is_file() and rel_to_root(p, root) != "manifest.json"
    }
    for rel, expected in manifest["files"].items():
        p = root / rel
        if not p.exists():
            missing.append(rel)
            continue
        got_bytes = p.stat().st_size
        got_sha = sha256_file(p)
        if got_bytes != expected["bytes"] or got_sha != expected["sha256"]:
            mismatched.append({"path": rel, "expected": expected, "actual": {"bytes": got_bytes, "sha256": got_sha}})
    for rel in sorted(actual - listed):
        unexpected.append(rel)
    result = {
        "ok": not missing and not mismatched and not unexpected,
        "manifest": str(manifest_path),
        "listed_files": len(listed),
        "missing": missing,
        "mismatched": mismatched,
        "unlisted_files": unexpected,
    }
    return result


def build_all(root: Path) -> dict:
    root = root.resolve()
    meta, gate_up_bits, down_bits = load_archived_weights(root)
    if not meta.get("raw_weight_provenance", {}).get("real_checkpoint_weights"):
        raise ValueError("source metadata must mark real checkpoint weights")
    weights_meta = build_weights(root, gate_up_bits, down_bits)
    build_inputs(root)
    ref_meta = build_references(root, gate_up_bits, down_bits)
    conv = build_conversion_error_report(root, weights_meta, ref_meta)
    budget = build_budget_report(root, gate_up_bits, down_bits)
    inventory = build_memory_inventory(root)
    # Sanity: zero input must give exactly zero output in both weight references.
    zero_f = np.load(root / "reference/fp16_converted_weights/zero_T1_F.npy")
    if not np.all(zero_f == 0):
        raise AssertionError("zero input reference F is not exactly zero")
    write_readme(root)
    manifest = write_manifest(root)
    print(json.dumps({
        "build": "ok",
        "root": str(root),
        "conversion_max_abs": conv["summary"]["max_abs_error_any_stage_or_weight"],
        "budget_stage_margins": {s: budget["stages"][s]["calibration_margin"] for s in ("G", "U", "Z", "F")},
        "validation_margins": {s: budget["stages"][s]["validation_margin"] for s in ("G", "U", "Z", "F")},
        "manifest_files": manifest["file_count"],
        "manifest_total_bytes": manifest["total_file_bytes"],
        "memory_expert_bytes": inventory["single_expert_total_fp16_bytes"],
    }, indent=2))
    return manifest


def torch_crosscheck(root: Path) -> dict:
    """Optional upstream-equation cross-check using torch (run with .venv/bin/python)."""
    import torch
    import torch.nn.functional as F

    root = root.resolve()
    meta, gate_up_bits, down_bits = load_archived_weights(root)
    gate_up_f32 = torch.from_numpy(bf16_bits_to_fp32(gate_up_bits).copy())
    down_f32 = torch.from_numpy(bf16_bits_to_fp32(down_bits).copy())
    gate_up_fp16 = torch.from_numpy(convert_bf16_bits_to_fp16(gate_up_bits).astype(np.float32).copy())
    down_fp16 = torch.from_numpy(convert_bf16_bits_to_fp16(down_bits).astype(np.float32).copy())

    def upstream_formula(x_tensor, gate_up_tensor, down_tensor):
        # Mirrors Qwen4MoeTextExperts.forward for expert 0 with F.linear.
        gate, up = F.linear(x_tensor, gate_up_tensor).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        return F.linear(hidden, down_tensor)

    result = {
        "schema": "rk1828-moe-ep-a-upstream-crosscheck-v1",
        "upstream_repo": TRANSFORMERS_REPO,
        "upstream_revision": TRANSFORMERS_REVISION,
        "upstream_class": "Qwen4MoeTextExperts",
        "upstream_source_location": "source/modeling_qwen4_moe.py:659-697",
        "upstream_formula_used": "gate, up = F.linear(x, gate_up_proj[0]).chunk(2, dim=-1); y = F.linear(F.silu(gate) * up, down_proj[0])",
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "python": sys.version.split()[0],
        "note": "Transformers package is not installed in system python or .venv; this check executes the pinned upstream formula directly with torch F.linear/chunk/silu on the same real checkpoint slices and compares against the independent NumPy sequential-FP32 reference.",
        "max_abs_diff_threshold_fp32": 1.0e-4,
        "samples": {},
        "pass": True,
    }
    for sample in DEV_SAMPLES:
        x_np = load_frozen_input(root, sample).astype(np.float32)
        xt = torch.from_numpy(x_np.copy())
        sample_out = {}
        for ref_kind, gu, dn in (
            ("raw_bf16_weights", gate_up_f32, down_f32),
            ("fp16_converted_weights", gate_up_fp16, down_fp16),
        ):
            with torch.no_grad():
                torch_y = upstream_formula(xt, gu, dn).numpy()
                # Recompute intermediate stages via upstream form using torch.
                gate_t, up_t = F.linear(xt, gu).chunk(2, dim=-1)
                z_t = F.silu(gate_t) * up_t
            stored = {
                "G": gate_t.numpy(),
                "U": up_t.numpy(),
                "Z": z_t.numpy(),
                "F": torch_y,
            }
            stage_res = {}
            for stage in ("G", "U", "Z", "F"):
                ref = np.load(root / f"reference/{ref_kind}/{sample}_{stage}.npy")
                diff = np.abs(stored[stage].astype(np.float64) - ref.astype(np.float64))
                max_abs = float(diff.max())
                stage_res[stage] = {
                    "max_abs_diff_torch_vs_numpy_reference": max_abs,
                    "max_reference_abs": float(np.abs(ref).max()),
                    "pass_fp32_semantic_check": bool(max_abs <= result["max_abs_diff_threshold_fp32"]),
                }
                if max_abs > result["max_abs_diff_threshold_fp32"]:
                    result["pass"] = False
            sample_out[ref_kind] = stage_res
        result["samples"][sample] = sample_out
    write_json(root / "upstream/upstream_crosscheck.json", result)
    print(json.dumps(result, indent=2))
    if not result["pass"]:
        raise SystemExit(1)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "torch-crosscheck", "manifest", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args(argv)
    root = args.root.resolve()
    if args.cmd == "build":
        build_all(root)
        return 0
    if args.cmd == "torch-crosscheck":
        torch_crosscheck(root)
        return 0
    if args.cmd == "manifest":
        m = write_manifest(root)
        print(json.dumps({"manifest": str(root / "manifest.json"), "files": m["file_count"], "bytes": m["total_file_bytes"]}, indent=2))
        return 0
    if args.cmd == "verify":
        r = verify_manifest(root)
        print(json.dumps(r, indent=2))
        return 0 if r["ok"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
