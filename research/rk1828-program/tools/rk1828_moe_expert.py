#!/usr/bin/env python3
"""Stage B of the RK1828 MoE EP plan: one real routed expert on Core 0.

Implements the single-core, single-expert FP16 FFN for a fixed M=8 padded row block:

    G = X @ Wg   (K=2048, N=512)
    U = X @ Wu   (K=2048, N=512)
    Z = SiLU(G) * U
    F = Z @ Wd   (K=512, N=2048)

The device path uses only RAW2 (RawNpuDevice + self-generated L1/RV32+V descriptors);
no vendor container is submitted to the device.  The descriptor words are composed from
the measured geometry rules and cross-checked offline against vendor-toolkit reference
compilations of the exact target shapes (see tests/test_moe_expert.py).  The fused
MatMul+SiLU descriptor uses the rknn3-toolkit 1.1.0 table (the same table already
validated on device in the frozen Layer-0 plan); the table stream is stored in
rk1828_moe_silu_lut_110.json and is geometry-independent within that toolkit.

Offline helper commands:
  descriptor-check   compare composed descriptors against the baked reference words
  compile-plan       compile a plan with placeholder addresses (no device access)

Live command (must run under tools/rk1828_device_lock.py, typically in root chroot):
  run-case --case ID --plan G|U|activation|product|down|full ...
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_desc_rules as DR  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

WORKSPACE = HERE.parent
DEFAULT_A_ROOT = WORKSPACE / "results/2026-12-19-moe-ep-A"
DEFAULT_B_ROOT = WORKSPACE / "results/2026-12-19-moe-ep-B"
DEFAULT_DEVICE = "/dev/pcie-rkep-0000:02:00.0"
DEVICE_LOCK = "/tmp/rk1828-device.lock"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64

M_PAD = 8
HIDDEN = 2048
INTERMEDIATE = 512
LUT_FILE = HERE / "rk1828_moe_silu_lut_110.json"
LUT_EVENTS_SHA256 = "569e843f9df2604587fd1930e9d22fd880c133d8ab0e0f0c38d2c1b74939b94f"

# Raw2 local window constants (ABI section 3.1)
CORE0_LOCAL_LIMIT = 1 << 30  # 1 GiB nominal local window
ADDR_CNA = 0xFFF01020
ADDR_CORE = 0xFFF03020
ADDR_DPU = 0xFFF04010
ADDR_FLAG = 0xFFF04090
ADDR_RDMA = 0xFFF05020
ADDR_KICK = 0xFFF00808
POLL_ADDR = 0x7D0
KICK_LOAD = 24
KICK_GEMM = 13
KICK_FUSED = 29


# ---------------------------------------------------------------------------
# Descriptor composition (geometry rules + frozen toolkit-1.1.0 SiLU constants)
# ---------------------------------------------------------------------------
def dup16(value: int) -> int:
    v = int(value) & 0xFFFF
    return (v << 16) | v


def gemm_cna(M: int, N: int, K: int) -> list[int]:
    if M <= 0 or N <= 0 or K <= 0 or N % 16 or K % 16:
        raise ValueError(f"unsupported GEMM geometry M={M} N={N} K={K}")
    n_bucket = -(-(M * K) // 16384)
    w = [0] * 32
    w[0] = 0x2222
    w[1] = 0x01010201
    w[2] = 0xFFFF
    w[3] = N - 1
    w[4] = ((M - 1) << 16) & 0xFFFFFFFF
    w[5] = (((M - 1) << 16) | ((K - 1) & 0xFFFF)) & 0xFFFFFFFF
    w[6] = M - 1
    w[8] = 0x18000000 | (512 * n_bucket)
    w[9] = ((0x0101 * n_bucket) & 0xFFFF) << 16
    w[12] = 0x10000000
    pad4 = ((M + 3) // 4) * 4
    w[15] = 16 * pad4
    w[16] = 4 * pad4
    w[27] = 0x70000
    return w


def gemm_core(M: int, N: int, K: int) -> list[int]:
    # Reference target compilations (and frozen Layer 0) carry N-1 in CORE w2.
    return [0x10200200, M - 1, N - 1, 0]


def gemm_dpu(M: int, N: int, K: int, *, fused_mul: bool = False) -> list[int]:
    w = [0] * 32
    w[0] = 0x40802290
    w[1] = 0xF8000000
    w[2] = 0xFBFFFBFF
    w[4] = M - 1
    w[5] = dup16(N - 1)
    w[6] = M - 1
    w[10] = M
    w[12] = 1
    w[16] = 0x90001F
    w[17] = 0x1F
    if fused_mul:
        w[20] = 0x325A
        w[21] = 0x801
    else:
        w[20] = 0x301F
        w[21] = 0x1
    w[22] = 1
    w[24] = 0x80000000
    w[25] = 0x7FFFFFFF
    w[26] = 0x80000000
    w[27] = 0x7FFFFFFF
    w[28] = 0xF0500
    w[29] = 0xFFFFFFFF
    return w


def gemm_rdma_mul(M: int, N: int) -> list[int]:
    w = [0] * 28
    w[0] = 0x22000E
    w[1] = 0x800
    w[2] = 0x40000008
    w[3] = 0x800
    w[4] = M - 1
    w[5] = M - 1
    w[6] = dup16(N - 1)
    w[11] = M
    return w


def gemm_silu_dpu(M: int, N: int, K: int) -> list[int]:
    """Fused MatMul+SiLU descriptor (toolkit 1.1.0 constants)."""
    w = [0] * 32
    w[0] = 0x408022D0
    w[1] = 0xF8000000
    w[2] = 0xFBFFFBFF
    w[4] = M - 1
    w[5] = dup16(N - 1)
    w[6] = M - 1
    w[10] = M
    w[12] = 0x5C86
    w[13] = 0x1
    w[14] = 0xF00C
    w[16] = 0x90001F
    w[17] = 0x218
    w[20] = 0x201E
    w[21] = 1
    w[22] = 1
    w[24] = 0x80000000
    w[25] = 0x7FFFFFFF
    w[26] = 0x80000000
    w[27] = 0x7FFFFFFF
    w[28] = 0xF0500
    w[29] = 0xFFFFFFFF
    return w


def gemm_silu_rdma(M: int, N: int) -> list[int]:
    w = [0] * 28
    w[0] = 0x22000E
    w[1] = 0x800
    w[2] = 0x1
    w[3] = 0x3
    w[4] = M - 1
    w[5] = 0
    w[6] = N - 1
    w[24] = 0x80000000
    w[25] = 0x6984
    return w


def load_dpu(M: int, K: int) -> list[int]:
    if M <= 0 or K < 32 or K % 16:
        raise ValueError(f"unsupported direct-load geometry M={M} K={K}")
    w = [0] * 32
    w[0] = 0x40804411
    w[1] = 0xF8000000
    w[4] = ((M - 1) << 16) & 0xFFFFFFFF
    w[5] = dup16(K // 2 - 1)
    w[6] = M - 1
    w[10] = M
    w[12] = 1
    w[16] = 0x90001F
    w[17] = 0x1F
    w[20] = 0x301F
    w[21] = 1
    w[22] = 1
    w[24] = 0x80000000
    w[25] = 0x7FFFFFFF
    w[26] = 0x80000000
    w[27] = 0x7FFFFFFF
    w[28] = 0xF0500
    return w


def load_rdma(M: int, K: int) -> list[int]:
    return DR.generate(load_dpu(M, K), [0x440005, 0x800, 0x1, 0x800])


def silu_lut_events() -> list[dict]:
    obj = json.loads(LUT_FILE.read_text(encoding="utf-8"))
    if obj.get("schema") != "rk1828-moe-silu-lut-v1" or obj.get("event_count") != len(obj.get("events", [])):
        raise ValueError("unexpected SiLU LUT constants schema")
    events = copy.deepcopy(obj["events"])
    digest = hashlib.sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest()
    if digest != LUT_EVENTS_SHA256:
        raise ValueError(f"SiLU LUT constants digest changed: {digest}")
    return events


def unpack_compact16(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    """Inverse of the CNA compact16 panel layout: (col//16, row, col%16)."""
    if cols % 16:
        raise ValueError(f"cols must be a multiple of 16, got {cols}")
    want = rows * cols * 2
    if len(raw_bytes) < want:
        raise ValueError(f"short compact16 buffer: {len(raw_bytes)} < {want}")
    arr = np.frombuffer(raw_bytes[:want], dtype="<f2")
    return arr.reshape(cols // 16, rows, 16).transpose(1, 0, 2).reshape(rows, cols).copy()


def pack_compact16(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype="<f2")
    rows, cols = a.shape
    if cols % 16:
        raise ValueError(f"cols must be a multiple of 16, got {cols}")
    out = a.reshape(rows, cols // 16, 16).transpose(1, 0, 2).reshape(-1)
    return out.tobytes()


# ---------------------------------------------------------------------------
# Plan / event construction
# ---------------------------------------------------------------------------
class PlanBuilder:
    def __init__(self) -> None:
        self.events: list[dict] = []

    @staticmethod
    def _v(addr: int, words: list[int]) -> dict:
        return {"kind": "v", "addr": addr, "words": [int(x) & 0xFFFFFFFF for x in words]}

    @staticmethod
    def _w(addr: int, value: int) -> dict:
        return {"kind": "w", "addr": addr, "value": int(value) & 0xFFFFFFFF}

    def poll(self) -> None:
        self.events.append({"kind": "poll", "addr": POLL_ADDR})

    def kick(self, mask: int) -> None:
        self.events.append(self._w(ADDR_KICK, mask))

    def load(self, src_local: int, dst_local: int, M: int, K: int) -> None:
        self.events.extend([
            self._v(ADDR_DPU, load_dpu(M, K)),
            self._v(ADDR_FLAG, [0, 0, 0, 0]),
            self._v(ADDR_RDMA, load_rdma(M, K)),
            self._w(0xFFF04030, dst_local),
            self._w(0xFFF05054, src_local),
            {"kind": "poll", "addr": POLL_ADDR},
            self._w(ADDR_KICK, KICK_LOAD),
            {"kind": "poll", "addr": POLL_ADDR},
        ])

    def gemm_plain(self, inp_local: int, weight_local: int, out_local: int,
                   M: int, N: int, K: int) -> None:
        self.events.extend([
            self._v(ADDR_CNA, gemm_cna(M, N, K)),
            self._v(ADDR_CORE, gemm_core(M, N, K)),
            self._v(ADDR_DPU, gemm_dpu(M, N, K, fused_mul=False)),
            self._v(ADDR_FLAG, [0, 0, 0, 0]),
            self._w(0xFFF0106C, inp_local),
            self._w(0xFFF01070, weight_local),
            self._w(0xFFF04030, out_local),
            {"kind": "poll", "addr": POLL_ADDR},
            self._w(ADDR_KICK, KICK_GEMM),
            {"kind": "poll", "addr": POLL_ADDR},
        ])

    def gemm_silu(self, inp_local: int, weight_local: int, out_local: int,
                  M: int, N: int, K: int) -> None:
        self.events.extend(silu_lut_events())
        self.events.extend([
            self._v(ADDR_CNA, gemm_cna(M, N, K)),
            self._v(ADDR_CORE, gemm_core(M, N, K)),
            self._v(ADDR_DPU, gemm_silu_dpu(M, N, K)),
            self._v(ADDR_FLAG, [0, 0, 0, 0]),
            self._v(ADDR_RDMA, gemm_silu_rdma(M, N)),
            self._w(0xFFF0106C, inp_local),
            self._w(0xFFF01070, weight_local),
            self._w(0xFFF04030, out_local),
            {"kind": "poll", "addr": POLL_ADDR},
            self._w(ADDR_KICK, KICK_FUSED),
            {"kind": "poll", "addr": POLL_ADDR},
        ])

    def gemm_mul(self, inp_local: int, weight_local: int, aux_local: int, out_local: int,
                 M: int, N: int, K: int) -> None:
        self.events.extend([
            self._v(ADDR_CNA, gemm_cna(M, N, K)),
            self._v(ADDR_CORE, gemm_core(M, N, K)),
            self._v(ADDR_DPU, gemm_dpu(M, N, K, fused_mul=True)),
            self._v(ADDR_FLAG, [0, 0, 0, 0]),
            self._v(ADDR_RDMA, gemm_rdma_mul(M, N)),
            self._w(0xFFF0106C, inp_local),
            self._w(0xFFF01070, weight_local),
            self._w(0xFFF04030, out_local),
            self._w(0xFFF05050, aux_local),
            {"kind": "poll", "addr": POLL_ADDR},
            self._w(ADDR_KICK, KICK_FUSED),
            {"kind": "poll", "addr": POLL_ADDR},
        ])


def plan_buffers_and_events(plan_kind: str, base: dict[str, int], *, M: int = M_PAD) -> tuple[list[dict], dict[str, int]]:
    """Build events for a plan kind using local addresses in `base`.

    Returns (events, required_operands) where required_operands maps operand role names
    to the names expected in `base` and output buffer names.
    """
    for key in _required_local_names(plan_kind):
        if key not in base:
            raise KeyError(f"missing local address for {key}")
    pb = PlanBuilder()
    if plan_kind == "G":
        pb.load(base["x_row"], base["xnative"], M, HIDDEN)
        pb.gemm_plain(base["xnative"], base["Wg"], base["G"], M, INTERMEDIATE, HIDDEN)
        outputs = {"G": (M, INTERMEDIATE)}
    elif plan_kind == "U":
        pb.load(base["x_row"], base["xnative"], M, HIDDEN)
        pb.gemm_plain(base["xnative"], base["Wu"], base["U"], M, INTERMEDIATE, HIDDEN)
        outputs = {"U": (M, INTERMEDIATE)}
    elif plan_kind == "activation":
        pb.load(base["x_row"], base["xnative"], M, HIDDEN)
        pb.gemm_silu(base["xnative"], base["Wg"], base["S"], M, INTERMEDIATE, HIDDEN)
        outputs = {"S": (M, INTERMEDIATE)}
    elif plan_kind == "product":
        pb.load(base["x_row"], base["xnative"], M, HIDDEN)
        pb.gemm_silu(base["xnative"], base["Wg"], base["S"], M, INTERMEDIATE, HIDDEN)
        pb.gemm_mul(base["xnative"], base["Wu"], base["S"], base["Z"], M, INTERMEDIATE, HIDDEN)
        outputs = {"S": (M, INTERMEDIATE), "Z": (M, INTERMEDIATE)}
    elif plan_kind == "down":
        pb.load(base["z_row"], base["znative"], M, INTERMEDIATE)
        pb.gemm_plain(base["znative"], base["Wd"], base["F"], M, HIDDEN, INTERMEDIATE)
        outputs = {"F": (M, HIDDEN)}
    elif plan_kind == "full":
        pb.load(base["x_row"], base["xnative"], M, HIDDEN)
        pb.gemm_silu(base["xnative"], base["Wg"], base["S"], M, INTERMEDIATE, HIDDEN)
        pb.gemm_mul(base["xnative"], base["Wu"], base["S"], base["Z"], M, INTERMEDIATE, HIDDEN)
        pb.gemm_plain(base["Z"], base["Wd"], base["F"], M, HIDDEN, INTERMEDIATE)
        outputs = {"S": (M, INTERMEDIATE), "Z": (M, INTERMEDIATE), "F": (M, HIDDEN)}
    else:
        raise ValueError(f"unknown plan kind {plan_kind!r}")
    return pb.events, outputs


def _required_local_names(plan_kind: str) -> list[str]:
    return {
        "G": ["x_row", "xnative", "Wg", "G"],
        "U": ["x_row", "xnative", "Wu", "U"],
        "activation": ["x_row", "xnative", "Wg", "S"],
        "product": ["x_row", "xnative", "Wg", "Wu", "S", "Z"],
        "down": ["z_row", "znative", "Wd", "F"],
        "full": ["x_row", "xnative", "Wg", "Wu", "S", "Z", "Wd", "F"],
    }[plan_kind]


def required_buffer_sizes(plan_kind: str, *, M: int = M_PAD) -> "OrderedDict[str, int]":
    x = M * HIDDEN * 2
    inter = M * INTERMEDIATE * 2
    w = HIDDEN * INTERMEDIATE * 2
    sizes: "OrderedDict[str, int]" = OrderedDict()
    if plan_kind == "down":
        sizes["z_row"] = inter
        sizes["znative"] = inter
    else:
        sizes["x_row"] = x
        sizes["xnative"] = x
    if plan_kind in ("G", "activation", "product", "full"):
        sizes["Wg"] = w
    if plan_kind in ("U", "product", "full"):
        sizes["Wu"] = w
    if plan_kind in ("down", "full"):
        sizes["Wd"] = w
    if plan_kind == "G":
        sizes["G"] = inter
    elif plan_kind == "U":
        sizes["U"] = inter
    elif plan_kind == "activation":
        sizes["S"] = inter
    elif plan_kind == "product":
        sizes["S"] = inter
        sizes["Z"] = inter
    elif plan_kind == "down":
        sizes["F"] = x
    elif plan_kind == "full":
        sizes["S"] = inter
        sizes["Z"] = inter
        sizes["F"] = x
    return sizes


def compile_plan(events: list[dict], *, poll_limit: int = 25_000_000) -> bytes:
    return RD.compile_events_to_l1(
        events,
        prepend_init_prefix=True,
        append_final_poll=False,
        poll_limit=poll_limit,
        avoid_branch_512b_end=True,
    )


# ---------------------------------------------------------------------------
# Offline helpers / self checks
# ---------------------------------------------------------------------------
def _json_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _probe_largest_single_alloc(raw: RD.RawNpuDevice, free_bytes: int) -> dict:
    """Binary-search the largest single 256-aligned allocation accepted by bank 0.

    Failed allocations return status -12 without tainting the RPC session; every
    successful probe allocation is freed immediately and the heap used count is
    verified unchanged afterwards.
    """
    out = {
        "method": "binary search on 256-byte-aligned single allocation, allocate+free each probe",
        "requested_range": [0, int(free_bytes)],
        "probes": 0,
        "max_single_alloc_bytes": 0,
        "errors": [],
    }
    ping_before = raw.ping()
    used_before = ping_before["dram_banks"][0]["used_bytes"]
    lo, hi = 0, (int(free_bytes) // 256) * 256
    best = 0
    while hi - lo > 256:
        mid = ((lo + hi) // 2 // 256) * 256
        if mid <= 0:
            break
        out["probes"] += 1
        try:
            buf = raw.alloc_dram(mid, bank_id=0, align=256, zero=False, track=False)
        except Exception as exc:
            out["errors"].append({"size": mid, "error": str(exc)})
            hi = mid - 256
            continue
        best = mid
        try:
            raw.free(buf.ep_paddr)
        except Exception as exc:
            out["errors"].append({"size": mid, "free_error": str(exc)})
            raise
        lo = mid + 256
    # Also probe exact hi boundary if it is a multiple of 256.
    if hi >= lo and hi > best and hi % 256 == 0:
        out["probes"] += 1
        try:
            buf = raw.alloc_dram(hi, bank_id=0, align=256, zero=False, track=False)
            raw.free(buf.ep_paddr)
            best = hi
        except Exception as exc:
            out["errors"].append({"size": hi, "error": str(exc)})
    ping_after = raw.ping()
    out["max_single_alloc_bytes"] = best
    out["ping_used_before"] = used_before
    out["ping_used_after"] = ping_after["dram_banks"][0]["used_bytes"]
    out["heap_unchanged_after_probe"] = (
        out["ping_used_after"] == used_before
    )
    if not out["heap_unchanged_after_probe"]:
        out["errors"].append("heap used bytes changed after probe allocations were freed")
    return out


def _required_reference_stages(plan_kind: str) -> list[str]:
    """Reference arrays to load for each plan kind."""
    return {
        "G": ["G"],
        "U": ["U"],
        "activation": ["G"],
        "product": ["G", "Z"],
        "down": ["F", "Z"],
        "full": ["G", "Z", "F"],
    }[plan_kind]


def _needs_activation_reference(plan_kind: str) -> bool:
    """Whether the plan reads an activation reference derived from the G reference."""
    return plan_kind in ("activation", "product", "full")


def _descriptor_completion_ok(header: dict) -> bool:
    """Whether the L1DS micro-executor reached normal completion (status=4 all ops)."""
    return bool(
        isinstance(header, dict)
        and header.get("magic_hex") == "0x4c314453"
        and header.get("status") == 4
        and header.get("completed_ops") == header.get("op_count")
    )


def _load_weights_packed(weights_dir: Path, names: list[str]) -> tuple[dict[str, bytes], dict[str, dict]]:
    packed_dir = weights_dir / "packed"
    blobs = {}
    meta = {}
    for name in names:
        path = packed_dir / f"{name}.packed.bin"
        if not path.exists():
            raise FileNotFoundError(f"missing packed weight {path}")
        data = path.read_bytes()
        expected = (HIDDEN * INTERMEDIATE * 2) if name in ("Wg", "Wu", "Wd") else None
        if expected is not None and len(data) != expected:
            raise ValueError(f"{name} packed size {len(data)} != {expected}")
        blobs[name] = data
        meta[name] = {
            "path": str(path),
            "bytes": len(data),
            "sha256": _sha256_bytes(data),
        }
    return blobs, meta


def _prepare_input(plan_kind: str, args) -> tuple[np.ndarray, int, dict]:
    """Return padded row-major input array [8,K] (float16), valid_rows, provenance."""
    if plan_kind == "down":
        ref_dir = Path(args.ref_dir)
        z_ref_path = ref_dir / f"{args.ref_prefix}_Z.npy"
        z_ref = np.load(z_ref_path)
        if z_ref.ndim != 2 or z_ref.shape[1] != INTERMEDIATE or not (1 <= z_ref.shape[0] <= M_PAD):
            raise ValueError(f"unexpected Z reference shape {z_ref.shape} for down input")
        valid_rows = int(z_ref.shape[0])
        row = np.ascontiguousarray(z_ref.astype(np.float16))
        prov = {
            "source": "reference Z cast to FP16 for isolated down-projection stage",
            "reference_path": str(z_ref_path),
            "reference_sha256": _sha256_file(z_ref_path),
            "finite": bool(np.isfinite(row.astype(np.float32)).all()),
        }
    else:
        input_path = Path(args.input_npy)
        arr = np.load(input_path)
        if arr.dtype != np.float16 or arr.ndim != 2 or arr.shape[1] != HIDDEN or not (1 <= arr.shape[0] <= M_PAD):
            raise ValueError(f"unexpected input {input_path}: shape={arr.shape} dtype={arr.dtype}")
        valid_rows = int(arr.shape[0])
        row = np.ascontiguousarray(arr)
        prov = {
            "source": str(input_path),
            "sha256": _sha256_file(input_path),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
    padded = np.zeros((M_PAD, row.shape[1]), dtype=np.float16)
    padded[:valid_rows] = row
    prov.update({
        "valid_rows": valid_rows,
        "actual_M": M_PAD,
        "valid_row_ratio": valid_rows / M_PAD,
        "padding_rows": M_PAD - valid_rows,
        "padded_input_sha256_raw_rowmajor": _sha256_bytes(padded.astype("<f2").tobytes()),
    })
    return padded, valid_rows, prov


def _compare_stage(actual_full: np.ndarray, reference: np.ndarray, valid_rows: int,
                   atol: float, rtol: float, stage_label: str, budget_stage: str) -> dict:
    actual_valid = np.asarray(actual_full[:valid_rows], dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    if ref.shape != actual_valid.shape:
        raise ValueError(f"{stage_label}: reference shape {ref.shape} != actual valid shape {actual_valid.shape}")
    rep = MR.compare_tensors(actual_valid, ref, atol, rtol)
    out = {
        "stage": stage_label,
        "budget_stage": budget_stage,
        "atol": float(atol),
        "rtol": float(rtol),
        "valid_rows": int(valid_rows),
        "actual_M": int(actual_full.shape[0]),
        "shape_compared": list(actual_valid.shape),
        "shape_full": list(actual_full.shape),
        "full_shape_finite": bool(np.isfinite(actual_full.astype(np.float64)).all()),
        "padding_rows": int(actual_full.shape[0] - valid_rows),
        "padding_finite": bool(np.isfinite(actual_full[valid_rows:].astype(np.float64)).all())
        if valid_rows < actual_full.shape[0] else True,
        "padding_max_abs": float(np.max(np.abs(actual_full[valid_rows:].astype(np.float64))))
        if valid_rows < actual_full.shape[0] else None,
        "padding_all_zero": bool(np.all(actual_full[valid_rows:] == 0))
        if valid_rows < actual_full.shape[0] else None,
        "report": rep,
        "ok": bool(rep["ok"] and np.isfinite(actual_full.astype(np.float64)).all()),
    }
    return out


# ---------------------------------------------------------------------------
# Live case runner
# ---------------------------------------------------------------------------
def run_case(args) -> int:
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a_root = Path(args.a_root).resolve()
    b_root = Path(args.b_root).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    weights_dir = Path(args.weights_dir).resolve()
    budget_path = Path(args.budget_json).resolve()
    result: dict = {
        "schema": "rk1828-moe-ep-b-case-v1",
        "case": args.case,
        "plan": args.plan,
        "device": args.device,
        "out_dir": str(out),
        "purpose": args.purpose,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device_access": True,
        "ok": False,
        "failure_class": None,
        "failure_detail": None,
    }
    lock_text = Path(DEVICE_LOCK).read_text(errors="replace").strip() if Path(DEVICE_LOCK).exists() else ""
    result["lock_text_while_held"] = lock_text
    if ("purpose=" + args.purpose) not in lock_text:
        result["failure_class"] = "device_lock"
        result["failure_detail"] = f"lock text does not contain expected purpose: {lock_text!r}"
        _json_write(out / "result.json", result)
        return 75
    if not Path(args.device).exists():
        result["failure_class"] = "device_missing"
        result["failure_detail"] = f"device node missing: {args.device}"
        _json_write(out / "result.json", result)
        return 5

    rc = 3
    health_before = None
    health_after = None
    raw = None
    allocated: list[dict] = []
    submitted = False
    job_completed = False

    def health_call():
        t0 = time.monotonic()
        rep = RVG.run_mobilenet_coexistence_oracle(dev_path=args.device, live=True)
        rep = dict(rep)
        rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        return rep

    try:
        health_before = health_call()
    except BaseException as exc:
        health_before = {
            "simulated": False,
            "exact_match": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    _json_write(out / "health_before.json", health_before)
    result["health_before"] = health_before
    if not health_before.get("exact_match") or health_before.get("fnv1a64_hex") != EXPECTED_ORACLE:
        result["failure_class"] = "health_before"
        result["failure_detail"] = "vendor MobileNet coexistence oracle did not match; stop without further device access"
        result["health_ok"] = False
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        result["exit_code"] = 4
        _json_write(out / "result.json", result)
        return 4

    try:
        # Load budgets/refs/inputs/weights before opening the device.
        budget = json.loads(budget_path.read_text(encoding="utf-8"))
        stage_budgets = budget["stages"]
        input_padded, valid_rows, input_prov = _prepare_input(args.plan, args)
        result["input"] = input_prov
        if args.valid_rows is not None and args.valid_rows != valid_rows:
            raise ValueError(f"requested valid_rows={args.valid_rows} but input has {valid_rows} rows")
        result["weights_dir"] = str(weights_dir)
        result["ref_dir"] = str(ref_dir)
        result["ref_prefix"] = args.ref_prefix
        result["budget_json"] = str(budget_path)
        result["budget_sha256"] = _sha256_file(budget_path)

        # Load references needed for this plan.
        ref_arrays: dict[str, np.ndarray] = {}
        ref_paths: dict[str, str] = {}
        needed = _required_reference_stages(args.plan)
        for st in needed:
            rp = ref_dir / f"{args.ref_prefix}_{st}.npy"
            if not rp.exists():
                raise FileNotFoundError(f"missing reference {rp}")
            ref_arrays[st] = np.load(rp).astype(np.float32)
            ref_paths[st] = str(rp)
        result["reference_files"] = {
            st: {"path": ref_paths[st], "sha256": _sha256_file(Path(ref_paths[st])),
                 "shape": list(ref_arrays[st].shape)}
            for st in ref_arrays
        }
        if _needs_activation_reference(args.plan):
            g_ref = ref_arrays["G"]
            act_ref = MR.silu_fp32(g_ref.astype(np.float32))
            np.save(out / "reference_activation_from_G.npy", act_ref)
            result["activation_reference"] = {
                "path": str(out / "reference_activation_from_G.npy"),
                "formula": "silu_fp32(G_reference_fp32_converted_weights)",
                "sha256": _sha256_file(out / "reference_activation_from_G.npy"),
            }
        weight_names = [n for n in ("Wg", "Wu", "Wd") if n in required_buffer_sizes(args.plan)]
        weight_blobs, weight_meta = _load_weights_packed(weights_dir, weight_names)
        result["weights"] = weight_meta

        # Build/perpare live device.
        raw = RD.RawNpuDevice(
            dev_path=args.device,
            diagnostic_dir=out,
            phase_prefix=f"moe_b_{args.case}",
        )
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["device_checks"] = {
            "service_magic_hex": ping0.get("service_magic_hex"),
            "patch_version_hex": ping0.get("patch_version_hex"),
            "active_core_count": ping0.get("active_core_count"),
            "err_event_hex": raw.read_err_event().hex(),
        }
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW service magic {ping0.get('service_magic_hex')}")
        if result["device_checks"]["err_event_hex"] != "00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        bank0_total = int(ping0["dram_banks"][0]["total_bytes"])
        bank0_used0 = int(ping0["dram_banks"][0]["used_bytes"])
        bank0_free0 = bank0_total - bank0_used0
        result["memory"] = {
            "nominal_local_window_bytes": CORE0_LOCAL_LIMIT,
            "bank0_total_bytes_from_ping": bank0_total,
            "bank0_used_bytes_baseline": bank0_used0,
            "bank0_free_bytes_baseline": bank0_free0,
            "double_buffer_used": False,
            "allocations": [],
            "peak_requested_bytes": 0,
            "peak_ping_used_bytes": bank0_used0,
        }

        if args.probe_memory:
            probe = _probe_largest_single_alloc(raw, bank0_free0)
            result["memory"]["probe"] = probe
            if not probe.get("heap_unchanged_after_probe"):
                raise RuntimeError("memory probe changed heap usage")
            if raw.ping()["dram_banks"][0]["used_bytes"] != bank0_used0:
                raise RuntimeError("ping mismatch after memory probe")

        # Allocate buffers with track=False: we free explicitly only after job completion.
        sizes = required_buffer_sizes(args.plan)
        base: dict[str, int] = {}
        intervals: list[tuple[str, int, int]] = []
        total_requested = 0
        for name, size in sizes.items():
            alloc_size = ((int(size) + 255) // 256) * 256
            buf = raw.alloc_dram(alloc_size, bank_id=0, align=256, zero=(name in ("G", "U", "S", "Z", "F")), track=False)
            if buf.bank_id != 0:
                raise RuntimeError(f"allocation {name} landed in bank {buf.bank_id}")
            if buf.local_addr != (buf.ep_paddr & 0x3FFFFFFF):
                raise RuntimeError(f"allocation {name} local address mismatch")
            if buf.local_addr < 0 or buf.local_addr + alloc_size > CORE0_LOCAL_LIMIT:
                raise RuntimeError(f"allocation {name} leaves core-0 local window")
            for other, lo, hi in intervals:
                if not (buf.local_addr + alloc_size <= lo or hi <= buf.local_addr):
                    raise RuntimeError(f"allocation overlap: {name} with {other}")
            intervals.append((name, buf.local_addr, buf.local_addr + alloc_size))
            base[name] = buf.local_addr
            total_requested += alloc_size
            allocated.append({
                "name": name, "requested_bytes": int(size), "aligned_bytes": alloc_size,
                "ep_paddr": hex(buf.ep_paddr), "local_addr": hex(buf.local_addr),
                "local_end": hex(buf.local_addr + alloc_size),
                "pool_free_after": int(buf.pool_free_after), "raw_buffer": buf,
            })
        result["memory"]["allocations"] = [
            {k: v for k, v in item.items() if k != "raw_buffer"} for item in allocated
        ]
        result["memory"]["peak_requested_bytes"] = total_requested
        ping_alloc = raw.ping()
        result["memory"]["peak_ping_used_bytes"] = int(ping_alloc["dram_banks"][0]["used_bytes"])
        result["memory"]["peak_ping_free_bytes"] = int(ping_alloc["dram_banks"][0]["total_bytes"]) - int(ping_alloc["dram_banks"][0]["used_bytes"])
        result["memory"]["ping_after_alloc"] = ping_alloc

        # Write weights and padded row-major input.
        for name, blob in weight_blobs.items():
            raw.dma_write(allocated_by_name(allocated, name)["raw_buffer"].ep_paddr, blob)
        input_flat = input_padded.astype("<f2").tobytes(order="C")
        inp_row_name = "z_row" if args.plan == "down" else "x_row"
        raw.dma_write(allocated_by_name(allocated, inp_row_name)["raw_buffer"].ep_paddr, input_flat)
        with open(out / "input_row_padded.bin", "wb") as fh:
            fh.write(input_flat)

        # Compose plan events, compile descriptor image, allocate descriptor buffer.
        events, outputs = plan_buffers_and_events(args.plan, base, M=M_PAD)
        l1_image = compile_plan(events, poll_limit=args.poll_limit)
        desc_size = ((len(l1_image) + 255) // 256) * 256
        desc_buf = raw.alloc_dram(desc_size, bank_id=0, align=256, zero=True, track=False)
        # Verify descriptor interval against data buffers
        for name, lo, hi in intervals:
            if not (desc_buf.local_addr + desc_size <= lo or hi <= desc_buf.local_addr):
                raise RuntimeError(f"descriptor allocation overlaps {name}")
        desc_item = {
            "name": "descriptor", "requested_bytes": len(l1_image), "aligned_bytes": desc_size,
            "ep_paddr": hex(desc_buf.ep_paddr), "local_addr": hex(desc_buf.local_addr),
            "local_end": hex(desc_buf.local_addr + desc_size),
            "pool_free_after": int(desc_buf.pool_free_after), "raw_buffer": desc_buf,
        }
        allocated.append(desc_item)
        base["descriptor"] = desc_buf.local_addr
        result["memory"]["allocations"] = [
            {k: v for k, v in item.items() if k != "raw_buffer"} for item in allocated
        ]
        result["memory"]["peak_requested_bytes"] = sum(item["aligned_bytes"] for item in allocated)
        ping_desc = raw.ping()
        result["memory"]["peak_ping_used_bytes"] = int(ping_desc["dram_banks"][0]["used_bytes"])
        result["memory"]["peak_ping_free_bytes"] = int(ping_desc["dram_banks"][0]["total_bytes"]) - int(ping_desc["dram_banks"][0]["used_bytes"])
        result["memory"]["ping_after_descriptor_alloc"] = ping_desc
        result["memory"]["total_allocated_requested_bytes"] = result["memory"]["peak_requested_bytes"]

        # Persist plan and descriptor artifacts before execution.
        _json_write(out / "plan_events.json", {
            "schema": "rk1828-moe-ep-b-plan-v1",
            "case": args.case, "plan": args.plan, "M": M_PAD, "valid_rows": valid_rows,
            "local_buffers": {k: hex(v) for k, v in base.items()},
            "events": events,
        })
        (out / "descriptor.bin").write_bytes(l1_image)
        result["descriptor"] = {
            "bytes": len(l1_image),
            "sha256": _sha256_bytes(l1_image),
            "allocated_bytes": desc_size,
            "local_addr": hex(desc_buf.local_addr),
            "event_count": len(events),
            "poll_limit": int(args.poll_limit),
        }
        result["buffer_addresses"] = {k: hex(v) for k, v in base.items()}
        result["output_plan"] = {k: list(v) for k, v in outputs.items()}

        # Upload descriptor and flush cache, then submit asynchronously.
        raw.dma_write(desc_buf.ep_paddr, l1_image)
        raw.backend.dcache_maint(desc_buf.ep_paddr, len(l1_image), 2)
        submitted = True
        jr_sub = raw.raw_submit_descriptors_multi([(0, desc_buf)], sync=False, timeout_ms=args.timeout_ms)
        RD.validate_job_result(jr_sub, expected_cores=[0], allow_running=True)
        result["job_submit"] = jr_sub.to_diagnostic_dict()
        jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=args.timeout_ms)
        RD.validate_job_result(jr_done, expected_cores=[0], expected_status=0)
        job_completed = True
        result["job_done"] = jr_done.to_diagnostic_dict()
        result["job_done"]["card_elapsed_us"] = jr_done.card_elapsed_us
        result["timeline"] = {
            "submit": {"submit_rdtime": jr_sub.submit_rdtime, "host_elapsed_ms": jr_sub.host_elapsed_ms},
            "done": {"done_rdtime": jr_done.done_rdtime, "submit_rdtime": jr_done.submit_rdtime,
                     "card_elapsed_us": jr_done.card_elapsed_us,
                     "host_elapsed_ms": jr_done.host_elapsed_ms},
        }

        # Check descriptor header status and error event.
        try:
            hdr = RD.parse_l1_descriptor_header(raw.inline_read(desc_buf, 0x60))
        except Exception as exc:
            hdr = {"error": f"{type(exc).__name__}: {exc}"}
        result["descriptor_header"] = hdr
        err_after = raw.read_err_event()
        result["device_checks"]["err_event_after_hex"] = err_after.hex()
        result["device_checks"]["err_event_after_zero"] = (err_after == b"\x00" * 32)

        # Read back outputs.
        actual_arrays: dict[str, np.ndarray] = {}
        for label, (rows, cols) in outputs.items():
            item = allocated_by_name(allocated, label)
            buf = item["raw_buffer"]
            want_bytes = rows * cols * 2
            raw_bytes = raw.dma_read(buf.ep_paddr, want_bytes)
            (out / f"raw_{label}.bin").write_bytes(raw_bytes)
            unpacked = unpack_compact16(raw_bytes, rows, cols)
            np.save(out / f"{label}_actual_fp16.npy", unpacked)
            actual_arrays[label] = unpacked
            result.setdefault("readback", {})[label] = {
                "raw_bytes": want_bytes,
                "raw_sha256": _sha256_bytes(raw_bytes),
                "shape": [rows, cols],
                "dtype": "float16",
                "finite": bool(np.isfinite(unpacked.astype(np.float32)).all()),
            }

        # Free allocations in reverse order only after confirmed completion and readback.
        for item in reversed(allocated):
            raw.free(item["raw_buffer"].ep_paddr)
        allocated.clear()
        ping_after_free = raw.ping()
        used_after_free = int(ping_after_free["dram_banks"][0]["used_bytes"])
        result["memory"]["ping_after_free"] = ping_after_free
        result["memory"]["used_bytes_after_free"] = used_after_free
        result["memory"]["leak_check_used_equal_baseline"] = (used_after_free == bank0_used0)
        result["memory"]["leak_bytes"] = used_after_free - bank0_used0
        result["raw_ping_after"] = ping_after_free

        # Compute metrics against the frozen budget / references.
        metrics: dict[str, dict] = {}
        if args.plan == "G":
            b = stage_budgets["G"]
            metrics["G"] = _compare_stage(actual_arrays["G"], ref_arrays["G"], valid_rows,
                                          b["atol"], b["rtol"], "G", "G")
        elif args.plan == "U":
            b = stage_budgets["U"]
            metrics["U"] = _compare_stage(actual_arrays["U"], ref_arrays["U"], valid_rows,
                                          b["atol"], b["rtol"], "U", "U")
        elif args.plan == "activation":
            b = stage_budgets["Z"]
            act_ref = np.load(out / "reference_activation_from_G.npy")
            metrics["activation"] = _compare_stage(actual_arrays["S"], act_ref[:valid_rows], valid_rows,
                                                   b["atol"], b["rtol"], "activation=SiLU(G)", "Z")
            metrics["activation"]["budget_note"] = "Z-stage frozen tolerance applied; no separate activation budget in stage A"
        elif args.plan == "product":
            bz = stage_budgets["Z"]
            act_ref = np.load(out / "reference_activation_from_G.npy")
            metrics["activation"] = _compare_stage(actual_arrays["S"], act_ref[:valid_rows], valid_rows,
                                                   bz["atol"], bz["rtol"], "activation=SiLU(G)", "Z")
            metrics["activation"]["budget_note"] = "Z-stage frozen tolerance applied; no separate activation budget in stage A"
            metrics["Z"] = _compare_stage(actual_arrays["Z"], ref_arrays["Z"], valid_rows,
                                          bz["atol"], bz["rtol"], "Z=SiLU(G)*U", "Z")
        elif args.plan == "down":
            bf = stage_budgets["F"]
            metrics["F"] = _compare_stage(actual_arrays["F"], ref_arrays["F"], valid_rows,
                                          bf["atol"], bf["rtol"], "F=Z*Wd", "F")
        elif args.plan == "full":
            bz = stage_budgets["Z"]
            bf = stage_budgets["F"]
            act_ref = np.load(out / "reference_activation_from_G.npy")
            metrics["activation"] = _compare_stage(actual_arrays["S"], act_ref[:valid_rows], valid_rows,
                                                   bz["atol"], bz["rtol"], "activation=SiLU(G)", "Z")
            metrics["activation"]["budget_note"] = "Z-stage frozen tolerance applied; no separate activation budget in stage A"
            metrics["Z"] = _compare_stage(actual_arrays["Z"], ref_arrays["Z"], valid_rows,
                                          bz["atol"], bz["rtol"], "Z=SiLU(G)*U", "Z")
            metrics["F"] = _compare_stage(actual_arrays["F"], ref_arrays["F"], valid_rows,
                                          bf["atol"], bf["rtol"], "F=Z*Wd", "F")
        result["metrics"] = metrics
        descriptor_completion_ok = _descriptor_completion_ok(result.get("descriptor_header"))
        result["descriptor_completion"] = {
            "ok": descriptor_completion_ok,
            "status": result.get("descriptor_header", {}).get("status"),
            "completed_ops": result.get("descriptor_header", {}).get("completed_ops"),
            "op_count": result.get("descriptor_header", {}).get("op_count"),
            "last_csr7d0_hex": result.get("descriptor_header", {}).get("last_csr7d0_hex"),
            "polls_done": result.get("descriptor_header", {}).get("polls_done"),
        }
        structural_ok = bool(
            descriptor_completion_ok
            and result["device_checks"].get("err_event_after_zero")
            and result["memory"].get("leak_check_used_equal_baseline")
            and job_completed
        )
        metrics_ok = all(m.get("ok") for m in metrics.values())
        result["structural_ok"] = structural_ok
        result["metrics_ok"] = metrics_ok
        if structural_ok and metrics_ok:
            result["ok"] = True
            rc = 0
        elif not structural_ok:
            result["failure_class"] = "structural_checks"
            result["failure_detail"] = (
                "descriptor completion/err_event/leak/job completion check failed: "
                f"descriptor_status={result.get('descriptor_header', {}).get('status')} "
                f"completed_ops={result.get('descriptor_header', {}).get('completed_ops')}/"
                f"{result.get('descriptor_header', {}).get('op_count')} "
                f"last_csr7d0={result.get('descriptor_header', {}).get('last_csr7d0_hex')}"
            )
            rc = 6
        else:
            result["failure_class"] = "numerical"
            failed = [k for k, v in metrics.items() if not v.get("ok")]
            result["failure_detail"] = f"metrics failed: {failed}"
            rc = 2
    except BaseException as exc:
        result["exception"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "diagnostic": exc.to_diagnostic_dict() if hasattr(exc, "to_diagnostic_dict") else None,
        }
        if submitted and not job_completed:
            result["failure_class"] = "device_timeout_or_transport"
            result["failure_detail"] = "job submitted but not confirmed completed; allocations left unreclaimed per discipline"
        else:
            result["failure_class"] = result["failure_class"] or "exception"
            result["failure_detail"] = f"{type(exc).__name__}: {exc}"
        rc = 3
        # If the job never completed, leave allocations unreclaimed (track=False anyway).
        if (job_completed or not submitted) and allocated and raw is not None:
            # Safe cleanup only when no task is in flight.
            for item in reversed(allocated):
                try:
                    raw.free(item["raw_buffer"].ep_paddr)
                except Exception:
                    pass
            allocated.clear()
    finally:
        if raw is not None:
            try:
                result["raw_ping_before_close"] = raw.ping()
            except Exception as exc:
                result["raw_ping_before_close_error"] = f"{type(exc).__name__}: {exc}"
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = {"type": type(exc).__name__, "message": str(exc)}
        try:
            health_after = health_call()
        except BaseException as exc:
            health_after = {
                "simulated": False,
                "exact_match": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        _json_write(out / "health_after.json", health_after)
        result["health_after"] = health_after
        if not health_after.get("exact_match") or health_after.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["health_ok"] = False
            result["failure_class"] = "health_after"
            result["failure_detail"] = "vendor MobileNet coexistence oracle failed after experiment"
            result["ok"] = False
            rc = 4
        else:
            result["health_ok"] = True
            # Degradation check: post-health wall time >= 2x pre-health baseline.
            if isinstance(health_before, dict) and isinstance(health_after, dict):
                pre_ms = health_before.get("wall_monotonic_ms") or health_before.get("elapsed_ms") or 0.0
                post_ms = health_after.get("wall_monotonic_ms") or health_after.get("elapsed_ms") or 0.0
                result["health_timing"] = {"pre_ms": pre_ms, "post_ms": post_ms,
                                           "ratio_post_over_pre": (post_ms / pre_ms) if pre_ms else None}
                if pre_ms and post_ms >= 2.0 * pre_ms:
                    result["health_ok"] = False
                    result["failure_class"] = "health_degradation"
                    result["failure_detail"] = f"post-health {post_ms}ms >= 2x pre-health {pre_ms}ms"
                    result["ok"] = False
                    rc = 4
        result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        result["exit_code"] = int(rc)
        _json_write(out / "result.json", result)
    return int(rc)


def allocated_by_name(allocated: list[dict], name: str) -> dict:
    for item in allocated:
        if item["name"] == name:
            return item
    raise KeyError(name)


# ---------------------------------------------------------------------------
# Offline reference checks
# ---------------------------------------------------------------------------
def reference_words() -> dict:
    """Expected descriptor words from offline vendor reference compilations.

    The target-shape words were captured from rknn3-toolkit 1.1.0/1.2.0 offline builds
    of MatMul / full-expert graphs; the 1.1.0 values are device-family proven by the
    frozen Layer-0 plan.
    """
    return {
        "load_M8_K2048_dpu": [0x40804411, 0xF8000000, 0, 0, 0x70000, 0x3FF03FF, 0x7, 0, 0, 0,
                              0x8, 0, 1, 0, 0, 0, 0x90001F, 0x1F, 0, 0, 0x301F, 1, 1, 0,
                              0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0xF0500, 0, 0, 0],
        "load_M8_K2048_rdma": [0x440005, 0x800, 1, 0x800, 0x70000, 0, 0x3FF, 0x7F, 0xFFFFFC80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "load_M8_K512_dpu": [0x40804411, 0xF8000000, 0, 0, 0x70000, 0xFF00FF, 0x7, 0, 0, 0, 0x8, 0, 1, 0, 0, 0, 0x90001F, 0x1F, 0, 0, 0x301F, 1, 1, 0, 0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0xF0500, 0, 0, 0],
        "load_M8_K512_rdma": [0x440005, 0x800, 1, 0x800, 0x70000, 0, 0xFF, 0x1F, 0xFFFFFF20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "cna_M8_N512_K2048": [0x2222, 0x01010201, 0xFFFF, 0x1FF, 0x70000, 0x707FF, 0x7, 0, 0x18000200, 0x01010000, 0, 0, 0x10000000, 0, 0, 0x80, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x70000, 0, 0, 0, 0],
        "cna_M8_N2048_K512": [0x2222, 0x01010201, 0xFFFF, 0x7FF, 0x70000, 0x701FF, 0x7, 0, 0x18000200, 0x01010000, 0, 0, 0x10000000, 0, 0, 0x80, 0x20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x70000, 0, 0, 0, 0],
        "core_M8_N512": [0x10200200, 7, 0x1FF, 0],
        "core_M8_N2048": [0x10200200, 7, 0x7FF, 0],
        "dpu_M8_N512_K2048_plain": [0x40802290, 0xF8000000, 0xFBFFFBFF, 0, 7, 0x1FF01FF, 7, 0, 0, 0, 8, 0, 1, 0, 0, 0, 0x90001F, 0x1F, 0, 0, 0x301F, 1, 1, 0, 0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0xF0500, 0xFFFFFFFF, 0, 0],
        "dpu_M8_N512_K2048_mul": [0x40802290, 0xF8000000, 0xFBFFFBFF, 0, 7, 0x1FF01FF, 7, 0, 0, 0, 8, 0, 1, 0, 0, 0, 0x90001F, 0x1F, 0, 0, 0x325A, 0x801, 1, 0, 0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0xF0500, 0xFFFFFFFF, 0, 0],
        "dpu_M8_N2048_K512_plain": [0x40802290, 0xF8000000, 0xFBFFFBFF, 0, 7, 0x7FF07FF, 7, 0, 0, 0, 8, 0, 1, 0, 0, 0, 0x90001F, 0x1F, 0, 0, 0x301F, 1, 1, 0, 0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0xF0500, 0xFFFFFFFF, 0, 0],
        "dpu_M8_N512_K2048_silu110": [0x408022D0, 0xF8000000, 0xFBFFFBFF, 0, 7, 0x1FF01FF, 7, 0, 0, 0, 8, 0, 0x5C86, 1, 0xF00C, 0, 0x90001F, 0x218, 0, 0, 0x201E, 1, 1, 0, 0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0xF0500, 0xFFFFFFFF, 0, 0],
        "rdma_M8_N512_silu110": [0x22000E, 0x800, 1, 3, 7, 0, 0x1FF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80000000, 0x6984, 0, 0],
        "rdma_M8_N512_K2048_mul": [0x22000E, 0x800, 0x40000008, 0x800, 7, 7, 0x1FF01FF, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    }


def descriptor_check() -> dict:
    expected = reference_words()
    got = {
        "load_M8_K2048_dpu": load_dpu(8, 2048),
        "load_M8_K2048_rdma": load_rdma(8, 2048),
        "load_M8_K512_dpu": load_dpu(8, 512),
        "load_M8_K512_rdma": load_rdma(8, 512),
        "cna_M8_N512_K2048": gemm_cna(8, 512, 2048),
        "cna_M8_N2048_K512": gemm_cna(8, 2048, 512),
        "core_M8_N512": gemm_core(8, 512, 2048),
        "core_M8_N2048": gemm_core(8, 2048, 512),
        "dpu_M8_N512_K2048_plain": gemm_dpu(8, 512, 2048),
        "dpu_M8_N512_K2048_mul": gemm_dpu(8, 512, 2048, fused_mul=True),
        "dpu_M8_N2048_K512_plain": gemm_dpu(8, 2048, 512),
        "dpu_M8_N512_K2048_silu110": gemm_silu_dpu(8, 512, 2048),
        "rdma_M8_N512_silu110": gemm_silu_rdma(8, 512),
        "rdma_M8_N512_K2048_mul": gemm_rdma_mul(8, 512),
    }
    diffs = {}
    for key in expected:
        if got[key] != expected[key]:
            diffs[key] = {"expected": expected[key], "got": got[key]}
    return {"ok": not diffs, "checked": len(expected), "diffs": diffs}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("descriptor-check", help="compare composed descriptors to baked references")
    p.add_argument("--json", default=None)

    p = sub.add_parser("compile-plan", help="compile a plan with placeholder addresses (offline)")
    p.add_argument("--plan", required=True, choices=["G", "U", "activation", "product", "down", "full"])
    p.add_argument("--out-dir", required=True)

    p = sub.add_parser("run-case", help="execute one case on device (under device lock)")
    p.add_argument("--case", required=True)
    p.add_argument("--plan", required=True, choices=["G", "U", "activation", "product", "down", "full"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", default=DEFAULT_DEVICE)
    p.add_argument("--purpose", required=True)
    p.add_argument("--input-npy", default=None)
    p.add_argument("--ref-prefix", required=True)
    p.add_argument("--ref-dir", required=True)
    p.add_argument("--weights-dir", required=True)
    p.add_argument("--a-root", default=str(DEFAULT_A_ROOT))
    p.add_argument("--b-root", default=str(DEFAULT_B_ROOT))
    p.add_argument("--budget-json", default=str(DEFAULT_A_ROOT / "budget/frozen_budget.json"))
    p.add_argument("--valid-rows", type=int, default=None)
    p.add_argument("--timeout-ms", type=int, default=2000)
    p.add_argument("--poll-limit", type=int, default=25_000_000)
    p.add_argument("--probe-memory", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "descriptor-check":
        r = descriptor_check()
        if args.json:
            _json_write(Path(args.json), r)
        print(json.dumps(r, indent=2))
        return 0 if r["ok"] else 1

    if args.cmd == "compile-plan":
        out = Path(args.out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        sizes = required_buffer_sizes(args.plan)
        base = {}
        off = 0x10000000  # arbitrary placeholder local addresses for offline size/compile test
        for name, size in sizes.items():
            aligned = ((size + 255) // 256) * 256
            base[name] = off
            off += aligned
        events, outputs = plan_buffers_and_events(args.plan, base, M=M_PAD)
        image = compile_plan(events)
        _json_write(out / "plan_events.json", {"plan": args.plan, "events": events, "placeholder": base})
        (out / "descriptor.bin").write_bytes(image)
        hdr = RD.parse_l1_descriptor_header(image[:0x60])
        rec = {
            "plan": args.plan, "events": len(events), "descriptor_bytes": len(image),
            "descriptor_sha256": _sha256_bytes(image), "header_initial": hdr,
            "placeholder_local": {k: hex(v) for k, v in base.items()},
        }
        _json_write(out / "compile.json", rec)
        print(json.dumps(rec, indent=2))
        return 0

    if args.cmd == "run-case":
        return run_case(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
