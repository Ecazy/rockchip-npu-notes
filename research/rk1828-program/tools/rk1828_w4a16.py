#!/usr/bin/env python3
"""RK1828 W4A16 (int4 weights, fp16 activations) layout and descriptor helpers.

Reverse-engineered from rknn3-toolkit 1.2.0 offline compiled MatMul artifacts:
  * nibble packing: [n_tile=n//32][k_tile=k//32][n_in 0..31][16 bytes: k_in 0..31]
    low nibble = even k_in, high nibble = odd k_in; nibble is signed int4 two's complement.
  * group scale/zero-point metadata starts at byte 524288 (for 2048x512 / 512x2048):
    for each n_tile (32 output cols), for each group pair (2 consecutive groups of size g):
      scales: 32 fp16 for even group (n_in 0..31), then 32 fp16 for odd group
      zero points (optional block): 16 bytes of 4-bit nibbles for even group, 16 bytes odd
    Unit = 160 bytes (scales+zp) if zero points present, else 128 bytes (scales only).
  * dequantization formula inferred from compile artifacts: w ~= (q_signed + zp_signed) * scale.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

SUPPORTED_GROUPS = (32, 64, 128)
WEIGHT_MATRIX_BYTES = 2 * 1024 * 1024 // 2  # 1,048,576 nibbles -> 524,288 bytes
W4_WEIGHT_NIBBLE_BYTES = 524288
SCALE_ZP_OFFSET = W4_WEIGHT_NIBBLE_BYTES


def sign4(n: int) -> int:
    n = int(n) & 0xF
    return n - 16 if n >= 8 else n


def _u16_to_f16(u: int) -> float:
    return struct.unpack("<e", int(u).to_bytes(2, "little"))[0]


def _f16_to_u16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


def _round_half_away(x: np.ndarray) -> np.ndarray:
    # np.rint is banker's rounding; toolkit quantization normally uses round-half-to-even
    # for neural quantization, but controlled checks show ordinary nearest is sufficient
    # for reference validation. Keep explicit rint here (documented) to avoid ambiguity.
    return np.rint(x)


def quantize_group_block(w: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize w [K,N] per group along K. Returns q int8 [K,N], scales fp16 [K/g,N], zp int8."""
    k, n = w.shape
    if k % group or group not in SUPPORTED_GROUPS:
        raise ValueError(f"unsupported K={k} group={group}")
    ng = k // group
    q = np.zeros((k, n), dtype=np.int8)
    scales = np.zeros((ng, n), dtype=np.float16)
    zps = np.zeros((ng, n), dtype=np.int8)
    w32 = np.asarray(w, dtype=np.float32)
    for g in range(ng):
        block = w32[g * group:(g + 1) * group, :]
        minv = np.minimum(block.min(axis=0), 0.0)
        maxv = np.maximum(block.max(axis=0), 0.0)
        span = maxv - minv
        scale = (span / 15.0).astype(np.float16)
        # all-zero group: any nonzero scale works; use 1/15 like toolkit fallback
        zero_mask = span <= 1e-12
        if np.any(zero_mask):
            scale[zero_mask] = np.float16(1.0 / 15.0)
        scale32 = scale.astype(np.float32)
        zp_raw = np.rint(minv / scale32) + 8.0
        # Positive-only groups yield +8 which is not in signed int4; shift to +7 and
        # use 14 intervals so [0,max] remains representable with q in [-7,7].
        pos_mask = zp_raw > 7.0
        if np.any(pos_mask):
            scale_pos = (maxv[pos_mask] / 14.0).astype(np.float16)
            scale[pos_mask] = scale_pos
            scale32 = scale.astype(np.float32)
            zp_raw = np.rint(minv / scale32) + 8.0
        zp = np.clip(zp_raw, -8.0, 7.0).astype(np.int8)
        qf = _round_half_away(block / scale32[None, :]) - zp[None, :].astype(np.float32)
        q[g * group:(g + 1) * group, :] = np.clip(qf, -8.0, 7.0).astype(np.int8)
        scales[g, :] = scale
        zps[g, :] = zp
    return q, scales, zps


def pack_w4a16(w: np.ndarray, group: int = 32, *, include_zero_points: bool | None = None
               ) -> tuple[bytes, dict]:
    """Pack a [K,N] weight matrix into vendor-layout W4A16 payload + scale/zp metadata.

    include_zero_points=None chooses present (hardware supports it; pointer/descriptor
    fields encode it). If False, zero point bytes are omitted (all zps must be zero).
    """
    k, n = w.shape
    if n % 32 or k % 32:
        raise ValueError(f"K,N must be multiples of 32: {k},{n}")
    q, scales, zps = quantize_group_block(w, group)
    has_zp = bool(np.any(zps != 0)) if include_zero_points is None else bool(include_zero_points)
    if not has_zp and np.any(zps != 0):
        raise ValueError("include_zero_points=False but quantized zero points are nonzero")
    nib = np.where(q < 0, q.astype(np.int16) + 16, q.astype(np.int16)).astype(np.uint8)
    ntiles = n // 32
    ktiles = k // 32
    # Vectorized nibble layout [n_tile][k_tile][n_in 0..31][16 B k-pairs].
    arr = nib.reshape(ktiles, 16, 2, ntiles, 32)
    wbytes_arr = (arr[:, :, 0, :, :] | (arr[:, :, 1, :, :] << 4)).transpose(2, 0, 3, 1)
    wbytes = wbytes_arr.tobytes()
    ng = k // group
    if ng % 2:
        raise ValueError(f"number of groups must be even, got {ng}")
    # Scales: [n_tile][group_pair][sub=0/1][32 fp16].
    sc = scales.reshape(ng, ntiles, 32).reshape(ng // 2, 2, ntiles, 32).transpose(2, 0, 1, 3)
    sc_u8 = np.frombuffer(sc.astype("<f2", copy=False).tobytes(), dtype=np.uint8).reshape(ntiles, ng // 2, 128)
    if has_zp:
        zp_nib = (zps.astype(np.int16) & 0xF).astype(np.uint8)
        zp_arr = zp_nib.reshape(ng, ntiles, 16, 2)
        zp_bytes = (zp_arr[..., 0] | (zp_arr[..., 1] << 4))  # [group][n_tile][16 B]
        zp_bytes = zp_bytes.reshape(ng // 2, 2, ntiles, 16).transpose(2, 0, 1, 3)
        zp_u8 = np.ascontiguousarray(zp_bytes).reshape(ntiles, ng // 2, 32)
        meta_arr = np.empty((ntiles, ng // 2, 160), dtype=np.uint8)
        meta_arr[:, :, :128] = sc_u8
        meta_arr[:, :, 128:] = zp_u8
        meta = meta_arr.tobytes()
    else:
        meta = sc_u8.tobytes()
    payload = bytes(wbytes) + bytes(meta)
    info = {"K": k, "N": n, "group": group, "has_zero_points": has_zp,
            "weight_bytes": len(wbytes), "metadata_bytes": len(meta),
            "payload_bytes": len(payload), "payload_sha256": None}
    import hashlib
    info["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    return payload, info


def unpack_w4a16(payload: bytes, k: int, n: int, group: int) -> dict:
    """Decode a W4A16 payload into dequantized fp32 weights + q/scale/zp arrays."""
    ntiles = n // 32
    ktiles = k // 32
    ng = k // group
    weight_bytes = ntiles * ktiles * 512
    meta = payload[weight_bytes:]
    if len(meta) == ntiles * (ng // 2) * 160:
        has_zp = True
    elif len(meta) == ntiles * (ng // 2) * 128:
        has_zp = False
    else:
        raise ValueError(f"unexpected metadata size {len(meta)} for K={k} N={n} group={group}")
    unit = 160 if has_zp else 128
    head = np.frombuffer(payload[:weight_bytes], dtype=np.uint8).reshape(ntiles, ktiles, 32, 16)
    pairs = np.empty((ntiles, ktiles, 32, 16, 2), dtype=np.uint8)
    pairs[..., 0] = head & 0xF
    pairs[..., 1] = head >> 4
    nib = pairs.transpose(1, 3, 4, 0, 2).reshape(ktiles * 32, ntiles * 32)
    q = np.where(nib >= 8, nib.astype(np.int16) - 16, nib.astype(np.int16)).astype(np.int8)
    meta_arr = np.frombuffer(meta, dtype=np.uint8).reshape(ntiles, ng // 2,
                                                         160 if has_zp else 128)
    sc_t = np.frombuffer(meta_arr[:, :, :128].tobytes(), dtype="<f2").reshape(
        ntiles, ng // 2, 2, 32)
    scales = np.ascontiguousarray(sc_t.transpose(1, 2, 0, 3)).reshape(ng, ntiles, 32).reshape(ng, n)
    scales = scales.astype(np.float16, copy=True)
    if has_zp:
        z_u8 = meta_arr[:, :, 128:].reshape(ntiles, ng // 2, 2, 16)
        zp_nib = np.empty((ntiles, ng // 2, 2, 16, 2), dtype=np.uint8)
        zp_nib[..., 0] = z_u8 & 0xF
        zp_nib[..., 1] = z_u8 >> 4
        zp_raw = np.ascontiguousarray(zp_nib.transpose(1, 2, 0, 3, 4)).reshape(ng, n)
        zps = np.where(zp_raw >= 8, zp_raw.astype(np.int16) - 16,
                       zp_raw.astype(np.int16)).astype(np.int8)
    else:
        zps = np.zeros((ng, n), dtype=np.int8)
    sc_full = np.repeat(scales, group, axis=0).astype(np.float32)
    zp_full = np.repeat(zps, group, axis=0).astype(np.float32)
    deq = (q.astype(np.float32) + zp_full) * sc_full
    return {"q": q, "scales": scales, "zps": zps, "W": deq, "has_zero_points": has_zp}


# ---------------------------------------------------------------------------
# Descriptor field formulas (single MatMul projection, M=4/8)
# ---------------------------------------------------------------------------
def group_code(group: int) -> int:
    return {32: 1, 64: 2, 128: 3}[int(group)]


def cna_w4a16_words(M: int, N: int, K: int, group: int, *, has_zp: bool = True) -> list[int]:
    """CNA+0x20 group for W4A16 GEMM, matching toolkit traces for M=4/8 and M=1."""
    import rk1828_moe_expert as ME
    w = ME.gemm_cna(M, N, K)
    w[0] = 0x7622
    w[12] = (0xB0001C45 + (group_code(group) << 16) +
             (0x06000380 if has_zp else 0)) & 0xFFFFFFFF
    w[17] = 0x10000000
    ng = K // int(group)
    w[23] = (((N // 2) << 12) | (ng * (40 if has_zp else 32) + 2)) & 0xFFFFFFFF
    w[24] = 0x1
    return w


def core_w4a16_words(M: int, N: int, K: int) -> list[int]:
    import rk1828_moe_expert as ME
    w = ME.gemm_core(M, N, K)
    w[0] = 0x10760200
    return w


def dpu_w4a16_words(M: int, N: int, K: int, *, fused_mul: bool = False,
                    fused_silu: bool = False) -> list[int]:
    """DPU+0x10 group for W4A16 GEMM variants (M=4/8 verified from traces)."""
    import rk1828_moe_expert as ME
    if fused_mul and fused_silu:
        raise ValueError("fused_mul and fused_silu are mutually exclusive")
    if fused_silu:
        w = ME.gemm_silu_dpu(M, N, K)
        w[0] = 0x408027D0
        w[1] = 0x78008421
        w[11] = M
        return w
    w = ME.gemm_dpu(M, N, K, fused_mul=fused_mul)
    if M == 1:
        w[0] = 0x40822790
        w[1] = 0xF8000000
    else:
        w[0] = 0x40802790
        w[1] = 0x78008421
    w[10] = M
    w[11] = M
    w[29] = 0xFFFFFFFF
    return w


def rdma_w4a16_words(M: int, N: int, *, fused_mul: bool = False) -> list[int]:
    """RDMA+0x00 group for W4A16 fused GEMMs (from toolkit 1.2.0 traces)."""
    import rk1828_moe_expert as ME
    if fused_mul:
        w = ME.gemm_rdma_mul(M, N)
        w[0] = 0x77000E
        w[2] = 0x50000008
        w[10] = M
    else:
        w = ME.gemm_silu_rdma(M, N)
        w[0] = 0x77000E
        w[10] = M
    return w


W4_BRANCH_TAIL_BYTES = 32


def compile_w4a16_l1(events: list[dict], *, poll_limit: int = 25_000_000,
                     avoid_branch_tail_bytes: int = W4_BRANCH_TAIL_BYTES,
                     tail_core_reg: str = "a4") -> bytes:
    """Compile a W4A16 L1DS descriptor with widened control-transfer tail avoidance.

    Fused W4A16 full-FFN descriptors have poll5's taken `bltu a1,a4` back-edge at
    image offset 0x46f0 (absolute low8 0xf0 for a 256-aligned base).  Hardware
    probes observed intermittent fall-through of taken branches in the tail of a
    256-byte block (originally reported at low8 0xfc); a 32-byte tail interval
    also covers the newly observed 0xf0 slot while keeping other slots clear.
    """
    import rk1828_raw_device as RD
    return RD.compile_events_to_l1(
        events, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=int(poll_limit), avoid_branch_512b_end=True,
        avoid_branch_tail_bytes=int(avoid_branch_tail_bytes),
        tail_core_reg=str(tail_core_reg))


def branch_tail_audit(img: bytes, base_local: int, *, tail_bytes: int = W4_BRANCH_TAIL_BYTES,
                      extra_residues_mod256: tuple[int, ...] = ()) -> dict:
    """Check no control-transfer instruction lies in the forbidden absolute tail residues."""
    import struct
    if len(img) < 0x100 or img[:4] != b"RV32":
        raise ValueError("not an RV32 L1DS image")
    code_len = struct.unpack_from("<4I", img, 0x60)[1]
    unsafe = set(range(256 - int(tail_bytes), 256, 4)) | {int(r) % 256 for r in extra_residues_mod256}
    bad = []
    for off in range(0x100, 0x100 + code_len, 4):
        w = struct.unpack_from("<I", img, off)[0]
        if (w & 0x7F) in (0x63, 0x67, 0x6F):
            residue = (int(base_local) + off) % 256
            if residue in unsafe:
                bad.append({"offset": hex(off), "abs_residue256": hex(residue)})
    return {"ok": not bad, "tail_bytes": int(tail_bytes), "bad": bad}


def _w4_ptr_events(pb, inp_local: int, weight_local: int, out_local: int) -> None:
    pb.events.extend([
        pb._w(0xFFF0106C, inp_local),
        pb._w(0xFFF01070, weight_local),
        pb._w(0xFFF01074, weight_local + 256),
        pb._w(0xFFF01078, weight_local + SCALE_ZP_OFFSET),
        pb._w(0xFFF04030, out_local),
    ])


def w4a16_gemm_plain_events(inp_local: int, weight_local: int, out_local: int,
                            M: int, N: int, K: int, group: int,
                            *, has_zp: bool = True) -> list[dict]:
    """Descriptor events for one W4A16 plain GEMM projection (uses ME event format)."""
    import rk1828_moe_expert as ME
    pb = ME.PlanBuilder()
    pb.events.extend([
        pb._v(ME.ADDR_CNA, cna_w4a16_words(M, N, K, group, has_zp=has_zp)),
        pb._v(ME.ADDR_CORE, core_w4a16_words(M, N, K)),
        pb._v(ME.ADDR_DPU, dpu_w4a16_words(M, N, K)),
        pb._v(ME.ADDR_FLAG, [0, 0, 0, 0]),
    ])
    _w4_ptr_events(pb, inp_local, weight_local, out_local)
    pb.events.extend([
        {"kind": "poll", "addr": ME.POLL_ADDR},
        pb._w(ME.ADDR_KICK, ME.KICK_GEMM),
        {"kind": "poll", "addr": ME.POLL_ADDR},
    ])
    return pb.events


def w4a16_gemm_silu_events(inp_local: int, weight_local: int, out_local: int,
                           M: int, N: int, K: int, group: int,
                           *, has_zp: bool = True) -> list[dict]:
    import rk1828_moe_expert as ME
    pb = ME.PlanBuilder()
    pb.events.extend(ME.silu_lut_events())
    pb.events.extend([
        pb._v(ME.ADDR_CNA, cna_w4a16_words(M, N, K, group, has_zp=has_zp)),
        pb._v(ME.ADDR_CORE, core_w4a16_words(M, N, K)),
        pb._v(ME.ADDR_DPU, dpu_w4a16_words(M, N, K, fused_silu=True)),
        pb._v(ME.ADDR_FLAG, [0, 0, 0, 0]),
        pb._v(ME.ADDR_RDMA, rdma_w4a16_words(M, N, fused_mul=False)),
    ])
    _w4_ptr_events(pb, inp_local, weight_local, out_local)
    pb.events.extend([
        {"kind": "poll", "addr": ME.POLL_ADDR},
        pb._w(ME.ADDR_KICK, ME.KICK_FUSED),
        {"kind": "poll", "addr": ME.POLL_ADDR},
    ])
    return pb.events


def w4a16_gemm_mul_events(inp_local: int, weight_local: int, aux_local: int,
                          out_local: int, M: int, N: int, K: int, group: int,
                          *, has_zp: bool = True) -> list[dict]:
    import rk1828_moe_expert as ME
    pb = ME.PlanBuilder()
    pb.events.extend([
        pb._v(ME.ADDR_CNA, cna_w4a16_words(M, N, K, group, has_zp=has_zp)),
        pb._v(ME.ADDR_CORE, core_w4a16_words(M, N, K)),
        pb._v(ME.ADDR_DPU, dpu_w4a16_words(M, N, K, fused_mul=True)),
        pb._v(ME.ADDR_FLAG, [0, 0, 0, 0]),
        pb._v(ME.ADDR_RDMA, rdma_w4a16_words(M, N, fused_mul=True)),
    ])
    _w4_ptr_events(pb, inp_local, weight_local, out_local)
    pb.events.append(pb._w(0xFFF05050, aux_local))
    pb.events.extend([
        {"kind": "poll", "addr": ME.POLL_ADDR},
        pb._w(ME.ADDR_KICK, ME.KICK_FUSED),
        {"kind": "poll", "addr": ME.POLL_ADDR},
    ])
    return pb.events


def w4a16_plan_full_events(base: dict, M: int, K: int, N: int, group: int,
                           *, has_zp: bool = True) -> tuple[list[dict], dict]:
    """Full routed expert FFN {G,SiLU(G)*U,F} using three W4A16 weight blocks."""
    import rk1828_moe_expert as ME
    pb = ME.PlanBuilder()
    pb.load(base["x_row"], base["xnative"], M, K)
    pb.events.extend(w4a16_gemm_silu_events(base["xnative"], base["Wg"], base["S"],
                                            M, N, K, group, has_zp=has_zp))
    pb.events.extend(w4a16_gemm_mul_events(base["xnative"], base["Wu"], base["S"], base["Z"],
                                           M, N, K, group, has_zp=has_zp))
    pb.events.extend(w4a16_gemm_plain_events(base["Z"], base["Wd"], base["F"],
                                             M, K, N, group, has_zp=has_zp))
    return pb.events, {"S": (M, N), "Z": (M, N), "F": (M, K)}
