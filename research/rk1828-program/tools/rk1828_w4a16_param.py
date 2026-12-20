#!/usr/bin/env python3
"""Parameterized generic W4A16 / FP16 Expert-FFN descriptors (single and chain2).

One generic descriptor template per M bucket (M4/M8) or M-pair (chain2) reads
dynamic weight and x_row local addresses from a per-core DRAM parameter table
via `w_table` events.  For W4A16 the table contains 10 u32 per stage:
  Wg, Wg+256, Wg+524288, Wu, Wu+256, Wu+524288, Wd, Wd+256, Wd+524288, x_row
For FP16 the table contains 4 u32 per stage: Wg, Wu, Wd, x_row.
Chain2 uses two consecutive stages (40+40 B W4; 16+16 B FP16) plus two
independent DRAM marker records (as in the FP16 chain design).
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402

M4 = 4
M8 = 8
MARKER_STRIDE = 32
MARKER_TOTAL_BYTES = 64

W4_BASE_SENTINELS = {"Wg": 0x3D000000, "Wu": 0x3D100000, "Wd": 0x3D200000}
W4_X_SENTINEL = 0x3D300000
W4_PLUS256 = 256
W4_META = 524288
W4_STAGE_WORDS = 10
W4_CHAIN_WORDS = 20

FP16_SENTINELS = {"Wg": 0x3C000000, "Wu": 0x3C100000, "Wd": 0x3C200000}
FP16_X_SENTINEL = 0x3C300000
FP16_STAGE_WORDS = 4
FP16_CHAIN_WORDS = 8


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _w4_stage_offsets(stage_idx: int) -> dict[tuple[str, str], int]:
    base = int(stage_idx) * W4_STAGE_WORDS * 4
    out = {}
    for ri, role in enumerate(("Wg", "Wu", "Wd")):
        o = base + ri * 12
        out[(role, "base")] = o
        out[(role, "plus256")] = o + 4
        out[(role, "meta")] = o + 8
    out[("x", "base")] = base + 36
    return out


def _fp16_stage_offsets(stage_idx: int) -> dict[tuple[str, str], int]:
    base = int(stage_idx) * FP16_STAGE_WORDS * 4
    return {("Wg", "base"): base, ("Wu", "base"): base + 4,
            ("Wd", "base"): base + 8, ("x", "base"): base + 12}


def _parameterize_w4_stage(events: list[dict], *, stage_idx: int, param_table_local: int) -> list[dict]:
    offs = _w4_stage_offsets(stage_idx)
    # Map exact placeholder values back to roles/fields.
    value_map: dict[int, tuple[str, str]] = {}
    for role in ("Wg", "Wu", "Wd"):
        s = W4_BASE_SENTINELS[role]
        value_map[s] = (role, "base")
        value_map[s + W4_PLUS256] = (role, "plus256")
        value_map[s + W4_META] = (role, "meta")
    value_map[W4_X_SENTINEL] = ("x", "base")
    out: list[dict] = []
    seen = set()
    for ev in events:
        if ev.get("kind") == "w":
            addr = int(ev.get("addr", 0))
            val = int(ev.get("value", 0)) & 0xFFFFFFFF
            key = None
            if addr == 0xFFF01070 and val in (W4_BASE_SENTINELS["Wg"], W4_BASE_SENTINELS["Wu"], W4_BASE_SENTINELS["Wd"]):
                key = value_map[val]
            elif addr == 0xFFF01074 and val in value_map and value_map[val][1] == "plus256":
                key = value_map[val]
            elif addr == 0xFFF01078 and val in value_map and value_map[val][1] == "meta":
                key = value_map[val]
            elif addr == 0xFFF05054 and val == W4_X_SENTINEL:
                key = ("x", "base")
            if key is not None:
                out.append({"kind": "w_table", "addr": addr,
                            "table_local": int(param_table_local),
                            "offset": int(offs[key])})
                seen.add(key)
                continue
        out.append(dict(ev))
    expected = {("Wg", "base"), ("Wg", "plus256"), ("Wg", "meta"),
                ("Wu", "base"), ("Wu", "plus256"), ("Wu", "meta"),
                ("Wd", "base"), ("Wd", "plus256"), ("Wd", "meta"),
                ("x", "base")}
    missing = expected - seen
    if missing:
        raise RuntimeError(f"W4 parameterization missing roles stage {stage_idx}: {sorted(missing)}")
    return out


def _parameterize_fp16_stage(events: list[dict], *, stage_idx: int, param_table_local: int) -> list[dict]:
    offs = _fp16_stage_offsets(stage_idx)
    base_map = {FP16_SENTINELS["Wg"]: "Wg", FP16_SENTINELS["Wu"]: "Wu",
                FP16_SENTINELS["Wd"]: "Wd"}
    out: list[dict] = []
    seen = set()
    for ev in events:
        if ev.get("kind") == "w":
            addr = int(ev.get("addr", 0))
            val = int(ev.get("value", 0)) & 0xFFFFFFFF
            if addr == 0xFFF01070 and val in base_map:
                role = base_map[val]
                out.append({"kind": "w_table", "addr": addr,
                            "table_local": int(param_table_local),
                            "offset": int(offs[(role, "base")])})
                seen.add(role)
                continue
            if addr == 0xFFF05054 and val == FP16_X_SENTINEL:
                out.append({"kind": "w_table", "addr": addr,
                            "table_local": int(param_table_local),
                            "offset": int(offs[("x", "base")])})
                seen.add("x")
                continue
        out.append(dict(ev))
    if seen != {"Wg", "Wu", "Wd", "x"}:
        raise RuntimeError(f"FP16 parameterization missing roles stage {stage_idx}: missing {sorted({'Wg','Wu','Wd','x'} - seen)}")
    return out


def _w4_stage_events(scratch: dict, f_local: int, M: int, group: int, has_zp: bool = True) -> list[dict]:
    base = dict(scratch)
    base["F"] = int(f_local)
    base["x_row"] = W4_X_SENTINEL
    for role in ("Wg", "Wu", "Wd"):
        base[role] = W4_BASE_SENTINELS[role]
    ev, _ = W4.w4a16_plan_full_events(base, int(M), 2048, 512, int(group), has_zp=has_zp)
    return ev


def _fp16_stage_events(scratch: dict, f_local: int, M: int) -> list[dict]:
    base = dict(scratch)
    base["F"] = int(f_local)
    base["x_row"] = FP16_X_SENTINEL
    for role in ("Wg", "Wu", "Wd"):
        base[role] = FP16_SENTINELS[role]
    ev, _ = ME.plan_buffers_and_events("full", base, M=int(M))
    return ev


def compile_w4_single_descriptor(scratch: dict, *, f_local: int, param_table_local: int,
                                 M: int, group: int, has_zp: bool = True) -> tuple[bytes, dict]:
    ev = _w4_stage_events(scratch, f_local, M, group, has_zp=has_zp)
    ev = _parameterize_w4_stage(ev, stage_idx=0, param_table_local=param_table_local)
    meta_out: dict = {}
    img = RD.compile_events_to_l1(
        ev, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=25_000_000, avoid_branch_512b_end=True,
        avoid_branch_tail_bytes=20,
        tail_core_reg="a4", metadata_out=meta_out)
    meta = MC.descriptor_meta_from_image(img)
    if int(meta["op_count"]) != 1100 or int(meta["expected_polls"]) != 8:
        raise RuntimeError(f"W4 single descriptor unexpected meta M={M} group={group}: {meta}")
    meta = dict(meta)
    meta.update({"descriptor_kind": "w4_single_param", "M": int(M), "group": int(group),
                 "param_table_words": W4_STAGE_WORDS, "param_table_bytes": W4_STAGE_WORDS * 4,
                 "param_table_local": int(param_table_local), "events_len": len(ev)})
    return img, meta


def compile_fp16_single_descriptor(scratch: dict, *, f_local: int, param_table_local: int,
                                   M: int) -> tuple[bytes, dict]:
    ev = _fp16_stage_events(scratch, f_local, M)
    ev = _parameterize_fp16_stage(ev, stage_idx=0, param_table_local=param_table_local)
    meta_out: dict = {}
    img = RD.compile_events_to_l1(
        ev, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=25_000_000, avoid_branch_512b_end=True,
        avoid_branch_tail_bytes=4, avoid_branch_residues_mod256=(0xF0,),
        tail_core_reg="a4", metadata_out=meta_out)
    meta = MC.descriptor_meta_from_image(img)
    if int(meta["op_count"]) != 1094 or int(meta["expected_polls"]) != 8:
        raise RuntimeError(f"FP16 single descriptor unexpected meta M={M}: {meta}")
    meta = dict(meta)
    meta.update({"descriptor_kind": "fp16_single_param", "M": int(M),
                 "param_table_words": FP16_STAGE_WORDS, "param_table_bytes": FP16_STAGE_WORDS * 4,
                 "param_table_local": int(param_table_local), "events_len": len(ev)})
    return img, meta


def compile_w4_chain_descriptor(scratch: dict, *, f0_local: int, f1_local: int,
                                marker_local: int, param_table_local: int,
                                M0: int, M1: int, group: int, has_zp: bool = True) -> tuple[bytes, dict]:
    ev0 = _w4_stage_events(scratch, f0_local, M0, group, has_zp=has_zp)
    ev0 = _parameterize_w4_stage(ev0, stage_idx=0, param_table_local=param_table_local)
    ev1 = _w4_stage_events(scratch, f1_local, M1, group, has_zp=has_zp)
    ev1 = _parameterize_w4_stage(ev1, stage_idx=1, param_table_local=param_table_local)
    events = (ev0 + [{"kind": "marker", "addr": int(marker_local), "offset": 0}] +
              ev1 + [{"kind": "marker", "addr": int(marker_local), "offset": MARKER_STRIDE}])
    meta_out: dict = {}
    img = RD.compile_events_to_l1(
        events, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=25_000_000, avoid_branch_512b_end=True,
        avoid_branch_tail_bytes=20,
        tail_core_reg="a4", metadata_out=meta_out)
    meta = MC.descriptor_meta_from_image(img)
    if int(meta["op_count"]) != 2187 or int(meta["expected_polls"]) != 16:
        raise RuntimeError(f"W4 chain descriptor unexpected meta M0={M0} M1={M1}: {meta}")
    exp = meta_out.get("marker_expected") or []
    if len(exp) != 2 or [int(x["completed_ops"]) for x in exp] != [1100, 2187] or \
            [int(x["polls_done"]) for x in exp] != [8, 16]:
        raise RuntimeError(f"W4 chain marker expectations unexpected: {exp}")
    meta = dict(meta)
    meta.update({"descriptor_kind": "w4_chain2_param", "M_pair": [int(M0), int(M1)],
                 "group": int(group), "marker_expected": exp,
                 "param_table_words": W4_CHAIN_WORDS, "param_table_bytes": W4_CHAIN_WORDS * 4,
                 "param_table_local": int(param_table_local), "events_len": len(events)})
    return img, meta


def pack_w4_single_params(weight_addrs: dict[str, int], x_local: int) -> tuple[list[int], bytes]:
    vals = []
    for role in ("Wg", "Wu", "Wd"):
        base = int(weight_addrs[role]) & 0xFFFFFFFF
        vals.extend([base, (base + W4_PLUS256) & 0xFFFFFFFF, (base + W4_META) & 0xFFFFFFFF])
    vals.append(int(x_local) & 0xFFFFFFFF)
    if len(vals) != W4_STAGE_WORDS:
        raise AssertionError(len(vals))
    return vals, struct.pack(f"<{len(vals)}I", *vals)


def pack_w4_chain_params(addrs_a: dict[str, int], addrs_b: dict[str, int],
                         x0_local: int, x1_local: int) -> tuple[list[int], bytes]:
    va, _ = pack_w4_single_params(addrs_a, x0_local)
    vb, _ = pack_w4_single_params(addrs_b, x1_local)
    vals = va + vb
    if len(vals) != W4_CHAIN_WORDS:
        raise AssertionError(len(vals))
    return vals, struct.pack(f"<{len(vals)}I", *vals)


def pack_fp16_single_params(weight_addrs: dict[str, int], x_local: int) -> tuple[list[int], bytes]:
    vals = [int(weight_addrs[n]) & 0xFFFFFFFF for n in ("Wg", "Wu", "Wd")] + [int(x_local) & 0xFFFFFFFF]
    return vals, struct.pack("<4I", *vals)


def write_param_table(raw, param_buf, blob: bytes) -> dict:
    ep = param_buf.ep_paddr if hasattr(param_buf, "ep_paddr") else int(param_buf)
    raw.dma_write(ep, blob)
    return {"offset": 0, "bytes": len(blob), "sha256": _sha(blob), "write_mode": "dma_write_only"}


def compile_fp16_chain_descriptor(scratch: dict, *, f0_local: int, f1_local: int,
                                  marker_local: int, param_table_local: int,
                                  M0: int, M1: int) -> tuple[bytes, dict]:
    """Parameterized FP16 chain2 descriptor (4-word/16B table per stage)."""
    ev0 = _fp16_stage_events(scratch, f0_local, M0)
    ev0 = _parameterize_fp16_stage(ev0, stage_idx=0, param_table_local=param_table_local)
    ev1 = _fp16_stage_events(scratch, f1_local, M1)
    ev1 = _parameterize_fp16_stage(ev1, stage_idx=1, param_table_local=param_table_local)
    events = (ev0 + [{"kind": "marker", "addr": int(marker_local), "offset": 0}] +
              ev1 + [{"kind": "marker", "addr": int(marker_local), "offset": MARKER_STRIDE}])
    meta_out: dict = {}
    img = RD.compile_events_to_l1(
        events, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=25_000_000, avoid_branch_512b_end=True,
        avoid_branch_tail_bytes=4, avoid_branch_residues_mod256=(0xF0,),
        tail_core_reg="a4", metadata_out=meta_out)
    meta = MC.descriptor_meta_from_image(img)
    # Observed FP16 chain metadata: 1094*2 - 13 ops, 16 polls.
    if int(meta["op_count"]) != 2175 or int(meta["expected_polls"]) != 16:
        raise RuntimeError(f"FP16 chain descriptor unexpected meta M0={M0} M1={M1}: {meta}")
    exp = meta_out.get("marker_expected") or []
    if len(exp) != 2 or [int(x["completed_ops"]) for x in exp] != [1094, 2175] or \
            [int(x["polls_done"]) for x in exp] != [8, 16]:
        raise RuntimeError(f"FP16 chain marker expectations unexpected: {exp}")
    meta = dict(meta)
    meta.update({"descriptor_kind": "fp16_chain2_param", "M_pair": [int(M0), int(M1)],
                 "marker_expected": exp, "param_table_words": FP16_CHAIN_WORDS,
                 "param_table_bytes": FP16_CHAIN_WORDS * 4,
                 "param_table_local": int(param_table_local), "events_len": len(events)})
    return img, meta


def pack_fp16_chain_params(weight_addrs_a: dict[str, int], weight_addrs_b: dict[str, int],
                           x0_local: int, x1_local: int) -> tuple[list[int], bytes]:
    va, _ = pack_fp16_single_params(weight_addrs_a, x0_local)
    vb, _ = pack_fp16_single_params(weight_addrs_b, x1_local)
    vals = va + vb
    if len(vals) != FP16_CHAIN_WORDS:
        raise AssertionError(len(vals))
    return vals, struct.pack(f"<{FP16_CHAIN_WORDS}I", *vals)

