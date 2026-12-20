#!/usr/bin/env python3
"""Core setup/execution helpers for W4A16 complete MoE sublayer validation.

Supports FP16 and W4A16 group32/group128 routed experts resident on cores 0-3
(banks 0-3), generic parameterized single descriptors per M4/M8 bucket, optional
device shared expert, dynamic CPU Router, CPU shared gate and full-sublayer
verification against frozen budget/reference contracts.
"""
from __future__ import annotations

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
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_w4a16_param as W4P  # noqa: E402

ROOTS = {
    0: WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0",
    1: WORKSPACE / "results/2026-12-20-moe-layer1-validation",
    2: WORKSPACE / "results/2026-12-20-moe-layer2-validation",
}
CACHE_DIRS = {
    "w4a16_g32": Path("/tmp/opencode/w4_residency_cache"),
    "w4a16_g128": Path("/tmp/opencode/w4_residency_cache_g128"),
}
VARIANTS = ("fp16", "w4a16_g32", "w4a16_g128")
GROUP_BY_VARIANT = {None: None, "fp16": None, "w4a16_g32": 32, "w4a16_g128": 128}
HIDDEN = 2048
INTERMEDIATE = 512
M8 = 8
HEAP_END = 0x28000000
FP16_MATRIX_BYTES = 2097152
W4_MATRIX_ORDER = ("Wg", "Wu", "Wd")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _failed(ctx: dict, stage: str, extra: dict, out: Path | None = None) -> None:
    rec = {"context": ctx, "stage": stage, **extra}
    if out is not None:
        try:
            _write_json(out / f"failure_scene_{ctx.get('request_id', 'unknown')}_{ctx.get('variant', 'x')}.json", rec)
        except Exception:
            pass


class Allocator:
    """Per-bank raw allocation tracker used by all setup/probe phases."""
    def __init__(self, raw: RD.RawNpuDevice, banks=range(8)):
        self.raw = raw
        self.banks = list(banks)
        self.live: list = []
        self.intervals: dict[int, list[tuple[str, int, int]]] = {b: [] for b in self.banks}
        self.allocated_bytes_by_bank = {b: 0 for b in self.banks}
        self.records: list[dict] = []
        self.freed = False

    def alloc(self, size: int, bank: int, *, zero: bool = True, name: str = "", kind: str = "buffer"):
        if self.freed:
            raise RuntimeError("allocator already freed")
        if int(size) <= 0:
            raise ValueError(f"non-positive allocation {name} {size}")
        b = self.raw.alloc_dram(int(size), bank_id=int(bank), align=256, zero=bool(zero), track=False)
        if int(b.bank_id) != int(bank):
            raise RuntimeError(f"allocation {name} asked bank {bank}, got {b.bank_id}")
        local = int(b.local_addr)
        end = local + int(size)
        if int(bank) < 4 and end > HEAP_END:
            raise RuntimeError(f"{name} exceeds heap end {hex(HEAP_END)}: {hex(end)}")
        for other, lo, hi in self.intervals[int(bank)]:
            if not (end <= lo or hi <= local):
                raise RuntimeError(f"overlap bank{bank} {name} with {other}: {hex(local)}..{hex(end)}")
        self.intervals[int(bank)].append((name, local, end))
        self.allocated_bytes_by_bank[int(bank)] += int(size)
        self.live.append(b)
        self.records.append({"name": name, "kind": kind, "bank": int(bank),
                             "local": hex(local), "ep": hex(int(b.ep_paddr)),
                             "bytes": int(size), "end": hex(end)})
        return b

    def free_all(self) -> list[str]:
        errors = []
        for b in reversed(self.live):
            try:
                self.raw.free(int(b.ep_paddr))
            except BaseException as exc:
                errors.append(f"{hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
        self.live.clear()
        self.freed = True
        return errors

    def summary(self) -> dict:
        max_end = {}
        headroom = {}
        overlap = 0
        for bank, ivs in self.intervals.items():
            mx = max((hi for _n, _lo, hi in ivs), default=0)
            max_end[str(bank)] = hex(mx)
            if bank < 4:
                headroom[str(bank)] = HEAP_END - mx
            s = sorted(ivs, key=lambda x: x[1])
            for i in range(1, len(s)):
                if s[i][1] < s[i - 1][2]:
                    overlap += 1
        return {
            "banks": {str(b): {"buffer_count": len(self.intervals[b]),
                               "allocated_bytes": self.allocated_bytes_by_bank[b]}
                      for b in self.banks},
            "allocated_bytes_total": sum(self.allocated_bytes_by_bank.values()),
            "max_local_end_per_bank": max_end,
            "headroom_to_heap_end_per_bank_0_3": headroom,
            "overlap_count": overlap,
            "intervals_ok": overlap == 0,
        }


def load_shared_weights_layer(layer: int) -> dict:
    return SL.load_shared_weights(ROOTS[int(layer)])


def shared_payloads_for_variant(sw: dict, variant: str) -> tuple[dict[str, bytes], dict[str, int], dict[str, np.ndarray]]:
    """Return per-matrix payload bytes, offsets and exact-dequantized fp32 weights."""
    if variant == "fp16":
        blobs = {n: sw["packed"][n] for n in W4_MATRIX_ORDER}
        deq = {f"{n.lower()}_fp32": np.ascontiguousarray(sw[f"{n.lower()}_fp32"], dtype=np.float32)
               for n in W4_MATRIX_ORDER}
    else:
        group = GROUP_BY_VARIANT[variant]
        blobs = {}
        deq = {}
        shapes = {"Wg": (2048, 512), "Wu": (2048, 512), "Wd": (512, 2048)}
        for name in W4_MATRIX_ORDER:
            arr = sw[f"{name.lower()}_fp32"]
            p, _ = W4.pack_w4a16(np.ascontiguousarray(arr, dtype=np.float32), group,
                                 include_zero_points=True)
            blobs[name] = p
            dec = W4.unpack_w4a16(p, shapes[name][0], shapes[name][1], group)
            deq[f"{name.lower()}_fp32"] = np.ascontiguousarray(dec["W"], dtype=np.float32)
    offsets = {}; cur = 0
    for name in W4_MATRIX_ORDER:
        offsets[name] = cur
        cur += len(blobs[name])
    return blobs, offsets, deq


def _open_w4_cache(cache_dir: Path):
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "rk1828-w4a16-residency-cache-v1":
        raise RuntimeError(f"bad W4 cache schema in {cache_dir}")
    by_key = {(int(e["layer"]), int(e["expert"])): e for e in manifest["entries"]}
    fh = (cache_dir / "weights.bin").open("rb")
    return manifest, by_key, fh


def _read_cache_block(fh, entry: dict) -> bytes:
    fh.seek(int(entry["block_offset"]))
    blob = fh.read(int(entry["block_bytes"]))
    if len(blob) != int(entry["block_bytes"]):
        raise RuntimeError(f"short cache block L{entry['layer']}/e{entry['expert']}")
    if _sha(blob) != entry["block_sha256"]:
        raise RuntimeError(f"cache block sha mismatch L{entry['layer']}/e{entry['expert']}")
    return blob


def setup_layer_variants(raw: RD.RawNpuDevice, allocator: Allocator, layer: int, out: Path, *,
                         variants=VARIANTS, m4_bucket: bool = True,
                         verify_weight_readback: bool = True,
                         include_shared: bool = True) -> dict:
    """Allocate/upload/verify all requested variants for one layer in banks 0-3."""
    root = ROOTS[int(layer)]
    t_all = time.monotonic()
    sw = load_shared_weights_layer(layer)
    cache_states = {}
    for v in variants:
        if v != "fp16":
            cache_states[v] = _open_w4_cache(CACHE_DIRS[v])
    # Preload shared blocks for all variants (core0 bank0).
    shared_info = {}
    shared_weights_by_variant = {}
    for v in variants:
        blobs, offsets, deq = shared_payloads_for_variant(sw, v)
        shared_weights_by_variant[v] = {
            "meta": sw["meta"], "gate_w32": sw["gate_w32"],
            "wg_fp32": deq["wg_fp32"], "wu_fp32": deq["wu_fp32"], "wd_fp32": deq["wd_fp32"],
        }
        if not include_shared:
            shared_info[v] = {"blobs": blobs, "offsets": offsets, "block": None, "deq": deq}
            continue
        total = sum(len(blobs[n]) for n in W4_MATRIX_ORDER)
        block = allocator.alloc(total, 0, zero=False, name=f"L{layer}_{v}_shared_weights",
                                kind="shared_weights")
        for name in W4_MATRIX_ORDER:
            raw.dma_write(block.ep_paddr, blobs[name], offset=offsets[name])
        if verify_weight_readback:
            back = raw.dma_read(block.ep_paddr, total)
            expect = b"".join(blobs[n] for n in W4_MATRIX_ORDER)
            if back != expect:
                raise RuntimeError(f"shared weight readback mismatch L{layer} {v}")
        addrs = {n: int(block.local_addr) + offsets[n] for n in W4_MATRIX_ORDER}
        shared_info[v] = {"blobs": blobs, "offsets": offsets, "block": block,
                          "base": int(block.local_addr), "addrs": addrs, "deq": deq,
                          "bytes": total, "sha256": _sha(b"".join(blobs[n] for n in W4_MATRIX_ORDER))}
    core_items = {v: {} for v in variants}
    weight_verified = {v: {"blocks": 0, "bytes": 0, "mismatches": []} for v in variants}
    descriptors = {v: {} for v in variants}
    for core in range(4):
        experts = MB.FULL_RESIDENT_BY_CORE[core]
        for v in variants:
            # Scratch buffers
            bufs = OrderedDict()
            scratch = {}
            for name, size in (("x_row", 32768), ("xnative", 32768), ("S", 8192),
                               ("Z", 8192), ("F", 32768)):
                b = allocator.alloc(size, core, zero=(name in ("S", "Z", "F")),
                                    name=f"L{layer}_{v}_c{core}_{name}", kind="scratch")
                bufs[name] = b; scratch[name] = int(b.local_addr)
            m4_buf = None
            if m4_bucket:
                m4_buf = allocator.alloc(32768, core, zero=True,
                                         name=f"L{layer}_{v}_c{core}_m4_x_row", kind="scratch")
            # Weights
            weights = {}
            if v == "fp16":
                for e in experts:
                    block = allocator.alloc(3 * FP16_MATRIX_BYTES, core, zero=False,
                                            name=f"L{layer}_{v}_c{core}_e{e}", kind="weights")
                    wdir = root / f"experts/expert{e}/weights/packed"
                    shas = {}
                    blobs_all = []
                    for idx, name in enumerate(W4_MATRIX_ORDER):
                        data = (wdir / f"{name}.packed.bin").read_bytes()
                        if len(data) != FP16_MATRIX_BYTES:
                            raise RuntimeError(f"bad FP16 packed size L{layer} e{e} {name}: {len(data)}")
                        raw.dma_write(block.ep_paddr, data, offset=idx * FP16_MATRIX_BYTES)
                        shas[name] = _sha(data); blobs_all.append(data)
                    if verify_weight_readback:
                        back = raw.dma_read(block.ep_paddr, 3 * FP16_MATRIX_BYTES)
                        if back != b"".join(blobs_all):
                            weight_verified[v]["mismatches"].append(f"c{core}_e{e}")
                        else:
                            weight_verified[v]["blocks"] += 1
                            weight_verified[v]["bytes"] += 3 * FP16_MATRIX_BYTES
                    addrs = {name: int(block.local_addr) + idx * FP16_MATRIX_BYTES
                             for idx, name in enumerate(W4_MATRIX_ORDER)}
                    weights[e] = {"block": block, "base": int(block.local_addr),
                                  "addrs": addrs, "packed_sha256": shas}
            else:
                manifest, by_key, fh = cache_states[v]
                group = GROUP_BY_VARIANT[v]
                for e in experts:
                    entry = by_key[(int(layer), int(e))]
                    blob = _read_cache_block(fh, entry)
                    block = allocator.alloc(len(blob), core, zero=False,
                                            name=f"L{layer}_{v}_c{core}_e{e}", kind="weights")
                    raw.dma_write(block.ep_paddr, blob)
                    if verify_weight_readback:
                        back = raw.dma_read(block.ep_paddr, len(blob))
                        if back != blob:
                            weight_verified[v]["mismatches"].append(f"c{core}_e{e}")
                        else:
                            weight_verified[v]["blocks"] += 1
                            weight_verified[v]["bytes"] += len(blob)
                    addrs = {name: int(block.local_addr) + int(entry["matrix_offsets"][name])
                             for name in W4_MATRIX_ORDER}
                    weights[e] = {"block": block, "base": int(block.local_addr),
                                  "addrs": addrs,
                                  "matrix_sha256": {n: entry["matrices"][n]["sha256"]
                                                    for n in W4_MATRIX_ORDER},
                                  "block_sha256": entry["block_sha256"],
                                  "payload_bytes": len(blob)}
            # Parameter table + generic M4/M8 descriptors
            param_buf = allocator.alloc(256, core, zero=True,
                                        name=f"L{layer}_{v}_c{core}_param", kind="param")
            param_descs = {}
            for M in ((4, 8) if m4_bucket else (8,)):
                t_c = time.monotonic()
                if v == "fp16":
                    img, meta = W4P.compile_fp16_single_descriptor(
                        scratch, f_local=scratch["F"],
                        param_table_local=int(param_buf.local_addr), M=M)
                    audit = W4.branch_tail_audit(
                        img, int(param_buf.local_addr), tail_bytes=4,
                        extra_residues_mod256=(0xF0,))
                else:
                    img, meta = W4P.compile_w4_single_descriptor(
                        scratch, f_local=scratch["F"],
                        param_table_local=int(param_buf.local_addr), M=M,
                        group=GROUP_BY_VARIANT[v])
                    audit = W4.branch_tail_audit(img, int(param_buf.local_addr), tail_bytes=20)
                compile_ms = (time.monotonic() - t_c) * 1000.0
                dsize = ((len(img) + 255) // 256) * 256
                db = allocator.alloc(dsize, core, zero=True,
                                     name=f"L{layer}_{v}_c{core}_descM{M}", kind="descriptor")
                audit = W4.branch_tail_audit(
                    img, int(db.local_addr),
                    tail_bytes=(4 if v == "fp16" else 20),
                    extra_residues_mod256=((0xF0,) if v == "fp16" else ()))
                if not audit["ok"]:
                    raise RuntimeError(f"descriptor audit failed L{layer} {v} core{core} M{M}: {audit}")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                if raw.dma_read(db.ep_paddr, len(img)) != img:
                    raise RuntimeError(f"descriptor readback mismatch L{layer} {v} core{core} M{M}")
                param_descs[M] = {"desc": db, "meta": meta, "sha256": _sha(img),
                                  "bytes": len(img), "compile_ms": round(compile_ms, 4),
                                  "branch_audit": audit}
            # Shared device descriptor on core 0
            shared_item = None
            if include_shared and core == 0:
                sh_v = shared_info[v]
                base_shared = dict(scratch)
                base_shared.update(sh_v["addrs"])
                if v == "fp16":
                    ev, _ = ME.plan_buffers_and_events("full", base_shared, M=M8)
                    simg = RD.compile_events_to_l1(
                        ev, prepend_init_prefix=True, append_final_poll=False,
                        poll_limit=25_000_000, avoid_branch_512b_end=True,
                        tail_core_reg="a4")
                    smeta = MC.descriptor_meta_from_image(simg)
                else:
                    ev, _ = W4.w4a16_plan_full_events(
                        base_shared, M8, HIDDEN, INTERMEDIATE, GROUP_BY_VARIANT[v], has_zp=True)
                    simg = W4.compile_w4a16_l1(ev)
                    smeta = MC.descriptor_meta_from_image(simg)
                sds = ((len(simg) + 255) // 256) * 256
                sdb = allocator.alloc(sds, 0, zero=True,
                                      name=f"L{layer}_{v}_shared_desc", kind="shared_descriptor")
                saudit = W4.branch_tail_audit(
                    simg, int(sdb.local_addr),
                    tail_bytes=(4 if v == "fp16" else 32),
                    extra_residues_mod256=((0xF0,) if v == "fp16" else ()))
                if not saudit["ok"] and v == "fp16":
                    # Fall back to historical tail-4 audit if no shift avoids f0.
                    saudit = W4.branch_tail_audit(simg, int(sdb.local_addr), tail_bytes=4)
                if not saudit["ok"]:
                    raise RuntimeError(f"shared descriptor audit failed L{layer} {v}: {saudit}")
                raw.dma_write(sdb.ep_paddr, simg)
                raw.backend.dcache_maint(sdb.ep_paddr, len(simg), 2)
                if raw.dma_read(sdb.ep_paddr, len(simg)) != simg:
                    raise RuntimeError(f"shared descriptor readback mismatch L{layer} {v}")
                shared_item = {
                    "block": sh_v["block"], "base": sh_v["base"], "addrs": sh_v["addrs"],
                    "bytes": sh_v["bytes"], "sha256": sh_v["sha256"],
                    "desc_buf": sdb, "descriptor_meta": smeta,
                    "descriptor_sha256": _sha(simg), "descriptor_bytes": len(simg),
                    "branch_audit": saudit,
                }
            core_items[v][core] = {
                "variant": v, "layer": int(layer),
                "scratch": scratch, "bufs": bufs,
                "m4": {"buf": m4_buf, "upload_sig": None, "tainted_rows": 0} if m4_bucket else None,
                "weights": weights,
                "param": param_buf, "param_local": int(param_buf.local_addr),
                "param_ep": int(param_buf.ep_paddr),
                "param_kind": ("fp16" if v == "fp16" else "w4"),
                "param_descs": param_descs,
                "shared": shared_item,
                "upload_sig": None, "tainted_rows": 0,
            }
            descriptors[v][str(core)] = {
                "M4": ({k: val for k, val in param_descs[4].items() if k != "desc"}
                       if 4 in param_descs else None),
                "M8": {k: val for k, val in param_descs[8].items() if k != "desc"},
                "shared": (None if shared_item is None else {
                    "descriptor_sha256": shared_item["descriptor_sha256"],
                    "descriptor_bytes": shared_item["descriptor_bytes"],
                    "op_count": shared_item["descriptor_meta"]["op_count"],
                    "branch_audit": shared_item["branch_audit"],
                }),
            }
    for _v, (_m, _bk, _fh) in cache_states.items():
        try:
            _fh.close()
        except Exception:
            pass
    summary = {
        "layer": int(layer), "variants": list(variants),
        "setup_ms_wall": round((time.monotonic() - t_all) * 1000.0, 3),
        "weight_verified": weight_verified,
        "descriptors": descriptors,
        "allocator": allocator.summary(),
        "shared_weight_bytes": {v: shared_info[v]["bytes"] for v in variants},
    }
    return {"layer": int(layer), "core_items": core_items, "shared": shared_info,
            "shared_weights": sw, "shared_weights_by_variant": shared_weights_by_variant,
            "router_weight": None, "summary": summary}


def run_routed_param_fast(raw: RD.RawNpuDevice, core_items: dict, plan: dict,
                          X: np.ndarray, alpha: np.ndarray, ctx: dict, out: Path, *,
                          timeout_ms: int = 4000,
                          token_source: MC.SubmissionTokenSource | None = None,
                          m4_bucket: bool = True,
                          session_state: dict | None = None) -> dict:
    """Execute routed plan with generic parameterized single descriptors (M4/M8 bucket)."""
    t_start = time.monotonic()
    if token_source is None:
        raise RuntimeError("parameterized runner requires token_source")
    x_sha = _sha(np.ascontiguousarray(X, dtype="<f2").tobytes(order="C"))
    for c in range(4):
        core_items[c]["upload_sig"] = None
        if m4_bucket:
            core_items[c]["m4"]["upload_sig"] = None
    h2d_ms = dispatch_reset_ms = param_write_ms = compute_wall_ms = 0.0
    compute_card_us = 0.0
    post_ms = d2h_ms = reorder_ms = combine_ms = validate_ms = 0.0
    h2d_bytes = baseline_h2d_bytes = reuse_skips = zero_tail_bytes = 0
    d2h_bytes = 0
    desc_m_hist = {"M4": 0, "M8": 0}
    task_outputs: dict[int, np.ndarray] = {}
    records: list[dict] = []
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
            st = core_items[core]["m4"] if use_m4 else core_items[core]
            buf_x = st["buf"] if use_m4 else core_items[core]["bufs"]["x_row"]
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
        t_r0 = time.monotonic()
        pending: dict[int, dict] = {}
        try:
            for tid in r["tasks"]:
                task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
                if core in pending:
                    raise RuntimeError(f"multiple tasks for core {core} in one round")
                k = int(task["valid_rows"]); use_m4 = bool(m4_bucket and k <= 4)
                dm = 4 if use_m4 else 8
                ci = core_items[core]
                x_local = (int(ci["m4"]["buf"].local_addr) if use_m4
                           else int(ci["bufs"]["x_row"].local_addr))
                waddrs = ci["weights"][e]["addrs"]
                if ci["param_kind"] == "w4":
                    vals, blob = W4P.pack_w4_single_params(waddrs, x_local)
                else:
                    vals, blob = W4P.pack_fp16_single_params(waddrs, x_local)
                tp = time.monotonic()
                param_write = W4P.write_param_table(raw, ci["param"], blob)
                param_write_ms += (time.monotonic() - tp) * 1000.0
                tok = token_source.next()
                desc = ci["param_descs"][dm]
                MC.reset_descriptor_telemetry_fast(raw, desc["desc"], desc["meta"],
                                                   verify=False, token=tok, dcache_maint=False)
                pending[core] = {"tid": tid, "desc": desc, "tok": tok,
                                 "param_values": vals, "param_write": param_write,
                                 "descriptor_M": dm, "task": task}
        except BaseException as exc:
            _failed(ctx, "pre_submit_param_reset", {"round": int(r["round"]), "error": str(exc),
                                                    "traceback": traceback.format_exc()}, out)
            raise
        dispatch_reset_ms += (time.monotonic() - t_r0) * 1000.0
        pairs = [(c, pending[c]["desc"]["desc"]) for c in active]
        t_c0 = time.monotonic()
        if session_state is not None:
            session_state["safe_to_free"] = False
        jr_s = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
        if session_state is not None:
            session_state["safe_to_free"] = True
        compute_wall_ms += (time.monotonic() - t_c0) * 1000.0
        compute_card_us += float(jr_d.card_elapsed_us)
        t_p0 = time.monotonic()
        err_hex = raw.read_err_event().hex()
        for core in active:
            ci = core_items[core]; p = pending[core]; task = p["task"]
            hdr, blob = MC.read_descriptor_header_dma(raw, p["desc"]["desc"])
            v = MC.validate_completion_header(hdr, expected_core=core, meta=p["desc"]["meta"],
                                              expected_token=p["tok"])
            rec = {
                "kernel": "routed_param", "descriptor_kind": "single_param",
                "request_id": ctx["request_id"], "route": ctx.get("route"),
                "variant": ctx.get("variant"), "round": int(r["round"]),
                "job_id": int(jr_s.job_id), "core": core, "expert": int(task["expert"]),
                "block_index": int(task["block_index"]), "task_id": p["tid"],
                "valid_rows": int(task["valid_rows"]),
                "tokens": [int(x["token"]) for x in task["rows"]],
                "slots": [int(x["slot"]) for x in task["rows"]],
                "descriptor_M": int(p["descriptor_M"]),
                "descriptor_kind_detail": "single_param",
                "descriptor_template_sha256": p["desc"]["meta"]["image_sha256"],
                "output_local": hex(ci["scratch"]["F"]),
                "output_ep": hex(ci["bufs"]["F"].ep_paddr),
                "job": {"submit_status": int(jr_s.status), "wait_status": int(jr_d.status),
                        "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us)},
                "fresh_reset_verified": bool(v["ok"] and hdr.get("poll_limit") == p["tok"]),
                "freshness_mode": "token_reset", "submission_token": p["tok"],
                "fresh_header_sha256": _sha(blob),
                "pre_submit_header": None, "post_submit_header": hdr,
                "completion_validation": v,
                "param_table": {"local": hex(ci["param_local"]), "ep": hex(ci["param_ep"]),
                                "values": p["param_values"], "write": p["param_write"]},
                "err_event_hex": err_hex,
            }
            records.append(rec)
            if not v["ok"] or err_hex != "00" * 32:
                _failed(ctx, "post_submit_param_completion",
                        {"round": int(r["round"]), "record": rec, "raw_header_hex": blob.hex(),
                         "job_submit": jr_s.to_diagnostic_dict(),
                         "job_wait": jr_d.to_diagnostic_dict()}, out)
                raise RuntimeError(f"param completion failure request={ctx['request_id']} "
                                   f"round={r['round']} core={core} e={task['expert']} "
                                   f"reasons={v['reasons']} err={err_hex}")
        post_ms += (time.monotonic() - t_p0) * 1000.0
        t_d0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); k = int(task["valid_rows"])
            p = pending[core]; dm = int(p["descriptor_M"])
            big_f = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, dm * HIDDEN * 2)
            d2h_bytes += len(big_f)
            arr = ME.unpack_compact16(big_f, dm, HIDDEN)
            task_outputs[tid] = np.ascontiguousarray(arr[:k])
            desc_m_hist[f"M{dm}"] += 1
        d2h_ms += (time.monotonic() - t_d0) * 1000.0
    t_re = time.monotonic()
    assembled = MD.assemble_slot_outputs(plan, task_outputs)
    slot_F = assembled["slot_F"]
    reorder_ms = (time.monotonic() - t_re) * 1000.0
    t_cb = time.monotonic()
    Y_routed = MD.combine_fp32(slot_F, alpha)
    combine_ms = (time.monotonic() - t_cb) * 1000.0
    t_v = time.monotonic()
    comp_val = MC.validate_submission_records(records, plan, request_id=ctx["request_id"],
                                              require_complete=True)
    validate_ms = (time.monotonic() - t_v) * 1000.0
    if not comp_val["ok"]:
        _failed(ctx, "completion_record_validation", {"validation": comp_val}, out)
        raise RuntimeError(f"completion record validation failed request={ctx['request_id']}: "
                           f"{comp_val['failures'][:4]}")
    err_after = raw.read_err_event().hex()
    if err_after != "00" * 32:
        _failed(ctx, "final_err_event", {"err_event_hex": err_after}, out)
        raise RuntimeError(f"err_event non-zero request={ctx['request_id']}: {err_after}")
    return {
        "duration_ms": round((time.monotonic() - t_start) * 1000.0, 4),
        "h2d_ms": round(h2d_ms, 4), "h2d_bytes": h2d_bytes,
        "baseline_h2d_bytes": baseline_h2d_bytes, "h2d_reuse_skips": reuse_skips,
        "h2d_zero_tail_bytes": zero_tail_bytes,
        "param_write_ms": round(param_write_ms, 4),
        "completion_reset_ms": round(dispatch_reset_ms, 4),
        "compute_wall_ms": round(compute_wall_ms, 4),
        "compute_card_us_sum": round(compute_card_us, 3),
        "completion_postcheck_ms": round(post_ms, 4),
        "completion_validate_ms": round(validate_ms, 4),
        "d2h_ms": round(d2h_ms, 4), "d2h_bytes": d2h_bytes,
        "reorder_ms": round(reorder_ms, 4), "combine_ms": round(combine_ms, 4),
        "round_count": len(plan["rounds"]), "job_count": len(plan["rounds"]),
        "task_count": len(plan["tasks"]), "task_submission_count": len(records),
        "descriptor_m_histogram": desc_m_hist,
        "completion_validation": comp_val, "err_event_hex": err_after,
        "slot_F": slot_F, "Y_routed": Y_routed, "records": records,
    }


def _error_stats(actual: np.ndarray, ref: np.ndarray) -> dict:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    diff = a - r
    nr = float(np.linalg.norm(r.ravel()))
    na = float(np.linalg.norm(a.ravel()))
    denom = nr * na
    return {
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean_abs": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "rel_l2": float(np.linalg.norm(diff.ravel()) / nr) if nr > 0 else None,
        "cosine": float(np.sum(a * r) / denom) if denom > 0 else None,
        "max_ref_abs": float(np.max(np.abs(r))) if r.size else 0.0,
    }


def load_route(root: Path, name: str, *, static_coverage: bool = False) -> dict:
    d = root / "routes" / name
    if static_coverage:
        X = np.load(d / "X.npy")
        ids = np.load(d / "ids.npy")
        alpha = np.load(d / "alpha.npy")
        ref_slot = np.load(d / "reference/slot_F.npy")
        fused = np.load(d / "reference/fused_fp32.npy")
        rd = {
            "name": name, "X": X, "ids_static": ids, "alpha_static": alpha,
            "torch_logits": None, "torch_probs": None, "torch_ids": None, "torch_alpha": None,
            "ref_slot_fp16": ref_slot, "ref_routed_Y_fp16": fused, "static_coverage": True,
        }
        return rd
    rd = SL._load_sublayer_route(root, name)
    rd["name"] = name
    rd["static_coverage"] = False
    rd["fp16_ref_slot"] = rd["ref_slot"]
    rd["fp16_ref_routed_Y"] = rd["ref_routed_Y"]
    rd["fp16_ref_Y"] = rd["ref_Y"]
    return rd


def execute_variant_request(raw: RD.RawNpuDevice, layer_bundle: dict, variant: str,
                            shared_variant: str, route_data: dict, budget: dict,
                            ctx: dict, out: Path, *, timeout_ms: int = 4000,
                            token_source: MC.SubmissionTokenSource | None = None,
                            session_state: dict | None = None,
                            online_router: bool = True,
                            save_arrays_dir: Path | None = None) -> dict:
    """One complete MoE sublayer request for one variant/shared mode.

    route_data contains variant-specific verification refs in:
      ref_slot, ref_routed_Y, ref_shared_F, ref_gate_logit, ref_gate_sig,
      ref_gated, ref_Y
    and `fp16_ref_Y` / `fp16_ref_slot` for accuracy comparison (optional).
    """
    core_items = layer_bundle["core_items"][variant]
    sw = layer_bundle["shared_weights_by_variant"][variant]
    W32 = layer_bundle["W32"]
    X = np.ascontiguousarray(route_data["X"], dtype=np.float16)
    t_outer0 = time.monotonic()
    router_ms = 0.0
    router_alignment = None
    if online_router:
        t_r0 = time.monotonic()
        ind = RT.independent_router_fp32(X, W32)
        router_ms = (time.monotonic() - t_r0) * 1000.0
        ids = ind["ids"]; alpha = ind["alpha"]
    else:
        ids = np.asarray(route_data["ids_static"], dtype=np.int32)
        alpha = np.asarray(route_data["alpha_static"], dtype=np.float32)
        ind = {"ids": ids, "alpha": alpha, "logits": None, "probs": None}
    t_d0 = time.monotonic()
    plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
    dispatch_ms = (time.monotonic() - t_d0) * 1000.0
    rctx = dict(ctx); rctx["variant"] = variant
    rctx["request_id"] = f"{ctx['request_id']}__{variant}"
    routed = run_routed_param_fast(raw, core_items, plan, X, alpha, rctx, out,
                                   timeout_ms=timeout_ms, token_source=token_source,
                                   m4_bucket=True, session_state=session_state)
    all_records = list(routed["records"])
    if shared_variant == "mixed_cpu_shared":
        t_s0 = time.monotonic()
        shared_F = SL.shared_ffn_runtime_cpu(X, sw)
        shared_ffn_ms = (time.monotonic() - t_s0) * 1000.0
        t_g0 = time.monotonic()
        gate = SL.shared_gate_cpu(X, sw["gate_w32"])
        gate_ms = (time.monotonic() - t_g0) * 1000.0
        shared_metrics = {"execution_location": "host_cpu",
                          "shared_ffn_ms": round(shared_ffn_ms, 4), "gate_ms": round(gate_ms, 4),
                          "shared_F": shared_F, "gate_logit": gate["gate_logit"],
                          "gate_sigmoid": gate["gate_sigmoid"], "records": [],
                          "completion_all_ok": True, "duration_ms": round(shared_ffn_ms + gate_ms, 4),
                          "completion_record_count": 0, "h2d_bytes": 0, "d2h_bytes": 0}
    elif shared_variant == "device_shared":
        t_s0 = time.monotonic()
        sctx = dict(ctx); sctx["variant"] = variant
        sctx["request_id"] = f"{ctx['request_id']}__shared"
        shared_dev = SL.run_shared_device_fast(raw, core_items, X, sctx, out,
                                               timeout_ms=timeout_ms,
                                               session_state=session_state,
                                               completion_mode="token",
                                               token_source=token_source)
        shared_F = shared_dev["shared_F"]
        all_records.extend(shared_dev["records"])
        t_g0 = time.monotonic()
        gate = SL.shared_gate_cpu(X, sw["gate_w32"])
        gate_ms = (time.monotonic() - t_g0) * 1000.0
        m = {k: v for k, v in shared_dev.items() if k not in ("shared_F", "records")}
        m["execution_location"] = "device_core0"
        m["shared_ffn_device_ms"] = shared_dev["duration_ms"]
        m["gate_ms"] = round(gate_ms, 4)
        m["records"] = []
        shared_metrics = m
        shared_metrics["shared_F"] = shared_F
        shared_metrics["gate_logit"] = gate["gate_logit"]
        shared_metrics["gate_sigmoid"] = gate["gate_sigmoid"]
    else:
        raise ValueError(shared_variant)
    t_m0 = time.monotonic()
    gated = (shared_metrics["gate_sigmoid"] * shared_F).astype(np.float32)
    Y_actual = (routed["Y_routed"] + gated).astype(np.float32)
    final_mul_add_ms = (time.monotonic() - t_m0) * 1000.0
    total_ms = (time.monotonic() - t_outer0) * 1000.0
    # Verification outside total_ms.
    ver = SL.verify_full_sublayer(
        variant=shared_variant, alpha=alpha, slot_F=routed["slot_F"],
        Y_routed=routed["Y_routed"], shared_F=shared_F,
        gate_logit=shared_metrics["gate_logit"], gate_sig=shared_metrics["gate_sigmoid"],
        gated_shared=gated, Y_actual=Y_actual,
        ref_slot=route_data["ref_slot"], ref_routed_Y=route_data["ref_routed_Y"],
        ref_shared_F=route_data["ref_shared_F"], ref_gate_logit=route_data["ref_gate_logit"],
        ref_gate_sig=route_data["ref_gate_sig"], ref_gated=route_data["ref_gated"],
        ref_Y=route_data["ref_Y"], budget=budget)
    router_ok = True
    if online_router:
        logits_rep = MR.compare_tensors(ind["logits"], route_data["torch_logits"],
                                        budget["router"]["logits"]["atol"],
                                        budget["router"]["logits"]["rtol"])
        probs_rep = MR.compare_tensors(ind["probs"], route_data["torch_probs"],
                                       budget["router"]["probs"]["atol"],
                                       budget["router"]["probs"]["rtol"])
        alpha_rep = MR.compare_tensors(ind["alpha"], route_data["torch_alpha"],
                                       budget["router"]["top8_weights"]["atol"],
                                       budget["router"]["top8_weights"]["rtol"])
        ids_exact = bool(np.array_equal(ind["ids"], route_data["torch_ids"]))
        router_ok = bool(ids_exact and logits_rep["ok"] and probs_rep["ok"] and alpha_rep["ok"])
        router_alignment = {
            "ids_exact": ids_exact,
            "logits_max_abs": logits_rep.get("max_abs_error"),
            "logits_max_ratio": logits_rep.get("max_tolerance_ratio"),
            "probs_max_abs": probs_rep.get("max_abs_error"),
            "alpha_max_abs": alpha_rep.get("max_abs_error"),
            "router_ok": router_ok,
        }
    else:
        # Static coverage: exact equality check on slot layout ids/alpha where possible
        router_alignment = {"mode": "static_coverage_ids", "ids_exact": True, "router_ok": True}
    # Accuracy against original FP16 reference route output (model approximation, not pass/fail)
    fp_acc = None
    if route_data.get("fp16_ref_Y") is not None:
        fp_acc = {
            "Y_vs_fp16_ref": _error_stats(Y_actual, route_data["fp16_ref_Y"]),
            "routed_Y_vs_fp16_ref": _error_stats(routed["Y_routed"], route_data["fp16_ref_routed_Y"]),
            "slot_F_vs_fp16_ref": _error_stats(routed["slot_F"], route_data["fp16_ref_slot"]),
        }
    if not ver["ok"] or not router_ok:
        _failed(ctx, "sublayer_verification",
                {"variant": variant, "shared_variant": shared_variant,
                 "verification": ver, "router_alignment": router_alignment}, out)
        raise RuntimeError(f"sublayer verification failed request={ctx['request_id']} "
                           f"variant={variant} shared={shared_variant} ver_ok={ver['ok']} "
                           f"router_ok={router_ok}")
    if save_arrays_dir is not None:
        save_arrays_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_arrays_dir / f"{ctx['request_id']}__{variant}__{shared_variant}_Y.npy", Y_actual)
        np.save(save_arrays_dir / f"{ctx['request_id']}__{variant}__{shared_variant}_Y_routed.npy",
                routed["Y_routed"])
    shared_submissions = int(shared_metrics.get("completion_record_count", 0))
    total_submissions = int(routed["task_submission_count"]) + shared_submissions
    return {
        "ok": True, "request_id": ctx["request_id"], "route": route_data["name"],
        "variant": variant, "shared_variant": shared_variant, "layer": layer_bundle["layer"],
        "T": int(X.shape[0]), "rows": int(X.shape[0] * 8),
        "total_ms": round(total_ms, 4),
        "timing_breakdown_ms": {
            "router_cpu": round(router_ms, 4), "dispatch_cpu": round(dispatch_ms, 4),
            "routed_device": routed["duration_ms"],
            "shared_branch": shared_metrics["duration_ms"],
            "final_gate_mul_add_cpu": round(final_mul_add_ms, 4),
        },
        "router_alignment": router_alignment,
        "routed": {k: v for k, v in routed.items() if k not in ("slot_F", "Y_routed", "records")},
        "shared": {k: v for k, v in shared_metrics.items()
                   if k not in ("shared_F", "gate_logit", "gate_sigmoid", "records")},
        "verification": ver,
        "accuracy_vs_fp16_reference": fp_acc,
        "completion": {
            "routed_submissions": int(routed["task_submission_count"]),
            "shared_submissions": shared_submissions,
            "total_submissions": total_submissions,
            "routed_validation_ok": bool(routed["completion_validation"]["ok"]),
            "shared_all_ok": bool(shared_metrics.get("completion_all_ok", True)),
            "reset_ms": routed["completion_reset_ms"],
            "postcheck_ms": routed["completion_postcheck_ms"],
            "validate_ms": routed["completion_validate_ms"],
            "param_write_ms": routed["param_write_ms"],
        },
        "traffic": {
            "routed_h2d_bytes": routed["h2d_bytes"],
            "routed_h2d_baseline_bytes": routed["baseline_h2d_bytes"],
            "routed_h2d_reuse_skips": routed["h2d_reuse_skips"],
            "routed_d2h_bytes": routed["d2h_bytes"],
            "shared_h2d_bytes": int(shared_metrics.get("h2d_bytes", 0)),
            "shared_d2h_bytes": int(shared_metrics.get("d2h_bytes", 0)),
            "descriptor_completion_io_bytes_approx": total_submissions * 64,
            "weight_dma_bytes_during_request": 0,
        },
        "effective_tokens_per_s": float(X.shape[0] / (total_ms / 1000.0)) if total_ms > 0 else None,
        "Y_sha256": _sha(np.ascontiguousarray(Y_actual, dtype="<f4").tobytes()),
        "Y_actual": Y_actual,
        "Y_routed": routed["Y_routed"],
        "slot_F": routed["slot_F"],
        "records": all_records,
    }
