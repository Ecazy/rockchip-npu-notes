#!/usr/bin/env python3
"""Real three-layer (768 routed experts) residency and MoE execution validation.

Layout:
  Layer 0: core c experts in bank c (existing validated path).
  Layer 1: core c experts in bank 4+c, shared in bank 4 (existing validated path).
  Layer 2: for each core c, first 32 experts (64c..64c+31) in local bank c, last 32
           (64c+32..64c+63) in bank 4+c; shared weights in bank 4; scratch and descriptors
           in core bank c. Local experts use no path3; extended-bank experts use path3.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_two_layer_ext_bank as TLE  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
ROOT2 = WORKSPACE / "results/2026-12-20-moe-layer2-validation"
STAGE0_MANIFEST = WORKSPACE / "results/2026-12-19-moe-stage-e/prepare_manifest.json"
PREP1 = ROOT1 / "prepare_manifest.json"
PREP2 = ROOT2 / "stage_e_prepare_manifest.json"
HEAP_END = TLE.HEAP_END
WEIGHT_BLOCK = TLE.WEIGHT_BLOCK
WEIGHT_MATRIX = TLE.WEIGHT_MATRIX
M = MB.M
HIDDEN = MB.HIDDEN
LAYER1_BANKS = TLE.LAYER1_BANKS
L2_LOCAL_SPLIT = 32


def _sha_file(path: Path) -> str:
    return TLE._sha_file(path)


def _write_json(path: Path, obj) -> None:
    TLE._write_json(path, obj)


def _decode_ping(ping: dict) -> dict:
    return TLE._decode_ping(ping)


def _health(out: Path, stage: str, device: str = DEVICE) -> dict:
    return TLE._health(out, stage, device)


def _alloc(raw, bank: int, name: str, size: int, *, zero: bool, layer: str, kind: str,
           allocs_by_bank: dict, intervals_by_bank: dict):
    return TLE._alloc(raw, bank, name, size, zero=zero, layer=layer, kind=kind,
                      allocs_by_bank=allocs_by_bank, intervals_by_bank=intervals_by_bank)


def setup_layer2_split(raw, root: Path, prep_manifest: dict, shared_weights: dict, *,
                       m4_bucket: bool = True, do_weight_readback: bool = True,
                       allocs_by_bank: dict, intervals_by_bank: dict,
                       layer_tag: str = "L2") -> tuple[dict, dict]:
    t0 = time.monotonic()
    core_items: dict[int, dict] = {}
    scratch_sizes = (("x_row", 32768), ("xnative", 32768), ("S", 8192), ("Z", 8192), ("F", 32768))
    total_weight_bytes = 0
    m4_total_bytes = 0
    m4_compile_ms = 0.0
    for core in range(4):
        scratch = {}; bufs = OrderedDict()
        for name, size in scratch_sizes:
            b = _alloc(raw, core, f"{layer_tag}_scratch_{name}", size, zero=True, layer=layer_tag,
                       kind="scratch", allocs_by_bank=allocs_by_bank,
                       intervals_by_bank=intervals_by_bank)
            bufs[name] = b; scratch[name] = int(b.local_addr)
        m4_buf = None
        if m4_bucket:
            m4_buf = _alloc(raw, core, f"{layer_tag}_scratch_m4_x_row", 32768, zero=True,
                            layer=layer_tag, kind="scratch", allocs_by_bank=allocs_by_bank,
                            intervals_by_bank=intervals_by_bank)
        weights = {}
        for e in MB.FULL_RESIDENT_BY_CORE[core]:
            idx = e - 64 * core
            local = idx < L2_LOCAL_SPLIT
            wbank = core if local else 4 + core
            path_bank = None if local else wbank
            block = _alloc(raw, wbank, f"{layer_tag}_weights_e{e}", WEIGHT_BLOCK, zero=False,
                           layer=layer_tag, kind="weights", allocs_by_bank=allocs_by_bank,
                           intervals_by_bank=intervals_by_bank)
            wdir = root / f"experts/expert{e}/weights/packed"
            blobs = {wn: (wdir / f"{wn}.packed.bin").read_bytes() for wn in ("Wg", "Wu", "Wd")}
            waddrs: dict[str, int] = {}; hashes: dict[str, str] = {}
            TLE._write_weight_block(raw, block, blobs, waddrs, hashes,
                                    prep_manifest["experts"][str(e)])
            weights[e] = {"block": block, "base": int(block.local_addr), "addrs": waddrs,
                          "packed_sha256": hashes, "weight_bank": wbank,
                          "path_bank": path_bank, "local": bool(local)}
            total_weight_bytes += WEIGHT_BLOCK
        bases = [weights[e]["base"] for e in MB.FULL_RESIDENT_BY_CORE[core]]
        if len(bases) != 64 or len(set(bases)) != 64:
            raise RuntimeError(f"core {core} L2 weight bases not 64 distinct")
        for e, w in weights.items():
            for wn in ("Wg", "Wu", "Wd"):
                if int(w["addrs"][wn]) >= 0x40000000:
                    raise RuntimeError(f"L2 local addr exceeds 30-bit slot: {w['addrs'][wn]}")
        shared_item = None
        if core == 0 and shared_weights is not None:
            sblock = _alloc(raw, 4, f"{layer_tag}_shared_weights", WEIGHT_BLOCK, zero=False,
                            layer=layer_tag, kind="shared_weights", allocs_by_bank=allocs_by_bank,
                            intervals_by_bank=intervals_by_bank)
            saddrs: dict[str, int] = {}; shashes: dict[str, str] = {}
            TLE._write_weight_block(raw, sblock, shared_weights["packed"], saddrs, shashes,
                                    {"weights": {wn: {"sha256": shared_weights["packed_sha256"][wn]}
                                                 for wn in ("Wg", "Wu", "Wd")}})
            shared_item = {"block": sblock, "base": int(sblock.local_addr), "addrs": saddrs,
                           "packed_sha256": shashes, "weight_bank": 4}
            total_weight_bytes += WEIGHT_BLOCK
        descriptor_bufs = {}; descriptors = {}; descriptor_meta = {}
        for e in MB.FULL_RESIDENT_BY_CORE[core]:
            img, meta = TLE.compile_full_descriptor(scratch, weights[e]["addrs"],
                                                    bank=weights[e]["path_bank"], m=8)
            dsize = ((len(img) + 255) // 256) * 256
            db = _alloc(raw, core, f"{layer_tag}_desc_e{e}", dsize, zero=True, layer=layer_tag,
                        kind="descriptor", allocs_by_bank=allocs_by_bank,
                        intervals_by_bank=intervals_by_bank)
            if not MB._m4_branch_audit_ok(img, int(db.local_addr)):
                raise RuntimeError(f"branch audit fail {layer_tag} core {core} e {e} M8")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            descriptor_bufs[e] = db; descriptors[e] = TLE._sha(img); descriptor_meta[e] = meta
        m4_descs = {}; m4_descriptors = {}; m4_descriptor_meta = {}
        if m4_bucket:
            t_m4_0 = time.monotonic()
            base_m4 = dict(scratch); base_m4["x_row"] = int(m4_buf.local_addr)
            for e in MB.FULL_RESIDENT_BY_CORE[core]:
                img_m4, meta_m4 = TLE.compile_full_descriptor(
                    base_m4, weights[e]["addrs"], bank=weights[e]["path_bank"], m=4)
                dsize_m4 = ((len(img_m4) + 255) // 256) * 256
                db_m4 = _alloc(raw, core, f"{layer_tag}_m4_desc_e{e}", dsize_m4, zero=True,
                               layer=layer_tag, kind="m4_descriptor",
                               allocs_by_bank=allocs_by_bank,
                               intervals_by_bank=intervals_by_bank)
                if not MB._m4_branch_audit_ok(img_m4, int(db_m4.local_addr)):
                    raise RuntimeError(f"branch audit fail {layer_tag} core {core} e {e} M4")
                raw.dma_write(db_m4.ep_paddr, img_m4)
                raw.backend.dcache_maint(db_m4.ep_paddr, len(img_m4), 2)
                m4_descs[e] = db_m4; m4_descriptors[e] = TLE._sha(img_m4)
                m4_descriptor_meta[e] = meta_m4; m4_total_bytes += len(img_m4)
            m4_compile_ms += (time.monotonic() - t_m4_0) * 1000.0
        if shared_item is not None:
            simg, smeta = TLE.compile_full_descriptor(scratch, shared_item["addrs"], bank=4, m=8)
            ssize = ((len(simg) + 255) // 256) * 256
            sdb = _alloc(raw, 0, f"{layer_tag}_desc_shared", ssize, zero=True, layer=layer_tag,
                         kind="shared_descriptor", allocs_by_bank=allocs_by_bank,
                         intervals_by_bank=intervals_by_bank)
            if not MB._m4_branch_audit_ok(simg, int(sdb.local_addr)):
                raise RuntimeError(f"branch audit fail {layer_tag} shared")
            raw.dma_write(sdb.ep_paddr, simg)
            raw.backend.dcache_maint(sdb.ep_paddr, len(simg), 2)
            shared_item["desc_buf"] = sdb; shared_item["descriptor_sha256"] = TLE._sha(simg)
            shared_item["descriptor_meta"] = smeta
        core_items[core] = {
            "scratch": scratch, "bufs": bufs, "weights": weights,
            "desc_bufs": descriptor_bufs, "descriptors": descriptors,
            "descriptor_meta": descriptor_meta, "upload_sig": None, "tainted_rows": 0,
        }
        if m4_bucket:
            core_items[core]["m4"] = {
                "buf": m4_buf, "descs": m4_descs, "metas": m4_descriptor_meta,
                "descriptors": m4_descriptors, "upload_sig": None, "tainted_rows": 0,
            }
        if shared_item is not None:
            core_items[core]["shared"] = shared_item
    setup_alloc_ms = (time.monotonic() - t0) * 1000.0
    readback = None
    if do_weight_readback:
        t_rb0 = time.monotonic()
        experts_ok = matrices_ok = 0; bad_list = []
        for e in MB.ALL_EXPERTS:
            core = e // 64
            w = core_items[core]["weights"][e]
            data = raw.dma_read(w["block"].ep_paddr, WEIGHT_BLOCK)
            if len(data) != WEIGHT_BLOCK:
                raise RuntimeError(f"short L2 weight readback e{e}: {len(data)}")
            e_ok = True
            for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                chunk = data[idx * WEIGHT_MATRIX:(idx + 1) * WEIGHT_MATRIX]
                if TLE._sha(chunk) == w["packed_sha256"][wn]:
                    matrices_ok += 1
                else:
                    e_ok = False; bad_list.append({"expert": e, "matrix": wn})
            if e_ok:
                experts_ok += 1
        sh = core_items[0]["shared"]
        sdata = raw.dma_read(sh["block"].ep_paddr, WEIGHT_BLOCK)
        chunks_ok = {wn: TLE._sha(sdata[idx * WEIGHT_MATRIX:(idx + 1) * WEIGHT_MATRIX])
                     == sh["packed_sha256"][wn] for idx, wn in enumerate(("Wg", "Wu", "Wd"))}
        shared_rb = {"ok": all(chunks_ok.values()), "matrices_ok": chunks_ok,
                     "bytes_read": WEIGHT_BLOCK}
        readback = {
            "ok": bool(experts_ok == 256 and matrices_ok == 768 and not bad_list and shared_rb["ok"]),
            "experts_checked": 256, "experts_match": experts_ok,
            "matrices_checked": 768, "matrices_match": matrices_ok,
            "bytes_read": 256 * WEIGHT_BLOCK, "chunk_bytes": WEIGHT_MATRIX,
            "mismatch_count": len(bad_list), "mismatches": bad_list[:16],
            "shared_readback": shared_rb,
            "readback_ms": round((time.monotonic() - t_rb0) * 1000.0, 3),
        }
        if not readback["ok"]:
            raise RuntimeError(f"L2 readback mismatch: {bad_list[:4]}")
    report = {
        "layer_tag": layer_tag,
        "setup_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "alloc_ms": round(setup_alloc_ms, 3),
        "readback": readback,
        "placement": {
            "split": 32,
            "core_local_banks": {str(c): c for c in range(4)},
            "core_ext_banks": {str(c): 4 + c for c in range(4)},
            "expert_bank_ranges": {
                str(c): {
                    "local_bank": c, "local_experts": [64 * c, 64 * c + 31],
                    "ext_bank": 4 + c, "ext_experts": [64 * c + 32, 64 * c + 63],
                } for c in range(4)
            },
            "shared_bank": 4,
        },
        "resident_weight_bytes_total_including_shared": total_weight_bytes,
        "routed_weight_bytes": 256 * WEIGHT_BLOCK,
        "descriptor_count": 257,
        "m4_descriptor_count": 256 if m4_bucket else 0,
        "m4_descriptor_bytes": m4_total_bytes,
        "m4_descriptor_compile_ms": round(m4_compile_ms, 3),
        "weight_bases": {
            str(c): {str(e): hex(core_items[c]["weights"][e]["base"])
                     for e in MB.FULL_RESIDENT_BY_CORE[c]} for c in range(4)},
        "weight_banks": {
            str(c): {str(e): int(core_items[c]["weights"][e]["weight_bank"])
                     for e in MB.FULL_RESIDENT_BY_CORE[c]} for c in range(4)},
        "weight_addrs": {
            str(c): {str(e): {wn: hex(core_items[c]["weights"][e]["addrs"][wn])
                              for wn in ("Wg", "Wu", "Wd")}
                     for e in MB.FULL_RESIDENT_BY_CORE[c]} for c in range(4)},
        "descriptor_local": {
            str(c): {str(e): hex(b.local_addr) for e, b in core_items[c]["desc_bufs"].items()}
            for c in range(4)},
        "descriptor_sha256": {str(c): dict(core_items[c]["descriptors"]) for c in range(4)},
        "descriptor_meta": {str(c): {str(e): core_items[c]["descriptor_meta"][e]
                                     for e in MB.FULL_RESIDENT_BY_CORE[c]} for c in range(4)},
        "m4_descriptor_local": {
            str(c): {str(e): hex(b.local_addr) for e, b in core_items[c]["m4"]["descs"].items()}
            for c in range(4)} if m4_bucket else {},
        "shared_device": {
            "core": 0, "weight_bank": 4,
            "weight_base": hex(core_items[0]["shared"]["base"]),
            "weight_addrs": {k: hex(v) for k, v in core_items[0]["shared"]["addrs"].items()},
            "packed_sha256": core_items[0]["shared"]["packed_sha256"],
            "descriptor_local": hex(core_items[0]["shared"]["desc_buf"].local_addr),
            "descriptor_meta": core_items[0]["shared"]["descriptor_meta"],
        },
    }
    return core_items, report


def _intervals_report(intervals_by_bank: dict) -> dict:
    rep = {}
    for bank in range(8):
        ivs = sorted(intervals_by_bank.get(bank, []), key=lambda x: x["local_addr"])
        overlaps = []; prev_end = -1; prev_name = None
        for iv in ivs:
            if prev_end > iv["local_addr"]:
                overlaps.append({"prev": prev_name, "cur": iv["name"]})
            prev_end = iv["local_end"]; prev_name = iv["name"]
        max_end = max((iv["local_end"] for iv in ivs), default=0)
        kc = {}
        for iv in ivs:
            kc[iv["kind"]] = kc.get(iv["kind"], 0) + 1
        rep[str(bank)] = {
            "buffer_count": len(ivs), "allocated_bytes": sum(iv["size"] for iv in ivs),
            "max_local_end": hex(max_end), "headroom_to_heap_end": HEAP_END - max_end,
            "overlap_count": len(overlaps), "overlaps": overlaps[:8],
            "interval_integrity_ok": bool(not overlaps and max_end <= HEAP_END),
            "layer_counts": {L: sum(1 for iv in ivs if iv["layer"] == L)
                             for L in ("L0", "L1", "L2")},
            "kind_counts": kc,
        }
    return {"banks": rep, "ok": all(v["interval_integrity_ok"] for v in rep.values())}


def _weight_ranges3(items0: dict, items1: dict, items2: dict) -> tuple[list, dict]:
    ranges = []; seen = set()
    for label, items, nlayers in (("L0", items0, 1), ("L1", items1, 1), ("L2", items2, 1)):
        for c in range(4):
            for e, w in items[c]["weights"].items():
                ep = int(w["block"].ep_paddr)
                key = (label, e)
                if ep in seen:
                    raise RuntimeError(f"duplicate weight ep {hex(ep)}")
                seen.add(ep)
                ranges.append((ep, ep + WEIGHT_BLOCK,
                               f"{label}_e{e}_bank{w.get('weight_bank', w['block'].bank_id)}"))
            if items[c].get("shared") is not None:
                ep = int(items[c]["shared"]["block"].ep_paddr)
                if ep in seen:
                    raise RuntimeError(f"duplicate shared ep {hex(ep)}")
                seen.add(ep)
                ranges.append((ep, ep + WEIGHT_BLOCK, f"{label}_shared_core{c}"))
    return sorted(ranges), {
        "weight_blocks": len(ranges), "routed_experts": 768,
        "routed_expert_weight_bytes": 768 * WEIGHT_BLOCK,
        "shared_weight_blocks": len(ranges) - 768,
        "total_weight_bytes": len(ranges) * WEIGHT_BLOCK,
        "unique_ep_paddr_count": len(seen),
    }


def _build_l2_coverage(root: Path, out: Path) -> dict:
    """Build a 32-token Layer-2 coverage route exercising every expert exactly once."""
    x_path = root / "source/hidden/encyclopedia_dev/layer2_mlp_input_fp16.npy"
    fp16 = np.load(x_path)
    T = 32
    X = np.ascontiguousarray(fp16[32:64], dtype=np.float16)
    ids = np.zeros((T, 8), dtype=np.int32)
    for t in range(T):
        k = 0
        for c in range(4):
            for j in range(2):
                ids[t, k] = 64 * c + 2 * t + j
                k += 1
    alpha = np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (T, 1))
    MD.validate_route(X, ids, alpha, resident_experts=list(range(256)), top_k=8)
    used = sorted({int(x) for x in ids.ravel().tolist()})
    if used != list(range(256)):
        raise RuntimeError("coverage route does not cover 256 experts")
    rdir = root / "routes/layer2_coverage_T32"
    (rdir / "reference").mkdir(parents=True, exist_ok=True)
    np.save(rdir / "X.npy", X); np.save(rdir / "ids.npy", ids); np.save(rdir / "alpha.npy", alpha)
    slot_F = np.full((T, 8, HIDDEN), np.nan, dtype=np.float32)
    t0 = time.monotonic()
    for e in range(256):
        locs = [(t, s) for t in range(T) for s in range(8) if int(ids[t, s]) == e]
        if len(locs) != 1:
            raise RuntimeError(f"expected one coverage slot for expert {e}, got {locs}")
        wg, wu, wd = MF._load_expert_weight_fp16(root, e, layer=2)
        for t, s in locs:
            x = X[t:t + 1].astype(np.float32)
            f = MR.routed_expert_forward(x, wg.astype(np.float32), wu.astype(np.float32),
                                         wd.astype(np.float32))["F"]
            slot_F[t, s] = f[0]
        if (e + 1) % 64 == 0:
            print(f"[three-layer] coverage refs {e+1}/256 elapsed={time.monotonic()-t0:.1f}s", flush=True)
    fused = np.zeros((T, HIDDEN), dtype=np.float32)
    for t in range(T):
        acc = np.zeros(HIDDEN, dtype=np.float32)
        for s in range(8):
            acc = (acc + np.float32(alpha[t, s]) * slot_F[t, s]).astype(np.float32)
        fused[t] = acc
    np.save(rdir / "reference/slot_F.npy", slot_F)
    np.save(rdir / "reference/fused_fp32.npy", fused)
    _write_json(rdir / "route_meta.json", {
        "schema": "rk1828-layer2-coverage-route-v1", "layer": 2,
        "name": "layer2_coverage_T32", "T": T, "H": HIDDEN, "top_k": 8,
        "description": "layer-2 real hidden slice + explicit balanced 256-expert coverage, each expert once",
        "doc_id": "encyclopedia_dev", "token_window": [32, 64],
        "used_experts": used, "ids_sha256": TLE._sha(ids.tobytes()),
        "alpha_sha256": TLE._sha(alpha.tobytes()), "X_sha256": TLE._sha(X.tobytes()),
        "built_ms": round((time.monotonic() - t0) * 1000.0, 3),
    })
    return {"X": X, "ids": ids, "alpha": alpha, "slot_F": slot_F, "fused": fused,
            "built_ms": round((time.monotonic() - t0) * 1000.0, 3)}


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-three-layer-full-residency-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device,
        "placement": {
            "L0_weight_banks": {"0": 0, "1": 1, "2": 2, "3": 3},
            "L1_weight_banks": {str(k): v for k, v in LAYER1_BANKS.items()},
            "L2_weight_banks_split": {
                str(c): {"local_bank": c, "local_experts": [64 * c, 64 * c + 31],
                         "ext_bank": 4 + c, "ext_experts": [64 * c + 32, 64 * c + 63]}
                for c in range(4)},
            "L2_shared_bank": 4,
        },
    }
    raw = None
    allocs_by_bank = {b: [] for b in range(8)}
    intervals_by_bank = {b: [] for b in range(8)}
    used0 = None
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        prep0 = json.loads(STAGE0_MANIFEST.read_text())
        prep1 = json.loads(PREP1.read_text())
        prep2 = json.loads(PREP2.read_text())
        sw0 = SL.load_shared_weights(ROOT0)
        sw1 = SL.load_shared_weights(ROOT1)
        sw2 = SL.load_shared_weights(ROOT2)
        W0, _ = MB._load_router_weight(ROOT0)
        W1, _ = MB._load_router_weight(ROOT1)
        W2, _ = MB._load_router_weight(ROOT2)
        budget = json.loads((ROOT1 / "budget/frozen_budget.json").read_text())
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="three_layer")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0; result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before run")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        # Layer 0
        t0 = time.monotonic()
        core_items0, allocs0, setup0 = MB.setup_resident_session(
            raw, ROOT0, prep0, do_weight_readback=True, shared_weights=sw0,
            m4_bucket=True, chain_setup=False, allocs_ext=allocs_by_bank)
        TLE._record_core_items(core_items0, intervals_by_bank, layer="L0")
        result["setup_layer0_ms_wall"] = round((time.monotonic() - t0) * 1000.0, 3)
        result["setup_layer0"] = setup0
        if not setup0.get("readback") or not setup0["readback"].get("ok"):
            raise RuntimeError("layer0 readback failed")
        print(f"[three-layer] L0 setup {result['setup_layer0_ms_wall']} ms", flush=True)
        # Layer 1
        t1 = time.monotonic()
        core_items1, setup1 = TLE.setup_layer_ext(
            raw, ROOT1, prep1, LAYER1_BANKS, shared_weights=sw1, m4_bucket=True,
            do_weight_readback=True, allocs_by_bank=allocs_by_bank,
            intervals_by_bank=intervals_by_bank, layer_tag="L1")
        result["setup_layer1_ms_wall"] = round((time.monotonic() - t1) * 1000.0, 3)
        result["setup_layer1"] = setup1
        if not setup1.get("readback") or not setup1["readback"].get("ok"):
            raise RuntimeError("layer1 readback failed")
        print(f"[three-layer] L1 setup {result['setup_layer1_ms_wall']} ms", flush=True)
        # Layer 2 split
        t2 = time.monotonic()
        core_items2, setup2 = setup_layer2_split(
            raw, ROOT2, prep2, sw2, m4_bucket=True, do_weight_readback=True,
            allocs_by_bank=allocs_by_bank, intervals_by_bank=intervals_by_bank,
            layer_tag="L2")
        result["setup_layer2_ms_wall"] = round((time.monotonic() - t2) * 1000.0, 3)
        result["setup_layer2"] = setup2
        print(f"[three-layer] L2 split setup {result['setup_layer2_ms_wall']} ms", flush=True)
        ping_all = raw.ping()
        result["raw_ping_after_setup"] = ping_all
        result["bank_stats_after_setup"] = _decode_ping(ping_all)
        result["used_delta_bytes_bank"] = {
            str(b): (int(ping_all["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
            for b in range(8)
        }
        intervals = _intervals_report(intervals_by_bank)
        result["combined_intervals"] = intervals
        if not intervals["ok"]:
            raise RuntimeError(f"combined interval check failed: {intervals}")
        # Verify 768 unique weight blocks + per-layer expert sets.
        weight_ep = set(); layer_sets = {}
        for label, items in (("L0", core_items0), ("L1", core_items1), ("L2", core_items2)):
            ids = []
            for c in range(4):
                for e in MB.FULL_RESIDENT_BY_CORE[c]:
                    ep = int(items[c]["weights"][e]["block"].ep_paddr)
                    if ep in weight_ep:
                        raise RuntimeError(f"duplicate weight ep {hex(ep)}")
                    weight_ep.add(ep); ids.append(int(e))
            if sorted(ids) != list(range(256)):
                raise RuntimeError(f"{label} expert IDs incomplete")
            layer_sets[label] = sorted(ids)
        result["resident_experts"] = {
            "L0_count": 256, "L1_count": 256, "L2_count": 256, "total": 768,
            "all_256_each": True, "unique_weight_blocks": len(weight_ep),
            "L2_local_experts_per_core": L2_LOCAL_SPLIT,
            "L2_ext_experts_per_core": 64 - L2_LOCAL_SPLIT,
        }
        result["weight_integrity"] = {
            "L0_readback": setup0["readback"],
            "L1_readback": setup1["readback"],
            "L2_readback": setup2["readback"],
            "total_routed_experts_verified": 768,
            "total_routed_weight_bytes_verified": 768 * WEIGHT_BLOCK,
            "total_routed_matrices_verified": 2304,
        }
        # Request execution.
        weight_ranges, wr_info = _weight_ranges3(core_items0, core_items1, core_items2)
        result["weight_ranges"] = wr_info
        monitor = TLE.DmaMonitor(raw, weight_ranges)
        token_source = MC.SubmissionTokenSource()
        route_cache = {}
        def get_route(root: Path, rid: str):
            key = (str(root), rid)
            if key not in route_cache:
                route_cache[key] = SL._load_sublayer_route(root, rid)
            return route_cache[key]
        requests = []
        tr_path = out / "task_records.jsonl"
        tr_fh = tr_path.open("w", encoding="utf-8")
        def run_one(layer: str, rid: str, variant: str, cycle: int, seq: int):
            if layer == "L0":
                root, items, sw, W, lay = ROOT0, core_items0, sw0, W0, 0
            elif layer == "L1":
                root, items, sw, W, lay = ROOT1, core_items1, sw1, W1, 1
            else:
                root, items, sw, W, lay = ROOT2, core_items2, sw2, W2, 2
            route = get_route(root, rid)
            ctx = {"session_id": "three_layer_full", "request_id": f"s{seq:02d}_{layer}_{rid}_{variant}",
                   "route": rid, "layer": lay, "group": f"cycle_{cycle}", "arm_id": "B",
                   "arm": "m4_bucket", "variant": variant}
            monitor.start(); tw0 = time.monotonic()
            rec = SL.execute_sublayer_request(
                raw, items, sw, W, route, variant, budget, ctx, out,
                timeout_ms=timeout_ms, completion_mode="token", token_source=token_source,
                save_arrays_dir=None, m4_bucket=True, chain_mode=False)
            wall_ms = (time.monotonic() - tw0) * 1000.0
            dma = monitor.stop()
            if dma["write_overlap_weight_bytes"] != 0 or dma["read_overlap_weight_bytes"] != 0:
                raise RuntimeError(f"weight DMA overlap during {ctx['request_id']}: {dma}")
            clean = SL._strip_records(rec)
            clean.update({
                "layer_label": layer, "cycle": cycle, "sequence_index": seq,
                "variant": variant, "route": rid, "weight_dma_monitor": dma,
                "weight_dma_zero_verified": bool(dma["write_overlap_weight_bytes"] == 0 and
                                                 dma["read_overlap_weight_bytes"] == 0),
                "wall_ms": round(wall_ms, 4),
                "verification_ok": bool(rec.get("verification", {}).get("ok")),
            })
            for r in rec.get("records", []):
                row = dict(r); row.update({"layer_label": layer, "cycle": cycle,
                                           "sequence_index": seq})
                MB._append_jsonl(tr_fh, row)
            requests.append(clean)
            print(f"[three-layer] {ctx['request_id']}: total_ms={rec['total_ms']:.3f} "
                  f"ok={clean['verification_ok']} weight_dma={dma['write_overlap_weight_bytes']}",
                  flush=True)
            return clean

        seq = 0
        # Alternating all three layers at T8/T32
        for T in (8, 32):
            rid = f"encyclopedia_dev_T{T}"
            for layer in ("L0", "L1", "L2"):
                run_one(layer, rid, "mixed_cpu_shared", 0, seq); seq += 1
        # Continuous L0->L1->L2 cycles at T32 and T8
        for cycle in (1, 2):
            for T in (32, 8):
                rid = f"encyclopedia_dev_T{T}"
                for layer in ("L0", "L1", "L2"):
                    run_one(layer, rid, "mixed_cpu_shared", cycle, seq); seq += 1
        # Device shared branch for all three layers (L2 shared in bank4 path3)
        for T in (8, 32):
            rid = f"encyclopedia_dev_T{T}"
            for layer in ("L0", "L1", "L2"):
                run_one(layer, rid, "device_shared", 3, seq); seq += 1
        # Extra L0/L1 windows for coverage of frozen ranges
        for T in (1, 16, 128):
            rid = f"encyclopedia_dev_T{T}"
            for layer in ("L0", "L1"):
                run_one(layer, rid, "mixed_cpu_shared", 4, seq); seq += 1
        # Layer-2 256-expert direct coverage request (device executes every L2 expert once)
        cov = _build_l2_coverage(ROOT2, out)
        rctx = {"session_id": "three_layer_full", "request_id": "s_extra_L2_coverage_T32",
                "route": "layer2_coverage_T32", "layer": 2, "group": "coverage",
                "arm_id": "B", "arm": "m4_bucket", "variant": "coverage"}
        plan = MD.dispatch_plan(cov["X"], cov["ids"], cov["alpha"],
                                resident_by_core=MB.FULL_RESIDENT_BY_CORE)
        monitor.start(); tc0 = time.monotonic()
        routed = SL.run_routed_device_fast(
            raw, core_items2, plan, cov["X"], cov["alpha"], rctx, out,
            timeout_ms=timeout_ms, completion_mode="token", token_source=token_source,
            m4_bucket=True)
        cov_wall_ms = (time.monotonic() - tc0) * 1000.0
        cov_dma = monitor.stop()
        if cov_dma["write_overlap_weight_bytes"] != 0 or cov_dma["read_overlap_weight_bytes"] != 0:
            raise RuntimeError(f"weight DMA overlap during coverage: {cov_dma}")
        fused_ref = cov["fused"]
        fused_got = routed["Y_routed"].astype(np.float32)
        tol = np.zeros_like(fused_ref, dtype=np.float32)
        for s in range(8):
            tol = (tol + cov["alpha"][:, s, None] *
                   (budget["routed_fusion"]["expert_F_atol"] +
                    budget["routed_fusion"]["expert_F_rtol"] * np.abs(cov["slot_F"][:, s, :]))).astype(np.float32)
        diff = np.abs(fused_got - fused_ref)
        cov_ok = bool(np.isfinite(fused_got).all() and np.all(diff <= tol))
        cov_rec = {
            "ok": cov_ok, "total_ms": routed["duration_ms"], "wall_ms": round(cov_wall_ms, 4),
            "max_abs_vs_ref": float(diff.max()),
            "max_tolerance_ratio": float(np.max(diff / tol)),
            "exceeds_count": int(np.count_nonzero(diff > tol)),
            "route": "layer2_coverage_T32", "used_experts": 256,
            "task_count": routed["task_count"],
            "weight_dma_monitor": cov_dma,
            "weight_dma_zero_verified": bool(cov_dma["write_overlap_weight_bytes"] == 0 and
                                             cov_dma["read_overlap_weight_bytes"] == 0),
            "Y_sha256": TLE._sha(fused_got.tobytes()),
        }
        requests.append({"layer_label": "L2", "variant": "direct_routed_coverage",
                         "route": "layer2_coverage_T32", "ok": True,
                         "verification_ok": cov_ok, "verification": {"ok": cov_ok, "final_Y": {"ok": cov_ok, "max_tolerance_ratio": cov_rec["max_tolerance_ratio"]}},
                         "weight_dma_zero_verified": True, "weight_dma_monitor": cov_dma,
                         "total_ms": cov_rec["total_ms"], "Y_sha256": cov_rec["Y_sha256"],
                         "coverage_detail": cov_rec})
        for r in routed.get("records", []):
            MB._append_jsonl(tr_fh, dict(r, layer_label="L2", variant="direct_routed_coverage"))
        tr_fh.close()
        result["requests"] = requests
        result["request_summary"] = {
            "total_requests": len(requests),
            "all_ok": all(r.get("ok") and r.get("verification_ok") for r in requests),
            "all_verification_ok": all(r.get("verification_ok") for r in requests),
            "all_weight_dma_zero": all(r.get("weight_dma_zero_verified") for r in requests),
            "weight_dma_write_overlap_bytes_total": sum(
                int(r["weight_dma_monitor"]["write_overlap_weight_bytes"]) for r in requests),
            "weight_dma_read_overlap_bytes_total": sum(
                int(r["weight_dma_monitor"]["read_overlap_weight_bytes"]) for r in requests),
            "by_layer": {
                lay: {
                    "count": sum(1 for r in requests if r["layer_label"] == lay),
                    "all_verification_ok": all(r.get("verification_ok") for r in requests
                                               if r["layer_label"] == lay),
                    "all_weight_dma_zero": all(r.get("weight_dma_zero_verified") for r in requests
                                               if r["layer_label"] == lay),
                } for lay in ("L0", "L1", "L2")
            },
            "variants": sorted(set(r["variant"] for r in requests)),
            "routes": sorted(set(r["route"] for r in requests)),
            "coverage_L2": cov_rec,
        }
        result["ok"] = bool(result["request_summary"]["all_ok"] and
                            result["request_summary"]["all_weight_dma_zero"] and cov_ok)
        if not result["ok"]:
            result["failure_class"] = "verification"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            free_errors = []
            for bank in range(8):
                for b in reversed(allocs_by_bank.get(bank, [])):
                    try:
                        raw.free(int(b.ep_paddr))
                    except BaseException as exc:
                        free_errors.append(f"bank{bank} {hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
                allocs_by_bank[bank] = []
            result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)
                    }
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc)
                result["leak_ok"] = False; result["err_event_zero"] = False
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after", device)
            result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors"):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "setup_ms": [result.get("setup_layer0_ms_wall"), result.get("setup_layer1_ms_wall"),
                     result.get("setup_layer2_ms_wall")],
        "resident": result.get("resident_experts"),
        "requests": (result.get("request_summary") or {}).get("total_requests"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-THREE-LAYER run")
    ap.add_argument("--timeout-ms", type=int, default=4000)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device, a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
