#!/usr/bin/env python3
"""Eight-bank two-layer full residency (Layer 0 banks 0-3, Layer 1 banks 4-7).

Offline validation (`--plan-only`) and guarded device execution (`--run`).
"""
from __future__ import annotations

import argparse
import hashlib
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
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
STAGE0_MANIFEST = WORKSPACE / "results/2026-12-19-moe-stage-e/prepare_manifest.json"
HEAP_END = 0x28000000
M = MB.M
HIDDEN = MB.HIDDEN
INTER = 512
WEIGHT_BLOCK = 6 * 1024 * 1024
WEIGHT_MATRIX = 2 * 1024 * 1024
EXPERT_CORE_BANKS = {0: 0, 1: 1, 2: 2, 3: 3}
LAYER1_BANKS = {0: 4, 1: 5, 2: 6, 3: 7}
REG_AXI_SEL = EX.REG_AXI_SEL
REG_ADDR_SEL = EX.REG_ADDR_SEL
REG_ADDR7 = 0xFFF024AC
AXI_DEFAULT = EX.DEFAULT_AXI_SEL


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


def _health(out: Path, stage: str, device: str = DEVICE) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=device, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    out = {}
    for b in ping.get("dram_banks", []):
        bid = str(int(b["bank_id"]))
        out[bid] = {
            "raw_total_bytes": int(b["total_bytes"]),
            "raw_used_bytes": int(b["used_bytes"]),
            "total_bytes": int(b["total_bytes"]) >> 32,
            "used_bytes": int(b["used_bytes"]) >> 32,
            "total_MiB": round((int(b["total_bytes"]) >> 32) / 1048576.0, 6),
            "used_MiB": round((int(b["used_bytes"]) >> 32) / 1048576.0, 6),
        }
    return out


def _set_field(value: int, lo: int, width: int, field: int) -> int:
    mask = ((1 << width) - 1) << lo
    return (value & ~mask) | ((field & ((1 << width) - 1)) << lo)


def _bank_base(bank: int) -> int:
    if not (0 <= bank <= 7):
        raise ValueError(bank)
    return 0x400000000 + bank * 0x40000000


def _ext_path_events(bank: int) -> list[dict]:
    """Set CNA RD_KDMA0 to path3 with ADDR_SEL.KDMA=7 and ADDR7=bank base >> 8."""
    addr = _bank_base(bank) >> 8
    axi = _set_field(AXI_DEFAULT, 0, 2, 3)  # RD_KDMA0 = 3
    addr_sel = _set_field(0, 0, 3, 7)        # KDMA selects ADDR7
    return [
        {"kind": "w", "addr": REG_AXI_SEL, "value": axi},
        {"kind": "w", "addr": REG_ADDR_SEL, "value": addr_sel},
        {"kind": "w", "addr": REG_ADDR7, "value": addr},
    ]


def _ext_restore_events() -> list[dict]:
    return [
        {"kind": "w", "addr": REG_AXI_SEL, "value": AXI_DEFAULT},
        {"kind": "w", "addr": REG_ADDR_SEL, "value": 0},
        {"kind": "w", "addr": REG_ADDR7, "value": 0},
    ]


def compile_full_descriptor(scratch: dict, waddrs: dict, *, bank: int | None, m: int) -> tuple[bytes, dict]:
    """Compile full plan with optional extended-bank path3 prefix/restore."""
    base = dict(scratch)
    base["Wg"] = int(waddrs["Wg"])
    base["Wu"] = int(waddrs["Wu"])
    base["Wd"] = int(waddrs["Wd"])
    events, _ = ME.plan_buffers_and_events("full", base, M=m)
    if bank is not None:
        events = _ext_path_events(bank) + events + _ext_restore_events()
    img = ME.compile_plan(events, poll_limit=25_000_000)
    meta = MC.descriptor_meta_from_image(img)
    expected = 1094 + (6 if bank is not None else 0)
    if int(meta["op_count"]) != expected:
        raise RuntimeError(f"unexpected full descriptor op_count {meta['op_count']} != {expected}")
    return img, meta


def _alloc(raw, bank: int, name: str, size: int, *, zero: bool, layer: str, kind: str,
           allocs_by_bank: dict, intervals_by_bank: dict):
    buf = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
    if int(buf.bank_id) != bank:
        raise RuntimeError(f"allocation {name} asked bank {bank}, got {buf.bank_id}")
    allocs_by_bank.setdefault(bank, []).append(buf)
    intervals_by_bank.setdefault(bank, []).append({
        "layer": layer, "name": name, "kind": kind,
        "local_addr": int(buf.local_addr), "local_end": int(buf.local_addr) + int(buf.size),
        "size": int(buf.size), "ep_paddr": hex(int(buf.ep_paddr)),
    })
    return buf


def _write_weight_block(raw, block, blobs: dict[str, bytes], waddrs: dict, hashes: dict,
                        prep_expert: dict) -> None:
    for idx, wn in enumerate(("Wg", "Wu", "Wd")):
        data = blobs[wn]
        if len(data) != WEIGHT_MATRIX:
            raise RuntimeError(f"bad packed size {wn}: {len(data)}")
        h = _sha(data)
        want = prep_expert["weights"][wn]["sha256"]
        if h != want:
            raise RuntimeError(f"packed hash mismatch {wn}: {h} != {want}")
        raw.dma_write(block.ep_paddr, data, offset=idx * WEIGHT_MATRIX)
        waddrs[wn] = int(block.local_addr) + idx * WEIGHT_MATRIX
        hashes[wn] = h


def setup_layer_ext(raw, root: Path, prep_manifest: dict, bank_by_core: dict[int, int], *,
                    shared_weights: dict,
                    m4_bucket: bool = True,
                    do_weight_readback: bool = True,
                    allocs_by_bank: dict,
                    intervals_by_bank: dict,
                    layer_tag: str = "L1") -> tuple[dict, dict]:
    """Setup layer weights in extended banks, scratch/descriptors in core banks."""
    t0 = time.monotonic()
    core_items: dict[int, dict] = {}
    scratch_sizes = (("x_row", 32768), ("xnative", 32768), ("S", 8192), ("Z", 8192), ("F", 32768))
    total_weight_bytes = 0
    m4_total_bytes = 0
    m4_compile_ms = 0.0
    for core in range(4):
        scratch = {}
        bufs = OrderedDict()
        for name, size in scratch_sizes:
            b = _alloc(raw, core, f"{layer_tag}_scratch_{name}", size, zero=True, layer=layer_tag,
                       kind="scratch", allocs_by_bank=allocs_by_bank, intervals_by_bank=intervals_by_bank)
            bufs[name] = b
            scratch[name] = int(b.local_addr)
        m4_buf = None
        if m4_bucket:
            m4_buf = _alloc(raw, core, f"{layer_tag}_scratch_m4_x_row", 32768, zero=True,
                            layer=layer_tag, kind="scratch", allocs_by_bank=allocs_by_bank,
                            intervals_by_bank=intervals_by_bank)
        wbank = int(bank_by_core[core])
        weights = {}
        for e in MB.FULL_RESIDENT_BY_CORE[core]:
            block = _alloc(raw, wbank, f"{layer_tag}_weights_e{e}", WEIGHT_BLOCK, zero=False,
                           layer=layer_tag, kind="weights", allocs_by_bank=allocs_by_bank,
                           intervals_by_bank=intervals_by_bank)
            wdir = root / f"experts/expert{e}/weights/packed"
            blobs = {wn: (wdir / f"{wn}.packed.bin").read_bytes() for wn in ("Wg", "Wu", "Wd")}
            waddrs: dict[str, int] = {}
            hashes: dict[str, str] = {}
            _write_weight_block(raw, block, blobs, waddrs, hashes, prep_manifest["experts"][str(e)])
            weights[e] = {"block": block, "base": int(block.local_addr), "addrs": waddrs,
                          "packed_sha256": hashes, "weight_bank": wbank}
            total_weight_bytes += WEIGHT_BLOCK
        bases = [weights[e]["base"] for e in MB.FULL_RESIDENT_BY_CORE[core]]
        if len(bases) != 64 or len(set(bases)) != 64:
            raise RuntimeError(f"core {core} ext weight bases not 64 distinct")
        for e, w in weights.items():
            for wn in ("Wg", "Wu", "Wd"):
                if int(w["addrs"][wn]) >= 0x40000000:
                    raise RuntimeError(f"ext weight local addr exceeds 30-bit slot: {w['addrs'][wn]}")
        shared_item = None
        if core == 0 and shared_weights is not None:
            sblock = _alloc(raw, wbank, f"{layer_tag}_shared_weights", WEIGHT_BLOCK, zero=False,
                            layer=layer_tag, kind="shared_weights", allocs_by_bank=allocs_by_bank,
                            intervals_by_bank=intervals_by_bank)
            saddrs: dict[str, int] = {}
            shashes: dict[str, str] = {}
            _write_weight_block(raw, sblock, shared_weights["packed"], saddrs, shashes,
                                {"weights": {wn: {"sha256": shared_weights["packed_sha256"][wn]}
                                             for wn in ("Wg", "Wu", "Wd")}})
            shared_item = {"block": sblock, "base": int(sblock.local_addr), "addrs": saddrs,
                           "packed_sha256": shashes, "weight_bank": wbank}
            total_weight_bytes += WEIGHT_BLOCK
        descriptor_bufs = {}; descriptors = {}; descriptor_meta = {}
        for e in MB.FULL_RESIDENT_BY_CORE[core]:
            img, meta = compile_full_descriptor(scratch, weights[e]["addrs"], bank=wbank, m=8)
            dsize = ((len(img) + 255) // 256) * 256
            db = _alloc(raw, core, f"{layer_tag}_desc_e{e}", dsize, zero=True, layer=layer_tag,
                        kind="descriptor", allocs_by_bank=allocs_by_bank,
                        intervals_by_bank=intervals_by_bank)
            if not MB._m4_branch_audit_ok(img, int(db.local_addr)):
                raise RuntimeError(f"branch audit fail {layer_tag} core {core} e {e} M8")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            descriptor_bufs[e] = db; descriptors[e] = _sha(img); descriptor_meta[e] = meta
        m4_descs = {}; m4_descriptors = {}; m4_descriptor_meta = {}
        if m4_bucket:
            t_m4_0 = time.monotonic()
            base_m4 = dict(scratch); base_m4["x_row"] = int(m4_buf.local_addr)
            for e in MB.FULL_RESIDENT_BY_CORE[core]:
                img_m4, meta_m4 = compile_full_descriptor(base_m4, weights[e]["addrs"], bank=wbank, m=4)
                dsize_m4 = ((len(img_m4) + 255) // 256) * 256
                db_m4 = _alloc(raw, core, f"{layer_tag}_m4_desc_e{e}", dsize_m4, zero=True,
                               layer=layer_tag, kind="m4_descriptor", allocs_by_bank=allocs_by_bank,
                               intervals_by_bank=intervals_by_bank)
                if not MB._m4_branch_audit_ok(img_m4, int(db_m4.local_addr)):
                    raise RuntimeError(f"branch audit fail {layer_tag} core {core} e {e} M4")
                raw.dma_write(db_m4.ep_paddr, img_m4)
                raw.backend.dcache_maint(db_m4.ep_paddr, len(img_m4), 2)
                m4_descs[e] = db_m4; m4_descriptors[e] = _sha(img_m4); m4_descriptor_meta[e] = meta_m4
                m4_total_bytes += len(img_m4)
            m4_compile_ms += (time.monotonic() - t_m4_0) * 1000.0
        if shared_item is not None:
            simg, smeta = compile_full_descriptor(scratch, shared_item["addrs"], bank=wbank, m=8)
            ssize = ((len(simg) + 255) // 256) * 256
            sdb = _alloc(raw, core, f"{layer_tag}_desc_shared", ssize, zero=True, layer=layer_tag,
                         kind="shared_descriptor", allocs_by_bank=allocs_by_bank,
                         intervals_by_bank=intervals_by_bank)
            if not MB._m4_branch_audit_ok(simg, int(sdb.local_addr)):
                raise RuntimeError(f"branch audit fail {layer_tag} shared")
            raw.dma_write(sdb.ep_paddr, simg)
            raw.backend.dcache_maint(sdb.ep_paddr, len(simg), 2)
            shared_item["desc_buf"] = sdb
            shared_item["descriptor_sha256"] = _sha(simg)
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
        experts_ok = matrices_ok = bad = 0
        bad_list = []
        for e in MB.ALL_EXPERTS:
            core = e // 64
            w = core_items[core]["weights"][e]
            data = raw.dma_read(w["block"].ep_paddr, WEIGHT_BLOCK)
            if len(data) != WEIGHT_BLOCK:
                raise RuntimeError(f"short ext weight readback e{e}: {len(data)}")
            e_ok = True
            for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                chunk = data[idx * WEIGHT_MATRIX:(idx + 1) * WEIGHT_MATRIX]
                if _sha(chunk) == w["packed_sha256"][wn]:
                    matrices_ok += 1
                else:
                    e_ok = False; bad_list.append({"expert": e, "matrix": wn})
            if e_ok:
                experts_ok += 1
            else:
                bad += 1
        shared_rb = None
        if core_items[0].get("shared") is not None:
            sh = core_items[0]["shared"]
            data = raw.dma_read(sh["block"].ep_paddr, WEIGHT_BLOCK)
            chunks_ok = {wn: _sha(data[idx * WEIGHT_MATRIX:(idx + 1) * WEIGHT_MATRIX]) == sh["packed_sha256"][wn]
                         for idx, wn in enumerate(("Wg", "Wu", "Wd"))}
            shared_rb = {"ok": all(chunks_ok.values()), "matrices_ok": chunks_ok,
                         "bytes_read": WEIGHT_BLOCK}
        readback = {
            "ok": bool(experts_ok == 256 and matrices_ok == 768 and not bad_list and
                       (shared_rb is None or shared_rb["ok"])),
            "experts_checked": 256, "experts_match": experts_ok,
            "matrices_checked": 768, "matrices_match": matrices_ok,
            "bytes_read": 256 * WEIGHT_BLOCK,
            "chunk_bytes": WEIGHT_MATRIX,
            "mismatch_count": bad,
            "mismatches": bad_list[:16],
            "shared_readback": shared_rb,
            "readback_ms": round((time.monotonic() - t_rb0) * 1000.0, 3),
        }
        if not readback["ok"]:
            raise RuntimeError(f"{layer_tag} ext readback mismatch: {bad_list[:4]}")
    report = {
        "layer_tag": layer_tag,
        "setup_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "alloc_ms": round(setup_alloc_ms, 3),
        "readback": readback,
        "weight_bank_by_core": {str(c): int(bank_by_core[c]) for c in range(4)},
        "resident_weight_bytes_total_including_shared": total_weight_bytes,
        "routed_weight_bytes": 256 * WEIGHT_BLOCK,
        "descriptor_count": 257,
        "m4_descriptor_count": 256 if m4_bucket else 0,
        "m4_descriptor_bytes": m4_total_bytes,
        "m4_descriptor_compile_ms": round(m4_compile_ms, 3),
        "weight_bases": {
            str(c): {str(e): hex(core_items[c]["weights"][e]["base"])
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
        "m4_descriptor_sha256": {
            str(c): dict(core_items[c]["m4"]["descriptors"]) for c in range(4)} if m4_bucket else {},
        "m4_descriptor_meta": {
            str(c): {str(e): core_items[c]["m4"]["metas"][e] for e in MB.FULL_RESIDENT_BY_CORE[c]}
            for c in range(4)} if m4_bucket else {},
        "shared_device": ({
            "core": 0, "weight_bank": int(bank_by_core[0]),
            "weight_base": hex(core_items[0]["shared"]["base"]),
            "weight_addrs": {k: hex(v) for k, v in core_items[0]["shared"]["addrs"].items()},
            "packed_sha256": core_items[0]["shared"]["packed_sha256"],
            "descriptor_local": hex(core_items[0]["shared"]["desc_buf"].local_addr),
            "descriptor_ep": hex(core_items[0]["shared"]["desc_buf"].ep_paddr),
            "descriptor_sha256": core_items[0]["shared"]["descriptor_sha256"],
            "descriptor_meta": core_items[0]["shared"]["descriptor_meta"],
        } if core_items[0].get("shared") else None),
    }
    return core_items, report


def _intervals_report(intervals_by_bank: dict) -> dict:
    rep = {}
    for bank in range(8):
        ivs = sorted(intervals_by_bank.get(bank, []), key=lambda x: x["local_addr"])
        overlaps = []
        prev_end = -1; prev_name = None
        for iv in ivs:
            if prev_end > iv["local_addr"]:
                overlaps.append({"prev": prev_name, "cur": iv["name"],
                                 "prev_end": prev_end, "cur_start": iv["local_addr"]})
            prev_end = iv["local_end"]; prev_name = iv["name"]
        max_end = max((iv["local_end"] for iv in ivs), default=0)
        rep[str(bank)] = {
            "buffer_count": len(ivs),
            "allocated_bytes": sum(iv["size"] for iv in ivs),
            "max_local_end": hex(max_end),
            "headroom_to_heap_end": HEAP_END - max_end,
            "overlap_count": len(overlaps),
            "overlaps": overlaps[:8],
            "interval_integrity_ok": bool(not overlaps and max_end <= HEAP_END),
            "layer_counts": {
                "L0": sum(1 for iv in ivs if iv["layer"] == "L0"),
                "L1": sum(1 for iv in ivs if iv["layer"] == "L1"),
            },
            "kind_counts": {},
        }
        kc = {}
        for iv in ivs:
            kc[iv["kind"]] = kc.get(iv["kind"], 0) + 1
        rep[str(bank)]["kind_counts"] = kc
    return {"banks": rep, "ok": all(v["interval_integrity_ok"] for v in rep.values())}


class DmaMonitor:
    """Wrap host eDMA read/write to detect any access overlapping weight ranges during requests."""

    def __init__(self, raw, weight_ranges: list[tuple[int, int, str]]):
        self.raw = raw
        self.ranges = sorted(weight_ranges)
        self.active = False
        self.write_events = []
        self.read_events = []
        self._orig_write = raw.dma_write
        self._orig_read = raw.dma_read

        def _overlap(ep: int, size: int) -> int:
            total = 0
            for s, e, _tag in self.ranges:
                if e <= ep or s >= ep + size:
                    continue
                total += max(0, min(e, ep + size) - max(s, ep))
            return total

        def wrapped_write(buf_or_paddr, data, *, offset=0):
            if self.active:
                ep = buf_or_paddr.ep_paddr if hasattr(buf_or_paddr, "ep_paddr") else int(buf_or_paddr)
                ep += int(offset)
                self.write_events.append({
                    "ep": int(ep), "size": len(data), "overlap_weight_bytes": _overlap(int(ep), len(data)),
                })
            return self._orig_write(buf_or_paddr, data, offset=offset)

        def wrapped_read(buf_or_paddr, size, *, offset=0):
            if self.active:
                ep = buf_or_paddr.ep_paddr if hasattr(buf_or_paddr, "ep_paddr") else int(buf_or_paddr)
                ep += int(offset)
                self.read_events.append({
                    "ep": int(ep), "size": int(size), "overlap_weight_bytes": _overlap(int(ep), int(size)),
                })
            return self._orig_read(buf_or_paddr, size, offset=offset)

        self.raw.dma_write = wrapped_write
        self.raw.dma_read = wrapped_read

    def start(self):
        self.active = True
        self.write_events = []
        self.read_events = []

    def stop(self) -> dict:
        self.active = False
        return {
            "write_calls": len(self.write_events),
            "write_bytes": sum(e["size"] for e in self.write_events),
            "write_overlap_weight_bytes": sum(e["overlap_weight_bytes"] for e in self.write_events),
            "read_calls": len(self.read_events),
            "read_bytes": sum(e["size"] for e in self.read_events),
            "read_overlap_weight_bytes": sum(e["overlap_weight_bytes"] for e in self.read_events),
        }


def _weight_ranges(core_items0: dict, core_items1: dict) -> tuple[list[tuple[int, int, str]], dict]:
    ranges = []
    seen = set()
    for label, items in (("L0", core_items0), ("L1", core_items1)):
        for c in range(4):
            for e, w in items[c]["weights"].items():
                b = w["block"]
                ep = int(b.ep_paddr)
                key = (label, e)
                if ep in seen:
                    raise RuntimeError(f"duplicate weight ep_paddr {hex(ep)}")
                seen.add(ep)
                ranges.append((ep, ep + WEIGHT_BLOCK, f"{label}_e{e}_bank{w.get('weight_bank', b.bank_id)}"))
            if items[c].get("shared") is not None:
                b = items[c]["shared"]["block"]
                ep = int(b.ep_paddr)
                if ep in seen:
                    raise RuntimeError(f"duplicate shared weight ep_paddr {hex(ep)}")
                seen.add(ep)
                ranges.append((ep, ep + WEIGHT_BLOCK, f"{label}_shared_core{c}"))
    return sorted(ranges), {
        "weight_blocks": len(ranges),
        "routed_experts": 512,
        "routed_expert_weight_bytes": 512 * WEIGHT_BLOCK,
        "shared_weight_blocks": len(ranges) - 512,
        "total_weight_bytes": len(ranges) * WEIGHT_BLOCK,
        "unique_ep_paddr_count": len(seen),
    }


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-eight-bank-two-layer-full-residency-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device,
        "placement": {"L0_weight_banks": {str(k): v for k, v in EXPERT_CORE_BANKS.items()},
                      "L1_weight_banks": {str(k): v for k, v in LAYER1_BANKS.items()}},
    }
    raw = None
    allocs_by_bank: dict[int, list] = {b: [] for b in range(8)}
    intervals_by_bank: dict[int, list] = {b: [] for b in range(8)}
    used_all_banks0 = None
    try:
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4
        prep0 = json.loads(STAGE0_MANIFEST.read_text())
        prep1 = json.loads((ROOT1 / "prepare_manifest.json").read_text())
        sw0 = SL.load_shared_weights(ROOT0)
        sw1 = SL.load_shared_weights(ROOT1)
        W0, _ = MB._load_router_weight(ROOT0)
        W1, _ = MB._load_router_weight(ROOT1)
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="two_layer_ext")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        used_all_banks0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before run")

        # Layer 0 in core banks 0-3, using existing validated setup but tracking all 8 banks.
        t0 = time.monotonic()
        core_items0, allocs0, setup0 = MB.setup_resident_session(
            raw, ROOT0, prep0, do_weight_readback=True, shared_weights=sw0,
            m4_bucket=True, chain_setup=False, allocs_ext=allocs_by_bank)
        # Record layer-0 intervals from returned core_items0 (all buffers also tracked in allocs_by_bank).
        _record_core_items(core_items0, intervals_by_bank, layer="L0")
        result["setup_layer0_ms_wall"] = round((time.monotonic() - t0) * 1000.0, 3)
        result["setup_layer0"] = setup0
        if not setup0.get("readback") or not setup0["readback"].get("ok"):
            raise RuntimeError("layer0 weight readback failed")
        print(f"[two-layer] layer0 setup ok in {result['setup_layer0_ms_wall']} ms "
              f"readback={setup0['readback']['experts_match']}/256", flush=True)

        # Layer 1 in extended banks 4-7, scratch/descriptors in core banks 0-3.
        t1 = time.monotonic()
        # Keep allocs_by_bank from layer0; layer1 appends to actual banks (core or ext).
        core_items1, setup1 = setup_layer_ext(
            raw, ROOT1, prep1, LAYER1_BANKS, shared_weights=sw1, m4_bucket=True,
            do_weight_readback=True, allocs_by_bank=allocs_by_bank,
            intervals_by_bank=intervals_by_bank, layer_tag="L1")
        result["setup_layer1_ms_wall"] = round((time.monotonic() - t1) * 1000.0, 3)
        result["setup_layer1"] = setup1
        if not setup1.get("readback") or not setup1["readback"].get("ok"):
            raise RuntimeError("layer1 ext weight readback failed")
        print(f"[two-layer] layer1 ext setup ok in {result['setup_layer1_ms_wall']} ms "
              f"readback={setup1['readback']['experts_match']}/256", flush=True)

        ping_both = raw.ping()
        result["raw_ping_after_both_setup"] = ping_both
        result["bank_stats_after_both_setup"] = _decode_ping(ping_both)
        result["used_delta_bytes_bank"] = {
            str(b): (int(ping_both["dram_banks"][b]["used_bytes"]) >> 32) - used_all_banks0[b]
            for b in range(8)
        }
        intervals = _intervals_report(intervals_by_bank)
        result["combined_intervals"] = intervals
        if not intervals["ok"]:
            raise RuntimeError(f"combined interval check failed: {intervals}")
        # Verify 512 routed expert weight blocks + distinct physical addresses.
        weight_ep = set()
        layer_expert_sets = {}
        for label, items in (("L0", core_items0), ("L1", core_items1)):
            ids = []
            for c in range(4):
                for e in MB.FULL_RESIDENT_BY_CORE[c]:
                    w = items[c]["weights"][e]
                    ep = int(w["block"].ep_paddr)
                    if ep in weight_ep:
                        raise RuntimeError(f"duplicate expert weight ep {hex(ep)}")
                    weight_ep.add(ep)
                    ids.append(int(e))
            layerset = sorted(ids)
            if layerset != list(range(256)):
                raise RuntimeError(f"{label} expert IDs incomplete: {len(layerset)}")
            layer_expert_sets[label] = layerset
        result["resident_experts"] = {
            "L0_count": len(layer_expert_sets["L0"]),
            "L1_count": len(layer_expert_sets["L1"]),
            "total": len(layer_expert_sets["L0"]) + len(layer_expert_sets["L1"]),
            "all_256_each": True,
            "unique_weight_blocks": len(weight_ep),
            "L0_weight_banks": {str(c): int(core_items0[c]["weights"][MB.FULL_RESIDENT_BY_CORE[c][0]]["block"].bank_id) for c in range(4)},
            "L1_weight_banks": {str(c): int(core_items1[c]["weights"][MB.FULL_RESIDENT_BY_CORE[c][0]]["block"].bank_id) for c in range(4)},
        }
        result["weight_integrity"] = {
            "L0_readback": setup0["readback"],
            "L1_ext_readback": setup1["readback"],
            "total_routed_experts_verified": 512,
            "total_routed_weight_bytes_verified": 512 * WEIGHT_BLOCK,
            "total_routed_matrices_verified": 1536,
        }
        result["weight_dma_expected_zero"] = True

        # Build request sequence; monitor all host eDMA accesses against weight ranges.
        weight_ranges, wr_info = _weight_ranges(core_items0, core_items1)
        result["weight_ranges"] = wr_info
        monitor = DmaMonitor(raw, weight_ranges)
        budget = json.loads((ROOT1 / "budget/frozen_budget.json").read_text())
        token_source = MC.SubmissionTokenSource()
        route_cache = {}
        def get_route(root: Path, rid: str):
            key = (str(root), rid)
            if key not in route_cache:
                route_cache[key] = SL._load_sublayer_route(root, rid)
            return route_cache[key]

        requests = []
        task_records_path = out / "task_records.jsonl"
        task_fh = task_records_path.open("w", encoding="utf-8")
        def run_one(layer: str, rid: str, variant: str, cycle: int, seq: int):
            root = ROOT0 if layer == "L0" else ROOT1
            items = core_items0 if layer == "L0" else core_items1
            sw = sw0 if layer == "L0" else sw1
            W = W0 if layer == "L0" else W1
            route = get_route(root, rid)
            ctx = {
                "session_id": "eight_bank_two_layer_full", "request_id": f"s{seq:02d}_{layer}_{rid}_{variant}",
                "route": rid, "layer": 0 if layer == "L0" else 1,
                "group": f"cycle_{cycle}", "arm_id": "B", "arm": "m4_bucket", "variant": variant,
            }
            monitor.start()
            tw0 = time.monotonic()
            rec = SL.execute_sublayer_request(
                raw, items, sw, W, route, variant, budget, ctx, out,
                timeout_ms=timeout_ms, completion_mode="token", token_source=token_source,
                save_arrays_dir=None, m4_bucket=True, chain_mode=False)
            wall_ms = (time.monotonic() - tw0) * 1000.0
            dma = monitor.stop()
            if dma["write_overlap_weight_bytes"] != 0 or dma["read_overlap_weight_bytes"] != 0:
                raise RuntimeError(f"weight DMA overlap during request {ctx['request_id']}: {dma}")
            clean = SL._strip_records(rec)
            clean.update({
                "layer_label": layer, "cycle": cycle, "sequence_index": seq,
                "variant": variant, "route": rid,
                "weight_dma_monitor": dma,
                "weight_dma_bytes_during_request": dma["write_overlap_weight_bytes"],
                "weight_dma_zero_verified": bool(dma["write_overlap_weight_bytes"] == 0 and
                                                 dma["read_overlap_weight_bytes"] == 0),
                "wall_ms": round(wall_ms, 4),
                "verification_ok": bool(rec.get("verification", {}).get("ok")),
            })
            for r in rec.get("records", []):
                row = dict(r)
                row["layer_label"] = layer
                row["cycle"] = cycle
                row["sequence_index"] = seq
                MB._append_jsonl(task_fh, row)
            requests.append(clean)
            print(f"[two-layer] {ctx['request_id']}: total_ms={rec['total_ms']:.3f} "
                  f"ok={clean['verification_ok']} weight_dma={dma['write_overlap_weight_bytes']}", flush=True)
            return clean

        seq = 0
        # 1) Alternating single-layer requests across every T window (same doc, both layers).
        for T in (1, 8, 16, 32, 128):
            rid = f"encyclopedia_dev_T{T}"
            run_one("L0", rid, "mixed_cpu_shared", 0, seq); seq += 1
            run_one("L1", rid, "mixed_cpu_shared", 0, seq); seq += 1
        # 2) Continuous two-layer sequence, two cycles of T32 then T128.
        for cycle in range(2):
            for T in (32, 128):
                rid = f"encyclopedia_dev_T{T}"
                run_one("L0", rid, "mixed_cpu_shared", cycle, seq); seq += 1
                run_one("L1", rid, "mixed_cpu_shared", cycle, seq); seq += 1
        # 3) Device-shared branch for both layers (validates layer1 shared weights in bank4 path3).
        for T in (8, 32):
            rid = f"encyclopedia_dev_T{T}"
            run_one("L0", rid, "device_shared", 3, seq); seq += 1
            run_one("L1", rid, "device_shared", 3, seq); seq += 1
        task_fh.close()
        result["requests"] = requests
        result["request_summary"] = {
            "total_requests": len(requests),
            "all_ok": all(r.get("ok") for r in requests),
            "all_verification_ok": all(r.get("verification_ok") for r in requests),
            "all_weight_dma_zero": all(r.get("weight_dma_zero_verified") for r in requests),
            "weight_dma_write_overlap_bytes_total": sum(
                int(r["weight_dma_monitor"]["write_overlap_weight_bytes"]) for r in requests),
            "weight_dma_read_overlap_bytes_total": sum(
                int(r["weight_dma_monitor"]["read_overlap_weight_bytes"]) for r in requests),
            "by_layer": {
                lay: {
                    "count": sum(1 for r in requests if r["layer_label"] == lay),
                    "all_ok": all(r.get("ok") and r.get("verification_ok") for r in requests
                                  if r["layer_label"] == lay),
                } for lay in ("L0", "L1")
            },
            "variants": sorted({r["variant"] for r in requests}),
            "routes": sorted({r["route"] for r in requests}),
            "Y_sha256": {r["request_id"]: r.get("Y_sha256") for r in requests},
        }
        result["ok"] = bool(
            intervals["ok"] and result["request_summary"]["all_ok"] and
            result["request_summary"]["all_verification_ok"] and
            result["request_summary"]["all_weight_dma_zero"] and
            result["request_summary"]["weight_dma_write_overlap_bytes_total"] == 0 and
            result["request_summary"]["weight_dma_read_overlap_bytes_total"] == 0
        )
        if not result["ok"]:
            result["failure_class"] = result.get("failure_class") or "verification"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            free_errors = []
            # Free per bank in reverse allocation order.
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
                if used_all_banks0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used_all_banks0[b]
                        for b in range(8)
                    }
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc)
                result["leak_ok"] = False
                result["err_event_zero"] = False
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
        "resident_experts": result.get("resident_experts"),
        "setup_layer0_ms": result.get("setup_layer0_ms_wall"),
        "setup_layer1_ms": result.get("setup_layer1_ms_wall"),
        "request_summary": result.get("request_summary"),
        "leak_ok": result.get("leak_ok"),
        "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def _record_core_items(items: dict, intervals_by_bank: dict, *, layer: str) -> None:
    """Add interval records for an already-built core_items structure."""
    for c in range(4):
        it = items[c]
        bank = int(it["bufs"]["x_row"].bank_id)
        def add(name, buf, kind):
            intervals_by_bank.setdefault(bank, []).append({
                "layer": layer, "name": name, "kind": kind,
                "local_addr": int(buf.local_addr), "local_end": int(buf.local_addr) + int(buf.size),
                "size": int(buf.size), "ep_paddr": hex(int(buf.ep_paddr)),
            })
        for name, buf in it["bufs"].items():
            add(f"{layer}_scratch_{name}", buf, "scratch")
        if "m4" in it:
            add(f"{layer}_scratch_m4_x_row", it["m4"]["buf"], "scratch")
        for e, w in it["weights"].items():
            wb = int(w["block"].bank_id)
            intervals_by_bank.setdefault(wb, []).append({
                "layer": layer, "name": f"{layer}_weights_e{e}", "kind": "weights",
                "local_addr": int(w["block"].local_addr),
                "local_end": int(w["block"].local_addr) + int(w["block"].size),
                "size": int(w["block"].size), "ep_paddr": hex(int(w["block"].ep_paddr)),
            })
        for e, db in it["desc_bufs"].items():
            add(f"{layer}_desc_e{e}", db, "descriptor")
        for e, db in it.get("m4", {}).get("descs", {}).items():
            add(f"{layer}_m4_desc_e{e}", db, "m4_descriptor")
        if it.get("shared"):
            sh = it["shared"]
            wb = int(sh["block"].bank_id)
            intervals_by_bank.setdefault(wb, []).append({
                "layer": layer, "name": f"{layer}_shared_weights", "kind": "shared_weights",
                "local_addr": int(sh["block"].local_addr),
                "local_end": int(sh["block"].local_addr) + int(sh["block"].size),
                "size": int(sh["block"].size), "ep_paddr": hex(int(sh["block"].ep_paddr)),
            })
            add(f"{layer}_desc_shared", sh["desc_buf"], "shared_descriptor")


def plan_only() -> dict:
    scratch = {"x_row": 0x10000000, "xnative": 0x10008000, "S": 0x10010000,
               "Z": 0x10012000, "F": 0x10014000}
    w_slot = {"Wg": 0x141a400, "Wu": 0x161a600, "Wd": 0x181a800}
    out = {"schema": "rk1828-eight-bank-two-layer-plan-v1",
           "layer0_weight_banks": {str(k): v for k, v in EXPERT_CORE_BANKS.items()},
           "layer1_weight_banks": {str(k): v for k, v in LAYER1_BANKS.items()},
           "descriptors": {}}
    for m in (8, 4):
        img, meta = compile_full_descriptor(scratch, w_slot, bank=4, m=m)
        out["descriptors"][f"M{m}_ext_bank4"] = {
            "bytes": len(img), "sha256": _sha(img), "op_count": meta["op_count"],
            "branch_audit_at_slot_local": MB._m4_branch_audit_ok(img, 0x141a400),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-8BANK two-layer full residency")
    ap.add_argument("--timeout-ms", type=int, default=4000)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    if a.plan_only:
        print(json.dumps(plan_only(), indent=2))
        return 0
    if a.out_dir is None:
        ap.error("--out-dir required unless --plan-only")
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device, a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
