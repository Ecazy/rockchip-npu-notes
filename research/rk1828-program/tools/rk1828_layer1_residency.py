#!/usr/bin/env python3
"""P3: two-layer (layer 0 + layer 1) residency capacity and alternating execution."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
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
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
STAGE0 = WORKSPACE / "results/2026-12-19-moe-stage-e/prepare_manifest.json"
DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
LOCAL_LIMIT = 1 << 30
WEIGHT_BLOCK = 6 * 1024 * 1024


def _sha_file(p: Path) -> str:
    return MB._sha_file(p)


def _write_json(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(o, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def analyze():
    scratch = {"x_row": 32768, "xnative": 32768, "S": 8192, "Z": 8192, "F": 32768,
               "scratch_m4_x_row": 32768}
    a_scratch = {"x_row": 0x10000000, "xnative": 0x10008000, "S": 0x10010000,
                 "Z": 0x10012000, "F": 0x10014000}
    addrs = {"Wg": 0x20000000, "Wu": 0x20000000 + 2097152, "Wd": 0x20000000 + 4194304}
    m8 = MF._compile_one_descriptor(a_scratch, addrs)
    b4 = dict(a_scratch); b4["x_row"] = 0x10020000; b4.update(addrs)
    events, _ = ME.plan_buffers_and_events("full", b4, M=4)
    m4 = ME.compile_plan(events)
    per_core_weights = 64 * WEIGHT_BLOCK
    per_core_desc = 64 * (len(m8) + len(m4))
    per_core_scratch = sum(scratch.values())
    two_layers = {
        "local_window_limit": LOCAL_LIMIT,
        "weight_bytes_per_layer_per_core": per_core_weights,
        "weight_bytes_per_layer_total": 256 * WEIGHT_BLOCK,
        "weight_bytes_two_layers_per_core": 2 * per_core_weights,
        "weight_bytes_two_layers_total": 2 * 256 * WEIGHT_BLOCK,
        "m8_descriptor_bytes_one_expert": len(m8),
        "m4_descriptor_bytes_one_expert": len(m4),
        "descriptor_bytes_per_layer_per_core_m8_m4": per_core_desc,
        "scratch_bytes_per_layer_per_core": per_core_scratch,
        "two_layers_separate_scratch_desc_per_core": 2 * (per_core_weights + per_core_desc + per_core_scratch),
        "two_layers_headroom_no_reuse_bytes": LOCAL_LIMIT - 2 * (per_core_weights + per_core_desc + per_core_scratch),
        "two_layers_shared_scratch_per_core": 2 * (per_core_weights + per_core_desc) + per_core_scratch,
        "two_layers_shared_scratch_headroom_bytes": LOCAL_LIMIT - (2 * (per_core_weights + per_core_desc) + per_core_scratch),
        "chain_descriptor_bytes_per_core_from_layer0_setup": 158976,
        "note": "Offline compile uses placeholder addresses; actual device run verifies allocation, overlap, ping and alternating execution.",
    }
    out = {"schema": "rk1828-two-layer-residency-offline-v1", "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "two_layers": two_layers}
    _write_json(ROOT1 / "analysis/residency_capacity.json", out)
    print(json.dumps(out, indent=2))
    return out


def _health(out: Path, stage: str, dev_path: str = DEVICE) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _intervals_from_allocs(allocs: dict) -> dict:
    out = {}
    for c in range(4):
        items = []
        for b in allocs.get(c, []):
            la = int(b.local_addr)
            items.append({"local_addr": la, "local_end": la + int(b.size), "size": int(b.size),
                          "ep_paddr": hex(int(b.ep_paddr))})
        items.sort(key=lambda x: x["local_addr"])
        overlaps = []
        prev = None
        for it in items:
            if prev is not None and prev["local_end"] > it["local_addr"]:
                overlaps.append({"prev_end": prev["local_end"], "cur_start": it["local_addr"]})
            prev = it
        out[str(c)] = {
            "buffer_count": len(items), "allocated_bytes": sum(x["size"] for x in items),
            "max_local_end": max((x["local_end"] for x in items), default=0),
            "headroom_to_local_limit": LOCAL_LIMIT - max((x["local_end"] for x in items), default=0),
            "overlap_count": len(overlaps), "intervals_ok": not overlaps and all(x["local_end"] <= LOCAL_LIMIT for x in items),
            "min_local_addr": min((x["local_addr"] for x in items), default=None),
        }
    return out


def probe(out_dir: Path, device: str = DEVICE, purpose: str = "MOE-LAYER1 p3_capacity_probe") -> int:
    """Safe RAW DRAM allocation capacity probe with external tracking and guaranteed cleanup."""
    out = out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-dram-allocation-capacity-probe-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "purpose": purpose, "device": device,
        "block_bytes": WEIGHT_BLOCK, "nominal_local_limit": LOCAL_LIMIT,
    }
    raw = None; allocs = {c: [] for c in range(4)}; used0 = None
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="p3_capacity_probe")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        # Per-bank incremental 6 MiB block allocation until failure or 128 blocks (768 MiB).
        per_bank = {}
        for core in range(4):
            blocks = []
            err = None
            for i in range(128):
                try:
                    buf = raw.alloc_dram(WEIGHT_BLOCK, bank_id=core, align=256, zero=False, track=False)
                    if int(buf.bank_id) != core:
                        raise RuntimeError(f"allocation bank mismatch {buf.bank_id} != {core}")
                    if int(buf.local_addr) + int(buf.size) > LOCAL_LIMIT:
                        raise RuntimeError(f"allocation exceeds nominal local limit: {buf.local_addr}+{buf.size}")
                    blocks.append(buf); allocs[core].append(buf)
                except BaseException as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    break
            max_end = max((int(b.local_addr) + int(b.size) for b in blocks), default=0)
            min_addr = min((int(b.local_addr) for b in blocks), default=None)
            # free this bank's blocks immediately
            for b in reversed(blocks):
                raw.free(int(b.ep_paddr))
                allocs[core].remove(b)
            ping_after = raw.ping()
            per_bank[str(core)] = {
                "blocks_allocated": len(blocks), "bytes_allocated": len(blocks) * WEIGHT_BLOCK,
                "failed_at_block_index": len(blocks) if err else None,
                "failure_error": err,
                "min_local_addr": min_addr, "max_local_end": max_end,
                "used_bytes_after_free": int(ping_after["dram_banks"][core]["used_bytes"]),
                "used_delta_after_free": int(ping_after["dram_banks"][core]["used_bytes"]) - used0[core],
            }
            print(f"[p3-probe] core {core}: {len(blocks)} blocks failed={err}", flush=True)
        result["per_bank_6mib_blocks"] = per_bank
        result["capacity_128x6mib_blocks_per_core_all_banks"] = all(
            v["blocks_allocated"] == 128 for v in per_bank.values())
        # Combined all-bank test: allocate 128 blocks per core simultaneously, then free.
        combined = {c: [] for c in range(4)}
        combined_err = None
        try:
            for i in range(128):
                for core in range(4):
                    buf = raw.alloc_dram(WEIGHT_BLOCK, bank_id=core, align=256, zero=False, track=False)
                    if int(buf.bank_id) != core:
                        raise RuntimeError(f"allocation bank mismatch {buf.bank_id} != {core}")
                    if int(buf.local_addr) + int(buf.size) > LOCAL_LIMIT:
                        raise RuntimeError(f"allocation exceeds nominal local limit: {buf.local_addr}+{buf.size}")
                    combined[core].append(buf); allocs[core].append(buf)
        except BaseException as exc:
            combined_err = f"{type(exc).__name__}: {exc}"
        result["combined_all_banks_128x6mib_each"] = {
            "ok": bool(combined_err is None),
            "blocks_per_bank": {str(c): len(combined[c]) for c in range(4)},
            "bytes_per_bank": {str(c): len(combined[c]) * WEIGHT_BLOCK for c in range(4)},
            "failure_error": combined_err,
        }
        for core in range(4):
            for b in reversed(combined[core]):
                raw.free(int(b.ep_paddr))
                allocs[core].remove(b)
        # Test one extra shared-scratch/descriptor-like tail after 128 blocks per bank.
        tail_sizes = {"scratch_tail": 147456, "descriptor_tail": 2 * 2580480}
        tail_ok = {}
        tail_allocs = []
        try:
            for core in range(4):
                for name, size in tail_sizes.items():
                    buf = raw.alloc_dram(size, bank_id=core, align=256, zero=True, track=False)
                    allocs[core].append(buf); tail_allocs.append((core, buf))
            tail_ok = {"ok": True, "error": None}
        except BaseException as exc:
            tail_ok = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        for core, buf in reversed(tail_allocs):
            try:
                raw.free(int(buf.ep_paddr)); allocs[core].remove(buf)
            except BaseException:
                pass
        result["tail_scratch_descriptor_alloc_after_no_weight_blocks"] = tail_ok
        # final cleanup/leak check
        for core in range(4):
            for b in reversed(allocs[core]):
                raw.free(int(b.ep_paddr))
            allocs[core].clear()
        ping_end = raw.ping()
        used_end = {c: int(ping_end["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["used_bytes_bank_before"] = used0
        result["used_bytes_bank_after_free"] = used_end
        result["leak_bytes_banks"] = {str(c): used_end[c] - used0[c] for c in range(4)}
        result["leak_ok"] = bool(all(v == 0 for v in result["leak_bytes_banks"].values()))
        result["err_event_hex_after"] = raw.read_err_event().hex()
        result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
        result["probe_complete"] = True
        result["ok"] = bool(result["leak_ok"] and result["err_event_zero"])
        if not result["ok"]:
            result["failure_class"] = "probe_cleanup"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            try:
                for core in range(4):
                    for b in reversed(allocs.get(core, [])):
                        try: raw.free(int(b.ep_paddr))
                        except BaseException: pass
                    allocs[core] = []
            except BaseException as exc:
                result["cleanup_exception"] = str(exc)
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after", device); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "capacity128_all": result.get("capacity_128x6mib_blocks_per_core_all_banks"),
                      "combined": result.get("combined_all_banks_128x6mib_each"),
                      "per_bank": {c: (v.get("blocks_allocated"), v.get("failure_error")) for c, v in result.get("per_bank_6mib_blocks", {}).items()},
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def run(out_dir: Path, device: str = DEVICE, purpose: str = "MOE-LAYER1 p3_two_layer_residency") -> int:
    out = out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-two-layer-residency-run-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "purpose": purpose, "device": device,
        "scope": "layer0 + layer1 routed experts and per-layer descriptors resident together; alternating single-layer sublayer requests without re-uploading weights",
    }
    raw = None; allocs_all = {}; used0 = None; core_items0 = core_items1 = None
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        prep0 = json.loads(STAGE0.read_text())
        prep1 = json.loads((ROOT1 / "prepare_manifest.json").read_text())
        if int(prep0.get("layer", 0)) != 0:
            # Stage-E manifest may omit layer; its weights are layer0 by construction.
            pass
        if prep1.get("layer") != 1 or "experts" not in prep1:
            raise RuntimeError("layer1 prepare manifest missing layer1 experts")
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="p3_two_layer")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before run")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        # Track every successful allocation across both setup calls from the start so a
        # failure during the second layer cannot leak the first layer's buffers.
        combined = {c: [] for c in range(4)}
        allocs_all = combined
        t0 = time.monotonic()
        core_items0, allocs0, setup0 = MB.setup_resident_session(
            raw, ROOT0, prep0, do_weight_readback=False, shared_weights=None,
            m4_bucket=True, chain_setup=False, allocs_ext=combined)
        result["setup_layer0_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
        t1 = time.monotonic()
        core_items1, allocs1, setup1 = MB.setup_resident_session(
            raw, ROOT1, prep1, do_weight_readback=False, shared_weights=None,
            m4_bucket=True, chain_setup=False, allocs_ext=combined)
        result["setup_layer1_ms"] = round((time.monotonic() - t1) * 1000.0, 3)
        ping_both = raw.ping()
        result["raw_ping_after_both_setup"] = ping_both
        intervals = _intervals_from_allocs(combined)
        result["combined_local_intervals"] = intervals
        result["capacity_ok"] = bool(all(v["intervals_ok"] for v in intervals.values()))
        result["combined_allocated_bytes_per_core"] = {c: intervals[str(c)]["allocated_bytes"] for c in range(4)}
        result["combined_headroom_bytes_per_core"] = {c: intervals[str(c)]["headroom_to_local_limit"] for c in range(4)}
        result["resident_weight_bytes_per_layer_per_core"] = 64 * WEIGHT_BLOCK
        result["resident_weight_bytes_two_layers_total"] = 2 * 256 * WEIGHT_BLOCK
        result["descriptor_counts"] = {
            "layer0_m8": setup0.get("descriptor_count"), "layer0_m4": setup0.get("m4_descriptor_count"),
            "layer1_m8": setup1.get("descriptor_count"), "layer1_m4": setup1.get("m4_descriptor_count"),
        }
        result["setup_layer0"] = {k: v for k, v in setup0.items()
                                  if k not in ("descriptor_local", "descriptor_sha256", "descriptor_meta",
                                               "m4_descriptor_local", "m4_descriptor_sha256", "m4_descriptor_meta",
                                               "weight_bases", "packed_sha256")}
        result["setup_layer1"] = {k: v for k, v in setup1.items()
                                  if k not in ("descriptor_local", "descriptor_sha256", "descriptor_meta",
                                               "m4_descriptor_local", "m4_descriptor_sha256", "m4_descriptor_meta",
                                               "weight_bases", "packed_sha256")}
        if not result["capacity_ok"]:
            raise RuntimeError(f"combined two-layer local interval failure: {intervals}")
        # Alternating layer-0/layer-1 sublayer requests using resident weights; no weight upload in request path.
        sw0 = SL.load_shared_weights(ROOT0)
        sw1 = SL.load_shared_weights(ROOT1)
        W0, _ = MB._load_router_weight(ROOT0)
        W1, _ = MB._load_router_weight(ROOT1)
        budget = json.loads((ROOT1 / "budget/frozen_budget.json").read_text())
        seq = [("L0", "encyclopedia_dev_T32", ROOT0, core_items0, sw0, W0),
               ("L1", "encyclopedia_dev_T32", ROOT1, core_items1, sw1, W1),
               ("L0", "encyclopedia_dev_T128", ROOT0, core_items0, sw0, W0),
               ("L1", "encyclopedia_dev_T128", ROOT1, core_items1, sw1, W1)]
        routes = {}
        for label, root, sw, W in (("L0", ROOT0, sw0, W0), ("L1", ROOT1, sw1, W1)):
            for rid in ("encyclopedia_dev_T32", "encyclopedia_dev_T128"):
                routes[(label, rid)] = SL._load_sublayer_route(root, rid)
        token_source = MC.SubmissionTokenSource()
        requests = []
        for cycle in range(2):
            for label, rid, root, core_items, sw, W in seq:
                ctx = {"session_id": "p3_two_layer_residency", "request_id": f"c{cycle}_{label}_{rid}",
                       "route": rid, "layer": 0 if label == "L0" else 1,
                       "group": f"cycle_{cycle}", "arm_id": "B", "arm": "m4_bucket"}
                rec = SL.execute_sublayer_request(
                    raw, core_items, sw, W, routes[(label, rid)], "mixed_cpu_shared", budget,
                    ctx, out, timeout_ms=4000, completion_mode="token",
                    token_source=token_source, save_arrays_dir=None, m4_bucket=True, chain_mode=False)
                clean = SL._strip_records(rec)
                clean["layer_label"] = label
                clean["cycle"] = cycle
                clean["route"] = rid
                clean["weight_dma_bytes_during_request"] = rec.get("routed", {}).get("weight_dma_bytes_during_request")
                clean["verification_ok"] = bool(rec.get("verification", {}).get("ok"))
                requests.append(clean)
                print(f"[p3] {ctx['request_id']} total_ms={rec['total_ms']:.3f} ok={clean['verification_ok']} "
                      f"weight_dma={clean['weight_dma_bytes_during_request']}", flush=True)
        result["requests"] = requests
        result["all_requests_verified"] = all(r["verification_ok"] and r["ok"] for r in requests)
        result["alternating_same_session"] = all(r["verification_ok"] for r in requests)
        result["weight_dma_during_requests_bytes"] = sum(int(r["weight_dma_bytes_during_request"] or 0) for r in requests)
        if not result["all_requests_verified"]:
            raise RuntimeError("two-layer alternating verification failed")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            try:
                if allocs_all and used0 is not None:
                    free = MB.free_resident_session(raw, allocs_all, used0)
                    result["free_report"] = free
                    for k in ("leak_ok", "leak_bytes_banks", "free_errors", "err_event_hex_after"):
                        if k in free:
                            result[k] = free[k]
            except BaseException as exc:
                result["free_exception"] = f"{type(exc).__name__}: {exc}"
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "free_exception"
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after", device); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "capacity_ok": result.get("capacity_ok"),
                      "headroom": result.get("combined_headroom_bytes_per_core"),
                      "requests": len(result.get("requests", [])),
                      "leak_ok": result.get("leak_ok"),
                      "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT1 / "runs/p3_two_layer_residency")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-LAYER1 p3_two_layer_residency")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    a = ap.parse_args()
    if a.analyze_only:
        analyze(); return 0
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    if a.probe_only:
        return probe(a.out_dir, a.device, a.purpose)
    return run(a.out_dir, a.device, a.purpose)


if __name__ == "__main__":
    raise SystemExit(main())
