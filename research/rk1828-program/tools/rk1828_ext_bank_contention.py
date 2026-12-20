#!/usr/bin/env python3
"""Quantify multi-core / multi-bank contention for extended-bank CNA full-plan reads."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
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
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_two_layer_ext_bank as TLE  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
L1_ROOT = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M = 8
HIDDEN = 2048
INTER = 512
WEIGHT_MATRIX = 2 * 1024 * 1024
WEIGHT_BLOCK = 6 * 1024 * 1024
ATOL = 0.01
RTOL = 0.01
REPS = 6


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _refs() -> dict:
    x8 = np.load(L1_ROOT / "p1_validation/single_expert/expert0_T8_input.npy")
    G = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_G.npy").astype(np.float32)
    Z = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_Z.npy").astype(np.float32)
    F = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_F.npy").astype(np.float32)
    return {"x8": x8, "G": G, "S": MR.silu_fp32(G), "Z": Z, "F": F}


def _stats(vals: list[float]) -> dict:
    xs = sorted(float(v) for v in vals)
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs),
            "mean": round(statistics.fmean(xs), 4), "max": xs[-1], "samples": xs}


def _build_mode_specs() -> list[dict]:
    return [
        {"name": "one_core_bank4", "active": [0], "banks": {0: 4}, "ext": True},
        {"name": "one_core_local_0", "active": [0], "banks": {0: 0}, "ext": False},
        {"name": "two_cores_same_bank4", "active": [0, 1], "banks": {0: 4, 1: 4}, "ext": True},
        {"name": "two_cores_distinct_4_5", "active": [0, 1], "banks": {0: 4, 1: 5}, "ext": True},
        {"name": "four_cores_same_bank4", "active": [0, 1, 2, 3], "banks": {0: 4, 1: 4, 2: 4, 3: 4}, "ext": True},
        {"name": "four_cores_split_2x2_4_5", "active": [0, 1, 2, 3], "banks": {0: 4, 1: 4, 2: 5, 3: 5}, "ext": True},
        {"name": "four_cores_distinct_4_7", "active": [0, 1, 2, 3], "banks": {0: 4, 1: 5, 2: 6, 3: 7}, "ext": True},
        {"name": "four_cores_local_0_3", "active": [0, 1, 2, 3], "banks": {0: 0, 1: 1, 2: 2, 3: 3}, "ext": False},
        {"name": "one_core_bank4_repeat_after_4core", "active": [0], "banks": {0: 4}, "ext": True},
    ]


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-ext-bank-contention-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "reps": REPS, "warmup": 1,
        "atol": ATOL, "rtol": RTOL,
    }
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        ref = _refs(); x8 = ref["x8"]
        blobs = {w: (L1_ROOT / f"experts/expert0/weights/packed/{w}.packed.bin").read_bytes()
                 for w in ("Wg", "Wu", "Wd")}
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_contention")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = TLE._decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}

        def alloc(size: int, bank: int, *, zero: bool = True):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {b.bank_id} != {bank}")
            live.append(b)
            return b

        # Same expert-0 weights in banks 0..7 (local baseline + extended banks).
        wblocks = {}
        for bank in range(8):
            block = alloc(WEIGHT_BLOCK, bank, zero=False)
            for idx, w in enumerate(("Wg", "Wu", "Wd")):
                raw.dma_write(block.ep_paddr, blobs[w], offset=idx * WEIGHT_MATRIX)
            wblocks[bank] = {
                "block": block,
                "addrs": {w: int(block.local_addr) + idx * WEIGHT_MATRIX
                          for idx, w in enumerate(("Wg", "Wu", "Wd"))},
                "local": hex(int(block.local_addr)),
                "ep": hex(int(block.ep_paddr)),
            }
        # Per-core scratch in core bank c.
        core_bufs = {}
        for c in range(4):
            sb = {
                "x_row": alloc(M * HIDDEN * 2, c, zero=True),
                "xnative": alloc(M * HIDDEN * 2, c, zero=True),
                "S": alloc(M * INTER * 2, c, zero=True),
                "Z": alloc(M * INTER * 2, c, zero=True),
                "F": alloc(M * HIDDEN * 2, c, zero=True),
            }
            raw.dma_write(sb["x_row"].ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())
            core_bufs[c] = sb
        result["layout"] = {
            "weight_blocks": {str(b): {"local": v["local"], "ep": v["ep"], "addrs": {k: hex(x) for k, x in v["addrs"].items()}}
                              for b, v in wblocks.items()},
            "core_buffers": {str(c): {k: {"local": hex(int(v.local_addr)), "ep": hex(int(v.ep_paddr))}
                                      for k, v in sb.items()} for c, sb in core_bufs.items()},
        }

        # Build descriptors per mode/core.
        modes = _build_mode_specs()
        mode_descs = {}
        for mode in modes:
            d = {}
            for c in mode["active"]:
                wbank = int(mode["banks"][c])
                base = {
                    "x_row": int(core_bufs[c]["x_row"].local_addr),
                    "xnative": int(core_bufs[c]["xnative"].local_addr),
                    "S": int(core_bufs[c]["S"].local_addr),
                    "Z": int(core_bufs[c]["Z"].local_addr),
                    "F": int(core_bufs[c]["F"].local_addr),
                    "Wg": wblocks[wbank]["addrs"]["Wg"],
                    "Wu": wblocks[wbank]["addrs"]["Wu"],
                    "Wd": wblocks[wbank]["addrs"]["Wd"],
                }
                events, _ = ME.plan_buffers_and_events("full", base, M=M)
                if mode["ext"]:
                    events = TLE._ext_path_events(wbank) + events + TLE._ext_restore_events()
                img = ME.compile_plan(events, poll_limit=25_000_000)
                hdr = RD.parse_l1_descriptor_header(img[:0x60])
                expect_ops = 1094 + (6 if mode["ext"] else 0)
                if int(hdr.get("op_count", 0)) != expect_ops:
                    raise RuntimeError(f"descriptor op_count {hdr.get('op_count')} != {expect_ops}")
                dsize = ((len(img) + 255) // 256) * 256
                db = alloc(dsize, c, zero=True)
                if not TLE.MB._m4_branch_audit_ok(img, int(db.local_addr)):
                    raise RuntimeError(f"branch audit fail {mode['name']} core {c}")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                d[c] = {"img": img, "buf": db, "wbank": wbank,
                        "descriptor_sha256": _sha(img)}
            mode_descs[mode["name"]] = d

        mode_results = {}
        for mode in modes:
            name = mode["name"]
            active = mode["active"]
            d = mode_descs[name]
            # Warmup run (header reset then sync submit/wait).
            for c in active:
                raw.dma_write(d[c]["buf"].ep_paddr, d[c]["img"][:0x60])
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(c, d[c]["buf"]) for c in active],
                                                    sync=False, timeout_ms=5000)
            RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=5000)
            RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
            warmup_wall = (time.monotonic() - t0) * 1000.0
            warmup_card = float(jr_d.card_elapsed_us)
            samples = []
            for rep in range(REPS):
                for c in active:
                    raw.dma_write(d[c]["buf"].ep_paddr, d[c]["img"][:0x60])
                t0 = time.monotonic()
                jr_s = raw.raw_submit_descriptors_multi([(c, d[c]["buf"]) for c in active],
                                                        sync=False, timeout_ms=5000)
                RD.validate_job_result(jr_s, expected_cores=active, allow_running=True)
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=5000)
                RD.validate_job_result(jr_d, expected_cores=active, expected_status=0)
                wall_ms = (time.monotonic() - t0) * 1000.0
                samples.append({"rep": rep, "card_elapsed_us": float(jr_d.card_elapsed_us),
                                "wall_ms": round(wall_ms, 4), "job_id": jr_s.job_id})
            # Verify outputs and completion headers after the last run.
            outputs = {}
            all_ok = True
            shas = {}
            for c in active:
                sb = core_bufs[c]
                hdr = RD.parse_l1_descriptor_header(raw.dma_read(d[c]["buf"], 0x60))
                complete = bool(hdr.get("status") == 4 and hdr.get("completed_ops") == hdr.get("op_count"))
                outs = {}
                for out_name in ("S", "Z", "F"):
                    shape = (M, INTER) if out_name in ("S", "Z") else (M, HIDDEN)
                    raw_bytes = raw.dma_read(sb[out_name].ep_paddr, shape[0] * shape[1] * 2)
                    if c == active[0]:
                        (out / f"{name}_{out_name}.bin").write_bytes(raw_bytes)
                    actual = ME.unpack_compact16(raw_bytes, shape[0], shape[1]).astype(np.float32)
                    rep = MR.compare_tensors(actual, ref[out_name], ATOL, RTOL)
                    outs[out_name] = {
                        "raw_sha256": _sha(raw_bytes),
                        "max_abs_vs_ref": float(np.max(np.abs(actual - ref[out_name]))),
                        "budget_ok_0p01_0p01": bool(rep["ok"]),
                        "finite": bool(np.isfinite(actual).all()),
                    }
                    all_ok = all_ok and outs[out_name]["budget_ok_0p01_0p01"]
                shas[c] = {k: v["raw_sha256"] for k, v in outs.items()}
                outputs[str(c)] = {"weight_bank": d[c]["wbank"], "descriptor_sha256": d[c]["descriptor_sha256"],
                                   "descriptor_header": hdr, "descriptor_complete": complete,
                                   "outputs": outs}
                all_ok = all_ok and complete
            cross_core_bitwise_equal = all(shas[c] == shas[active[0]] for c in active[1:])
            card_stats = _stats([s["card_elapsed_us"] for s in samples])
            wall_stats = _stats([s["wall_ms"] for s in samples])
            rec = {
                "active_cores": active,
                "weight_banks": {str(c): int(d[c]["wbank"]) for c in active},
                "extended_path": bool(mode["ext"]),
                "warmup": {"card_elapsed_us": warmup_card, "wall_ms": round(warmup_wall, 4)},
                "samples": samples,
                "card_elapsed_us": card_stats,
                "wall_ms": wall_stats,
                "outputs": outputs,
                "cross_core_bitwise_equal": bool(cross_core_bitwise_equal),
                "all_ok": bool(all_ok and cross_core_bitwise_equal),
            }
            # capture warmup card elapsed from the warmup jr? we already overwrote jr_d per rep; redo field not essential.
            mode_results[name] = rec
            print(f"[contention] {name}: median_card={card_stats['median']:.2f}us "
                  f"min={card_stats['min']:.2f} max={card_stats['max']:.2f} ok={rec['all_ok']}", flush=True)
        result["modes"] = mode_results
        # Contention summary ratios (medians).
        med = {k: v["card_elapsed_us"]["median"] for k, v in mode_results.items()}
        def ratio(a: str, b: str) -> float:
            return round(med[a] / med[b], 4) if b in med and med[b] else float("nan")
        result["contention_summary"] = {
            "median_card_elapsed_us": med,
            "two_same_over_distinct": ratio("two_cores_same_bank4", "two_cores_distinct_4_5"),
            "four_same_over_distinct": ratio("four_cores_same_bank4", "four_cores_distinct_4_7"),
            "four_split_over_distinct": ratio("four_cores_split_2x2_4_5", "four_cores_distinct_4_7"),
            "four_distinct_over_one_bank4": ratio("four_cores_distinct_4_7", "one_core_bank4"),
            "four_local_over_distinct": ratio("four_cores_local_0_3", "four_cores_distinct_4_7"),
            "per_core_throughput_full_plans_per_ms": {
                k: round(len(mode_results[k]["active_cores"]) / (med[k] / 1000.0) / 1000.0, 6)
                for k in med
            },
        }
        result["ok"] = bool(all(v["all_ok"] for v in mode_results.values()))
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
            for b in reversed(live):
                try:
                    raw.free(int(b.ep_paddr))
                except BaseException as exc:
                    free_errors.append(f"{hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
            live.clear()
            result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after_free"] = TLE._decode_ping(p)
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
        "contention_summary": result.get("contention_summary"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-8BANK contention_scan")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
