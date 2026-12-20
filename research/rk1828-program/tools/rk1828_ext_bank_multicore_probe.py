#!/usr/bin/env python3
"""Validate 4-core simultaneous CNA full-expert access to extended banks 4-7."""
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
import rk1828_ext_bank_cna_probe as CNA  # noqa: E402
import rk1828_ext_bank_cna_confirm as CNF  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
L1_ROOT = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M = 8
HIDDEN = 2048
INTER = 512
WEIGHT_MATRIX_BYTES = HIDDEN * INTER * 2
ATOL = 0.01
RTOL = 0.01


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decode_ping(ping: dict) -> dict:
    return {str(int(b["bank_id"])): (int(b["total_bytes"]) >> 32, int(b["used_bytes"]) >> 32)
            for b in ping.get("dram_banks", [])}


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _build(base: dict, bank: int) -> tuple[bytes, dict]:
    events, outputs = ME.plan_buffers_and_events("full", base, M=M)
    events = CNF._path_events("RD_KDMA0", 7, bank) + events + CNF._restore_events(7)
    return ME.compile_plan(events, poll_limit=25_000_000), outputs


def _fresh_header(raw: RD.RawNpuDevice, desc, img: bytes) -> None:
    raw.dma_write(desc.ep_paddr, img[:0x60])


def _refs() -> dict:
    x8 = np.load(L1_ROOT / "p1_validation/single_expert/expert0_T8_input.npy")
    G = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_G.npy").astype(np.float32)
    Z = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_Z.npy").astype(np.float32)
    F = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_F.npy").astype(np.float32)
    return {"x8": x8, "G": G, "S": MR.silu_fp32(G), "Z": Z, "F": F}


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-ext-bank-multicore-probe-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "M": M, "trials_per_mode": 3,
    }
    raw = None; live = []; used0 = None
    try:
        hb = CNA._health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        ref = _refs()
        x8 = ref["x8"]
        blobs = {}
        for w in ("Wg", "Wu", "Wd"):
            blobs[w] = (L1_ROOT / f"experts/expert0/weights/packed/{w}.packed.bin").read_bytes()
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_multicore")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before_decoded"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) >> 32 for c in range(8)}

        def alloc(size: int, bank: int, zero: bool = True):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {b.bank_id} != {bank}")
            live.append(b)
            return b

        # Extended-bank weight copies (same expert 0 tensor in each bank for distinct-bank mode).
        w_ext = {}
        for bank in (4, 5, 6, 7):
            w_ext[bank] = {w: alloc(WEIGHT_MATRIX_BYTES, bank, zero=False) for w in ("Wg", "Wu", "Wd")}
            for w in ("Wg", "Wu", "Wd"):
                raw.dma_write(w_ext[bank][w].ep_paddr, blobs[w])
        # Per-core scratch and descriptor buffers in the core's own bank (0..3).
        core_bufs = {}
        for core in range(4):
            sb = {name: alloc(size, core, zero=True) for name, size in (
                ("x_row", M * HIDDEN * 2), ("xnative", M * HIDDEN * 2),
                ("S", M * INTER * 2), ("Z", M * INTER * 2), ("F", M * HIDDEN * 2))}
            raw.dma_write(sb["x_row"].ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())
            core_bufs[core] = sb
        result["layout"] = {
            "weights_ext": {str(b): {w: hex(int(v.local_addr)) for w, v in ws.items()}
                            for b, ws in w_ext.items()},
            "core_buffers": {str(c): {k: {"local": hex(int(v.local_addr)),
                                          "ep": hex(int(v.ep_paddr))}
                                      for k, v in sb.items()}
                             for c, sb in core_bufs.items()},
        }

        def base_for(core: int, weights: dict) -> dict:
            sb = core_bufs[core]
            return {
                "x_row": int(sb["x_row"].local_addr),
                "xnative": int(sb["xnative"].local_addr),
                "S": int(sb["S"].local_addr),
                "Z": int(sb["Z"].local_addr),
                "F": int(sb["F"].local_addr),
                "Wg": int(weights["Wg"].local_addr),
                "Wu": int(weights["Wu"].local_addr),
                "Wd": int(weights["Wd"].local_addr),
            }

        modes = {
            "same_bank4": {c: 4 for c in range(4)},
            "distinct_banks_4_7": {c: 4 + c for c in range(4)},
        }
        descs = {}
        for mode, bank_by_core in modes.items():
            d = {}
            for c in range(4):
                bank = bank_by_core[c]
                img, outputs = _build(base_for(c, w_ext[bank]), bank)
                dsize = ((len(img) + 255) // 256) * 256
                db = alloc(dsize, c, zero=True)
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                d[c] = {"img": img, "buf": db, "outputs": outputs, "weight_bank": bank}
            descs[mode] = d
        result["descriptor_bytes"] = {mode: {str(c): len(d[c]["img"]) for c in d}
                                      for mode, d in descs.items()}
        result["descriptor_sha256"] = {mode: {str(c): _sha(d[c]["img"]) for c in d}
                                       for mode, d in descs.items()}

        mode_results = {}
        for mode, d in descs.items():
            trials = []
            ref_sha = None
            for trial in range(int(result["trials_per_mode"])):
                for c in range(4):
                    _fresh_header(raw, d[c]["buf"], d[c]["img"])
                t0 = time.monotonic()
                jr_s = raw.raw_submit_descriptors_multi(
                    [(c, d[c]["buf"]) for c in range(4)], sync=False, timeout_ms=5000)
                RD.validate_job_result(jr_s, expected_cores=[0, 1, 2, 3], allow_running=True)
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=5000)
                RD.validate_job_result(jr_d, expected_cores=[0, 1, 2, 3], expected_status=0)
                wall_ms = (time.monotonic() - t0) * 1000.0
                rec = {"trial": trial, "job_id": jr_s.job_id,
                       "card_elapsed_us": float(jr_d.card_elapsed_us),
                       "wall_ms": round(wall_ms, 4), "cores": {}}
                all_ok = True
                shas = {}
                for c in range(4):
                    sb = core_bufs[c]
                    hdr = RD.parse_l1_descriptor_header(raw.dma_read(d[c]["buf"], 0x60))
                    outs = {}
                    for name in ("S", "Z", "F"):
                        shape = (M, INTER) if name in ("S", "Z") else (M, HIDDEN)
                        raw_bytes = raw.dma_read(sb[name].ep_paddr, shape[0] * shape[1] * 2)
                        if trial == int(result["trials_per_mode"]) - 1:
                            (out / f"{mode}_c{c}_{name}.bin").write_bytes(raw_bytes)
                        actual = ME.unpack_compact16(raw_bytes, shape[0], shape[1]).astype(np.float32)
                        rep = MR.compare_tensors(actual, ref[name], ATOL, RTOL)
                        outs[name] = {
                            "raw_sha256": _sha(raw_bytes),
                            "max_abs_vs_ref": float(np.max(np.abs(actual - ref[name]))),
                            "budget_ok_0p01_0p01": bool(rep["ok"]),
                            "finite": bool(np.isfinite(actual).all()),
                        }
                        all_ok = all_ok and outs[name]["budget_ok_0p01_0p01"]
                    shas[c] = {k: v["raw_sha256"] for k, v in outs.items()}
                    rec["cores"][str(c)] = {
                        "weight_bank": d[c]["weight_bank"],
                        "descriptor_header": hdr,
                        "descriptor_complete": bool(hdr.get("status") == 4 and
                                                    hdr.get("completed_ops") == hdr.get("op_count")),
                        "outputs": outs,
                    }
                    all_ok = all_ok and rec["cores"][str(c)]["descriptor_complete"]
                cross_core_bitwise_equal = all(shas[c] == shas[0] for c in range(1, 4))
                if ref_sha is None:
                    ref_sha = shas
                bitwise_stable = all(shas[c] == ref_sha[c] for c in range(4))
                rec["all_budget_ok"] = bool(all_ok)
                rec["cross_core_bitwise_equal"] = bool(cross_core_bitwise_equal)
                rec["bitwise_stable_vs_first_trial"] = bool(bitwise_stable)
                rec["all_ok"] = bool(all_ok and cross_core_bitwise_equal and bitwise_stable)
                trials.append(rec)
                print(f"[multicore] {mode} trial {trial}: ok={rec['all_ok']} "
                      f"card_us={rec['card_elapsed_us']:.2f} bitwise={cross_core_bitwise_equal}", flush=True)
            mode_results[mode] = {
                "trials": trials,
                "all_trials_ok": all(t["all_ok"] for t in trials),
                "median_card_elapsed_us": statistics.median([t["card_elapsed_us"] for t in trials]),
                "median_wall_ms": statistics.median([t["wall_ms"] for t in trials]),
            }
        result["modes"] = mode_results
        result["ok"] = bool(all(v["all_trials_ok"] for v in mode_results.values()))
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
            if free_errors:
                result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["bank_stats_after_free_decoded"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(c): int(result["bank_stats_after_free_decoded"][str(c)][1]) - used0[c]
                        for c in range(8)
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
            ha = CNA._health(out, "after", device)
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
        if result.get("leak_ok") is False or result.get("err_event_zero") is False:
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "modes": {k: {"all_trials_ok": v["all_trials_ok"],
                      "median_card_elapsed_us": v["median_card_elapsed_us"]}
                  for k, v in result.get("modes", {}).items()},
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-EXT-BANKS multicore")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
