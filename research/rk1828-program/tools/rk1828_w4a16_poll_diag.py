#!/usr/bin/env python3
"""Diagnose intermittent W4A16 full-FFN poll timeouts with per-poll instrumentation.

Compiles the group32 W4A16 full-FFN descriptor with header-poll-limit load and
`probe_record_addr` enabled, then repeats reset/submit/read cycles and captures each
poll's first/last CSR, iteration count and completed_ops count.
"""
from __future__ import annotations

import argparse
import hashlib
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
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_moe_poll_probe as PP  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M, HIDDEN, INTER = 8, 2048, 512


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    return {str(b): {"total_bytes": int(ping["dram_banks"][b]["total_bytes"]) >> 32,
                     "used_bytes": int(ping["dram_banks"][b]["used_bytes"]) >> 32}
            for b in range(8)}


def _parse_probe(blob: bytes, polls: int = 8) -> list[dict]:
    import struct
    out = []
    for pid in range(polls):
        off = 0x20 + pid * 16
        start, last, iters, done = struct.unpack_from("<4I", blob, off)
        out.append({"pid": pid, "start_csr": f"0x{start:08x}", "last_csr": f"0x{last:08x}",
                    "iterations": iters, "completed_ops_before": done})
    return out


def _patch_minimal_d5(img: bytes) -> bytes:
    """Minimal layout-preserving diagnostic: record a4 after load and a1 on timeout."""
    import struct
    img = bytearray(img)
    lw = PP.assemble_word("lw a4, 84(a0)")
    lw_off = None
    for off in range(0x120, 0x180, 4):
        if struct.unpack_from("<I", img, off)[0] == lw:
            lw_off = off
            break
    if lw_off is None:
        raise RuntimeError("lw a4,84(a0) not found")
    img[lw_off + 4:lw_off + 4] = struct.pack("<I", PP.assemble_word("sw a4, 96(a0)"))
    addi0 = PP.assemble_word("addi t0, t0, 0")
    del_off = None
    for off in range(lw_off + 8, len(img), 4):
        if struct.unpack_from("<I", img, off)[0] == addi0:
            del_off = off
            break
    if del_off is None:
        raise RuntimeError("redundant addi t0,t0,0 not found")
    del img[del_off:del_off + 4]
    sw_a2 = PP.assemble_word("sw a2, 76(a0)")
    hits = []
    off = 0x100
    while True:
        off = img.find(struct.pack("<I", sw_a2), off)
        if off < 0:
            break
        hits.append(off)
        off += 4
    if len(hits) != 2:
        raise RuntimeError(f"expected 2 sw a2,76(a0), got {[hex(x) for x in hits]}")
    lw_core = PP.assemble_word("lw a4, 12(a0)")
    if struct.unpack_from("<I", img, hits[1] + 4)[0] != lw_core:
        raise RuntimeError("timeout tail core-id load pattern mismatch")
    img[hits[1] + 4:hits[1] + 8] = struct.pack("<I", PP.assemble_word("sw a1, 100(a0)"))
    return bytes(img)


def run(out: Path, trials: int = 100, timeout_ms: int = 4000, mode: str = "probe") -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-w4a16-poll-diag-v1", "out_dir": str(out), "ok": False,
              "trials_requested": int(trials), "device": DEVICE, "mode": mode}
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        x8 = np.ascontiguousarray(np.load(ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"),
                                  dtype=np.float16)
        wg, wu, wd = MF._load_expert_weight_fp16(ROOT1, 0, layer=1)
        payloads = {}
        for name, arr in (("Wg", wg), ("Wu", wu), ("Wd", wd)):
            p, info = W4.pack_w4a16(np.ascontiguousarray(arr, dtype=np.float32), 32, include_zero_points=True)
            payloads[name] = p
            (out / f"payload_{name}.bin").write_bytes(p)
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="w4_poll_diag")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        intervals = []

        def alloc(size: int, bank: int, *, zero: bool = True, name: str = ""):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {b.bank_id} != {bank}")
            for other, lo, hi in intervals:
                if not (int(b.local_addr) + int(size) <= lo or hi <= int(b.local_addr)):
                    raise RuntimeError(f"overlap {name} with {other}")
            intervals.append((name, int(b.local_addr), int(b.local_addr) + int(size)))
            live.append(b)
            return b

        scratch = {}
        for name, size in (("x_row", M * HIDDEN * 2), ("xnative", M * HIDDEN * 2),
                           ("S", M * INTER * 2), ("Z", M * INTER * 2), ("F", M * HIDDEN * 2)):
            scratch[name] = alloc(size, 0, zero=(name in ("S", "Z", "F")), name=name)
        wbufs = {}
        for name in ("Wg", "Wu", "Wd"):
            b = alloc(len(payloads[name]), 0, zero=False, name=f"w_{name}")
            raw.dma_write(b.ep_paddr, payloads[name])
            wbufs[name] = b
        probe_buf = alloc(0x100, 0, zero=True, name="probe_record")
        probe_local = int(probe_buf.local_addr)
        base = {k: int(v.local_addr) for k, v in scratch.items()}
        for name, b in wbufs.items():
            base[name] = int(b.local_addr)
        events, _ = W4.w4a16_plan_full_events(base, M, HIDDEN, INTER, 32, has_zp=True)
        if mode == "minimal":
            img0 = RD.compile_events_to_l1(
                events, prepend_init_prefix=True, append_final_poll=False,
                poll_limit=25_000_000, avoid_branch_512b_end=True, tail_core_reg="a4")
            img = _patch_minimal_d5(img0)
            assert len(img) == len(img0)
        else:
            img = RD.compile_events_to_l1(
                events, prepend_init_prefix=True, append_final_poll=False,
                poll_limit=25_000_000, avoid_branch_512b_end=True, tail_core_reg="a4",
                probe_record_addr=probe_local)
        meta = MC.descriptor_meta_from_image(img)
        dsize = ((len(img) + 255) // 256) * 256
        desc = alloc(dsize, 0, zero=True, name="descriptor")
        raw.dma_write(desc.ep_paddr, img)
        raw.backend.dcache_maint(desc.ep_paddr, len(img), 2)
        (out / "descriptor.bin").write_bytes(img)
        result["descriptor"] = {"bytes": len(img), "sha256": _sha(img), "meta": meta,
                                "probe_local": hex(probe_local), "local_buffers": {k: hex(v) for k, v in base.items()}}
        raw.dma_write(scratch["x_row"].ep_paddr, np.ascontiguousarray(x8, dtype="<f2").tobytes())
        recs = []
        for ti in range(trials):
            raw.dma_write(probe_buf.ep_paddr, bytes(0x100))
            reset = MC.reset_descriptor_telemetry(raw, desc, meta, verify=True)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, desc)], sync=False, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr, _ = MC.read_descriptor_header_dma(raw, desc)
            val = MC.validate_completion_header(hdr, expected_core=0, meta=meta)
            pblob = raw.dma_read(probe_buf.ep_paddr, 0x100)
            polls = _parse_probe(pblob, meta["expected_polls"])
            if mode == "minimal":
                full = raw.inline_read(desc, 0x68)
                import struct as _st
                w60, w64 = _st.unpack_from("<II", full, 0x60)
                polls = [{"d5_a4_hex": f"0x{w60:08x}", "d5_a1_iters_hex": f"0x{w64:08x}", "d5_a4": w60, "d5_a1_iters": w64}]
            err = raw.read_err_event().hex()
            rec = {"trial": ti, "job_id": int(jr_s.job_id), "card_elapsed_us": float(jr_d.card_elapsed_us),
                   "wall_ms": round(wall_ms, 4), "descriptor_completion_ok": bool(val["ok"]),
                   "descriptor_validation": val, "descriptor_header": hdr,
                   "reset_verified": bool(reset["reset_verified"]),
                   "pre_submit_header": reset["pre_submit_header"],
                   "err_event_hex": err, "polls": polls}
            recs.append(rec)
            if not val["ok"]:
                (out / f"failed_probe_trial{ti}.bin").write_bytes(pblob)
                result.setdefault("failure_examples", []).append(rec)
                result["first_failure_trial"] = ti
                break
        result["trials"] = recs
        result["trials_run"] = len(recs)
        result["all_completions_ok"] = all(r["descriptor_completion_ok"] for r in recs)
        result["ok"] = bool(result["all_completions_ok"] and all(r["err_event_hex"] == "00" * 32 for r in recs))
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
            for b in reversed(live):
                try:
                    raw.free(int(b.ep_paddr))
                except BaseException as exc:
                    free_errors.append(f"{hex(int(b.ep_paddr))}: {exc}")
            result["free_errors"] = free_errors
            try:
                p = raw.ping(); result["raw_ping_after"] = p; result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b] for b in range(8)}
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc); result["leak_ok"] = False; result["err_event_zero"] = False
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors"):
            result["ok"] = False; result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"ok": result["ok"], "failure_class": result.get("failure_class"),
                      "trials_run": result.get("trials_run"), "all_completions_ok": result.get("all_completions_ok"),
                      "first_failure_trial": result.get("first_failure_trial"),
                      "failure_examples": result.get("failure_examples"),
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 poll diag")
    ap.add_argument("--mode", default="probe", choices=["probe", "minimal"])
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a.out_dir.resolve(), trials=a.trials, mode=a.mode)


if __name__ == "__main__":
    raise SystemExit(main())
