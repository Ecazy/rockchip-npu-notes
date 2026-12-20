#!/usr/bin/env python3
"""Weight upload + compute overlap probe (single-variable, lightweight setup).

Compute = 4x repeated full-plan descriptor on Core 0 reading resident expert-0 weights in Bank 0.
Upload = host eDMA of real packed expert-0 weights into a spare 6 MiB buffer in Bank 4.
Arms: upload-only, compute-only, serial upload->compute, overlapped compute||upload.
Also tests 3x 2 MiB chunk pipeline (compute||chunk upload per matrix).
"""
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
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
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
REPEATS = 4
TRIALS_SINGLE = 8
TRIALS_CHUNK = 6
UPLOAD_REPS = 6
COMPUTE_REPS = 6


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


def _stats(vals: list[float]) -> dict:
    xs = sorted(float(x) for x in vals)
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs),
            "mean": round(statistics.fmean(xs), 4), "max": xs[-1], "samples": xs}


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-upload-compute-overlap-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "repeats_compute_full_plans": REPEATS,
        "trials_single": TRIALS_SINGLE, "trials_chunk": TRIALS_CHUNK,
    }
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        x8 = np.load(L1_ROOT / "p1_validation/single_expert/expert0_T8_input.npy")
        ref_dir = L1_ROOT / "p1_validation/single_expert/ref"
        refs = {
            "S": MR.silu_fp32(np.load(ref_dir / "expert0_T8_G.npy").astype(np.float32)),
            "Z": np.load(ref_dir / "expert0_T8_Z.npy").astype(np.float32),
            "F": np.load(ref_dir / "expert0_T8_F.npy").astype(np.float32),
        }
        blobs = {w: (L1_ROOT / f"experts/expert0/weights/packed/{w}.packed.bin").read_bytes()
                 for w in ("Wg", "Wu", "Wd")}
        blob6 = blobs["Wg"] + blobs["Wu"] + blobs["Wd"]
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="upload_compute_overlap")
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

        scratch = {
            "x_row": alloc(M * HIDDEN * 2, 0, zero=True),
            "xnative": alloc(M * HIDDEN * 2, 0, zero=True),
            "S": alloc(M * INTER * 2, 0, zero=True),
            "Z": alloc(M * INTER * 2, 0, zero=True),
            "F": alloc(M * HIDDEN * 2, 0, zero=True),
        }
        weight_block = alloc(WEIGHT_BLOCK, 0, zero=False)
        for idx, w in enumerate(("Wg", "Wu", "Wd")):
            raw.dma_write(weight_block.ep_paddr, blobs[w], offset=idx * WEIGHT_MATRIX)
        raw.dma_write(scratch["x_row"].ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())
        target = alloc(WEIGHT_BLOCK, 4, zero=True)
        base = {k: int(v.local_addr) for k, v in scratch.items()}
        base.update({"Wg": int(weight_block.local_addr),
                     "Wu": int(weight_block.local_addr) + WEIGHT_MATRIX,
                     "Wd": int(weight_block.local_addr) + 2 * WEIGHT_MATRIX})
        result["layout"] = {
            "core0_scratch": {k: {"local": hex(int(v.local_addr)), "ep": hex(int(v.ep_paddr))}
                              for k, v in scratch.items()},
            "core0_weight_block": {"local": hex(int(weight_block.local_addr)),
                                   "ep": hex(int(weight_block.ep_paddr))},
            "upload_target_bank4": {"local": hex(int(target.local_addr)),
                                    "ep": hex(int(target.ep_paddr))},
            "compute_base": {k: hex(v) for k, v in base.items()},
        }
        events_one, _ = ME.plan_buffers_and_events("full", base, M=M)
        t_comp0 = time.monotonic()
        img = ME.compile_plan(events_one * REPEATS, poll_limit=25_000_000)
        result["descriptor_compile_ms"] = round((time.monotonic() - t_comp0) * 1000.0, 4)
        meta = MC.descriptor_meta_from_image(img)
        result["descriptor_bytes"] = len(img)
        result["descriptor_op_count"] = int(meta["op_count"])
        result["descriptor_sha256"] = _sha(img)
        dsize = ((len(img) + 255) // 256) * 256
        desc = alloc(dsize, 0, zero=True)
        if not MB._m4_branch_audit_ok(img, int(desc.local_addr)):
            raise RuntimeError("branch audit failed for repeated full descriptor")
        raw.dma_write(desc.ep_paddr, img)
        raw.backend.dcache_maint(desc.ep_paddr, len(img), 2)

        def reset_header():
            raw.dma_write(desc.ep_paddr, img[:0x60])

        def submit_compute():
            jr_s = raw.raw_submit_descriptors_multi([(0, desc)], sync=False, timeout_ms=5000)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            return jr_s

        def wait_compute(jr_s):
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=5000)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            hdr = RD.parse_l1_descriptor_header(raw.dma_read(desc, 0x60))
            if not (hdr.get("status") == 4 and hdr.get("completed_ops") == hdr.get("op_count")):
                raise RuntimeError(f"descriptor completion failure: {hdr}")
            return jr_d, hdr

        def read_compute_outputs(out_tag=None):
            raw.dma_write(scratch["x_row"].ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())
            outs = {}
            for name in ("S", "Z", "F"):
                shape = (M, INTER) if name in ("S", "Z") else (M, HIDDEN)
                raw_bytes = raw.dma_read(scratch[name].ep_paddr, shape[0] * shape[1] * 2)
                if out_tag is not None and name == "S":
                    (out / f"{out_tag}_S.bin").write_bytes(raw_bytes)
                actual = ME.unpack_compact16(raw_bytes, shape[0], shape[1]).astype(np.float32)
                rep = MR.compare_tensors(actual, refs[name], ATOL, RTOL)
                outs[name] = {
                    "raw_sha256": _sha(raw_bytes),
                    "max_abs_vs_ref": float(np.max(np.abs(actual - refs[name]))),
                    "budget_ok_0p01_0p01": bool(rep["ok"]),
                    "max_tolerance_ratio": float(rep.get("max_tolerance_ratio", float("nan"))),
                    "finite": bool(np.isfinite(actual).all()),
                }
            return outs

        # Verify repeated compute once before timing.
        reset_header()
        jr = submit_compute()
        jr_d, hdr = wait_compute(jr)
        result["compute_verify"] = {
            "card_elapsed_us": float(jr_d.card_elapsed_us),
            "descriptor_header": hdr,
            "outputs": read_compute_outputs("compute_verify"),
        }
        if not all(v["budget_ok_0p01_0p01"] for v in result["compute_verify"]["outputs"].values()):
            raise RuntimeError(f"compute verify failed: {result['compute_verify']['outputs']}")

        # Isolated upload-only / compute-only baselines.
        upload_only6 = []; upload_only2 = []
        for i in range(UPLOAD_REPS):
            t0 = time.monotonic(); raw.dma_write(target.ep_paddr, blob6); upload_only6.append((time.monotonic() - t0) * 1000.0)
            t0 = time.monotonic(); raw.dma_write(target.ep_paddr, blobs["Wg"]); upload_only2.append((time.monotonic() - t0) * 1000.0)
        compute_only = []; compute_only_card = []
        for i in range(COMPUTE_REPS):
            reset_header()
            t0 = time.monotonic()
            jr_s = submit_compute()
            jr_d, _hdr = wait_compute(jr_s)
            compute_only.append((time.monotonic() - t0) * 1000.0)
            compute_only_card.append(float(jr_d.card_elapsed_us))
        result["isolated"] = {
            "upload_only_6mib_ms": _stats(upload_only6),
            "upload_only_2mib_ms": _stats(upload_only2),
            "compute_only_ms": _stats(compute_only),
            "compute_only_card_us": _stats(compute_only_card),
        }

        def trial_serial_single():
            reset_header()
            t0 = time.monotonic()
            raw.dma_write(target.ep_paddr, blob6)
            t_up = time.monotonic()
            jr_s = submit_compute()
            jr_d, _hdr = wait_compute(jr_s)
            t_end = time.monotonic()
            return {"total_ms": (t_end - t0) * 1000.0,
                    "upload_ms": (t_up - t0) * 1000.0,
                    "after_upload_ms": (t_end - t_up) * 1000.0,
                    "card_elapsed_us": float(jr_d.card_elapsed_us)}

        def trial_overlap_single():
            reset_header()
            t0 = time.monotonic()
            jr_s = submit_compute()
            t_sub = time.monotonic()
            raw.dma_write(target.ep_paddr, blob6)
            t_up = time.monotonic()
            jr_d, _hdr = wait_compute(jr_s)
            t_end = time.monotonic()
            return {"total_ms": (t_end - t0) * 1000.0,
                    "submit_ms": (t_sub - t0) * 1000.0,
                    "upload_ms": (t_up - t_sub) * 1000.0,
                    "wait_after_upload_ms": (t_end - t_up) * 1000.0,
                    "card_elapsed_us": float(jr_d.card_elapsed_us)}

        serial_single = []; overlap_single = []
        for i in range(TRIALS_SINGLE):
            if i % 2 == 0:
                serial_single.append(trial_serial_single())
                overlap_single.append(trial_overlap_single())
            else:
                overlap_single.append(trial_overlap_single())
                serial_single.append(trial_serial_single())
        result["single_6mib"] = {
            "serial": serial_single, "overlap": overlap_single,
            "serial_total_ms": _stats([x["total_ms"] for x in serial_single]),
            "overlap_total_ms": _stats([x["total_ms"] for x in overlap_single]),
            "paired_saving_ms": _stats([a["total_ms"] - b["total_ms"]
                                        for a, b in zip(serial_single, overlap_single)]),
        }
        result["single_6mib"]["saving_pct_of_serial"] = (
            100.0 * result["single_6mib"]["paired_saving_ms"]["median"] /
            result["single_6mib"]["serial_total_ms"]["median"]
            if result["single_6mib"]["serial_total_ms"]["median"] else None
        )
        print(f"[overlap] single6MiB serial={result['single_6mib']['serial_total_ms']['median']:.3f} "
              f"overlap={result['single_6mib']['overlap_total_ms']['median']:.3f} "
              f"saving={result['single_6mib']['paired_saving_ms']['median']:.3f}ms", flush=True)

        chunks = [blobs["Wg"], blobs["Wu"], blobs["Wd"]]
        offsets = [0, WEIGHT_MATRIX, 2 * WEIGHT_MATRIX]

        def trial_serial_chunks():
            t0 = time.monotonic()
            upload_ms = 0.0; compute_ms = 0.0
            for ch, off in zip(chunks, offsets):
                reset_header()
                t_a = time.monotonic()
                raw.dma_write(target.ep_paddr, ch, offset=off)
                t_b = time.monotonic()
                jr_s = submit_compute()
                jr_d, _hdr = wait_compute(jr_s)
                t_c = time.monotonic()
                upload_ms += (t_b - t_a) * 1000.0
                compute_ms += (t_c - t_b) * 1000.0
            t_end = time.monotonic()
            return {"total_ms": (t_end - t0) * 1000.0, "upload_sum_ms": upload_ms,
                    "compute_after_upload_sum_ms": compute_ms}

        def trial_overlap_chunks():
            t0 = time.monotonic()
            upload_ms = 0.0; wait_ms = 0.0
            for ch, off in zip(chunks, offsets):
                reset_header()
                jr_s = submit_compute()
                t_a = time.monotonic()
                raw.dma_write(target.ep_paddr, ch, offset=off)
                t_b = time.monotonic()
                jr_d, _hdr = wait_compute(jr_s)
                t_c = time.monotonic()
                upload_ms += (t_b - t_a) * 1000.0
                wait_ms += (t_c - t_b) * 1000.0
            t_end = time.monotonic()
            return {"total_ms": (t_end - t0) * 1000.0, "upload_sum_ms": upload_ms,
                    "wait_after_upload_sum_ms": wait_ms}

        serial_chunks = []; overlap_chunks = []
        for i in range(TRIALS_CHUNK):
            if i % 2 == 0:
                serial_chunks.append(trial_serial_chunks())
                overlap_chunks.append(trial_overlap_chunks())
            else:
                overlap_chunks.append(trial_overlap_chunks())
                serial_chunks.append(trial_serial_chunks())
        result["chunked_3x2mib"] = {
            "serial": serial_chunks, "overlap": overlap_chunks,
            "serial_total_ms": _stats([x["total_ms"] for x in serial_chunks]),
            "overlap_total_ms": _stats([x["total_ms"] for x in overlap_chunks]),
            "paired_saving_ms": _stats([a["total_ms"] - b["total_ms"]
                                        for a, b in zip(serial_chunks, overlap_chunks)]),
        }
        result["chunked_3x2mib"]["saving_pct_of_serial"] = (
            100.0 * result["chunked_3x2mib"]["paired_saving_ms"]["median"] /
            result["chunked_3x2mib"]["serial_total_ms"]["median"]
            if result["chunked_3x2mib"]["serial_total_ms"]["median"] else None
        )
        print(f"[overlap] chunks serial={result['chunked_3x2mib']['serial_total_ms']['median']:.3f} "
              f"overlap={result['chunked_3x2mib']['overlap_total_ms']['median']:.3f} "
              f"saving={result['chunked_3x2mib']['paired_saving_ms']['median']:.3f}ms", flush=True)

        # Final correctness of compute + target content after experiments.
        result["final_compute_outputs"] = read_compute_outputs("final_compute")
        got = raw.dma_read(target.ep_paddr, WEIGHT_BLOCK)
        result["target_readback"] = {
            "bytes": WEIGHT_BLOCK,
            "sha256": _sha(got), "expected_sha256": _sha(blob6),
            "ok": bool(got == blob6),
        }
        result["ok"] = bool(
            all(v["budget_ok_0p01_0p01"] for v in result["final_compute_outputs"].values()) and
            result["target_readback"]["ok"]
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
        "isolated": {k: (v["median"] if isinstance(v, dict) else v)
                     for k, v in (result.get("isolated") or {}).items()},
        "single": {k: result.get("single_6mib", {}).get(k, {}).get("median")
                   for k in ("serial_total_ms", "overlap_total_ms", "paired_saving_ms")},
        "single_saving_pct": result.get("single_6mib", {}).get("saving_pct_of_serial"),
        "chunked": {k: result.get("chunked_3x2mib", {}).get(k, {}).get("median")
                    for k in ("serial_total_ms", "overlap_total_ms", "paired_saving_ms")},
        "chunked_saving_pct": result.get("chunked_3x2mib", {}).get("saving_pct_of_serial"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-MULTILAYER overlap")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
