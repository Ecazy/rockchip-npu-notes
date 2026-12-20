#!/usr/bin/env python3
"""Extended DRAM banks 4-7: full-plan access, host DMA timing, compute timing, fixed-buffer swap.

Single-variable device probe:
  * decode the shifted node2 get_mem bank stats (real value = raw >> 32);
  * timing of host eDMA upload for 6 MiB to bank 0 vs bank 4;
  * G/full plan latency with weights in bank 0 vs bank 4 (interleaved, descriptor telemetry reset);
  * two fixed expert weight slots in bank 4 with precompiled full descriptors, swap expert 0/1
    weights into slot 0 and rerun the unchanged slot-0 descriptor; verify numeric outputs.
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
import rk1828_ext_bank_cna_probe as CNA  # noqa: E402
import rk1828_ext_bank_cna_confirm as CNF  # noqa: E402
import rk1828_ext_bank_probe as EXT  # noqa: E402
import rk1828_moe_exchange as EX  # noqa: E402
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
WEIGHT_MATRIX_BYTES = HIDDEN * INTER * 2  # 2 MiB
EXPERT_WEIGHT_BYTES = 3 * WEIGHT_MATRIX_BYTES  # 6 MiB
ATOL = 0.01
RTOL = 0.01


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _decode_ping(ping: dict) -> dict:
    """Decode the observed get_mem packing shift.

    raw node2 hook output (per bank): total_raw = (real_total << 32) | bank_id,
    used_raw = (real_used << 32) | low32_artifact.  The high 32 bits are the real
    byte counts; this is cross-checked against allocator address ranges in analysis.
    """
    out = {}
    for b in ping.get("dram_banks", []):
        bid = int(b["bank_id"])
        raw_t = int(b["total_bytes"])
        raw_u = int(b["used_bytes"])
        out[str(bid)] = {
            "raw_total_bytes": raw_t,
            "raw_used_bytes": raw_u,
            "total_bytes": raw_t >> 32,
            "used_bytes": raw_u >> 32,
            "total_MiB": round((raw_t >> 32) / 1048576.0, 6),
            "used_MiB": round((raw_u >> 32) / 1048576.0, 6),
        }
    return out


def _fresh_header(raw: RD.RawNpuDevice, desc, img: bytes) -> None:
    # Host eDMA is coherent with the L1 telemetry line (same pattern as
    # reset_descriptor_telemetry_fast(dcache_maint=False)); avoid an RPC per rep.
    raw.dma_write(desc.ep_paddr, img[:0x60])


def _run_desc(raw: RD.RawNpuDevice, desc, timeout_ms: int = 4000, core: int = 0):
    jr_s = raw.raw_submit_descriptors_multi([(core, desc)], sync=False, timeout_ms=timeout_ms)
    RD.validate_job_result(jr_s, expected_cores=[core], allow_running=True)
    jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
    RD.validate_job_result(jr_d, expected_cores=[core], expected_status=0)
    return jr_d


def _build(kind: str, base: dict, bank: int | None) -> tuple[bytes, dict]:
    events, outputs = ME.plan_buffers_and_events(kind, base, M=M)
    if bank is not None:
        events = CNF._path_events("RD_KDMA0", 7, bank) + events + CNF._restore_events(7)
    img = ME.compile_plan(events, poll_limit=25_000_000)
    return img, outputs


def _read_outputs(raw: RD.RawNpuDevice, outputs: dict, bufs: dict, out: Path, tag: str,
                  refs: dict) -> dict:
    rec = {}
    for name, (rows, cols) in outputs.items():
        raw_bytes = raw.dma_read(bufs[name].ep_paddr, rows * cols * 2)
        (out / f"{tag}_{name}.bin").write_bytes(raw_bytes)
        actual = ME.unpack_compact16(raw_bytes, rows, cols).astype(np.float32)
        ref = refs[name]
        rep = MR.compare_tensors(actual, ref, ATOL, RTOL)
        rec[name] = {
            "shape": [rows, cols],
            "raw_sha256": _sha(raw_bytes),
            "max_abs_vs_ref": float(np.max(np.abs(actual - ref))),
            "budget_ok_0p01_0p01": bool(rep["ok"]),
            "max_tolerance_ratio": float(rep.get("max_tolerance_ratio", float("nan"))),
            "finite": bool(np.isfinite(actual).all()),
        }
    return rec


def _expert_refs(root: Path, expert: int, x8: np.ndarray, out: Path | None = None) -> dict:
    if expert == 0:
        ref_dir = root / "p1_validation/single_expert/ref"
        G = np.load(ref_dir / "expert0_T8_G.npy").astype(np.float32)
        Z = np.load(ref_dir / "expert0_T8_Z.npy").astype(np.float32)
        F = np.load(ref_dir / "expert0_T8_F.npy").astype(np.float32)
    else:
        wg, wu, wd = MF._load_expert_weight_fp16(root, expert, layer=1)
        r = MR.routed_expert_forward(x8.astype(np.float32), wg.astype(np.float32),
                                     wu.astype(np.float32), wd.astype(np.float32))
        G, Z, F = r["G"], r["Z"], r["F"]
    S = MR.silu_fp32(G)
    refs = {"G": G, "S": S, "Z": Z, "F": F}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for k, v in refs.items():
            if k in ("G", "S", "Z", "F"):
                np.save(out / f"expert{expert}_T8_{k}.npy", v.astype(np.float32))
    return refs


def _weights(root: Path, expert: int) -> dict[str, bytes]:
    d = root / f"experts/expert{expert}/weights/packed"
    return {w: (d / f"{w}.packed.bin").read_bytes() for w in ("Wg", "Wu", "Wd")}


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-ext-bank-perf-swap-probe-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "M": M,
        "atol": ATOL, "rtol": RTOL,
    }
    raw = None
    live = []
    used0 = None
    try:
        hb = CNA._health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4
        # Offline references and inputs.
        x8 = np.load(L1_ROOT / "p1_validation/single_expert/expert0_T8_input.npy")
        if x8.shape != (M, HIDDEN) or x8.dtype != np.float16:
            raise RuntimeError(f"bad input {x8.shape} {x8.dtype}")
        refs = {e: _expert_refs(L1_ROOT, e, x8, out / "refs") for e in (0, 1)}
        blobs = {e: _weights(L1_ROOT, e) for e in (0, 1)}
        result["references"] = {
            e: {k: {"sha256": _sha(np.ascontiguousarray(v).astype("<f4").tobytes()),
                    "max_abs": float(np.max(np.abs(v)))} for k, v in r.items()}
            for e, r in refs.items()
        }
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_perf")
        raw.open()
        ping0 = raw.ping()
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

        # Shared scratch in bank 0.
        scratch = {}
        for name, size in (("x_row", M * HIDDEN * 2), ("xnative", M * HIDDEN * 2),
                           ("S", M * INTER * 2), ("Z", M * INTER * 2), ("F", M * HIDDEN * 2),
                           ("G", M * INTER * 2)):
            scratch[name] = alloc(size, 0, zero=True)
        raw.dma_write(scratch["x_row"].ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())

        # Perf weights in bank0 and bank4 (expert0); swap slots slot0/slot1 in bank4.
        perf_w0 = {w: alloc(WEIGHT_MATRIX_BYTES, 0, zero=False) for w in ("Wg", "Wu", "Wd")}
        perf_w4 = {w: alloc(WEIGHT_MATRIX_BYTES, 4, zero=False) for w in ("Wg", "Wu", "Wd")}
        slot0 = {w: alloc(WEIGHT_MATRIX_BYTES, 4, zero=False) for w in ("Wg", "Wu", "Wd")}
        slot1 = {w: alloc(WEIGHT_MATRIX_BYTES, 4, zero=False) for w in ("Wg", "Wu", "Wd")}
        for w in ("Wg", "Wu", "Wd"):
            raw.dma_write(perf_w0[w].ep_paddr, blobs[0][w])
            raw.dma_write(perf_w4[w].ep_paddr, blobs[0][w])
            raw.dma_write(slot0[w].ep_paddr, blobs[0][w])
            raw.dma_write(slot1[w].ep_paddr, blobs[1][w])
        # Separate 6 MiB DMA targets for upload timing.
        dma_b0 = alloc(EXPERT_WEIGHT_BYTES, 0, zero=True)
        dma_b4 = alloc(EXPERT_WEIGHT_BYTES, 4, zero=True)
        blob6 = blobs[0]["Wg"] + blobs[0]["Wu"] + blobs[0]["Wd"]
        result["layout"] = {
            "scratch": {k: {"local": hex(int(v.local_addr)), "ep": hex(int(v.ep_paddr))}
                        for k, v in scratch.items()},
            "perf_w0": {k: hex(int(v.local_addr)) for k, v in perf_w0.items()},
            "perf_w4": {k: hex(int(v.local_addr)) for k, v in perf_w4.items()},
            "slot0": {k: hex(int(v.local_addr)) for k, v in slot0.items()},
            "slot1": {k: hex(int(v.local_addr)) for k, v in slot1.items()},
            "dma_b0": hex(int(dma_b0.local_addr)),
            "dma_b4": hex(int(dma_b4.local_addr)),
        }

        def base_for(scratch_bufs: dict, weight_bufs: dict, include_outputs: bool = True) -> dict:
            b = {
                "x_row": int(scratch_bufs["x_row"].local_addr),
                "xnative": int(scratch_bufs["xnative"].local_addr),
                "Wg": int(weight_bufs["Wg"].local_addr),
                "Wu": int(weight_bufs["Wu"].local_addr),
                "Wd": int(weight_bufs["Wd"].local_addr),
            }
            if include_outputs:
                b.update({"S": int(scratch_bufs["S"].local_addr),
                          "Z": int(scratch_bufs["Z"].local_addr),
                          "F": int(scratch_bufs["F"].local_addr),
                          "G": int(scratch_bufs["G"].local_addr)})
            return b

        # Compile + upload descriptors; track compile time.
        descs = {}
        compile_times = {}

        def make_desc(name: str, kind: str, base: dict, bank: int | None):
            t0 = time.perf_counter()
            img, outputs = _build(kind, base, bank)
            compile_times[name] = round((time.perf_counter() - t0) * 1000.0, 4)
            dsize = ((len(img) + 255) // 256) * 256
            db = alloc(dsize, 0, zero=True)
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            descs[name] = {"img": img, "buf": db, "outputs": outputs}
            return descs[name]

        base_g0 = base_for(scratch, perf_w0, include_outputs=True)
        base_g0.pop("Wu"); base_g0.pop("Wd"); base_g0.pop("S"); base_g0.pop("Z"); base_g0.pop("F")
        base_g0["G"] = int(scratch["G"].local_addr)
        base_g4 = dict(base_g0); base_g4["Wg"] = int(perf_w4["Wg"].local_addr)
        make_desc("G_bank0", "G", base_g0, None)
        make_desc("G_bank4", "G", base_g4, 4)
        base_full0 = base_for(scratch, perf_w0)
        base_full4 = base_for(scratch, perf_w4)
        make_desc("full_bank0", "full", base_full0, None)
        make_desc("full_bank4", "full", base_full4, 4)
        base_slot0 = base_for(scratch, slot0)
        base_slot1 = base_for(scratch, slot1)
        make_desc("full_slot0", "full", base_slot0, 4)
        make_desc("full_slot1", "full", base_slot1, 4)
        result["descriptor_bytes"] = {k: len(v["img"]) for k, v in descs.items()}
        result["descriptor_sha256"] = {k: _sha(v["img"]) for k, v in descs.items()}
        result["compile_ms"] = compile_times
        # Compare slot0 vs slot1 descriptor bytes.
        a = descs["full_slot0"]["img"]; b = descs["full_slot1"]["img"]
        diff_offsets = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
        result["slot_descriptor_diff"] = {
            "same_length": len(a) == len(b),
            "differing_byte_count": len(diff_offsets),
            "first_diff_offsets": diff_offsets[:32],
        }
        # Correctness of each baseline/extended descriptor.
        correctness = {}
        for name in ("G_bank0", "G_bank4", "full_bank0", "full_bank4",
                     "full_slot0", "full_slot1"):
            d = descs[name]
            _fresh_header(raw, d["buf"], d["img"])
            jr = _run_desc(raw, d["buf"])
            hdr = RD.parse_l1_descriptor_header(raw.inline_read(d["buf"], 0x60))
            core_ref = refs[0] if name != "full_slot1" else refs[1]
            rec = _read_outputs(raw, d["outputs"], scratch, out, f"check_{name}", core_ref)
            correctness[name] = {
                "job_id": jr.job_id, "card_elapsed_us": float(jr.card_elapsed_us),
                "descriptor_header": hdr,
                "outputs": rec,
                "all_budget_ok": all(v["budget_ok_0p01_0p01"] for v in rec.values()),
            }
            print(f"[perf-swap] check {name}: ok={correctness[name]['all_budget_ok']} "
                  f"card_us={jr.card_elapsed_us:.2f}", flush=True)
        result["correctness"] = correctness
        result["baseline_correctness_ok"] = all(
            correctness[k]["all_budget_ok"] for k in
            ("G_bank0", "G_bank4", "full_bank0", "full_bank4", "full_slot0", "full_slot1"))

        # Compute latency: interleaved reps, descriptor telemetry reset outside timed window.
        reps = 6
        latency = {name: [] for name in ("G_bank0", "G_bank4", "full_bank0", "full_bank4")}
        for rep in range(reps):
            order = ("G_bank0", "G_bank4", "full_bank0", "full_bank4") if rep % 2 == 0 else \
                    ("full_bank4", "full_bank0", "G_bank4", "G_bank0")
            for name in order:
                d = descs[name]
                _fresh_header(raw, d["buf"], d["img"])
                t0 = time.monotonic()
                jr = _run_desc(raw, d["buf"])
                wall_ms = (time.monotonic() - t0) * 1000.0
                latency[name].append({"card_elapsed_us": float(jr.card_elapsed_us),
                                      "wall_ms": round(wall_ms, 4)})
        def stats(vals, key):
            xs = sorted(float(x[key]) for x in vals)
            return {"n": len(xs), "min": xs[0], "median": statistics.median(xs),
                    "mean": round(statistics.fmean(xs), 4), "max": xs[-1]}
        result["compute_latency"] = {
            name: {"card_elapsed_us": stats(vals, "card_elapsed_us"),
                   "wall_ms": stats(vals, "wall_ms"),
                   "samples": vals}
            for name, vals in latency.items()
        }
        print("[perf-swap] latency " + json.dumps(
            {k: v["card_elapsed_us"]["median"] for k, v in result["compute_latency"].items()},
            ensure_ascii=False), flush=True)

        # Host eDMA upload timing for 6 MiB to bank0 and bank4 (interleaved).
        upload_reps = 4
        upload = {"bank0": [], "bank4": []}
        for rep in range(upload_reps):
            for name, buf in (("bank0", dma_b0), ("bank4", dma_b4)) if rep % 2 == 0 else \
                             (("bank4", dma_b4), ("bank0", dma_b0)):
                t0 = time.monotonic()
                raw.dma_write(buf.ep_paddr, blob6)
                dt = (time.monotonic() - t0) * 1000.0
                upload[name].append(dt)
        # Verify last upload payload by CRC/SHA on a read-back of bank0 and bank4.
        verify = {}
        for name, buf in (("bank0", dma_b0), ("bank4", dma_b4)):
            got = raw.dma_read(buf.ep_paddr, EXPERT_WEIGHT_BYTES)
            verify[name] = {"readback_sha256": _sha(got), "expected_sha256": _sha(blob6),
                            "ok": bool(got == blob6)}
        result["host_upload_6mib"] = {
            name: {
                "bytes": EXPERT_WEIGHT_BYTES,
                "samples_ms": vals,
                "min_ms": min(vals), "median_ms": statistics.median(vals),
                "mean_ms": round(statistics.fmean(vals), 4), "max_ms": max(vals),
                "median_MBps": round((EXPERT_WEIGHT_BYTES / 1e6) / (statistics.median(vals) / 1000.0), 3),
            }
            for name, vals in upload.items()
        }
        result["host_upload_readback"] = verify
        print("[perf-swap] upload " + json.dumps(
            {k: {"median_ms": v["median_ms"], "MBps": v["median_MBps"]}
             for k, v in result["host_upload_6mib"].items()}, ensure_ascii=False), flush=True)

        # Fixed-buffer swap: upload expert1 into slot0, rerun unchanged slot0 descriptor.
        swap_events = []

        def upload_expert_to_slot(expert: int, slot: dict, tag: str) -> dict:
            times = []
            t_total0 = time.monotonic()
            for w in ("Wg", "Wu", "Wd"):
                t0 = time.monotonic()
                raw.dma_write(slot[w].ep_paddr, blobs[expert][w])
                times.append(round((time.monotonic() - t0) * 1000.0, 4))
            total_ms = round((time.monotonic() - t_total0) * 1000.0, 4)
            return {"tag": tag, "expert": expert, "per_matrix_ms": dict(zip(("Wg", "Wu", "Wd"), times)),
                    "total_ms": total_ms}

        # Verify initial slot0 expert0 correctness output sha stored.
        rec0_initial = correctness["full_slot0"]["outputs"]
        dl = {"full_slot0": descs["full_slot0"], "full_slot1": descs["full_slot1"]}
        up1 = upload_expert_to_slot(1, slot0, "slot0_expert1")
        d = dl["full_slot0"]
        _fresh_header(raw, d["buf"], d["img"])
        jr = _run_desc(raw, d["buf"])
        hdr = RD.parse_l1_descriptor_header(raw.inline_read(d["buf"], 0x60))
        rec_slot0_expert1 = _read_outputs(raw, d["outputs"], scratch, out, "swap_slot0_expert1", refs[1])
        desc0_unchanged = _sha(d["img"]) == result["descriptor_sha256"]["full_slot0"]
        swap_events.append({
            "step": "upload_expert1_into_slot0_then_run_slot0_descriptor",
            "upload": up1, "job_id": jr.job_id,
            "card_elapsed_us": float(jr.card_elapsed_us),
            "descriptor_header": hdr,
            "descriptor_sha256_unchanged": desc0_unchanged,
            "outputs": rec_slot0_expert1,
            "all_budget_ok_vs_expert1": all(v["budget_ok_0p01_0p01"] for v in rec_slot0_expert1.values()),
            "bitwise_equal_slot1_outputs": {
                k: rec_slot0_expert1[k]["raw_sha256"] == correctness["full_slot1"]["outputs"][k]["raw_sha256"]
                for k in ("S", "Z", "F")
            },
            "differs_from_initial_expert0": {
                k: rec_slot0_expert1[k]["raw_sha256"] != rec0_initial[k]["raw_sha256"]
                for k in ("S", "Z", "F")
            },
        })
        print(f"[perf-swap] swap e1->slot0: upload_ms={up1['total_ms']} "
              f"ok_vs_e1={swap_events[-1]['all_budget_ok_vs_expert1']} "
              f"bitwise_slot1={all(swap_events[-1]['bitwise_equal_slot1_outputs'].values())}", flush=True)
        # Swap back expert0 into slot0 and verify restored output.
        up0 = upload_expert_to_slot(0, slot0, "slot0_expert0_restore")
        _fresh_header(raw, d["buf"], d["img"])
        jr = _run_desc(raw, d["buf"])
        hdr = RD.parse_l1_descriptor_header(raw.inline_read(d["buf"], 0x60))
        rec_slot0_expert0 = _read_outputs(raw, d["outputs"], scratch, out, "swap_slot0_expert0_restore", refs[0])
        swap_events.append({
            "step": "upload_expert0_into_slot0_then_run_slot0_descriptor",
            "upload": up0, "job_id": jr.job_id,
            "card_elapsed_us": float(jr.card_elapsed_us),
            "descriptor_header": hdr,
            "descriptor_sha256_unchanged": _sha(d["img"]) == result["descriptor_sha256"]["full_slot0"],
            "outputs": rec_slot0_expert0,
            "all_budget_ok_vs_expert0": all(v["budget_ok_0p01_0p01"] for v in rec_slot0_expert0.values()),
            "bitwise_equal_initial_slot0": {
                k: rec_slot0_expert0[k]["raw_sha256"] == rec0_initial[k]["raw_sha256"]
                for k in ("S", "Z", "F")
            },
        })
        result["swap"] = swap_events
        result["swap_ok"] = bool(all(
            ev.get("all_budget_ok_vs_expert1", ev.get("all_budget_ok_vs_expert0", False)) and
            ev["descriptor_sha256_unchanged"]
            for ev in swap_events
        ) and all(swap_events[0]["bitwise_equal_slot1_outputs"].values()))
        # Final readback sanity after timing/swap.
        result["final_outputs"] = _read_outputs(
            raw, descs["full_bank4"]["outputs"], scratch, out, "final_full_bank4", refs[0])
        result["ok"] = bool(
            result["baseline_correctness_ok"] and result["swap_ok"] and
            result["host_upload_readback"]["bank0"]["ok"] and
            result["host_upload_readback"]["bank4"]["ok"] and
            all(v["budget_ok_0p01_0p01"] for v in result["final_outputs"].values())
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
            if free_errors:
                result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["bank_stats_after_free_decoded"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(c): int(result["bank_stats_after_free_decoded"][str(c)]["used_bytes"]) - used0[c]
                        for c in range(8)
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
        "schema": result["schema"], "ok": result.get("ok"), "failure_class": result.get("failure_class"),
        "baseline_correctness_ok": result.get("baseline_correctness_ok"),
        "swap_ok": result.get("swap_ok"),
        "latency_us": {k: v["card_elapsed_us"]["median"]
                       for k, v in result.get("compute_latency", {}).items()},
        "upload_6mib": {k: {"median_ms": v["median_ms"], "MBps": v["median_MBps"]}
                        for k, v in result.get("host_upload_6mib", {}).items()},
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-EXT-BANKS perf swap")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
