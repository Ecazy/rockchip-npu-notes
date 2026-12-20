#!/usr/bin/env python3
"""Full W4A16 Expert FFN on device vs independent CPU references + FP16/G32/G128 comparison.

Runs the complete routed-expert FFN {S=SiLU(X@Wg), Z=S*(X@Wu), F=Z@Wd} for real
Layer-1 expert-0 weights on Core 0 / bank 0, M=8, and compares:
  * fp16        : original packed FP16 weights + toolkit-equivalent FP16 descriptors
  * w4a16_g32   : self-quantized W4A16 group32 payloads + reverse-engineered descriptors
  * w4a16_g128  : self-quantized W4A16 group128 payloads + reverse-engineered descriptors

Verification:
  * each variant's device output is checked against an independent CPU reference
    computed from that variant's exact dequantized weights (FP32 sequential matmul);
    Z and F use the previously frozen Stage-A full-FFN budgets.
  * accuracy impact is additionally reported against the original FP16-weight CPU
    reference (max_abs/RMSE/relative-L2/cosine), without hiding quantization error.
  * runtime: card elapsed us and host submit+wait wall for repeated reset/submit cycles.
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
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M = 8
HIDDEN = 2048
INTER = 512
VARIANTS = ("fp16", "w4a16_g32", "w4a16_g128")
W4_GROUPS = {"w4a16_g32": 32, "w4a16_g128": 128}
Z_ATOL, Z_RTOL = 0.005, 0.002
F_ATOL, F_RTOL = 0.01, 0.002
S_ATOL, S_RTOL = 0.005, 0.002


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str, device: str = DEVICE) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=device, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    return {str(b): {"total_bytes": int(ping["dram_banks"][b]["total_bytes"]) >> 32,
                     "used_bytes": int(ping["dram_banks"][b]["used_bytes"]) >> 32}
            for b in range(8)}


def _compile_plan(events: list[dict], *, variant: str, immediate_poll_limit: bool = False) -> bytes:
    if variant.startswith("w4a16_"):
        if immediate_poll_limit:
            return RD.compile_events_to_l1(
                events, prepend_init_prefix=True, append_final_poll=False,
                poll_limit=25_000_000, avoid_branch_512b_end=True,
                avoid_branch_tail_bytes=W4.W4_BRANCH_TAIL_BYTES, tail_core_reg="a4",
                poll_limit_immediate=25_000_000)
        return W4.compile_w4a16_l1(events)
    return RD.compile_events_to_l1(
        events, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=25_000_000, avoid_branch_512b_end=True, tail_core_reg="a4",
        poll_limit_immediate=(25_000_000 if immediate_poll_limit else None))


def _err_stats(actual: np.ndarray, ref: np.ndarray) -> dict:
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    d = a - r
    nr = float(np.linalg.norm(r.ravel()))
    na = float(np.linalg.norm(a.ravel()))
    denom = nr * na
    return {
        "max_abs": float(np.max(np.abs(d))),
        "mean_abs": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "rel_l2": float(np.linalg.norm(d.ravel()) / nr) if nr > 0 else None,
        "cosine": float(np.sum(a * r) / denom) if denom > 0 else None,
        "max_ref_abs": float(np.max(np.abs(r))),
        "rel_max_vs_ref_max": float(np.max(np.abs(d)) / np.max(np.abs(r))) if np.max(np.abs(r)) > 0 else None,
    }


def _stats_summary(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    s = np.sort(arr)
    return {
        "n": int(arr.size),
        "min": float(s[0]),
        "p50": float(np.median(s)),
        "mean": float(np.mean(s)),
        "max": float(s[-1]),
    }


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000,
        trials: int = 7, warmups: int = 2, immediate_poll_limit: bool = False) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-full-ffn-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "M": M, "K": HIDDEN, "N": INTER,
        "variants": list(VARIANTS),
        "frozen_budgets": {
            "source": "results/2026-12-20-moe-layer1-validation/p1_validation/single_expert/frozen_budget_stage_a.json",
            "S_informational": {"atol": S_ATOL, "rtol": S_RTOL},
            "Z": {"atol": Z_ATOL, "rtol": Z_RTOL},
            "F": {"atol": F_ATOL, "rtol": F_RTOL},
        },
        "runtime_trials": int(trials), "runtime_warmups": int(warmups),
        "compile_immediate_poll_limit": bool(immediate_poll_limit),
    }
    raw = None
    live: list = []
    used0 = None
    try:
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"
            return 4

        x8_path = ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"
        x8 = np.ascontiguousarray(np.load(x8_path), dtype=np.float16)
        if x8.shape != (M, HIDDEN):
            raise RuntimeError(f"bad input shape {x8.shape}")
        rs = np.random.RandomState(20261220)
        x8b = rs.normal(0.0, 0.05, (M, HIDDEN)).astype(np.float32).astype(np.float16)
        x0 = np.zeros((M, HIDDEN), dtype=np.float16)
        inputs = {"A": x8, "B": x8b, "Z": x0}
        result["inputs"] = {
            tag: {"sha256": _sha(np.ascontiguousarray(x, dtype="<f2").tobytes()),
                  "shape": list(x.shape), "max_abs": float(np.max(np.abs(x.astype(np.float32))))}
            for tag, x in inputs.items()
        }

        wg_fp16, wu_fp16, wd_fp16 = MF._load_expert_weight_fp16(ROOT1, 0, layer=1)
        fp16_weights = {
            "Wg": np.ascontiguousarray(wg_fp16, dtype=np.float32),
            "Wu": np.ascontiguousarray(wu_fp16, dtype=np.float32),
            "Wd": np.ascontiguousarray(wd_fp16, dtype=np.float32),
        }
        result["weight_source"] = {
            "archive": str(ROOT1),
            "expert": 0, "layer": 1,
            "shapes": {k: list(v.shape) for k, v in fp16_weights.items()},
        }

        payloads: dict[str, dict[str, bytes]] = {v: {} for v in VARIANTS}
        variant_weights: dict[str, dict[str, np.ndarray]] = {"fp16": fp16_weights}
        quant_meta: dict[str, dict] = {"fp16": {"format": "fp16_packed_compact16"}}
        for name in ("Wg", "Wu", "Wd"):
            payloads["fp16"][name] = np.ascontiguousarray(
                WP.pack_matrix(wg_fp16 if name == "Wg" else wu_fp16 if name == "Wu" else wd_fp16),
                dtype="<f2").tobytes()
        for var, group in W4_GROUPS.items():
            meta = {"format": "w4a16", "group": group, "has_zero_points": True, "weights": {}}
            deq = {}
            for name, arr in fp16_weights.items():
                k, n = arr.shape
                payload, info = W4.pack_w4a16(arr, group, include_zero_points=True)
                dec = W4.unpack_w4a16(payload, k, n, group)
                if not info["has_zero_points"] or not dec["has_zero_points"]:
                    raise RuntimeError(f"{var}/{name}: zero points missing")
                expected_w = 524288
                expected_meta = (n // 32) * ((k // group) // 2) * 160
                if info["weight_bytes"] != expected_w or info["metadata_bytes"] != expected_meta:
                    raise RuntimeError(f"{var}/{name}: unexpected payload sizes {info}")
                payloads[var][name] = payload
                deq[name] = np.ascontiguousarray(dec["W"], dtype=np.float32)
                (out / f"payload_{var}_{name}.bin").write_bytes(payload)
                meta["weights"][name] = {
                    **info,
                    "shape": [k, n],
                    "quantization": {
                        "scale_min": float(dec["scales"].min()),
                        "scale_max": float(dec["scales"].max()),
                        "zp_min": int(dec["zps"].min()),
                        "zp_max": int(dec["zps"].max()),
                        "q_min": int(dec["q"].min()),
                        "q_max": int(dec["q"].max()),
                    },
                    "dequant_vs_fp16_weight": _err_stats(dec["W"], arr),
                }
            variant_weights[var] = deq
            quant_meta[var] = meta
        result["weight_payloads"] = {
            var: {name: {"bytes": len(blob), "sha256": _sha(blob)}
                  for name, blob in d.items()}
            for var, d in payloads.items()
        }
        result["weight_quantization"] = quant_meta

        # Independent CPU references per input/variant (sequential FP32 accumulation).
        refs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        for tag, x in inputs.items():
            x32 = x.astype(np.float32)
            refs[tag] = {}
            for var in VARIANTS:
                wg_v, wu_v, wd_v = (variant_weights[var]["Wg"], variant_weights[var]["Wu"],
                                    variant_weights[var]["Wd"])
                r = MR.routed_expert_forward(x32, wg_v, wu_v, wd_v)
                refs[tag][var] = {
                    "S": MR.silu_fp32(r["G"]), "Z": r["Z"], "F": r["F"],
                    "G": r["G"], "U": r["U"],
                }
                for st in ("S", "Z", "F"):
                    np.save(out / f"ref_{tag}_{var}_{st}.npy",
                            np.ascontiguousarray(refs[tag][var][st], dtype=np.float32))
        result["references"] = {
            tag: {var: {st: _sha(np.ascontiguousarray(refs[tag][var][st], dtype="<f4").tobytes())
                        for st in ("S", "Z", "F")} for var in VARIANTS}
            for tag in inputs
        }
        # Offline quantization impact (CPU reference vs original FP16-weight reference).
        result["offline_accuracy"] = {
            tag: {
                var: {
                    "cpu_ref_vs_fp16_weight_ref": {
                        st: _err_stats(refs[tag][var][st], refs[tag]["fp16"][st])
                        for st in ("S", "Z", "F")
                    }
                }
                for var in VARIANTS
            }
            for tag in inputs
        }

        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4a16_full")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}

        intervals: list[tuple[str, int, int]] = []

        def alloc(size: int, bank: int, *, zero: bool = True, name: str = ""):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {b.bank_id} != {bank}")
            if int(b.local_addr) != (int(b.ep_paddr) & 0x3FFFFFFF):
                raise RuntimeError(f"local address mismatch for {name}")
            if int(b.local_addr) < 0 or int(b.local_addr) + int(size) > 1 << 30:
                raise RuntimeError(f"allocation outside core0 local window: {name}")
            for other, lo, hi in intervals:
                if not (int(b.local_addr) + int(size) <= lo or hi <= int(b.local_addr)):
                    raise RuntimeError(f"allocation overlap {name} with {other}")
            intervals.append((name, int(b.local_addr), int(b.local_addr) + int(size)))
            live.append(b)
            return b

        scratch_bufs = {}
        for name, size in (("x_row", M * HIDDEN * 2), ("xnative", M * HIDDEN * 2),
                           ("S", M * INTER * 2), ("Z", M * INTER * 2), ("F", M * HIDDEN * 2)):
            scratch_bufs[name] = alloc(size, 0, zero=(name in ("S", "Z", "F")), name=f"scratch_{name}")
        result["scratch"] = {
            name: {"local": hex(int(b.local_addr)), "ep": hex(int(b.ep_paddr)), "bytes": int(b.size)}
            for name, b in scratch_bufs.items()
        }

        weight_bufs: dict[str, dict[str, object]] = {}
        for var in VARIANTS:
            weight_bufs[var] = {}
            for name in ("Wg", "Wu", "Wd"):
                blob = payloads[var][name]
                b = alloc(len(blob), 0, zero=False, name=f"weight_{var}_{name}")
                raw.dma_write(b.ep_paddr, blob)
                back = raw.dma_read(b.ep_paddr, len(blob))
                if back != blob:
                    raise RuntimeError(f"weight readback mismatch {var}/{name}")
                weight_bufs[var][name] = {"buf": b, "local": int(b.local_addr),
                                          "ep": int(b.ep_paddr), "bytes": len(blob),
                                          "sha256": _sha(blob), "readback_ok": True}

        descriptions = {}
        for var in VARIANTS:
            base = {name: int(b.local_addr) for name, b in scratch_bufs.items()}
            for name in ("Wg", "Wu", "Wd"):
                base[name] = int(weight_bufs[var][name]["local"])
            if var == "fp16":
                events, outputs = ME.plan_buffers_and_events("full", base, M=M)
            else:
                events, outputs = W4.w4a16_plan_full_events(
                    base, M, HIDDEN, INTER, W4_GROUPS[var], has_zp=True)
            t0 = time.monotonic()
            img = _compile_plan(events, variant=var, immediate_poll_limit=immediate_poll_limit)
            compile_ms = (time.monotonic() - t0) * 1000.0
            meta = MC.descriptor_meta_from_image(img)
            dsize = ((len(img) + 255) // 256) * 256
            db = alloc(dsize, 0, zero=True, name=f"descriptor_{var}")
            if not MB._m4_branch_audit_ok(img, int(db.local_addr)):
                raise RuntimeError(f"branch audit failed for {var} local={hex(int(db.local_addr))}")
            tail_audit = W4.branch_tail_audit(img, int(db.local_addr))
            if var.startswith("w4a16_") and not tail_audit["ok"]:
                raise RuntimeError(f"branch tail audit failed for {var}: {tail_audit}")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            back = raw.dma_read(db.ep_paddr, len(img))
            if back != img:
                raise RuntimeError(f"descriptor readback mismatch {var}")
            (out / f"descriptor_{var}.bin").write_bytes(img)
            (out / f"plan_events_{var}.json").write_text(
                json.dumps({"variant": var, "M": M, "local_buffers": {k: hex(v) for k, v in base.items()},
                            "events": events}, separators=(",", ":")) + "\n")
            descriptions[var] = {
                "buf": db, "meta": meta, "bytes": len(img), "aligned_bytes": dsize,
                "local": hex(int(db.local_addr)), "ep": hex(int(db.ep_paddr)),
                "sha256": _sha(img), "event_count": len(events),
                "op_count": int(meta["op_count"]), "expected_polls": int(meta["expected_polls"]),
                "compile_ms": round(compile_ms, 4), "branch_audit_ok": True,
                "branch_tail_audit": tail_audit,
                "descriptor_readback_ok": True,
                "outputs": {k: list(v) for k, v in outputs.items()},
            }
        result["descriptors"] = {
            var: {k: v for k, v in d.items() if k != "buf"}
            for var, d in descriptions.items()
        }

        def _run_once(var: str, *, input_tag: str | None, timeout: int = timeout_ms) -> dict:
            desc = descriptions[var]["buf"]
            meta = descriptions[var]["meta"]
            if input_tag is not None:
                xb = np.ascontiguousarray(inputs[input_tag], dtype="<f2").tobytes()
                raw.dma_write(scratch_bufs["x_row"].ep_paddr, xb)
            reset = MC.reset_descriptor_telemetry(raw, desc, meta, verify=True)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, desc)], sync=False, timeout_ms=timeout)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr, _blob = MC.read_descriptor_header_dma(raw, desc)
            val = MC.validate_completion_header(hdr, expected_core=0, meta=meta)
            err_hex = raw.read_err_event().hex()
            return {
                "wall_ms": round(wall_ms, 4),
                "card_elapsed_us": float(jr_d.card_elapsed_us),
                "job_id": int(jr_s.job_id),
                "descriptor_header": hdr,
                "descriptor_completion_ok": bool(val["ok"]),
                "descriptor_validation": val,
                "reset_verified": bool(reset["reset_verified"]),
                "reset_pre_submit_header": reset["pre_submit_header"],
                "err_event_hex": err_hex,
                "host_elapsed_ms": float(jr_d.host_elapsed_ms),
            }

        # Main validated samples per input/variant.
        samples: dict[str, dict] = {}
        sample_raw_sha: dict[str, dict[str, str]] = {v: {} for v in VARIANTS}
        for var in VARIANTS:
            samples[var] = {}
            for tag in ("A", "B", "Z"):
                rec = _run_once(var, input_tag=tag)
                actuals = {}
                raw_shas = {}
                unpack_shas = {}
                for st, cols in (("S", INTER), ("Z", INTER), ("F", HIDDEN)):
                    raw_bytes = raw.dma_read(scratch_bufs[st].ep_paddr, M * cols * 2)
                    (out / f"actual_{tag}_{var}_{st}.bin").write_bytes(raw_bytes)
                    arr = ME.unpack_compact16(raw_bytes, M, cols).astype(np.float32)
                    np.save(out / f"actual_{tag}_{var}_{st}.npy", arr)
                    actuals[st] = arr
                    raw_shas[st] = _sha(raw_bytes)
                    unpack_shas[st] = _sha(np.ascontiguousarray(arr, dtype="<f4").tobytes())
                sample_raw_sha[var][tag] = raw_shas["F"]
                rec["raw_sha256"] = raw_shas
                rec["actual_sha256"] = unpack_shas
                rec["finite"] = {st: bool(np.isfinite(arr).all()) for st, arr in actuals.items()}
                rec["vs_variant_reference"] = {}
                for st, atol, rtol in (("S", S_ATOL, S_RTOL), ("Z", Z_ATOL, Z_RTOL), ("F", F_ATOL, F_RTOL)):
                    cmp = MR.compare_tensors(actuals[st], refs[tag][var][st], atol, rtol)
                    rec["vs_variant_reference"][st] = {
                        "ok": bool(cmp["ok"]),
                        "max_abs_error": float(cmp["max_abs_error"]),
                        "max_tolerance_ratio": float(cmp["max_tolerance_ratio"]),
                        "exceeds_count": int(cmp["exceeds_count"]),
                        "atol": atol, "rtol": rtol,
                    }
                rec["vs_fp16_weight_reference"] = {
                    st: _err_stats(actuals[st], refs[tag]["fp16"][st]) for st in ("S", "Z", "F")
                }
                budget_cmp = MR.compare_tensors(actuals["F"], refs[tag]["fp16"]["F"], F_ATOL, F_RTOL)
                rec["vs_fp16_weight_reference"]["F_frozen_budget"] = {
                    "ok": bool(budget_cmp["ok"]),
                    "max_tolerance_ratio": float(budget_cmp["max_tolerance_ratio"]),
                    "exceeds_count": int(budget_cmp["exceeds_count"]),
                }
                rec["ok"] = bool(
                    rec["descriptor_completion_ok"] and rec["reset_verified"]
                    and rec["err_event_hex"] == "00" * 32
                    and all(rec["finite"].values())
                    and rec["vs_variant_reference"]["S"]["ok"]
                    and rec["vs_variant_reference"]["Z"]["ok"]
                    and rec["vs_variant_reference"]["F"]["ok"]
                )
                samples[var][tag] = rec
        result["samples"] = samples

        # Determinism: A vs repeated trials (validated after timing loop).

        # Runtime: warm up every variant, then interleave timed trials to reduce drift bias.
        timing_warmups = []
        for var in VARIANTS:
            for wi in range(warmups):
                r = _run_once(var, input_tag=("A" if wi == 0 else None))
                timing_warmups.append({"variant": var, "warmup": wi,
                                       **{k: r[k] for k in ("wall_ms", "card_elapsed_us",
                                                            "descriptor_completion_ok",
                                                            "descriptor_header",
                                                            "descriptor_validation",
                                                            "reset_verified", "err_event_hex")}})
        trial_records = {v: [] for v in VARIANTS}
        for ti in range(trials):
            for var in VARIANTS:
                r = _run_once(var, input_tag=None)
                fraw = raw.dma_read(scratch_bufs["F"].ep_paddr, M * HIDDEN * 2)
                fsha = _sha(fraw)
                trial_records[var].append({
                    **{k: r[k] for k in ("wall_ms", "card_elapsed_us", "job_id",
                                         "descriptor_completion_ok", "descriptor_header",
                                         "descriptor_validation", "reset_verified",
                                         "err_event_hex")},
                    "F_raw_sha256": fsha,
                })
        result["runtime_warmups"] = timing_warmups
        result["runtime_trials"] = trial_records

        timing_summary = {}
        base_card = float(np.median([r["card_elapsed_us"] for r in trial_records["fp16"]]))
        base_wall = float(np.median([r["wall_ms"] for r in trial_records["fp16"]]))
        for var in VARIANTS:
            cards = [r["card_elapsed_us"] for r in trial_records[var]]
            walls = [r["wall_ms"] for r in trial_records[var]]
            comp_ok = all(r["descriptor_completion_ok"] and r["reset_verified"]
                          and r["err_event_hex"] == "00" * 32 for r in trial_records[var])
            det = len({r["F_raw_sha256"] for r in trial_records[var]}) == 1
            det_match_sample = all(r["F_raw_sha256"] == sample_raw_sha[var]["A"]
                                   for r in trial_records[var])
            timing_summary[var] = {
                "card_elapsed_us": _stats_summary(cards),
                "wall_ms": _stats_summary(walls),
                "all_completions_ok": bool(comp_ok),
                "deterministic_F_raw_sha256": bool(det),
                "trials_match_sample_A_F_sha256": bool(det_match_sample),
                "F_raw_sha256": sorted({r["F_raw_sha256"] for r in trial_records[var]}),
                "card_speedup_vs_fp16_median": (base_card / float(np.median(cards))) if np.median(cards) > 0 else None,
                "wall_speedup_vs_fp16_median": (base_wall / float(np.median(walls))) if np.median(walls) > 0 else None,
            }
        result["runtime_summary"] = timing_summary

        # Determinism across submissions: sample A vs sample B/Z distinct; repeated A equal.
        result["determinism"] = {
            var: {
                "sample_A_eq_trials_F_sha256": timing_summary[var]["trials_match_sample_A_F_sha256"],
                "sample_A_ne_B_F_sha256": sample_raw_sha[var]["A"] != sample_raw_sha[var]["B"],
            } for var in VARIANTS
        }

        # Clear verification failure classification without discarding evidence.
        verification_ok = all(
            samples[var][tag]["ok"] for var in VARIANTS for tag in ("A", "B", "Z")
        )
        runtime_ok = all(
            timing_summary[var]["all_completions_ok"]
            and timing_summary[var]["deterministic_F_raw_sha256"]
            and timing_summary[var]["trials_match_sample_A_F_sha256"]
            for var in VARIANTS
        )
        det_ok = all(result["determinism"][var]["sample_A_eq_trials_F_sha256"]
                     and result["determinism"][var]["sample_A_ne_B_F_sha256"] for var in VARIANTS)
        result["verification_ok"] = bool(verification_ok)
        result["runtime_ok"] = bool(runtime_ok)
        result["determinism_ok"] = bool(det_ok)
        result["ok"] = bool(verification_ok and runtime_ok and det_ok)
        if not result["ok"]:
            result["failure_class"] = "verification"
        result["comparison_note"] = (
            "Device-vs-variant-reference checks use each variant's exact dequantized weights "
            "for W4A16 (fp16 weights for fp16), with the frozen Stage-A S/Z/F budgets. "
            "Device-vs-original-FP16-weight statistics quantify model approximation and are "
            "reported separately, not used as device correctness failure."
        )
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
                result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)}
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
            result["failure_class"] = result.get("failure_class") or "health_after"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
        if (result.get("leak_ok") is False or result.get("err_event_zero") is False
                or result.get("free_errors")):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "samples": {
            var: {tag: {"ok": rec["ok"], "card_elapsed_us": rec["card_elapsed_us"],
                        "wall_ms": rec["wall_ms"],
                        "F_max_abs": rec["vs_variant_reference"]["F"]["max_abs_error"],
                        "F_ratio": rec["vs_variant_reference"]["F"]["max_tolerance_ratio"],
                        "Z_max_abs": rec["vs_variant_reference"]["Z"]["max_abs_error"]}
                  for tag, rec in tag_recs.items()}
            for var, tag_recs in (result.get("samples") or {}).items()
        },
        "runtime_summary": result.get("runtime_summary"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 full FFN")
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--immediate-poll-limit", action="store_true")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device, trials=a.trials, warmups=a.warmups,
               immediate_poll_limit=a.immediate_poll_limit)


if __name__ == "__main__":
    raise SystemExit(main())
