#!/usr/bin/env python3
"""Autonomous W4A16 single projection (G = X @ Wg) on device, independent CPU reference.

Validates the reverse-engineered W4A16 packing/metadata layout and descriptor fields with
real Layer-1 expert-0 gate/up matrix Wg (shape [2048,512]) on Core 0, bank 0, M=8.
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
GROUP = 32
ATOL = 0.01
RTOL = 0.01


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


def _compile_plan_no_a2_hazard(events):
    return W4.compile_w4a16_l1(events)


def build_projection_events(base: dict, group: int, has_zp: bool):
    pb = ME.PlanBuilder()
    pb.load(base["x_row"], base["xnative"], M, HIDDEN)
    pb.events.extend(W4.w4a16_gemm_plain_events(
        base["xnative"], base["weight"], base["G"], M, INTER, HIDDEN, group, has_zp=has_zp))
    return pb.events


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000, group: int = GROUP) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-w4a16-projection-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "M": M, "K": HIDDEN, "N": INTER, "group": group,
        "atol": ATOL, "rtol": RTOL,
    }
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        # Inputs: archived T8 window + deterministic second input + zero input control.
        x8_path = ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"
        x8 = np.ascontiguousarray(np.load(x8_path), dtype=np.float16)
        if x8.shape != (M, HIDDEN):
            raise RuntimeError(f"bad input shape {x8.shape}")
        rs = np.random.RandomState(20261220)
        x8b = (rs.normal(0.0, 0.05, (M, HIDDEN)).astype(np.float32)).astype(np.float16)
        x0 = np.zeros((M, HIDDEN), dtype=np.float16)
        # Load real Layer-1 expert-0 weights and quantize Wg.
        wg_fp16, wu_fp16, wd_fp16 = MF._load_expert_weight_fp16(ROOT1, 0, layer=1)
        wg32 = np.ascontiguousarray(wg_fp16, dtype=np.float32)
        payload, pack_info = W4.pack_w4a16(wg32, group, include_zero_points=True)
        dec = W4.unpack_w4a16(payload, HIDDEN, INTER, group)
        w_deq = dec["W"].astype(np.float32)
        np.save(out / "Wg_fp16_source.npy", wg_fp16)
        (out / f"Wg_w4a16_g{group}.payload.bin").write_bytes(payload)
        result["weights"] = {
            "source": "layer1 expert0 Wg (converted FP16)",
            "pack": pack_info,
            "quantization": {
                "scale_min": float(dec["scales"].min()), "scale_max": float(dec["scales"].max()),
                "zp_min": int(dec["zps"].min()), "zp_max": int(dec["zps"].max()),
                "dequant_max_abs_vs_fp16": float(np.max(np.abs(w_deq - wg32))),
                "dequant_mean_abs_vs_fp16": float(np.mean(np.abs(w_deq - wg32))),
            },
        }
        # Independent CPU references.
        refs = {}
        for tag, x in (("A", x8), ("B", x8b), ("Z", x0)):
            x32 = x.astype(np.float32)
            ref_w4 = MR.sequential_fp32_matmul(x32, w_deq) if hasattr(MR, "sequential_fp32_matmul") else (x32 @ w_deq)
            ref_fp16w = x32 @ wg32
            refs[tag] = {
                "w4a16_dequant_ref": np.asarray(ref_w4, dtype=np.float32),
                "fp16_weight_ref": np.asarray(ref_fp16w, dtype=np.float32),
            }
            np.save(out / f"ref_{tag}_w4a16.npy", refs[tag]["w4a16_dequant_ref"])
            np.save(out / f"ref_{tag}_fp16w.npy", refs[tag]["fp16_weight_ref"])
        result["references"] = {
            tag: {
                "w4a16_ref_sha256": _sha(np.ascontiguousarray(v["w4a16_dequant_ref"], dtype="<f4").tobytes()),
                "fp16w_ref_sha256": _sha(np.ascontiguousarray(v["fp16_weight_ref"], dtype="<f4").tobytes()),
                "w4a16_vs_fp16w_max_abs": float(np.max(np.abs(v["w4a16_dequant_ref"] - v["fp16_weight_ref"]))),
            } for tag, v in refs.items()
        }
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4a16_projection")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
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
            "x_row": alloc(M * HIDDEN * 2, 0),
            "xnative": alloc(M * HIDDEN * 2, 0),
            "G": alloc(M * INTER * 2, 0),
        }
        weight_buf = alloc(len(payload), 0, zero=False)
        raw.dma_write(weight_buf.ep_paddr, payload)
        base = {k: int(v.local_addr) for k, v in scratch.items()}
        base["weight"] = int(weight_buf.local_addr)
        events = build_projection_events(base, group, True)
        t_comp = time.monotonic()
        img = _compile_plan_no_a2_hazard(events)
        compile_ms = (time.monotonic() - t_comp) * 1000.0
        meta = MC.descriptor_meta_from_image(img)
        dsize = ((len(img) + 255) // 256) * 256
        desc = None
        result["descriptor"] = {
            "bytes": len(img), "op_count": int(meta["op_count"]), "compile_ms": round(compile_ms, 4),
            "sha256": _sha(img), "descriptor_bytes_aligned": dsize,
            "events": events,
        }
        result["layout"] = {
            "scratch": {k: {"local": hex(int(v.local_addr)), "ep": hex(int(v.ep_paddr))}
                        for k, v in scratch.items()},
            "weight": {"local": hex(int(weight_buf.local_addr)), "ep": hex(int(weight_buf.ep_paddr)),
                       "bytes": int(weight_buf.size)},
            "descriptor": {"local": None, "ep": None, "bytes": dsize},
        }

        def run_one(tag: str, x: np.ndarray, use_desc=None, use_meta=None, use_img=None):
            if use_desc is None:
                use_meta = meta
                use_img = img
                use_desc = alloc(dsize, 0, zero=True)
                if not MB._m4_branch_audit_ok(use_img, int(use_desc.local_addr)):
                    raise RuntimeError(f"branch audit failed tag={tag} local={hex(int(use_desc.local_addr))}")
                raw.dma_write(use_desc.ep_paddr, use_img)
                raw.backend.dcache_maint(use_desc.ep_paddr, len(use_img), 2)
            raw.dma_write(scratch["x_row"].ep_paddr, np.ascontiguousarray(x).astype("<f2").tobytes())
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, use_desc)], sync=False, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr0, hdr_blob = MC.read_descriptor_header_dma(raw, use_desc)
            raw.backend.dcache_maint(use_desc.ep_paddr + 0x40, 64, 2)
            time.sleep(0.01)
            hdr, hdr_blob = MC.read_descriptor_header_dma(raw, use_desc)
            raw.backend.dcache_maint(use_desc.ep_paddr + 0x40, 64, 2)
            time.sleep(0.01)
            hdr2, _ = MC.read_descriptor_header_dma(raw, use_desc)
            (out / f"desc_header_{tag}.bin").write_bytes(hdr_blob)
            val = MC.validate_completion_header(hdr, expected_core=0, meta=use_meta)
            val2 = MC.validate_completion_header(hdr2, expected_core=0, meta=use_meta)
            if not val["ok"]:
                result.setdefault("completion_failures", {})[tag] = {
                    "header": hdr, "validation": val,
                    "job_submit": jr_s.to_diagnostic_dict(),
                    "job_wait": jr_d.to_diagnostic_dict(),
                    "err_event_hex": raw.read_err_event().hex(),
                }
            raw_bytes = raw.dma_read(scratch["G"].ep_paddr, M * INTER * 2)
            (out / f"G_{tag}_raw.bin").write_bytes(raw_bytes)
            actual = ME.unpack_compact16(raw_bytes, M, INTER).astype(np.float32)
            np.save(out / f"G_{tag}_actual.npy", actual)
            ref_tag = tag[0] if tag in ("A1", "A2", "B1", "Z1") else "A"
            if tag == "fp16_control_A":
                ref_w4 = refs["A"]["w4a16_dequant_ref"]
                ref_fp = refs["A"]["fp16_weight_ref"]
            else:
                ref_w4 = refs[ref_tag]["w4a16_dequant_ref"]
                ref_fp = refs[ref_tag]["fp16_weight_ref"]
            rep = MR.compare_tensors(actual, ref_w4, ATOL, RTOL)
            rep_fp = MR.compare_tensors(actual, ref_fp, ATOL, RTOL)
            if tag == "fp16_control_A":
                rep = rep_fp
                ok_val = bool(rep_fp["ok"] and np.isfinite(actual).all())
            else:
                ok_val = bool(rep["ok"] and np.isfinite(actual).all())
            rec = {
                "ok": ok_val,
                "descriptor_local": hex(int(use_desc.local_addr)),
                "wall_ms": round(wall_ms, 4),
                "card_elapsed_us": float(jr_d.card_elapsed_us),
                "raw_sha256": _sha(raw_bytes),
                "actual_sha256": _sha(np.ascontiguousarray(actual, dtype="<f4").tobytes()),
                "max_abs_vs_w4a16_ref": float(np.max(np.abs(actual - ref_w4))),
                "max_tolerance_ratio_vs_w4a16_ref": float(rep["max_tolerance_ratio"]),
                "w4a16_ref_ok": bool(rep["ok"]),
                "max_abs_vs_fp16w_ref": float(np.max(np.abs(actual - ref_fp))),
                "max_tolerance_ratio_vs_fp16w_ref": float(rep_fp["max_tolerance_ratio"]),
                "fp16w_ref_ok": bool(rep_fp["ok"]),
                "finite": bool(np.isfinite(actual).all()),
                "descriptor_header": hdr,
                "descriptor_header_first": hdr0,
                "descriptor_header_second_maint": hdr2,
                "descriptor_completion_ok": bool(val2["ok"]),
                "err_event_hex": raw.read_err_event().hex(),
            }
            return rec

        samples = {}
        for tag, x in (("A1", x8), ("A2", x8), ("B1", x8b), ("Z1", x0)):
            base_tag = tag[0]
            xx = x8 if base_tag == "A" else (x8b if base_tag == "B" else x0)
            samples[tag] = run_one(tag, xx)
            samples[tag]["vs_ref_tag"] = base_tag
        result["samples"] = samples
        result["determinism_A1_eq_A2_sha256"] = bool(
            samples["A1"]["raw_sha256"] == samples["A2"]["raw_sha256"])
        # FP16 control with packed Wg, same probe path, to separate probe/telemetry issues.
        wfp16_buf = alloc(2 * 1024 * 1024, 0, zero=False)
        packed16 = np.ascontiguousarray(WP.pack_matrix(wg_fp16), dtype="<f2").tobytes()
        raw.dma_write(wfp16_buf.ep_paddr, packed16)
        ev16, _ = ME.plan_buffers_and_events(
            "G", {**{k: base[k] for k in ("x_row", "xnative", "G")}, "Wg": int(wfp16_buf.local_addr)}, M=M)
        img16 = _compile_plan_no_a2_hazard(ev16)
        meta16 = MC.descriptor_meta_from_image(img16)
        desc16 = alloc(((len(img16) + 255) // 256) * 256, 0, zero=True)
        if not MB._m4_branch_audit_ok(img16, int(desc16.local_addr)):
            raise RuntimeError("branch audit failed for FP16 control")
        raw.dma_write(desc16.ep_paddr, img16)
        raw.backend.dcache_maint(desc16.ep_paddr, len(img16), 2)
        ctrl = run_one("fp16_control_A", x8, use_desc=desc16, use_meta=meta16, use_img=img16)
        # compare fp16 control actual against original FP16 weight reference
        ctrl_actual = np.load(out / "G_fp16_control_A_actual.npy")
        ctrl["max_abs_vs_fp16w_ref"] = float(np.max(np.abs(ctrl_actual - refs["A"]["fp16_weight_ref"])))
        result["fp16_control_A"] = ctrl
        result["ok"] = bool(
            samples["A1"]["ok"] and samples["A2"]["ok"] and samples["B1"]["ok"] and
            samples["Z1"]["ok"] and
            result["determinism_A1_eq_A2_sha256"] and
            samples["A1"]["raw_sha256"] != samples["B1"]["raw_sha256"] and
            all(s["err_event_hex"] == "00" * 32 for s in samples.values()) and
            ctrl["ok"] and ctrl["max_abs_vs_fp16w_ref"] < 0.01)
        if not result["ok"]:
            result["failure_class"] = "verification"
        result["comparison_note"] = (
            "w4a16 reference uses our unpacked (q+zp)*scale weights; fp16w reference uses the "
            "original FP16 weights; both compared at 0.01/0.01 budget.")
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
                p = raw.ping(); result["raw_ping_after"] = p
                result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)}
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
            ha = _health(out, "after", device); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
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
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "samples": {k: {kk: v[kk] for kk in (
            "ok", "wall_ms", "card_elapsed_us", "max_abs_vs_w4a16_ref",
            "max_tolerance_ratio_vs_w4a16_ref", "max_abs_vs_fp16w_ref",
            "max_tolerance_ratio_vs_fp16w_ref")} for k, v in (result.get("samples") or {}).items()},
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 projection")
    ap.add_argument("--group", type=int, default=GROUP, choices=[32, 64, 128])
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device, group=a.group)


if __name__ == "__main__":
    raise SystemExit(main())
