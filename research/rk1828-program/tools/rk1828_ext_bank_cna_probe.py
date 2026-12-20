#!/usr/bin/env python3
"""Probe CNA weight-path access to extended DRAM banks 4-7 with one-variable DDMA selector scans."""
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
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
L1_ROOT = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
BANK = 4
M = 8
HIDDEN = 2048
INTER = 512
REG_ADDR_BY_INDEX = {
    1: 0xFFF02444, 2: 0xFFF02448, 3: 0xFFF0244C,
    4: 0xFFF024A0, 5: 0xFFF024A4, 6: 0xFFF024A8, 7: 0xFFF024AC,
}
ADDR_IDX = 7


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


def _set_field(value: int, lo: int, width: int, field: int) -> int:
    mask = ((1 << width) - 1) << lo
    return (value & ~mask) | ((field & ((1 << width) - 1)) << lo)


def _path_config(case: dict) -> list[dict]:
    if not case.get("patch"):
        return []
    field_name = case["field"]
    port = case["port"]
    addr_idx = int(case.get("addr_idx", ADDR_IDX))
    bank = int(case.get("bank", BANK))
    addr_val = (0x400000000 + bank * 0x40000000) >> 8
    specs = {
        "RD_KDMA0": (0, 2, "KDMA", 0, 3),
        "RD_KDMA1": (2, 2, "KDMA", 0, 3),
        "RD_FDMA": (4, 2, "FDMA", 4, 3),
        "RD_PDMA": (6, 2, "PDMA", 8, 3),
    }
    axi_lo, axi_w, addr_name, addr_lo, addr_w = specs[field_name]
    axi = _set_field(EX.DEFAULT_AXI_SEL, axi_lo, axi_w, 3)
    addr_sel = _set_field(0, addr_lo, addr_w, addr_idx)
    reg_addr = REG_ADDR_BY_INDEX[addr_idx]
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": axi},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": addr_sel},
        {"kind": "w", "addr": reg_addr, "value": addr_val},
    ]


def _path_restore(case: dict) -> list[dict]:
    if not case.get("patch"):
        return []
    addr_idx = int(case.get("addr_idx", ADDR_IDX))
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
        {"kind": "w", "addr": REG_ADDR_BY_INDEX[addr_idx], "value": 0},
    ]


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-ext-bank-cna-probe-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device, "bank": BANK,
        "cases_requested": ["baseline_local", "bank4_default_path",
                            "bank4_kdma0", "bank4_kdma1", "bank4_fdma", "bank4_pdma"],
    }
    raw = None; live = []; used0 = None; safe = True
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_cna")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(8)}
        # Load frozen layer-1 expert0 case input/weights/ref
        x8 = np.load(L1_ROOT / "p1_validation/single_expert/expert0_T8_input.npy")
        if x8.shape != (M, HIDDEN) or x8.dtype != np.float16:
            raise RuntimeError(f"bad input {x8.shape} {x8.dtype}")
        ref_G = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_G.npy").astype(np.float32)
        wg_packed = (L1_ROOT / "experts/expert0/weights/packed/Wg.packed.bin").read_bytes()
        wg_unpacked = WP.unpack_matrix(np.frombuffer(wg_packed, dtype="<f2").copy(), HIDDEN, INTER)
        # allocate first on bank4 and bank0 so their first-alloc local addresses align for negative control
        wg4 = raw.alloc_dram(len(wg_packed), bank_id=BANK, align=256, zero=False, track=False); live.append(wg4)
        decoy0 = raw.alloc_dram(len(wg_packed), bank_id=0, align=256, zero=True, track=False); live.append(decoy0)
        wg0 = raw.alloc_dram(len(wg_packed), bank_id=0, align=256, zero=False, track=False); live.append(wg0)
        raw.dma_write(wg4.ep_paddr, wg_packed)
        raw.dma_write(wg0.ep_paddr, wg_packed)
        raw.dma_write(decoy0.ep_paddr, b"\x00" * len(wg_packed))
        base_bufs = {}
        for name, size, zero in (("x_row", M * HIDDEN * 2, True),
                                 ("xnative", M * HIDDEN * 2, True),
                                 ("G", M * INTER * 2, True)):
            b = raw.alloc_dram(size, bank_id=0, align=256, zero=zero, track=False); live.append(b)
            base_bufs[name] = b
        raw.dma_write(base_bufs["x_row"].ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())
        layout = {
            "wg0_local": hex(int(wg0.local_addr)), "wg0_ep": hex(int(wg0.ep_paddr)),
            "wg4_local": hex(int(wg4.local_addr)), "wg4_ep": hex(int(wg4.ep_paddr)),
            "decoy0_local": hex(int(decoy0.local_addr)), "decoy0_ep": hex(int(decoy0.ep_paddr)),
            "wg4_local_equals_decoy0_local": bool(int(wg4.local_addr) == int(decoy0.local_addr)),
            "x_row_local": hex(int(base_bufs["x_row"].local_addr)),
            "xnative_local": hex(int(base_bufs["xnative"].local_addr)),
            "G_local": hex(int(base_bufs["G"].local_addr)),
        }
        result["layout"] = layout
        cases = [
            {"name": "baseline_local", "patch": False, "weight_target": "bank0", "expect_match": True},
            {"name": "bank4_default_path", "patch": False, "weight_target": "bank4", "expect_match": False},
            {"name": "bank4_kdma0", "patch": True, "field": "RD_KDMA0", "port": "KDMA", "weight_target": "bank4"},
            {"name": "bank4_kdma1", "patch": True, "field": "RD_KDMA1", "port": "KDMA", "weight_target": "bank4"},
            {"name": "bank4_fdma", "patch": True, "field": "RD_FDMA", "port": "FDMA", "weight_target": "bank4"},
            {"name": "bank4_pdma", "patch": True, "field": "RD_PDMA", "port": "PDMA", "weight_target": "bank4"},
        ]
        base = {name: int(b.local_addr) for name, b in base_bufs.items()}
        baseline_out = None
        results = []
        for case in cases:
            base_case = dict(base)
            base_case["Wg"] = int(wg4.local_addr) if case["weight_target"] == "bank4" else int(wg0.local_addr)
            events, outputs = ME.plan_buffers_and_events("G", base_case, M=M)
            events = _path_config(case) + events + _path_restore(case)
            img = ME.compile_plan(events, poll_limit=25_000_000)
            dsize = ((len(img) + 255) // 256) * 256
            desc = raw.alloc_dram(dsize, bank_id=0, align=256, zero=True, track=False); live.append(desc)
            raw.dma_write(desc.ep_paddr, img)
            raw.backend.dcache_maint(desc.ep_paddr, len(img), 2)
            # clear output buffer before each case
            raw.dma_write(base_bufs["G"].ep_paddr, b"\x00" * (M * INTER * 2))
            t0 = time.monotonic(); safe = False
            try:
                jr_s = raw.raw_submit_descriptors_multi([(0, desc)], sync=False, timeout_ms=2000)
                RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=2000)
                RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
                safe = True
                header = RD.parse_l1_descriptor_header(raw.inline_read(desc, 0x60))
                raw_out = raw.dma_read(base_bufs["G"].ep_paddr, M * INTER * 2)
                actual = ME.unpack_compact16(raw_out, M, INTER).astype(np.float32)
                diff = np.abs(actual - ref_G)
                max_abs = float(diff.max())
                rep = MR.compare_tensors(actual, ref_G, 0.01, 0.01)
                rec = {
                    "name": case["name"], "case": case, "weight_target": case["weight_target"],
                    "weights_local_used": hex(base_case["Wg"]),
                    "descriptor_bytes": len(img), "descriptor_sha256": _sha(img),
                    "descriptor_header": header,
                    "job_id": jr_s.job_id, "card_elapsed_us": float(jr_d.card_elapsed_us),
                    "job_wall_ms": round((time.monotonic() - t0) * 1000.0, 4),
                    "output_min": float(actual.min()), "output_max": float(actual.max()),
                    "output_mean": float(actual.mean()), "output_std": float(actual.std()),
                    "output_sha256": _sha(raw_out), "max_abs_vs_ref": max_abs,
                    "budget_ok_0p01_0p01": bool(rep["ok"]),
                    "max_tolerance_ratio": float(rep.get("max_tolerance_ratio", float("nan"))),
                    "output_sha256_matches_baseline": (baseline_out is not None and _sha(raw_out) == baseline_out),
                }
                if baseline_out is None:
                    baseline_out = _sha(raw_out)
                (out / f"{case['name']}_G_actual_fp16.npy").write_bytes(raw_out)
                results.append(rec)
                print(f"[cna-probe] {case['name']}: max_abs={max_abs:.6g} budget={rep['ok']} "
                      f"std={float(actual.std()):.4g} header_status={header.get('status')}", flush=True)
            finally:
                raw.free(int(desc.ep_paddr)); live.remove(desc)
        result["cases"] = results
        result["baseline_ok"] = bool(results and results[0]["budget_ok_0p01_0p01"])
        result["any_extended_cna_match"] = any(r["budget_ok_0p01_0p01"] for r in results[1:])
        result["ok"] = bool(result["baseline_ok"])
        if not result["baseline_ok"]:
            result["failure_class"] = "baseline_failed"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
    finally:
        if raw is not None:
            if safe and live:
                for b in reversed(live):
                    try: raw.free(int(b.ep_paddr))
                    except BaseException as exc: result.setdefault("free_errors", []).append(str(exc))
                live.clear()
            try:
                p = raw.ping()
                if used0 is not None:
                    result["used_bytes_after_free"] = {str(c): int(p["dram_banks"][c]["used_bytes"]) for c in range(8)}
                    result["leak_bytes_banks"] = {str(c): result["used_bytes_after_free"][str(c)] - used0[c] for c in range(8)}
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc)
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after", device); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False:
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"), "layout": result.get("layout"),
                      "cases": [{k: c.get(k) for k in ("name", "max_abs_vs_ref", "budget_ok_0p01_0p01", "max_tolerance_ratio", "output_std")} for c in result.get("cases", [])],
                      "any_extended_cna_match": result.get("any_extended_cna_match"),
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-EXT-BANKS cna probe")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
