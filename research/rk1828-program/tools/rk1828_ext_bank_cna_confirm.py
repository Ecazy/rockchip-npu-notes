#!/usr/bin/env python3
"""Confirmation of CNA weight reads from extended DRAM banks 4-7 via RD_KDMA0 path3."""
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_ext_bank_cna_probe as CNA  # noqa: E402
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
L1_ROOT = CNA.L1_ROOT
M = 8; HIDDEN = 2048; INTER = 512
REG_BY_IDX = CNA.REG_ADDR_BY_INDEX


def _path_events(field: str, addr_idx: int, bank: int) -> list[dict]:
    specs = {
        "RD_KDMA0": (0, 2, 0, 3),
        "RD_KDMA1": (2, 2, 0, 3),
        "RD_FDMA": (4, 2, 4, 3),
        "RD_PDMA": (6, 2, 8, 3),
    }
    axi_lo, axi_w, addr_lo, addr_w = specs[field]
    addr_val = (0x400000000 + int(bank) * 0x40000000) >> 8
    axi = CNA._set_field(EX.DEFAULT_AXI_SEL, axi_lo, axi_w, 3)
    addr_sel = CNA._set_field(0, addr_lo, addr_w, int(addr_idx))
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": axi},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": addr_sel},
        {"kind": "w", "addr": REG_BY_IDX[int(addr_idx)], "value": addr_val},
    ]


def _restore_events(addr_idx: int) -> list[dict]:
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
        {"kind": "w", "addr": REG_BY_IDX[int(addr_idx)], "value": 0},
    ]


def _run_plan(raw, out: Path, name: str, kind: str, base: dict, path_events: list[dict],
              restore_events: list[dict], out_bufs: dict, arrays: dict) -> dict:
    events, outputs = ME.plan_buffers_and_events(kind, base, M=M)
    events = path_events + events + restore_events
    img = ME.compile_plan(events, poll_limit=25_000_000)
    dsize = ((len(img) + 255) // 256) * 256
    desc = raw.alloc_dram(dsize, bank_id=0, align=256, zero=True, track=False)
    try:
        raw.dma_write(desc.ep_paddr, img)
        raw.backend.dcache_maint(desc.ep_paddr, len(img), 2)
        for nm, (rows, cols), buf in out_bufs:
            raw.dma_write(buf.ep_paddr, b"\x00" * (rows * cols * 2))
        t0 = time.monotonic()
        jr_s = raw.raw_submit_descriptors_multi([(0, desc)], sync=False, timeout_ms=2500)
        RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=2500)
        RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
        wall_ms = (time.monotonic() - t0) * 1000.0
        hdr = RD.parse_l1_descriptor_header(raw.inline_read(desc, 0x60))
        rec = {"name": name, "kind": kind, "descriptor_bytes": len(img),
               "descriptor_sha256": hashlib.sha256(img).hexdigest(),
               "descriptor_header": hdr, "job_id": jr_s.job_id,
               "card_elapsed_us": float(jr_d.card_elapsed_us),
               "job_wall_ms": round(wall_ms, 4), "outputs": {}}
        for nm, (rows, cols), buf in out_bufs:
            raw_out = raw.dma_read(buf.ep_paddr, rows * cols * 2)
            actual = ME.unpack_compact16(raw_out, rows, cols).astype(np.float32)
            ref = arrays[nm]["ref"]
            rep = MR.compare_tensors(actual, ref, 0.01, 0.01)
            (out / f"{name}_{nm}_actual_fp16.bin").write_bytes(raw_out)
            rec["outputs"][nm] = {
                "output_sha256": hashlib.sha256(raw_out).hexdigest(),
                "max_abs_vs_ref": float(np.max(np.abs(actual - ref))),
                "budget_ok_0p01_0p01": bool(rep["ok"]),
                "max_tolerance_ratio": float(rep.get("max_tolerance_ratio", float("nan"))),
                "finite": bool(np.isfinite(actual).all()),
            }
        return rec
    finally:
        raw.free(int(desc.ep_paddr))


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-ext-bank-cna-confirm-v1",
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "ok": False, "device": device}
    raw = None; live = []; used0 = None; safe = True
    try:
        hb = CNA._health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_cna_confirm")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(8)}
        x8 = np.load(L1_ROOT / "p1_validation/single_expert/expert0_T8_input.npy")
        ref_G = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_G.npy").astype(np.float32)
        ref_Z = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_Z.npy").astype(np.float32)
        ref_F = np.load(L1_ROOT / "p1_validation/single_expert/ref/expert0_T8_F.npy").astype(np.float32)
        ref_S = MR.silu_fp32(ref_G)
        blobs = {w: (L1_ROOT / f"experts/expert0/weights/packed/{w}.packed.bin").read_bytes()
                 for w in ("Wg", "Wu", "Wd")}
        # allocate one Wg in each bank 0,4,5,6,7 and Wg/Wu/Wd in bank4
        wg = {}
        for bank in (0, 4, 5, 6, 7):
            b = raw.alloc_dram(len(blobs["Wg"]), bank_id=bank, align=256, zero=False, track=False)
            raw.dma_write(b.ep_paddr, blobs["Wg"])
            wg[bank] = b; live.append(b)
        extra = {}
        for w in ("Wu", "Wd"):
            b = raw.alloc_dram(len(blobs[w]), bank_id=4, align=256, zero=False, track=False)
            raw.dma_write(b.ep_paddr, blobs[w])
            extra[w] = b; live.append(b)
        x_row = raw.alloc_dram(M * HIDDEN * 2, bank_id=0, align=256, zero=True, track=False); live.append(x_row)
        xnative = raw.alloc_dram(M * HIDDEN * 2, bank_id=0, align=256, zero=True, track=False); live.append(xnative)
        if expanded := (M * INTER * 4):
            pass
        G = raw.alloc_dram(M * INTER * 2, bank_id=0, align=256, zero=True, track=False); live.append(G)
        S = raw.alloc_dram(M * INTER * 2, bank_id=0, align=256, zero=True, track=False); live.append(S)
        Z = raw.alloc_dram(M * INTER * 2, bank_id=0, align=256, zero=True, track=False); live.append(Z)
        F = raw.alloc_dram(M * HIDDEN * 2, bank_id=0, align=256, zero=True, track=False); live.append(F)
        raw.dma_write(x_row.ep_paddr, np.ascontiguousarray(x8).astype("<f2").tobytes())
        arrays = {
            "G": {"ref": ref_G, "shape": (M, INTER)},
            "S": {"ref": ref_S, "shape": (M, INTER)},
            "Z": {"ref": ref_Z, "shape": (M, INTER)},
            "F": {"ref": ref_F, "shape": (M, HIDDEN)},
        }
        result["layout"] = {"wg_local": {str(k): hex(int(v.local_addr)) for k, v in wg.items()},
                            "wg_ep": {str(k): hex(int(v.ep_paddr)) for k, v in wg.items()},
                            "wg4_wu_local": hex(int(extra["Wu"].local_addr)),
                            "wg4_wd_local": hex(int(extra["Wd"].local_addr)),
                            "x_row_local": hex(int(x_row.local_addr)),
                            "xnative_local": hex(int(xnative.local_addr)),
                            "out_locals": {"G": hex(int(G.local_addr)), "S": hex(int(S.local_addr)),
                                           "Z": hex(int(Z.local_addr)), "F": hex(int(F.local_addr))}}
        base_G = {"x_row": int(x_row.local_addr), "xnative": int(xnative.local_addr), "G": int(G.local_addr)}
        out_bufs_G = [("G", (M, INTER), G)]
        cases = []
        # baseline G local
        rec = _run_plan(raw, out, "G_baseline_local", "G", {**base_G, "Wg": int(wg[0].local_addr)},
                        [], [], out_bufs_G, arrays)
        cases.append(rec); baseline_sha = rec["outputs"]["G"]["output_sha256"]
        expect = {"G_baseline_local": (True, False)}
        # bank 4-7 path3 RD_KDMA0 + ADDR7 = bank base
        for bank in (4, 5, 6, 7):
            nm = f"G_bank{bank}_kdma0_addr7"
            rec = _run_plan(raw, out, nm, "G", {**base_G, "Wg": int(wg[bank].local_addr)},
                            _path_events("RD_KDMA0", 7, bank), _restore_events(7), out_bufs_G, arrays)
            cases.append(rec); expect[nm] = (True, False)
        # alternate selector ADDR5 / field=5 for bank4
        nm = "G_bank4_kdma0_addr5"
        rec = _run_plan(raw, out, nm, "G", {**base_G, "Wg": int(wg[4].local_addr)},
                        _path_events("RD_KDMA0", 5, 4), _restore_events(5), out_bufs_G, arrays)
        cases.append(rec); expect[nm] = (True, False)
        # wrong address: weight bank4 but ADDR7 points to bank5
        nm = "G_bank4_wrong_addr_bank5"
        rec = _run_plan(raw, out, nm, "G", {**base_G, "Wg": int(wg[4].local_addr)},
                        _path_events("RD_KDMA0", 7, 5), _restore_events(7), out_bufs_G, arrays)
        cases.append(rec); expect[nm] = (False, True)
        # default path bank4 negative control
        nm = "G_bank4_default_path"
        rec = _run_plan(raw, out, nm, "G", {**base_G, "Wg": int(wg[4].local_addr)},
                        [], [], out_bufs_G, arrays)
        cases.append(rec); expect[nm] = (False, True)
        # full expert plan baseline local bank0
        base_full = {
            "x_row": int(x_row.local_addr), "xnative": int(xnative.local_addr),
            "Wg": int(wg[4].local_addr), "Wu": int(extra["Wu"].local_addr),
            "Wd": int(extra["Wd"].local_addr),
            "S": int(S.local_addr), "Z": int(Z.local_addr), "F": int(F.local_addr),
        }
        # baseline full uses bank0 copies of all three weights
        wu0 = raw.alloc_dram(len(blobs["Wu"]), bank_id=0, align=256, zero=False, track=False); live.append(wu0)
        wd0 = raw.alloc_dram(len(blobs["Wd"]), bank_id=0, align=256, zero=False, track=False); live.append(wd0)
        raw.dma_write(wu0.ep_paddr, blobs["Wu"]); raw.dma_write(wd0.ep_paddr, blobs["Wd"])
        base_full0 = dict(base_full)
        base_full0["Wg"] = int(wg[0].local_addr)
        base_full0["Wu"] = int(wu0.local_addr); base_full0["Wd"] = int(wd0.local_addr)
        out_bufs_full = [("S", (M, INTER), S), ("Z", (M, INTER), Z), ("F", (M, HIDDEN), F)]
        rec = _run_plan(raw, out, "full_baseline_local", "full", base_full0, [], [], out_bufs_full, arrays)
        cases.append(rec); expect["full_baseline_local"] = (True, False)
        full_base_sha = {k: v["output_sha256"] for k, v in rec["outputs"].items()}
        rec = _run_plan(raw, out, "full_bank4_kdma0_addr7", "full", base_full,
                        _path_events("RD_KDMA0", 7, 4), _restore_events(7), out_bufs_full, arrays)
        cases.append(rec); expect["full_bank4_kdma0_addr7"] = (True, False)
        # evaluate expectations and bitwise comparisons
        ok_expect = True
        for rec in cases:
            nm = rec["name"]
            want_ok, want_mismatch = expect[nm]
            all_budget = all(v["budget_ok_0p01_0p01"] for v in rec["outputs"].values())
            rec["expected_budget_ok"] = want_ok
            rec["expectation_ok"] = bool(all_budget == want_ok)
            if "baseline" in nm:
                ref_sha = full_base_sha if rec["kind"] == "full" else {"G": baseline_sha}
                rec["bitwise_equal_baseline"] = all(rec["outputs"][k]["output_sha256"] == v for k, v in ref_sha.items())
            else:
                ref_sha = full_base_sha if rec["kind"] == "full" else {"G": baseline_sha}
                rec["bitwise_equal_baseline"] = all(rec["outputs"][k]["output_sha256"] == v for k, v in ref_sha.items())
            if want_ok:
                rec["expectation_ok"] = bool(rec["expectation_ok"] and rec["bitwise_equal_baseline"])
            else:
                rec["expectation_ok"] = bool(rec["expectation_ok"] and not rec["bitwise_equal_baseline"])
            ok_expect = ok_expect and rec["expectation_ok"]
            print(f"[cna-confirm] {nm}: budget={all_budget} bitwise_base={rec['bitwise_equal_baseline']} expected={rec['expectation_ok']}", flush=True)
        result["cases"] = cases
        result["expectations_all_ok"] = bool(ok_expect)
        result["ok"] = bool(ok_expect)
        if not ok_expect:
            result["failure_class"] = "expectation_mismatch"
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
            ha = CNA._health(out, "after", device); result["health_after"] = ha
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
    CNA._write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "cases": [{"name": c["name"], "expectation_ok": c["expectation_ok"],
                                 "bitwise_equal_baseline": c["bitwise_equal_baseline"],
                                 "all_budget_ok": all(v["budget_ok_0p01_0p01"] for v in c["outputs"].values())}
                                for c in result.get("cases", [])],
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-EXT-BANKS cna confirm")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
