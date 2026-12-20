#!/usr/bin/env python3
"""Single-variable CNA port scan for W4A16 extended-bank weight+metadata access.

Baseline finding: RD_KDMA0 path3 alone lets FP16 weights work on banks 4-7, but
W4A16 G produces huge garbage, implying scale/zero-point metadata (CNA+0x78) is
fetched via a different CNA read port. This probe scans the remaining CNA read
ports (RD_KDMA1, RD_FDMA, RD_PDMA) with ADDR7=bank4_base>>8 while keeping the
Wg payload and metadata in bank4.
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
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M, HIDDEN, INTER, GROUP = 8, 2048, 512, 32
REG_ADDR_BY_INDEX = {1: 0xFFF02444, 2: 0xFFF02448, 3: 0xFFF0244C,
                     4: 0xFFF024A0, 5: 0xFFF024A4, 6: 0xFFF024A8, 7: 0xFFF024AC}
PORT_SPECS = {
    "RD_KDMA0": (0, 2, "KDMA", 0, 3),
    "RD_KDMA1": (2, 2, "KDMA", 0, 3),
    "RD_FDMA": (4, 2, "FDMA", 4, 3),
    "RD_PDMA": (6, 2, "PDMA", 8, 3),
}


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


def _set_field(v: int, lo: int, width: int, field: int) -> int:
    mask = ((1 << width) - 1) << lo
    return (v & ~mask) | ((field & ((1 << width) - 1)) << lo)


def _path_events(ports: list[str], addr_idx: int, bank: int) -> list[dict]:
    addr_val = (0x400000000 + int(bank) * 0x40000000) >> 8
    axi = EX.DEFAULT_AXI_SEL
    addr_sel = 0
    for port in ports:
        axi_lo, axi_w, addr_name, addr_lo, addr_w = PORT_SPECS[port]
        axi = _set_field(axi, axi_lo, axi_w, 3)
        addr_sel = _set_field(addr_sel, addr_lo, addr_w, int(addr_idx))
    ev = [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": axi},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": addr_sel},
    ]
    ev.append({"kind": "w", "addr": REG_ADDR_BY_INDEX[int(addr_idx)], "value": addr_val})
    return ev


def _restore_events(addr_idx: int) -> list[dict]:
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
        {"kind": "w", "addr": REG_ADDR_BY_INDEX[int(addr_idx)], "value": 0},
    ]


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-w4a16-ext-selector-v1", "out_dir": str(out),
              "ok": False, "device": device}
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        wg, _wu, _wd = MF._load_expert_weight_fp16(ROOT1, 0, layer=1)
        payload, info = W4.pack_w4a16(np.ascontiguousarray(wg, dtype=np.float32), GROUP,
                                      include_zero_points=True)
        dec = W4.unpack_w4a16(payload, HIDDEN, INTER, GROUP)
        deq = dec["W"].astype(np.float32)
        (out / "payload_Wg.bin").write_bytes(payload)
        x8 = np.ascontiguousarray(
            np.load(ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"), dtype=np.float16)
        ref_G = MR.sequential_fp32_matmul(x8.astype(np.float32), deq).astype(np.float32)
        np.save(out / "ref_G_w4a16.npy", ref_G)
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4_ext_sel")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        live = []

        def alloc(size: int, bank: int, *, zero: bool = True):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {b.bank_id} != {bank}")
            live.append(b); return b

        wg4 = alloc(len(payload), 4, zero=False)
        raw.dma_write(wg4.ep_paddr, payload)
        if raw.dma_read(wg4.ep_paddr, len(payload)) != payload:
            raise RuntimeError("wg4 readback mismatch")
        base_bufs = {}
        for name, size, zero in (("x_row", M * HIDDEN * 2, True), ("xnative", M * HIDDEN * 2, True),
                                 ("S", M * INTER * 2, True)):
            base_bufs[name] = alloc(size, 0, zero=zero)
        raw.dma_write(base_bufs["x_row"].ep_paddr,
                      np.ascontiguousarray(x8, dtype="<f2").tobytes())
        base = {k: int(v.local_addr) for k, v in base_bufs.items()}
        base["Wg"] = int(wg4.local_addr)
        result["layout"] = {
            "wg4": {"local": hex(int(wg4.local_addr)), "ep": hex(int(wg4.ep_paddr)),
                    "bytes": len(payload)},
            "scratch": {k: hex(v) for k, v in base.items() if k != "Wg"},
        }
        cases = [
            ("kdma0_only", ["RD_KDMA0"]),
            ("kdma0_kdma1", ["RD_KDMA0", "RD_KDMA1"]),
            ("kdma0_fdma", ["RD_KDMA0", "RD_FDMA"]),
            ("kdma0_pdma", ["RD_KDMA0", "RD_PDMA"]),
            ("kdma0_kdma1_fdma", ["RD_KDMA0", "RD_KDMA1", "RD_FDMA"]),
            ("kdma0_kdma1_pdma", ["RD_KDMA0", "RD_KDMA1", "RD_PDMA"]),
            ("kdma0_fdma_pdma", ["RD_KDMA0", "RD_FDMA", "RD_PDMA"]),
            ("all_ports", ["RD_KDMA0", "RD_KDMA1", "RD_FDMA", "RD_PDMA"]),
        ]
        records = []
        for name, ports in cases:
            pb = ME.PlanBuilder()
            pb.load(base["x_row"], base["xnative"], M, HIDDEN)
            pb.events.extend(W4.w4a16_gemm_plain_events(
                base["xnative"], base["Wg"], base["S"], M, INTER, HIDDEN, GROUP, has_zp=True))
            events = _path_events(ports, 7, 4) + pb.events + _restore_events(7)
            img = RD.compile_events_to_l1(
                events, prepend_init_prefix=True, append_final_poll=False,
                poll_limit=25_000_000, avoid_branch_512b_end=True,
                avoid_branch_tail_bytes=W4.W4_BRANCH_TAIL_BYTES, tail_core_reg="a4")
            meta = MC.descriptor_meta_from_image(img)
            db = alloc(((len(img) + 255) // 256) * 256, 0, zero=True)
            audit = W4.branch_tail_audit(img, int(db.local_addr))
            if not audit["ok"]:
                raise RuntimeError(f"branch audit failed {name}: {audit}")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            reset = MC.reset_descriptor_telemetry(raw, db, meta, verify=True)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, db)], sync=False, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr, _ = MC.read_descriptor_header_dma(raw, db)
            val = MC.validate_completion_header(hdr, expected_core=0, meta=meta)
            raw_bytes = raw.dma_read(base_bufs["S"].ep_paddr, M * INTER * 2)
            (out / f"{name}_G_raw.bin").write_bytes(raw_bytes)
            actual = ME.unpack_compact16(raw_bytes, M, INTER).astype(np.float32)
            cmp = MR.compare_tensors(actual, ref_G, 0.01, 0.01)
            rec = {
                "name": name, "path3_ports": ports, "descriptor_bytes": len(img),
                "descriptor_op_count": int(meta["op_count"]), "descriptor_local": hex(int(db.local_addr)),
                "reset_verified": bool(reset["reset_verified"]), "descriptor_header": hdr,
                "descriptor_completion_ok": bool(val["ok"]),
                "wall_ms": round(wall_ms, 4), "card_elapsed_us": float(jr_d.card_elapsed_us),
                "output_sha256": _sha(raw_bytes),
                "max_abs_vs_ref": float(cmp["max_abs_error"]),
                "max_tolerance_ratio": float(cmp["max_tolerance_ratio"]),
                "max_abs_index": cmp.get("max_abs_error_index"),
                "budget_ok": bool(cmp["ok"]),
                "output_min": float(actual.min()), "output_max": float(actual.max()),
            }
            rec["ok"] = bool(rec["budget_ok"] and rec["descriptor_completion_ok"]
                             and rec["reset_verified"] and hdr.get("status") == 4)
            records.append(rec)
            print(f"[w4-sel] {name:18s} budget={cmp['ok']} max_abs={cmp['max_abs_error']:.6g} "
                  f"out_max={actual.max():.6g} op={meta['op_count']} status={hdr.get('status')}",
                  flush=True)
        result["cases"] = records
        result["passing_ports"] = [r["name"] for r in records if r["budget_ok"]]
        result["ok"] = bool(any(r["budget_ok"] for r in records))
        if not result["ok"]:
            result["failure_class"] = "no_port_combination_pass"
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
            live.clear(); result["free_errors"] = free_errors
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
    print(json.dumps({"ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "passing_ports": result.get("passing_ports"), "leak_ok": result.get("leak_ok"),
                      "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 ext selector")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
