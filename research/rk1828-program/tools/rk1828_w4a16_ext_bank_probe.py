#!/usr/bin/env python3
"""Validate W4A16 CNA direct weight access on extended DRAM banks 4-7 (path3 RD_KDMA0).

Uses real Layer-1 expert0 W4A16 g32 payloads. Tests single projection G on banks
0/4/5/6/7 with identical weights, then full Expert FFN with Wg/Wu/Wd all in bank4.
Outputs must match independent CPU references on the exact dequantized weights and
be bitwise identical across banks.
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
import rk1828_two_layer_ext_bank as TLE  # noqa: E402
import rk1828_w4a16 as W4  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
M, HIDDEN, INTER, GROUP = 8, 2048, 512, 32
ATOL, RTOL = 0.01, 0.01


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


def _w4_ext_path_events(bank: int) -> list[dict]:
    """W4A16 extended-bank path3 setup: KDMA0(weight) + KDMA1(weight+256) + PDMA(metadata)."""
    addr = (0x400000000 + int(bank) * 0x40000000) >> 8
    axi = EX.DEFAULT_AXI_SEL
    axi = _set_field(axi, 0, 2, 3)   # RD_KDMA0
    axi = _set_field(axi, 2, 2, 3)   # RD_KDMA1
    axi = _set_field(axi, 6, 2, 3)   # RD_PDMA (keep RD_FDMA default 2 = activation/local)
    addr_sel = 0
    addr_sel = _set_field(addr_sel, 0, 3, 7)   # KDMA selects ADDR7
    addr_sel = _set_field(addr_sel, 8, 3, 7)   # PDMA selects ADDR7
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": axi},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": addr_sel},
        {"kind": "w", "addr": TLE.REG_ADDR7, "value": addr},
    ]


def _w4_ext_restore_events() -> list[dict]:
    return [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
        {"kind": "w", "addr": TLE.REG_ADDR7, "value": 0},
    ]


def _compile_w4(events: list[dict]) -> tuple[bytes, dict]:
    img = RD.compile_events_to_l1(
        events, prepend_init_prefix=True, append_final_poll=False,
        poll_limit=25_000_000, avoid_branch_512b_end=True,
        avoid_branch_tail_bytes=W4.W4_BRANCH_TAIL_BYTES, tail_core_reg="a4")
    return img, MC.descriptor_meta_from_image(img)


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-w4a16-ext-bank-v1", "out_dir": str(out),
              "ok": False, "device": device, "M": M, "K": HIDDEN, "N": INTER, "group": GROUP}
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        wg, wu, wd = MF._load_expert_weight_fp16(ROOT1, 0, layer=1)
        payloads = {}; deqs = {}; infos = {}
        for name, arr, shape in (("Wg", wg, (HIDDEN, INTER)), ("Wu", wu, (HIDDEN, INTER)),
                                 ("Wd", wd, (INTER, HIDDEN))):
            p, info = W4.pack_w4a16(np.ascontiguousarray(arr, dtype=np.float32), GROUP,
                                    include_zero_points=True)
            dec = W4.unpack_w4a16(p, shape[0], shape[1], GROUP)
            payloads[name] = p; deqs[name] = dec["W"].astype(np.float32); infos[name] = info
            (out / f"payload_{name}.bin").write_bytes(p)
        x8 = np.ascontiguousarray(
            np.load(ROOT1 / "p1_validation/single_expert/expert0_T8_input.npy"), dtype=np.float16)
        refs = {}
        for tag, x in (("G", None), ("full", x8)):
            if tag == "G":
                ref = MR.sequential_fp32_matmul(x8.astype(np.float32), deqs["Wg"])
            else:
                rr = MR.routed_expert_forward(x8.astype(np.float32),
                                              deqs["Wg"], deqs["Wu"], deqs["Wd"])
                ref = {"S": MR.silu_fp32(rr["G"]), "Z": rr["Z"], "F": rr["F"]}
            refs[tag] = ref
            if tag == "G":
                np.save(out / "ref_G_w4a16.npy", ref.astype(np.float32))
            else:
                for st in ("S", "Z", "F"):
                    np.save(out / f"ref_full_{st}_w4a16.npy", ref[st].astype(np.float32))
        result["weights"] = {k: {kk: v[kk] for kk in ("payload_bytes", "payload_sha256")}
                             for k, v in infos.items()}

        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="w4_ext_bank")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        intervals: dict[int, list[tuple[str, int, int]]] = {b: [] for b in range(8)}

        def alloc(size: int, bank: int, *, zero: bool = True, name: str = ""):
            b = raw.alloc_dram(size, bank_id=bank, align=256, zero=zero, track=False)
            if int(b.bank_id) != bank:
                raise RuntimeError(f"bank mismatch {name}: {b.bank_id} != {bank}")
            local = int(b.local_addr)
            if local < 0 or local + int(size) > 0x40000000:
                raise RuntimeError(f"{name} local out of range: {hex(local)}")
            for other, lo, hi in intervals[bank]:
                if not (local + int(size) <= lo or hi <= local):
                    raise RuntimeError(f"overlap bank{bank} {name} with {other}")
            intervals[bank].append((name, local, local + int(size)))
            live.append(b)
            return b

        def run_once(name: str, bank: int | None, plan: str, *, weights_by_bank: dict[str, tuple[int, object]]):
            """weights_by_bank: role -> (bank, RawBuffer); bank=None means use bank arg."""
            scratch_buf = {}
            sb = {}
            for sname, size in (("x_row", M * HIDDEN * 2), ("xnative", M * HIDDEN * 2),
                                ("S", M * INTER * 2), ("Z", M * INTER * 2), ("F", M * HIDDEN * 2)):
                sb[sname] = alloc(size, 0, zero=(sname in ("S", "Z", "F")), name=f"{name}_{sname}")
            # weight buffers are the caller's already allocated per-bank buffers
            base = {k: int(v.local_addr) for k, v in sb.items()}
            for role, (_, wb) in weights_by_bank.items():
                base[role] = int(wb.local_addr)
            if plan == "G":
                ev = []
                pb = ME.PlanBuilder()
                pb.load(base["x_row"], base["xnative"], M, HIDDEN)
                pb.events.extend(W4.w4a16_gemm_plain_events(
                    base["xnative"], base["Wg"], base["G"] if "G" in base else base["S"],
                    M, INTER, HIDDEN, GROUP, has_zp=True))
                ev = pb.events
            elif plan == "full":
                ev, _ = W4.w4a16_plan_full_events(base, M, HIDDEN, INTER, GROUP, has_zp=True)
            else:
                raise ValueError(plan)
            wbank = int(next(iter(weights_by_bank.values()))[0])
            if wbank >= 4:
                ev = _w4_ext_path_events(wbank) + ev + _w4_ext_restore_events()
            img, meta = _compile_w4(ev)
            dsize = ((len(img) + 255) // 256) * 256
            db = alloc(dsize, 0, zero=True, name=f"{name}_desc")
            audit = W4.branch_tail_audit(img, int(db.local_addr))
            if not audit["ok"]:
                raise RuntimeError(f"branch tail audit failed {name}: {audit}")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            if raw.dma_read(db.ep_paddr, len(img)) != img:
                raise RuntimeError(f"descriptor readback mismatch {name}")
            raw.dma_write(sb["x_row"].ep_paddr, np.ascontiguousarray(x8, dtype="<f2").tobytes())
            reset = MC.reset_descriptor_telemetry(raw, db, meta, verify=True)
            t0 = time.monotonic()
            jr_s = raw.raw_submit_descriptors_multi([(0, db)], sync=False, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            wall_ms = (time.monotonic() - t0) * 1000.0
            hdr, _ = MC.read_descriptor_header_dma(raw, db)
            val = MC.validate_completion_header(hdr, expected_core=0, meta=meta)
            err = raw.read_err_event().hex()
            rec = {
                "name": name, "plan": plan, "weight_bank": wbank,
                "descriptor": {"bytes": len(img), "sha256": _sha(img),
                               "op_count": int(meta["op_count"]), "local": hex(int(db.local_addr)),
                               "branch_tail_audit": audit},
                "wall_ms": round(wall_ms, 4), "card_elapsed_us": float(jr_d.card_elapsed_us),
                "descriptor_header": hdr, "descriptor_completion_ok": bool(val["ok"]),
                "reset_verified": bool(reset["reset_verified"]),
                "err_event_hex": err,
            }
            if plan == "G":
                rb = raw.dma_read(sb["S"].ep_paddr, M * INTER * 2)
                (out / f"{name}_G_raw.bin").write_bytes(rb)
                arr = ME.unpack_compact16(rb, M, INTER).astype(np.float32)
                np.save(out / f"{name}_G_actual.npy", arr)
                cmp = MR.compare_tensors(arr, refs["G"], ATOL, RTOL)
                rec["max_abs_vs_ref"] = float(cmp["max_abs_error"])
                rec["max_ratio_vs_ref"] = float(cmp["max_tolerance_ratio"])
                rec["ref_ok"] = bool(cmp["ok"])
                rec["raw_sha256"] = _sha(rb)
            else:
                actual = {}
                for st, cols, bufname in (("S", INTER, "S"), ("Z", INTER, "Z"), ("F", HIDDEN, "F")):
                    rb = raw.dma_read(sb[bufname].ep_paddr, M * cols * 2)
                    (out / f"{name}_{st}_raw.bin").write_bytes(rb)
                    arr = ME.unpack_compact16(rb, M, cols).astype(np.float32)
                    np.save(out / f"{name}_{st}_actual.npy", arr)
                    actual[st] = arr
                    cmp = MR.compare_tensors(arr, refs["full"][st], ATOL, RTOL)
                    rec[f"{st}_max_abs_vs_ref"] = float(cmp["max_abs_error"])
                    rec[f"{st}_max_ratio_vs_ref"] = float(cmp["max_tolerance_ratio"])
                    rec[f"{st}_ref_ok"] = bool(cmp["ok"])
                    rec[f"{st}_raw_sha256"] = _sha(rb)
                rec["ref_ok"] = bool(all(rec[f"{st}_ref_ok"] for st in ("S", "Z", "F")))
            rec["ok"] = bool(rec["descriptor_completion_ok"] and rec["reset_verified"]
                             and rec["err_event_hex"] == "00" * 32 and rec["ref_ok"])
            return rec

        # Allocate per-bank Wg payloads once for G bank scan.
        wg_bufs = {}
        for bank in (0, 4, 5, 6, 7):
            b = alloc(len(payloads["Wg"]), bank, zero=False, name=f"wg_bank{bank}")
            raw.dma_write(b.ep_paddr, payloads["Wg"])
            if raw.dma_read(b.ep_paddr, len(payloads["Wg"])) != payloads["Wg"]:
                raise RuntimeError(f"wg payload readback mismatch bank {bank}")
            wg_bufs[bank] = b
        bank_records = []
        base_sha = None
        for bank in (0, 4, 5, 6, 7):
            rec = run_once(f"G_bank{bank}", None, "G", weights_by_bank={"Wg": (bank, wg_bufs[bank])})
            if bank == 0:
                base_sha = rec["raw_sha256"]
            rec["bitwise_equal_bank0"] = bool(rec["raw_sha256"] == base_sha)
            bank_records.append(rec)
            print(f"[w4-ext] G bank{bank} ok={rec['ok']} card={rec['card_elapsed_us']}us "
                  f"max_abs={rec['max_abs_vs_ref']:.3e} bitwise_bank0={rec['bitwise_equal_bank0']}",
                  flush=True)
        result["g_bank_scan"] = bank_records

        # Full FFN: Wg/Wu/Wd all in bank4 (plus bank0 baseline for bitwise comparison).
        full_records = {}
        for bank in (0, 4):
            wb_map = {}
            for role in ("Wg", "Wu", "Wd"):
                b = alloc(len(payloads[role]), bank, zero=False, name=f"full_bank{bank}_{role}")
                raw.dma_write(b.ep_paddr, payloads[role])
                if raw.dma_read(b.ep_paddr, len(payloads[role])) != payloads[role]:
                    raise RuntimeError(f"full payload readback mismatch bank {bank} {role}")
                wb_map[role] = (bank, b)
            rec = run_once(f"full_bank{bank}", bank, "full", weights_by_bank=wb_map)
            full_records[str(bank)] = rec
            print(f"[w4-ext] full bank{bank} ok={rec['ok']} card={rec['card_elapsed_us']}us "
                  f"S/Z/F ratio={rec['S_max_ratio_vs_ref']:.4f}/{rec['Z_max_ratio_vs_ref']:.4f}/"
                  f"{rec['F_max_ratio_vs_ref']:.4f}", flush=True)
        full_records["bitwise_equal_bank4_vs_bank0"] = {
            st: full_records["4"][f"{st}_raw_sha256"] == full_records["0"][f"{st}_raw_sha256"]
            for st in ("S", "Z", "F")}
        result["full_scan"] = full_records
        result["all_g_ok"] = bool(all(r["ok"] and r["bitwise_equal_bank0"] for r in bank_records))
        result["full_ok"] = bool(
            all(full_records[str(b)]["ok"] for b in (0, 4))
            and all(full_records["bitwise_equal_bank4_vs_bank0"].values()))
        result["ok"] = bool(result["all_g_ok"] and result["full_ok"])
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
                      "all_g_ok": result.get("all_g_ok"), "full_ok": result.get("full_ok"),
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-W4A16 ext bank")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
