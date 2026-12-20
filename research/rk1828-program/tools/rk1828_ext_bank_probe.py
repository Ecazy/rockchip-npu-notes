#!/usr/bin/env python3
"""Probe extended DRAM banks 4-7: RAW allocation, host eDMA, and DPU read/write access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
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
import rk1828_moe_exchange as EX  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
BLOCK = 6 * 1024 * 1024
MAX_BLOCKS = 200
OFF = 256
PAYLOAD_SIZE = 4096
BUF_SIZE = PAYLOAD_SIZE + 2 * OFF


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


def bank_base(bank: int) -> int:
    if not (0 <= bank <= 7):
        raise ValueError(bank)
    return 0x400000000 + bank * 0x40000000


def bank_addr_reg(bank: int) -> int:
    return bank_base(bank) >> 8


def _payload(tag: int) -> bytes:
    n = PAYLOAD_SIZE // 2
    return (0x3C00 + (np.arange(n, dtype=np.uint32) * 137 + tag * 19) % 0x3FF).astype("<u2").tobytes()


def _copy_events(src_local: int, dst_local: int, size: int, *, mode: str,
                 src_bank: int, dst_bank: int) -> list[dict]:
    """One-port-at-a-time DPU copy with optional extended-bank path for source or dest.

    mode='local': no extension.
    mode='ext_read': RD_DPU path3 + DPURD=1 selects ADDR1 = src_bank base; WR local path2.
    mode='ext_write': WR_DPU path3 + DPUWR=2 selects ADDR2 = dst_bank base; RD local path2.
    """
    events = []
    axi = EX.DEFAULT_AXI_SEL
    addr_sel = 0
    if mode == "ext_read":
        axi = _set_field(EX.DEFAULT_AXI_SEL, 8, 2, 3)
        addr_sel = _set_field(0, 12, 3, 1)
    elif mode == "ext_write":
        axi = _set_field(EX.DEFAULT_AXI_SEL, 14, 2, 3)
        addr_sel = _set_field(0, 24, 3, 2)
    elif mode != "local":
        raise ValueError(mode)
    if mode != "local":
        events += [
            {"kind": "w", "addr": EX.REG_AXI_SEL, "value": axi},
            {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": addr_sel},
            {"kind": "w", "addr": EX.REG_ADDR1, "value": bank_addr_reg(src_bank)},
            {"kind": "w", "addr": EX.REG_ADDR2, "value": bank_addr_reg(dst_bank)},
        ]
    events += EX._copy_kick_events(src_local, dst_local, size)
    events.append({"kind": "poll", "addr": 0x7D0})
    if mode != "local":
        events += [
            {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
            {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
        ]
    return events


def run_alloc(out: Path, banks: list[int], device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-ext-bank-alloc-probe-v1",
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "ok": False, "block_bytes": BLOCK, "banks": banks}
    raw = None; live = []; used0 = None
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_alloc")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(8)}
        per_bank = {}
        for bank in banks:
            blocks = []
            err = None
            for i in range(MAX_BLOCKS):
                try:
                    buf = raw.alloc_dram(BLOCK, bank_id=bank, align=256, zero=False, track=False)
                    if int(buf.bank_id) != bank:
                        raise RuntimeError(f"bank mismatch {buf.bank_id} != {bank}")
                    if int(buf.ep_paddr) < bank_base(bank) or int(buf.ep_paddr) >= bank_base(bank) + 0x40000000:
                        raise RuntimeError(f"ep_paddr outside bank: {hex(int(buf.ep_paddr))}")
                    blocks.append(buf); live.append(buf)
                except BaseException as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    break
            per_bank[str(bank)] = {
                "blocks_allocated": len(blocks), "bytes_allocated": len(blocks) * BLOCK,
                "bytes_allocated_MiB": round(len(blocks) * BLOCK / 1048576.0, 3),
                "failed_at_block": len(blocks) if err else None, "failure_error": err,
                "min_ep_paddr": hex(min(int(b.ep_paddr) for b in blocks)) if blocks else None,
                "max_ep_paddr": hex(max(int(b.ep_paddr) for b in blocks)) if blocks else None,
                "min_local_addr": hex(min(int(b.local_addr) for b in blocks)) if blocks else None,
                "max_local_end": max(int(b.local_addr) + int(b.size) for b in blocks) if blocks else None,
            }
            # host eDMA write/read on a fresh small allocation per bank after freeing weight blocks
            for b in reversed(blocks):
                raw.free(int(b.ep_paddr)); live.remove(b)
            small = raw.alloc_dram(65536, bank_id=bank, align=256, zero=True, track=False); live.append(small)
            pat = (np.arange(65536, dtype=np.uint32) * 17 + bank * 3).astype("<u1").tobytes()
            raw.dma_write(small.ep_paddr, pat)
            got = raw.dma_read(small.ep_paddr, 65536)
            per_bank[str(bank)]["host_dma_roundtrip_ok"] = bool(got == pat)
            per_bank[str(bank)]["small_alloc_ep_paddr"] = hex(int(small.ep_paddr))
            per_bank[str(bank)]["small_alloc_local_addr"] = hex(int(small.local_addr))
            raw.free(int(small.ep_paddr)); live.remove(small)
            p = raw.ping()
            per_bank[str(bank)]["used_delta_after_free"] = {str(c): int(p["dram_banks"][c]["used_bytes"]) - used0[c] for c in range(8)}
            print(f"[ext-bank-alloc] bank {bank}: blocks={len(blocks)} MiB={len(blocks)*BLOCK/1048576:.1f} err={err} host_dma={per_bank[str(bank)]['host_dma_roundtrip_ok']}", flush=True)
        result["per_bank"] = per_bank
        result["all_probes_complete"] = True
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
    finally:
        if raw is not None:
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
                      "failure_class": result.get("failure_class"),
                      "per_bank": {k: {kk: v[kk] for kk in ("blocks_allocated", "bytes_allocated_MiB", "failure_error", "host_dma_roundtrip_ok")} for k, v in result.get("per_bank", {}).items()},
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def run_copy(out: Path, banks: list[int], device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {"schema": "rk1828-ext-bank-dpu-copy-probe-v1",
              "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "ok": False, "banks": banks, "size": PAYLOAD_SIZE}
    raw = None; live = []; used0 = None; safe = True
    try:
        hb = _health(out, "before", device); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="ext_bank_copy")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(8)}
        cases = []
        # local control
        # extended-read from bank -> local core0 bank0
        for bank in banks:
            for direction in ("ext_read", "ext_write"):
                if direction == "ext_read":
                    src_bank, dst_bank = bank, 0
                    src_is_ext = True
                else:
                    src_bank, dst_bank = 0, bank
                    src_is_ext = False
                src = raw.alloc_dram(BUF_SIZE, bank_id=src_bank, align=256, zero=False, track=False); live.append(src)
                dst = raw.alloc_dram(BUF_SIZE, bank_id=dst_bank, align=256, zero=False, track=False); live.append(dst)
                payload = _payload(bank * 2 + (0 if direction == "ext_read" else 1))
                src_data = bytearray([0xCC]) * BUF_SIZE
                src_data[OFF:OFF + PAYLOAD_SIZE] = payload
                raw.dma_write(src.ep_paddr, bytes(src_data))
                raw.dma_write(dst.ep_paddr, bytes([0xDD]) * BUF_SIZE)
                img = RD.compile_events_to_l1(
                    _copy_events(int(src.local_addr) + OFF, int(dst.local_addr) + OFF,
                                 PAYLOAD_SIZE, mode=direction, src_bank=src_bank, dst_bank=dst_bank),
                    prepend_init_prefix=True, append_final_poll=False, poll_limit=25_000_000)
                dsize = ((len(img) + 255) // 256) * 256
                desc = raw.alloc_dram(dsize, bank_id=0, align=256, zero=True, track=False); live.append(desc)
                raw.dma_write(desc.ep_paddr, img)
                raw.backend.dcache_maint(desc.ep_paddr, len(img), 2)
                t0 = time.monotonic(); safe = False
                jr_s = raw.raw_submit_descriptors_multi([(0, desc)], sync=False, timeout_ms=4000)
                RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
                jr_d = raw.wait_job(jr_s.job_id, timeout_ms=4000)
                RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
                safe = True
                wall_ms = (time.monotonic() - t0) * 1000.0
                hdr = RD.parse_l1_descriptor_header(raw.inline_read(desc, 0x60))
                got = raw.dma_read(dst.ep_paddr, BUF_SIZE)
                exp = bytearray([0xDD]) * BUF_SIZE
                exp[OFF:OFF + PAYLOAD_SIZE] = payload
                src_after = raw.dma_read(src.ep_paddr, BUF_SIZE)
                rec = {
                    "bank": bank, "direction": direction, "src_bank": src_bank, "dst_bank": dst_bank,
                    "src_ep": hex(int(src.ep_paddr)), "dst_ep": hex(int(dst.ep_paddr)),
                    "src_local": hex(int(src.local_addr)), "dst_local": hex(int(dst.local_addr)),
                    "descriptor_sha256": _sha(img), "descriptor_header": hdr,
                    "all_bytes_match": bool(got == bytes(exp)),
                    "payload_ok": bool(got[OFF:OFF + PAYLOAD_SIZE] == payload),
                    "guards_ok": bool(got[:OFF] == bytes([0xDD]) * OFF and got[OFF + PAYLOAD_SIZE:] == bytes([0xDD]) * (BUF_SIZE - OFF - PAYLOAD_SIZE)),
                    "first_diff": next((i for i in range(BUF_SIZE) if got[i] != exp[i]), None),
                    "src_unchanged": bool(src_after == bytes(src_data)),
                    "got_sha256": _sha(got), "exp_sha256": _sha(bytes(exp)),
                    "card_elapsed_us": float(jr_d.card_elapsed_us), "job_wall_ms": round(wall_ms, 4),
                    "job_id": jr_s.job_id,
                }
                (out / f"{direction}_bank{bank}_got.bin").write_bytes(got)
                (out / f"{direction}_bank{bank}_exp.bin").write_bytes(bytes(exp))
                cases.append(rec)
                print(f"[ext-bank-copy] bank {bank} {direction} match={rec['all_bytes_match']} payload={rec['payload_ok']} guards={rec['guards_ok']} first_diff={rec['first_diff']}", flush=True)
                for b in (desc, dst, src):
                    raw.free(int(b.ep_paddr)); live.remove(b)
                if not rec["all_bytes_match"]:
                    # do not raise; continue recording all directions, final ok requires all match
                    pass
        result["cases"] = cases
        result["all_cases_match"] = all(c["all_bytes_match"] and c["payload_ok"] and c["guards_ok"] and c["src_unchanged"]
                                        for c in cases)
        result["ok"] = bool(result["all_cases_match"])
        if not result["ok"]:
            result["failure_class"] = "copy_mismatch"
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
                      "failure_class": result.get("failure_class"),
                      "cases": [{"bank": c["bank"], "direction": c["direction"], "match": c["all_bytes_match"], "first_diff": c["first_diff"]} for c in result.get("cases", [])],
                      "leak_ok": result.get("leak_ok"), "health": result.get("health_timing")}, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["alloc", "copy"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--banks", default="0,4,5,6,7")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-EXT-BANKS probe")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    banks = [int(x) for x in a.banks.split(",") if x]
    if a.mode == "alloc":
        return run_alloc(a.out_dir.resolve(), banks, a.device)
    return run_copy(a.out_dir.resolve(), banks, a.device)


if __name__ == "__main__":
    raise SystemExit(main())
