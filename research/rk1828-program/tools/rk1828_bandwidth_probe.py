#!/usr/bin/env python3
"""Decompose the ~329 MB/s host->card weight upload path.

Measures, on one device session:
  1. Python wrapper `raw.dma_write(6 MiB)` (create_string_buffer + C library 3x2 MiB chunks)
  2. direct C library `rk1828_raw_dma_write(6 MiB)` with a preallocated source pointer
  3. direct pcie-rkep ioctl path with our own coherent host buffer: host copy / cache flush /
     blocking DMA xfer phases, single 6 MiB xfer and chunk sweep (4 KiB .. 6 MiB)
  4. direct card->host xfer (single 6 MiB and 2 MiB chunks) for link-direction comparison

No resident weights are touched; only a spare 8 MiB buffer in Bank 4 is written and read back.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import statistics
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
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
TARGET_BYTES = 6 * 1024 * 1024
CARD_ALLOC_BYTES = 8 * 1024 * 1024
CHUNK_SIZES = [4096, 65536, 262144, 1048576, 2097152, 3145728, 6291456]
REPS = 6
CHUNK_REPS = 4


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
    out = {}
    for b in range(8):
        total_raw = int(ping["dram_banks"][b]["total_bytes"])
        used_raw = int(ping["dram_banks"][b]["used_bytes"])
        out[str(b)] = {"total_bytes": total_raw >> 32, "used_bytes": used_raw >> 32}
    return out


def _stats(xs: list[float]) -> dict:
    ys = sorted(float(x) for x in xs)
    return {"n": len(ys), "min": ys[0], "median": statistics.median(ys),
            "mean": round(statistics.fmean(ys), 4), "max": ys[-1], "samples": ys}


IOC_NONE, IOC_WRITE, IOC_READ = 0, 1, 2
PCIE_BASE = ord("P")


def ioc(direction: int, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (PCIE_BASE << 8) | nr


CONTINUOUS_ALLOC = ioc(IOC_READ | IOC_WRITE, 0x30, 16)
CONTINUOUS_FREE = ioc(IOC_WRITE, 0x31, 16)
SET_MMAP_CONT_BUF = ioc(IOC_WRITE, 0x32, 16)
DMA_CACHE_FLUSH = ioc(IOC_WRITE, 0x02, 16)
DMA_CACHE_INVALID = ioc(IOC_WRITE, 0x01, 16)
DMA_XFER_BLOCK = ioc(IOC_WRITE, 0x20, 32)
EXPECTED_IOCTLS = {
    "CONTINUOUS_ALLOC": (CONTINUOUS_ALLOC, 0xC0105030),
    "CONTINUOUS_FREE": (CONTINUOUS_FREE, 0x40105031),
    "SET_MMAP_CONT_BUF": (SET_MMAP_CONT_BUF, 0x40105032),
    "DMA_CACHE_FLUSH": (DMA_CACHE_FLUSH, 0x40105002),
    "DMA_CACHE_INVALID": (DMA_CACHE_INVALID, 0x40105001),
    "DMA_XFER_BLOCK": (DMA_XFER_BLOCK, 0x40205020),
}


def _alloc_coh(fd: int, size: int):
    param = ctypes.create_string_buffer(struct.pack("<QI4x", 0, size), 16)
    fcntl.ioctl(fd, CONTINUOUS_ALLOC, param, True)
    dma_addr, got = struct.unpack("<QI", param.raw[:12])
    if got < size:
        raise RuntimeError(f"coherent alloc short: got={got} need={size}")
    setp = ctypes.create_string_buffer(struct.pack("<QI4x", dma_addr, got), 16)
    fcntl.ioctl(fd, SET_MMAP_CONT_BUF, setp, True)
    mem = mmap.mmap(fd, got, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return {"dma_addr": int(dma_addr), "size": int(got), "mem": mem}


def _free_coh(fd: int, h: dict) -> None:
    try:
        h["mem"].close()
    finally:
        p = ctypes.create_string_buffer(struct.pack("<QI4x", h["dma_addr"], h["size"]), 16)
        fcntl.ioctl(fd, CONTINUOUS_FREE, p, True)


def _dma_xfer(fd: int, *, wr: int, target_ep: int, host_dma: int, size: int,
              offset: int = 0, chn: int = 0) -> None:
    req = struct.pack("<HBBIQQI4x", 0, chn, wr, 0, target_ep + offset,
                      host_dma + offset, size)
    buf = ctypes.create_string_buffer(req, 32)
    fcntl.ioctl(fd, DMA_XFER_BLOCK, buf, True)


def _cache_ioctl(fd: int, op: int, dma_addr: int, size: int) -> None:
    buf = ctypes.create_string_buffer(struct.pack("<QI4x", dma_addr, size), 16)
    fcntl.ioctl(fd, op, buf, True)


def run(out: Path, device: str = DEVICE) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-bandwidth-probe-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device,
        "target_bytes": TARGET_BYTES, "card_alloc_bytes": CARD_ALLOC_BYTES,
        "chunk_sizes": CHUNK_SIZES, "reps": REPS, "chunk_reps": CHUNK_REPS,
        "ioctl_numbers": {k: hex(v[0]) for k, v in EXPECTED_IOCTLS.items()},
    }
    raw = None
    direct_fd = None
    card_buf = None
    coh = []
    used0 = None
    try:
        bad_io = [(k, hex(a), hex(b)) for k, (a, b) in EXPECTED_IOCTLS.items() if a != b]
        if bad_io:
            raise RuntimeError(f"ioctl number mismatch: {bad_io}")
        for name in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
            p = Path("/sys/bus/pci/devices/0000:02:00.0") / name
            try:
                result.setdefault("pcie_link", {})[name] = p.read_text().strip()
            except OSError as exc:
                result.setdefault("pcie_link", {})[name] = f"error:{exc}"
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out,
                              phase_prefix="bandwidth_probe")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before probe")
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        card_buf = raw.alloc_dram(CARD_ALLOC_BYTES, bank_id=4, align=256, zero=False,
                                  track=False)
        if int(card_buf.bank_id) != 4:
            raise RuntimeError(f"card buf bank mismatch {card_buf.bank_id}")
        target_ep = int(card_buf.ep_paddr)
        result["layout"] = {
            "card_target": {"bank": 4, "local": hex(int(card_buf.local_addr)),
                            "ep": hex(target_ep), "size": int(card_buf.size)},
        }
        direct_fd = os.open(device, os.O_RDWR | os.O_CLOEXEC)
        hw = _alloc_coh(direct_fd, TARGET_BYTES)
        hr = _alloc_coh(direct_fd, TARGET_BYTES)
        coh = [hw, hr]
        result["layout"]["host_coherent"] = {
            "write": {"dma": hex(hw["dma_addr"]), "size": hw["size"]},
            "read": {"dma": hex(hr["dma_addr"]), "size": hr["size"]},
        }
        rs = np.random.RandomState(20261220)
        data6 = rs.randint(0, 256, size=TARGET_BYTES, dtype=np.uint8).tobytes()
        result["payload"] = {"bytes": TARGET_BYTES, "sha256": _sha(data6)}
        src_lib = ctypes.create_string_buffer(data6, len(data6))

        # Warmup + correctness of raw wrapper write, direct readback.
        hw["mem"][:TARGET_BYTES] = data6
        _cache_ioctl(direct_fd, DMA_CACHE_FLUSH, hw["dma_addr"], TARGET_BYTES)
        _dma_xfer(direct_fd, wr=1, target_ep=target_ep, host_dma=hw["dma_addr"],
                  size=TARGET_BYTES)
        back = raw.dma_read(target_ep, TARGET_BYTES)
        result["verify_direct_6mib_write"] = {
            "ok": bool(back == data6), "readback_sha256": _sha(back),
            "expected_sha256": _sha(data6),
        }
        if back != data6:
            raise RuntimeError("6 MiB direct write verification failed")

        def measure_full_wrapper():
            vals = []
            for _ in range(REPS):
                t0 = time.monotonic()
                raw.dma_write(target_ep, data6)
                vals.append((time.monotonic() - t0) * 1000.0)
            return _stats(vals)

        def measure_c_lib_only():
            vals = []
            fn = raw.backend.lib.rk1828_raw_dma_write
            ctx = raw.backend.ctx
            for _ in range(REPS):
                t0 = time.monotonic()
                rc = fn(ctx, ctypes.c_uint64(target_ep), src_lib, ctypes.c_size_t(TARGET_BYTES))
                dt = (time.monotonic() - t0) * 1000.0
                if rc != 0:
                    raise RuntimeError(f"direct C dma_write rc={rc}")
                vals.append(dt)
            return _stats(vals)

        def measure_py_buf_alloc():
            vals = []
            for _ in range(REPS):
                t0 = time.monotonic()
                _b = ctypes.create_string_buffer(data6, len(data6))
                vals.append((time.monotonic() - t0) * 1000.0)
            return _stats(vals)

        result["wrapper_create_buffer_ms"] = measure_py_buf_alloc()
        result["wrapper_raw_dma_write_6mib_ms"] = measure_full_wrapper()
        result["c_lib_dma_write_only_6mib_ms"] = measure_c_lib_only()

        # Host memory copy baselines.
        host_copy_anon = []
        for _ in range(REPS):
            t0 = time.monotonic(); b = bytearray(data6); host_copy_anon.append(
                (time.monotonic() - t0) * 1000.0)
        result["host_copy_bytearray_6mib_ms"] = _stats(host_copy_anon)

        # Direct ioctl phase decomposition, single 6 MiB xfer.
        copy_vals = []; flush_vals = []; xfer_vals = []; total_vals = []
        for _ in range(REPS):
            t0 = time.monotonic()
            t1 = time.monotonic(); hw["mem"][:TARGET_BYTES] = data6
            t2 = time.monotonic()
            _cache_ioctl(direct_fd, DMA_CACHE_FLUSH, hw["dma_addr"], TARGET_BYTES)
            t3 = time.monotonic()
            _dma_xfer(direct_fd, wr=1, target_ep=target_ep, host_dma=hw["dma_addr"],
                      size=TARGET_BYTES)
            t4 = time.monotonic()
            copy_vals.append((t2 - t1) * 1000.0)
            flush_vals.append((t3 - t2) * 1000.0)
            xfer_vals.append((t4 - t3) * 1000.0)
            total_vals.append((t4 - t0) * 1000.0)
        result["direct_6mib_single"] = {
            "host_copy_ms": _stats(copy_vals),
            "cache_flush_ms": _stats(flush_vals),
            "xfer_ioctl_ms": _stats(xfer_vals),
            "total_ms": _stats(total_vals),
            "effective_mbps": round(TARGET_BYTES / (statistics.median(total_vals) / 1000.0) / 1e6, 3),
            "xfer_only_mbps": round(TARGET_BYTES / (statistics.median(xfer_vals) / 1000.0) / 1e6, 3),
        }

        # Chunk sweep on direct ioctl path, each arm uploads exactly 6 MiB.
        sweep = {}
        for cs in CHUNK_SIZES:
            if TARGET_BYTES % cs:
                raise RuntimeError(f"chunk {cs} does not divide target")
            n_chunks = TARGET_BYTES // cs
            c_vals = []; f_vals = []; x_vals = []; t_vals = []
            for rep in range(CHUNK_REPS):
                tc = 0.0; tf = 0.0; tx = 0.0
                t0 = time.monotonic()
                for off in range(0, TARGET_BYTES, cs):
                    ta = time.monotonic()
                    hw["mem"][off:off + cs] = data6[off:off + cs]
                    tb = time.monotonic()
                    _cache_ioctl(direct_fd, DMA_CACHE_FLUSH, hw["dma_addr"] + off, cs)
                    tc2 = time.monotonic()
                    _dma_xfer(direct_fd, wr=1, target_ep=target_ep, host_dma=hw["dma_addr"],
                              size=cs, offset=off)
                    td = time.monotonic()
                    tc += (tb - ta) * 1000.0; tf += (tc2 - tb) * 1000.0
                    tx += (td - tc2) * 1000.0
                t_tot = (time.monotonic() - t0) * 1000.0
                c_vals.append(tc); f_vals.append(tf); x_vals.append(tx); t_vals.append(t_tot)
            med_total = statistics.median(t_vals)
            med_xfer = statistics.median(x_vals)
            sweep[str(cs)] = {
                "chunk_bytes": cs, "chunks_per_6mib": n_chunks,
                "host_copy_ms": _stats(c_vals),
                "cache_flush_ms": _stats(f_vals),
                "xfer_ioctl_ms": _stats(x_vals),
                "total_ms": _stats(t_vals),
                "effective_mbps": round(TARGET_BYTES / (med_total / 1000.0) / 1e6, 3),
                "xfer_only_mbps": round(TARGET_BYTES / (med_xfer / 1000.0) / 1e6, 3),
            }
            print(f"[bw] chunk={cs:>8d} total={med_total:7.3f} ms "
                  f"copy={statistics.median(c_vals):6.3f} flush={statistics.median(f_vals):6.3f} "
                  f"xfer={med_xfer:6.3f} eff={sweep[str(cs)]['effective_mbps']:.1f} MB/s", flush=True)
        result["chunk_sweep"] = sweep

        # Verify last chunk sweep left the full 6 MiB correct.
        back2 = raw.dma_read(target_ep, TARGET_BYTES)
        result["verify_after_chunk_sweep"] = {
            "ok": bool(back2 == data6), "readback_sha256": _sha(back2),
            "expected_sha256": _sha(data6),
        }
        if back2 != data6:
            raise RuntimeError("data mismatch after chunk sweep")

        # Direct card->host transfer: single 6 MiB and 2 MiB chunks.
        hr["mem"][:TARGET_BYTES] = bytes(TARGET_BYTES)
        read_single = []
        for _ in range(REPS):
            t0 = time.monotonic()
            _dma_xfer(direct_fd, wr=0, target_ep=target_ep, host_dma=hr["dma_addr"],
                      size=TARGET_BYTES)
            _cache_ioctl(direct_fd, DMA_CACHE_INVALID, hr["dma_addr"], TARGET_BYTES)
            read_single.append((time.monotonic() - t0) * 1000.0)
        got_r = bytes(hr["mem"][:TARGET_BYTES])
        result["direct_read_6mib_single"] = {
            "xfer_plus_inval_ms": _stats(read_single),
            "effective_mbps": round(
                TARGET_BYTES / (statistics.median(read_single) / 1000.0) / 1e6, 3),
            "verify_ok": bool(got_r == data6),
        }
        read_chunks = []
        cs = 2 * 1024 * 1024
        for _ in range(REPS):
            t0 = time.monotonic()
            for off in range(0, TARGET_BYTES, cs):
                _dma_xfer(direct_fd, wr=0, target_ep=target_ep, host_dma=hr["dma_addr"],
                          size=cs, offset=off)
                _cache_ioctl(direct_fd, DMA_CACHE_INVALID, hr["dma_addr"] + off, cs)
            read_chunks.append((time.monotonic() - t0) * 1000.0)
        got_r2 = bytes(hr["mem"][:TARGET_BYTES])
        result["direct_read_6mib_2mib_chunks"] = {
            "xfer_plus_inval_ms": _stats(read_chunks),
            "effective_mbps": round(
                TARGET_BYTES / (statistics.median(read_chunks) / 1000.0) / 1e6, 3),
            "verify_ok": bool(got_r2 == data6),
        }
        result["ok"] = bool(
            result["verify_direct_6mib_write"]["ok"]
            and result["verify_after_chunk_sweep"]["ok"]
            and result["direct_read_6mib_single"]["verify_ok"]
            and result["direct_read_6mib_2mib_chunks"]["verify_ok"]
        )
        if not result["ok"]:
            result["failure_class"] = "verification"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        free_err = []
        for h in reversed(coh):
            try:
                _free_coh(direct_fd, h)
            except BaseException as exc:
                free_err.append(f"coh: {type(exc).__name__}: {exc}")
        coh.clear()
        if direct_fd is not None:
            try:
                os.close(direct_fd)
            except BaseException as exc:
                free_err.append(f"fd: {exc}")
        if raw is not None:
            if card_buf is not None:
                try:
                    raw.free(int(card_buf.ep_paddr))
                except BaseException as exc:
                    free_err.append(f"card: {type(exc).__name__}: {exc}")
                card_buf = None
            result["free_errors"] = free_err
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after_free"] = _decode_ping(p)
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
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors") or free_err:
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "wrapper_6mib_ms": (result.get("wrapper_raw_dma_write_6mib_ms") or {}).get("median"),
        "c_lib_6mib_ms": (result.get("c_lib_dma_write_only_6mib_ms") or {}).get("median"),
        "direct_6mib": result.get("direct_6mib_single"),
        "direct_read_6mib_mbps": (result.get("direct_read_6mib_single") or {}).get("effective_mbps"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2, default=str))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-BANDWIDTH probe")
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device)


if __name__ == "__main__":
    raise SystemExit(main())
