#!/usr/bin/env python3
"""WO-3b T3 steady-state Completer Abort attribution probe (no RAISE, no writes, PROT_READ only).

Runs under tools/rk1828_device_lock.py on a steady-state boot (after T0 post-health).
Reads obj_info.err_event (BAR0 + 0x5802c..0x5804b, 32 B) exclusively via 8 x 4-byte
aligned ctypes.c_uint32 loads, with >= 0.6 s settle wait (>= 0.5 s rule, ~6 cc_msg
100 ms writeback cycles) after each read-only probe step.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402
sys.path.insert(0, str(WIN / "scripts_wo3a"))
import p2_runner_v8 as P2V8  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
CONFIG_PATH = "/sys/bus/pci/devices/0000:02:00.0/config"
LOCK = "/tmp/rk1828-device.lock"
ORACLE = "0x15ad8318e64ce586"
SETTLE_S = 0.60


def ioc(d: int, t: str, n: int, s: int) -> int:
    return (d << 30) | (s << 16) | (ord(t) << 8) | n


SETRES = ioc(1, "P", 0x06, 4)


class Py_buffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    ]


class ReadonlyBufferAddress:
    """Pin Py_buffer on a PROT_READ mmap so c_uint32.from_address performs 4-byte aligned loads."""

    def __init__(self, mm: mmap.mmap) -> None:
        self._buf = Py_buffer()
        rc = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mm), ctypes.byref(self._buf), 0)
        if rc != 0 or not self._buf.buf:
            raise RuntimeError("PyObject_GetBuffer failed rc=%d" % rc)
        self.base = int(self._buf.buf)

    def close(self) -> None:
        if getattr(self, "_buf", None) is not None and self._buf.buf:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(self._buf))
            self._buf.buf = None


def write_json(path: Path, obj: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def read_err_event_u32(bar0_base: int) -> dict:
    """Read BAR0 + 0x5802c..0x5804b (8 dwords) using strictly 4-byte c_uint32 loads."""
    t_ns = time.time_ns()
    dwords = [ctypes.c_uint32.from_address(bar0_base + 0x5802C + 4 * i).value for i in range(8)]
    raw = struct.pack("<8I", *dwords)
    return {
        "t_ns": t_ns,
        "dwords_hex": [hex(x) for x in dwords],
        "bytes_hex": raw.hex(),
        "err_0x19_ca": raw[0x19],
        "err_0x1a_ct": raw[0x1A],
        "err_0x1b_poll": raw[0x1B],
        "nonzero": {hex(i): raw[i] for i in range(32) if raw[i] != 0},
    }


def step_record(name: str, before: dict, after: dict, extra: dict | None = None) -> dict:
    d19 = (after["err_0x19_ca"] - before["err_0x19_ca"]) & 0xFF
    d1a = (after["err_0x1a_ct"] - before["err_0x1a_ct"]) & 0xFF
    d1b = (after["err_0x1b_poll"] - before["err_0x1b_poll"]) & 0xFF
    rec = {
        "step": name,
        "elapsed_ms": round((after["t_ns"] - before["t_ns"]) / 1e6, 3),
        "before": before,
        "after": after,
        "delta_0x19_ca_mod256": d19,
        "delta_0x1a_ct_mod256": d1a,
        "delta_0x1b_poll_mod256": d1b,
    }
    if extra:
        rec.update(extra)
    return rec


def check_steady_proxy() -> dict:
    proxy_pids = []
    for x in os.popen("pgrep -f ^rknn3_transfer_proxy_e8b2b4e1").read().split():
        try:
            cmd = Path("/proc/%s/cmdline" % x).read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            if cmd.startswith("rknn3_transfer_proxy_e8b2b4e1"):
                proxy_pids.append(int(x))
        except Exception:
            pass
    maps_count = 0
    if len(proxy_pids) == 1:
        maps = Path("/proc/%d/maps" % proxy_pids[0]).read_text(errors="replace")
        maps_count = sum(1 for ln in maps.splitlines() if "pcie-rkep" in ln)
    return {"proxy_pids": proxy_pids, "proxy_pcie_maps": maps_count}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="t3-1")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    os.chdir(str(outdir))

    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    result = {
        "tool": "probe_t3_ca.py",
        "run_id": args.run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": args.purpose,
        "lock_text": lock_text,
        "settle_s": SETTLE_S,
        "oracle": ORACLE,
        "steps": [],
        "ok": False,
        "errors": [],
    }
    if os.geteuid() != 0:
        result["errors"].append("needs root inside container")
        write_json(outdir / "t3_probe.json", result)
        return 2
    if ("purpose=" + args.purpose) not in lock_text:
        result["errors"].append("not under expected lock: %r" % (lock_text,))
        write_json(outdir / "t3_probe.json", result)
        return 2
    if not os.path.exists(DEVICE):
        result["errors"].append("device missing: %s" % DEVICE)
        write_json(outdir / "t3_probe.json", result)
        return 2

    proxy_info = check_steady_proxy()
    result["proxy_steady_check"] = proxy_info
    if len(proxy_info["proxy_pids"]) != 1 or proxy_info["proxy_pcie_maps"] == 0:
        result["errors"].append(
            "expected steady-state boot (1 proxy with active pcie-rkep maps from T0 health), got %r"
            % (proxy_info,)
        )
        write_json(outdir / "t3_probe.json", result)
        return 3

    fd = os.open(DEVICE, os.O_RDWR)
    bar0 = bar2 = bar4 = None
    b0_pin = b4_pin = None
    helper = None
    try:
        def setres(v: int) -> None:
            b = ctypes.create_string_buffer(struct.pack("<i", v), 4)
            fcntl.ioctl(fd, SETRES, b, True)

        # Strictly PROT_READ mappings: hardware MMU prevents any write to BAR0/BAR2/BAR4.
        setres(1)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ)
        setres(2)
        bar2 = mmap.mmap(fd, 0x4000000, mmap.MAP_SHARED, mmap.PROT_READ)
        setres(3)
        bar4 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ)

        b0_pin = ReadonlyBufferAddress(bar0)
        b4_pin = ReadonlyBufferAddress(bar4)
        helper = P2V8.start_snapshot_helper(bar0, bar2, bar4)
        result["snapshot_helper_pid"] = helper["pid"]

        time.sleep(SETTLE_S)

        # Step 1: 10 s idle baseline
        b = read_err_event_u32(b0_pin.base)
        time.sleep(10.0)
        a = read_err_event_u32(b0_pin.base)
        result["steps"].append(step_record("step1_idle_10s", b, a))
        time.sleep(SETTLE_S)

        # Step 2: Run D2/D4 snapshot helper once (no RAISE)
        b = read_err_event_u32(b0_pin.base)
        t_h0 = time.time_ns()
        blob = P2V8.read_snapshot_helper(helper)
        t_h1 = time.time_ns()
        time.sleep(SETTLE_S)
        a = read_err_event_u32(b0_pin.base)
        # Extract bar4_0x2000 from helper blob (5th segment, right before 4096 B config)
        bar4_off_in_blob = sum(x[3] for x in P2V8.SNAP_FIXED_SEGMENTS[:-1])
        helper_b4 = blob[bar4_off_in_blob:bar4_off_in_blob + 4096]
        result["steps"].append(step_record("step2_d2_d4_snapshot_helper", b, a, {
            "helper_read_ms": round((t_h1 - t_h0) / 1e6, 3),
            "helper_blob_bytes": len(blob),
            "bar4_first_64_hex": helper_b4[:64].hex(),
            "bar4_first_64_ff_count": sum(1 for x in helper_b4[:64] if x == 0xFF),
            "bar4_0x2104_hex": hex(struct.unpack_from("<I", helper_b4, 0x104)[0]),
        }))
        time.sleep(SETTLE_S)

        # Step 3: Read sysfs PCI config (4096 B) once
        b = read_err_event_u32(b0_pin.base)
        cfg = Path(CONFIG_PATH).read_bytes()
        time.sleep(SETTLE_S)
        a = read_err_event_u32(b0_pin.base)
        elbi_e10 = struct.unpack_from("<I", cfg, 0xE10)[0]
        elbi_e20 = struct.unpack_from("<I", cfg, 0xE20)[0]
        result["steps"].append(step_record("step3_sysfs_config_4k", b, a, {
            "config_bytes": len(cfg),
            "config_sha256": hashlib.sha256(cfg).hexdigest(),
            "config_0xe10_hex": hex(elbi_e10),
            "config_0xe20_hex": hex(elbi_e20),
        }))
        time.sleep(SETTLE_S)

        # Step 4a: Read BAR2 [0x40000, 0x58000) via Python slice
        b = read_err_event_u32(b0_pin.base)
        b2_slice = bytes(bar2[0x40000:0x58000])
        time.sleep(SETTLE_S)
        a = read_err_event_u32(b0_pin.base)
        result["steps"].append(step_record("step4a_bar2_0x40000_0x58000_slice", b, a, {
            "bar2_bytes": len(b2_slice),
            "bar2_sha256": hashlib.sha256(b2_slice).hexdigest(),
        }))
        time.sleep(SETTLE_S)

        # Step 4b: Read BAR4 0x2000 page via 1,024 x 4-byte aligned c_uint32 loads (vendor width)
        b = read_err_event_u32(b0_pin.base)
        b4_dwords = [ctypes.c_uint32.from_address(b4_pin.base + 0x2000 + 4 * i).value for i in range(1024)]
        b4_u32_bytes = struct.pack("<1024I", *b4_dwords)
        time.sleep(SETTLE_S)
        a = read_err_event_u32(b0_pin.base)
        result["steps"].append(step_record("step4b_bar4_0x2000_u32_4byte", b, a, {
            "bar4_bytes": len(b4_u32_bytes),
            "bar4_sha256": hashlib.sha256(b4_u32_bytes).hexdigest(),
            "bar4_first_64_hex": b4_u32_bytes[:64].hex(),
            "bar4_first_64_ff_count": sum(1 for x in b4_u32_bytes[:64] if x == 0xFF),
            "bar4_0x2104_hex": hex(struct.unpack_from("<I", b4_u32_bytes, 0x104)[0]),
        }))
        time.sleep(SETTLE_S)

        # Step 4c: Read BAR4 0x2000 page via Python slice bytes(bar4[0x2000:0x3000]) (AVX 32 B wide loads)
        b = read_err_event_u32(b0_pin.base)
        b4_wide_bytes = bytes(bar4[0x2000:0x3000])
        time.sleep(SETTLE_S)
        a = read_err_event_u32(b0_pin.base)
        result["steps"].append(step_record("step4c_bar4_0x2000_python_slice_wide", b, a, {
            "bar4_bytes": len(b4_wide_bytes),
            "bar4_sha256": hashlib.sha256(b4_wide_bytes).hexdigest(),
            "bar4_first_64_hex": b4_wide_bytes[:64].hex(),
            "bar4_first_64_ff_count": sum(1 for x in b4_wide_bytes[:64] if x == 0xFF),
            "bar4_0x2104_hex": hex(struct.unpack_from("<I", b4_wide_bytes, 0x104)[0]),
        }))
    finally:
        if helper is not None:
            try:
                P2V8.stop_snapshot_helper(helper)
            except Exception:
                pass
        if b0_pin is not None:
            b0_pin.close()
        if b4_pin is not None:
            b4_pin.close()
        for m in (bar4, bar2, bar0):
            if m is not None:
                try:
                    m.close()
                except Exception:
                    pass
        try:
            os.close(fd)
        except Exception:
            pass

    # Step 5: Vendor oracle post-health check in a fresh child process
    try:
        result["health_post"] = ONB.health_check(str(outdir), "post", oracle=ORACLE)
    except SystemExit as e:
        result["errors"].append("health_post failed: %s" % e)

    smap = {s["step"]: s for s in result["steps"]}
    result["summary_deltas_0x19"] = {s["step"]: s["delta_0x19_ca_mod256"] for s in result["steps"]}
    result["summary_deltas_0x1b"] = {s["step"]: s["delta_0x1b_poll_mod256"] for s in result["steps"]}
    result["branch_a_artifact_confirmed"] = (
        smap.get("step1_idle_10s", {}).get("delta_0x19_ca_mod256") == 0
        and smap.get("step2_d2_d4_snapshot_helper", {}).get("delta_0x19_ca_mod256") == 2
        and smap.get("step3_sysfs_config_4k", {}).get("delta_0x19_ca_mod256") == 0
        and smap.get("step4a_bar2_0x40000_0x58000_slice", {}).get("delta_0x19_ca_mod256") == 0
        and smap.get("step4b_bar4_0x2000_u32_4byte", {}).get("delta_0x19_ca_mod256") == 0
        and smap.get("step4c_bar4_0x2000_python_slice_wide", {}).get("delta_0x19_ca_mod256") == 2
        and result.get("health_post", {}).get("ok") is True
    )
    result["ok"] = result.get("health_post", {}).get("ok") is True and not result["errors"]
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(outdir / "t3_probe.json", result)
    print(json.dumps({
        "run_id": args.run_id,
        "ok": result["ok"],
        "branch_a_artifact_confirmed": result["branch_a_artifact_confirmed"],
        "summary_deltas_0x19": result["summary_deltas_0x19"],
        "summary_deltas_0x1b": result["summary_deltas_0x1b"],
        "health_post": result.get("health_post"),
        "errors": result["errors"],
    }, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
