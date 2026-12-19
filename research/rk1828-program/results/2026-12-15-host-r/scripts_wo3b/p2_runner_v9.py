#!/usr/bin/env python3
"""WO-3b T4/T5 cold-boot runner v9: single-variable ELBI config-space doorbell-data fix.

Single protocol change vs WO-3a D4-3 p2_runner_v8.py (C-1861, C-1863, C-1864):
  1. Add vendor host ELBI config-space handshake `set_data_elbi_irq_by_virtual_id(fd, vid)`
     (exact translation of `/usr/bin/rknn3_transfer_proxy` `0x45766a -> 0x456b98 + 0x456c27
     + 0x456c0a` over `pcie_rkep_read/write` on `fd` at PCI config `0xe10` and `0xe20`)
     immediately before each `cc_cmp_pcie_send_msg` `RAISE_IRQ_USER(0)` call (`type=1`
     task_create and, after ACK, `type=3` post-create channel setup).
  2. Remove the perturbing forked wide-read BAR snapshot helper (confirmed by T3 `t3-1`,
     C-1864, to cause +2 Completer Aborts per snapshot via 32 B AVX loads on BAR4 DBI);
     all `err_event` observations use strictly 4-byte `ctypes.c_uint32` loads post-RAISE.

Buffer ownership / HOLD rule (WO-3b §1 Rule 2):
  Once armed (any BAR0 write / buffer registration), this process NEVER exits or closes
  `fd`; it fsyncs `p2.json` + `p2_hold_ready.txt` and sleeps until whole-machine power-off.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import signal
import struct
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
DEV = "/dev/pcie-rkep-0000:02:00.0"
LOCK_PATH = "/tmp/rk1828-device.lock"
ORACLE = 0x15AD8318E64CE586
EXPECTED_BUS_SEND_RING = 0x5409DAAC0


def ioc(d: int, t: str, n: int, s: int) -> int:
    return (d << 30) | (s << 16) | (ord(t) << 8) | n


SETRES = ioc(1, "P", 0x06, 4)
OBJSYNC = ioc(1, "P", 0x14, 4)
GETVER = ioc(2, "P", 0x00, 4)
REQVID = ioc(2, "P", 0x10, 4)
RAISE = ioc(1, "P", 0x12, 4)
ALLOC = ioc(3, "P", 0x22, 16)
SETCONT = ioc(1, "P", 0x24, 16)
XFER = ioc(1, "P", 0x20, 32)


def fsync_dir(p: Path) -> None:
    dfd = os.open(str(p), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def save_evidence(outdir: Path, rec: dict):
    rec["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path = outdir / "p2.json"
    tmp = outdir / "p2.json.tmp"
    ok, err = False, None
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
        fsync_dir(outdir)
        ok = True
    except Exception as e:
        err = repr(e)
    try:
        with open(outdir / "hold.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pid": os.getpid(),
                    "status": rec.get("status"),
                    "saved_ok": ok,
                    "save_error": err,
                },
                f,
            )
            f.flush()
            os.fsync(f.fileno())
        fsync_dir(outdir)
    except Exception:
        pass
    return ok, err


def arm_signal_protection() -> None:
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGPIPE", None)):
        if sig is None:
            continue
        try:
            signal.signal(sig, signal.SIG_IGN)
        except Exception:
            pass


def safe_print(*a, **k) -> None:
    try:
        print(*a, **k, flush=True)
    except Exception:
        pass


def hold_until_poweroff(outdir: Path, rec: dict, saved_ok: bool, saved_err) -> None:
    arm_signal_protection()
    safe_print(
        "HOLD: fd + 14 registered buffers kept alive; do not SIGKILL; end only by whole-machine power-off."
    )
    if saved_ok:
        safe_print("EVIDENCE SAVED (file+dir fsync): %s" % (outdir / "p2.json"))
    else:
        safe_print("!! EVIDENCE SAVE FAILED: %s; full JSON follows" % saved_err)
        try:
            safe_print(json.dumps(rec, indent=1))
        except Exception:
            pass
    try:
        with open(outdir / "p2_hold_ready.txt", "w", encoding="utf-8") as f:
            f.write("HOLD %s status=%s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), rec.get("status")))
            f.flush()
            os.fsync(f.fileno())
        fsync_dir(outdir)
    except Exception:
        pass
    while True:
        time.sleep(3600)


def cfg_read_u32(fd: int, off: int) -> int:
    os.lseek(fd, off, os.SEEK_SET)
    raw = os.read(fd, 4)
    if len(raw) != 4:
        raise RuntimeError("short PCI config read at 0x%x: %r" % (off, raw))
    return struct.unpack("<I", raw)[0]


def cfg_write_u32(fd: int, off: int, val: int) -> None:
    os.lseek(fd, off, os.SEEK_SET)
    raw = struct.pack("<I", val & 0xFFFFFFFF)
    n = os.write(fd, raw)
    if n != 4:
        raise RuntimeError("short PCI config write at 0x%x: %d" % (off, n))
    # pcie_rkep_fops.fsync is NULL (-EINVAL); vendor C helper 0x452139 calls fsync and ignores rc.
    try:
        os.fsync(fd)
    except OSError:
        pass


def set_data_elbi_irq_by_virtual_id(fd: int, vid: int, timeout_s: float = 2.0) -> dict:
    """Exact translation of rknn3_transfer_proxy 0x45766a (ELBI USER4 lock + USER8..15 flag)."""
    if vid <= 0 or vid >= 256:
        raise ValueError("invalid virtual_id %r" % (vid,))
    t0 = time.time_ns()
    _ = cfg_read_u32(fd, 0xE10)
    deadline = time.time() + timeout_s
    lock_polls = 0
    while True:
        lock_polls += 1
        cur_lock = cfg_read_u32(fd, 0xE10)
        if cur_lock == 0:
            cfg_write_u32(fd, 0xE10, vid)
            rb_lock = cfg_read_u32(fd, 0xE10)
            if rb_lock == vid:
                break
        if time.time() >= deadline:
            raise TimeoutError("ELBI 0xe10 lock timeout (vid=%d last=0x%x)" % (vid, cur_lock))
        time.sleep(0.001)

    group = vid >> 5
    bit = 1 << (vid & 0x1F)
    reg = 0xE20 + 4 * group
    flag_polls = 0
    deadline = time.time() + timeout_s
    while True:
        flag_polls += 1
        cur_flag = cfg_read_u32(fd, reg)
        if (cur_flag & bit) == 0:
            break
        if time.time() >= deadline:
            raise TimeoutError("ELBI 0x%x bit 0x%x busy timeout (cur=0x%x)" % (reg, bit, cur_flag))
        time.sleep(0.001)

    new_flag = (cur_flag | bit) & 0xFFFFFFFF
    cfg_write_u32(fd, reg, new_flag)
    t1 = time.time_ns()
    return {
        "vid": vid,
        "lock_reg": "0xe10",
        "lock_written": hex(vid),
        "lock_polls": lock_polls,
        "flag_reg": hex(reg),
        "flag_prev": hex(cur_flag),
        "flag_written": hex(new_flag),
        "flag_polls": flag_polls,
        "elapsed_us": round((t1 - t0) / 1e3, 2),
    }


def read_err_event_u32(bar0) -> dict:
    """Non-perturbing 8 x 4-byte c_uint32 read of BAR0 + 0x5802c..0x5804b (verified in T3)."""
    dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802C + 4 * i).value for i in range(8)]
    raw = struct.pack("<8I", *dwords)
    return {
        "t_ns": time.time_ns(),
        "dwords_hex": [hex(x) for x in dwords],
        "bytes_hex": raw.hex(),
        "err_0x19_ca": raw[0x19],
        "err_0x1a_ct": raw[0x1A],
        "err_0x1b_poll": raw[0x1B],
        "nonzero": {hex(i): raw[i] for i in range(32) if raw[i] != 0},
    }


def parse_frame_header(b: bytes):
    if len(b) < 0x40 or b[:4] != b"SEND":
        return None
    return {
        "session": struct.unpack_from("<I", b, 4)[0],
        "magic": struct.unpack_from("<I", b, 8)[0],
        "total_len": struct.unpack_from("<I", b, 0xC)[0],
        "rec_magic": struct.unpack_from("<I", b, 0x14)[0],
        "msg_id": struct.unpack_from("<I", b, 0x18)[0],
        "slice_len": struct.unpack_from("<I", b, 0x24)[0],
    }


def fnv_oracle(b: bytes) -> int:
    h = 0x14650FB0739D0383
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & ((1 << 64) - 1)
    return h


def np_quantized_output(path: Path) -> bytes:
    import numpy as np

    a = np.load(path)
    return (
        np.clip(np.round(a.astype(np.float64) / 0.14192) - 55, -128, 127)
        .astype(np.int8)
        .tobytes()
        + b"\0" * 24
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--reference", default=str(WIN / "cold-2"))
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    os.chdir(str(outdir))
    (outdir / "replies").mkdir(exist_ok=True)
    (outdir / "sent").mkdir(exist_ok=True)

    lock_text = Path(LOCK_PATH).read_text(errors="replace").strip() if os.path.exists(LOCK_PATH) else ""
    rec = {
        "tool": "WO-3b T4/T5 cold replay v9 (single-variable ELBI 0xe10+0xe20 fix, no wide BAR4 snapshot)",
        "run_id": args.run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "oracle": hex(ORACLE),
        "lock_text": lock_text,
        "reference": args.reference,
        "gates": {},
        "status": "SETUP",
        "errors": [],
    }
    if os.geteuid() != 0:
        raise SystemExit("needs root inside container")
    if not os.path.exists(DEV):
        raise SystemExit("device node missing")
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit("not under expected lock: %r" % lock_text)

    # Fresh-boot check: vendor proxy must have zero pcie-rkep mappings before our run.
    proxy_pids = []
    for x in os.popen("pgrep -f ^rknn3_transfer_proxy_e8b2b4e1").read().split():
        try:
            cmd = Path("/proc/%s/cmdline" % x).read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            if cmd.startswith("rknn3_transfer_proxy_e8b2b4e1"):
                proxy_pids.append(int(x))
        except Exception:
            pass
    rec["proxy_pids"] = proxy_pids
    if len(proxy_pids) != 1:
        rec["status"] = "PREFLIGHT_NO_PROXY"
        save_evidence(outdir, rec)
        raise SystemExit("expected one proxy")
    maps = Path("/proc/%d/maps" % proxy_pids[0]).read_text(errors="replace")
    rec["proxy_pcie_maps_before"] = sum(1 for ln in maps.splitlines() if "pcie-rkep" in ln)
    if rec["proxy_pcie_maps_before"] != 0:
        rec["status"] = "PREFLIGHT_NOT_FRESH"
        save_evidence(outdir, rec)
        raise SystemExit("proxy already has pcie maps; T4 requires fresh cold boot")

    fd = os.open(DEV, os.O_RDWR)
    bar0 = bar1 = bar2 = bar4 = bar5 = None
    armed = False
    try:
        def setres(v: int) -> int:
            b = ctypes.create_string_buffer(struct.pack("<i", v), 4)
            fcntl.ioctl(fd, SETRES, b, True)
            return struct.unpack("<i", b.raw[:4])[0]

        def simple_ioc(cmd: int, val: int = 0) -> int:
            b = ctypes.create_string_buffer(struct.pack("<i", val), 4)
            fcntl.ioctl(fd, cmd, b, True)
            return struct.unpack("<i", b.raw[:4])[0]

        # Setup mappings in exact vendor cold order (reference ioctls 1..6)
        setres(1)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        fcntl.ioctl(fd, OBJSYNC, 0x58000)
        setres(7)
        bar1 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(2)
        bar2 = mmap.mmap(fd, 0x4000000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(3)
        bar4 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(8)
        bar5 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        def alloc_buf(size: int):
            p = ctypes.create_string_buffer(struct.pack("<QI", 0, size) + b"\0" * 4, 16)
            fcntl.ioctl(fd, ALLOC, p, True)
            da = struct.unpack_from("<Q", p.raw, 0)[0]
            if not da:
                raise RuntimeError("ALLOC returned dma_addr=0")
            s = ctypes.create_string_buffer(struct.pack("<QI4x", da, size), 16)
            fcntl.ioctl(fd, SETCONT, s, True)
            m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            return da, m

        def w32(off: int, v: int) -> None:
            ctypes.c_uint32.from_buffer(bar0, off).value = v & 0xFFFFFFFF

        def r32(off: int) -> int:
            return ctypes.c_uint32.from_buffer(bar0, off).value

        def r64(off: int) -> int:
            return ctypes.c_uint64.from_buffer(bar0, off).value

        def w64(off: int, v: int) -> None:
            ctypes.c_uint64.from_buffer(bar0, off).value = v & 0xFFFFFFFFFFFFFFFF

        def r8(off: int) -> int:
            return bar0[off]

        def w8(off: int, v: int) -> None:
            bar0[off] = v & 0xFF

        # Exact pre-GETVER sequence (cold-2/cold-3 & D4-3 p2_runner_v8.py)
        version = r32(0x58004)
        magic = r32(0x58000)
        arm_signal_protection()
        armed = True
        w32(0x58300, 0x30301)
        v300 = r32(0x58300)
        v304 = r32(0x58304)
        v308 = r32(0x58308)
        v30c = r32(0x5830c)
        v308b = r32(0x58308)
        v30cb = r32(0x5830c)
        rec["obj_info_reads"] = {
            "magic": hex(magic),
            "version": version,
            "ver58300": v300,
            "ver58304": v304,
            "field58308": v308,
            "field5830c": v30c,
        }
        rec["obj_info_after_ver"] = {
            "ver58300": v300,
            "ver58304": v304,
            "field58308": v308,
            "field5830c": v30c,
            "field58308_repeat": v308b,
            "field5830c_repeat": v30cb,
        }
        rec["getver"] = simple_ioc(GETVER, 0)
        rec["obj_info_reads"]["mode"] = struct.unpack_from("<H", bar0, 0x58008)[0]
        rec["obj_info_reads"]["submode"] = struct.unpack_from("<H", bar0, 0x5800A)[0]
        rec["obj_info_after_ver"]["mode"] = rec["obj_info_reads"]["mode"]
        rec["obj_info_after_ver"]["submode"] = rec["obj_info_reads"]["submode"]
        vid = simple_ioc(REQVID, -1)
        rec["vid"] = vid
        if vid != 1:
            raise RuntimeError("expected fresh-boot REQVID=1, got %r" % (vid,))
        rec["bar4_2104"] = ctypes.c_uint32.from_buffer(bar4, 0x2104).value

        # Exact BAR0 0x5a000 ring table initialization (identical to D4-3 p2_runner_v8.py)
        for off in range(0x5A000, 0x5B000):
            w8(off, 0)
        w8(0x5A000, 1)
        r8(0x5A003); w8(0x5A003, 0)
        w8(0x5A002, 0)
        r8(0x5A003); w8(0x5A003, 0)
        w32(0x5A00C, 7)
        w64(0x5A018, 262144)
        w32(0x5A008, 7)
        w64(0x5A010, 262144)
        r8(0x5A003); w8(0x5A003, 0)

        recv_slots = []
        send_slots = []
        for i in range(7):
            da, m = alloc_buf(262144)
            m[0:262144] = b"\0" * 262144
            recv_slots.append({
                "index": i,
                "dma_addr": da,
                "mmap": m,
                "va": ctypes.addressof(ctypes.c_char.from_buffer(m)),
            })
        for i in range(7):
            da, m = alloc_buf(262144)
            m[0:262144] = b"\0" * 262144
            send_slots.append({
                "index": i,
                "dma_addr": da,
                "mmap": m,
                "va": ctypes.addressof(ctypes.c_char.from_buffer(m)),
            })
        rec["buffers"] = {
            "recv": [{"index": s["index"], "dma_addr": hex(s["dma_addr"]), "va": hex(s["va"])} for s in recv_slots],
            "send": [{"index": s["index"], "dma_addr": hex(s["dma_addr"]), "va": hex(s["va"])} for s in send_slots],
        }
        expected_recv = [0xFFFC0000 - i * 0x40000 for i in range(7)]
        expected_send = [0xFFE00000 - i * 0x40000 for i in range(7)]
        rec["expected_addrs_match"] = {
            "recv": [s["dma_addr"] for s in recv_slots] == expected_recv,
            "send": [s["dma_addr"] for s in send_slots] == expected_send,
        }

        r32(0x5A000)
        r32(0x5A000)
        if recv_slots:
            w64(0x5A1E0, recv_slots[0]["va"])
        for i, s in enumerate(recv_slots):
            base = 0x5A1E0 + i * 0x40
            r32(0x5A000)
            w64(base + 8, s["dma_addr"])
            w8(base + 0x38, 0)
            r32(0x5A000)
            r64(base + 8)
            if i + 1 < len(recv_slots):
                w64(0x5A1E0 + (i + 1) * 0x40, recv_slots[i + 1]["va"])
        if send_slots:
            w64(0x5A020, send_slots[0]["va"])
        for i, s in enumerate(send_slots):
            base = 0x5A020 + i * 0x40
            r32(0x5A000)
            w64(base + 8, s["dma_addr"])
            r32(0x5A000)
            r64(base + 8)
            if i + 1 < len(send_slots):
                w64(0x5A020 + (i + 1) * 0x40, send_slots[i + 1]["va"])

        # Task-create message (type=1, task_id=1, size=0, msg_ready=1)
        r8(0x5A40C)
        r8(0x5A001)
        w32(0x5A400, 1); r8(0x5A001)
        w32(0x5A404, vid); r8(0x5A001)
        w32(0x5A408, 0); r8(0x5A001)
        w8(0x5A40C, 1); r8(0x5A001)

        # SINGLE-VARIABLE FIX (C-1863): ELBI config-space handshake 0xe10 + 0xe20 before RAISE_IRQ_USER(0)
        rec["elbi_handshake_first_raise"] = set_data_elbi_irq_by_virtual_id(fd, vid)
        t_raise_start = time.time_ns()
        safe_print("first RAISE (after ELBI 0xe10+0xe20 handshake)")
        simple_ioc(RAISE, 0)
        t_raise_ret = time.time_ns()
        rec["raise_timing"] = {
            "t_raise_start_ns": t_raise_start,
            "t_raise_return_ns": t_raise_ret,
        }

        ack = False
        ack_time_ns = None
        t_deadline_ns = t_raise_start + 3_000_000_000
        while time.time_ns() < t_deadline_ns:
            if r8(0x5A001) == 1:
                ack = True
                ack_time_ns = time.time_ns()
                break
            time.sleep(0.0005)

        rec["create_ack"] = ack
        rec["create_ack_time_ns"] = ack_time_ns
        rec["create_ack_wait_s"] = round(
            ((ack_time_ns if ack_time_ns is not None else time.time_ns()) - t_raise_start) / 1e9,
            6,
        )
        rec["post_create_config_check"] = {
            "cfg_0xe10": hex(cfg_read_u32(fd, 0xE10)),
            "cfg_0xe20": hex(cfg_read_u32(fd, 0xE20)),
            "msg_0x5a40c": r8(0x5A40C),
        }
        rec["err_event_after_create_wait"] = read_err_event_u32(bar0)

        if ack:
            w8(0x5A001, 0)

        ep_fields = {
            "send_ep": [hex(r64(0x5A020 + i * 0x40 + 0x20)) for i in range(7)],
            "recv_ep": [hex(r64(0x5A1E0 + i * 0x40 + 0x20)) for i in range(7)],
            "send_size": [hex(r64(0x5A020 + i * 0x40 + 0x28)) for i in range(7)],
            "recv_size": [hex(r64(0x5A1E0 + i * 0x40 + 0x28)) for i in range(7)],
        }
        rec["post_ack_ep_fields"] = ep_fields

        if not ack:
            rec["status"] = "NO_CREATE_ACK"
            raise RuntimeError("create ACK (BAR0+0x5a001==1) not observed within 3.0s")

        bus_send_ring = r64(0x5A040)
        rec["bus_send_ring"] = {
            "from_card_send0_ep": hex(bus_send_ring),
            "matches_expected_0x5409daac0": bus_send_ring == EXPECTED_BUS_SEND_RING,
        }
        if bus_send_ring == 0:
            raise RuntimeError("create ACK seen, but card send0_ep (BAR0+0x5a040) is 0")

        # Post-create channel config message (type=3, task_id=1, size=12) + ELBI handshake + second RAISE
        r8(0x5A40C)
        w32(0x5A400, 3); w32(0x5A404, vid); w32(0x5A408, 12)
        w8(0x5A40D, 2); w8(0x5A40E, 0); w8(0x5A40F, 0)
        w32(0x5A410, 256); w32(0x5A414, 256); w8(0x5A418, 0); w8(0x5A40C, 1)
        r8(0x5A40C); r8(0x5A001)
        rec["elbi_handshake_second_raise"] = set_data_elbi_irq_by_virtual_id(fd, vid)
        t_raise2_start = time.time_ns()
        safe_print("second RAISE (type=3 after ELBI 0xe10+0xe20 handshake)")
        simple_ioc(RAISE, 0)
        msg3_cleared_s = None
        t_msg3_deadline = time.time() + 1.0
        while time.time() < t_msg3_deadline:
            if r8(0x5A40C) == 0 and (cfg_read_u32(fd, 0xE20) & (1 << (vid & 0x1F))) == 0:
                msg3_cleared_s = round((time.time_ns() - t_raise2_start) / 1e9, 6)
                break
            time.sleep(0.0005)
        rec["second_raise_consumed"] = {
            "msg3_cleared_s": msg3_cleared_s,
            "cfg_0xe10": hex(cfg_read_u32(fd, 0xE10)),
            "cfg_0xe20": hex(cfg_read_u32(fd, 0xE20)),
            "msg_0x5a40c": r8(0x5A40C),
        }
        if msg3_cleared_s is None:
            raise RuntimeError("type=3 post-create message was not consumed within 1.0s")
        time.sleep(0.02)

        # T5: Resume P2 — load reference payload groups from cold-2, send 38 DMA transfers, verify G1 & G2
        ref_dir = Path(args.reference)
        ref_ios = [json.loads(l) for l in open(ref_dir / "gdb_ioctl.jsonl", encoding="utf-8")]
        groups = []
        for i in ref_ios:
            if i.get("cmd") != "0x40205020" or not i.get("payload", {}).get("path"):
                continue
            data = (ref_dir / i["payload"]["path"]).read_bytes()
            if data[:4] == b"SEND":
                h = parse_frame_header(data)
                groups.append({
                    "ref_seq": i["seq"],
                    "ref_msg": h["msg_id"],
                    "total_len": h["total_len"],
                    "slice_len": h["slice_len"],
                    "transfers": [bytearray(data)],
                })
            else:
                if not groups:
                    raise RuntimeError("continuation before SEND")
                groups[-1]["transfers"].append(bytearray(data))
        if len(groups) != 24 or sum(len(g["transfers"]) for g in groups) != 38:
            raise RuntimeError(
                "unexpected reference grouping %d/%d"
                % (len(groups), sum(len(g["transfers"]) for g in groups))
            )

        host_region = mmap.mmap(
            -1,
            1 << 20,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        X = ctypes.addressof(ctypes.c_char.from_buffer(host_region))
        X2 = X + 0x2D0
        host_region[0] = 1
        host_region[0x2D0] = 1
        rec["host_pointers"] = {"X": hex(X), "X2": hex(X2), "delta": 0x2D0}

        for gi, g in enumerate(groups):
            send = g["transfers"][0]
            bi = struct.unpack_from("<I", send, 0x124)[0] if len(send) >= 0x128 else None
            g["body_index"] = bi
            struct.pack_into("<I", send, 4, 0)
            struct.pack_into("<I", send, 0x18, gi & 0xFFFFFFFF)
            if bi == 16:
                struct.pack_into("<Q", send, 0x188, X)
            elif bi == 17:
                struct.pack_into("<Q", send, 0x188, X2)
            elif bi == 20:
                struct.pack_into("<Q", send, 0x180, X2)
            p = send.find(b"\xe0\x09\x00\x44")
            if p >= 0:
                if p + 8 <= len(send):
                    struct.pack_into("<I", send, p + 4, 0)
                if p + 0x1C <= len(send):
                    struct.pack_into("<I", send, p + 0x18, 3)
            for ti, t in enumerate(g["transfers"]):
                (outdir / "sent" / ("g%02d_t%d.bin" % (gi, ti))).write_bytes(bytes(t))

        seq_val = 0
        sent_events = []
        replies = []

        def xfer(local_paddr: int, size: int) -> None:
            r = struct.pack("<HBBIQQI4x", 0, 1, 1, 0, bus_send_ring, local_paddr, size)
            fcntl.ioctl(fd, XFER, ctypes.create_string_buffer(r, 32), True)

        def wait_reply(gi: int, expect_msg: int):
            deadline = time.time() + 15.0
            assembled = b""
            chunks = []
            header = None
            needed = None
            while time.time() < deadline:
                progressed = False
                for sl in range(7):
                    fo = 0x5A218 + sl * 0x40
                    if r8(fo) == 1:
                        ul = r32(0x5A1F0 + sl * 0x40)
                        if ul == 0 or ul > 262144:
                            raise RuntimeError("bad recv used_len slot=%d val=%d" % (sl, ul))
                        chunk = bytes(recv_slots[sl]["mmap"][:ul])
                        w8(fo, 0)
                        chunks.append({
                            "slot": sl,
                            "used_len": ul,
                            "t_ns": time.time_ns(),
                            "sha256": hashlib.sha256(chunk).hexdigest(),
                        })
                        assembled += chunk
                        progressed = True
                        if header is None and len(assembled) >= 0x40:
                            header = parse_frame_header(assembled)
                            if not header:
                                raise RuntimeError("reply not SEND: %s" % assembled[:32].hex())
                            needed = header["total_len"] + 256
                        if needed is not None and len(assembled) >= needed:
                            out = assembled[:needed]
                            ok = (
                                header["session"] == 0
                                and header["msg_id"] == expect_msg
                                and len(out) >= 0x128
                                and struct.unpack_from("<I", out, 0x124)[0] == gi + 1
                            )
                            return out, header, chunks, bool(ok)
                if not progressed:
                    time.sleep(0.001)
            raise RuntimeError(
                "timeout waiting reply group=%d expect_msg=%d assembled=%d needed=%r chunks=%r"
                % (gi, expect_msg, len(assembled), needed, chunks)
            )

        for gi, g in enumerate(groups):
            for ti, t in enumerate(g["transfers"]):
                size = len(t)
                send_slots[0]["mmap"][0:size] = bytes(t)
                w8(0x5A058, 2)
                w32(0x5A030, 262144)
                w32(0x5A030, size)
                t_send = time.time_ns()
                xfer(send_slots[0]["dma_addr"], size)
                w32(0x5A048, size)
                w32(0x5A050, seq_val)
                w8(0x5A058, 1)
                t0 = time.time()
                flag_clear = None
                while time.time() - t0 < 2.0:
                    if r8(0x5A058) == 0:
                        flag_clear = round(time.time() - t0, 6)
                        break
                    time.sleep(0.001)
                if flag_clear is None:
                    raise RuntimeError("send0 flag did not clear transfer group=%d t=%d" % (gi, ti))
                sent_events.append({
                    "event": "sent",
                    "group": gi,
                    "transfer_in_group": ti,
                    "size": size,
                    "seq_counter": seq_val,
                    "send_flag_clear_s": flag_clear,
                    "t_ns": t_send,
                })
                seq_val += 1
            if g["total_len"] != 0:
                expect_msg = gi
                data, header, chunks, assoc_ok = wait_reply(gi, expect_msg)
                (outdir / "replies" / ("group_%02d.bin" % gi)).write_bytes(data)
                rrec = {
                    "event": "reply",
                    "group": gi,
                    "expected_msg": expect_msg,
                    "header": header,
                    "body_index": struct.unpack_from("<I", data, 0x124)[0],
                    "chunks": chunks,
                    "assembled_bytes": len(data),
                    "assoc_ok": assoc_ok,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                replies.append(rrec)
                if not assoc_ok:
                    raise RuntimeError("reply association mismatch: %r" % rrec)
            else:
                time.sleep(0.2)
                unexpected = [sl for sl in range(7) if r8(0x5A218 + sl * 0x40) == 1]
                replies.append({"event": "no_reply_final", "group": gi, "unexpected_flags": unexpected})

        rec["sent_events"] = sent_events
        rec["replies"] = replies
        rec["err_event_end"] = read_err_event_u32(bar0)
        out_reply = (outdir / "replies" / "group_19.bin").read_bytes()
        q_expected = np_quantized_output(ref_dir / "rt_output0.npy")
        q_obs = out_reply[0x200:0x600]
        out_ok = len(out_reply) >= 0x600 and q_obs == q_expected and fnv_oracle(q_obs) == ORACLE
        rec["output"] = {
            "group": 19,
            "offset_in_reply": 0x200,
            "bytes": len(q_obs),
            "fnv1a64_custom_seed": "0x%016x" % fnv_oracle(q_obs),
            "expected_q_sha256": hashlib.sha256(q_expected).hexdigest(),
            "observed_q_sha256": hashlib.sha256(q_obs).hexdigest(),
            "byte_equal_expected_q": q_obs == q_expected,
            "oracle_match": fnv_oracle(q_obs) == ORACLE,
        }
        (outdir / "output_int8.bin").write_bytes(q_obs)
        rec["gates"] = {
            "G1": bool(len([r for r in replies if r["event"] == "reply" and r["assoc_ok"]]) == 23),
            "G2": bool(out_ok),
        }
        rec["status"] = "P2_PASS" if (rec["gates"]["G1"] and rec["gates"]["G2"]) else "P2_FAIL"
        safe_print(json.dumps({
            "status": rec["status"],
            "gates": rec["gates"],
            "output": rec["output"],
            "replies": len([r for r in replies if r["event"] == "reply"]),
            "create_ack": rec.get("create_ack"),
            "create_ack_wait_s": rec.get("create_ack_wait_s"),
            "addrs_match": rec.get("expected_addrs_match"),
        }, indent=1))
    except Exception as e:
        rec["errors"].append(repr(e))
        if rec.get("status") == "SETUP":
            rec["status"] = "P2_ERROR"
        safe_print("P2 ERROR: %r" % (e,))
        try:
            rec["create_ack"] = locals().get("ack", rec.get("create_ack"))
        except Exception:
            pass
    finally:
        if armed:
            ok, err = save_evidence(outdir, rec)
            hold_until_poweroff(outdir, rec, ok, err)
        else:
            save_evidence(outdir, rec)
            try:
                for m in (bar0, bar1, bar2, bar4, bar5):
                    if m is not None:
                        try:
                            m.close()
                        except Exception:
                            pass
                os.close(fd)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
