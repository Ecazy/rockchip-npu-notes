#!/usr/bin/env python3
"""WO-3 Stage M1: Batch-preregistered hardware deletion & clean teardown verification.

Starts from WO-3b T4/T5 working cold replay baseline (p2_runner_v9b.py, C-1866/C-1867)
and verifies 5 cumulative deletion/minimization classes on hardware under a single
device lock window with pre-window and post-window vendor health oracle checks:

  * M1-C0: Generalize BAR0 task ring offset to dynamic `vid` (0x59000 + vid*0x1000),
           dynamically patch card-returned RPC handles (ctx_handle, cmd/weight mem,
           in/out mem), correlate replies via echoed `session_id`, monotonic card
           outbound `msg_id` (`0x5401d0100`), echoed `rpc_seq`, and `rep_op == req_op+1`,
           and verify 4-step hardware-synchronized clean teardown (`type=3` task_id
           restore -> `type=2` cc_cmp_pcie_task_destroy barrier `ring_base+1: 1 -> 0`
           -> FREE_CONT -> FREE_VID -> close).
  * M1-C1: Delete unused BAR1/BAR2/BAR4/BAR5 mmaps, OBJSYNC ioctl, GETVER ioctl,
           BAR0+0x58000..0x5830c obj_info reads/writes, BAR4+0x2104 read, and fsync(fd).
  * M1-C2: Delete 4,096 single-byte zero writes, redundant BAR0 readbacks, host_va
           descriptor writes, and send_slot+0x10 double writes; shrink coherent DMA
           ring buffers from 7+7 (14 x 256 KiB) to 1+2 (3 x 256 KiB).
  * M1-C3: Delete 6 optional diagnostic/query RPCs (g01 0x15, g02 0x11/0x0c,
           g06 0x11/0x09, g07 0x11/0x0a, g13 0x11/0x10, g14 0x2e), leaving 17 RPCs +
           MSG_FINISH (18 groups).
  * M1-C4: Delete g05 (0x11/0x00 IO_ATTR query) when tensor aligned_size is already
           known, testing whether firmware NNService state machine requires cmd=0x00
           before MSG_RUN (16 RPCs + MSG_FINISH = 17 groups).

Hard Rule 2 safety: if an application error occurs after `task_create` succeeds, we
attempt clean card teardown (`srv_park` + `task_destroy` barrier `ring_base+1 == 0`);
if `armed` is True and `destroy_confirmed` is False, all coherent DMA mappings and fd
are held alive in `hold_until_poweroff()`.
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
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402

DEV = "/dev/pcie-rkep-0000:02:00.0"
LOCK = "/tmp/rk1828-device.lock"
ORACLE = 0x15AD8318E64CE586
ORACLE_HEX = "0x15ad8318e64ce586"
EXPECTED_Q_SHA256 = "fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7"
BUF_SIZE = 0x40000  # 262,144 B


def ioc(d: int, t: str, n: int, s: int) -> int:
    return (d << 30) | (s << 16) | (ord(t) << 8) | n


SETRES = ioc(1, "P", 0x06, 4)     # 0x40045006
GETVER = ioc(2, "P", 0x00, 4)     # 0x80045000
REQVID = ioc(2, "P", 0x10, 4)     # 0x80045010
FREE_VID = ioc(1, "P", 0x11, 4)   # 0x40045011
RAISE = ioc(1, "P", 0x12, 4)      # 0x40045012
OBJSYNC = ioc(1, "P", 0x14, 4)    # 0x40045014
XFER = ioc(1, "P", 0x20, 32)      # 0x40205020
ALLOC = ioc(3, "P", 0x30, 16)     # 0xc0105030
FREE_CONT = ioc(1, "P", 0x31, 16) # 0x40105031
SETCONT = ioc(1, "P", 0x32, 16)   # 0x40105032


def fsync_dir(path: Path) -> None:
    dfd = os.open(str(path), os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json_fsync(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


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


def hold_until_poweroff(outdir: Path, rec: dict) -> None:
    arm_signal_protection()
    ok, err = True, None
    try:
        write_json_fsync(outdir / "m1_summary.json", rec)
        write_json_fsync(outdir / "hold.json", {
            "hold": True,
            "status": rec.get("status"),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
    except Exception as e:
        ok, err = False, repr(e)
    safe_print("HOLD: fd + registered DMA buffers kept alive; end only by whole-machine power-off.")
    if not ok:
        safe_print("SAVE ERROR:", err)
        safe_print(json.dumps(rec, indent=1))
    while True:
        time.sleep(3600)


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
        + b"\x00" * 24
    )


def parse_frame_header(b: bytes) -> dict | None:
    if len(b) < 0x40 or b[:4] != b"SEND":
        return None
    return {
        "session": struct.unpack_from("<I", b, 4)[0],
        "magic": struct.unpack_from("<I", b, 8)[0],
        "total_len": struct.unpack_from("<I", b, 0x0C)[0],
        "rec_magic": struct.unpack_from("<I", b, 0x14)[0],
        "msg_id": struct.unpack_from("<Q", b, 0x18)[0],
        "slice_len": struct.unpack_from("<I", b, 0x24)[0],
    }


def cfg_read_u32(fd: int, off: int) -> int:
    os.lseek(fd, off, os.SEEK_SET)
    raw = os.read(fd, 4)
    if len(raw) != 4:
        raise RuntimeError(f"short PCI config read at 0x{off:x}: {raw!r}")
    return struct.unpack("<I", raw)[0]


def cfg_write_u32(fd: int, off: int, val: int, do_fsync: bool = False) -> None:
    os.lseek(fd, off, os.SEEK_SET)
    n = os.write(fd, struct.pack("<I", val & 0xFFFFFFFF))
    if n != 4:
        raise RuntimeError(f"short PCI config write at 0x{off:x}: {n}")
    if do_fsync:
        try:
            os.fsync(fd)
        except OSError:
            pass


def set_data_elbi_irq(fd: int, vid: int, do_fsync: bool = False, timeout_s: float = 2.0) -> dict:
    if vid <= 0 or vid >= 256:
        raise ValueError(f"invalid virtual_id {vid!r}")
    t0 = time.time_ns()
    _ = cfg_read_u32(fd, 0xE10)
    deadline = time.time() + timeout_s
    lock_polls = 0
    while True:
        lock_polls += 1
        cur_lock = cfg_read_u32(fd, 0xE10)
        if cur_lock == 0:
            cfg_write_u32(fd, 0xE10, vid, do_fsync=do_fsync)
            if cfg_read_u32(fd, 0xE10) == vid:
                break
        if time.time() >= deadline:
            raise TimeoutError(f"ELBI 0xe10 lock timeout (vid={vid} last=0x{cur_lock:x})")
        time.sleep(0.0005)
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
            raise TimeoutError(f"ELBI 0x{reg:x} bit 0x{bit:x} busy timeout (cur=0x{cur_flag:x})")
        time.sleep(0.0005)
    new_flag = (cur_flag | bit) & 0xFFFFFFFF
    cfg_write_u32(fd, reg, new_flag, do_fsync=do_fsync)
    t1 = time.time_ns()
    return {
        "vid": vid,
        "lock_polls": lock_polls,
        "flag_reg": hex(reg),
        "flag_written": hex(new_flag),
        "flag_polls": flag_polls,
        "elapsed_us": round((t1 - t0) / 1e3, 2),
    }


def read_err_event_u32(bar0: mmap.mmap) -> dict:
    dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802C + 4 * i).value for i in range(8)]
    raw = struct.pack("<8I", *dwords)
    return {
        "bytes_hex": raw.hex(),
        "err_0x19_ca": raw[0x19],
        "err_0x1a_ct": raw[0x1A],
        "err_0x1b_poll": raw[0x1B],
        "nonzero": {hex(i): raw[i] for i in range(32) if raw[i] != 0},
    }


def load_reference_groups(ref_dir: Path) -> list[dict]:
    ref_ios = [json.loads(line) for line in open(ref_dir / "gdb_ioctl.jsonl", encoding="utf-8")]
    groups: list[dict] = []
    for item in ref_ios:
        if item.get("cmd") != "0x40205020" or not item.get("payload", {}).get("path"):
            continue
        data = (ref_dir / item["payload"]["path"]).read_bytes()
        if data[:4] == b"SEND":
            h = parse_frame_header(data)
            assert h is not None
            op = struct.unpack_from("<I", data, 0x134)[0] if len(data) >= 0x138 else None
            groups.append({
                "orig_idx": len(groups),
                "total_len": h["total_len"],
                "opcode": op,
                "transfers": [bytearray(data)],
            })
        else:
            groups[-1]["transfers"].append(bytearray(data))
    if len(groups) != 24 or sum(len(g["transfers"]) for g in groups) != 38:
        raise RuntimeError(f"unexpected reference grouping {len(groups)}")
    return groups


def run_variant(
    variant_id: str,
    session_id: int,
    outdir: Path,
    ref_dir: Path,
    q_expected: bytes,
    *,
    extra_bars_and_ioctls: bool,
    verbose_bar0_setup: bool,
    n_send: int,
    n_recv: int,
    drop_orig_indices: set[int],
) -> tuple[dict, bool]:
    """Execute one M1 variant. Returns (step_record, must_hold_on_error)."""
    vdir = outdir / variant_id
    vdir.mkdir(parents=True, exist_ok=True)
    srec: dict = {
        "variant": variant_id,
        "session_id": hex(session_id),
        "config": {
            "extra_bars_and_ioctls": extra_bars_and_ioctls,
            "verbose_bar0_setup": verbose_bar0_setup,
            "n_send": n_send,
            "n_recv": n_recv,
            "dropped_orig_groups": sorted(drop_orig_indices),
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "INIT",
        "errors": [],
    }

    fd = os.open(DEV, os.O_RDWR)
    bar0 = bar1 = bar2 = bar4 = bar5 = None
    send_slots: list[dict] = []
    recv_slots: list[dict] = []
    vid: int | None = None
    ring_base = 0
    msg_base = 0
    armed = False
    task_created = False
    destroy_confirmed = False
    send_ctrl_msg_fn = None

    def setres(v: int) -> int:
        b = ctypes.create_string_buffer(struct.pack("<i", v), 4)
        fcntl.ioctl(fd, SETRES, b, True)
        return struct.unpack("<i", b.raw[:4])[0]

    def simple_ioc(cmd: int, val: int = 0) -> int:
        b = ctypes.create_string_buffer(struct.pack("<i", val), 4)
        fcntl.ioctl(fd, cmd, b, True)
        return struct.unpack("<i", b.raw[:4])[0]

    def alloc_buf(size: int) -> tuple[int, mmap.mmap, int]:
        p = ctypes.create_string_buffer(struct.pack("<QI4x", 0, size), 16)
        fcntl.ioctl(fd, ALLOC, p, True)
        da = struct.unpack_from("<Q", p.raw, 0)[0]
        if not da:
            raise RuntimeError("ALLOC returned dma_addr=0")
        s = ctypes.create_string_buffer(struct.pack("<QI4x", da, size), 16)
        fcntl.ioctl(fd, SETCONT, s, True)
        m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        va = ctypes.addressof(ctypes.c_char.from_buffer(m))
        return da, m, va

    def free_buf(da: int, size: int, m: mmap.mmap) -> None:
        m.close()
        p = ctypes.create_string_buffer(struct.pack("<QI4x", da, size), 16)
        fcntl.ioctl(fd, FREE_CONT, p, True)

    try:
        t_start = time.time_ns()
        setres(1)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        if extra_bars_and_ioctls:
            fcntl.ioctl(fd, OBJSYNC, 0x58000)
            setres(7); bar1 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            setres(2); bar2 = mmap.mmap(fd, 0x4000000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            setres(3); bar4 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            setres(8); bar5 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        def w32(off: int, v: int) -> None:
            ctypes.c_uint32.from_buffer(bar0, off).value = v & 0xFFFFFFFF

        def r32(off: int) -> int:
            return ctypes.c_uint32.from_buffer(bar0, off).value

        def w64(off: int, v: int) -> None:
            ctypes.c_uint64.from_buffer(bar0, off).value = v & 0xFFFFFFFFFFFFFFFF

        def r64(off: int) -> int:
            return ctypes.c_uint64.from_buffer(bar0, off).value

        def w8(off: int, v: int) -> None:
            bar0[off] = v & 0xFF

        def r8(off: int) -> int:
            return bar0[off]

        srec["err_event_start"] = read_err_event_u32(bar0)
        if extra_bars_and_ioctls:
            _ = r32(0x58004)
            _ = r32(0x58000)
            arm_signal_protection()
            armed = True
            w32(0x58300, 0x30301)
            _ = (r32(0x58300), r32(0x58304), r32(0x58308), r32(0x5830C))
            srec["getver"] = simple_ioc(GETVER, 0)
            if bar4 is not None:
                srec["bar4_2104"] = hex(ctypes.c_uint32.from_buffer(bar4, 0x2104).value)

        vid = simple_ioc(REQVID, -1)
        if vid <= 0 or vid > 7:
            raise RuntimeError(f"unexpected vid={vid} (cc_cmp_pcie supports 1..7)")
        ring_base = 0x59000 + vid * 0x1000
        msg_base = ring_base + 0x400
        send_ring = ring_base + 0x20
        recv_ring = ring_base + 0x20 + n_send * 0x40
        srec["vid"] = vid
        srec["ring_base"] = hex(ring_base)
        srec["proxy_task1_active"] = bool(r8(0x5A000) == 1 and r32(0x5A008) > 0)

        arm_signal_protection()
        armed = True

        if verbose_bar0_setup:
            for off in range(ring_base, ring_base + 0x1000):
                w8(off, 0)
            w8(ring_base + 0x00, 1)
            r8(ring_base + 0x03); w8(ring_base + 0x03, 0)
            w8(ring_base + 0x02, 0)
            r8(ring_base + 0x03); w8(ring_base + 0x03, 0)
            w32(ring_base + 0x0C, n_recv)
            w64(ring_base + 0x18, BUF_SIZE)
            w32(ring_base + 0x08, n_send)
            w64(ring_base + 0x10, BUF_SIZE)
            r8(ring_base + 0x03); w8(ring_base + 0x03, 0)
        else:
            zero_dwords = (0x20 + (n_send + n_recv) * 0x40) // 4
            for i in range(zero_dwords):
                w32(ring_base + 4 * i, 0)
            for i in range(8):
                w32(msg_base + 4 * i, 0)
            w8(ring_base + 0x00, 1)
            w32(ring_base + 0x08, n_send)
            w32(ring_base + 0x0C, n_recv)
            w64(ring_base + 0x10, BUF_SIZE)
            w64(ring_base + 0x18, BUF_SIZE)

        for i in range(n_recv):
            da, m, va = alloc_buf(BUF_SIZE)
            m[:512] = b"\x00" * 512
            recv_slots.append({"index": i, "dma_addr": da, "mmap": m, "va": va})
        for i in range(n_send):
            da, m, va = alloc_buf(BUF_SIZE)
            send_slots.append({"index": i, "dma_addr": da, "mmap": m, "va": va})

        if verbose_bar0_setup:
            r32(ring_base); r32(ring_base)
            w64(recv_ring + 0x00, recv_slots[0]["va"])
            for i, s in enumerate(recv_slots):
                base = recv_ring + i * 0x40
                r32(ring_base)
                w64(base + 0x08, s["dma_addr"])
                w8(base + 0x38, 0)
                r32(ring_base); r64(base + 0x08)
                if i + 1 < len(recv_slots):
                    w64(recv_ring + (i + 1) * 0x40 + 0x00, recv_slots[i + 1]["va"])
            w64(send_ring + 0x00, send_slots[0]["va"])
            for i, s in enumerate(send_slots):
                base = send_ring + i * 0x40
                r32(ring_base)
                w64(base + 0x08, s["dma_addr"])
                r32(ring_base); r64(base + 0x08)
                if i + 1 < len(send_slots):
                    w64(send_ring + (i + 1) * 0x40 + 0x00, send_slots[i + 1]["va"])
        else:
            for i, s in enumerate(send_slots):
                w64(send_ring + i * 0x40 + 0x08, s["dma_addr"])
            for i, s in enumerate(recv_slots):
                w64(recv_ring + i * 0x40 + 0x08, s["dma_addr"])

        def send_ctrl_msg(mtype: int, payload: bytes = b"", wait_ack_byte: tuple[int, int] | None = None) -> dict:
            assert vid is not None
            for k, bval in enumerate(payload):
                w8(msg_base + 0x0D + k, bval)
            w32(msg_base + 0x00, mtype)
            w32(msg_base + 0x04, vid)
            w32(msg_base + 0x08, len(payload))
            w8(msg_base + 0x0C, 1)
            elbi = set_data_elbi_irq(fd, vid, do_fsync=extra_bars_and_ioctls)
            t0 = time.time_ns()
            simple_ioc(RAISE, 0)
            reg = 0xE20 + 4 * (vid >> 5)
            bit = 1 << (vid & 0x1F)
            deadline = time.time() + 3.0
            while time.time() < deadline:
                cond_msg = (r8(msg_base + 0x0C) == 0)
                cond_elbi = ((cfg_read_u32(fd, reg) & bit) == 0)
                cond_ack = True if wait_ack_byte is None else (r8(wait_ack_byte[0]) == wait_ack_byte[1])
                if cond_msg and cond_elbi and cond_ack:
                    return {
                        "type": mtype,
                        "elbi": elbi,
                        "wait_ms": round((time.time_ns() - t0) / 1e6, 3),
                    }
                time.sleep(0.0005)
            raise TimeoutError(
                f"ctrl msg type={mtype} timeout (msg_0c={r8(msg_base+0x0C)}, "
                f"cfg_elbi=0x{cfg_read_u32(fd, reg):x}, "
                f"ring_01={r8(ring_base+1)})"
            )

        send_ctrl_msg_fn = send_ctrl_msg

        # 1. Create task on card (`type = 1`), wait for `ring_base + 1 == 1`
        srec["task_create"] = send_ctrl_msg(1, b"", wait_ack_byte=(ring_base + 0x01, 1))
        task_created = True
        if verbose_bar0_setup:
            w8(ring_base + 0x01, 0)
        bus_send0 = r64(send_ring + 0x20)
        if bus_send0 == 0:
            raise RuntimeError("task_create ACK seen, but card send_slot[0].ep_phy == 0")
        srec["send0_ep_phy"] = hex(bus_send0)
        srec["recv0_ep_phy"] = hex(r64(recv_ring + 0x20))

        # 2. Switch NNService (`service_id = 2, cmd = 1`) onto our `vid`
        srec["srv_bind"] = send_ctrl_msg(3, struct.pack("<III", 2, 1, vid))
        time.sleep(0.01)

        # 3. Prepare selected RPC groups with dynamic handle patching
        all_groups = load_reference_groups(ref_dir)
        groups = [g for g in all_groups if g["orig_idx"] not in drop_orig_indices]
        srec["group_count"] = len(groups)
        srec["transfer_count"] = sum(len(g["transfers"]) for g in groups)

        seq_val = 0
        ctx_handle: int | None = None
        cmd_mem_handle: int | None = None
        weight_mem_handle: int | None = None
        in_dev_mem: int | None = None
        out_dev_mem: int | None = None
        out_reply_bytes: bytes | None = None
        reply_ok_count = 0
        first_reply_msg_id: int | None = None
        prev_reply_msg_id: int | None = None

        def xfer_to_card(local_paddr: int, size: int) -> None:
            r = struct.pack("<HBBIQQI4x", 0, 1, 1, 0, bus_send0, local_paddr, size)
            fcntl.ioctl(fd, XFER, ctypes.create_string_buffer(r, 32), True)

        def wait_reply(expect_rpc_seq: int, expect_rep_op: int) -> bytes:
            nonlocal first_reply_msg_id, prev_reply_msg_id
            deadline = time.time() + 15.0
            assembled = bytearray()
            header = None
            needed = None
            while time.time() < deadline:
                progressed = False
                for sl in range(n_recv):
                    fo = recv_ring + sl * 0x40 + 0x38
                    if r8(fo) == 1:
                        ul = r32(recv_ring + sl * 0x40 + 0x10)
                        if ul == 0 or ul > BUF_SIZE:
                            raise RuntimeError(f"bad recv used_len slot={sl} val={ul}")
                        assembled.extend(recv_slots[sl]["mmap"][:ul])
                        recv_slots[sl]["mmap"][:min(ul, 512)] = b"\x00" * min(ul, 512)
                        w8(fo, 0)
                        progressed = True
                        if header is None and len(assembled) >= 0x40:
                            header = parse_frame_header(bytes(assembled[:0x40]))
                            if not header:
                                raise RuntimeError(f"reply not SEND: {bytes(assembled[:32]).hex()}")
                            needed = header["total_len"] + 256
                        if needed is not None and len(assembled) >= needed:
                            out = bytes(assembled[:needed])
                            rep_seq = struct.unpack_from("<I", out, 0x124)[0]
                            rep_op = struct.unpack_from("<I", out, 0x134)[0]
                            rep_ctx = struct.unpack_from("<Q", out, 0x108)[0]
                            msg_monotonic = (
                                True
                                if prev_reply_msg_id is None
                                else (header["msg_id"] == prev_reply_msg_id + 1)
                            )
                            ctx_ok = (True if ctx_handle is None else (rep_ctx == ctx_handle))
                            if (
                                header["session"] != session_id
                                or header["magic"] != 0x000CAFFE
                                or header["rec_magic"] != 0xBBB1BAAC
                                or not msg_monotonic
                                or rep_seq != expect_rpc_seq
                                or rep_op != expect_rep_op
                                or not ctx_ok
                            ):
                                raise RuntimeError(
                                    f"reply mismatch: hdr={header} exp_sess=0x{session_id:x} "
                                    f"prev_msg={prev_reply_msg_id} rep_seq={rep_seq} (exp {expect_rpc_seq}) "
                                    f"rep_op=0x{rep_op:x} (exp 0x{expect_rep_op:x})"
                                )
                            if first_reply_msg_id is None:
                                first_reply_msg_id = header["msg_id"]
                            prev_reply_msg_id = header["msg_id"]
                            return out
                if not progressed:
                    time.sleep(0.0005)
            raise TimeoutError(f"timeout waiting reply seq={expect_rpc_seq} got={len(assembled)}/{needed}")

        for gi, g in enumerate(groups):
            orig = g["orig_idx"]
            t0_buf = g["transfers"][0]
            struct.pack_into("<I", t0_buf, 0x04, session_id)  # unique session_id per variant
            struct.pack_into("<Q", t0_buf, 0x18, gi)          # host outbound msg_id = gi
            if g["total_len"] != 0:
                rpc_seq = gi + 1
                struct.pack_into("<I", t0_buf, 0x124, rpc_seq)
                if orig != 0:
                    assert ctx_handle is not None
                    struct.pack_into("<Q", t0_buf, 0x108, ctx_handle)
                if orig == 9:
                    assert cmd_mem_handle is not None
                    struct.pack_into("<Q", t0_buf, 0x188, cmd_mem_handle)
                elif orig in (10, 11):
                    assert weight_mem_handle is not None
                    struct.pack_into("<Q", t0_buf, 0x188, weight_mem_handle)
                elif orig == 15:
                    struct.pack_into("<Q", t0_buf, 0x188, 1)  # host_tag = 1
                elif orig == 16:
                    struct.pack_into("<Q", t0_buf, 0x188, 2)  # host_tag = 2
                elif orig == 17:
                    assert in_dev_mem is not None
                    struct.pack_into("<Q", t0_buf, 0x188, in_dev_mem)
                elif orig == 18:
                    assert in_dev_mem is not None and out_dev_mem is not None
                    struct.pack_into("<Q", t0_buf, 0x1A0, in_dev_mem)
                    struct.pack_into("<Q", t0_buf, 0x1A8, out_dev_mem)
                elif orig == 19:
                    assert out_dev_mem is not None
                    struct.pack_into("<Q", t0_buf, 0x180, 2)
                    struct.pack_into("<Q", t0_buf, 0x188, out_dev_mem)
                elif orig == 20:
                    assert in_dev_mem is not None
                    struct.pack_into("<Q", t0_buf, 0x180, in_dev_mem)
                elif orig == 21:
                    assert out_dev_mem is not None
                    struct.pack_into("<Q", t0_buf, 0x180, out_dev_mem)

            for ti, chunk in enumerate(g["transfers"]):
                sz = len(chunk)
                send_slots[0]["mmap"][:sz] = bytes(chunk)
                w8(send_ring + 0x38, 2)
                if verbose_bar0_setup:
                    w32(send_ring + 0x10, BUF_SIZE)
                    w32(send_ring + 0x10, sz)
                xfer_to_card(send_slots[0]["dma_addr"], sz)
                w32(send_ring + 0x28, sz)
                w32(send_ring + 0x30, seq_val)
                w8(send_ring + 0x38, 1)
                t_wait = time.time()
                while r8(send_ring + 0x38) != 0:
                    if time.time() - t_wait > 3.0:
                        raise TimeoutError(f"send_slot[0] flag timeout gi={gi} ti={ti}")
                    time.sleep(0.0005)
                seq_val += 1

            if g["total_len"] != 0:
                req_op = g["opcode"]
                assert req_op is not None
                rep = wait_reply(gi + 1, req_op + 1)
                reply_ok_count += 1
                if orig == 0:
                    ctx_handle = struct.unpack_from("<Q", rep, 0x108)[0]
                elif orig == 8:
                    cmd_mem_handle = struct.unpack_from("<Q", rep, 0x19C)[0]
                    weight_mem_handle = struct.unpack_from("<Q", rep, 0x1AC)[0]
                elif orig == 15:
                    in_dev_mem = struct.unpack_from("<Q", rep, 0x188)[0]
                elif orig == 16:
                    out_dev_mem = struct.unpack_from("<Q", rep, 0x188)[0]
                elif orig == 19:
                    out_reply_bytes = rep
            else:
                time.sleep(0.02)

        srec["handles"] = {
            "ctx_handle": hex(ctx_handle or 0),
            "cmd_mem_handle": hex(cmd_mem_handle or 0),
            "weight_mem_handle": hex(weight_mem_handle or 0),
            "in_dev_mem": hex(in_dev_mem or 0),
            "out_dev_mem": hex(out_dev_mem or 0),
        }
        srec["reply_msg_id_range"] = [first_reply_msg_id, prev_reply_msg_id]

        if out_reply_bytes is None or len(out_reply_bytes) < 0x600:
            raise RuntimeError("missing output readback reply")
        q_obs = out_reply_bytes[0x200:0x600]
        (vdir / "output-0.bin").write_bytes(q_obs)
        obs_fnv = fnv_oracle(q_obs)
        obs_sha = hashlib.sha256(q_obs).hexdigest()
        g1_ok = (reply_ok_count == len(groups) - 1)
        g2_ok = (q_obs == q_expected and obs_fnv == ORACLE and obs_sha == EXPECTED_Q_SHA256)
        srec["gates"] = {"G1": g1_ok, "G2": g2_ok}
        srec["replies_verified"] = reply_ok_count
        srec["output"] = {
            "bytes": len(q_obs),
            "fnv1a64": f"0x{obs_fnv:016x}",
            "sha256": obs_sha,
            "byte_equal_expected": q_obs == q_expected,
        }

        # 4. Clean hardware-synchronized teardown:
        other_vid = 1 if (vid != 1 and r8(0x5A000) == 1 and r32(0x5A008) > 0) else 0
        srec["srv_park_target_vid"] = other_vid
        srec["srv_park"] = send_ctrl_msg(3, struct.pack("<III", 2, 1, other_vid))
        time.sleep(0.02)

        w8(ring_base + 0x01, 1)
        srec["task_destroy"] = send_ctrl_msg(2, b"", wait_ack_byte=(ring_base + 0x01, 0))
        w8(ring_base + 0x00, 0)
        destroy_confirmed = True

        srec["err_event_end"] = read_err_event_u32(bar0)

        for s in send_slots:
            free_buf(s["dma_addr"], BUF_SIZE, s["mmap"])
        send_slots.clear()
        for s in recv_slots:
            free_buf(s["dma_addr"], BUF_SIZE, s["mmap"])
        recv_slots.clear()
        simple_ioc(FREE_VID, vid)
        vid = None
        for m in (bar5, bar4, bar2, bar1, bar0):
            if m is not None:
                m.close()
        bar0 = bar1 = bar2 = bar4 = bar5 = None
        os.close(fd)
        fd = -1
        armed = False

        err_clean = (len(srec["err_event_end"]["nonzero"]) == 0)
        srec["elapsed_ms"] = round((time.time_ns() - t_start) / 1e6, 2)
        srec["status"] = "PASS" if (g1_ok and g2_ok and destroy_confirmed and err_clean) else "FAIL"
        write_json_fsync(vdir / "result.json", srec)
        return srec, False

    except Exception as e:
        srec["errors"].append(repr(e))
        srec["status"] = "ERROR"
        # If task was created on card, attempt clean hardware-synchronized task_destroy
        # before deciding whether HOLD is required.
        if task_created and not destroy_confirmed and bar0 is not None and vid is not None and send_ctrl_msg_fn is not None:
            try:
                other_vid = 1 if (vid != 1 and bar0[0x5A000] == 1 and ctypes.c_uint32.from_buffer(bar0, 0x5A008).value > 0) else 0
                srec["recovery_srv_park"] = send_ctrl_msg_fn(3, struct.pack("<III", 2, 1, other_vid))
                time.sleep(0.02)
                bar0[ring_base + 0x01] = 1
                srec["recovery_task_destroy"] = send_ctrl_msg_fn(2, b"", wait_ack_byte=(ring_base + 0x01, 0))
                bar0[ring_base + 0x00] = 0
                destroy_confirmed = True
            except Exception as te:
                srec["errors"].append(f"teardown_recovery_failed: {te!r}")
        try:
            if bar0 is not None:
                srec["err_event_on_error"] = read_err_event_u32(bar0)
        except Exception:
            pass
        write_json_fsync(vdir / "result.json", srec)
        if armed and not destroy_confirmed:
            return srec, True
        for s in send_slots:
            try:
                free_buf(s["dma_addr"], BUF_SIZE, s["mmap"])
            except Exception:
                pass
        for s in recv_slots:
            try:
                free_buf(s["dma_addr"], BUF_SIZE, s["mmap"])
            except Exception:
                pass
        if vid is not None and fd >= 0:
            try:
                simple_ioc(FREE_VID, vid)
            except Exception:
                pass
        for m in (bar5, bar4, bar2, bar1, bar0):
            if m is not None:
                try:
                    m.close()
                except Exception:
                    pass
        if fd >= 0:
            try:
                os.close(fd)
            except Exception:
                pass
        return srec, False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--reference", default=str(WIN / "cold-2"))
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit(f"not under expected device lock: {lock_text!r}")
    if os.geteuid() != 0:
        raise SystemExit("needs root inside container")
    if not os.path.exists(DEV):
        raise SystemExit(f"missing device node {DEV}")

    ref_dir = Path(args.reference).resolve()
    q_expected = np_quantized_output(ref_dir / "rt_output0.npy")

    summary: dict = {
        "tool": "WO-3 Stage M1 hardware minimization verifier v2",
        "purpose": args.purpose,
        "lock_text": lock_text,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": [],
        "status": "RUNNING",
    }

    safe_print("=== [M1] Pre-window vendor health oracle ===")
    pre_h = ONB.health_check(str(outdir), "pre", oracle=ORACLE_HEX)
    summary["pre_health"] = pre_h
    if not pre_h.get("ok"):
        summary["status"] = "PRE_HEALTH_FAIL"
        write_json_fsync(outdir / "m1_summary.json", summary)
        return 1

    variants = [
        ("M1-C0-dynamic-vid-teardown", 0x3100, dict(
            extra_bars_and_ioctls=True,
            verbose_bar0_setup=True,
            n_send=7, n_recv=7,
            drop_orig_indices=set(),
        )),
        ("M1-C1-minimal-bars-ioctls", 0x3101, dict(
            extra_bars_and_ioctls=False,
            verbose_bar0_setup=True,
            n_send=7, n_recv=7,
            drop_orig_indices=set(),
        )),
        ("M1-C2-minimal-mmio-3bufs", 0x3102, dict(
            extra_bars_and_ioctls=False,
            verbose_bar0_setup=False,
            n_send=1, n_recv=2,
            drop_orig_indices=set(),
        )),
        ("M1-C3-drop-6-diag-rpcs", 0x3103, dict(
            extra_bars_and_ioctls=False,
            verbose_bar0_setup=False,
            n_send=1, n_recv=2,
            drop_orig_indices={1, 2, 6, 7, 13, 14},
        )),
        ("M1-C4-drop-io-attr-query", 0x3104, dict(
            extra_bars_and_ioctls=False,
            verbose_bar0_setup=False,
            n_send=1, n_recv=2,
            drop_orig_indices={1, 2, 5, 6, 7, 13, 14},
        )),
    ]

    for vid_name, sess_id, cfg in variants:
        safe_print(f"=== [M1] Running {vid_name} (session=0x{sess_id:x}) ===")
        srec, must_hold = run_variant(vid_name, sess_id, outdir, ref_dir, q_expected, **cfg)
        summary["steps"].append(srec)
        safe_print(json.dumps({
            "variant": vid_name,
            "status": srec["status"],
            "vid": srec.get("vid"),
            "session_id": srec.get("session_id"),
            "reply_msg_ids": srec.get("reply_msg_id_range"),
            "gates": srec.get("gates"),
            "replies": srec.get("replies_verified"),
            "fnv": srec.get("output", {}).get("fnv1a64"),
            "elapsed_ms": srec.get("elapsed_ms"),
            "errors": srec.get("errors"),
        }))
        if must_hold:
            summary["status"] = f"HOLD_ON_{vid_name}"
            hold_until_poweroff(outdir, summary)
        if srec["status"] != "PASS":
            summary["status"] = f"STOP_ON_{vid_name}"
            write_json_fsync(outdir / "m1_summary.json", summary)
            return 1

    safe_print("=== [M1] Post-window vendor health oracle ===")
    post_h = ONB.health_check(str(outdir), "post", oracle=ORACLE_HEX)
    summary["post_health"] = post_h
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    all_pass = all(s["status"] == "PASS" for s in summary["steps"]) and bool(post_h.get("ok"))
    summary["status"] = "M1_ALL_PASS" if all_pass else "POST_HEALTH_FAIL"
    write_json_fsync(outdir / "m1_summary.json", summary)
    safe_print(f"=== [M1] Finished: {summary["status"]} ===")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
