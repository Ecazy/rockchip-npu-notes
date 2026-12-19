#!/usr/bin/env python3
"""A3: read the DesignWare PCIe DMA channel state through BAR4 and decide quiescence.

Why this file exists
--------------------
"A3 静止确认" used to be an unanswerable question: the only available signals were
indirect ("the runtime still answers", "no leftover process"), and the admission
document had to record `dma_quiescent = unknown` for every run.

The vendor driver itself contains a hardware-level completion test.  In
`pcie_rkep_get_dma_status()` (pcie-rkep.c, DKMS 3.3.1):

    ctrl1 = pcie_rkep_readl_dbi(pcie_rkep, ctr_off + PCIE_DMA_WR_CTRL_LO);
    left  = pcie_rkep_readl_dbi(pcie_rkep, ctr_off + PCIE_DMA_WR_XFERSIZE);
    if (PCIE_DMA_IS_STOP(ctrl1) && left == 0)
            ret = 1;                       /* <- "this transfer is finished" */

with `PCIE_DMA_IS_STOP(ctrl1) == ((ctrl1 & 0x60) == 0x60)` and
`ctr_off = PCIE_DMA_OFFSET + chn * 0x200`.

`pcie_rkep_readl_dbi()` is a plain `readl(pcie_rkep->bar4 + reg)`, and BAR4 is
mmap-able from userspace through `PCIE_EP_SET_MMAP_RESOURCE` +
`PCIE_EP_MMAP_RESOURCE_BAR4`.  So the *same* predicate the driver uses can be
evaluated from outside, read-only, without issuing any device command.

What this proves and what it does not
-------------------------------------
PROVES (when all channels report stopped + zero remaining, and stays that way):
    the host-side PCIe DMA engines have no transfer in flight and none pending.
    Combined with a completed task this is *task-bound drain evidence* for the
    host<->device transfers of that task.

DOES NOT PROVE:
    anything about DMA initiated by the device/NPU into its own DDR, about the
    NPU core pipeline, or about a task that never completed.  A hung task can
    leave the DW engines idle while the device keeps working internally.
    Silence of these registers is NOT proof that the device is quiescent.

Usage:
    # pure decode, no device: feed register values you already have
    python3 rkep_dma_state.py --parse regs.json

    # read-only hardware read; refuses unless explicitly authorised
    python3 rkep_dma_state.py --read --approval "text of the human approval"
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

# ---- register map, copied verbatim from pcie-rkep.c (DKMS 3.3.1) ------------
DMA_BASE = 0x0
CHANNEL_STRIDE = 0x200
CHANNELS = 2

WR_CTRL_LO = 0x200
WR_XFERSIZE = 0x208
WR_INT_STATUS = 0x4C
WR_INT_MASK = 0x54
WR_INT_CLEAR = 0x58
WR_ERR_STATUS = 0x5C

RD_CTRL_LO = 0x300
RD_XFERSIZE = 0x308
RD_INT_STATUS = 0xA0
RD_INT_MASK = 0xA8
RD_INT_CLEAR = 0xAC
RD_ERR_STATUS_LOW = 0xB8
RD_ERR_STATUS_HIGH = 0xBC

STOP_MASK = 0x60
STOP_VALUE = 0x60


def channel_regs(chn: int) -> dict:
    """Absolute BAR4 offsets of one channel's status registers."""
    off = DMA_BASE + chn * CHANNEL_STRIDE
    return {"wr_ctrl_lo": off + WR_CTRL_LO,
            "wr_xfersize": off + WR_XFERSIZE,
            "rd_ctrl_lo": off + RD_CTRL_LO,
            "rd_xfersize": off + RD_XFERSIZE}


def required_offsets() -> list[int]:
    offs = [WR_INT_STATUS, WR_INT_MASK, WR_ERR_STATUS,
            RD_INT_STATUS, RD_INT_MASK, RD_ERR_STATUS_LOW, RD_ERR_STATUS_HIGH]
    for chn in range(CHANNELS):
        offs.extend(channel_regs(chn).values())
    return sorted(offs)


def is_stop(ctrl_lo: int) -> bool:
    """The driver's own test: bits 5 and 6 both set means the channel is stopped."""
    return (ctrl_lo & STOP_MASK) == STOP_VALUE


def decode(regs: dict) -> dict:
    """Pure verdict from a BAR4 register snapshot.  `regs` maps offset -> u32.

    Returns a dict with a per-channel verdict and an overall `dma_quiescent`
    that is True only if every channel/direction is stopped AND reports 0 bytes
    left AND has no error status set.  Anything missing means `unknown`, never
    True -- an absent register must not be read as "idle".
    """
    out = {"channels": {}, "missing": [], "errors": [], "dma_quiescent": None}

    def get(off):
        if off in regs:
            return regs[off]
        out["missing"].append(hex(off))
        return None

    for chn in range(CHANNELS):
        r = channel_regs(chn)
        wr_ctrl, wr_left = get(r["wr_ctrl_lo"]), get(r["wr_xfersize"])
        rd_ctrl, rd_left = get(r["rd_ctrl_lo"]), get(r["rd_xfersize"])
        entry = {}
        for name, ctrl, left in (("wr", wr_ctrl, wr_left), ("rd", rd_ctrl, rd_left)):
            if ctrl is None or left is None:
                entry[name] = {"state": "unknown"}
                continue
            stopped = is_stop(ctrl)
            entry[name] = {"ctrl_lo": "0x%08x" % ctrl,
                           "stopped": stopped,
                           "bytes_left": left,
                           "idle": bool(stopped and left == 0)}
        out["channels"][str(chn)] = entry

    wr_int = get(WR_INT_STATUS)
    wr_mask = get(WR_INT_MASK)
    rd_int = get(RD_INT_STATUS)
    rd_mask = get(RD_INT_MASK)
    if None not in (wr_int, wr_mask):
        if wr_int & wr_mask:
            out["errors"].append("wr int_status 0x%08x & mask 0x%08x != 0"
                                 % (wr_int, wr_mask))
    if None not in (rd_int, rd_mask):
        if rd_int & rd_mask:
            out["errors"].append("rd int_status 0x%08x & mask 0x%08x != 0"
                                 % (rd_int, rd_mask))
    for name, off in (("wr_err", WR_ERR_STATUS), ("rd_err_lo", RD_ERR_STATUS_LOW),
                      ("rd_err_hi", RD_ERR_STATUS_HIGH)):
        v = get(off)
        if v:
            out["errors"].append("%s 0x%08x != 0" % (name, v))

    if out["missing"]:
        out["dma_quiescent"] = None
        out["why"] = "registers missing: a missing register is not evidence of idle"
        return out
    all_idle = all(entry[name]["idle"]
                   for entry in out["channels"].values() for name in ("wr", "rd"))
    out["dma_quiescent"] = bool(all_idle and not out["errors"])
    if not all_idle:
        out["why"] = "at least one channel is not stopped or still has bytes left"
    elif out["errors"]:
        out["why"] = "channels idle but error/int status is set"
    else:
        out["why"] = "all channels stopped with zero bytes left and no errors"
    return out


def stability(seq: list[dict], interval_s: float) -> dict:
    """A single idle snapshot is weak; require the idle state to persist."""
    if not seq:
        return {"stable": None, "samples": 0}
    idle = [d.get("dma_quiescent") for d in seq]
    regs = [d.get("snapshot") for d in seq]
    stable = all(v is True for v in idle) and all(r == regs[0] for r in regs)
    return {"stable": stable, "samples": len(seq),
            "window_s": interval_s * max(0, len(seq) - 1),
            "all_registers_identical": all(r == regs[0] for r in regs),
            "note": "a stable idle window is drain evidence for host<->device DMA; "
                    "it says nothing about device-internal DMA"}


BAR4_INDEX = 4
SYSFS_RESOURCE = "/sys/bus/pci/devices/0000:02:00.0/resource"


def bar_lengths(path: str = SYSFS_RESOURCE) -> dict:
    """Parse the sysfs resource table so we never mmap more than the BAR holds.

    An over-sized mmap is rejected by `pcie_rkep_mmap` with -EINVAL
    (`if (size > bar_size) return -EINVAL`), which looks like a permission error
    but is really a length error -- it cost one device round trip to learn that
    BAR4 here is 1 MB, not the 4 MB DBI window.
    """
    out = {}
    try:
        with open(path) as f:
            for i, line in enumerate(f):
                parts = line.split()
                if len(parts) < 3:
                    continue
                start, end = int(parts[0], 16), int(parts[1], 16)
                out["BAR%d" % i] = 0 if end < start else end - start + 1
    except OSError as exc:
        out["error"] = str(exc)
    return out


def _read_bar4(byte_count: int | None = None) -> dict:
    """Read the DMA status registers from BAR4.  Device action; gated by main()."""
    import fcntl
    import mmap

    PCIE_BASE = ord("P")
    def _IOW(nr, size):
        return (1 << 30) | (size << 16) | (PCIE_BASE << 8) | nr
    def _IO(nr):
        return (PCIE_BASE << 8) | nr
    PCIE_EP_SET_MMAP_RESOURCE = _IOW(0x06, 4)
    MMAP_RESOURCE_BAR4 = 3          # enum pcie_ep_mmap_resource
    DBI_SIZE = 0x400000

    dev = "/dev/pcie-rkep-0000:02:00.0"
    lengths = bar_lengths()
    bar_len = lengths.get("BAR%d" % BAR4_INDEX)
    fd = os.open(dev, os.O_RDWR)
    try:
        fcntl.ioctl(fd, PCIE_EP_SET_MMAP_RESOURCE,
                    struct.pack("i", MMAP_RESOURCE_BAR4))
        # Our highest register offset is 0x50c, so one page is plenty; never mmap
        # more than the BAR exposes.
        want = byte_count if byte_count is not None else 0x1000
        size = min(want, bar_len) if bar_len else min(want, DBI_SIZE)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        sys.stderr.write("READY_BAR4_MAPPED\n"); sys.stderr.flush()
        try:
            snap = {}
            for off in required_offsets():
                if off + 4 > size:
                    continue
                snap[off] = struct.unpack_from("<I", mm, off)[0]
            snap["_diagnostics"] = {"bar_lengths": lengths,
                                    "bar4_length": bar_len,
                                    "mmap_size": size}
            return snap
        finally:
            mm.close()
    finally:
        os.close(fd)


def scan_changes(frames: list[dict]) -> dict:
    """Which BAR4 offsets ever changed across a run, and how.

    The first attempt asked "did a channel ever look non-idle?" and got a false
    pass: two channel registers read 0x00000000 permanently, which the driver's
    stop test calls "not stopped".  A register that never changes cannot be
    observing a transfer, so the correct question is "which offsets MOVED".
    """
    if not frames:
        return {"offsets": {}, "frames": 0}
    offsets = sorted(set().union(*[set(f) for f in frames]))
    changed = {}
    for off in offsets:
        vals = [f.get(off) for f in frames]
        uniq = sorted({v for v in vals if v is not None})
        if len(uniq) > 1:
            first = next(i for i, v in enumerate(vals) if v != vals[0])
            changed["0x%03x" % off] = {
                "values": ["0x%08x" % v for v in uniq],
                "first_change_frame": first,
                "at_frame_time_s": None,
            }
    return {"frames": len(frames),
            "offsets_read": len(offsets),
            "changing_offsets": changed,
            "verdict": ("BAR4 is live during the run" if changed else
                        "NO offset in this window changed: it does not observe "
                        "this workload, so it cannot be used as DMA evidence")}


def is_busy(ctrl_lo: int, xfersize: int) -> bool:
    """The vendor driver's completion test, negated.

    `pcie_rkep_get_dma_status()` treats a channel as finished when
    `IS_STOP(ctrl_lo) && xfersize == 0`.  Measured at ~110 kHz on 2026-11-23 the
    pair really does move: ctrl_lo takes 0x04000068 (stopped) and 0x04000008
    (running), xfersize reaches 0x00040000 (256 KiB chunks).
    """
    return not is_stop(ctrl_lo) or xfersize != 0


def drain_check(samples: list[dict], window_s: float, *, max_gap_s: float = 0.05,
                errors: list[str] | None = None,
                task_id: str | None = None,
                completion_token: bool | None = None,
                submission_closed: bool = False) -> dict:
    """Report what a sample stream *shows*.  Never authorises reclaiming.

    Two independent reviews caught this function over-claiming, so its contract is
    now deliberately narrow:

      * it returns an **observation**, never a release licence --
        `reclaim_authorized` is hard-coded False;
      * sparse sampling invalidates the observation: a stream of
        t=0 busy, t=1 idle, t=100 idle used to yield "99 s continuously idle";
      * error status registers must have been read and be clear;
      * without a task id, a completion token and a closed submission boundary the
        result is `scope = observation_only`, because "these two channels stopped
        moving" says nothing about *this task's* resources.
    """
    errs = list(errors or [])
    if not samples:
        return {"observation": "none", "dma_quiescent_observation": None,
                "reclaim_authorized": False, "why": "no samples", "errors": errs}

    gaps = [b["t"] - a["t"] for a, b in zip(samples, samples[1:])]
    max_gap = max(gaps) if gaps else 0.0
    seen_busy = any(s["busy"] for s in samples)
    seen_idle = any(not s["busy"] for s in samples)
    tail = []
    for s in reversed(samples):
        if s["busy"]:
            break
        tail.append(s)
    tail_s = (samples[-1]["t"] - tail[-1]["t"]) if tail else 0.0

    out = {"samples": len(samples),
           "seen_busy": seen_busy, "seen_idle": seen_idle,
           "trailing_idle_s": round(tail_s, 4),
           "max_sample_gap_s": round(max_gap, 4),
           "max_gap_limit_s": max_gap_s,
           "errors": errs,
           "task_id": task_id,
           "completion_token": completion_token,
           "submission_closed": submission_closed,
           # a release decision is never this tool's output
           "reclaim_authorized": False}

    if errs:
        out.update(observation="error_status_set", dma_quiescent_observation=False,
                   why="DMA error/status bits are set: %s" % "; ".join(errs))
        return out
    if max_gap > max_gap_s:
        out.update(observation="sampling_gap_too_large",
                   dma_quiescent_observation=None,
                   why="max sample gap %.4fs > %.4fs: a gap can hide a transfer, "
                       "so the idle tail is not evidence" % (max_gap, max_gap_s))
        return out
    if not seen_busy:
        out.update(observation="never_busy", dma_quiescent_observation=None,
                   why="never observed busy: the predicate may not track this "
                       "workload")
        return out
    if not seen_idle:
        out.update(observation="never_idle", dma_quiescent_observation=False,
                   why="never observed idle")
        return out
    if tail_s < window_s:
        out.update(observation="idle_tail_too_short",
                   dma_quiescent_observation=False,
                   why="trailing idle %.3fs < required %.3fs" % (tail_s, window_s))
        return out

    out.update(observation="busy_then_idle",
               dma_quiescent_observation=True,
               why="busy was observed and the last %.3fs were idle" % tail_s)
    if task_id is None or completion_token is None or not submission_closed:
        out["scope"] = "observation_only"
        out["why"] += ("; but there is no task id / completion token / closed "
                       "submission boundary, so this is NOT task-bound drain "
                       "evidence for any resource")
    else:
        out["scope"] = "task_bound"
    return out


def _drain(offsets: list[int], window_s: float, timeout_s: float) -> dict:
    import fcntl
    import mmap
    import time

    PCIE_EP_SET_MMAP_RESOURCE = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x06
    MMAP_RESOURCE_BAR4 = 3
    lengths = bar_lengths()
    bar_len = lengths.get("BAR%d" % BAR4_INDEX) or 0
    size = min(max(offsets) + 8, bar_len)
    fd = os.open("/dev/pcie-rkep-0000:02:00.0", os.O_RDWR)
    samples = []
    t0 = time.monotonic()
    try:
        fcntl.ioctl(fd, PCIE_EP_SET_MMAP_RESOURCE, struct.pack("i", MMAP_RESOURCE_BAR4))
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        sys.stderr.write("READY_BAR4_MAPPED\n"); sys.stderr.flush()
        try:
            while time.monotonic() - t0 < timeout_s:
                busy = False
                for chn_ctrl, chn_xfer in ((0x200, 0x208), (0x500, 0x508)):
                    ctrl = struct.unpack_from("<I", mm, chn_ctrl)[0]
                    left = struct.unpack_from("<I", mm, chn_xfer)[0]
                    if is_busy(ctrl, left):
                        busy = True
                        break
                samples.append({"t": time.monotonic() - t0, "busy": busy})
        finally:
            mm.close()
    finally:
        os.close(fd)
    # read the error registers too: a drain claim without them is incomplete
    errs = []
    try:
        import fcntl as _f, mmap as _m
        fd2 = os.open("/dev/pcie-rkep-0000:02:00.0", os.O_RDWR)
        try:
            _f.ioctl(fd2, PCIE_EP_SET_MMAP_RESOURCE,
                     struct.pack("i", MMAP_RESOURCE_BAR4))
            mm2 = _m.mmap(fd2, min(max(offsets) + 8, bar_len), _m.MAP_SHARED, _m.PROT_READ)
            try:
                snap = {off: struct.unpack_from("<I", mm2, off)[0]
                        for off in (WR_ERR_STATUS, RD_ERR_STATUS_LOW,
                                    RD_ERR_STATUS_HIGH, WR_INT_STATUS, RD_INT_STATUS)}
            finally:
                mm2.close()
        finally:
            os.close(fd2)
        for name, off in (("wr_err", WR_ERR_STATUS), ("rd_err_lo", RD_ERR_STATUS_LOW),
                          ("rd_err_hi", RD_ERR_STATUS_HIGH)):
            if snap.get(off):
                errs.append("%s=0x%08x" % (name, snap[off]))
    except OSError as exc:
        errs.append("error registers unreadable: %s" % exc)
    res = drain_check(samples, window_s, errors=errs)
    res["register_snapshot"] = {("0x%03x" % k): "0x%08x" % v for k, v in snap.items()} \
        if 'snap' in dir() else {}
    return res


def _scan(span: int, frames: int, interval: float) -> dict:
    import fcntl
    import mmap
    import time

    PCIE_EP_SET_MMAP_RESOURCE = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x06
    MMAP_RESOURCE_BAR4 = 3
    lengths = bar_lengths()
    bar_len = lengths.get("BAR%d" % BAR4_INDEX) or 0
    size = min(span, bar_len)
    fd = os.open("/dev/pcie-rkep-0000:02:00.0", os.O_RDWR)
    seq = []
    try:
        fcntl.ioctl(fd, PCIE_EP_SET_MMAP_RESOURCE, struct.pack("i", MMAP_RESOURCE_BAR4))
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        sys.stderr.write("READY_BAR4_MAPPED\n"); sys.stderr.flush()
        try:
            for _ in range(frames):
                seq.append({off: struct.unpack_from("<I", mm, off)[0]
                            for off in range(0, size - 4, 4)})
                if interval:
                    time.sleep(interval)
        finally:
            mm.close()
    finally:
        os.close(fd)
    return scan_changes(seq)


POLL_OFFSETS = [0x200, 0x208, 0x20C, 0x214,      # chn0 WR: ctrl, xfersize, SAR, DAR
                0x500, 0x508, 0x50C, 0x514,      # chn1 RD: ctrl, xfersize, SAR, DAR
                0x04C, 0x0A0]                    # WR/RD int_status


def poll_summary(series: dict) -> dict:
    """Summarise a tight-loop poll: which registers are *levels*, which are events.

    A register that never leaves its reset value cannot be a liveness signal.
    A register that is non-zero at any instant is a level we could test.
    """
    out = {}
    for off, vals in series.items():
        uniq = sorted(set(vals))
        out["0x%03x" % off] = {
            "samples": len(vals),
            "distinct": len(uniq),
            "min": "0x%08x" % uniq[0],
            "max": "0x%08x" % uniq[-1],
            "ever_nonzero": any(v for v in uniq),
            "ever_changed": len(uniq) > 1,
        }
    return out


def _poll(offsets: list[int], seconds: float) -> dict:
    import fcntl
    import mmap
    import time

    PCIE_EP_SET_MMAP_RESOURCE = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x06
    MMAP_RESOURCE_BAR4 = 3
    lengths = bar_lengths()
    bar_len = lengths.get("BAR%d" % BAR4_INDEX) or 0
    size = min(max(offsets) + 8, bar_len)
    fd = os.open("/dev/pcie-rkep-0000:02:00.0", os.O_RDWR)
    series = {off: [] for off in offsets}
    t0 = time.time()
    try:
        fcntl.ioctl(fd, PCIE_EP_SET_MMAP_RESOURCE, struct.pack("i", MMAP_RESOURCE_BAR4))
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ)
        sys.stderr.write("READY_BAR4_MAPPED\n"); sys.stderr.flush()
        try:
            while time.time() - t0 < seconds:
                for off in offsets:
                    series[off].append(struct.unpack_from("<I", mm, off)[0])
        finally:
            mm.close()
    finally:
        os.close(fd)
    return {"seconds": seconds, "registers": poll_summary(series),
            "rate_hz": len(next(iter(series.values()))) / max(seconds, 1e-9)}


def _load_snapshot(path: str) -> dict:
    with open(path) as f:
        raw = json.load(f)
    return {int(k, 0): int(v) for k, v in raw.items() if not k.startswith("_")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parse", help="JSON file: {'0x200': 96, ...} BAR4 snapshot")
    ap.add_argument("--read", action="store_true", help="read BAR4 (device action)")
    ap.add_argument("--approval", default="",
                    help="non-empty text quoting the human approval for this read")
    ap.add_argument("--drain", action="store_true",
                    help="poll until the DMA channels are idle for --window s "
                         "(device action); refuses if busy was never seen")
    ap.add_argument("--window", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--poll", action="store_true",
                    help="tight-loop poll of the DMA level registers (device action)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--scan", action="store_true",
                    help="read a whole BAR4 span repeatedly and report which "
                         "offsets ever change (device action; needs --approval)")
    ap.add_argument("--span", type=lambda x: int(x, 0), default=0x2000)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args()

    if args.drain:
        if not args.approval.strip():
            print("refused: --drain touches the device. Pass --approval with the "
                  "text of the human approval.", file=sys.stderr)
            return 5
        print("BAR4 drain check authorised: %s" % args.approval.strip(),
              file=sys.stderr)
        res = _drain(POLL_OFFSETS, args.window, args.timeout)
        print(json.dumps(res, indent=1))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(res, f, indent=1)
        return 0

    if args.poll:
        if not args.approval.strip():
            print("refused: --poll touches the device. Pass --approval with the "
                  "text of the human approval.", file=sys.stderr)
            return 5
        print("BAR4 poll authorised: %s" % args.approval.strip(), file=sys.stderr)
        res = _poll(POLL_OFFSETS, args.seconds)
        print(json.dumps(res, indent=1))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(res, f, indent=1)
        return 0

    if args.scan:
        if not args.approval.strip():
            print("refused: --scan touches the device. Pass --approval with the "
                  "text of the human approval.", file=sys.stderr)
            return 5
        print("BAR4 scan authorised: %s" % args.approval.strip(), file=sys.stderr)
        res = _scan(args.span, args.frames, args.interval)
        print(json.dumps(res, indent=1))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(res, f, indent=1)
            print("wrote", args.json)
        return 0

    if args.read:
        if not args.approval.strip():
            print("refused: --read touches the device. Pass --approval with the "
                  "text of the human approval.", file=sys.stderr)
            return 5
        print("BAR4 read authorised: %s" % args.approval.strip(), file=sys.stderr)
        seq = []
        for _ in range(max(1, args.samples)):
            raw = _read_bar4()
            diag = raw.pop("_diagnostics", {})
            print("diagnostics:", json.dumps(diag), file=sys.stderr)
            snap = raw
            d = decode(snap)
            d["snapshot"] = {"0x%03x" % k: "0x%08x" % v for k, v in snap.items()}
            seq.append(d)
            if args.interval and args.samples > 1:
                import time
                time.sleep(args.interval)
    elif args.parse:
        snap = _load_snapshot(args.parse)
        d = decode(snap)
        d["snapshot"] = {"0x%03x" % k: "0x%08x" % v for k, v in snap.items()}
        seq = [d]
    else:
        ap.error("give --parse or --read")

    for d in seq:
        print("channels:", json.dumps(d["channels"]))
        print("dma_quiescent:", d["dma_quiescent"], "-", d.get("why"))
        if d["errors"]:
            print("errors:", d["errors"])
    if len(seq) > 1:
        st = stability(seq, args.interval)
        print("stability:", json.dumps(st))
        seq_out = {"samples": seq, "stability": st}
    else:
        seq_out = {"samples": seq}

    if args.json:
        with open(args.json, "w") as f:
            json.dump(seq_out, f, indent=1)
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
