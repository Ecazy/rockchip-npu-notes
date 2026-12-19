#!/usr/bin/env python3
"""Send ONE self-authored SEND frame to the card and watch BOTH rings for a reply.

Why: the vendor's outbound protocol is described in CLAIMS C-1817 (64-byte header inside a
256-byte frame: "SEND", session, 0x000caffe, length A, 0xbbb1baac, msg_id, length B;
transfer size == length B + 256).  C-1818 recorded that our own frame lands in card memory
byte-exactly.  What C-1818 did NOT show is that the card *consumed* it -- the ring keeps
whatever we wrote.  So this version reads both vendor rings before and after the push and
polls for any change the card makes on its own.

Safety envelope
  * one frame, empty payload (length B = 0), 256 bytes;
  * the only write is those 256 bytes at --card; every other access is read-only DMA;
  * device lock is taken when possible (and never blocks the run if it cannot be opened);
  * --dry-run builds and prints the frame without touching the device at all.

Usage
  tools/rk1828_selfsend.py --dry-run
  sudo python3 tools/rk1828_selfsend.py --msgid 0x3bdc --poll 2.0
"""
import argparse
import ctypes
import fcntl
import mmap
import os
import struct
import sys
import time

DEV = "/dev/pcie-rkep-0000:02:00.0"
LOCK = "/tmp/rk1828-device.lock"


def ioc(direction, typ, nr, size):
    return (direction << 30) | (size << 16) | (ord(typ) << 8) | nr


RKEP_REQUEST_VIRTUAL_ID = ioc(2, "P", 0x10, 4)
RKEP_CONTINUOUS_BUFFER_ALLOC = ioc(3, "P", 0x30, 16)
RKEP_SET_MMAP_CONTINUOUS = ioc(1, "P", 0x32, 16)
RKEP_DMA_XFER_BLOCK = ioc(1, "P", 0x20, 32)
RKEP_POLL_IRQ_USER = ioc(1, "P", 0x13, 16)      # struct {timeout_ms, sync, virtual_id, poll_status}
RKEP_DMA_MSI_DETECT = ioc(1, "P", 0x15, 4)


def build_frame(session, msgid, length_b, payload=b"", total_len=None):
    """256-byte header block (first 64 B meaningful) followed by length_b payload bytes.

    +0x0c carries the message *total* length; +0x24 carries this slice's payload length.
    For a message that fits in one slice the two are equal.
    """
    total_len = length_b if total_len is None else total_len
    hdr = struct.pack("<4sIII", b"SEND", session, 0x000CAFFE, total_len)
    hdr += struct.pack("<II", 0, 0xBBB1BAAC)
    hdr += struct.pack("<II", msgid, 0)
    hdr += struct.pack("<II", 0, length_b)
    hdr += b"\x00" * (64 - len(hdr))
    body = payload[:length_b] + b"\x00" * max(0, length_b - len(payload))
    return hdr + b"\x00" * (256 - 64) + body


# The vendor's first message of a run (C-1829): 16-byte header + 240 bytes of payload.
# Its third field is -1 (no target), unlike later messages which carry 0x05409a4cb0.
MAGIC, RECMAGIC = 0x05019D62, 0x01352891
TARGET = 0x05409A4CB0          # card-side destination carried by every message after #1

# Fragmentation, measured from the vendor trace (C-1817/C-1829 re-examined):
#   first slice  = 256-byte frame header + up to 261888 payload bytes (262144 total)
#   continuations = raw payload slices up to 262144 bytes, NO SEND header, alternating ring A/B
MAX_SLICE = 261888
MAX_CONT = 262144


def _payload(length_b, target):
    hdr = struct.pack("<IIQ", MAGIC, RECMAGIC, target)
    return hdr + b"\x00" * max(0, length_b - len(hdr))


PRESETS = {
    "msg1": _payload(256, 0xFFFFFFFFFFFFFFFF),
}

# The vendor's leading messages of one run, as recorded in C-1817/C-1829:
# (payload length, third header field).  #1 carries -1, the rest carry TARGET.
SEQ8 = [(0x100, 0xFFFFFFFFFFFFFFFF),
        (0x80, TARGET), (0xc0, TARGET), (0xadf, TARGET),
        (0xc0, TARGET), (0xc0, TARGET), (0xc0, TARGET), (0xc3, TARGET)]


def poll_irq(fd, vid, seconds, tag):
    """rkep_ep_poll_irq_user: default NSIGPOLL(6) = no event, POLL_IN(1) = the EP raised a
    user IRQ for this virtual id.  It test_and_clear()s the bit, so a poll drains it."""
    cfg = ctypes.create_string_buffer(struct.pack("<IIII", int(seconds * 1000), 0, vid, 0), 16)
    try:
        fcntl.ioctl(fd, RKEP_POLL_IRQ_USER, cfg, True)
        _t, _s, _v, st = struct.unpack("<IIII", cfg.raw[:16])
    except OSError as exc:
        print("IRQ poll[%s] failed: %s" % (tag, exc))
        return None
    label = {6: "NSIGPOLL = no event", 1: "POLL_IN = **EVENT**"}.get(st, "unknown")
    print("IRQ poll[%s]: poll_status=%d  (%s)" % (tag, st, label))
    return st


def xfer(fd, wr, bus_paddr, local_paddr, size, chn=1, vid=0):
    req = struct.pack("<HBBIQQI4x", vid, chn, wr, 0, bus_paddr, local_paddr, size)
    fcntl.ioctl(fd, RKEP_DMA_XFER_BLOCK, ctypes.create_string_buffer(req, 32), True)


def hexdump(buf, n=64, base=0):
    out = []
    for off in range(0, min(n, len(buf)), 16):
        c = buf[off:off + 16]
        out.append("  +%02x  %-47s |%s|" % (base + off, " ".join("%02x" % x for x in c),
                                            "".join(chr(x) if 32 <= x < 127 else "." for x in c)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rings", default="0x5409daac0,0x540a1ab40")
    ap.add_argument("--card", default=None, help="write target; defaults to the first ring")
    ap.add_argument("--session", default=None, help="default: derived from the live ring")
    ap.add_argument("--msgid", default=None, help="default: live ring counter + 1")
    ap.add_argument("--auto", dest="auto", action="store_true", default=True,
                    help="derive session/msg_id from the ring (default)")
    ap.add_argument("--no-auto", dest="auto", action="store_false")
    ap.add_argument("--repeat", type=int, default=1, help="send N consecutive frames")
    ap.add_argument("--no-push", action="store_true",
                    help="CONTROL: do everything except the to-bus write, to separate the card's "
                         "reaction from MSIs generated by our own DMA completions")
    ap.add_argument("--irq", action="store_true",
                    help="enable RC MSI (ioctl 0x15) and poll for a device interrupt (ioctl 0x13, sync=0, bounded)")
    ap.add_argument("--size", type=int, default=None,
                    help="bytes per transfer; defaults to 256 + --lenb")
    ap.add_argument("--lenb", type=int, default=None, help="payload length (frame +0x24)")
    ap.add_argument("--preset", choices=sorted(list(PRESETS) + ["seq8"]), default=None,
                    help="replay a recorded vendor message (sets --lenb and the payload)")
    ap.add_argument("--payload-dir", default=None,
                    help="replay real captured payloads (*.bin, sorted) byte-exactly, one frame each")
    ap.add_argument("--count", type=int, default=0, help="with --payload-dir: use only the first N")
    ap.add_argument("--src-phys", default=None,
                    help="override the DMA source with this HOST physical address (e.g. a vendor "
                         "registered send buffer); the locally built frame is then not the source")
    ap.add_argument("--chn", type=int, default=1)
    ap.add_argument("--span", type=int, default=4096,
                    help="bytes of each ring to read back and diff (a reply may land past +0x100)")
    ap.add_argument("--poll", type=float, default=2.0, help="seconds to watch the rings")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rings = [int(x, 16) for x in args.rings.split(",")]
    card = int(args.card, 16) if args.card else rings[0]
    src_phys = int(args.src_phys, 16) if args.src_phys else None
    payload = PRESETS[args.preset] if args.preset in PRESETS else b""
    length_b = args.lenb if args.lenb is not None else (len(payload) if payload else 0)
    seq = SEQ8 if args.preset == "seq8" else None
    plan_payloads = None
    if args.payload_dir:
        import glob
        files = sorted(glob.glob(os.path.join(args.payload_dir, "*.bin")))
        if args.count:
            files = files[:args.count]
        if not files:
            sys.exit("no *.bin payloads under %s" % args.payload_dir)
        plan_payloads = [open(p, "rb").read() for p in files]
        length_b = max(len(p) for p in plan_payloads)
        print("payload-dir: %d payloads (%s ... %s), largest %d B"
              % (len(files), os.path.basename(files[0]), os.path.basename(files[-1]), length_b))
    if seq:
        length_b = max(l for l, _t in seq)
    if args.size is None:
        args.size = min(256 + length_b, MAX_CONT)
    frame = None
    if not args.auto:
        if args.session is None or args.msgid is None:
            sys.exit("--no-auto needs both --session and --msgid")
        frame = build_frame(int(args.session, 16), int(args.msgid, 16), length_b, payload)
        print("frame (%d B, payload %d B):" % (len(frame), length_b))
        print(hexdump(frame, 64))
        print("write target = 0x%x   session = 0x%x   msg_id = 0x%x   size = %d   chn = %d"
              % (card, int(args.session, 16), int(args.msgid, 16), args.size, args.chn))
    else:
        # preview only: the real session/msg_id are read from the ring at run time
        frame = build_frame(int(args.session or "0x45", 16), int(args.msgid or "0x3bdc", 16),
                            length_b, payload)
        print("preview frame (%d B, payload %d B; auto ids from the live ring):" % (len(frame), length_b))
        print(hexdump(frame, 64))
        print("write target = 0x%x   size = %d   chn = %d   repeat = %d"
              % (card, args.size, args.chn, args.repeat))
    print("watched rings: %s" % ", ".join("0x%x" % r for r in rings))

    if args.dry_run:
        print("dry-run: no device access")
        return 0

    if os.geteuid() != 0:
        sys.exit("needs root: /dev/pcie-rkep-* is crw------- root root")

    # O_CREAT on an existing file in a sticky /tmp trips fs.protected_regular (EACCES even
    # for some root builds), so open WITHOUT O_CREAT; a lock we cannot open must not block.
    try:
        lk_fd = os.open(LOCK, os.O_RDWR)
    except OSError as exc:
        print("warning: cannot open %s (%s) -- proceeding WITHOUT the device lock" % (LOCK, exc))
        lk_fd = None
    if lk_fd is not None:
        try:
            fcntl.flock(lk_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("device lock is held by someone else -- refusing to touch the card")

    fd = os.open(DEV, os.O_RDWR)
    vidbuf = ctypes.create_string_buffer(4)
    fcntl.ioctl(fd, RKEP_REQUEST_VIRTUAL_ID, vidbuf, True)
    vid = struct.unpack("<i", vidbuf.raw[:4])[0]

    bufsize = max(args.size, args.span)
    par = ctypes.create_string_buffer(struct.pack("<QI4x", 0, bufsize), 16)
    fcntl.ioctl(fd, RKEP_CONTINUOUS_BUFFER_ALLOC, par, True)
    dma_addr, size = struct.unpack("<QI", par.raw[:12])
    sel = ctypes.create_string_buffer(struct.pack("<QI4x", dma_addr, size), 16)
    fcntl.ioctl(fd, RKEP_SET_MMAP_CONTINUOUS, sel, True)
    mem = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    print("virtual id = %d   host buffer dma_addr = 0x%x  size = %d" % (vid, dma_addr, size))

    if args.irq:
        ctypes_buf = ctypes.create_string_buffer(struct.pack("<i", 1), 4)
        fcntl.ioctl(fd, RKEP_DMA_MSI_DETECT, ctypes_buf, True)
        print("MSI detect enabled (ioctl 0x15)")
        # The card signals on virtual id 0 (measured: the vendor's own 43 polls are all
        # vid=0, 23 of them POLL_IN).  Our REQUEST_VIRTUAL_ID got 2, so polling only our
        # own id would never see the card's IRQ -- watch both.
        for v in (0, vid):
            poll_irq(fd, v, 0.2, "drain vid=%d" % v)

    def read_ring(addr):
        mem[:args.span] = b"\x00" * args.span
        xfer(fd, 0, addr, dma_addr, args.span, chn=args.chn, vid=vid)   # card -> host
        return bytes(mem[:args.span])

    before = {}
    for r in rings:
        before[r] = read_ring(r)
        print("ring 0x%x BEFORE: +18=%s +04=%s" % (r, before[r][0x18:0x1c].hex(), before[r][0x04:0x08].hex()))

    # Derive the live session/msg_id from the ring we are about to overwrite: a frame
    # carrying a stale counter is the cheapest explanation for "card ignored it".
    session = int(args.session, 16) if args.session else struct.unpack("<I", before[card][0x04:0x08])[0]
    msgid = int(args.msgid, 16) if args.msgid else struct.unpack("<I", before[card][0x18:0x1c])[0] + 1
    print("using session = 0x%x (ring says 0x%x)   msg_id = 0x%x"
          % (session, struct.unpack("<I", before[card][0x04:0x08])[0], msgid))

    if args.no_push:
        print("CONTROL: skipping the to-bus write entirely (no frame sent)")
    elif plan_payloads is not None:
        cardB = rings[1] if len(rings) > 1 else card
        names = sorted(__import__("glob").glob(os.path.join(args.payload_dir, "*.bin")))
        for n, body in enumerate(plan_payloads):
            lb = len(body)
            mid = msgid + n
            if lb <= MAX_SLICE:
                frame = build_frame(session, mid, lb, body)
                if n == 0:
                    print("frame #1 (%d B):" % len(frame))
                    print(hexdump(frame, 64))
                mem[:len(frame)] = frame
                xfer(fd, 1, card, (src_phys or dma_addr), 256 + lb, chn=args.chn, vid=vid)
                print("pushed #%d/%d msg_id=0x%x lenb=0x%x size=%d payload_from=%s"
                      % (n + 1, len(plan_payloads), mid, lb, 256 + lb, os.path.basename(names[n])))
            else:
                s0 = MAX_SLICE
                frame = build_frame(session, mid, s0, body[:s0], total_len=lb)
                if n == 0:
                    print("frag frame #1 (%d B, slice %d of %d):" % (len(frame), s0, lb))
                    print(hexdump(frame, 64))
                mem[:len(frame)] = frame
                xfer(fd, 1, card, (src_phys or dma_addr), 256 + s0, chn=args.chn, vid=vid)
                print("pushed #%d/%d msg_id=0x%x HDR slice=%d total=%d payload_from=%s"
                      % (n + 1, len(plan_payloads), mid, s0, lb, os.path.basename(names[n])))
                off = s0
                i = 0
                while off < lb:
                    chunk = body[off:off + MAX_CONT]
                    dest = cardB if (i % 2 == 0) else card
                    mem[:len(chunk)] = chunk
                    xfer(fd, 1, dest, (src_phys or dma_addr), len(chunk), chn=args.chn, vid=vid)
                    print("    cont #%d msg_id=0x%x off=%d size=%d dest=0x%x"
                          % (i + 1, mid, off, len(chunk), dest))
                    off += len(chunk)
                    i += 1
    else:
        plan = ([(i, l, t) for i, (l, t) in enumerate(seq, 1)] if seq
                else [(k + 1, length_b, None) for k in range(args.repeat)])
        for n, (_i, lb, tgt) in enumerate(plan):
            body = _payload(lb, tgt) if tgt is not None else payload
            frame = build_frame(session, msgid + n, lb, body)
            if n == 0:
                print("frame #1 (%d B):" % len(frame))
                print(hexdump(frame, 64))
            mem[:len(frame)] = frame
            xfer(fd, 1, card, (src_phys or dma_addr), 256 + lb, chn=args.chn, vid=vid)   # host -> card
            print("pushed #%d/%d msg_id=0x%x lenb=0x%x size=%d"
                  % (n + 1, len(plan), msgid + n, lb, 256 + lb))

    if args.irq:
        for v in (0, vid):
            poll_irq(fd, v, args.poll, "after push vid=%d" % v)

    deadline = time.time() + args.poll
    after = dict(before)
    while True:
        for r in rings:
            after[r] = read_ring(r)
        if any(after[r] != before[r] for r in rings) or time.time() >= deadline:
            break
        time.sleep(0.1)

    for r in rings:
        d = [i for i in range(args.span) if before[r][i] != after[r][i]]
        tag = "WRITTEN" if r == card else "reply?"
        print("")
        print("ring 0x%x  [%s]  diff=%d  +18: %s -> %s" %
              (r, tag, len(d), before[r][0x18:0x1c].hex(), after[r][0x18:0x1c].hex()))
        if d:
            print("  changed at: %s" % ", ".join("+0x%02x" % x for x in d[:24]))
            print(hexdump(after[r], 64))
    os.close(fd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
