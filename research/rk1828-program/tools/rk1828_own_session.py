#!/usr/bin/env python3
"""Two-phase self-written session for RK1828 (vendor proxy not participating).

Phase A (create): publish the BAR0 registration table, write the host mailbox request
  (BAR0+0x59000 byte0=1, byte1=0), optionally notify the EP (RAISE_IRQ_USER, ASSUMPTION),
  and wait for the device ACK byte1==1 (vendor check; 0x44e458 only reachable from it).
Phase B (only if ACK): send ONE known hello and RECORD a candidate reply. We never claim a
  "matched reply": the session/msgid association rule is not validated.

Three reported results only: NO_ACK / ACK_NO_CANDIDATE / ACK_WITH_CANDIDATE.
Exit code 0 (validated match) is intentionally unused this round.

Buffer ownership / release (whole-machine power-off model):
  * Enter the mandatory-HOLD state BEFORE the first write that could publish a DMA address
    (Ownership.arm() is the first statement of write_table()).
  * Under EVERY outcome the process keeps the fd and registered buffers alive and NEVER exits
    on its own; it ignores SIGINT/SIGTERM. Only a WHOLE-MACHINE power-off ends it. No SIGKILL.
  * Evidence (result + candidate raw bytes) is written and fsync'd (FILE **and** DIRECTORY)
    BEFORE the hold. Only then is "EVIDENCE SAVED" printed. If saving fails we keep holding,
    print the full JSON to stdout (pre-agreed external capture), and do NOT claim saved.
  * We never rewrite the BAR0 table on release (old mapping after card reset is unproven),
    and we never start the vendor oracle ourselves.
"""
import argparse, ctypes, fcntl, json, mmap, os, signal, struct, sys, tempfile, time

DEV = "/dev/pcie-rkep-0000:02:00.0"
def ioc(d, t, n, s): return (d << 30) | (s << 16) | (ord(t) << 8) | n
REQ_VID = ioc(2, 'P', 0x10, 4)
ALLOC   = ioc(3, 'P', 0x30, 16)
SETCONT = ioc(1, 'P', 0x32, 16)
XFER    = ioc(1, 'P', 0x20, 32)
POLL    = ioc(1, 'P', 0x13, 16)
MSI     = ioc(1, 'P', 0x15, 4)
SETRES  = ioc(1, 'P', 0x06, 4)
RAISE   = ioc(1, 'P', 0x12, 4)
OBJSYNC = ioc(1, 'P', 0x14, 4)

CORE0 = 0x5a000
MAIL  = 0x59000
SEND_BASE = CORE0 + 0x28
RECV_BASE = CORE0 + 0x1e8
EP_SEND = [0x5409daac0, 0x540a1ab40, 0x540a5ab80, 0x540a9abc0,
           0x540adac40, 0x540b1ac80, 0x540b5ad00]
EP_RECV = [0x540b9ad40, 0x540bdad80, 0x540c1ae00, 0x540c5ae40,
           0x540c9ae80, 0x540cdaf00, 0x540d1af40]
VER = b"librknn3_api version: 1.2.0 (d9457bb6 build@2026-10-29T06:28:46)\x00"


class Ownership:
    """armed flips to True BEFORE any write that can publish a DMA address."""
    def __init__(self):
        self.armed = False

    def arm(self):
        self.armed = True


def write_table(bar0, own, header, send_entries, recv_entries):
    """Publish the registration table. arm() is the FIRST statement, so a mid-write
    exception still leaves armed=True -> the caller must HOLD, never free."""
    own.arm()
    bar0[CORE0:CORE0 + len(header)] = header
    for i, e in enumerate(send_entries):
        o = SEND_BASE + i * 0x40
        bar0[o:o + 0x40] = e
    for i, e in enumerate(recv_entries):
        o = RECV_BASE + i * 0x40
        bar0[o:o + 0x40] = e


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_evidence(rec, save_dir):
    """Return (ok, path, err). ok=True only after FILE fsync AND DIRECTORY fsync succeed."""
    path = None
    try:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, time.strftime("own-session-%Y%m%d-%H%M%S.json"))
        with open(path, "w") as f:
            json.dump(rec, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        fsync_dir(save_dir)          # persist the directory entry too
        return True, path, None
    except Exception as e:
        return False, path, str(e)


def hello_payload():
    b = bytearray(0x100)
    struct.pack_into('<IIQ', b, 0, 0x05019d62, 0x01352891, 0xffffffffffffffff)
    struct.pack_into('<I', b, 0x24, 1)
    struct.pack_into('<IIII', b, 0x30, 0x01352891, 0, 0x100, 0)
    b[0x80:0x90] = bytes.fromhex('a2ee7986fc0801d14ecb8ad42c2ed9fa')
    b[0x90:0x90 + len(VER)] = VER
    return bytes(b)


def build_frame(sess, msgid, lb, body):
    h = struct.pack('<4sIII', b'SEND', sess, 0x000caffe, lb)
    h += struct.pack('<II', 0, 0xbbb1baac)
    h += struct.pack('<II', msgid, 0)
    h += struct.pack('<II', 0, lb)
    h += b'\x00' * (64 - len(h))
    body = body[:lb] + b'\x00' * max(0, lb - len(body))
    return h + b'\x00' * (256 - 64) + body


def va_of(m):
    return ctypes.addressof(ctypes.c_char.from_buffer(m))


def alloc(fd, size):
    p = ctypes.create_string_buffer(struct.pack('<QI4x', 0, size), 16)
    fcntl.ioctl(fd, ALLOC, p, True)
    da = struct.unpack('<Q', p.raw[:8])[0]
    s = ctypes.create_string_buffer(struct.pack('<QI4x', da, size), 16)
    fcntl.ioctl(fd, SETCONT, s, True)
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return da, m


def xfer(fd, wr, bus, loc, size, vid=0):
    r = struct.pack('<HBBIQQI4x', vid, 1, wr, 0, bus, loc, size)
    fcntl.ioctl(fd, XFER, ctypes.create_string_buffer(r, 32), True)


def poll(fd, v, ms):
    c = ctypes.create_string_buffer(struct.pack('<IIII', ms, 0, v, 0), 16)
    try:
        fcntl.ioctl(fd, POLL, c, True)
        return struct.unpack('<IIII', c.raw[:16])[3]
    except OSError:
        return None


def arm_signal_protection():
    """Ignore SIGINT/SIGTERM/SIGPIPE. MUST be installed BEFORE the first DMA-address publish:
    a termination or a broken log pipe in the publish->HOLD window must not free buffers."""
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGPIPE", None)):
        if sig is None:
            continue
        try:
            signal.signal(sig, signal.SIG_IGN)
        except Exception:
            pass


def safe_print(*a, **k):
    """Print that can never terminate the process (e.g. a closed log pipe)."""
    try:
        print(*a, **k)
    except Exception:
        pass


def hold_until_poweroff(nbuf, saved_ok, saved_path, max_iters=None):
    arm_signal_protection()
    safe_print("HOLD: fd + %d send/%d recv buffers kept registered." % (nbuf, nbuf))
    safe_print("      Do NOT SIGKILL. End ONLY by powering off the WHOLE machine (host+card).")
    if saved_ok:
        safe_print("      EVIDENCE SAVED (file+dir fsync'd): %s" % saved_path)
        safe_print("      Safe to power off now; after power-on run the vendor oracle in a NEW process.")
    else:
        safe_print("      !! EVIDENCE NOT PERSISTED !! Capture the JSON printed above to a")
        safe_print("      persistent location (pre-agreed external method) BEFORE powering off.")
    safe_print("      (No BAR0 table is rewritten on release; old mappings are not reused.)")
    i = 0
    while True:
        time.sleep(3600 if max_iters is None else 0.01)
        if max_iters is not None:
            i += 1
            if i >= max_iters:
                return


def self_test():
    ok = True
    # (1) mid-table exception must leave armed=True (HOLD before first publish)
    class FakeBar0:
        def __init__(self, fail_at):
            self.n, self.fail_at = 0, fail_at
        def __setitem__(self, sl, v):
            self.n += 1
            if self.n == self.fail_at:
                raise RuntimeError("simulated mid-table write failure")
    own = Ownership()
    try:
        write_table(FakeBar0(fail_at=3), own, b'\x00' * 0x28,
                    [b'\x01' * 0x40] * 7, [b'\x02' * 0x40] * 7)
    except RuntimeError:
        pass
    if own.armed:
        safe_print("SELFTEST #1 armed-before-publish: PASS (exception left armed=True -> would HOLD)")
    else:
        safe_print("SELFTEST #1 armed-before-publish: FAIL"); ok = False
    # (2) save failure must not report saved
    good, path, err = save_evidence({"x": 1}, "/proc/definitely-not-writable-xyz")
    if good is False:
        safe_print("SELFTEST #2 save-fail: PASS (ok=False, err=%s; would HOLD + print JSON)" % err)
    else:
        safe_print("SELFTEST #2 save-fail: FAIL"); ok = False
    # (3) save success requires file+dir fsync
    d = tempfile.mkdtemp(prefix="rk1828-save-")
    good, path, err = save_evidence({"x": 1}, d)
    if good is True and path and os.path.exists(path):
        safe_print("SELFTEST #3 save-ok(file+dir fsync): PASS (%s)" % path)
    else:
        safe_print("SELFTEST #3 save-ok: FAIL", err); ok = False
    # (4) SIGTERM AFTER publish must be ignored (must reach the bounded HOLD)
    arm_signal_protection()                      # mirror production: BEFORE write_table
    own4 = Ownership()
    write_table(FakeBar0(fail_at=-1), own4, b'\x00' * 0x28,
                [b'\x01' * 0x40] * 7, [b'\x02' * 0x40] * 7)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
    except Exception:
        pass
    time.sleep(0.02)
    hold_until_poweroff(1, True, "sim", max_iters=1)   # returns only if we survived
    safe_print("SELFTEST #4 sigterm-after-publish: PASS (SIGTERM ignored; would HOLD)")
    # (5) broken log pipe BEFORE HOLD must not skip HOLD
    class BrokenOut:
        def write(self, *a, **k):
            raise BrokenPipeError("simulated broken pipe")
        def flush(self):
            raise BrokenPipeError("simulated broken pipe")
    old = sys.stdout
    sys.stdout = BrokenOut()
    try:
        safe_print("this write raises BrokenPipe internally")
        okS, pS, eS = save_evidence({"x": 1}, tempfile.mkdtemp(prefix="rk1828-save-"))
        safe_print("EVIDENCE SAVED %s" % pS)
        hold_until_poweroff(1, okS, pS, max_iters=1)
    finally:
        sys.stdout = old
    safe_print("SELFTEST #5 broken-stdout: PASS (reached bounded HOLD despite BrokenPipe)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffs", type=int, default=7)
    ap.add_argument("--size", type=lambda x: int(x, 0), default=0x40000)
    ap.add_argument("--poll", type=float, default=1.5,
                    help="Phase B candidate-reply poll window (seconds); only reached after ACK")
    ap.add_argument("--ack-timeout", type=float, default=1.5,
                    help="Phase A wait for device ACK byte1==1 (seconds). Vendor loop B is effectively "
                         "infinite; use a large bounded value to test ONLY the wait window.")
    ap.add_argument("--notify", choices=["none", "raise1", "raise2"], default="raise2",
                    help="create-doorbell ASSUMPTION (async thread 0x44b53b); default raise2 is a "
                         "hypothesis. No new variants.")
    ap.add_argument("--save-dir", default="/var/tmp/rk1828-own-session",
                    help="persistent location (readable after reboot); file+dir are fsync'd BEFORE HOLD")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="offline: verify the two failure paths, no device")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.dry_run:
        safe_print("two-phase: PhaseA mailbox.59000 byte1==1 ACK gate; PhaseB hello -> CANDIDATE reply "
              "(never matched); hold until whole-machine power-off; evidence fsync'd before hold")
        return 0
    if os.geteuid() != 0:
        sys.exit("needs root")

    fd = None
    bar0 = None
    own = Ownership()
    rec = {"tool": "rk1828_own_session", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "notify": args.notify, "ack_timeout": args.ack_timeout,
           "mailbox_states": [], "result": "SETUP_INCOMPLETE", "armed": False}
    try:
        fd = os.open(DEV, os.O_RDWR)
        fcntl.ioctl(fd, OBJSYNC, ctypes.create_string_buffer(struct.pack('<i', 0), 4), True)
        vb = ctypes.create_string_buffer(4)
        fcntl.ioctl(fd, REQ_VID, vb, True)
        vid = struct.unpack('<i', vb.raw[:4])[0]
        rec["vid"] = vid
        safe_print("virtual id = %d" % vid)
        sends = [alloc(fd, args.size) for _ in range(args.buffs)]
        recvs = [alloc(fd, args.size) for _ in range(args.buffs)]
        ri = ctypes.create_string_buffer(struct.pack('<i', 1), 4)
        fcntl.ioctl(fd, SETRES, ri, True)          # BAR0
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        header = struct.pack('<IIIIIIIIQ', 1, 1, args.buffs, args.buffs,
                             args.size, 0, args.size, 0, 0)
        send_entries = [struct.pack('<QQQQIIIIQQ', rc, 0, EP_SEND[i % 7], EP_SEND[i % 7],
                                    0, 0, 0, 0, 0, va_of(m)) for i, (rc, m) in enumerate(sends)]
        recv_entries = [struct.pack('<QQQQIIIIQQ', rc, 0, EP_RECV[i % 7], EP_RECV[i % 7],
                                    0, 0, 0, 0, 0, va_of(m)) for i, (rc, m) in enumerate(recvs)]
        # Signal protection BEFORE the first possible DMA-address publish.
        arm_signal_protection()
        # write_table arms BEFORE the first possible DMA-address write.
        write_table(bar0, own, header, send_entries, recv_entries)
        rec["armed"] = own.armed
        bar0[0x58300:0x58310] = bytes.fromhex('01030300000303000080060000000700')
        safe_print("table written; send0 rc=0x%x recv0 rc=0x%x" % (sends[0][0], recvs[0][0]))

        # ---- Phase A: mailbox request + ACK byte1==1 ----
        bar0[MAIL + 1] = 0
        bar0[MAIL] = 1
        safe_print("mailbox request: byte0=%d byte1=%d" % (bar0[MAIL], bar0[MAIL + 1]))
        nraise = {"none": 0, "raise1": 1, "raise2": 2}[args.notify]
        for _ in range(nraise):
            fcntl.ioctl(fd, RAISE, ctypes.create_string_buffer(struct.pack('<i', 0), 4), True)
        ack = False
        last = None
        t_end = time.time() + max(0.1, args.ack_timeout)
        while time.time() < t_end:
            cur = (bar0[MAIL], bar0[MAIL + 1])
            if cur != last:
                safe_print("mailbox state (byte0,byte1):", cur)
                rec["mailbox_states"].append(list(cur))
                last = cur
            if cur[1] == 1:
                ack = True
                break
        safe_print("CREATE ACK (byte1==1) observed: %s  (notify=%s)" % (ack, args.notify))
        rec["ack"] = ack
        safe_print("core hdr after create:", bar0[CORE0:CORE0 + 0x10].hex())
        if not ack:
            rec["result"] = "NO_ACK"
            safe_print("RESULT: NO_ACK  (hello NOT sent; firmware NOT claimed to reject)")
        else:
            # ---- Phase B: known hello -> record CANDIDATE reply only ----
            rda0, rm0 = recvs[0]
            rda1, rm1 = recvs[1]

            def recv_entry(i):
                base = RECV_BASE + i * 0x40
                return (struct.unpack('<Q', bar0[base + 0x08:base + 0x10])[0],
                        struct.unpack('<I', bar0[base + 0x28:base + 0x2c])[0])
            pre0, pre1 = recv_entry(0), recv_entry(1)
            rec["recv_pre"] = [list(pre0), list(pre1)]
            rm0[:0x1000] = b'\x00' * 0x1000
            xfer(fd, 0, EP_SEND[0], rda0, 0x1000, vid=vid)
            sess = struct.unpack('<I', rm0[4:8])[0]
            msg = struct.unpack('<I', rm0[0x18:0x1c])[0] + 1
            rec["request"] = {"session": sess, "msg": msg}
            safe_print("request: session=0x%x msg=0x%x" % (sess, msg))

            sda, sm = sends[0]
            fr = build_frame(sess, msg, 0x100, hello_payload())
            sm[:len(fr)] = fr
            total = 256 + 0x100
            struct.pack_into('<Q', bar0, SEND_BASE + 0x08, total)
            struct.pack_into('<I', bar0, SEND_BASE + 0x20, total)
            struct.pack_into('<I', bar0, SEND_BASE + 0x28, 0)
            rm0[:0x2000] = b'\x00' * 0x2000
            rm1[:0x2000] = b'\x00' * 0x2000
            fcntl.ioctl(fd, MSI, ctypes.create_string_buffer(struct.pack('<i', 1), 4), True)
            for v in range(4):
                poll(fd, v, 60)
            xfer(fd, 1, EP_SEND[0], sda, total, vid=vid)
            safe_print("hello DMA done (used_len=%d, flag=0) session=0x%x msg=0x%x" % (total, sess, msg))

            def has_send_record(buf):
                return buf[:4] == b'SEND' or struct.pack('<I', 0x01352891) in buf[:0x400]

            candidate = False
            cand_i = None
            cand_buf = None
            deadline = time.time() + args.poll
            while time.time() < deadline:
                e0, e1 = recv_entry(0), recv_entry(1)
                b0, b1 = bytes(rm0[:0x400]), bytes(rm1[:0x400])
                if e0 != pre0:
                    safe_print("recv[0] entry:", pre0, "->", e0, "has_reply=", has_send_record(b0))
                if e1 != pre1:
                    safe_print("recv[1] entry:", pre1, "->", e1, "has_reply=", has_send_record(b1))
                if e0 != pre0 and has_send_record(b0):
                    candidate, cand_i, cand_buf = True, 0, b0
                    break
                if e1 != pre1 and has_send_record(b1):
                    candidate, cand_i, cand_buf = True, 1, b1
                    break
                time.sleep(0.01)
            st = {v: poll(fd, v, 50) for v in range(4)}
            safe_print("IRQ poll:", st)
            rec["recv_post"] = [list(recv_entry(0)), list(recv_entry(1))]
            rec["irq_poll"] = st
            rec["candidate"] = bool(candidate)
            if candidate:
                rs = struct.unpack('<I', cand_buf[4:8])[0]
                rm = struct.unpack('<I', cand_buf[0x18:0x1c])[0]
                rec["candidate_from"] = cand_i
                rec["candidate_header"] = {"session": rs, "msg": rm}
                rec["candidate_raw_hex"] = cand_buf.hex()
                rec["result"] = "ACK_WITH_CANDIDATE"
                safe_print("CANDIDATE reply from recv[%d]: session=0x%x msg=0x%x (request 0x%x/0x%x)"
                      % (cand_i, rs, rm, sess, msg))
                safe_print("reply bytes[0:64]:", cand_buf[:64].hex())
                safe_print("RESULT: ACK_WITH_CANDIDATE (NOT matched; no Gate 2)")
            else:
                rec["result"] = "ACK_NO_CANDIDATE"
                safe_print("recv0 nonzero=%d head=%s" % (sum(1 for x in rm0[:0x400] if x),
                                                    bytes(rm0[:64]).hex()))
                safe_print("RESULT: ACK_NO_CANDIDATE")
        return 0
    finally:
        if own.armed:
            ok, path, err = False, None, "save not attempted"
            try:
                ok, path, err = save_evidence(rec, args.save_dir)
            except Exception as e:
                err = "save raised: %s" % e
            try:
                if ok:
                    rec["saved_to"] = path
            except Exception:
                pass
            if ok:
                safe_print("EVIDENCE SAVED (file+dir fsync'd): %s" % path)
            else:
                safe_print("!! EVIDENCE SAVE FAILED: %s" % err)
                try:
                    safe_print("!! Full JSON (capture via pre-agreed external method BEFORE power-off):")
                    safe_print(json.dumps(rec, indent=2))
                except Exception:
                    pass
            try:
                hold_until_poweroff(args.buffs, ok, path)
            except Exception:
                # absolute last resort: hold without relying on prints/signals
                arm_signal_protection()
                while True:
                    time.sleep(3600)
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    sys.exit(main())
