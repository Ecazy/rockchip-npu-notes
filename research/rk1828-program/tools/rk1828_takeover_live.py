#!/usr/bin/env python3
"""STATUS: PAUSED (2026-12-14). NOT validated on device; do not run as a working tool.

No-reset "take over the device-level created session" (no active client) v3.

Review fixes (17:35):
  * session number: default simulates a NEW client -> sess = last_sess + 1 (C-1831); --session-mode last for the old-session arm.
  * pre-snapshot and ALWAYS post-read BOTH EP_RECV[0] and EP_RECV[1] (frombus), whether or not the recv entry advanced.
  * three outcomes: recv-entry advance / only ep_recv changed / neither; gdb host read only after the window.
  * DMA first, then used_len, then flag LAST (doorbell last).
  * do NOT roll back the flag if ANY consumption sign is seen (recv advance OR ep_recv change).
  * try/finally; must run under tools/rk1828_device_lock.py; pre/post oracle; proxy idle check.

Candidate = fresh ep_recv change, OR (recv-entry advance AND a host reply associated by session/msgid).
Candidate is NOT "matched"; never enters Gate 2.
Exit: 0 candidate, 3 none, 4 no live session, 5 setup, 6 not under lock, 7 health.
"""
import argparse, ctypes, fcntl, json, mmap, os, re, struct, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_own_session as m

SEND0 = m.SEND_BASE
RECV0 = m.RECV_BASE
EP_SEND0 = 0x5409daac0
EP_RECV = list(m.EP_RECV)          # [0x540b9ad40, 0x540bdad80, ...]
ORACLE = "0x15ad8318e64ce586"
LOCK = "/tmp/rk1828-device.lock"
DEFAULT_MODEL = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
DEFAULT_WEIGHT = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
DEFAULT_INPUT = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program/results/2026-11-20-hw/input-fixed-20261120.npy"


def lock_holder_pid():
    try:
        txt = open(LOCK, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    mt = re.search(r"pid=(\d+)", txt)
    return int(mt.group(1)) if mt else None


def under_device_lock():
    return lock_holder_pid() is not None and lock_holder_pid() == os.getppid()


def oracle(model, weight, inp):
    r = subprocess.run(["/usr/bin/rknn3_model_test", model, weight, "0x1", inp, "",
                        "0", "1", "0", "path", "none", "1"],
                       capture_output=True, text=True, timeout=300)
    cs = None
    for ln in (r.stdout + r.stderr).splitlines():
        if "baseline checksum:" in ln:
            cs = ln.split("baseline checksum:")[1].strip().split()[0]
            break
    return cs, r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--session-mode", choices=["next", "last"], default="next",
                    help="next = last_sess+1 (simulate a new client, C-1831); last = reuse last session (old-session arm)")
    ap.add_argument("--proxy-pid", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--weight", default=DEFAULT_WEIGHT)
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--save", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print("takeover v3: session=last+1 default; DMA-first/flag-last; always read EP_RECV[0,1]; "
              "3 outcomes; gdb only after window; no rollback on any consumption sign")
        return 0
    if os.geteuid() != 0:
        sys.exit("needs root (run under tools/rk1828_device_lock.py)")
    if not under_device_lock():
        print("REFUSE: must be launched via tools/rk1828_device_lock.py (lock holder is not our parent)")
        return 6

    cs, rc = oracle(args.model, args.weight, args.input)
    print("pre-oracle: rc=%d checksum=%s" % (rc, cs))
    if cs != ORACLE:
        print("REFUSE: pre-health gate failed"); return 7
    if subprocess.run(["pgrep", "-f", "rknn3_model_test"], capture_output=True).returncode == 0:
        print("REFUSE: rknn3_model_test still running (not idle)"); return 5

    rec = {"tool": "rk1828_takeover_live_v3", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "session_mode": args.session_mode}
    fd = os.open(m.DEV, os.O_RDWR)
    consumed = False
    try:
        fcntl.ioctl(fd, m.OBJSYNC, ctypes.create_string_buffer(struct.pack('<i', 0), 4), True)
        vb = ctypes.create_string_buffer(4)
        fcntl.ioctl(fd, m.REQ_VID, vb, True)
        vid = struct.unpack('<i', vb.raw[:4])[0]
        dma, buf = m.alloc(fd, 0x8000)
        ri = ctypes.create_string_buffer(struct.pack('<i', 1), 4)
        fcntl.ioctl(fd, m.SETRES, ri, True)          # BAR0
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        def q64(o): return struct.unpack('<Q', bar0[o:o + 8])[0]
        def q32(o): return struct.unpack('<I', bar0[o:o + 4])[0]
        def read_ep(addr):
            buf[:0x1000] = b'\x00' * 0x1000
            m.xfer(fd, 0, addr, dma, 0x1000, vid=vid)
            return bytes(buf[:0x1000])

        s_rc, s_used, s_ep = q64(SEND0), q64(SEND0 + 0x08), q64(SEND0 + 0x10)
        vflag = q32(SEND0 + 0x28)
        rec["vendor_send0"] = {"rc": s_rc, "used": s_used, "ep": s_ep, "flag": vflag}
        print("vendor send0: rc=0x%x used=%d ep=0x%x flag=%d" % (s_rc, s_used, s_ep, vflag))
        if s_ep != EP_SEND0:
            print("NO_LIVE_DEVICE_SESSION: send0.ep=0x%x" % s_ep); return 4

        def rentry(i):
            b = RECV0 + i * 0x40
            return (q64(b + 0x08), q32(b + 0x28), q64(b + 0x38))
        pre0, pre1 = rentry(0), rentry(1)
        pre_ep0 = read_ep(EP_RECV[0])
        pre_ep1 = read_ep(EP_RECV[1])
        # last session/msg from the vendor ep_send0 ring
        ring = read_ep(EP_SEND0)
        last_sess = struct.unpack('<I', ring[4:8])[0]
        last_msg = struct.unpack('<I', ring[0x18:0x1c])[0]
        sess = (last_sess + 1) & 0xffffffff if args.session_mode == "next" else last_sess
        msg = (last_msg + 1) & 0xffffffff
        rec.update({"vid": vid, "last_sess": last_sess, "request": {"session": sess, "msg": msg},
                    "recv_pre": [list(pre0), list(pre1)]})
        print("last_sess=0x%x next request session=0x%x msg=0x%x (mode=%s)"
              % (last_sess, sess, msg, args.session_mode))

        backup = (q64(SEND0 + 0x08), q32(SEND0 + 0x20), vflag)
        frame = m.build_frame(sess, msg, 0x100, m.hello_payload())
        total = 256 + 0x100
        buf[:len(frame)] = frame
        try:
            m.xfer(fd, 1, EP_SEND0, dma, total, vid=vid)          # DMA FIRST
            print("DMA into ep_send0 done")
            struct.pack_into('<Q', bar0, SEND0 + 0x08, total)      # used_len
            struct.pack_into('<I', bar0, SEND0 + 0x20, total)
            struct.pack_into('<I', bar0, SEND0 + 0x28, (vflag + 1) & 0xffffffff)  # flag LAST
            print("wrote used=%d flag=%d (last)" % (total, (vflag + 1) & 0xffffffff))

            entry_adv = False
            deadline = time.time() + args.poll
            while time.time() < deadline:
                e0, e1 = rentry(0), rentry(1)
                if e0[:2] != pre0[:2] or e1[:2] != pre1[:2]:
                    entry_adv = True
                    print("recv entry advance: r0=%s r1=%s" % (e0[:2], e1[:2]))
                    break
                time.sleep(0.02)
            # ALWAYS read both ep_recv buffers after the window
            ep0 = read_ep(EP_RECV[0])
            ep1 = read_ep(EP_RECV[1])
            ch0, ch1 = (ep0 != pre_ep0), (ep1 != pre_ep1)
            consumed = entry_adv or ch0 or ch1
            rec["entry_advance"] = entry_adv
            rec["ep_changed"] = [ch0, ch1]
            rec["recv_post"] = [list(rentry(0)), list(rentry(1))]

            # gdb host read only after the window/decision (r0/r1 host_va)
            host = {}
            pid = args.proxy_pid or (subprocess.run(["pgrep", "-f", "rknn3_transfer_proxy_e8b2b4e1"],
                                                    capture_output=True, text=True).stdout.split() or [None])[0]
            for i, (e, pre) in enumerate(((rentry(0), pre0), (rentry(1), pre1))):
                hva = e[2] or pre[2]
                if pid and hva:
                    tmp = "/tmp/takeover_host_%d.bin" % i
                    if os.path.exists(tmp): os.remove(tmp)
                    subprocess.run(["gdb", "-p", str(pid), "-batch", "-nx", "-ex",
                                    "dump binary memory %s 0x%x 0x%x" % (tmp, hva, hva + 0x1000)],
                                   capture_output=True)
                    host[i] = open(tmp, "rb").read() if os.path.exists(tmp) else b''
                else:
                    host[i] = b''

            def hasrec(b): return b[:4] == b'SEND' or struct.pack('<I', 0x01352891) in b[:0x400]
            def assoc(b):
                if b[:4] != b'SEND': return None
                rs = struct.unpack('<I', b[4:8])[0]; rm = struct.unpack('<I', b[0x18:0x1c])[0]
                return {"reply_session": rs, "reply_msg": rm,
                        "session_eq": (sess != 0 and rs == sess), "msg_eq": (rm == msg)}
            host_match = False; assocs = {}
            for i in (0, 1):
                a = assoc(host[i]); assocs[i] = a
                if hasrec(host[i]) and a and (a["session_eq"] or a["msg_eq"]):
                    host_match = True
            fresh_ep = ch0 or ch1
            candidate = fresh_ep or (entry_adv and host_match)
            outcome = "entry_advance" if entry_adv else ("ep_only" if fresh_ep else "neither")
            rec.update({"candidate": candidate, "outcome": outcome, "host_match": host_match,
                        "assoc": assocs,
                        "detail": {"ep0_head": ep0[:32].hex(), "ep1_head": ep1[:32].hex(),
                                   "host0_head": host[0][:32].hex(), "host1_head": host[1][:32].hex()}})
            print("outcome=%s fresh_ep=%s host_match=%s candidate=%s" % (outcome, fresh_ep, host_match, candidate))
            print("detail:", rec["detail"])
        finally:
            if not consumed:
                try:
                    struct.pack_into('<Q', bar0, SEND0 + 0x08, backup[0])
                    struct.pack_into('<I', bar0, SEND0 + 0x20, backup[1])
                    struct.pack_into('<I', bar0, SEND0 + 0x28, backup[2])
                    print("restored send0 metadata (no consumption sign)")
                except Exception:
                    pass
            else:
                print("PREREG: consumption sign observed -> NOT rolling back send0 flag")

        if args.save:
            open(args.save, "w").write(json.dumps(rec, indent=2))
            print("saved", args.save)
        print("RESULT: %s" % ("CANDIDATE_REPLY" if candidate else "NO_CANDIDATE_REPLY"))
        cs2, rc2 = oracle(args.model, args.weight, args.input)
        print("post-oracle: rc=%d checksum=%s" % (rc2, cs2))
        if cs2 != ORACLE:
            print("HEALTH DEGRADED after takeover"); return 7
        return 0 if candidate else 3
    finally:
        os.close(fd)


if __name__ == "__main__":
    sys.exit(main())
