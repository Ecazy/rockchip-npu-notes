#!/usr/bin/env python3
"""WO-3a P2 runner v8: v7 + D4-3 read-only BAR0 access-sequence alignment.

D4-3 pre-registered single variable vs v7: align only read-only BAR0 accesses before
RAISE to the cold-2/cold-3 reference sequence (recv/send phys readback order and 8-byte
width, remove recv flag pre-read, add the reference pre-recv 0x5a000 reads, and remove
the parent direct table_readback read block; table_readback evidence is parsed from the
pre_raise helper snapshot file instead).  All writes (4145-event sequence from v7),
D4-1 ctypes single-store writes, D4-2 removal of pre-RAISE W 0x5a001, initial page zero,
post-ACK clear, timing, snapshots and HOLD semantics are unchanged.
"""
import argparse, ctypes, fcntl, hashlib, json, mmap, os, signal, struct, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
# T4 single-variable runner v9b (derived directly from scripts_wo3a/p2_runner_v8.py):
# 1. Preserves all 8 ioctl constants and all 4,145 pre-RAISE BAR0 writes verbatim from v8.
# 2. Removes forked wide-read BAR4 snapshot helper (proven +2 CA artifact in T3, C-1864).
# 3. Adds vendor ELBI config-space handshake (0x45766a: 0xe10 lock + 0xe20 bit) before RAISE.
# Do not import health helper: P2 process must not run vendor client.

DEV = '/dev/pcie-rkep-0000:02:00.0'
ORACLE = 0x15ad8318e64ce586
BUS_SEND_RING = 0x5409daac0

def ioc(d, t, n, s): return (d << 30) | (s << 16) | (ord(t) << 8) | n
SETRES = ioc(1, 'P', 0x06, 4)
OBJSYNC = ioc(1, 'P', 0x14, 4)
GETVER = ioc(2, 'P', 0x00, 4)
REQVID = ioc(2, 'P', 0x10, 4)
RAISE = ioc(1, 'P', 0x12, 4)
ALLOC = ioc(3, 'P', 0x30, 16)
SETCONT = ioc(1, 'P', 0x32, 16)
XFER = ioc(1, 'P', 0x20, 32)

def fsync_dir(path):
    fd = os.open(str(path), os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def save_evidence(outdir, rec):
    try:
        outdir.mkdir(parents=True, exist_ok=True)
        p = outdir / 'p2.json'
        with open(p, 'w') as f:
            json.dump(rec, f, indent=1); f.flush(); os.fsync(f.fileno())
        fsync_dir(outdir)
        ok, err = True, None
    except Exception as e:
        ok, err = False, str(e)
    # separate hold marker so launcher sees evidence even if p2.json was written earlier
    try:
        hp = outdir / 'hold.json'
        with open(hp, 'w') as f:
            json.dump({'hold': True, 'status': rec.get('status'), 'time': time.strftime('%Y-%m-%dT%H:%M:%S'),
                       'saved_ok': ok, 'save_error': err}, f)
            f.flush(); os.fsync(f.fileno())
        fsync_dir(outdir)
    except Exception:
        pass
    return ok, err

def arm_signal_protection():
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGPIPE', None)):
        if sig is None: continue
        try: signal.signal(sig, signal.SIG_IGN)
        except Exception: pass

def safe_print(*a, **k):
    try: print(*a, **k, flush=True)
    except Exception: pass

def hold_until_poweroff(outdir, rec, saved_ok, saved_err):
    arm_signal_protection()
    safe_print('HOLD: fd + 14 registered buffers kept alive; do not SIGKILL; end only by whole-machine power-off.')
    if saved_ok:
        safe_print('EVIDENCE SAVED (file+dir fsync): %s' % (outdir / 'p2.json'))
    else:
        safe_print('!! EVIDENCE SAVE FAILED: %s; full JSON follows' % saved_err)
        try: safe_print(json.dumps(rec, indent=1))
        except Exception: pass
    try:
        with open(outdir / 'p2_hold_ready.txt', 'w') as f:
            f.write('HOLD %s\n' % time.strftime('%Y-%m-%dT%H:%M:%S'))
            f.flush(); os.fsync(f.fileno())
        fsync_dir(outdir)
    except Exception:
        pass
    while True:
        time.sleep(3600)

DEVICE_CONFIG_PATH = "/sys/bus/pci/devices/0000:02:00.0/config"
SNAP_FIXED_SEGMENTS = [
    ("bar0_0x58000", "bar0", 0x58000, 4096),
    ("bar0_0x59000", "bar0", 0x59000, 4096),
    ("bar0_0x5a000", "bar0", 0x5A000, 4096),
    ("bar2_0x40000_0x58000", "bar2", 0x40000, 0x18000),
    ("bar4_0x2000", "bar4", 0x2000, 4096),
]
SNAP_CONFIG_BYTES = 4096
SNAP_TOTAL_BYTES = sum(x[3] for x in SNAP_FIXED_SEGMENTS) + SNAP_CONFIG_BYTES
SNAP_DOWNSTREAM_RANGES = (0x40000, 0x58000)


def write_bytes_fsync(path: Path, data: bytes):
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _write_all_fd(fd: int, data: bytes):
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise RuntimeError("short write")
        view = view[n:]


def _read_exact_fd(fd: int, n: int, timeout_s: float = 10.0):
    import select
    out = bytearray()
    deadline = time.time() + timeout_s
    while len(out) < n:
        remain = deadline - time.time()
        if remain <= 0:
            raise TimeoutError("snapshot helper timeout after %d/%d bytes" % (len(out), n))
        r, _, _ = select.select([fd], [], [], remain)
        if not r:
            continue
        chunk = os.read(fd, min(65536, n - len(out)))
        if not chunk:
            raise EOFError("snapshot helper closed after %d/%d bytes" % (len(out), n))
        out += chunk
    return bytes(out)


def start_snapshot_helper(bar0, bar2, bar4):
    """Fork a read-only helper inheriting all BAR mappings before gdb protects pages."""
    req_r, req_w = os.pipe()
    resp_r, resp_w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(req_w); os.close(resp_r)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGPIPE):
                try: signal.signal(sig, signal.SIG_IGN)
                except Exception: pass
            maps = {"bar0": bar0, "bar2": bar2, "bar4": bar4}
            while True:
                cmd = os.read(req_r, 1)
                if not cmd:
                    while True: time.sleep(3600)
                if cmd == b"X":
                    os._exit(0)
                if cmd != b"S":
                    continue
                chunks = []
                for name, which, off, size in SNAP_FIXED_SEGMENTS:
                    chunks.append(bytes(maps[which][off:off + size]))
                try:
                    with open(DEVICE_CONFIG_PATH, "rb") as f:
                        cfg = f.read(SNAP_CONFIG_BYTES)
                except Exception:
                    cfg = b""
                if len(cfg) < SNAP_CONFIG_BYTES:
                    cfg = cfg + b"\x00" * (SNAP_CONFIG_BYTES - len(cfg))
                payload = b"".join(chunks) + cfg[:SNAP_CONFIG_BYTES]
                _write_all_fd(resp_w, struct.pack("<Q", len(payload)))
                _write_all_fd(resp_w, payload)
        except BaseException:
            try: _write_all_fd(resp_w, struct.pack("<Q", 0))
            except Exception: pass
            while True: time.sleep(3600)
    os.close(req_r); os.close(resp_w)
    return {"pid": pid, "req_w": req_w, "resp_r": resp_r}


def read_snapshot_helper(helper):
    _write_all_fd(helper["req_w"], b"S")
    hdr = _read_exact_fd(helper["resp_r"], 8)
    length = struct.unpack("<Q", hdr)[0]
    if length != SNAP_TOTAL_BYTES:
        raise RuntimeError("snapshot helper returned implausible length %r" % length)
    return _read_exact_fd(helper["resp_r"], length)


def stop_snapshot_helper(helper):
    if not helper:
        return
    try:
        _write_all_fd(helper["req_w"], b"X")
    except Exception:
        pass
    try:
        os.waitpid(helper["pid"], 0)
    except Exception:
        pass
    for k in ("req_w", "resp_r"):
        try: os.close(helper[k])
        except Exception: pass


def extract_printable(data: bytes, base_offset: int, min_len: int = 4, max_items: int = 400):
    out = []
    i = 0
    n = len(data)
    while i < n and len(out) < max_items:
        if 32 <= data[i] < 127 or data[i] in (9, 10, 13):
            j = i
            while j < n and (32 <= data[j] < 127 or data[j] in (9, 10, 13)):
                j += 1
            if j - i >= min_len:
                s = data[i:j].decode("latin1", "replace")
                out.append({"offset": hex(base_offset + i), "length": j - i,
                            "text": s[:300]})
            i = j
        else:
            i += 1
    return out


def take_snapshot(label, reason, outdir: Path, helper, bar2_base_card=0x1200000000,
                  t_raise_anchor_ns=None):
    snap_dir = outdir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    t_req = time.time_ns()
    blob = read_snapshot_helper(helper)
    t_resp = time.time_ns()
    pos = 0
    files = {}
    contents = {}
    for name, which, off, size in SNAP_FIXED_SEGMENTS:
        data = blob[pos:pos + size]; pos += size
        fn = "snap_%s_%s.bin" % (label, name)
        p = snap_dir / fn
        write_bytes_fsync(p, data)
        files[name] = {"path": str(p.relative_to(outdir)), "bytes": len(data),
                       "sha256": hashlib.sha256(data).hexdigest()}
        contents[name] = data
    cfg = blob[pos:pos + SNAP_CONFIG_BYTES]; pos += SNAP_CONFIG_BYTES
    cfgn = "snap_%s_config.bin" % label
    cfgp = snap_dir / cfgn
    write_bytes_fsync(cfgp, cfg)
    files["config"] = {"path": str(cfgp.relative_to(outdir)), "bytes": len(cfg),
                       "sha256": hashlib.sha256(cfg).hexdigest()}
    elbi = []
    for off in range(0xE00, 0xE40, 4):
        val = struct.unpack_from("<I", cfg, off)[0]
        elbi.append({"offset": hex(off), "value": hex(val)})
    ulog = contents["bar2_0x40000_0x58000"]
    ulog_magic = struct.unpack_from("<I", ulog, 0)[0]
    active_data = ulog[0x14:0x14 + 0x3FE8]
    mirror_data = ulog[0x4C014 - 0x40000:0x4C014 - 0x40000 + 0x3FE8]
    strings_active = extract_printable(active_data, 0x40000 + 0x14)
    strings_mirror = extract_printable(mirror_data, 0x4C000 + 0x14)
    slots = SC.ulog_slot_summary(ulog)
    strp = snap_dir / ("snap_%s_ulog_strings.txt" % label)
    with open(strp, "w") as f:
        f.write(SC.ulog_strings_file_content("snap_%s" % label, ulog))
        f.flush(); os.fsync(f.fileno())
    bar4 = contents["bar4_0x2000"]
    meta = {
        "label": label, "reason": reason,
        "t_request_ns": t_req, "t_response_ns": t_resp,
        "t_raise_anchor_ns": t_raise_anchor_ns,
        "delta_from_anchor_ms": (round((t_req - t_raise_anchor_ns) / 1e6, 6)
                                 if t_raise_anchor_ns is not None else None),
        "helper_pid": helper["pid"],
        "files": files,
        "elbi_config_dwords_0xe00_0xe3f": elbi,
        "bar4_0x2104_hex": hex(struct.unpack_from("<I", bar4, 0x104)[0]),
        "ulog": {
            "bar2_offset_start": "0x40000",
            "bar2_offset_end_exclusive": "0x58000",
            "bar2_phy_base_assumed": hex(bar2_base_card),
            "active_header_magic_le_u32": hex(ulog_magic),
            "active_header_first_32_hex": ulog[:32].hex(),
            "active_data_sha256": hashlib.sha256(active_data).hexdigest(),
            "mirror_data_sha256": hashlib.sha256(mirror_data).hexdigest(),
            "active_printable_runs": len(strings_active),
            "mirror_printable_runs": len(strings_mirror),
            "slots": slots,
            "live_node2_length": slots.get("node2", {}).get("length_field_u32"),
            "strings_file": str(strp.relative_to(outdir)),
            "strings_file_sha256": hashlib.sha256(strp.read_bytes()).hexdigest(),
        },
    }
    mp = snap_dir / ("snap_%s.json" % label)
    with open(mp, "w") as f:
        json.dump(meta, f, indent=1)
        f.flush(); os.fsync(f.fileno())
    try:
        fsync_dir(snap_dir)
    except Exception:
        pass
    summary = {"label": label, "reason": reason, "json": str(mp.relative_to(outdir)),
               "t_request_ns": t_req, "t_response_ns": t_resp,
               "delta_from_anchor_ms": meta["delta_from_anchor_ms"],
               "files": {k: v["sha256"] for k, v in files.items()},
               "ulog_active_header_magic": meta["ulog"]["active_header_magic_le_u32"],
               "ulog_strings_file": meta["ulog"]["strings_file"]}
    return summary


def cfg_read_u32(fd, off):
    os.lseek(fd, off, os.SEEK_SET)
    raw = os.read(fd, 4)
    if len(raw) != 4:
        raise RuntimeError('short PCI config read at 0x%x: %r' % (off, raw))
    return struct.unpack('<I', raw)[0]


def cfg_write_u32(fd, off, val):
    os.lseek(fd, off, os.SEEK_SET)
    raw = struct.pack('<I', val & 0xffffffff)
    n = os.write(fd, raw)
    if n != 4:
        raise RuntimeError('short PCI config write at 0x%x: %d' % (off, n))
    # pcie_rkep_fops.fsync is NULL (-EINVAL); vendor 0x452139 calls fsync(fd) and ignores rc.
    try:
        os.fsync(fd)
    except OSError:
        pass


def set_data_elbi_irq_by_virtual_id(fd, vid, timeout_s=2.0):
    """Exact translation of rknn3_transfer_proxy 0x45766a (0xe10 lock + 0xe20..0xe3f flag)."""
    if vid <= 0 or vid >= 256:
        raise ValueError('invalid virtual_id %r' % (vid,))
    t0 = time.time_ns()
    _ = cfg_read_u32(fd, 0xe10)
    deadline = time.time() + timeout_s
    lock_polls = 0
    while True:
        lock_polls += 1
        cur_lock = cfg_read_u32(fd, 0xe10)
        if cur_lock == 0:
            cfg_write_u32(fd, 0xe10, vid)
            rb_lock = cfg_read_u32(fd, 0xe10)
            if rb_lock == vid:
                break
        if time.time() >= deadline:
            raise TimeoutError('ELBI 0xe10 lock timeout (vid=%d last=0x%x)' % (vid, cur_lock))
        time.sleep(0.001)
    group = vid >> 5
    bit = 1 << (vid & 0x1f)
    reg = 0xe20 + 4 * group
    flag_polls = 0
    deadline = time.time() + timeout_s
    while True:
        flag_polls += 1
        cur_flag = cfg_read_u32(fd, reg)
        if (cur_flag & bit) == 0:
            break
        if time.time() >= deadline:
            raise TimeoutError('ELBI 0x%x bit 0x%x busy timeout (cur=0x%x)' % (reg, bit, cur_flag))
        time.sleep(0.001)
    new_flag = (cur_flag | bit) & 0xffffffff
    cfg_write_u32(fd, reg, new_flag)
    t1 = time.time_ns()
    return {
        'vid': vid, 'lock_reg': '0xe10', 'lock_written': hex(vid), 'lock_polls': lock_polls,
        'flag_reg': hex(reg), 'flag_prev': hex(cur_flag), 'flag_written': hex(new_flag),
        'flag_polls': flag_polls, 'elapsed_us': round((t1 - t0) / 1e3, 2),
    }


def read_err_event_u32(bar0):
    """Non-perturbing 8 x 4-byte c_uint32 read of BAR0 + 0x5802c..0x5804b (verified in T3)."""
    dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802c + 4 * i).value for i in range(8)]
    raw = struct.pack('<8I', *dwords)
    return {
        't_ns': time.time_ns(),
        'dwords_hex': [hex(x) for x in dwords],
        'bytes_hex': raw.hex(),
        'err_0x19_ca': raw[0x19],
        'err_0x1a_ct': raw[0x1a],
        'err_0x1b_poll': raw[0x1b],
        'nonzero': {hex(i): raw[i] for i in range(32) if raw[i] != 0},
    }


def parse_frame_header(b):
    if len(b) < 0x40 or b[:4] != b'SEND': return None
    return {'session': struct.unpack_from('<I', b, 4)[0],
            'magic': struct.unpack_from('<I', b, 8)[0],
            'total_len': struct.unpack_from('<I', b, 0xc)[0],
            'rec_magic': struct.unpack_from('<I', b, 0x14)[0],
            'msg_id': struct.unpack_from('<I', b, 0x18)[0],
            'slice_len': struct.unpack_from('<I', b, 0x24)[0]}

def fnv_oracle(b):
    h = 0x14650fb0739d0383
    for x in b: h = ((h ^ x) * 0x100000001b3) & ((1 << 64) - 1)
    return h

def np_quantized_output(path):
    import numpy as np
    a = np.load(path)
    return np.clip(np.round(a.astype(np.float64) / 0.14192) - 55, -128, 127).astype(np.int8).tobytes() + b'\0' * 24

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True); ap.add_argument('--outdir', required=True); ap.add_argument('--purpose', required=True)
    ap.add_argument('--reference', default=str(WIN / 'cold-2'))
    ap.add_argument('--gate-dir', default=None,
                    help='optional handshake dir: write runner_ready.json and wait for go before open(DEV)')
    ap.add_argument('--trace-signal-gate', action='store_true',
                    help='after all mmaps+fork helper, raise SIGUSR1 so gdb installs page traps before first BAR0 access')
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True); os.chdir(str(outdir))
    (outdir / 'replies').mkdir(exist_ok=True); (outdir / 'sent').mkdir(exist_ok=True)
    lock_text = Path('/tmp/rk1828-device.lock').read_text(errors='replace').strip() if os.path.exists('/tmp/rk1828-device.lock') else ''
    rec = {'tool': 'WO-3b T4/T5 cold replay v9b (derived from v8 + ELBI 0xe10/0xe20 handshake, no wide BAR4 snapshot)', 'run_id': args.run_id, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'oracle': hex(ORACLE), 'lock_text': lock_text, 'reference': args.reference, 'gates': {},
           'status': 'SETUP', 'errors': []}
    if os.geteuid() != 0: raise SystemExit('needs root inside container')
    if not os.path.exists(DEV): raise SystemExit('device node missing')
    if ('purpose=' + args.purpose) not in lock_text: raise SystemExit('not under expected lock: %r' % lock_text)
    # read-only fresh-proxy sanity: proxy must have no pcie-rkep mappings
    proxy_pids = []
    for x in os.popen("pgrep -f '^rknn3_transfer_proxy_e8b2b4e1'").read().split():
        try:
            if Path('/proc/%s/cmdline' % x).read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace').startswith('rknn3_transfer_proxy_e8b2b4e1'):
                proxy_pids.append(int(x))
        except Exception:
            pass
    rec['proxy_pids'] = proxy_pids
    if len(proxy_pids) != 1:
        rec['status'] = 'PREFLIGHT_NO_PROXY'; save_evidence(outdir, rec); raise SystemExit('expected one proxy')
    try:
        maps = Path('/proc/%d/maps' % proxy_pids[0]).read_text()
    except PermissionError:
        # inside chroot root can read; this should not happen
        maps = ''
    rec['proxy_pcie_maps_before'] = sum(1 for ln in maps.splitlines() if 'pcie-rkep' in ln)
    if rec['proxy_pcie_maps_before'] != 0:
        rec['status'] = 'PREFLIGHT_NOT_FRESH'; save_evidence(outdir, rec)
        # no table published; safe to exit without hold
        raise SystemExit('proxy already has pcie maps; P2 requires fresh boot')

    if args.gate_dir:
        gd = Path(args.gate_dir); gd.mkdir(parents=True, exist_ok=True)
        rp = gd / 'runner_ready.json'
        tmp = gd / 'runner_ready.json.tmp'
        with open(tmp, 'w') as f:
            json.dump({'pid': os.getpid(), 't_ns': time.time_ns(), 'run_id': args.run_id}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, rp)
        deadline = time.time() + 120.0
        while not (gd / 'go').exists():
            if time.time() > deadline:
                raise SystemExit('start gate timeout')
            time.sleep(0.005)

    fd = os.open(DEV, os.O_RDWR)
    bar0 = bar1 = bar2 = bar4 = bar5 = None
    recv_maps = []; send_maps = []
    snapshot_helper = None
    armed = False
    try:
        def setres(v):
            b = ctypes.create_string_buffer(struct.pack('<i', v), 4)
            fcntl.ioctl(fd, SETRES, b, True); return struct.unpack('<i', b.raw[:4])[0]
        def simple_ioc(cmd, val=0):
            b = ctypes.create_string_buffer(struct.pack('<i', val), 4)
            fcntl.ioctl(fd, cmd, b, True); return struct.unpack('<i', b.raw[:4])[0]
        # setup mappings in the vendor cold order (reference ioctls 1..6)
        setres(1); bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        # Proxy passes arg 0x58000 directly to OBJ_INFO_SYNC (driver ignores arg; match call exactly)
        fcntl.ioctl(fd, OBJSYNC, 0x58000)
        setres(7); bar1 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(2); bar2 = mmap.mmap(fd, 0x4000000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(3); bar4 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(8); bar5 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        # WO-3b T4 (C-1864): omit forked wide-read BAR4 snapshot helper (+2 CA artifact).
        snapshot_helper = None
        rec['snapshot_helper_pid'] = None
        if args.trace_signal_gate:
            old_h = signal.getsignal(signal.SIGUSR1)
            signal.signal(signal.SIGUSR1, lambda *a: None)
            rec['trace_signal_gate_t_ns'] = time.time_ns()
            os.kill(os.getpid(), signal.SIGUSR1)
            signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        def alloc_buf(size):
            p = ctypes.create_string_buffer(struct.pack('<QI', 0, size) + b'\0' * 4, 16)
            fcntl.ioctl(fd, ALLOC, p, True)
            da = struct.unpack_from('<Q', p.raw, 0)[0]
            if not da: raise RuntimeError('ALLOC returned dma_addr=0')
            s = ctypes.create_string_buffer(struct.pack('<QI4x', da, size), 16)
            fcntl.ioctl(fd, SETCONT, s, True)
            m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            return da, m
        # D4-1 single-variable fix: typed single-store writes (no struct.pack_into
        # libc memset zero-store prelude observed in D2).
        def w32(off, v): ctypes.c_uint32.from_buffer(bar0, off).value = v & 0xffffffff
        def r32(off): return ctypes.c_uint32.from_buffer(bar0, off).value
        def r64(off): return ctypes.c_uint64.from_buffer(bar0, off).value
        def w64(off, v): ctypes.c_uint64.from_buffer(bar0, off).value = v & 0xffffffffffffffff
        def r8(off): return bar0[off]
        def w8(off, v): bar0[off] = v & 0xff
        # Reference pre-GETVER sequence (cold-2/cold-3 bar seq 1..11):
        #   R 0x58004, R 0x58000, W 0x58300=0x30301, R 0x58300/04/08/0c/08/0c
        version = r32(0x58004)
        magic = r32(0x58000)
        # Arm before ANY BAR0 write; the 0x58300 write is the only action-order change vs v4.
        arm_signal_protection(); armed = True
        w32(0x58300, 0x30301)
        v300 = r32(0x58300); v304 = r32(0x58304)
        v308 = r32(0x58308); v30c = r32(0x5830c)
        v308b = r32(0x58308); v30cb = r32(0x5830c)
        rec['obj_info_reads'] = {
            'magic': hex(magic), 'version': version,
            'ver58300': v300, 'ver58304': v304,
            'field58308': v308, 'field5830c': v30c,
        }
        rec['obj_info_after_ver'] = {
            'ver58300': v300, 'ver58304': v304,
            'field58308': v308, 'field5830c': v30c,
            'field58308_repeat': v308b, 'field5830c_repeat': v30cb,
        }
        rec['getver'] = simple_ioc(GETVER, 0)
        rec['obj_info_reads']['mode'] = struct.unpack_from('<H', bar0, 0x58008)[0]
        rec['obj_info_reads']['submode'] = struct.unpack_from('<H', bar0, 0x5800a)[0]
        rec['obj_info_after_ver']['mode'] = rec['obj_info_reads']['mode']
        rec['obj_info_after_ver']['submode'] = rec['obj_info_reads']['submode']
        rec['vid'] = simple_ioc(REQVID, -1)
        try: rec['bar4_2104'] = ctypes.c_uint32.from_buffer(bar4, 0x2104).value
        except Exception: rec['bar4_2104'] = None
        # Reference order: bytewise zero 0x5a000 page, write header, THEN allocate buffers, THEN write entries.
        for off in range(0x5a000, 0x5b000):
            w8(off, 0)
        w8(0x5a000, 1)
        r8(0x5a003); w8(0x5a003, 0)
        w8(0x5a002, 0)
        r8(0x5a003); w8(0x5a003, 0)
        w32(0x5a00c, 7)
        w64(0x5a018, 262144)
        w32(0x5a008, 7)
        w64(0x5a010, 262144)
        r8(0x5a003); w8(0x5a003, 0)
        recv_slots = []
        send_slots = []
        # allocate recv0..6 first, then send0..6 (same order as vendor cold setup)
        for i in range(7):
            da, m = alloc_buf(262144); m[0:262144] = b'\0' * 262144
            recv_slots.append({'index': i, 'dma_addr': da, 'mmap': m, 'va': ctypes.addressof(ctypes.c_char.from_buffer(m))})
        for i in range(7):
            da, m = alloc_buf(262144); m[0:262144] = b'\0' * 262144
            send_slots.append({'index': i, 'dma_addr': da, 'mmap': m, 'va': ctypes.addressof(ctypes.c_char.from_buffer(m))})
        rec['buffers'] = {'recv': [{'index': s['index'], 'dma_addr': hex(s['dma_addr']), 'va': hex(s['va'])} for s in recv_slots],
                          'send': [{'index': s['index'], 'dma_addr': hex(s['dma_addr']), 'va': hex(s['va'])} for s in send_slots]}
        # Observation-only sidecar so the gdb tracer can dump DMA source payloads
        # from our process's own coherent-buffer VAs (same schema as R-stage dma/).
        try:
            vamap = {'recv': [{'index': s['index'], 'dma_addr': hex(s['dma_addr']), 'va': s['va']}
                              for s in recv_slots],
                     'send': [{'index': s['index'], 'dma_addr': hex(s['dma_addr']), 'va': s['va']}
                              for s in send_slots]}
            tmp = outdir / 'buffer_va_map.json.tmp'
            with open(tmp, 'w') as f:
                json.dump(vamap, f, indent=1); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, outdir / 'buffer_va_map.json')
            fsync_dir(outdir)
        except Exception as e:
            rec.setdefault('observation_errors', []).append('buffer_va_map: %r' % (e,))
        expected_recv = [0xfffc0000 - i * 0x40000 for i in range(7)]
        expected_send = [0xffe00000 - i * 0x40000 for i in range(7)]
        rec['expected_addrs_match'] = {'recv': [s['dma_addr'] for s in recv_slots] == expected_recv,
                                       'send': [s['dma_addr'] for s in send_slots] == expected_send}
        # D4-3: read-only BAR0 access sequence aligned to cold-2/cold-3 reference.
        # Writes remain the v7 sequence; only reads/order/width below follow reference.
        # Reference: R,R, W recv0.va, then per recv i: R, W phys_i, W flag_i,
        # R, R64 phys_i, (next W va); then W send0.va, per send i: R, W phys_i,
        # R, R64 phys_i, (next W va).
        r32(0x5a000)
        r32(0x5a000)
        if recv_slots:
            w64(0x5a1e0, recv_slots[0]['va'])
        for i, s in enumerate(recv_slots):
            base = 0x5a1e0 + i * 0x40
            r32(0x5a000)
            w64(base + 8, s['dma_addr'])
            w8(base + 0x38, 0)
            r32(0x5a000)
            r64(base + 8)
            if i + 1 < len(recv_slots):
                w64(0x5a1e0 + (i + 1) * 0x40, recv_slots[i + 1]['va'])
        if send_slots:
            w64(0x5a020, send_slots[0]['va'])
        for i, s in enumerate(send_slots):
            base = 0x5a020 + i * 0x40
            r32(0x5a000)
            w64(base + 8, s['dma_addr'])
            r32(0x5a000)
            r64(base + 8)
            if i + 1 < len(send_slots):
                w64(0x5a020 + (i + 1) * 0x40, send_slots[i + 1]['va'])
        # D4-2: no pre-RAISE write to 0x5a001 here; reference only zeroes it during
        # the initial 4096-byte page zero (and clears after reading ACK=1 post-RAISE).
        # D4-3: table_readback evidence is parsed from the pre_raise helper snapshot
        # file below, not via parent BAR0 reads (avoids extra pre-RAISE read events).
        # pre-RAISE core0 sync registers (reference interleaves 0x5a001 reads between writes)
        r8(0x5a40c)
        r8(0x5a001)
        w32(0x5a400, 1); r8(0x5a001)
        w32(0x5a404, 1); r8(0x5a001)
        w32(0x5a408, 0); r8(0x5a001)
        w8(0x5a40c, 1); r8(0x5a001)
        # SINGLE-VARIABLE FIX (C-1863/C-1864): vendor ELBI config-space 0xe10+0xe20 handshake before RAISE
        rec['elbi_handshake_first_raise'] = set_data_elbi_irq_by_virtual_id(fd, rec['vid'])
        t_raise_start = time.time_ns()
        safe_print('first RAISE (after ELBI 0xe10+0xe20 handshake)')
        simple_ioc(RAISE, 0)
        t_raise_ret = time.time_ns()
        rec['raise_timing'] = {'t_raise_start_ns': t_raise_start,
                               't_raise_return_ns': t_raise_ret}
        ack = False
        ack_time_ns = None
        t_deadline_ns = t_raise_start + 3_000_000_000
        while time.time_ns() < t_deadline_ns:
            if r8(0x5a001) == 1:
                ack = True
                ack_time_ns = time.time_ns()
                break
            time.sleep(0.0005)
        rec['create_ack'] = ack
        rec['create_ack_time_ns'] = ack_time_ns
        rec['create_ack_wait_s'] = round(
            ((ack_time_ns if ack_time_ns is not None else time.time_ns()) - t_raise_start) / 1e9, 6)
        rec['post_create_config_check'] = {
            'cfg_0xe10': hex(cfg_read_u32(fd, 0xe10)),
            'cfg_0xe20': hex(cfg_read_u32(fd, 0xe20)),
            'msg_0x5a40c': r8(0x5a40c),
        }
        rec['err_event_after_create_wait'] = read_err_event_u32(bar0)
        if ack:
            w8(0x5a001, 0)
        ep_fields = {'send_ep': [hex(r64(0x5a020 + i * 0x40 + 0x20)) for i in range(7)],
                     'recv_ep': [hex(r64(0x5a1e0 + i * 0x40 + 0x20)) for i in range(7)],
                     'send_size': [hex(r64(0x5a020 + i * 0x40 + 0x28)) for i in range(7)],
                     'recv_size': [hex(r64(0x5a1e0 + i * 0x40 + 0x28)) for i in range(7)]}
        rec['post_ack_ep_fields'] = ep_fields
        bus_send_ring = r64(0x5a040) if ack else BUS_SEND_RING
        rec['bus_send_ring'] = {
            'from_card_send0_ep': hex(bus_send_ring),
            'matches_0x5409daac0': bus_send_ring == BUS_SEND_RING,
        }
        if ack:
            if bus_send_ring == 0:
                raise RuntimeError('create ACK seen, but card send0_ep (BAR0+0x5a040) is 0')
            r8(0x5a40c)
            w32(0x5a400, 3); w32(0x5a404, rec['vid']); w32(0x5a408, 12)
            w8(0x5a40d, 2); w8(0x5a40e, 0); w8(0x5a40f, 0)
            w32(0x5a410, 256); w32(0x5a414, 256); w8(0x5a418, 0); w8(0x5a40c, 1)
            r8(0x5a40c); r8(0x5a001)
            rec['elbi_handshake_second_raise'] = set_data_elbi_irq_by_virtual_id(fd, rec['vid'])
            t_raise2_start = time.time_ns()
            safe_print('second RAISE (type=3 after ELBI 0xe10+0xe20 handshake)')
            simple_ioc(RAISE, 0)
            msg3_cleared_s = None
            t_msg3_deadline = time.time() + 1.0
            while time.time() < t_msg3_deadline:
                if r8(0x5a40c) == 0 and (cfg_read_u32(fd, 0xe20) & (1 << (rec['vid'] & 0x1f))) == 0:
                    msg3_cleared_s = round((time.time_ns() - t_raise2_start) / 1e9, 6)
                    break
                time.sleep(0.0005)
            rec['second_raise_consumed'] = {
                'msg3_cleared_s': msg3_cleared_s,
                'cfg_0xe10': hex(cfg_read_u32(fd, 0xe10)),
                'cfg_0xe20': hex(cfg_read_u32(fd, 0xe20)),
                'msg_0x5a40c': r8(0x5a40c),
            }
            if msg3_cleared_s is None:
                raise RuntimeError('type=3 post-create message was not consumed within 1.0s')
            time.sleep(0.02)
        # load/prepare reference payload groups from cold-2
        ref_dir = Path(args.reference)
        ref_ios = [json.loads(l) for l in open(ref_dir / 'gdb_ioctl.jsonl')]
        groups = []
        for i in ref_ios:
            if i.get('cmd') != '0x40205020' or not i.get('payload', {}).get('path'): continue
            data = (ref_dir / i['payload']['path']).read_bytes()
            if data[:4] == b'SEND':
                h = parse_frame_header(data)
                groups.append({'ref_seq': i['seq'], 'ref_msg': h['msg_id'], 'total_len': h['total_len'],
                               'slice_len': h['slice_len'], 'transfers': [bytearray(data)]})
            else:
                if not groups: raise RuntimeError('continuation before SEND')
                groups[-1]['transfers'].append(bytearray(data))
        if len(groups) != 24 or sum(len(g['transfers']) for g in groups) != 38:
            raise RuntimeError('unexpected reference grouping %d/%d' % (len(groups), sum(len(g['transfers']) for g in groups)))
        host_region = mmap.mmap(-1, 1 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        X = ctypes.addressof(ctypes.c_char.from_buffer(host_region)); X2 = X + 0x2d0
        host_region[0] = 1; host_region[0x2d0] = 1
        rec['host_pointers'] = {'X': hex(X), 'X2': hex(X2), 'delta': 0x2d0}
        for gi, g in enumerate(groups):
            send = g['transfers'][0]; h = parse_frame_header(send)
            bi = struct.unpack_from('<I', send, 0x124)[0] if len(send) >= 0x128 else None
            g['body_index'] = bi
            struct.pack_into('<I', send, 4, 0)
            struct.pack_into('<I', send, 0x18, gi & 0xffffffff)
            if bi == 16: struct.pack_into('<Q', send, 0x188, X)
            elif bi == 17: struct.pack_into('<Q', send, 0x188, X2)
            elif bi == 20: struct.pack_into('<Q', send, 0x180, X2)
            p = send.find(b'\xe0\x09\x00\x44')
            if p >= 0:
                if p + 8 <= len(send): struct.pack_into('<I', send, p + 4, 0)
                if p + 0x1c <= len(send): struct.pack_into('<I', send, p + 0x18, 3)
            for ti, t in enumerate(g['transfers']):
                (outdir / 'sent' / ('g%02d_t%d.bin' % (gi, ti))).write_bytes(bytes(t))
        if not ack:
            rec['status'] = 'NO_CREATE_ACK'
            raise RuntimeError('create ACK (BAR0+0x5a001==1) not observed')
        # send 38 transfers, read replies from own recv buffers
        seq_val = 0
        sent_events = []; replies = []
        def xfer(local_paddr, size):
            r = struct.pack('<HBBIQQI4x', 0, 1, 1, 0, bus_send_ring, local_paddr, size)
            fcntl.ioctl(fd, XFER, ctypes.create_string_buffer(r, 32), True)
        def wait_reply(gi, expect_msg):
            deadline = time.time() + 15.0
            assembled = b''; chunks = []; header = None; needed = None; last_progress = time.time()
            while time.time() < deadline:
                progressed = False
                for sl in range(7):
                    fo = 0x5a218 + sl * 0x40
                    if r8(fo) == 1:
                        ul = r32(0x5a1f0 + sl * 0x40)
                        if ul == 0 or ul > 262144:
                            raise RuntimeError('bad recv used_len slot=%d val=%d' % (sl, ul))
                        chunk = bytes(recv_slots[sl]['mmap'][:ul])
                        w8(fo, 0)
                        chunks.append({'slot': sl, 'used_len': ul, 't_ns': time.time_ns(), 'sha256': hashlib.sha256(chunk).hexdigest()})
                        assembled += chunk
                        progressed = True
                        if header is None and len(assembled) >= 0x40:
                            header = parse_frame_header(assembled)
                            if not header:
                                raise RuntimeError('reply not SEND: %s' % assembled[:32].hex())
                            needed = header['total_len'] + 256
                        if needed is not None and len(assembled) >= needed:
                            out = assembled[:needed]
                            ok = (header['session'] == 0 and header['msg_id'] == expect_msg and
                                  len(out) >= 0x128 and struct.unpack_from('<I', out, 0x124)[0] == gi + 1)
                            return out, header, chunks, bool(ok)
                if not progressed:
                    time.sleep(0.001)
            raise RuntimeError('timeout waiting reply group=%d expect_msg=%d assembled=%d needed=%r chunks=%r' %
                               (gi, expect_msg, len(assembled), needed, chunks))
        for gi, g in enumerate(groups):
            for ti, t in enumerate(g['transfers']):
                size = len(t)
                send_slots[0]['mmap'][0:size] = bytes(t)
                w8(0x5a058, 2)
                w32(0x5a030, 262144); w32(0x5a030, size)
                t_send = time.time_ns()
                xfer(send_slots[0]['dma_addr'], size)
                w32(0x5a048, size); w32(0x5a050, seq_val)
                w8(0x5a058, 1)
                # wait for send flag clear before reusing entry
                t0 = time.time(); flag_clear = None
                while time.time() - t0 < 2.0:
                    if r8(0x5a058) == 0:
                        flag_clear = round(time.time() - t0, 6); break
                    time.sleep(0.001)
                if flag_clear is None:
                    raise RuntimeError('send0 flag did not clear transfer group=%d t=%d' % (gi, ti))
                sent_events.append({'event': 'sent', 'group': gi, 'transfer_in_group': ti, 'size': size,
                                    'seq_counter': seq_val, 'send_flag_clear_s': flag_clear, 't_ns': t_send})
                seq_val += 1
            if g['total_len'] != 0:
                expect_msg = gi
                data, header, chunks, assoc_ok = wait_reply(gi, expect_msg)
                (outdir / 'replies' / ('group_%02d.bin' % gi)).write_bytes(data)
                rrec = {'event': 'reply', 'group': gi, 'expected_msg': expect_msg, 'header': header,
                        'body_index': struct.unpack_from('<I', data, 0x124)[0],
                        'chunks': chunks, 'assembled_bytes': len(data), 'assoc_ok': assoc_ok,
                        'sha256': hashlib.sha256(data).hexdigest()}
                replies.append(rrec)
                if not assoc_ok:
                    raise RuntimeError('reply association mismatch: %r' % rrec)
            else:
                time.sleep(0.2)
                unexpected = [sl for sl in range(7) if r8(0x5a218 + sl * 0x40) == 1]
                replies.append({'event': 'no_reply_final', 'group': gi, 'unexpected_flags': unexpected})
        rec['sent_events'] = sent_events
        rec['replies'] = replies
        rec['err_event_end'] = read_err_event_u32(bar0)
        out_reply = (outdir / 'replies' / 'group_19.bin').read_bytes()
        q_expected = np_quantized_output(ref_dir / 'rt_output0.npy')
        q_obs = out_reply[0x200:0x600]
        out_ok = (len(out_reply) >= 0x600 and q_obs == q_expected and fnv_oracle(q_obs) == ORACLE)
        rec['output'] = {'group': 19, 'offset_in_reply': 0x200, 'bytes': len(q_obs),
                         'fnv1a64_custom_seed': '0x%016x' % fnv_oracle(q_obs),
                         'expected_q_sha256': hashlib.sha256(q_expected).hexdigest(),
                         'observed_q_sha256': hashlib.sha256(q_obs).hexdigest(),
                         'byte_equal_expected_q': q_obs == q_expected, 'oracle_match': fnv_oracle(q_obs) == ORACLE}
        (outdir / 'output_int8.bin').write_bytes(q_obs)
        rec['gates'] = {'G1': bool(len([r for r in replies if r['event'] == 'reply' and r['assoc_ok']]) == 23),
                        'G2': bool(out_ok)}
        rec['status'] = 'P2_PASS' if (rec['gates']['G1'] and rec['gates']['G2']) else 'P2_FAIL'
        safe_print(json.dumps({'status': rec['status'], 'gates': rec['gates'], 'output': rec['output'],
                               'replies': len([r for r in replies if r['event'] == 'reply']),
                               'create_ack': rec.get('create_ack'), 'addrs_match': rec.get('expected_addrs_match')}, indent=1))
    except Exception as e:
        rec['errors'].append(repr(e))
        if rec.get('status') == 'SETUP': rec['status'] = 'P2_ERROR'
        safe_print('P2 ERROR: %r' % (e,))
        try:
            rec['create_ack'] = locals().get('ack', rec.get('create_ack'))
        except Exception: pass
    finally:
        if armed:
            ok, err = save_evidence(outdir, rec)
            hold_until_poweroff(outdir, rec, ok, err)
        else:
            if snapshot_helper is not None:
                stop_snapshot_helper(snapshot_helper)
            save_evidence(outdir, rec)
            try:
                for m in [bar0, bar1, bar2, bar4, bar5] + recv_maps + send_maps:
                    if m is not None:
                        try: m.close()
                        except Exception: pass
                os.close(fd)
            except Exception: pass

if __name__ == '__main__':
    raise SystemExit(main())
