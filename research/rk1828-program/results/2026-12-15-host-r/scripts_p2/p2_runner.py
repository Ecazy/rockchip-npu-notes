#!/usr/bin/env python3
"""WO-3 P2 cold replay: first client after whole-machine boot, own buffers/create.

The process allocates the 14 coherent 256KiB buffers, publishes its own registry table,
performs the create handshake (BAR0 0x5a001 ACK), sends the 38 recorded transfers grouped
as 24 SEND messages, and reads output from its own recv buffers. Once the table is
published it NEVER exits/closes: it saves evidence, prints HOLD, and waits for whole-
machine power-off (per rk1828_own_session.py ownership rules).
"""
import argparse, ctypes, fcntl, hashlib, json, mmap, os, signal, struct, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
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
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True); os.chdir(str(outdir))
    (outdir / 'replies').mkdir(exist_ok=True); (outdir / 'sent').mkdir(exist_ok=True)
    lock_text = Path('/tmp/rk1828-device.lock').read_text(errors='replace').strip() if os.path.exists('/tmp/rk1828-device.lock') else ''
    rec = {'tool': 'WO-3 P2 cold replay v4', 'run_id': args.run_id, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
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

    fd = os.open(DEV, os.O_RDWR)
    bar0 = bar1 = bar2 = bar4 = bar5 = None
    recv_maps = []; send_maps = []
    armed = False
    try:
        def setres(v):
            b = ctypes.create_string_buffer(struct.pack('<i', v), 4)
            fcntl.ioctl(fd, SETRES, b, True); return struct.unpack('<i', b.raw[:4])[0]
        def simple_ioc(cmd, val=0):
            b = ctypes.create_string_buffer(struct.pack('<i', val), 4)
            fcntl.ioctl(fd, cmd, b, True); return struct.unpack('<i', b.raw[:4])[0]
        # setup mappings in the vendor cold order
        setres(1); bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        # Proxy passes arg 0x58000 directly to OBJ_INFO_SYNC (driver ignores arg; match call exactly)
        fcntl.ioctl(fd, OBJSYNC, 0x58000)
        setres(7); bar1 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(2); bar2 = mmap.mmap(fd, 0x4000000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(3); bar4 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        setres(8); bar5 = mmap.mmap(fd, 0x100000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        rec['getver'] = simple_ioc(GETVER, 0)
        rec['vid'] = simple_ioc(REQVID, -1)
        try: rec['bar4_2104'] = struct.unpack_from('<I', bar4, 0x2104)[0]
        except Exception: rec['bar4_2104'] = None
        def _u32buf(m, off): return struct.unpack_from('<I', m, off)[0]
        def _u16buf(m, off): return struct.unpack_from('<H', m, off)[0]
        try:
            rec['obj_info_reads'] = {'magic': hex(_u32buf(bar0, 0x58000)), 'version': _u32buf(bar0, 0x58004),
                                     'mode': _u16buf(bar0, 0x58008), 'submode': _u16buf(bar0, 0x5800a),
                                     'ver58300': _u32buf(bar0, 0x58300), 'ver58304': _u32buf(bar0, 0x58304),
                                     'field58308': _u32buf(bar0, 0x58308), 'field5830c': _u32buf(bar0, 0x5830c)}
        except Exception as e:
            rec['obj_info_reads_error'] = repr(e)
        def alloc_buf(size):
            p = ctypes.create_string_buffer(struct.pack('<QI', 0, size) + b'\0' * 4, 16)
            fcntl.ioctl(fd, ALLOC, p, True)
            da = struct.unpack_from('<Q', p.raw, 0)[0]
            if not da: raise RuntimeError('ALLOC returned dma_addr=0')
            s = ctypes.create_string_buffer(struct.pack('<QI4x', da, size), 16)
            fcntl.ioctl(fd, SETCONT, s, True)
            m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            return da, m
        def w32(off, v): struct.pack_into('<I', bar0, off, v & 0xffffffff)
        def r32(off): return struct.unpack_from('<I', bar0, off)[0]
        def w64(off, v): struct.pack_into('<Q', bar0, off, v & 0xffffffffffffffff)
        def r8(off): return bar0[off]
        def w8(off, v): bar0[off] = v & 0xff
        # Arm before ANY BAR0 write (reference writes 0x58300 before allocations).
        arm_signal_protection(); armed = True
        # obj_info version field observed in vendor first client; read fields after write as reference does
        w32(0x58300, 0x30301)
        rec['obj_info_after_ver'] = {'ver58300': r32(0x58300), 'ver58304': r32(0x58304),
                                     'field58308': r32(0x58308), 'field5830c': r32(0x5830c),
                                     'mode': struct.unpack_from('<H', bar0, 0x58008)[0],
                                     'submode': struct.unpack_from('<H', bar0, 0x5800a)[0]}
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
        expected_recv = [0xfffc0000 - i * 0x40000 for i in range(7)]
        expected_send = [0xffe00000 - i * 0x40000 for i in range(7)]
        rec['expected_addrs_match'] = {'recv': [s['dma_addr'] for s in recv_slots] == expected_recv,
                                       'send': [s['dma_addr'] for s in send_slots] == expected_send}
        for i, s in enumerate(recv_slots):
            base = 0x5a1e0 + i * 0x40
            r32(0x5a000)
            w64(base, s['va']); r32(0x5a000)
            w64(base + 8, s['dma_addr']); r8(base + 0x38)
            w8(base + 0x38, 0)
        for i, s in enumerate(send_slots):
            base = 0x5a020 + i * 0x40
            r32(0x5a000)
            w64(base, s['va']); r32(0x5a000)
            w64(base + 8, s['dma_addr']); r32(base + 8)
        # Vendor proxy explicitly rewrites/resets status byte 0 after table publication.
        w8(0x5a001, 0)
        # Readback all table header/entry fields (also flushes posted BAR0 writes before ELBI ioctl).
        rec['table_readback'] = {
            'header': bytes(bar0[0x5a000:0x5a020]).hex(),
            'send': [{'va': hex(struct.unpack_from('<Q', bar0, 0x5a020 + i * 0x40)[0]),
                      'phys': hex(struct.unpack_from('<Q', bar0, 0x5a028 + i * 0x40)[0]),
                      'ep': hex(struct.unpack_from('<Q', bar0, 0x5a040 + i * 0x40)[0]),
                      'flag': bar0[0x5a058 + i * 0x40]} for i in range(7)],
            'recv': [{'va': hex(struct.unpack_from('<Q', bar0, 0x5a1e0 + i * 0x40)[0]),
                      'phys': hex(struct.unpack_from('<Q', bar0, 0x5a1e8 + i * 0x40)[0]),
                      'ep': hex(struct.unpack_from('<Q', bar0, 0x5a200 + i * 0x40)[0]),
                      'flag': bar0[0x5a218 + i * 0x40]} for i in range(7)],
        }
        # pre-RAISE core0 sync registers (reference interleaves 0x5a001 reads between writes)
        r8(0x5a40c)
        r8(0x5a001)
        w32(0x5a400, 1); r8(0x5a001)
        w32(0x5a404, 1); r8(0x5a001)
        w32(0x5a408, 0); r8(0x5a001)
        w8(0x5a40c, 1); r8(0x5a001)
        time.sleep(0.02)
        safe_print('first RAISE')
        simple_ioc(RAISE, 0)
        ack = False; t_ack = time.time()
        while time.time() - t_ack < 3.0:
            if r8(0x5a001) == 1:
                ack = True; break
            time.sleep(0.001)
        rec['create_ack'] = ack
        rec['create_ack_wait_s'] = round(time.time() - t_ack, 6)
        if ack:
            w8(0x5a001, 0)
        # read card-populated EP fields for evidence
        ep_fields = {'send_ep': [hex(struct.unpack_from('<Q', bar0, 0x5a020 + i * 0x40 + 0x20)[0]) for i in range(7)],
                     'recv_ep': [hex(struct.unpack_from('<Q', bar0, 0x5a1e0 + i * 0x40 + 0x20)[0]) for i in range(7)]}
        rec['post_ack_ep_fields'] = ep_fields
        if ack:
            r8(0x5a40c)
            w32(0x5a400, 3); w32(0x5a404, 1); w32(0x5a408, 12)
            w8(0x5a40d, 2); w8(0x5a40e, 0); w8(0x5a40f, 0)
            w32(0x5a410, 256); w32(0x5a414, 256); w8(0x5a418, 0); w8(0x5a40c, 1)
            r8(0x5a40c); r8(0x5a001)
            time.sleep(0.02)
            safe_print('second RAISE')
            simple_ioc(RAISE, 0)
            time.sleep(0.05)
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
            r = struct.pack('<HBBIQQI4x', 0, 1, 1, 0, BUS_SEND_RING, local_paddr, size)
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
