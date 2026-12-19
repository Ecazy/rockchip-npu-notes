#!/usr/bin/env python3
"""WO-3 P1 steady replay (G1a/G2a only): live proxy, no vendor client during replay."""
import argparse, ctypes, fcntl, hashlib, json, mmap, os, struct, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import rk1828_onboard as ONB

DEV = '/dev/pcie-rkep-0000:02:00.0'
ORACLE = 0x15ad8318e64ce586
BUS_SEND_RING = 0x5409daac0
GDB_READ = HERE / 'gdb_read.py'
PROXY_MATCH = 'rknn3_transfer_proxy_e8b2b4e1'

def ioc(d, t, n, s): return (d << 30) | (s << 16) | (ord(t) << 8) | n
ALLOC = ioc(3, 'P', 0x30, 16); SETCONT = ioc(1, 'P', 0x32, 16)
XFER = ioc(1, 'P', 0x20, 32); SETRES = ioc(1, 'P', 0x06, 4)

def alloc_buffer(fd, size):
    p = ctypes.create_string_buffer(struct.pack('<QI4x', 0, size), 16)
    fcntl.ioctl(fd, ALLOC, p, True)
    da = struct.unpack('<Q', p.raw[:8])[0]
    if not da: raise RuntimeError('ALLOC returned dma_addr=0')
    s = ctypes.create_string_buffer(struct.pack('<QI4x', da, size), 16)
    fcntl.ioctl(fd, SETCONT, s, True)
    m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return da, m

def xfer(fd, local_paddr, size):
    r = struct.pack('<HBBIQQI4x', 0, 1, 1, 0, BUS_SEND_RING, local_paddr, size)
    fcntl.ioctl(fd, XFER, ctypes.create_string_buffer(r, 32), True)

def find_proxy():
    out = subprocess.check_output(['pgrep', '-f', PROXY_MATCH], text=True).split()
    pids = []
    for x in out:
        try:
            cmd = Path('/proc/%s/cmdline' % x).read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace')
        except Exception:
            continue
        if cmd.strip().startswith('rknn3_transfer_proxy_e8b2b4e1'):
            pids.append(int(x))
    pids = sorted(set(pids))
    if len(pids) != 1: raise RuntimeError('expected one proxy pid, got %r' % pids)
    return pids[0]

def read_proxy_mem(pid, va, size, outdir):
    out = str(outdir / ('tmp_read_%d.bin' % os.getpid()))
    env = dict(os.environ); env['P1_GDB_VA'] = hex(va); env['P1_GDB_SIZE'] = str(size); env['P1_GDB_OUT'] = out
    cmd = ['gdb', '-q', '-batch', '-nx', '-p', str(pid),
           '-ex', 'python exec(open(%r).read())' % str(GDB_READ)]
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30, text=True)
    if not os.path.exists(out) or os.path.getsize(out) != size:
        raise RuntimeError('gdb read failed va=%s size=%d rc=%d tail=%s' % (hex(va), size, r.returncode, r.stdout[-400:]))
    data = Path(out).read_bytes(); os.unlink(out); return data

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
    ap.add_argument('--reference', default=str(WIN / 'steady-r5-4'))
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True); os.chdir(str(outdir))
    (outdir / 'replies').mkdir(exist_ok=True); (outdir / 'sent').mkdir(exist_ok=True)
    lock_text = Path('/tmp/rk1828-device.lock').read_text(errors='replace').strip() if os.path.exists('/tmp/rk1828-device.lock') else ''
    rec = {'tool': 'WO-3 P1 steady replay v2', 'run_id': args.run_id, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'oracle': hex(ORACLE), 'lock_text': lock_text, 'reference': args.reference, 'gates': {}, 'status': 'SETUP'}
    if os.geteuid() != 0: raise SystemExit('needs root inside container')
    if not os.path.exists(DEV): raise SystemExit('device node missing')
    if ('purpose=' + args.purpose) not in lock_text: raise SystemExit('not under expected lock: %r' % lock_text)
    rec['health_pre'] = ONB.health_check(str(outdir), 'pre')
    if not rec['health_pre'].get('ok'):
        rec['status'] = 'HEALTH_PRE_FAIL'; (outdir / 'p1.json').write_text(json.dumps(rec, indent=1)); return 1
    pid = find_proxy(); rec['proxy_pid'] = pid
    maps_txt = open('/proc/%d/maps' % pid).read()
    dev_maps = []
    for ln in maps_txt.splitlines():
        parts = ln.split()
        if len(parts) >= 6 and 'pcie-rkep' in parts[5]:
            lo, hi = (int(x, 16) for x in parts[0].split('-')); dev_maps.append((lo, hi))
    def covered(va, size):
        cur = va; end = va + size
        for lo, hi in sorted(dev_maps):
            if hi <= cur: continue
            if lo > cur: return False
            cur = max(cur, hi)
            if cur >= end: return True
        return cur >= end

    fd = os.open(DEV, os.O_RDWR); buf = None; bar = None; host_region = None
    rec['error'] = None; rec['status'] = 'SETUP'
    try:
        dma_addr, buf = alloc_buffer(fd, 262144)
        ri = ctypes.create_string_buffer(struct.pack('<i', 1), 4); fcntl.ioctl(fd, SETRES, ri, True)
        bar = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        def r32(off): return struct.unpack_from('<I', bar, off)[0]
        def r8(off): return bar[off]
        def w32(off, val): struct.pack_into('<I', bar, off, val & 0xffffffff)
        def w8(off, val): bar[off] = val & 0xff
        # dynamic slots directly from live proxy registration table
        slots = {}
        for i in range(7):
            sb = 0x5a020 + i * 0x40; rb = 0x5a1e0 + i * 0x40
            slots[('send', i)] = {'va': struct.unpack_from('<Q', bar, sb)[0],
                                  'phy': struct.unpack_from('<Q', bar, sb + 8)[0], 'size': 262144}
            slots[('recv', i)] = {'va': struct.unpack_from('<Q', bar, rb)[0],
                                  'phy': struct.unpack_from('<Q', bar, rb + 8)[0], 'size': 262144}
        for k, s in slots.items():
            if not s['va'] or not covered(s['va'], s['size']):
                raise RuntimeError('table buffer slot %s va=%#x size=%d not mapped in proxy' % (k, s['va'], s['size']))
        rec['slots'] = {('%s%d' % k): {'va': hex(v['va']), 'phy': hex(v['phy']), 'size': v['size']} for k, v in slots.items()}
        rec['device_local_dma'] = hex(dma_addr)
        rec['table_before'] = {'hdr_5a004': r8(0x5a004), 'send_5a030': r32(0x5a030), 'send_5a048': r32(0x5a048),
                               'send_5a050': r32(0x5a050), 'send_5a058': r8(0x5a058)}
        # live last request from proxy send0
        send0 = read_proxy_mem(pid, slots[('send', 0)]['va'], 0x100, outdir)
        last_h = parse_frame_header(send0)
        if not last_h: raise RuntimeError('proxy send0 not SEND: %s' % send0[:32].hex())
        rec['live_last_request_header'] = last_h
        S_cur = last_h['session']; M_last = last_h['msg_id']
        if last_h['total_len'] != 0: raise RuntimeError('unexpected previous last request total_len=%d' % last_h['total_len'])
        S_new = (S_cur + 1) & 0xffffffff; req_base = (M_last + 1) & 0xffffffff
        reply_base = (req_base - S_new) & 0xffffffff; nested_msg = (reply_base + 3) & 0xffffffff
        rec['replay_ids'] = {'previous_session': S_cur, 'previous_last_msg': M_last, 'session': S_new,
                             'request_base': req_base, 'reply_base': reply_base, 'nested_msg': nested_msg}
        # load reference groups
        ref_ios = [json.loads(l) for l in open(Path(args.reference) / 'gdb_ioctl.jsonl')]
        groups = []
        for i in ref_ios:
            if i.get('cmd') != '0x40205020' or not i.get('payload', {}).get('path'): continue
            data = (Path(args.reference) / i['payload']['path']).read_bytes()
            if data[:4] == b'SEND':
                h = parse_frame_header(data)
                groups.append({'ref_seq': i['seq'], 'ref_msg': h['msg_id'], 'total_len': h['total_len'],
                               'slice_len': h['slice_len'], 'transfers': [bytearray(data)]})
            else:
                if not groups: raise RuntimeError('continuation before SEND')
                groups[-1]['transfers'].append(bytearray(data))
        if len(groups) != 24 or sum(len(g['transfers']) for g in groups) != 38:
            raise RuntimeError('bad reference grouping')
        host_region = mmap.mmap(-1, 1 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        X = ctypes.addressof(ctypes.c_char.from_buffer(host_region)); X2 = X + 0x2d0
        host_region[0] = 1; host_region[0x2d0] = 1
        rec['host_pointers'] = {'X': hex(X), 'X2': hex(X2), 'delta': 0x2d0}
        for gi, g in enumerate(groups):
            send = g['transfers'][0]; h = parse_frame_header(send)
            bi = struct.unpack_from('<I', send, 0x124)[0] if len(send) >= 0x128 else None
            g['body_index'] = bi
            struct.pack_into('<I', send, 4, S_new)
            struct.pack_into('<I', send, 0x18, (req_base + gi) & 0xffffffff)
            if bi == 16: struct.pack_into('<Q', send, 0x188, X)
            elif bi == 17: struct.pack_into('<Q', send, 0x188, X2)
            elif bi == 20: struct.pack_into('<Q', send, 0x180, X2)
            p = send.find(b'\xe0\x09\x00\x44')
            if p >= 0:
                if p + 8 <= len(send): struct.pack_into('<I', send, p + 4, S_new)
                if p + 0x1c <= len(send): struct.pack_into('<I', send, p + 0x18, nested_msg)
            g['replay_msg'] = (req_base + gi) & 0xffffffff
            for ti, t in enumerate(g['transfers']):
                (outdir / 'sent' / ('g%02d_t%d.bin' % (gi, ti))).write_bytes(bytes(t))
        # clear stale recv flags
        for sl in range(7):
            fo = 0x5a218 + sl * 0x40
            if r8(fo):
                rec.setdefault('stale_flags_cleared', []).append(sl); w8(fo, 0)
        seq_val = r32(0x5a050)
        first_dma = True; transfer_idx = 0
        replies_out = []
        rlog = open(outdir / 'p1_replies.jsonl', 'w')
        def wait_reply(gi, expect):
            deadline = time.time() + 15.0
            last_seen = None
            while time.time() < deadline:
                hdr_bytes = read_proxy_mem(pid, slots[('recv', 0)]['va'], 0x200, outdir)
                h = parse_frame_header(hdr_bytes)
                if h and h['session'] == S_new and h['msg_id'] == expect:
                    last_seen = h
                    needed = h['total_len'] + 256
                    # Wait briefly for body completion if card is still writing (proxy may have cleared flag already).
                    time.sleep(0.05)
                    out = b''; rem = needed; chunks = []
                    for sl in range(7):
                        if rem <= 0: break
                        take = min(rem, 262144)
                        chunk = read_proxy_mem(pid, slots[('recv', sl)]['va'], take, outdir)
                        chunks.append({'slot': sl, 'bytes': take, 'sha256': hashlib.sha256(chunk).hexdigest()})
                        out += chunk; rem -= take
                    for sl in range(7):
                        fo = 0x5a218 + sl * 0x40
                        if r8(fo): w8(fo, 0)
                    return out[:needed], chunks, h
                time.sleep(0.02)
            raise RuntimeError('timeout waiting reply group=%d expect_msg=%d last_seen=%r' % (gi, expect, last_seen))
        for gi, g in enumerate(groups):
            for ti, t in enumerate(g['transfers']):
                size = len(t); buf[0:size] = bytes(t)
                w8(0x5a058, 2); w32(0x5a030, 262144); w32(0x5a030, size)
                t_send = time.time_ns(); xfer(fd, dma_addr, size)
                seq_val = (seq_val + 1) & 0xffffffff
                w32(0x5a048, size); w32(0x5a050, seq_val); w8(0x5a058, 1)
                # Reference proxy polls send0.flag until the card clears it before reusing the entry.
                t_wait = time.time(); flag_clear = None
                while time.time() - t_wait < 2.0:
                    if r8(0x5a058) == 0:
                        flag_clear = round(time.time() - t_wait, 6); break
                    time.sleep(0.001)
                if flag_clear is None:
                    raise RuntimeError('send0 flag did not clear after transfer %d (group %d t%d)' %
                                       (transfer_idx, gi, ti))
                replies_out.append({'event': 'sent', 't_ns': t_send, 'group': gi, 'transfer_in_group': ti,
                                    'transfer_idx': transfer_idx, 'size': size, 'seq_counter': seq_val,
                                    'send_flag_clear_s': flag_clear})
                transfer_idx += 1; first_dma = False
            if g['total_len'] != 0:
                expect = (reply_base + gi) & 0xffffffff
                data, chunks, h = wait_reply(gi, expect)
                (outdir / 'replies' / ('group_%02d.bin' % gi)).write_bytes(data)
                bhdr = None
                if len(data) >= 0x140:
                    bhdr = {'b24': struct.unpack_from('<I', data, 0x124)[0]}
                ok = (h['session'] == S_new and h['msg_id'] == expect and bhdr is not None and bhdr['b24'] == gi + 1)
                rrec = {'event': 'reply', 'group': gi, 'expected_reply_msg': expect, 'reply_session': h['session'],
                        'reply_msg': h['msg_id'], 'total_len': h['total_len'], 'slice_len': h['slice_len'],
                        'assembled_bytes': len(data), 'chunks': chunks, 'body': bhdr, 'assoc_ok': bool(ok),
                        'sha256': hashlib.sha256(data).hexdigest()}
                replies_out.append(rrec); rlog.write(json.dumps(rrec) + '\n'); rlog.flush()
                if not ok: raise RuntimeError('reply association mismatch group=%d: %r' % (gi, rrec))
            else:
                time.sleep(0.2)
                rrec = {'event': 'no_reply_final', 'group': gi}
                replies_out.append(rrec); rlog.write(json.dumps(rrec) + '\n'); rlog.flush()
        rlog.close()
        out_reply_file = outdir / 'replies' / 'group_19.bin'
        out_reply = out_reply_file.read_bytes()
        q_expected = np_quantized_output(Path(args.reference) / 'traced_rt_output0.npy')
        q_obs = out_reply[0x200:0x600]
        out_ok = (len(out_reply) >= 0x600 and q_obs == q_expected and fnv_oracle(q_obs) == ORACLE)
        rec['output'] = {'group': 19, 'reply_file': 'replies/group_19.bin', 'offset_in_reply': 0x200,
                         'bytes': len(q_obs), 'fnv1a64_custom_seed': '0x%016x' % fnv_oracle(q_obs),
                         'expected_q_sha256': hashlib.sha256(q_expected).hexdigest(),
                         'observed_q_sha256': hashlib.sha256(q_obs).hexdigest(),
                         'byte_equal_expected_q': q_obs == q_expected, 'oracle_match': fnv_oracle(q_obs) == ORACLE}
        (outdir / 'output_int8.bin').write_bytes(q_obs)
        rec['sent_events'] = replies_out
        nrep = sum(1 for x in replies_out if x.get('event') == 'reply')
        nassoc = sum(1 for x in replies_out if x.get('event') == 'reply' and x.get('assoc_ok'))
        rec['gates'] = {'G1a': bool(nrep == 23 and nassoc == 23), 'G2a': bool(out_ok),
                        'note': 'G1a/G2a only; host buffers still owned by vendor proxy; not G1/G2'}
        rec['status'] = 'P1_PASS' if (nrep == 23 and nassoc == 23 and out_ok) else 'P1_FAIL'
    except Exception as e:
        rec['error'] = repr(e); rec['status'] = 'P1_ERROR'
    finally:
        try:
            if bar is not None:
                # best-effort cleanup without disturbing header state: clear recv flags only
                try:
                    for sl in range(7):
                        fo = 0x5a218 + sl * 0x40
                        if bar[fo]: bar[fo] = 0
                except Exception: pass
                bar.close()
        except Exception: pass
        try:
            if fd is not None: os.close(fd)
        except Exception: pass
        try:
            if host_region is not None: host_region.close()
        except Exception: pass
    # post-health runs even after replay error
    try:
        rec['health_post'] = ONB.health_check(str(outdir), 'post')
        rec['gates']['health_post'] = bool(rec['health_post'].get('ok'))
        if not rec['health_post'].get('ok') and rec['status'] == 'P1_PASS':
            rec['status'] = 'HEALTH_POST_FAIL'
    except SystemExit as e:
        rec['health_error'] = str(e); rec['gates']['health_post'] = False
        if rec['status'] == 'P1_PASS': rec['status'] = 'HEALTH_POST_FAIL'
        else: rec['status'] = 'P1_ERROR_HEALTH_FAIL'
    rec['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    (outdir / 'p1.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({'status': rec['status'], 'error': rec.get('error'), 'gates': rec.get('gates'),
                      'replay_ids': rec.get('replay_ids'), 'output': rec.get('output'),
                      'health_pre': rec.get('health_pre', {}).get('ok'),
                      'health_post': rec.get('health_post', {}).get('ok'),
                      'health_error': rec.get('health_error')}, indent=1))
    return 0 if rec['status'] == 'P1_PASS' else 1

if __name__ == '__main__':
    raise SystemExit(main())
