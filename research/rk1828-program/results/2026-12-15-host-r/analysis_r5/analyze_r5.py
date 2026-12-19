import json, zlib, struct, hashlib, os, collections
from pathlib import Path
import numpy as np
WIN = Path(__file__).resolve().parents[1]
OUT = WIN / 'analysis_r5'
OUT.mkdir(exist_ok=True)

def fnv_oracle(b):
    h = 0x14650fb0739d0383
    for x in b:
        h = ((h ^ x) * 0x100000001b3) & ((1 << 64) - 1)
    return h

def load_snap(run, rec):
    raw = zlib.decompress((run / rec['data_file']).read_bytes())
    off = 0; bufs = {}
    for b in rec['buffers']:
        sz = b['size']; bufs[(b['kind'], b['index'])] = raw[off:off + sz]; off += sz
    return bufs

def parse_hdr(b, off=0):
    if b[off:off+4] != b'SEND' or len(b) < off + 0x40:
        return None
    return {
        'session': struct.unpack_from('<I', b, off + 4)[0],
        'magic': '0x%x' % struct.unpack_from('<I', b, off + 8)[0],
        'total_len': struct.unpack_from('<I', b, off + 0xc)[0],
        'rec_magic': '0x%x' % struct.unpack_from('<I', b, off + 0x14)[0],
        'msg_id': struct.unpack_from('<I', b, off + 0x18)[0],
        'slice_len': struct.unpack_from('<I', b, off + 0x24)[0],
    }

def analyze_run(tag):
    run = WIN / tag
    idx = [json.loads(l) for l in open(run / 'buffers/index.jsonl')]
    good = [r for r in idx if r.get('ok')]
    bad = [r for r in idx if not r.get('ok')]
    snaps = {r['seq']: (r, load_snap(run, r)) for r in good}
    # output q from traced npy
    npy = run / 'traced_rt_output0.npy'
    if not npy.exists(): npy = run / 'rt_output0.npy'
    a = np.load(npy)
    q = np.clip(np.round(a.astype(np.float64) / 0.14192) - 55, -128, 127).astype(np.int8).tobytes() + b'\0' * 24
    qfnv = fnv_oracle(q)
    output_obs = []
    for seq in sorted(snaps):
        rec, bufs = snaps[seq]
        for (kind, i), b in bufs.items():
            p = b.find(q)
            if p >= 0:
                output_obs.append({'snapshot': seq, 'reason': rec['reason'], 'buffer': [kind, i], 'offset': p})
    # replies at flag_set_read snapshots (dedupe by msg_id)
    replies = []; seen = set()
    for seq in sorted(snaps):
        rec, bufs = snaps[seq]
        if not rec['reason'].startswith('recv_flag_set_read'):
            continue
        slot = rec['extra']['recv_idx']
        b = bufs[('recv', slot)]
        h = parse_hdr(b)
        if not h or h['msg_id'] in seen:
            continue
        seen.add(h['msg_id'])
        # find used_len event(s) after this snapshot
        used_events = []
        for sq in range(seq + 1, min(seq + 12, max(snaps) + 1)):
            if sq in snaps and snaps[sq][0]['reason'].startswith('recv_used_len'):
                ex = snaps[sq][0]['extra']
                used_events.append({'slot': ex['recv_idx'], 'value': ex['value'], 'snapshot': sq})
                if ex['recv_idx'] == slot and used_events:
                    # first used_len for same slot is enough for small replies; large may have more
                    pass
                if len(used_events) >= 2:
                    break
        # body fields at 0x100
        body = b[0x100:0x100 + h['total_len']]
        b24 = struct.unpack_from('<I', b, 0x124)[0] if len(b) >= 0x128 else None
        b34 = struct.unpack_from('<I', b, 0x134)[0] if len(b) >= 0x138 else None
        b38 = struct.unpack_from('<I', b, 0x138)[0] if len(b) >= 0x13c else None
        has_q = b.find(q) >= 0
        replies.append({'reply_msg_id': h['msg_id'], 'session': h['session'],
                        'frame': h, 'slot': slot, 'body_index_b24': b24,
                        'body_b34': b34, 'body_b38': b38,
                        'used_len_events': used_events,
                        'body_head32': body[:32].hex(),
                        'has_output_tensor_q': has_q,
                        'output_tensor_offset_in_buffer': b.find(q) if has_q else None})
    # request payloads if present
    reqs = {}
    for i in [json.loads(l) for l in open(run / 'gdb_ioctl.jsonl')]:
        if i.get('cmd') == '0x40205020' and i.get('payload', {}).get('path'):
            b = (run / i['payload']['path']).read_bytes()
            h = parse_hdr(b)
            if h:
                h2 = dict(h); h2['payload_file'] = i['payload']['path']; h2['transfer_size'] = len(b)
                b24 = struct.unpack_from('<I', b, 0x124)[0] if len(b) >= 0x128 else None
                b34 = struct.unpack_from('<I', b, 0x134)[0] if len(b) >= 0x138 else None
                h2['body_index_b24'] = b24; h2['body_b34'] = b34
                reqs[h['msg_id']] = h2
    return {'tag': tag, 'snapshot_good': len(good), 'snapshot_bad': len(bad),
            'bad_snapshots': [{'reason': r['reason'], 'error': r.get('error'), 'extra': r.get('extra')} for r in bad],
            'replies': replies, 'requests': reqs,
            'output_q_len': len(q), 'output_q_fnv1a64_custom_seed': '0x%016x' % qfnv,
            'output_observations': output_obs, 'npy': str(npy.relative_to(run))}

cold = analyze_run('cold-r5-2')
steady = analyze_run('steady-r5-4')
# relation verification cold: session 0 -> request msg == reply msg; steady: request msg = reply msg + session
cold_rel = []
for r in cold['replies']:
    rm = r['reply_msg_id']; sess = r['session']
    cold_rel.append({'reply_msg': rm, 'session': sess, 'expected_request_msg': rm + sess,
                     'body_index': r['body_index_b24'], 'reply_total': r['frame']['total_len'],
                     'reply_slice': r['frame']['slice_len'], 'slot': r['slot'], 'used_len_events': r['used_len_events'],
                     'has_output': r['has_output_tensor_q'], 'output_offset': r['output_tensor_offset_in_buffer']})
steady_rel = []
for r in steady['replies']:
    rm = r['reply_msg_id']; sess = r['session']
    steady_rel.append({'reply_msg': rm, 'session': sess, 'expected_request_msg': rm + sess,
                       'body_index': r['body_index_b24'], 'reply_total': r['frame']['total_len'],
                       'reply_slice': r['frame']['slice_len'], 'slot': r['slot'], 'used_len_events': r['used_len_events'],
                       'has_output': r['has_output_tensor_q'], 'output_offset': r['output_tensor_offset_in_buffer']})
# R5c pointer evidence
r5c = []
for tag, root in [('cold-2', WIN / 'cold-2'), ('cold-3', WIN / 'cold-3'), ('steady-r5-4', WIN / 'steady-r5-4')]:
    frames = {}
    for i in [json.loads(l) for l in open(root / 'gdb_ioctl.jsonl')]:
        if i.get('cmd') == '0x40205020' and i.get('payload', {}).get('path'):
            b = (root / i['payload']['path']).read_bytes()
            if b[:4] != b'SEND' or len(b) < 0x1a0: continue
            bi = struct.unpack_from('<I', b, 0x124)[0] if len(b) >= 0x128 else None
            if bi in (16, 17, 20):
                off = 0x188 if bi in (16, 17) else 0x180
                frames[bi] = {'request_seq': i['seq'], 'frame_msg_id': struct.unpack_from('<I', b, 0x18)[0],
                              'body_index': bi, 'offset_hex': hex(off),
                              'qword_hex': '0x%016x' % struct.unpack_from('<Q', b, off)[0],
                              'frame_size': len(b)}
    r5c.append({'run': tag, 'frames': frames})

# R5b cold page graph
run = WIN / 'cold-r5-2'
ps = json.load(open(run / 'page_summary.json'))
pstats = [json.loads(l) for l in open(run / 'page_stats.jsonl')]
full = [json.loads(l) for l in open(run / 'gdb_full_pages.jsonl')]
bar = [json.loads(l) for l in open(run / 'gdb_bar.jsonl')]
ios = [json.loads(l) for l in open(run / 'gdb_ioctl.jsonl')]
idx = [json.loads(l) for l in open(run / 'buffers/index.jsonl')]
# first DMA real ioctl time: take snapshot before_first_dma t_ns or first DMA ioctl t_ns
t_before_first = next(r['t_ns'] for r in idx if r.get('ok') and r.get('reason') == 'first_dma_ioctl')
create_bar = [b for b in bar if b['t_ns'] < t_before_first]
after_bar = [b for b in bar if b['t_ns'] >= t_before_first]
# create writes by page/pc; bar has bar_offset hex string
create_writes = [b for b in create_bar if not (b['pc'] == '0x451dce' and b['bar_offset'].endswith('0') is False)]  # keep all for counts below
create_writes_all = []
for b in create_bar:
    # decode using analyze_r logic minimal: use insn/regs impossible here; use known pc heuristics
    create_writes_all.append(b)
# page-level created accesses from bar_offset high page
def page_of_bar(b):
    off = int(b['bar_offset'], 16)
    return hex(off & ~0xfff)
bar_pages_create = collections.Counter(page_of_bar(b) for b in create_bar)
bar_pages_all = collections.Counter(page_of_bar(b) for b in bar)
# bar write counts by pc (use analyzer? decode direction not in raw; compute using insn mnemonic? use pc known)
# Reuse analyze_r.py decode? load module
import sys
sys.path.insert(0, str(WIN / 'analysis'))
import analyze_r as A
bar_dec_full = []
for b in bar:
    d = A.decode_bar(b, 0x706bfd9fd000)
    if d: bar_dec_full.append(d)
create_dec = [d for d in bar_dec_full if d['t_ns'] < t_before_first]
after_dec = [d for d in bar_dec_full if d['t_ns'] >= t_before_first]
def summarize(rs):
    return {'accesses': len(rs),
            'pages': dict(collections.Counter(hex(int(d['offset']) & ~0xfff) for d in rs)),
            'writes': sum(1 for d in rs if d['direction'] == 'W'),
            'reads': sum(1 for d in rs if d['direction'] == 'R'),
            'write_pcs': {'%s@%s' % (pc, off): n for (pc, off), n in collections.Counter((d['pc'], hex(int(d['offset']) & ~0xfff)) for d in rs if d['direction'] == 'W').most_common(15)}}
# RAISE/OBJ_INFO moments
key_io = []
for i in ios:
    if i['cmd'] in ('0x40045014', '0x40045012', '0x40205020') and (i['cmd'] != '0x40205020' or i['seq'] <= 41):
        key_io.append({'seq': i['seq'], 't_ns': i['t_ns'], 'cmd': i['cmd'], 'dma': i.get('dma')})
def bar_between(t0, t1):
    rs = [d for d in bar_dec_full if t0 <= d['t_ns'] < t1]
    return summarize(rs)
# RAISE windows: 0.5s before/after? use exact ioctl seq37/38 timestamps +/- 100ms and from first RAISE to first DMA
nis = {i['seq']: i for i in ios}
windows = {}
if 37 in nis and 38 in nis:
    t37 = nis[37]['t_ns']; t38 = nis[38]['t_ns']
    windows['OBJ_INFO_SYNC_2_+-100ms'] = bar_between(nis[2]['t_ns']-100_000_000, nis[2]['t_ns']+100_000_000)
    windows['RAISE_37_+-100ms'] = bar_between(t37-100_000_000, t37+100_000_000)
    windows['RAISE_38_+-100ms'] = bar_between(t38-100_000_000, t38+100_000_000)
    windows['RAISE38_to_first_DMA'] = bar_between(t38, t_before_first)
# snapshot buffer mapping from first good with buffers
slotmap = None
for r in idx:
    if r.get('ok') and 'buffers' in r:
        slotmap = [{'kind': b['kind'], 'index': b['index'], 'phy': b['phy'], 'va': b['va']} for b in r['buffers']]
        break
# full pages summary
full_summary = {
    'accesses': len(full),
    'pages': {'%s@%s' % (k, p): n for (k, p), n in collections.Counter((r['range_kind'], r['page']) for r in full).items()},
    'pcs': dict(collections.Counter(r['pc'] for r in full)),
    'widths': dict(collections.Counter(r['width'] for r in full)),
    'directions': dict(collections.Counter(r['direction'] for r in full)),
    'first_offsets': [(r['seq'], r['range_offset'], r['pc'], r['direction'], r['width']) for r in full[:20]],
}
page_graph = {'ranges': ps['ranges'], 'range_summary': dict(collections.Counter(r['kind'] for r in ps['ranges'])),
              'pages_seen_note': 'page_summary pages_seen includes pre-seeded watch pages; actual accessed pages from logs below',
              'page_stats_events': pstats,
              'create_written_pages_from_summary': [hex(x) for x in ps['written_pages']],
              'bar_decode_create': summarize(create_dec),
              'bar_decode_after_first_dma': summarize(after_dec),
              'bar_decode_all': summarize(bar_dec_full),
              'bar_pages_all': dict(bar_pages_all),
              'full_pages_summary': full_summary,
              'buffer_slot_map': slotmap,
              'windows_around_ioctls': windows,
              'key_ioctls': key_io,
              'notes': {'59000_accesses': sum(1 for d in bar_dec_full if 0x59000 <= int(d['offset']) < 0x5a000),
                        'obj_info_58000_writes': 'in watched page; driver RAISE static writes kernel obj_info fields not captured by user-page trap',
                        'driver_source': 'pcie-rkep.c rkep_ep_raise_irq_user_obj sets obj_info->irq_type_ep/irq_user_data_ep and calls rkep_ep_raise_elbi_irq (PCI config write); OBJ_INFO_SYNC only pci_read_config_dword/log'},
              }

json.dump({'cold': cold_rel, 'steady': steady_rel,
           'cold_meta': {'snapshot_good': cold['snapshot_good'], 'snapshot_bad': cold['snapshot_bad'], 'bad_snapshots': cold['bad_snapshots'], 'output_q_fnv': cold['output_q_fnv1a64_custom_seed'], 'output_observations': cold['output_observations'], 'requests_payloads_found': len(cold['requests'])},
           'steady_meta': {'snapshot_good': steady['snapshot_good'], 'snapshot_bad': steady['snapshot_bad'], 'output_q_fnv': steady['output_q_fnv1a64_custom_seed'], 'output_observations': steady['output_observations'], 'requests_payloads_found': len(steady['requests']), 'requests': steady['requests']}},
          open(OUT / 'replies.json', 'w'), indent=1)
json.dump({'output_tensor': {'mode': 'INT8 output[0] shape [1,1000], aligned 1024', 'buffer_slot': 'recv0 (phy 0xfffc0000)', 'buffer_offset_hex': '0x200', 'body_offset_hex': '0x100 (reply body starts at buffer +0x100)', 'bytes': 1024, 'payload_bytes': '1000 valid + 24 zero pad', 'checksum': '0x15ad8318e64ce586', 'fnv_initial_seed': '0x14650fb0739d0383', 'fnv_prime': '0x100000001b3', 'verification_code': 'rknn3_model_test main+0x1cd0..0x1ce5 (0x45f0..0x4631)', 'cold_output_reply_msg': 19, 'steady_output_reply_msg': 38835, 'output_observation_snapshots_cold': cold['output_observations'][:5]}}, open(OUT / 'output_checksum.json', 'w'), indent=1)
json.dump(r5c, open(OUT / 'r5c_pointer_evidence.json', 'w'), indent=1)
json.dump(page_graph, open(OUT / 'page_graph_cold.json', 'w'), indent=1)
print('wrote', OUT)
print('cold replies', len(cold_rel), 'steady replies', len(steady_rel), 'cold bad', cold['snapshot_bad'])
print('output q cold fnv', cold['output_q_fnv1a64_custom_seed'], 'steady', steady['output_q_fnv1a64_custom_seed'])
print('r5c', json.dumps(r5c, indent=1)[:1200])
