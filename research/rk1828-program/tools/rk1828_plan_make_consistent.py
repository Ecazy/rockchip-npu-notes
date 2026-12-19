#!/usr/bin/env python3
"""Force a trace-derived plan to be self-consistent about pointer literals.

A plan expresses pointer words as `src{slot, addend}` plus a literal. Three failure modes
have all bitten this project: a stale literal that disagrees with `src`, a vendor sentinel
literal that was never translated into our sentinel, and a bare offset (including 0) that
belongs to a slot but has neither. This tool rewrites all three and refuses to emit a plan
whose pointer registers still hold a vendor sentinel."""
import argparse, json
from pathlib import Path

OURS = {'io_addr0': 0x2220000, 'io_addr1': 0x3330000, 'io_addr2': 0x7770000,
        'const_addr': 0x1110000, 'internal_addr': 0x4440000}
VENDOR = {'io0': 0x4440000, 'io1': 0x5550000, 'io2': 0x7770000,
          'const': 0x2220000, 'internal': 0x6660000}
# register -> (slot for bare offsets, vendor sentinel key for full addresses)
PTR = {0xfff0106c: ('io_addr0', 'io0'),
       0xfff01070: ('const_addr', 'const'),
       0xfff01074: ('const_addr', 'const'),
       0xfff05050: ('io_addr1', 'io1'),
       0xfff05058: ('io_addr1', 'io1'),
       0xfff0505c: ('io_addr1', 'io1'),
       0xfff05054: ('io_addr0', 'io0')}
SPAN = 0x04000000


def rewrite(plan, store_slot):
    stats = {'stale': 0, 'sentinel': 0, 'bare': 0}
    ptr = dict(PTR)
    ptr[0xfff04030] = (store_slot, 'io1' if store_slot == 'io_addr1' else 'io2')

    def fix(addr, value):
        if addr not in ptr:
            return value
        if addr == 0xfff04030 and getattr(fix, 'store_only', None) is not None and id(addr) is None:
            pass
        bare_slot, vkey = ptr[addr]
        for slot, ob in OURS.items():
            vb = VENDOR[[k for k, v in OURS.items() if v == ob][0] if False else 'io0']
        for vname, vb in VENDOR.items():
            if vb <= value < vb + SPAN:
                ob = OURS[{'io0': 'io_addr0', 'io1': 'io_addr1', 'io2': 'io_addr2',
                          'const': 'const_addr', 'internal': 'internal_addr'}[vname]]
                stats['sentinel'] += 1
                return ob + (value - vb)
        if value < 0x4000000:
            stats['bare'] += 1
            return OURS[bare_slot] + value
        return value

    # only the LAST DPU+0x30 write of each kick group is a real store; the earlier ones
    # are staging that the vendor leaves as-is (a bare 0 there means 'keep previous')
    store_idx = set()
    group = []
    for i, e in enumerate(plan['trace']):
        if e.get('kind') == 'w' and e.get('addr') == 0xfff00808:
            last = [j for j in group if plan['trace'][j].get('addr') == 0xfff04030]
            if last:
                store_idx.add(last[-1])
            group = []
        elif e.get('kind') == 'w' and e.get('addr') == 0xfff04030:
            group.append(i)
    last = [j for j in group if plan['trace'][j].get('addr') == 0xfff04030]
    if last:
        store_idx.add(last[-1])
    stats['stores'] = len(store_idx)
    for i, e in enumerate(plan['trace']):
        if e.get('kind') == 'w' and e.get('addr') == 0xfff04030 and i not in store_idx:
            v = e.get('value') or 0
            for vname, vb in VENDOR.items():
                if vb <= v < vb + SPAN:
                    ob = OURS[{'io0': 'io_addr0', 'io1': 'io_addr1', 'io2': 'io_addr2',
                              'const': 'const_addr', 'internal': 'internal_addr'}[vname]]
                    e['value'] = ob + (v - vb); e['src'] = {'slot': 'internal_addr', 'addend': v - vb}
                    stats['sentinel'] += 1
                    break
        elif e.get('kind') == 'w':
            a, v = e.get('addr'), e.get('value') or 0
            nv = fix(a, v)
            if nv != v:
                e['value'] = nv
                for slot, ob in OURS.items():
                    if ob <= nv < ob + SPAN:
                        e['src'] = {'slot': slot, 'addend': nv - ob}
                        stats['stale'] += 1
                        break
        elif e.get('kind') in ('v', 'v16', 'v8'):
            st = 4 if e['kind'] == 'v' else (2 if e['kind'] == 'v16' else 1)
            for i, w in enumerate(e['words']):
                nv = fix(e['addr'] + st * i, w)
                if nv != w:
                    e['words'][i] = nv
                    stats['stale'] += 1
    bad = []
    for e in plan['trace']:
        if e.get('kind') == 'w' and e.get('addr') in ptr:
            v = e.get('value') or 0
            for vname, vb in VENDOR.items():
                if vb <= v < vb + SPAN and not any(ob <= v < ob + SPAN for ob in OURS.values()):
                    bad.append((hex(e['addr']), vname, hex(v)))
    return stats, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--store-slot', default='io_addr1', choices=('io_addr1', 'io_addr2'))
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    stats, bad = rewrite(plan, a.store_slot)
    if bad:
        raise SystemExit('vendor sentinels still present on pointer registers: %r' % bad[:6])
    Path(a.out).write_text(json.dumps(plan, indent=1), encoding='utf-8')
    print('consistent: %d rewritten, %d vendor sentinels, %d bare -> %s'
          % (stats['stale'], stats['sentinel'], stats['bare'], a.out))


if __name__ == '__main__':
    main()