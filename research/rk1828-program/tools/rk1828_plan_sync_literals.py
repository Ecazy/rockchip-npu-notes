#!/usr/bin/env python3
"""Post-process a trace-derived plan so its literal values agree with its slot bindings.

Why: a plan expresses pointer words as `src{slot, addend}` plus a literal `value`.
The emitter resolves the slot, but its self-check and any external reader compare the
literal, so a stale or vendor-sentinel literal (including the negative ones that show up
inside vector bursts) silently disagrees with what the program writes. Bursts carry no
per-word `src`, so the vendor sentinel has to be translated here."""
import argparse, json
from pathlib import Path

DEFAULT_OURS = 'io_addr0=0x2220000,io_addr1=0x3330000,io_addr2=0x7770000,const_addr=0x1110000,internal_addr=0x4440000'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ours', default=DEFAULT_OURS)
    ap.add_argument('--vendor', default='io0=0x4440000,const=0x2220000,io1=0x5550000,internal=0x6660000,io2=0x7770000')
    a = ap.parse_args()
    ours = {k: int(v, 16) for k, v in (p.split('=') for p in a.ours.split(','))}
    vend = {k: int(v, 16) for k, v in (p.split('=') for p in a.vendor.split(','))}
    pairs = [('io_addr0', vend['io0'], ours['io_addr0']),
             ('io_addr1', vend['io1'], ours['io_addr1']),
             ('io_addr2', vend['io2'], ours['io_addr2']),
             ('const_addr', vend['const'], ours['const_addr']),
             ('internal_addr', vend['internal'], ours['internal_addr'])]
    plan = json.load(open(a.plan))
    stats = {'scalar': 0, 'burst': 0}
    for e in plan['trace']:
        if e.get('kind') == 'w':
            s = e.get('src')
            if s and s.get('slot') in ours:
                e['value'] = ours[s['slot']] + (s.get('addend') or 0)
                stats['scalar'] += 1
        elif e.get('kind') in ('v', 'v16', 'v8'):
            for i, w in enumerate(e['words']):
                for slot, vb, ob in pairs:
                    if vb <= w < vb + 0x04000000:
                        e['words'][i] = ob + (w - vb)
                        stats['burst'] += 1
                        break
    Path(a.out).write_text(json.dumps(plan, indent=1), encoding='utf-8')
    print('sync_literals: %d scalar values, %d burst words -> %s' % (stats['scalar'], stats['burst'], a.out))


if __name__ == '__main__':
    main()