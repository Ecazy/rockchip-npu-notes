#!/usr/bin/env python3
"""Convert a vendor reference trace into a minimal, slot-relative plan.

Why: gen_config's expanded plans carry template residue (vector-burst expansion,
the 28-word RDMA block, the tail sentinel pair). Those are harmless at oc<=16 but
make the DPU hang above it (C-271). This tool takes the vendor's own register
write set, rewrites pointer words into our slot form, and leaves everything else
exactly as the vendor wrote it."""
import argparse, json
from pathlib import Path

def flatten(trace):
    out = []
    for e in trace:
        if e['kind'] == 'w':
            out.append(('w', e['addr'], e['value']))
        elif e['kind'] in ('v', 'v16', 'v8'):
            st = 4 if e['kind'] == 'v' else (2 if e['kind'] == 'v16' else 1)
            for i, wd in enumerate(e['words']):
                out.append(('w', e['addr'] + st * i, wd))
        elif e['kind'] == 'poll':
            out.append(('poll', None, None))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', required=True)
    ap.add_argument('--seed-plan', required=True, help='plan JSON supplying top-level metadata')
    ap.add_argument('--out', required=True)
    ap.add_argument('--vendor-sentinel', default='io0=0x4440000,const=0x2220000,io1=0x5550000,internal=0x6660000')
    ap.add_argument('--by-base', action='store_true',
                    help='classify pointer values by the largest sentinel base that fits '
                         '(see the comment in conv(); worse on device for the 576-wide GEMMs)')
    ap.add_argument('--strict-sentinels', action='store_true',
                      help='use nearest-base pointer mapping (default: legacy io1/internal split)')
    ap.add_argument('--our-sentinel', default='io_addr0=0x2220000,const_addr=0x1110000,io_addr1=0x3330000,internal_addr=0x4440000')
    a = ap.parse_args()
    vs = dict((k, int(v, 16)) for k, v in (p.split('=') for p in a.vendor_sentinel.split(',')))
    os_ = dict((k, int(v, 16)) for k, v in (p.split('=') for p in a.our_sentinel.split(',')))

    pairs = [('io_addr0', vs['io0']), ('const_addr', vs['const']),
             ('io_addr1', vs['io1']), ('internal_addr', vs['internal'])]
    if 'io2' in vs:
        pairs.append(('io_addr2', vs['io2']))

    # The vendor keeps every buffer on ONE ladder: the sentinels are spaced by exactly
    # 0x1110000 (const -2, io0 0, io1 +1, internal +2, io2 +3), and a pointer is
    # "io0 + n*0x1110000 + addend".  Addends reach 37 MB -- larger than the spacing -- which is
    # why comparing values (or picking the nearest base) is ambiguous: the nq plan has 14
    # pointer writes that each fall inside several value ranges at once
    # (results/2026-12-05-layer-restore 28.2).  Decomposing by the stride first is exact.
    STRIDE = 0x1110000

    def by_ladder(val):
        d = val - vs['io0']
        n = int(round(d / float(STRIDE)))
        rem = d - n * STRIDE
        if not (0 <= rem < STRIDE):
            return None
        for slot, base0 in pairs:
            if int(round((base0 - vs['io0']) / float(STRIDE))) == n:
                return slot, rem
        return None

    def by_base(val):
        """Pick the slot whose base is the largest one that still fits under val.

        A bare `val >= io1` test misreads io0/const-based pointers as internal
        (seen on the 576-channel elementwise model, where the store pointer is io0).
        """
        best = None
        for slot, base0 in pairs:
            off = val - base0
            if 0 <= off < 0x04000000 and (best is None or base0 > best[1]):
                best = (slot, base0, off)
        if best is None:
            return None
        return best[0], best[2]

    def conv(addr, val):
        if addr == 0xfff0106c:
            # The conv INPUT pointer is not always io0: in a chained plan the second and
            # later convs read an internal buffer written by the previous instance.  Forcing
            # io_addr0 turns that into sentinel arithmetic (io0 + 0x2222400 == internal+0x2400
            # only while the runtime base equals the sentinel), which silently lands in empty
            # memory on device (C-603, C-611).  --by-base classifies it like any other pointer.
            if a.by_base:
                got = by_base(val)
                if got is not None:
                    return got
            return 'io_addr0', val - vs['io0']
        if addr in (0xfff01070, 0xfff01074):
            return 'const_addr', val - vs['const']
        # elementwise programs carry the second operand in RDMA+0x50/0x58/0x5c, not only +0x54;
        if addr in (0xfff04030, 0xfff05050, 0xfff05054, 0xfff05058, 0xfff0505c):
            # --by-base classifies the pointer by the largest sentinel base that fits under it.
            # TRIED AND REJECTED as a default: with internal (0x6660000) above io1 (0x5550000)
            # it re-labels the internal pointers correctly, yet five rebuilt containers then
            # got WORSE on device (nq diff 65 661 -> 96 622, ndown/ngate/nup produced NaN),
            # so the base rule is not the whole story.  Kept as an option, default unchanged.
            if a.by_base:
                return by_base(val)
            # default: stride-ladder decomposition (exact, see by_ladder above)
            got = by_ladder(val)
            if got is not None:
                return got
            if val >= vs['io1']:
                return 'io_addr1', val - vs['io1']
            return 'internal_addr', val - vs['internal']
        return None

    ref = json.load(open(a.trace))
    seq = flatten(ref['trace'])
    trace = []
    stats = {'words': 0, 'mapped': 0, 'polls': 0}
    # Preserve the vendor's write GROUPING: a flattened plan (one 'w' per word) cannot be
    # emitted as vector bursts, and the containers built that way are exactly the ones that
    # misbehave on device (nq's middle 224-channel output chunk stays zero).  Vector events keep
    # their word list; per-word pointer words carry an optional 'srcs' entry so the emitter can
    # split the burst into literal runs plus staged scalar stores.
    for e in ref['trace']:
        kind = e['kind']
        if kind == 'poll':
            trace.append({'kind': 'poll'}); stats['polls'] += 1; continue
        if kind == 'r':
            continue
        if kind == 'w':
            stats['words'] += 1
            addr, val = e['addr'], e['value']
            c = conv(addr, val)
            if c:
                slot, ad = c
                trace.append({'kind': 'w', 'addr': addr, 'value': os_[slot] + ad,
                              'src': {'slot': slot, 'addend': ad}})
                stats['mapped'] += 1
            else:
                trace.append({'kind': 'w', 'addr': addr, 'value': val})
            continue
        # vector event
        step = 4 if kind == 'v' else (2 if kind == 'v16' else 1)
        words = list(e['words'])
        srcs = []
        for i, w in enumerate(words):
            c = conv(e['addr'] + step * i, w)
            if c:
                slot, ad = c
                srcs.append({'slot': slot, 'addend': ad})
                words[i] = os_[slot] + ad
                stats['mapped'] += 1
            else:
                srcs.append(None)
        stats['words'] += len(words)
        # Keep the burst as ONE event and carry the per-word srcs.  The emitter materialises the
        # whole burst in a RAM scratch and writes it with a single vector store, so a descriptor
        # that a later (burst-less) instance inherits is never left half-updated -- that was the
        # 1536-wide failure (README 35.3).
        out = {'kind': kind, 'addr': e['addr'], 'words': words}
        if any(s is not None for s in srcs):
            out['srcs'] = srcs
        trace.append(out)
    seed = json.load(open(a.seed_plan))
    seed['trace'] = trace
    seed.setdefault('rewrite', {})
    seed['rewrite']['minimized_from'] = a.trace
    seed['rewrite']['stats'] = stats
    Path(a.out).write_text(json.dumps(seed, indent=1), encoding='utf-8')
    print('minimal plan: %d words, %d pointer words mapped, %d poll marks -> %s'
          % (stats['words'], stats['mapped'], stats['polls'], a.out))

if __name__ == '__main__':
    main()