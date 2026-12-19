
"""Offline audit: which MMIO writes come from our code vs the retained vendor prefix.

Usage: python3 tools/rk1828_write_audit.py --model X.rknn --our-code 0xa140 [--json out.json]

The emulator starts at the container's ENTRY (not at our code offset), so every write is
attributed by pc: pc < our_code  -> vendor prefix, pc >= our_code -> our program.
"""
import argparse, json, struct, sys, collections
sys.path.insert(0, 'tools')
import rk1828_emulate as emu, rk1828_retarget as rt

def audit(path, our_code, limit=3000000):
    d = open(path, 'rb').read()
    nnrv = d.find(b'NNRV')
    entry = struct.unpack_from('<I', d, nnrv + 8)[0]
    _, ins = rt.disassemble(path, 0, len(d))
    tab = {i['pc']: i for i in ins}
    e = emu.Emu(d, nnrv + entry, limit, tab)
    ours, vendor = [], []
    while e.steps < limit:
        pc = e.pc - nnrv
        n0 = len(e.trace)
        if not e.step():
            break
        if len(e.trace) > n0:
            ev = e.trace[-1]
            a = ev.get('addr') or 0
            if a >= 0xFFF00000:
                rec = None
                if ev['kind'] == 'w':
                    rec = (pc, a, int(ev.get('value') or 0))
                elif ev['kind'] == 'v':
                    rec = (pc, a, None)
                if rec:
                    (ours if pc >= our_code else vendor).append(rec)
    return dict(status=e.status, steps=e.steps, entry=entry, our_code=our_code,
                vendor_writes=len(vendor), our_writes=len(ours),
                vendor_addrs=dict(collections.Counter(hex(r[1]) for r in vendor).most_common(12)),
                our_addrs=dict(collections.Counter(hex(r[1]) for r in ours).most_common(12)),
                our_seq=[(hex(r[1]), hex(r[2]) if r[2] is not None else None) for r in ours[:40]])

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--our-code', required=True, type=lambda s: int(s, 0))
    ap.add_argument('--json')
    a = ap.parse_args()
    rep = audit(a.model, a.our_code)
    print('status=%s steps=%d entry=%#x our_code=%#x' % (rep['status'], rep['steps'], rep['entry'], rep['our_code']))
    print('vendor-prefix MMIO writes: %d | our MMIO writes: %d' % (rep['vendor_writes'], rep['our_writes']))
    print('our addresses:', rep['our_addrs'])
    if a.json:
        json.dump(rep, open(a.json, 'w'), indent=1)
        print('json ->', a.json)
