#!/usr/bin/env python3
"""Offline pre-registration v1.1 for the RK1828 generation line (S0/S1/S2).

No device call and no vendor compile of S0/S1/S2.  The only vendor bytes touched are
already-archived containers used as *constant evidence*; the generator itself may read
prereg.json/specs/tools only.
"""
import sys, glob, json, math, hashlib, os, collections
sys.path.insert(0, 'tools')
from rk1828_compiler_probe import static_table

OUT = 'results/2026-12-14-generate-prereg'
PAD4 = lambda x: (x + 3) // 4 * 4
PAD16 = lambda x: (x + 15) // 16 * 16
DUP = lambda v: ((v & 0xffff) << 16) | (v & 0xffff)

# ---------------------------------------------------------------- vendor MatMul inventory
inv = collections.defaultdict(list)
for p in glob.glob('**/*.rknn', recursive=True):
    try:
        t = static_table(p)
    except Exception:
        continue
    s = {x['kind']: x['words'] for x in t['slots']}
    cna, core, dpu1 = s.get('CNA'), s.get('CORE'), s.get('DPU1')
    if not cna or cna[0] != 0x2222 or not core or not dpu1 or dpu1[0] != 0x40802290:
        continue
    K = (cna[5] & 0xffff) + 1
    Mp = core[1] + 1
    N = (dpu1[5] & 0xffff) + 1
    n = (cna[8] & 0xffff) // 512
    inv[(Mp, K, N)].append({'path': p, 'n': n, 'w8': '0x%08x' % cna[8], 'w9': '0x%08x' % cna[9]})
inv = {k: v for k, v in sorted(inv.items())}
M_seen = sorted({k[0] for k in inv})
targets = {'S0': (192, 128, 96), 'S1_draft_100': (100, 64, 64), 'S1_92': (92, 64, 64), 'S2': (528, 864, 576)}
blind = {}
for name, sh in targets.items():
    blind[name] = {'shape': sh, 'exact_present': sh in inv, 'paths': inv.get(sh, [])[:5]}
for m in (92, 76, 116, 52, 192, 528):
    blind['M%d_anyK' % m] = {'M_present_in_any_shape': m in M_seen,
                             'shapes': [list(k) for k in inv if k[0] == m][:10]}
blind['candidates_M_mod8eq4_not_seen'] = [m for m in range(4, 300, 8) if m not in M_seen][:30]
inventory = {
    'scope': 'MatMul only; first-pass geometry (M_pass, K, N) from 172 parseable vendor MatMul tables',
    'scanned_containers_with_matmul_first_table': sum(len(v) for v in inv.values()),
    'unique_first_pass_shapes': len(inv),
    'shapes': {'%d,%d,%d' % k: v for k, v in inv.items()},
    'notes': [
        'The 2227 unparsed .rknn files are non-MatMul/legacy/broken containers; the exact target triples are absent from the parsed set.',
        'S1=(100,64,64) is present in tmp/compiler-probe/containers/R100.rknn and tmp/config-sem/cache/M100.rknn/M100b.rknn; it is contaminated and rejected.',
    ],
}
json.dump(inventory, open(os.path.join(OUT, 'vendor-matmul-inventory.json'), 'w'), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- shapes and sizes
def shape_numbers(name, M, K, N):
    pad4, pad16 = PAD4(M), PAD16(M)
    A = 2 * pad16 * K
    x = 2 * M * K
    O = 2 * M * N
    internal = A + max(x, O)          # main: x at A (vendor-relative layout)
    compact = O + max(A, O)           # fallback: x at O, scratch = A
    wp = 2 * K * N
    return dict(name=name, M=M, K=K, N=N, pad4=pad4, pad16=pad16, tail=(pad4 % 8 == 4),
                A=A, x=x, O=O, internal=internal, internal_compact=compact,
                weight_payload=wp, weight_size=512 + wp,
                plan_in=A, plan_out=O, n_if_single=math.ceil(M * K / 16384))

def passes_C1714(M, K):
    B = 32768 * (6 - math.ceil(K / 1024))
    mmax = max(1, B // K)
    ps, rem = [], M
    while rem > 0:
        ps.append(min(mmax, rem)); rem -= ps[-1]
    return B, mmax, ps

S0 = shape_numbers('S0', 192, 128, 96)
S1 = shape_numbers('S1', 92, 64, 64)
S2 = shape_numbers('S2', 528, 864, 576)
for sh in (S0, S1, S2):
    sh['split_B'], sh['split_Mmax'], sh['passes'] = passes_C1714(sh['M'], sh['K'])
S2['fallback_passes'] = [176, 176, 176]

# split recomputation table (all known vendor observations + C-1714 limits)
split_rows = [
    {'K': 1536, 'M': 280, 'observed': [85, 85, 85, 25], 'source': 'MatMul-280x1536 and layer0 down'},
    {'K': 576, 'M': 280, 'observed': [280], 'source': 'MatMul-280x576 (single pass)'},
    {'K': 64, 'M': 128, 'observed': [128], 'source': 'MatMul-128x64 (single pass)'},
    {'K': 128, 'M': 512, 'observed': [512], 'source': '512x576x128 (single pass; no split)'},
    {'K': 1536, 'M': 85, 'observed': [85], 'source': '85x576x1536 (single pass)'},
    {'K': 864, 'M': 528, 'observed': None, 'source': 'NO MatMul vendor sample; K=864 exists only in Add-128x864',
     'predicted': [189, 189, 150]},
]
for r in split_rows:
    B, mmax, ps = passes_C1714(r['M'], r['K'])
    r.update({'B': B, 'M_max': mmax, 'predicted': ps})
    r['match'] = (r['observed'] == ps) if r['observed'] is not None else 'extrapolation'
# C-1714 observed M_max limits
limits = []
for K, obs in [(576, 284), (1024, 160), (2048, 64), (4096, 16), (5120, 6)]:
    B = 32768 * (6 - math.ceil(K / 1024)); mmax = B // K
    limits.append({'K': K, 'B': B, 'M_max_formula': mmax, 'M_max_observed': obs, 'match': mmax == obs})
split_table = {'rows': split_rows, 'c1714_limits': limits,
               'uncovered': ['C-1714 is a compiler resource-budget policy, not a hardware physical limit',
                             'FP16 and 16-aligned K in the registered discrete range only; no extrapolation beyond',
                             'K-axis splitting is not certified',
                             'K=864 is a model extrapolation; the Add-128x864 container is not MatMul evidence']}

# vendor formula checks
vendor = json.load(open('results/2026-12-13-container-scheme/schema.json'))
vmm = {c['container']: c for c in vendor if c['container'].startswith('MatMul-')}
checks = []
for nm, M, K, N in [('MatMul-128x64', 128, 64, 64), ('MatMul-280x576', 280, 576, 576), ('MatMul-280x1536', 280, 1536, 1536)]:
    d = vmm[nm]['declaration']; A = 2 * PAD16(M) * K; O = 2 * M * N
    checks.append({'container': nm, 'internal_declared': d['internal_size'], 'A_plus_O': A + O,
                   'weight_declared': d['weight_size'], '512_plus_2KN': 512 + 2 * K * N,
                   'ok': d['internal_size'] == A + O and d['weight_size'] == 512 + 2 * K * N})
B, mmax, ps = passes_C1714(280, 1536)
checks.append({'container': 'MatMul-280x1536 split C-1714', 'B': B, 'Mmax': mmax, 'passes': ps,
               'expected': [85, 85, 85, 25], 'ok': ps == [85, 85, 85, 25]})
assert all(c['ok'] for c in checks), checks
assert S0['internal'] == 98304 and S0['internal_compact'] == 86016 and S0['weight_size'] == 25088
assert S1['internal'] == 24064 and S1['internal_compact'] == 24064 and S1['weight_size'] == 8704
assert S2['internal'] == 1824768 and S2['internal_compact'] == 1520640 and S2['weight_size'] == 995840
assert S2['passes'] == [189, 189, 150] and S2['fallback_passes'] == [176, 176, 176]

# layer0 weight payload chain (non-square proof)
node_map = json.load(open('results/2026-12-13-container-scheme/layer0-node-map.json'))
const = {}
for a in node_map['anchors']:
    for p in a.get('pointers', []):
        if p[1] == 'const_addr':
            const.setdefault(p[2], a['node'])
chain = [(512, 'R 64x64', 64, 64), (8704, 'down 1536x576', 1536, 576),
         (1778176, 'gate 576x1536', 576, 1536), (3547648, 'k 576x192', 576, 192),
         (3768832, 'o 576x576', 576, 576), (4432384, 'q 576x576', 576, 576),
         (5095936, 'up 576x1536', 576, 1536), (6865408, 'v 576x192', 576, 192)]
weight_chain = []
for i, (off, lab, K, N) in enumerate(chain):
    nxt = chain[i + 1][0] if i + 1 < len(chain) else None
    payload = 2 * K * N
    weight_chain.append({'const_offset': off, 'label': lab, 'K': K, 'N': N,
                         'payload': payload, 'next_const': nxt,
                         'next_equals_off_plus_payload': (nxt == off + payload) if nxt else None})
assert all(c['next_equals_off_plus_payload'] in (True, None) for c in weight_chain)

# copyout chunking (C-1532)
def chunks(M, N):
    elems = M * N; out = []; i = 0
    while elems:
        c = min(65536, elems)
        out.append({'io_addend': i * 131072, 'elements': c,
                    'w5_dup': '0x%08x' % DUP(c - 1), 'rdma_w6': '0x%04x' % (c - 1)})
        elems -= c; i += 1
    return out
copyouts = {k: chunks(v['M'], v['N']) for k, v in [('S0', S0), ('S1', S1), ('S2', S2)]}
assert len(copyouts['S0']) == 1 and len(copyouts['S1']) == 1 and len(copyouts['S2']) == 5
assert [c['elements'] for c in copyouts['S2']] == [65536] * 4 + [41984]

# ---------------------------------------------------------------- derived words
def load_words(M, K):
    return {'dma2d_w4': (M - 1) << 16, 'dma2d_w5': DUP(max(K, 32) // 2 - 1),
            'dma2d_w6': M - 1, 'dma2d_w10': M,
            'rdma_w4': (M - 1) << 16, 'rdma_w6': K // 2 - 1, 'rdma_w7': K // 16 - 1,
            'rdma_w8': (-((M - 1) * (K // 16))) & 0xffffffff}
def cna_core(Mp, Mfull, K, N):
    n = math.ceil(Mp * K / 16384)
    return {'CNA_w3': N - 1, 'CNA_w4': (Mp - 1) << 16, 'CNA_w5': ((Mp - 1) << 16) | (K - 1),
            'CNA_w6': Mp - 1, 'CNA_w8': 0x18000000 | (512 * n),
            'CNA_w9': (257 * n) << 16, 'CNA_w15': 16 * Mfull, 'CNA_w16': 4 * Mfull,
            'CORE_w1': Mp - 1, 'CORE_w2': K - 1, 'n': n}
def gemm_words(Mp, Mfull, N):
    return {'gemm_w4': Mp - 1, 'gemm_w5': DUP(N - 1), 'gemm_w6': Mp - 1,
            'gemm_w10': Mfull, 'gemm_w11': Mfull - Mp}
def reorder_words(M, N):
    R = N // 16
    return {'reorder_w4': ((R - 1) << 16) | 7, 'reorder_w5': (7 << 16) | (M - 1),
            'reorder_w6': ((((M - 1 + 7) // 8) - 1) << 16) | (R - 1),
            'reorder_w9': 7 * R, 'reorder_w10': R, 'reorder_w11': 0, 'R_panels': R}
enc = lambda d: {k: (('0x%08x' % v) if isinstance(v, int) else v) for k, v in d.items()}
derived = {
    'S0': {'load': enc(load_words(S0['M'], S0['K'])), 'cna_core': enc(cna_core(S0['M'], S0['M'], S0['K'], S0['N'])),
           'gemm': enc(gemm_words(S0['M'], S0['M'], S0['N'])), 'reorder': enc(reorder_words(S0['M'], S0['N'])),
           'copyout': copyouts['S0']},
    'S1': {'load': enc(load_words(S1['M'], S1['K'])), 'cna_core': enc(cna_core(S1['M'], S1['M'], S1['K'], S1['N'])),
           'gemm': enc(gemm_words(S1['M'], S1['M'], S1['N'])), 'reorder': enc(reorder_words(S1['M'], S1['N'])),
           'copyout': copyouts['S1'],
           'tail_descriptor_constants': {'class': '0x40804411', 'mode': '0x38318c63',
                                         'w4': '0x00030003', 'w5': '0x00070007', 'w6': '0x00000003',
                                         'w9': '0x0000000c', 'w10': '0x00000004'}},
}
ps = S2['passes']; cum = 0; pdesc = []
for i, Mp in enumerate(ps):
    pdesc.append({'pass': i, 'M_pass': Mp, 'cum_rows': cum, 'x_base_add': S2['A'] + cum * 32,
                  'out_base_add': cum * 32, 'cna_core': enc(cna_core(Mp, S2['M'], S2['K'], S2['N'])),
                  'gemm': enc(gemm_words(Mp, S2['M'], S2['N']))})
    cum += Mp
derived['S2'] = {'load': enc(load_words(S2['M'], S2['K'])), 'passes': pdesc,
                 'reorder': enc(reorder_words(S2['M'], S2['N'])), 'copyout': copyouts['S2'],
                 'fallback_passes': S2['fallback_passes']}
# reorder formula check
rw_ok = []
for nm2, M, N in [('MatMul-128x64', 128, 64), ('MatMul-280x576', 280, 576), ('MatMul-280x1536', 280, 1536)]:
    got = None
    for s in vmm[nm2]['submissions']:
        for g in s['groups']:
            if g['class'] == 0x40804411 and g['mode'] == 0x18339ce7:
                got = g['words']
    exp = reorder_words(M, N)
    rw_ok.append({'container': nm2, 'w4': hex(got[4]), 'w5': hex(got[5]), 'w6': hex(got[6]),
                  'w9': hex(got[9]), 'w10': hex(got[10]), 'w11': hex(got[11]),
                  'formula_ok': got[4] == exp['reorder_w4'] and got[5] == exp['reorder_w5'] and got[6] == exp['reorder_w6']
                                and got[9] == exp['reorder_w9'] and got[10] == exp['reorder_w10'] and got[11] == exp['reorder_w11']})
assert all(r['formula_ok'] for r in rw_ok), rw_ok
# gemm w11 check
g11 = []
for s in vmm['MatMul-280x1536']['submissions']:
    cn = [g for g in s['groups'] if g['class'] == 0x2222]
    gm = [g for g in s['groups'] if g['class'] == 0x40802290]
    if cn and gm:
        Mp = cn[0]['words'][6] + 1; w11 = gm[0]['words'][11]
        g11.append({'M_pass': Mp, 'w11': hex(w11), 'Mfull-Mpass': hex(280 - Mp), 'ok': w11 == 280 - Mp})
assert all(x['ok'] for x in g11), g11

# ---------------------------------------------------------------- constants manifest
C = {}
def add(cls, mode, lanes, value, c_ids, level, note, scope):
    C.setdefault('%#010x/%#010x' % (cls, mode), []).append(
        {'lanes': lanes, 'value': value, 'c_ids': c_ids, 'level': level, 'note': note, 'scope': scope})

MATMUL = 'plain MatMul (no additive/const operand); MatMul CNA family'
IOCOPY = 'simple 1-D io copyout: source internal, dest io_addr1, RDMA 0x220005 w2=1'
LOAD = 'linear load f8000000 (io -> internal) of plain MatMul'
REORDER = 'internal block reorder 18339ce7 of plain MatMul'
add(0x00002222, 0x01010201, [0], '0x00002222', ['G0', 'C-1780', 'C-1781'], '(B)', 'engine class word', MATMUL)
add(0x00002222, 0x01010201, [1], '0x01010201', ['G1', 'C-1780', 'C-1781', 'C-1789 J2'], '(A) value/(C) bits', 'CNA gemm mode; bit meaning (C)', MATMUL)
add(0x00002222, 0x01010201, [2], '0x0000ffff', ['G16', 'C-1780'], '(B)', 'MatMul family; ReduceMean uses 0x8 -> fail-closed outside MatMul', MATMUL)
add(0x00002222, 0x01010201, [7, 10, 11, 13, 14, 28, 29, 30, 31], '0', ['G16/G9', 'C-1780', 'C-1781'], '(B)', 'template; w10 gemm-family 0 (G9)', MATMUL)
add(0x00002222, 0x01010201, [12], '0x10000000', ['G16', 'C-1780'], '(B)', 'template constant', MATMUL)
add(0x00002222, 0x01010201, list(range(17, 27)), '0', ['G16', 'C-1780'], '(B)', 'template constants', MATMUL)
add(0x00002222, 0x01010201, [27], '0x00070000', ['G16', 'C-1780'], '(B)', 'template constant', MATMUL)
add(0x10200200, 0x0, [0], '0x10200200', ['G0', 'C-1780', 'C-1781'], '(B)', 'CORE class word', MATMUL)
add(0x10200200, 0x0, [3], '0', ['G16', 'C-1780'], '(B)', 'template', MATMUL)
for cls, mode in [(0x40802290, 0xf8000000), (0x40802211, 0xf8000000), (0x40804411, 0xf8000000)]:
    scope = MATMUL if cls == 0x40802290 else (IOCOPY if cls == 0x40802211 else LOAD)
    add(cls, mode, [0], '0x%08x' % cls, ['G0', 'C-1780', 'C-1781'], '(B)', 'engine class word', scope)
    add(cls, mode, [1], '0x%08x' % mode, ['G1a', 'C-1782 E8', 'C-1783 S1', 'C-1787 G3', 'C-1789 J2'], '(A) value/(C) bits', 'mode word', scope)
    add(cls, mode, [12], '0x00000001', ['G16', 'C-1780'], '(B)', 'template constant', scope)
    add(cls, mode, [16], '0x0090001f', ['G11', 'C-1781'], '(B)', 'ALU passthrough hi', scope)
    add(cls, mode, [17], '0x0000001f', ['G11', 'C-1781'], '(B)', 'ALU passthrough', scope)
    add(cls, mode, [20], '0x0000301f', ['G16', 'C-1780', 'G12'], '(B)', 'plain MatMul/default ALU operand', scope)
    add(cls, mode, [21, 22], '0x00000001', ['G16', 'C-1780'], '(B)', 'template constants', scope)
    add(cls, mode, [24], '0x80000000', ['G16', 'C-1780'], '(B)', 'template constant', scope)
    add(cls, mode, [25], '0x7fffffff', ['G16', 'C-1780'], '(B)', 'template constant', scope)
    add(cls, mode, [26], '0x80000000', ['G16', 'C-1780'], '(B)', 'template constant', scope)
    add(cls, mode, [27], '0x7fffffff', ['G16', 'C-1780'], '(B)', 'template constant', scope)
    add(cls, mode, [28], '0x000f0500', ['G16', 'C-1780', 'C-1788 H3'], '(B); w28 (A-惰性)', 'template constant; w28 exception inactive', scope)
add(0x40802290, 0xf8000000, [2], '0xfbfffbff', ['G16', 'C-1780'], '(B)', 'template constant', MATMUL)
add(0x40802290, 0xf8000000, [3, 7, 8, 9, 13, 14, 15, 18, 19, 23, 30, 31], '0', ['G16', 'C-1780'], '(B)', 'template zeros', MATMUL)
add(0x40802290, 0xf8000000, [29], '0xffffffff', ['G16', 'C-1780'], '(B)', 'template constant (gemm class)', MATMUL)
add(0x40804411, 0xf8000000, [2, 3, 7, 8, 9, 11, 13, 14, 15, 18, 19, 23, 29, 30, 31], '0', ['G16', 'C-1780'], '(B)', 'template zeros', LOAD)
add(0x40804411, 0x18339ce7, [0], '0x40804411', ['G0', 'C-1780', 'C-1781'], '(B)', 'engine class word', REORDER)
add(0x40804411, 0x18339ce7, [1], '0x18339ce7', ['G1d', 'C-1789 J1-C', 'C-1790 K2', 'C-1791 L1/L2/L3'], '(A)', 'internal block reorder mode', REORDER)
add(0x40804411, 0x18339ce7, [2, 3, 7, 8, 11, 13, 14, 15, 18, 19, 23, 29, 30, 31], '0', ['G16', 'C-1780'], '(B)', 'template zeros', REORDER)
add(0x40804411, 0x18339ce7, [12], '0x00000001', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [16], '0x0090001f', ['G11', 'C-1781'], '(B)', 'ALU passthrough hi', REORDER)
add(0x40804411, 0x18339ce7, [17], '0x0000001f', ['G11', 'C-1781'], '(B)', 'ALU passthrough', REORDER)
add(0x40804411, 0x18339ce7, [20], '0x0000301f', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [21, 22], '0x00000001', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [24], '0x80000000', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [25], '0x7fffffff', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [26], '0x80000000', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [27], '0x7fffffff', ['G16', 'C-1780'], '(B)', 'template', REORDER)
add(0x40804411, 0x18339ce7, [28], '0x000f0500', ['G16', 'C-1780', 'C-1788 H3'], '(B); w28 (A-惰性)', 'template', REORDER)
add(0x40802211, 0xf8000000, [2, 3, 4, 6, 7, 8, 9, 11, 13, 14, 15, 18, 19, 23, 29, 30, 31], '0', ['G16', 'C-1780'], '(B)', 'template zeros', IOCOPY)
add(0x40802211, 0xf8000000, [10], '0x00000001', ['G16', 'C-1780'], '(B)', 'simple 1-D copy; internal/ALU copies use M', IOCOPY)
add(0x00440005, 0x800, [0], '0x00440005', ['G0', 'C-1780', 'C-1781'], '(B)', 'RDMA class', LOAD)
add(0x00440005, 0x800, [1], '0x00000800', ['G1c/G1g', 'C-1781 §3.3'], '(B)', 'default 2-D/1-D move selector', LOAD)
add(0x00440005, 0x800, [2], '0x00000001', ['G16', 'C-1780'], '(B)', 'template', LOAD)
add(0x00440005, 0x800, [3], '0x00000800', ['G16', 'C-1780'], '(B)', 'template', LOAD)
add(0x00440005, 0x800, [5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], '0', ['G16', 'C-1780'], '(B)', 'template zeros', LOAD)
add(0x00220005, 0x800, [0], '0x00220005', ['G0', 'C-1780', 'C-1781'], '(B)', 'RDMA copy class', IOCOPY)
add(0x00220005, 0x800, [1], '0x00000800', ['G1c/G1g', 'C-1781 §3.3'], '(B)', 'default 1-D copy selector', IOCOPY)
add(0x00220005, 0x800, [2], '0x00000001', ['G16', 'C-1780'], '(B)', 'simple 1-D copy; chained copies differ -> fail-closed', IOCOPY)
add(0x00220005, 0x800, [3], '0x00000800', ['G16', 'C-1780'], '(B)', 'template', IOCOPY)
add(0x00220005, 0x800, [4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], '0', ['G16', 'C-1780'], '(B)', 'template zeros', IOCOPY)
add(0x0, 0x0, list(range(0, 4)), '0', ['G16', 'C-1780'], '(B)', 'FLAG all-zero', 'FLAG of the same submissions')

# ---------------------------------------------------------------- constant evidence (non-square)
OPERATORS = [('MatMul-128x64', 128, 64, 64), ('MatMul-280x576', 280, 576, 576),
             ('MatMul-280x1536', 280, 1536, 1536)]
NON_SQUARE = [
    ('K128-96x128x96', 'tmp/oracle-map/K128/model.rknn', 96, 128, 96),
    ('N192-96x64x192', 'tmp/oracle-map/N192/model.rknn', 96, 64, 192),
    ('cont-96x64x96-n96', 'results/2026-12-11-oracle-fix96/containers/cont-96x64x96-n96.rknn', 128, 64, 96),
    ('512x576x128', 'results/2026-12-10-gemm-envelope/512x576x128/model.rknn', 512, 128, 576),
    ('280x1536x576', 'results/2026-12-10-gemm-envelope/280x1536x576/model.rknn', 280, 576, 1536),
    ('85x576x1536', 'results/2026-12-10-gemm-envelope/85x576x1536/model.rknn', 85, 1536, 576),
]
expected = {}
for key, ents in C.items():
    cls, mode = key.split('/'); cls, mode = int(cls, 16), int(mode, 16)
    d = {}
    for e in ents:
        val = e['value']
        if not (isinstance(val, int) or (isinstance(val, str) and val.startswith('0x'))):
            continue
        val = int(val, 16) if isinstance(val, str) else val
        for l in e['lanes']:
            d[l] = (val, e['c_ids'], e['level'], e['scope'])
    expected[(cls, mode)] = d
evidence = collections.defaultdict(list)
mismatch = []
# operators: use schema (the 280x1536 table has 16 slots and static_table cannot frame it)
schema = {c['container']: c for c in vendor}
for nm, M, K, N in OPERATORS:
    for s in schema[nm]['submissions']:
        for g in s['groups']:
            w = g['words']; key = (w[0], w[1] if len(w) > 1 else 0)
            if key not in expected: continue
            for l, (val, cids, lvl, scope) in expected[key].items():
                if l < len(w) and w[l] != val:
                    mismatch.append({'container': nm, 'cls': hex(key[0]), 'mode': hex(key[1]), 'lane': l,
                                     'got': hex(w[l]), 'expected': hex(val), 'c_ids': cids})
            evidence[key].append({'container': nm, 'M': M, 'K': K, 'N': N,
                                  'sha256': vmm[nm]['sha256']})
# non-square single-op containers
for name, path, M, K, N in NON_SQUARE:
    t = static_table(path)
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    for s in t['slots']:
        w = s['words']; key = (w[0], w[1] if len(w) > 1 else 0)
        if key not in expected: continue
        for l, (val, cids, lvl, scope) in expected[key].items():
            if l < len(w) and w[l] != val:
                mismatch.append({'container': name, 'cls': hex(key[0]), 'mode': hex(key[1]), 'lane': l,
                                 'got': hex(w[l]), 'expected': hex(val), 'c_ids': cids})
        evidence[key].append({'container': name, 'M': M, 'K': K, 'N': N, 'sha256': sha})
assert not mismatch, mismatch
constant_evidence = {}
for key, rows in evidence.items():
    Ms = sorted({r['M'] for r in rows}); Ks = sorted({r['K'] for r in rows}); Ns = sorted({r['N'] for r in rows})
    constant_evidence['%#010x/%#010x' % key] = {
        'geometries': [{'M': r['M'], 'K': r['K'], 'N': r['N'], 'container': r['container']} for r in rows],
        'M_values': Ms, 'K_values': Ks, 'N_values': Ns,
        'M_varies': len(Ms) >= 2, 'K_varies': len(Ks) >= 2, 'N_varies': len(Ns) >= 2,
        'admitted': len(Ms) >= 2 and len(Ks) >= 2 and len(Ns) >= 2,
    }
    assert constant_evidence['%#010x/%#010x' % key]['admitted'], (key, Ms, Ks, Ns)

# ---------------------------------------------------------------- layer0 role exceptions
tr = json.load(open('results/2026-12-08-layer0-relocation/trace.json'))['trace']
subs = json.load(open('results/2026-12-13-container-scheme/layer0-submissions.json'))
KICK = 0xfff00808
kidx = [i for i, x in enumerate(tr) if x['kind'] == 'w' and x['addr'] == KICK]
seg = {}; prev = -1
for j, ki in enumerate(kidx):
    seg[j] = [x for x in tr[prev + 1:ki] if x['kind'] == 'v']; prev = ki
anchors = {a['submission']: a['node'] for a in node_map['anchors']}
role_mismatch = []
for i, vs in seg.items():
    for v in vs:
        w = v['words']; key = (w[0], w[1] if len(w) > 1 else 0)
        if key not in expected: continue
        for l, (val, cids, lvl, scope) in expected[key].items():
            if l < len(w) and w[l] != val:
                role_mismatch.append({'submission': i, 'node': anchors.get(i), 'cls': hex(key[0]),
                                      'mode': hex(key[1]), 'lane': l, 'got': hex(w[l]),
                                      'expected': hex(val), 'scope': scope, 'c_ids': cids})
grouped = collections.defaultdict(list)
for r in role_mismatch:
    grouped[(r['cls'], r['mode'], r['lane'])].append(r)
role_exceptions = []
for (cls, mode, lane), rows in sorted(grouped.items()):
    role_exceptions.append({'cls': cls, 'mode': mode, 'lane': lane, 'examples': rows[:8],
                            'count': len(rows)})
# verify the non-square layer0 down reorder/copyout (sub 186/187) against the manifest
layer0_positive = []
for i in (186, 187):
    for v in seg.get(i, []):
        w = v['words']; key = (w[0], w[1] if len(w) > 1 else 0)
        if key not in expected: continue
        ok = all((l >= len(w)) or w[l] == val for l, (val, cids, lvl, scope) in expected[key].items())
        layer0_positive.append({'submission': i, 'node': 'down reorder/copy', 'cls': hex(key[0]),
                                'mode': hex(key[1]), 'ok': ok})
assert all(x['ok'] for x in layer0_positive), layer0_positive

# ---------------------------------------------------------------- tail constants + addend candidates
tail_rows = []
for name in ('M68', 'M100', 'M108'):
    t = static_table('tmp/config-sem/cache/%s.rknn' % name)
    for s in t['slots']:
        w = s['words']
        if len(w) > 1 and w[1] == 0x38318c63:
            tail_rows.append((name, w[4], w[5], w[6], w[9], w[10]))
assert len(tail_rows) == 3
assert len({(a, b, c, d, e) for _, a, b, c, d, e in tail_rows}) == 1
tail_constants = {'class': '0x40804411', 'mode': '0x38318c63',
                  'w4': '0x00030003', 'w5': '0x00070007', 'w6': '0x00000003',
                  'w9': '0x0000000c', 'w10': '0x00000004',
                  'c_ids': ['G1e', 'C-1789 J3'], 'level': '(B) field model/(C) function',
                  'evidence': 'vendor tail containers M=68,100,108 (identical words); mode never on device',
                  'coverage': 'M varies {68,100,108}; K=N=64 fixed, same as S1. S1 changes M only.',
                  'pointer_addends': 'not constant; see tail_addend_candidates'}
# tail addends extracted offline with compiler_probe.trace_container (no device)
tail_obs = {68: (16896, 2048), 100: (25088, 3072), 108: (27136, 3328)}
for M, (dst, src) in tail_obs.items():
    assert src == (M - 4) * 32
    assert dst == 2 * (2 * M * 64) - 512 == 4 * 64 * (M - 2)
S1_tail = {'src': (S1['M'] - 4) * 32, 'dst': 2 * (2 * S1['M'] * 64) - 512}
tail_addend_candidates = {
    'status': 'PRELIMINARY; to be frozen in v2 before the S1 window',
    'evidence': 'M=68/100/108 tail submissions, extracted with tools/rk1828_compiler_probe.trace_container',
    'src_formula': '(M-4)*32',
    'dst_formula': '2*O - 512 = 4*N*(M-2), N=64',
    'fit_3_of_3': True,
    'S1': {'M': 92, 'src': S1_tail['src'], 'dst': S1_tail['dst'], 'O': S1['O'], 'internal': S1['internal']},
    'note': 'S1 dst=23040 < 2O=23552 <= internal=24064; fits both main and compact layouts. E4 not needed unless v2 recheck contradicts the 3-point fit.',
}

# ---------------------------------------------------------------- layout
layout = {
    'main': {
        'rule': 'out [0,O); x at A; reorder dst at O; copyout source O; internal = A + max(x,O)',
        'S0': {'out': [0, S0['O']], 'x': [S0['A'], S0['A'] + S0['x']],
               'reorder_dst': [S0['O'], 2 * S0['O']], 'copyout_src': S0['O'], 'internal': S0['internal']},
        'S1': {'out': [0, S1['O']], 'x': [S1['A'], S1['A'] + S1['x']],
               'reorder_dst': [S1['O'], 2 * S1['O']], 'copyout_src': S1['O'], 'internal': S1['internal']},
        'S2': {'out': [0, S2['O']], 'x': [S2['A'], S2['A'] + S2['x']],
               'reorder_dst': [S2['O'], 2 * S2['O']], 'copyout_src_base': S2['O'], 'internal': S2['internal'],
               'passes': [{'p': i, 'x_base_add': p['x_base_add'], 'out_base_add': p['out_base_add']}
                          for i, p in enumerate(pdesc)]},
        'note': 'matches the vendor square layout (x at A); for K>N this is why internal grows to A+x',
    },
    'compact_fallback': {
        'rule': 'out [0,O); x at O; scratch [O,O+A); reorder dst O; copyout source O; internal = O + max(A,O)',
        'S0_internal': S0['internal_compact'], 'S1_internal': S1['internal_compact'], 'S2_internal': S2['internal_compact'],
        'note': 'only if the main layout fails numerically; it keeps the smaller A+O total but deviates from the vendor x base',
    },
}

fail_closed = [
    'CNA 0x2222/0x1010201 w2=0xffff only for the MatMul family; layer0 ReduceMean uses 0x8 -> fail-closed outside MatMul.',
    'gemm 0x40802290/f8000000 w20/w21=0x301f/1 only for plain MatMul; layer0 o/gate/down (const/add operand) use 0x2303c/0x800 or 0x325a/0x801 -> fail-closed if a const operand is present.',
    'copy 0x40802211/0x220005 w10=1, w16=0x90001f, w17=0x1f, w20=0x301f, w21=1, RDMA w2=1 only for simple io 1-D copyout; layer0 internal/ALU/chained copies differ -> fail-closed if the copy role is not io_addr1 + RDMA 0x220005 w2=1.',
    'load f8000000 / reorder 18339ce7 descriptors are role-specific; other dma2d modes (0x927bdef, 0x38318c63) have different parameter words -> fail-closed.',
    'tail 0x38318c63 constants are for the K=N=64 4-row load tail only (M=68/100/108); the 84x576x1536 copy-tail has different words -> do not reuse.',
]

selfcheck = {
    'internal_3_of_3': all(c.get('internal_declared') == c.get('A_plus_O') for c in checks if 'internal_declared' in c),
    'weight_3_of_3': all(c.get('weight_declared') == c.get('512_plus_2KN') for c in checks if 'weight_declared' in c),
    'split_280x1536_85_85_85_25': passes_C1714(280, 1536)[2] == [85, 85, 85, 25],
    'reorder_3_of_3': all(r['formula_ok'] for r in rw_ok),
    'gemm_w11_3_of_3': all(x['ok'] for x in g11),
    'weight_chain_7_of_7': sum(1 for c in weight_chain if c['next_equals_off_plus_payload'] is True) == 7,
    'constant_evidence_0_mismatch': not mismatch,
    'tail_fit_3_of_3': all(src == (M - 4) * 32 and dst == 2 * (2 * M * 64) - 512 for M, (dst, src) in tail_obs.items()),
}
prereg = {
    'status': 'OFFLINE PRE-REGISTRATION v1.1; no device; no vendor compiler run on S0/S1/S2',
    'revision': 'v1.1 (supersedes v1 draft; v1 was never committed)',
    'blind_rule': {'S0': blind['S0'], 'S1_draft_100': blind['S1_draft_100'], 'S1_92': blind['S1_92'],
                   'S2': blind['S2'], 'M192_seen_any': blind['M192_anyK'],
                   'M92_seen_any': blind['M92_anyK'], 'M528_seen_any': blind['M528_anyK'],
                   'note': 'exact triple is the blind unit; S0 is a new combination, S1=100 is rejected, S1=92 is unseen'},
    'shapes': {'S0': S0, 'S1': S1, 'S2': S2},
    'selfcheck': selfcheck,
    'split_recompute': split_table,
    'vendor_formula_checks': checks,
    'layer0_weight_chain': weight_chain,
    'copyout_chunks': copyouts,
    'derived_words': derived,
    'reorder_formula_check': rw_ok,
    'gemm_w11_check': g11,
    'constants': C,
    'constants_observed_in': [r[0] for r in OPERATORS] + [r[0] for r in NON_SQUARE],
    'constant_evidence': constant_evidence,
    'role_exceptions': role_exceptions,
    'layer0_positive_non_square': layer0_positive,
    'fail_closed_conditions': fail_closed,
    'tail_constants': tail_constants,
    'tail_addend_candidates': tail_addend_candidates,
    'layout': layout,
    'budget_and_failure_attribution': {
        'metric': 'C-1143 strict only: p99 <= 0.1% and #err>1% == 0; conditional 0.3%/tail 0.02% is informational, never used to pass',
        'budget': '4 device windows; <=6 config variants per shape; negative control in the same window',
        'S0_expected': 'aligned single-pass; if fails, suspect (B) constants/formulas or layout, not tail/split',
        'S2_expected': 'main split 189/189/150 (C-1714); residual risks: 189-row pass acceptance and 32 B/row panel stride at M_pass=189; fallback 176/176/176 (C-1715 supports non-vendor splits) only if main fails and the cause is pass size',
        'S1_expected': 'tail descriptor known; 3-point addend fit pending v2 freeze; E4 only if the fit is insufficient',
        'stop_rule': 'same failure 3x with no narrowing => stop and re-audit',
    },
    'device_window_order': [
        'Window 1: S0 only, positive 2x2 + negative control; hand an evidence package and wait for judgment.',
        'Window 2: S2 after S0 passes and is judged; main 189/189/150; 176/176/176 only as the pre-registered fallback if the main fails and the cause is pass size.',
        'Window 3: S1 after S2 is judged; tail addend fit must be frozen in v2 before this window.',
    ],
    'offline_prerequisites': {
        'v1.1': ['constant re-check on non-square MatMul containers (done; 0 mismatches)',
                 'layout main/compact swapped to vendor-relative main (done)',
                 'strict-only acceptance (done)',
                 'tail addends extracted from M=68/100/108 (done; preliminary fit, not frozen)'],
        'v2': ['freeze the S2 189-pass panel-stride/fallback recheck before the S2 window',
               'freeze the S1 tail addend fit before the S1 window',
               'E4 (M=116/196) only if the v2 tail fit is insufficient; after S0 window and before S1 window; not now'],
    },
}
json.dump(prereg, open(os.path.join(OUT, 'prereg.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps({'checks': checks, 'selfcheck': selfcheck, 'shapes': {'S0': S0, 'S1': S1, 'S2': S2},
                  'split_recompute': split_table, 'constant_evidence': constant_evidence,
                  'role_exception_groups': [(r['cls'], r['mode'], r['lane'], r['count']) for r in role_exceptions],
                  'layer0_positive': layer0_positive, 'tail_addend': tail_addend_candidates,
                  'blind': {k: v for k, v in blind.items() if k.startswith(('S0', 'S1', 'S2', 'M1', 'M9', 'M5'))}},
                 indent=1, ensure_ascii=False))
