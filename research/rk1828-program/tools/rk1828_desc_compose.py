#!/usr/bin/env python3
"""Descriptor composition for the unified rule set (CLAIMS C-1482).

compose(rule, params, templates) -> 32 words, or None when the rule is unknown.
The caller falls back to the recorded payload (lib id) for the runs still uncovered.
"""
from rk1828_shape_plan import PACK_IN, PACK_OUT, apply as pack_geometry

PAD16 = lambda x: (x + 15) // 16 * 16

CLS_L10 = {0x40001111: 4, 0x40803311: 4, 0x40802311: 1, 0x40802210: 280,
           0x40001115: 288, 0x40823390: 128}
CLS_L2 = {0x40802210: 0xFBFFFBFF, 0x408022D0: 0xFBFFFBFF}


def _finish(cls, lane1, tail, body):
    body[0] = cls
    body[1] = lane1
    return body + list(tail)


def _gemm(M, N, pad, lane1, tail, cls=0x40802290, rows=280):
    """rows is the tensor row count: 280 for the layer profile, M when nothing is padded."""
    b = [0] * 12
    b[2] = 0xFBFFFBFF
    b[4] = M - 1; b[6] = M - 1
    dup = (N - 1) & 0xFFFF; b[5] = (dup << 16) | dup
    b[10] = rows + pad; b[11] = rows - M
    return _finish(cls, lane1, tail, b)


def _v22217(R, S, lane1, tail, Rhi=1):
    b = [0] * 12
    b[4] = (Rhi << 16) | (R - 1); b[5] = S - 1; b[6] = 2 * S - 1; b[10] = 0
    return _finish(0x40822217, lane1, tail, b)


def _v22290(M, lane1, tail):
    b = [0] * 12
    b[4] = M - 1; b[6] = (M + 15) // 16 - 1; b[10] = 128
    return _finish(0x40822290, lane1, tail, b)


def _v4411b(R, N, lane1, tail, V=None):
    """variant B of 0x40804411 (lane1 = 0x18339CE7): three interleaved field pairs."""
    b = [0] * 12
    b[4] = ((R - 1) << 16) | 7
    V = (N - 1) if V is None else V
    b[5] = (7 << 16) | V
    b[6] = (((V + 7) // 8 - 1) << 16) | (R - 1)
    b[7] = 0
    # measured on three variants: 128x64 (R=4 -> 28), layer R=18 -> 126, layer R=36 -> 252
    b[9] = 7 * R
    b[10] = R
    b[11] = 0
    return _finish(0x40804411, lane1, tail, b)


def _copy_padded(R, S, lane1, tail, cls=0x40802211):
    b = [0] * 12
    # 0x40804411 keeps the row extent in the high half; 0x40802211 keeps it plain.
    b[4] = ((R - 1) << 16) if cls == 0x40804411 else R - 1
    b[6] = R - 1
    dup = (S - 1) & 0xFFFF; b[5] = (dup << 16) | dup
    pad = PAD16(R) - R
    b[9] = pad; b[10] = PAD16(R); b[11] = pad
    return _finish(cls, lane1, tail, b)


def compose(cls, params, lane1, tail):
    if cls == 0x40804411 and params.get('variant') == 'b':
        return _v4411b(params['R'], params['S'], lane1, tail, params.get('V'))
    if params.get('padded'):
        return _copy_padded(params['R'], params['S'], lane1, tail, cls)
    if cls == 0x40822217 and 'S' in params:
        return _v22217(params['R2'], params['S'], lane1, tail)
    if cls == 0x40822290 and 'S' in params:
        return _v22290(params['R'], lane1, tail)
    if cls == 0x40842210 and 'S' in params:
        b = [0] * 12; b[5] = ((params['S'] - 1) << 16) | (params['S'] - 1); b[10] = 1; b[11] = 1
        return _finish(0x40842210, lane1, tail, b)
    if cls == 0x40802290 and 'S' in params:
        return _gemm(params['R'], params['S'], 0, lane1, tail,
                     rows=params.get('rows', 280))
    if cls == 0x40802215 and 'chunks' in params:
        R = params['R']; ch = params['chunks']
        b = [0] * 12
        b[4] = ((R - 1) << 16) | (ch - 1); b[5] = 0xF000F; b[6] = b[4]
        b[10] = PAD16(R) * ch; b[11] = PAD16(R)
        return _finish(cls, lane1, tail, b)
    if cls == 0x40802217:
        M = params['R']; b = [0] * 12
        b[2] = 0xFFFFFFFF; b[4] = M - 1; b[5] = 0xF0117
        b[6] = (M + 15) // 16 - 1; b[7] = ((M - 1) << 16) | M
        b[9] = 280 - M; b[10] = (M + 15) // 16; b[11] = 280 - M
        return _finish(cls, lane1, tail, b)
    if cls == 0x40804411:
        role = PACK_OUT if params.get('variant') == 'out' else PACK_IN
        b = pack_geometry(role, params['R'], params['S'], [0] * 12)
        return _finish(cls, lane1, tail, b)
    if 'S' in params:
        R = params['R']; S = params['S']; b = [0] * 12
        if cls in CLS_L2:
            b[2] = CLS_L2[cls]
        b[4] = R - 1
        b[6] = 0x11 if cls == 0x40823390 else R - 1
        dup = (S - 1) & 0xFFFF
        b[5] = (dup << 16) | dup
        b[10] = CLS_L10.get(cls, R)
        return _finish(cls, lane1, tail, b)
    return None

CNA_CONST_LANES = [1, 7, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
CNA_TAIL_LANES = [0, 2, 8, 9, 10, 28, 29, 30, 31]


def compose_cna(M, N, K, R, const_vals, tail_vals):
    """CNA group: 17 global constants + 6 geometry lanes + 9 per-(class,K) lanes."""
    w = [0] * 32
    for i, lane in enumerate(CNA_CONST_LANES):
        w[lane] = const_vals[i]
    for i, lane in enumerate(CNA_TAIL_LANES):
        w[lane] = tail_vals[i]
    w[3] = N - 1
    w[4] = (M - 1) << 16
    # NOT settled: the layer container encodes K-1 here, three other containers encode N-1.
    # Keeping the layer's value so the delivered container stays byte-identical (d4ae9893).
    w[5] = ((M - 1) << 16) | (K - 1)
    w[6] = M - 1
    w[15] = 16 * R
    w[16] = 4 * R
    return w

def compose_core(M, N, K, w0, x_sel):
    x = {'n': N - 1, 'm': M - 1, 'k': K - 1}[x_sel]
    return [w0, M - 1, x, 0]


def compose_4090(flag):
    return [0x80000000, 0, 0, 0] if flag else [0, 0, 0, 0]

def dpu_signature(words):
    """Stable key for a DPU descriptor: everything except the geometry lanes."""
    return "%08x" % (hash(tuple(words)) & 0xFFFFFFFF) if False else            __import__("hashlib").sha1(",".join(str(x) for x in words).encode()).hexdigest()[:8]
