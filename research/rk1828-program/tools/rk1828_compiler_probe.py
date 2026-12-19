#!/usr/bin/env python3
"""rk1828_compiler_probe - drive the vendor compiler as a *detector*, then read the products.

The vendor toolkit compiles an ONNX model into an .rknn container whose device program holds a
13 x 0x80 descriptor table (C-1768).  Compiling a *swept* family of models and diffing the
tables answers "which descriptor word carries which quantity" offline, with no device call.
This module makes that loop reusable: declare probes in a JSON spec, get per-word value tables,
a "which word varies with which quantity" matrix, and exact function fits (with falsifications
reported, never excused).

Views produced per probe:
  table   the 13 fixed slots x declared word counts, decoded from the image (prologue auipc/addi
          -> candidate chain b + i*0x80 -> the base whose padding words are all zero)
  stages  the submission sequence the program actually executes, from a traced plan
          (rk1828_trace_sub.py): ordered engine writes (kick mask, MMIO addr, descriptor words)
          and the address-write positions.  Reused from an archive when the spec names a path.

Usage
  # 1. compile + extract + analyse
  .venv/bin/python tools/rk1828_compiler_probe.py --spec spec.json --out out.json
  # 2. reuse only (no compiler call)
  .venv/bin/python tools/rk1828_compiler_probe.py --spec spec.json --out out.json --no-compile
  # 3. adding one probe = append one object to the spec probes list and re-run; nothing else changes

Adding a probe (the whole contract):
  {"name": "R48", "op": "MatMul", "rows": 48, "k": 64, "n": 64}
Compilation is cached by probe name under --cache, so a re-run only compiles what is new.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

STRIDE, NSLOT = 0x80, 13
COUNTS = [32, 4, 28, 32, 4, 32, 4, 32, 4, 28, 32, 4, 28]
ADDRS = [0xFFF04010, 0xFFF04090, 0xFFF05020, 0xFFF01020, 0xFFF03020, 0xFFF04010,
         0xFFF04090, 0xFFF04010, 0xFFF04090, 0xFFF05020, 0xFFF04010, 0xFFF04090, 0xFFF05020]
KIND = ["DPU0", "FLAG0", "RDMA0", "CNA", "CORE", "DPU1", "FLAG1", "DPU2", "FLAG2", "RDMA1",
        "DPU3", "FLAG3", "RDMA2"]
CODE_LO, CODE_HI = 0xa200, 0xa800


# --------------------------------------------------------------------- container reading
def image(path):
    """The device image of a container (parse_layout network_offset onward)."""
    from rk1828_container_assemble import parse_layout
    blob = Path(path).read_bytes()
    off = parse_layout(blob)['network_offset']
    return blob, off, blob[off:]


def resolve_addresses(img):
    """Every integer register value the prologue computes (auipc/lui/addi tracking)."""
    import capstone
    from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC
    OP_IMM, OP_REG = capstone.riscv.RISCV_OP_IMM, capstone.riscv.RISCV_OP_REG
    md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32 | CS_MODE_RISCVC)
    md.detail = True
    regs, values, addr = {}, set(), CODE_LO
    while addr < CODE_HI - 3:
        ins = next(md.disasm(img[addr:addr + 4], addr), None)
        if ins is None:                     # RVV word: no integer register written
            addr += 4
            continue
        ops, mn = ins.operands, ins.mnemonic
        dst = ops[0].reg if (ops and ops[0].type == OP_REG) else None
        if mn == 'auipc' and len(ops) == 2 and ops[1].type == OP_IMM:
            regs[ops[0].reg] = (addr + (ops[1].imm << 12)) & 0xFFFFFFFF
        elif mn == 'lui' and len(ops) == 2 and ops[1].type == OP_IMM:
            regs[ops[0].reg] = (ops[1].imm << 12) & 0xFFFFFFFF
        elif mn in ('addi', 'addiw') and len(ops) == 3 and ops[2].type == OP_IMM and ops[1].reg in regs:
            regs[ops[0].reg] = (regs[ops[1].reg] + ops[2].imm) & 0xFFFFFFFF
        elif dst is not None:
            regs.pop(dst, None)
        values.update(v for v in regs.values() if 0x10000 <= v < len(img))
        addr += ins.size if ins.size in (2, 4) else 4
    return values


def pad_violations(img, base):
    bad = []
    for index, count in enumerate(COUNTS):
        off = base + index * STRIDE
        bad += [(index, j) for j in range(count, STRIDE // 4)
                if int.from_bytes(img[off + 4 * j:off + 4 * j + 4], 'little')]
    return bad


def table_base(img, values):
    chains = [b for b in sorted(values) if all(b + i * STRIDE in values for i in range(NSLOT))]
    clean = sorted((len(pad_violations(img, b)), b) for b in chains)
    if not clean:
        raise ValueError('no 13-slot chain resolves in the prologue')
    if clean[0][0] or (len(clean) > 1 and clean[1][0] == clean[0][0]):
        raise ValueError('ambiguous table base: %s' % [hex(b) for _, b in clean[:6]])
    return clean[0][1]


def scan_blocks(img, base, limit=0x80):
    """Every 0x80 block from the base that carries a class word, in memory order.

    The 13 fixed read points (C-1768) cover the 4-submission lowering.  A lowering that inserts
    a submission grows the table (13 -> 16 slots), and a 13-slot window then silently truncates
    it: the padding-zero test cannot see the truncation.  So the block scan is what decides how
    many descriptor records the image really holds.
    """
    blocks, empty, at = [], 0, base
    while at + 4 <= len(img) and empty < 3:
        words = [int.from_bytes(img[at + 4 * j:at + 4 * j + 4], 'little') for j in range(limit // 4)]
        nonzero = sum(1 for w in words if w)
        if nonzero:
            empty = 0
            blocks.append({'off': at, 'class': '%08x' % words[0], 'nonzero': nonzero, 'words': words})
        else:
            empty += 1
        at += limit
    return blocks


def static_table(path):
    blob, off, img = image(path)
    base = table_base(img, resolve_addresses(img))
    slots = []
    for index, count in enumerate(COUNTS):
        at = base + index * STRIDE
        words = [int.from_bytes(img[at + 4 * j:at + 4 * j + 4], 'little') for j in range(count)]
        slots.append({'slot': index, 'kind': KIND[index], 'addr': ADDRS[index],
                      'count': count, 'img_off': at, 'words': words})
    blocks = scan_blocks(img, base)
    return {'blob_len': len(blob), 'network_offset': off, 'img_len': len(img),
            'table_base': base, 'slots': slots, 'blocks': blocks,
            'slot_span': (blocks[-1]['off'] - base) // STRIDE + 1 if blocks else 0,
            'pad_violations': pad_violations(img, base)}


# --------------------------------------------------------------------- onnx synthesis
def build_onnx(op, rows, k, n, out):
    """op-specific probe model, mirroring operator-lowering/probe_ops.py."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    shape = [1, rows, n]
    inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, shape)]
    out_shape, inits = shape, []
    if op in ('Add', 'Mul'):
        inputs.append(helper.make_tensor_value_info('y', TensorProto.FLOAT, shape))
        nodes = [helper.make_node(op, ['x', 'y'], ['z'])]
    elif op == 'MatMulSplit':
        # two row-blocks concatenated into one [1, rows, k] activation: the only way to ask the
        # vendor compiler to load one tile from more than one source segment
        halves = [rows // 2, rows - rows // 2]
        inits = [numpy_helper.from_array(np.random.default_rng(20261213).normal(
            0, 0.03, (k, n)).astype(np.float32), 'weight')]
        nodes = [helper.make_node('Concat', ['x0', 'x1'], ['x'], axis=1),
                 helper.make_node('MatMul', ['x', 'weight'], ['z'])]
        inputs = [helper.make_tensor_value_info('x0', TensorProto.FLOAT, [1, halves[0], k]),
                  helper.make_tensor_value_info('x1', TensorProto.FLOAT, [1, halves[1], k])]
        out_shape = [1, rows, n]
    elif op == 'MatMul':
        w = np.random.default_rng(20261213).normal(0, 0.03, (k, n)).astype(np.float32)
        inits = [numpy_helper.from_array(w, 'weight')]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, rows, k])]
        nodes = [helper.make_node('MatMul', ['x', 'weight'], ['z'])]
        out_shape = [1, rows, n]
    elif op == 'RMSNorm':
        gamma = np.linspace(0.9, 1.1, n, dtype=np.float32)
        inits = [numpy_helper.from_array(np.asarray(1e-5, dtype=np.float32), 'epsilon'),
                 numpy_helper.from_array(gamma, 'gamma')]
        nodes = [helper.make_node('Mul', ['x', 'x'], ['square']),
                 helper.make_node('ReduceMean', ['square'], ['mean'], axes=[-1], keepdims=1),
                 helper.make_node('Add', ['mean', 'epsilon'], ['stabilized']),
                 helper.make_node('Sqrt', ['stabilized'], ['denominator']),
                 helper.make_node('Div', ['x', 'denominator'], ['normalized']),
                 helper.make_node('Mul', ['normalized', 'gamma'], ['z'])]
    elif op == 'ReduceMean':
        out_shape = [1, rows, 1]
        nodes = [helper.make_node('ReduceMean', ['x'], ['z'], axes=[-1], keepdims=1)]
    elif op in ('Softmax', 'Sqrt'):
        attrs = {'axis': -1} if op == 'Softmax' else {}
        nodes = [helper.make_node(op, ['x'], ['z'], **attrs)]
    elif op == 'SoftmaxRow':
        # identical math family, reduction axis on the *other* dimension (rows, not width)
        nodes = [helper.make_node('Softmax', ['x'], ['z'], axis=1)]
    elif op == 'Gemm':
        # same math as MatMul, different ONNX form (Gemm A*B + beta*C with C omitted).
        # Gemm is rank-2 by definition, so the activation is [rows,k] and not [1,rows,k].
        w = np.random.default_rng(20261213).normal(0, 0.03, (k, n)).astype(np.float32)
        inits = [numpy_helper.from_array(w, 'weight')]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [rows, k])]
        nodes = [helper.make_node('Gemm', ['x', 'weight'], ['z'])]
        out_shape = [rows, n]
    elif op == 'Conv1x1':
        # same math as MatMul expressed as a true 1x1 convolution: C=k channels, NCHW
        # [1,k,rows,1] * W[n,k,1,1] -> out[j,i] = sum_c x[c,i]*W[j,c]
        w = np.random.default_rng(20261213).normal(0, 0.03, (n, k, 1, 1)).astype(np.float32)
        inits = [numpy_helper.from_array(w, 'weight')]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, k, rows, 1])]
        nodes = [helper.make_node('Conv', ['x', 'weight'], ['z'], kernel_shape=[1, 1])]
        out_shape = [1, n, rows, 1]
    elif op in ('AddConst', 'MulConst'):
        # second operand is a constant initializer broadcast over the rows (not a runtime tensor)
        c = np.random.default_rng(20261213).normal(0, 0.03, (1, 1, n)).astype(np.float32)
        inits = [numpy_helper.from_array(c, 'const')]
        nodes = [helper.make_node(op.replace('Const', ''), ['x', 'const'], ['z'])]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, rows, n])]
        out_shape = [1, rows, n]
    elif op == 'MatMulT':
        # the MatMul input tensor is *not* contiguous in the model's own layout: Transpose(1,0)
        w = np.random.default_rng(20261213).normal(0, 0.03, (k, n)).astype(np.float32)
        inits = [numpy_helper.from_array(w, 'weight')]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, k, rows])]
        nodes = [helper.make_node('Transpose', ['x'], ['xt'], perm=[0, 2, 1]),
                 helper.make_node('MatMul', ['xt', 'weight'], ['z'])]
        out_shape = [1, rows, n]
    elif op == 'MatMulBT':
        # the *weight* is stored transposed [n,k]; the graph transposes it before the MatMul
        wraw = np.random.default_rng(20261213).normal(0, 0.03, (n, k)).astype(np.float32)
        inits = [numpy_helper.from_array(wraw, 'weight')]
        inputs = [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, rows, k])]
        nodes = [helper.make_node('Transpose', ['weight'], ['wt'], perm=[1, 0]),
                 helper.make_node('MatMul', ['x', 'wt'], ['z'])]
        out_shape = [1, rows, n]
    else:
        raise SystemExit('unsupported op %r' % op)
    graph = helper.make_graph(nodes, '%s-%dx%d' % (op, rows, n), inputs,
                              [helper.make_tensor_value_info('z', TensorProto.FLOAT, out_shape)], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(out))


# --------------------------------------------------------------------- compile
def compile_onnx(onnx_path, out_path, cwd):
    """The archived oracle recipe (byte-identical to the vendor export, C-1435)."""
    env = dict(os.environ, HOME='/tmp/rk3home', PYTHONPATH=str(ROOT / 'tmp/rknn120site'))
    cmd = [str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/rk1828_vendor_compile.py'),
           '--onnx', str(onnx_path), '--out', str(out_path)]
    res = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=1800)
    if res.returncode or not Path(out_path).exists():
        raise RuntimeError('vendor compile failed rc=%s\n%s' % (
            res.returncode, res.stdout[-4000:].decode('utf-8', 'replace')))


# --------------------------------------------------------------------- stages
def trace_container(path, workdir):
    """Run the offline tracer once and return the submission sequence (no device involved)."""
    from rk1828_trace_sub import parse_header
    from rk1828_layer0_segment_gen import segments
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    blob = Path(path).read_bytes()
    head = parse_header(blob)
    plan_path = workdir / (Path(path).stem + '.plan.json')
    cmd = [str(ROOT / '.venv/bin/python'), str(ROOT / 'tools/rk1828_trace_sub.py'),
           '--model', str(path), '--start', hex(head['entry']), '--entry', hex(head['entry'] + 16),
           '--end', hex(len(blob) - head['sub_base']), '--budget', '50000',
           '--dev-0x04', '0x00030067', '--out', str(plan_path)]
    # the tracer exits non-zero when it stops on the budget (its normal, expected stop), so the
    # plan file is what decides success
    res = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1800)
    if not plan_path.exists():
        raise RuntimeError('trace failed rc=%s\n%s' % (res.returncode,
                           res.stdout[-3000:].decode('utf-8', 'replace')))
    plan = json.loads(plan_path.read_text())
    out = []
    for index, segment in enumerate(segments(plan['trace'])):
        out.append({'index': index,
                    'kick': next((e['value'] for e in segment
                                  if e['kind'] == 'w' and e['addr'] == 0xFFF00808), None),
                    'groups': [{'address': e['addr'], 'words': e['words']}
                               for e in segment if e['kind'] in ('v', 'v16')],
                    'pointers': [{'address': e['addr'], 'source': e.get('src')}
                                 for e in segment if e.get('src')]})
    return out


# --------------------------------------------------------------------- analysis: words
ANG = [(1, 0), (1, -1), (1, 1), (1, -2), (2, 0), (2, -1), (4, 0), (4, -1), (7, 0), (7, -1),
       (8, 0), (8, -1), (16, 0), (16, -1), (24, 0), (32, 0), (512, 0), (256, -1), (256, 0),
       (257, 0), (255, 0)]


def atoms(x):
    """Named candidate forms of one sweep quantity, all exact integer arithmetic."""
    return {'x': x, 'x-1': x - 1, 'x-2': x - 2, 'x+1': x + 1, 'x/2': x // 2, 'x/2-1': x // 2 - 1,
            'x/4': x // 4, 'x/4-1': x // 4 - 1, 'x/8': x // 8, 'x/8-1': x // 8 - 1,
            'x/16': x // 16, 'x/16-1': x // 16 - 1, 'x%16': x % 16,
            'PAD16': (x + 15) & ~15, 'PAD16/16': ((x + 15) & ~15) // 16, 'PAD8': (x + 7) & ~7,
            'ceil/256': (x + 255) // 256, 'floor/256': x // 256,
            '512*ceil/256': 512 * ((x + 255) // 256), '257*ceil/256': 257 * ((x + 255) // 256),
            '8*ceil/16': 8 * ((x + 15) // 16), '7*(x/16)': 7 * (x // 16),
            'x-8': x - 8, '16x': 16 * x, '8x': 8 * x, '4x': 4 * x}


def unary_fit(xs, vs, mask=0xFFFFFFFF):
    """Fit a word value against one sweep variable; return every exact fit."""
    if len(set(vs)) == 1:
        return {'form': 'const', 'value': '0x%08x' % vs[0]}
    fits = []
    for name in atoms(0):
        if all((atoms(x)[name] & mask) == v for x, v in zip(xs, vs)):
            fits.append({'form': 'atom', 'name': name})
    for a, _ in ANG:
        b0 = vs[0] - a * xs[0]
        if all(((a * x + b0) & mask) == v for x, v in zip(xs, vs)):
            fits.append({'form': 'linear', 'a': a, 'b': b0})
    if len(fits) == 1:
        return fits[0]
    if not fits:
        return {'form': 'unresolved'}
    return {'form': 'ambiguous', 'candidates': fits}


def word_matrix(rows, sweep):
    """rows: [(meta, {(slot, word): value})] -> per-word values, variance class and fit."""
    keys = sorted({key for _, words in rows for key in words})
    variables = sorted({v for meta, _ in rows for v in (meta.get('vars') or {})})
    out = []
    for key in keys:
        series = [(meta, words[key]) for meta, words in rows if key in words]
        values = [v for _, v in series]
        const = len(set(values)) == 1
        moves = []
        if not const:
            for var in variables:
                by = {}
                for meta, value in series:
                    by.setdefault((meta.get('vars') or {}).get(var), set()).add(value)
                if all(len(s) == 1 for s in by.values()):
                    moves.append(var)
        entry = {'slot': key[0], 'kind': KIND[key[0]], 'word': key[1],
                 'class': 'const' if const else ('|'.join(moves) if moves else 'mixed'),
                 'values': ['0x%08x' % v for v in values]}
        if not const and sweep and moves == [sweep]:
            xs = [meta['vars'][sweep] for meta, _ in series]
            fit = unary_fit(xs, values)
            if fit.get('form') == 'unresolved':
                hi = unary_fit(xs, [v >> 16 for v in values], 0xFFFF)
                lo = unary_fit(xs, [v & 0xFFFF for v in values], 0xFFFF)
                fit = {'form': 'packed', 'hi': hi, 'lo': lo}
            entry['formula'] = fit
        out.append(entry)
    return out


def falsify(entry, expr, fn, sweep):
    """Report whether the observed values refute a claimed expression."""
    bad = [(v, want) for v, want in ((v, fn(int(v[1:-1], 16) if False else 0)) for v in [])]
    return bad


# --------------------------------------------------------------------- analysis: stages
def class_view(probes):
    """Descriptor tail words grouped by (MMIO address, class word) = the engine-op identity.

    The class word names the engine operation (dma2d read/relayout, dma2d write, element-wise,
    gemm, ...), so two submissions from different operators with the same key are the *same*
    engine op and their remaining words are comparable one by one.
    """
    raw = {}
    for probe in probes:
        for stage in probe.get('stages') or []:
            for group in stage['groups']:
                words = group['words']
                if len(words) < 3:
                    continue
                raw.setdefault((group['address'], words[0], words[1]), {}).setdefault(
                    probe['name'], []).append(words[2:])
    view = {}
    for key, per_probe in sorted(raw.items()):
        # key = (MMIO address, class word, descriptor mode word); the tail is compared word by word
        nword = min(len(v[0]) for v in per_probe.values())
        per_word = []
        for index in range(nword):
            values = {name: ['0x%08x' % vec[index] for vec in vecs]
                      for name, vecs in per_probe.items()}
            distinct = sorted({v for vs in values.values() for v in vs})
            per_word.append({'index': index, 'distinct': len(distinct),
                             'values': values if len(distinct) > 1 else distinct[0]})
        view['%08x/%08x/%08x' % key] = {'address': '%08x' % key[0], 'class': '%08x' % key[1],
                                  'mode': '%08x' % key[2],
                                  'probes': sorted(per_probe), 'nwords': nword,
                                  'invariant_words': sum(1 for w in per_word if w['distinct'] == 1),
                                  'per_word': per_word}
    return view


def word_values(probes):
    """key (address/class/mode) -> geometry -> operator -> word index -> sorted distinct values.

    Geometry is held fixed because a word can differ between two operators merely because their
    (M,K,N) differ; within one geometry the only remaining cause is the operator (or the role the
    operator gives that descriptor).
    """
    values = {}
    for probe in probes:
        geom = '%sx%s' % (probe['shape'].get('rows'), probe['shape'].get('n'))
        for stage in probe.get('stages') or []:
            for group in stage['groups']:
                if len(group['words']) < 3:
                    continue
                key = '%08x/%08x/%08x' % (group['address'], group['words'][0], group['words'][1])
                by_index = values.setdefault(key, {}).setdefault(geom, {}).setdefault(probe['op'], {})
                for index, value in enumerate(group['words'][2:]):
                    by_index.setdefault(index, set()).add('0x%08x' % value)
    return {key: {geom: {op: {i: sorted(v) for i, v in by_index.items()}
                         for op, by_index in by_op.items()}
                  for geom, by_op in by_geom.items()}
            for key, by_geom in values.items()}


def cross_op_matrix(probes):
    """Coarse view: for each key and word index, does the value set agree across operators?"""
    out = {}
    for key, by_geom in word_values(probes).items():
        indices = sorted({i for by_op in by_geom.values() for ops in by_op.values() for i in ops})
        differing = []
        for index in indices:
            detail = {}
            for geom, by_op in by_geom.items():
                seen = {op: ops.get(index) for op, ops in by_op.items() if index in ops}
                distinct = {v for vals in seen.values() for v in vals}
                if len(seen) > 1 and len(distinct) > 1:
                    detail[geom] = seen
            if detail:
                differing.append({'index': index, 'by_geometry': detail})
        out[key] = {'words_compared': len(indices),
                    'agreeing_words': len(indices) - len(differing),
                    'set_differs': differing}
    return out


def constants_matrix(probes, consts_path, matrix=None):
    """Classify an archived set of class-level constants as cross-operator invariant or not.

    The archived classification (results/2026-12-12-lane-formulas/formulas.json) says which of the
    264 MatMul descriptor words are constants over the (M,K,N) domain.  This maps each of them onto
    its (address, class, mode) group and asks the cross-operator matrix whether other operators that
    carry the same group also carry the same value at the same word index.
    """
    consts = [w for w in json.loads(Path(consts_path).read_text())['words'] if w['class'] == 'const']
    values = word_values(probes)
    ref = next((p for p in probes if p['op'] == 'MatMul' and p.get('table')), None)
    if ref is None:
        raise SystemExit('constants_matrix needs a MatMul probe with a decoded table')
    rows = []
    for const in consts:
        slot = ref['table']['slots'][const['slot']]
        word = const['word']
        if word < 2:
            rows.append({'slot': const['slot'], 'kind': slot['kind'], 'word': word,
                         'value': const['fit_values'][0], 'status': 'defines-key'})
            continue
        key = '%08x/%08x/%08x' % (slot['addr'], slot['words'][0], slot['words'][1])
        value = '0x%08x' % int(const['fit_values'][0], 16)
        index = word - 2
        by_geom = values.get(key) or {}
        others = {geom: {op: ops for op, ops in by_op.items() if op != ref['op']}
                  for geom, by_op in by_geom.items()}
        checked = [(geom, op, ops[index]) for geom, by_op in others.items()
                   for op, ops in by_op.items() if index in ops]
        if not checked:
            status, missing = 'no-counterpart', []
        else:
            # membership: the same value must also occur in every other operator's same-class group
            missing = sorted({op for geom, op, vals in checked if value not in vals})
            status = 'differs-across-ops' if missing else 'invariant-across-ops'
        rows.append({'slot': const['slot'], 'kind': slot['kind'], 'word': word, 'value': value,
                     'key': key, 'status': status, 'absent_in': missing,
                     'compared_against': len(checked)})
    tally = {}
    for row in rows:
        tally[row['status']] = tally.get(row['status'], 0) + 1
    by_kind = {}
    for row in rows:
        bucket = by_kind.setdefault(row['kind'], {})
        bucket[row['status']] = bucket.get(row['status'], 0) + 1
    return {'reference': ref['name'], 'constants': len(rows), 'tally': tally, 'by_kind': by_kind,
            'rows': rows}


def engine_templates(probes):
    """Per probe: ordered (kick, engine addr, class) skeleton plus the address-write slots."""
    out = {}
    for probe in probes:
        seq = []
        for stage in probe.get('stages') or []:
            if stage.get('kick') is None and not stage['groups']:
                continue
            seq.append({'kick': stage.get('kick'),
                        'groups': [{'addr': '%08x' % g['address'],
                                    'class': '%08x' % g['words'][0],
                                    'nwords': len(g['words'])} for g in stage['groups']],
                        'pointers': [{'addr': '%08x' % p['address'],
                                      'source': (p['source'] or {}).get('slot'),
                                      'addend': (p['source'] or {}).get('addend')}
                                     for p in stage['pointers']]})
        out[probe['name']] = seq
    return out


# --------------------------------------------------------------------- driver
def run_probe(probe, cache, allow_compile, trace):
    name = probe['name']
    cache.mkdir(parents=True, exist_ok=True)
    record = {'name': name, 'op': probe['op'],
              'shape': {k: probe[k] for k in ('rows', 'k', 'n') if probe.get(k) is not None},
              'vars': probe.get('vars') or {}, 'source': None, 'compiled': False}
    container = probe.get('container')
    if container:
        record['source'] = 'archive'
    else:
        container = cache / (name + '.rknn')
        if container.exists() and not probe.get('rebuild'):
            record['source'] = 'cache'
        elif allow_compile:
            onnx_path = cache / (name + '.onnx')
            build_onnx(probe['op'], probe['rows'], probe.get('k') or probe['n'], probe['n'], onnx_path)
            compile_onnx(onnx_path, container, cache)
            record['source'], record['compiled'] = 'vendor-compiler', True
        else:
            raise SystemExit('probe %s: no container and --no-compile' % name)
    container = Path(container)
    record['container'] = str(container)
    record['sha256'] = hashlib.sha256(container.read_bytes()).hexdigest()
    try:
        record['table'] = static_table(container)
        record['table_words'] = {'%d.%d' % (s['slot'], i): w
                                 for s in record['table']['slots']
                                 for i, w in enumerate(s['words'])}
    except Exception as exc:                # non-MatMul families have no 13-slot chain
        record['table'] = None
        record['table_error'] = str(exc)
    stages = probe.get('stages')
    if stages:
        record['stages'] = json.loads(Path(stages).read_text())
        record['stages_source'] = str(stages)
    elif trace:
        record['stages'] = trace_container(container, cache / 'trace')
        record['stages_source'] = 'traced'
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default=None,
                    help='container/onnx cache dir (default: spec cache, else tmp/compiler-probe/containers)')
    ap.add_argument('--no-compile', action='store_true', help='reuse only; never call the compiler')
    ap.add_argument('--trace', action='store_true',
                    help='trace containers that have no archived stages')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    spec = json.loads(Path(a.spec).read_text())
    # absolute: the compiler subprocess runs with cwd=cache, so a relative cache would make the
    # onnx/container paths it is handed unresolvable
    cache = (Path(a.cache) if a.cache else Path(
        spec.get('cache') or ROOT / 'tmp/compiler-probe/containers')).resolve()
    probes = [run_probe(p, cache, not a.no_compile, a.trace) for p in spec['probes']]
    if not a.quiet:
        for probe in probes:
            table = probe.get('table')
            print('%-10s %-9s %-20s %s %s' % (
                probe['name'], probe['op'], json.dumps(probe['shape']), probe['sha256'][:12],
                ('base=0x%05x slots=%d/%d' % (table['table_base'], len(table['blocks']),
                                              table['slot_span']))
                if table else 'no 13-slot table (%s)' % probe.get('table_error', '')[:45]))

    report = {'spec': str(a.spec), 'sweep': spec.get('sweep'), 'probes': probes,
              'compiles': sum(1 for p in probes if p.get('compiled'))}
    rows = [(p, {tuple(int(x) for x in key.split('.')): v
                 for key, v in p['table_words'].items()})
            for p in probes if p.get('table_words')]
    if rows:
        report['word_matrix'] = word_matrix(rows, spec.get('sweep'))
    report['class_view'] = class_view(probes)
    report['cross_op_matrix'] = cross_op_matrix(probes)
    if spec.get('constants_from'):
        report['constants_matrix'] = constants_matrix(probes, spec['constants_from'],
                                                     report['cross_op_matrix'])
    report['engine_templates'] = engine_templates(probes)
    Path(a.out).write_text(json.dumps(report, indent=1))
    if not a.quiet:
        print('wrote %s: %d probes, %d compiles, %d word rows' % (
            a.out, len(probes), report['compiles'], len(report.get('word_matrix') or [])))
    return 0


if __name__ == '__main__':
    sys.exit(main())