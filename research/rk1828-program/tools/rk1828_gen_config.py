#!/usr/bin/env python3
"""Single geometry-driven entry point: ONNX + geometry -> complete write plan -> runnable model.

This is the delivery entry the reviewer asked for (R61): the validated A-type and B-type rule
tables live in ONE place, the segmentation is chosen by the rules themselves, and the caller
never hand-writes a spec.

What it does
------------
1. reads the ONNX, derives `(ih, iw, ic, oc, k, s, p)` and `N = oh*ow`;
2. picks the segmentation: **A** when `N % 16 == 0` (3 DPU/RDMA instances, 254 writes, no
   tail), **B** otherwise (5 instances, 388 writes, explicit tail `16*ceil(N/16) - N` and
   remainder descriptor `0x900 + 2*(N%16)`);
3. builds the machine-readable spec from the rule table (every geometry word, every instance
   slot), retargets the template trace, and writes the expanded plan;
4. self-checks: the spec must reproduce the template's own values (`verify_template`), and if
   a reference trace is given the **complete plan** must match it write for write
   (address, value and `src{slot,addend}`).

Rules implemented (see CLAIMS C-90/C-92/C-98/C-103/C-104)
--------------------------------------------------------
common      : CNA w4=(iw-1)<<16|(ih-1); w5=(ow-1)<<16|(ic-1); w6=oh*ow-1; w15=16*iw;
              w16=4*ih*iw; w28=w29=iw/2; w30=ceil(ih/4)-1; w31=4*iw-5;
              CORE w1 = (oh-1)<<16|(ow-1)
A-type      : DPU/RDMA w4 inst0 = G; inst1 = (rows-1)<<16|(cols-1) with
              **cols = 32 iff (N%32==0 and N>=320) else 16, rows = N//cols**;
              DPU w6 inst1 = most-balanced factors of m=N/16; inst2 = 0;
              DPU w10 = [N, N//16, 1]; DPU w11 inst1 = 15*(N//16); DPU w7 inst1 = N;
              DPU w5 inst2 = ((N//16-1)<<8|0xff)*0x10001; RDMA w5 inst2 = ((N//16-1)<<8)|0xff;
              pointers = 0x04440000 + 32*N and + 64*N + 512
B-type      : tiles = ceil(N/16); DPU/RDMA w4 = [G, N-1, (N//16)<<16|(oc-1), (fa-1,fb-1), 0];
              DPU w6 = [G, N-1, (fa-1,fb-1), N-1, 0]; DPU w5 = [0xf000f, 0xf000f, 0x70007,
              0xff, ((N-1)<<4|0xf)*0x10001]; DPU w10 = [N, 16*tiles, tiles, 0, 1];
              DPU w11 = [0, 16*tiles-N, 15*tiles, 0, 0]; DPU w18 inst3 = 0x900 + 2*(N%16);
              RDMA w5 = [oc-1, oc-1, ic-1, 0xff, ((N-1)<<4|0xf)]; DPU w7 inst2 = 16*tiles;
              pointers = 0x04440000 + 512*tiles and 512*(2*tiles+1) / 512*(3*tiles+1)

Usage:
  python3 rk1828_gen_config.py --onnx m.onnx --out-trace plan.json --json rec.json \
      [--template TRACE] [--compare-trace REF] [--build MODEL.rknn] [--code-sub 0x1502c]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_cfg_retarget as cr        # noqa: E402

# templates: the geometry whose vendor trace is used as the retarget base, one per segmentation
DEFAULT_TEMPLATE = {
    "A": "results/2026-11-24-minconv/e34-blind26x16/template-trace-20x16-vendor.json",
    "B": "results/2026-11-24-minconv/e37-btype14x14/vendor-trace-14x14.json",
}
# oc-specific templates.  A and B are separate layouts; within a layout the command
# skeleton is stable, but oc=32 has one extra weight-load word that must be present in the
# template rather than guessed/inserted by the retarget engine.
DEFAULT_TEMPLATE_BY_OC = {
    ("A", 16): DEFAULT_TEMPLATE["A"],
    ("B", 16): DEFAULT_TEMPLATE["B"],
    ("A", 8): "results/2026-11-25-oc-fit/fit-18x16-oc8/vendor-trace.json",
    ("A", 32): "results/2026-11-25-oc-fit/fit-18x16-oc32/vendor-trace.json",
    ("B", 8): "results/2026-11-25-oc-fit/fit-14x14-oc8/vendor-trace.json",
    ("B", 32): "results/2026-11-25-oc-fit/fit-14x14-oc32/vendor-trace.json",
}


SUPPORTED = {"ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1, "batch": 1,
             "group": 1, "dilation": 1}
# oc=8/32 is the current experimental extension.  It is NOT part of the default delivery
# contract until the corresponding hold-out device + full-plan checks are accepted.
EXPERIMENTAL_OC = (8, 32)
# These two geometries completed both-A/B hold-out numeric + full-plan gates for oc8/32.
# Other geometries may still be generated only with the explicit experimental opt-in.
FORMAL_OC_GEOMETRIES = {(24, 14), (18, 10)}
# k/s/p variants identified in the current fit grid.  They are NOT part of the default
# delivery contract until their own hold-out gates are accepted.
EXPERIMENTAL_KSP = {(1, 1, 0), (3, 1, 0), (5, 1, 1), (5, 1, 2), (3, 2, 1), (5, 2, 2)}


class UnsupportedModel(SystemExit):
    """The ONNX is outside the contract this entry can generate a configuration for."""


def _attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == a.INTS:
                return list(a.ints)
            return a.i
    return default


def read_geometry(onnx_path: str, allow_experimental_oc: bool = False,
                  allow_experimental_ksp: bool = False) -> dict:
    """Read AND VALIDATE the model contract; refuse anything outside the supported set.

    Reviewer R62 P2: an entry that only looks at the first Conv's shape will happily accept a
    Conv-only graph (ReLU removed) and generate the same plan -- i.e. silently run a different
    task.  The contract enforced here is exactly what the rule tables were validated on:
    `input -> Conv -> Relu -> output`, rank-4 static shapes, batch 1, 8->16 channels,
    3x3 kernel, stride 1, pad 1, group 1, dilation 1, symmetric 2-D parameters.
    """
    import onnx
    from onnx import numpy_helper

    m = onnx.load(onnx_path)
    onnx.checker.check_model(m)
    nodes = list(m.graph.node)
    if len(nodes) != 2 or nodes[0].op_type != "Conv" or nodes[1].op_type != "Relu":
        raise UnsupportedModel(
            "unsupported graph: expected exactly `Conv -> Relu`, got %s"
            % [n.op_type for n in nodes])
    conv, relu = nodes
    if len(m.graph.input) != 1 or len(m.graph.output) != 1:
        raise UnsupportedModel("unsupported graph: exactly one external input and one output are "
                               "supported, got %d input(s) and %d output(s)"
                               % (len(m.graph.input), len(m.graph.output)))
    # the data path must be graph_input -> Conv -> Relu -> graph_output (reviewer R63 P2):
    # accepting a Conv whose data operand is a constant would generate a plan that reads the
    # runtime input buffer for a graph that actually ignores it.
    ext_in = m.graph.input[0].name
    inits = {i.name for i in m.graph.initializer}
    if conv.input[0] != ext_in:
        raise UnsupportedModel("unsupported graph: Conv data operand is %r, not the external input %r"
                               % (conv.input[0], ext_in))
    if ext_in in inits:
        raise UnsupportedModel("unsupported graph: the external input %r is also an initialiser" % ext_in)
    if list(relu.input) != list(conv.output) or list(relu.output) != [m.graph.output[0].name]:
        raise UnsupportedModel("unsupported graph: expected graph_input -> Conv -> Relu -> graph_output")

    def static_dims(vi):
        dims = vi.type.tensor_type.shape.dim
        if any(not d.HasField("dim_value") or d.dim_value <= 0 for d in dims):
            raise UnsupportedModel("unsupported shape: %r is not statically known" % vi.name)
        return [d.dim_value for d in dims]

    in_dims, out_dims = static_dims(m.graph.input[0]), static_dims(m.graph.output[0])
    if len(in_dims) != 4 or len(out_dims) != 4 or in_dims[0] != SUPPORTED["batch"]:
        raise UnsupportedModel("unsupported shapes: input %s / output %s (rank 4, batch 1)"
                               % (in_dims, out_dims))
    kh, kw = _attr(conv, "kernel_shape", [0, 0])
    sh, sw = _attr(conv, "strides", [1, 1])
    pads = _attr(conv, "pads", [0, 0, 0, 0])
    dil = _attr(conv, "dilations", [1, 1])
    group = _attr(conv, "group", 1)
    if kh != kw or sh != sw or not (pads[0] == pads[1] == pads[2] == pads[3]):
        raise UnsupportedModel("unsupported conv: non-square kernel/stride or asymmetric pads"
                               " (kernel=%s stride=%s pads=%s)" % ([kh, kw], [sh, sw], pads))
    ksp = (kh, sh, pads[0])
    formal_ksp = ksp == (SUPPORTED["k"], SUPPORTED["s"], SUPPORTED["p"])
    if not formal_ksp and (not allow_experimental_ksp or ksp not in EXPERIMENTAL_KSP):
        raise UnsupportedModel(
            "unsupported conv: kernel/stride/pad %s (default is %s; experimental set %s)"
            % (ksp, (SUPPORTED["k"], SUPPORTED["s"], SUPPORTED["p"]),
               sorted(EXPERIMENTAL_KSP)))
    if not (dil[0] == dil[1] == SUPPORTED["dilation"]) or group != SUPPORTED["group"]:
        raise UnsupportedModel("unsupported conv: dilations %s group %s" % (dil, group))
    w = [numpy_helper.to_array(i) for i in m.graph.initializer if i.name == conv.input[1]]
    if len(w) != 1:
        raise UnsupportedModel("unsupported graph: Conv weight must be a single initialiser")
    oc, ic, _, _ = w[0].shape
    if ic != SUPPORTED["ic"]:
        raise UnsupportedModel("unsupported channels: %d -> %d (this entry supports %d -> %s)"
                               % (ic, oc, SUPPORTED["ic"], SUPPORTED["oc"]))
    if oc != SUPPORTED["oc"]:
        formal_here = (oc in EXPERIMENTAL_OC
                       and (in_dims[2], in_dims[3]) in FORMAL_OC_GEOMETRIES)
        if not formal_here and not (allow_experimental_oc and oc in EXPERIMENTAL_OC):
            raise UnsupportedModel(
                "unsupported channels: %d -> %d at input %dx%d (default oc is %s; "
                "oc=%s is formal only for %s; otherwise pass --allow-experimental-oc)"
                % (ic, oc, in_dims[2], in_dims[3], SUPPORTED["oc"], EXPERIMENTAL_OC,
                   sorted(FORMAL_OC_GEOMETRIES)))
    oh = (in_dims[2] + 2 * pads[0] - kh) // sh + 1
    ow = (in_dims[3] + 2 * pads[1] - kw) // sw + 1
    if (out_dims[2], out_dims[3]) != (oh, ow) or oh <= 0 or ow <= 0:
        raise UnsupportedModel("unsupported shapes: computed output %dx%d != declared %dx%d"
                               % (oh, ow, out_dims[2], out_dims[3]))
    # oc8/32 have only been validated with the original k3s1p1 geometry so far.
    if oc != SUPPORTED["oc"] and ksp != (SUPPORTED["k"], SUPPORTED["s"], SUPPORTED["p"]):
        raise UnsupportedModel("oc=%d with k/s/p=%s is not yet validated" % (oc, ksp))
    return {"ih": in_dims[2], "iw": in_dims[3], "ic": ic, "oc": oc,
            "k": kh, "s": sh, "p": pads[0]}


def segmentation(g: dict) -> str:
    oh = (g["ih"] + 2 * g["p"] - g["k"]) // g["s"] + 1
    ow = (g["iw"] + 2 * g["p"] - g["k"]) // g["s"] + 1
    return "A" if (oh * ow) % 16 == 0 else "B"


def _balanced(m: int) -> tuple:
    return cr._balanced_factors(m)


def _set_formula(fw: list, name: str, word: str, expr: str, occ) -> None:
    for e in fw:
        if e["name"] == name:
            e["word"] = word
            e["expr"] = expr
            e["occ"] = occ
            return
    fw.append({"word": word, "name": name, "expr": expr, "occ": occ})


def _w(block: str, off: int) -> str:
    bases = {"CNA": 0xFFF01000, "CORE": 0xFFF03000, "DPU": 0xFFF04000,
             "DPU_RDMA": 0xFFF05000}
    return cr.name_of(bases[block] + off)


def _apply_oc_formulas(fw: list, seg: str) -> None:
    """Add the fitted oc and k/s/p field map to the shared geometry table.

    The expressions are checked against the template by `rk1828_cfg_retarget.retarget`
    before they are trusted.  Fit set: 7 geometries x oc{8,16,32} at k3s1p1, plus the
    k/s/p grid listed in EXPERIMENTAL_KSP.  Hold-out geometries are not used here.
    """
    N = "(oh * ow)"
    TIN = "((ih * iw + 15) // 16)"
    TOUT = "((oh * ow + 15) // 16)"
    SAME = "(1 if ih * iw == oh * ow else 0)"
    if seg == "A":
        _set_formula(fw, "dpu.w5.i2", _w("DPU", 0x024),
                     "((oh * ow) * oc - 1) * 0x10001", [2])
        _set_formula(fw, "dpu.w7.i1", _w("DPU", 0x02c),
                     "(oh * ow) * ((oc + 15) // 16)", [1])
        a_ptr1 = "0x04440000 + 512 * " + TIN
        a_ptr3 = ("0x04440000 + 512 * ("
                  "(" + TIN + " + " + TOUT + ") if oc == 8 else "
                  "(" + TIN + " + " + TOUT + " + " + SAME + ") if oc == 16 else "
                  "(" + TIN + " + 4 * " + TOUT + "))")
        _set_formula(fw, "dpu.w8.i1", _w("DPU", 0x030), a_ptr1, [1])
        _set_formula(fw, "dpu.w8.i3", _w("DPU", 0x030), a_ptr3, [3])
        _set_formula(fw, "rdma.w5.i2", _w("DPU_RDMA", 0x038),
                     "(oh * ow) * oc - 1", [2])
        _set_formula(fw, "rdma.w7.i2", _w("DPU_RDMA", 0x054), a_ptr1, [2])
        _set_formula(fw, "rdma.w7.i4", _w("DPU_RDMA", 0x054), a_ptr3, [4])
        # oc-dependent fields that were inherited as frozen in the oc=16 table.
        _set_formula(fw, "cna.w0", _w("CNA", 0x020), "0x2222 if oc <= 16 else 0x502222", [0])
        _set_formula(fw, "cna.w12", _w("CNA", 0x050),
                     "0x10000000 if oc <= 16 else 0x30000000", [0])
        _set_formula(fw, "cna.w17", _w("CNA", 0x064),
                     "0 if oc <= 16 else 0x10000000", [0])
        _set_formula(fw, "cna.w27", _w("CNA", 0x08c),
                     "0x00070000 if oc <= 16 else 0x000f0000", [0])
        _set_formula(fw, "core.w0", _w("CORE", 0x020),
                     "0x10220a00 if oc <= 16 else 0x10210a84", [0])
        _set_formula(fw, "core.w2", _w("CORE", 0x028), "oc - 1", [0])
        _set_formula(fw, "dpu.w0.i0", _w("DPU", 0x010),
                     "0x40802290 if oc <= 16 else 0x40c02290", [0])
        _set_formula(fw, "dpu.w1.i0", _w("DPU", 0x014),
                     "0xf8000000 if oc <= 16 else 0x78008421", [0])
        _set_formula(fw, "dpu.w5.i0", _w("DPU", 0x024),
                     "((oc - 1) << 16) | (oc - 1)", [0])
        _set_formula(fw, "dpu.w5.i1", _w("DPU", 0x024),
                     "((7 if oc <= 16 else 15) << 16) | (7 if oc <= 16 else 15)", [1])
        pad4 = "((4 - (" + N + " % 4)) % 4)"
        _set_formula(fw, "dpu.w10.i0", _w("DPU", 0x038),
                     N + " + " + pad4, [0])
        _set_formula(fw, "dpu.w11.i0", _w("DPU", 0x03c),
                     pad4 + " if oc <= 16 else " + N + " + 2 * " + pad4, [0])
        _set_formula(fw, "rdma.w8.i1", _w("DPU_RDMA", 0x040), pad4, [1])
        _set_formula(fw, "rdma.w0.i0", _w("DPU_RDMA", 0x020),
                     "0x0022000e if oc <= 16 else 0x0022010e", [0])
        _set_formula(fw, "rdma.w6.i0", _w("DPU_RDMA", 0x038), "oc - 1", [0])
        _set_formula(fw, "rdma.w6.i1", _w("DPU_RDMA", 0x038),
                     "7 if oc <= 16 else 15", [1])
    else:
        cond_b = ("(" + TOUT + " >= 20) and (((" + N + " // 16) % 2) == 1)")
        cols_b = "(32 if " + cond_b + " else 16)"
        rowcol_b = ("(((" + N + " + " + cols_b + " - 1) // " + cols_b + " - 1) << 16) | ("
                    + cols_b + " - 1)")
        _set_formula(fw, "dpu.w4.i2", _w("DPU", 0x020), rowcol_b, [2])
        _set_formula(fw, "rdma.w4.i2", _w("DPU_RDMA", 0x030), rowcol_b, [2])
        _set_formula(fw, "dpu.w5.i2", _w("DPU", 0x024),
                     "((7 if oc <= 16 else 15) << 16) | (7 if oc <= 16 else 15)", [2])
        _set_formula(fw, "dpu.w5.i3", _w("DPU", 0x024), "16 * oc - 1", [3])
        _set_formula(fw, "dpu.w5.i4", _w("DPU", 0x024),
                     "((oh * ow) * oc - 1) * 0x10001", [4])
        _set_formula(fw, "dpu.w6.i3", _w("DPU", 0x028),
                     "((oh * ow) * oc) // 16 - 1", [3])
        _set_formula(fw, "dpu.w7.i2", _w("DPU", 0x02c),
                     "16 * " + TOUT + " * ((oc + 15) // 16)", [2])
        b_ptr1 = "0x04440000 + 512 * " + TIN
        b_ptr3_same = ("(5 * " + TOUT + " + 1) // 2 if oc == 8 else "
                       "(3 * " + TOUT + " + 1 if oc == 16 else 7 * " + TOUT + " - 2)")
        b_ptr3 = ("0x04440000 + 512 * ("
                  "(" + b_ptr3_same + ") if " + SAME + " else "
                  "((2 * " + TOUT + " + 1) if s == 2 else (" + TIN + " + 2 * " + TOUT + ")))")
        b_ptr5_same = ("((" + N + " * oc + 255) // 256) if oc != 32 else 0")
        b_ptr5 = ("0x04440000 + 512 * ("
                  "(" + b_ptr5_same + ") if " + SAME + " else "
                  "((3 * " + TOUT + " + 1) if s == 2 else " + TOUT + "))")
        b_ptr7_same = ("2 * " + TOUT + " if oc == 8 else "
                       "(2 * " + TOUT + " + 1 if oc == 16 else "
                       "3 * " + TOUT + " + ((" + N + " * oc + 255) // 256) - 1)")
        b_ptr7 = ("0x04440000 + 512 * ("
                  "(" + b_ptr7_same + ") if " + SAME + " else "
                  "((" + TOUT + " + 1) if s == 2 else (" + TIN + " + " + TOUT + ")))")
        _set_formula(fw, "dpu.w8.i1", _w("DPU", 0x030), b_ptr1, [1])
        _set_formula(fw, "dpu.w8.i3", _w("DPU", 0x030), b_ptr3, [3])
        _set_formula(fw, "dpu.w8.i5", _w("DPU", 0x030), b_ptr5, [5])
        _set_formula(fw, "dpu.w8.i7", _w("DPU", 0x030), b_ptr7, [7])
        _set_formula(fw, "rdma.w5.i0", _w("DPU_RDMA", 0x038), "oc - 1", [0])
        _set_formula(fw, "rdma.w5.i1", _w("DPU_RDMA", 0x038),
                     "15 if oc <= 16 else 31", [1])
        _set_formula(fw, "rdma.w5.i2", _w("DPU_RDMA", 0x038),
                     "7 if oc <= 16 else 15", [2])
        _set_formula(fw, "rdma.w5.i3", _w("DPU_RDMA", 0x038),
                     "16 * oc - 1", [3])
        _set_formula(fw, "rdma.w5.i4", _w("DPU_RDMA", 0x038),
                     "(oh * ow) * oc - 1", [4])
        _set_formula(fw, "rdma.w7.i2", _w("DPU_RDMA", 0x054), b_ptr1, [2])
        _set_formula(fw, "rdma.w7.i4", _w("DPU_RDMA", 0x054), b_ptr3, [4])
        _set_formula(fw, "rdma.w7.i6", _w("DPU_RDMA", 0x054), b_ptr5, [6])
        _set_formula(fw, "rdma.w7.i8", _w("DPU_RDMA", 0x054), b_ptr7, [8])
        _set_formula(fw, "cna.w0", _w("CNA", 0x020), "0x2222 if oc <= 16 else 0x502222", [0])
        _set_formula(fw, "cna.w12", _w("CNA", 0x050),
                     "0x10000000 if oc <= 16 else 0x30000000", [0])
        _set_formula(fw, "cna.w17", _w("CNA", 0x064),
                     "0 if oc <= 16 else 0x10000000", [0])
        _set_formula(fw, "cna.w27", _w("CNA", 0x08c),
                     "0x00070000 if oc <= 16 else 0x000f0000", [0])
        _set_formula(fw, "core.w0", _w("CORE", 0x020),
                     "0x10220a00 if oc <= 16 else 0x10210a84", [0])
        _set_formula(fw, "core.w2", _w("CORE", 0x028), "oc - 1", [0])
        _set_formula(fw, "dpu.w0.i0", _w("DPU", 0x010),
                     "0x40802290 if oc <= 16 else 0x40c02290", [0])
        _set_formula(fw, "dpu.w1.i0", _w("DPU", 0x014),
                     "0xf8000000 if oc <= 16 else 0x78008421", [0])
        _set_formula(fw, "dpu.w5.i0", _w("DPU", 0x024),
                     "((oc - 1) << 16) | (oc - 1)", [0])
        _set_formula(fw, "dpu.w5.i1", _w("DPU", 0x024),
                     "((15 if oc <= 16 else 31) << 16) | (15 if oc <= 16 else 31)", [1])
        pad4 = "((4 - (" + N + " % 4)) % 4)"
        _set_formula(fw, "dpu.w10.i0", _w("DPU", 0x038),
                     N + " + " + pad4, [0])
        _set_formula(fw, "dpu.w11.i0", _w("DPU", 0x03c),
                     pad4 + " if oc <= 16 else " + N + " + 2 * " + pad4, [0])
        _set_formula(fw, "rdma.w8.i1", _w("DPU_RDMA", 0x040), pad4, [1])
        _set_formula(fw, "rdma.w0.i0", _w("DPU_RDMA", 0x020),
                     "0x0022000e if oc <= 16 else 0x0022010e", [0])
    # Common CNA fields parameterised by k/s/p (fit on the k/s/p grid).
    _set_formula(fw, "cna.w16", _w("CNA", 0x060),
                 "4 * (((ih * iw + 3) // 4) * 4)", "all")
    _set_formula(fw, "cna.w28", _w("CNA", 0x090), "(iw + 1) // 2", "all")
    _set_formula(fw, "cna.w29", _w("CNA", 0x094), "(iw + 1) // 2", "all")
    _set_formula(fw, "cna.w30", _w("CNA", 0x098), "(ih - 2) // 4", "all")
    _set_formula(fw, "cna.w1", _w("CNA", 0x024),
                 "0x01010000 | ((2 * s) << 8) | s", [0])
    _set_formula(fw, "cna.w3", _w("CNA", 0x02c),
                 "(((k - 1) << 8) | (k - 1)) << 16 | (oc - 1)", [0])
    _set_formula(fw, "cna.w11", _w("CNA", 0x04c), "(p << 8) | p", [0])
    _set_formula(fw, "cna.w25", _w("CNA", 0x084),
                 "k * k * 32 if oc != 8 else k * k * 16 + 16", [0])

def build_spec(g: dict, seg: str, template: str) -> dict:
    N = "(oh * ow)"
    G = "(oh - 1) << 16 | (ow - 1)"
    T = "((oh * ow + 15) // 16)"
    fw = [
        {"word": "CNA+0x030", "name": "cna.w4", "expr": "(iw - 1) << 16 | (ih - 1)", "occ": "all"},
        {"word": "CNA+0x034", "name": "cna.w5", "expr": "(ow - 1) << 16 | (ic - 1)", "occ": "all"},
        {"word": "CNA+0x038", "name": "cna.w6", "expr": "%s - 1" % N, "occ": "all"},
        {"word": "CNA+0x05c", "name": "cna.w15", "expr": "16 * iw", "occ": "all"},
        {"word": "CNA+0x060", "name": "cna.w16", "expr": "4 * ih * iw", "occ": "all"},
        {"word": "CNA+0x090", "name": "cna.w28", "expr": "iw // 2", "occ": "all"},
        {"word": "CNA+0x094", "name": "cna.w29", "expr": "iw // 2", "occ": "all"},
        {"word": "CNA+0x098", "name": "cna.w30", "expr": "(ih + 3) // 4 - 1", "occ": "all"},
        {"word": "CNA+0x09c", "name": "cna.w31", "expr": "4 * iw - 5", "occ": "all"},
        {"word": "CORE+0x024", "name": "core.w1", "expr": G, "occ": "all"},
    ]
    if seg == "A":
        fw += [
            {"word": "DPU+0x020", "name": "dpu.w4.i0", "expr": G, "occ": [0]},
            {"word": "DPU+0x020", "name": "dpu.w4.i1", "expr": "(rows - 1) << 16 | (cols - 1)", "occ": [1]},
            {"word": "DPU+0x020", "name": "dpu.w4.i2", "expr": "0", "occ": [2]},
            {"word": "DPU+0x024", "name": "dpu.w5.i2",
             "expr": "((%s // 16 - 1) << 8 | 255) * 0x10001" % N, "occ": [2]},
            {"word": "DPU+0x028", "name": "dpu.w6.i0", "expr": G, "occ": [0]},
            {"word": "DPU+0x028", "name": "dpu.w6.i1",
             "expr": "(fac_a(%s // 16) - 1) << 16 | (fac_b(%s // 16) - 1)" % (N, N), "occ": [1]},
            {"word": "DPU+0x028", "name": "dpu.w6.i2", "expr": "0", "occ": [2]},
            {"word": "DPU+0x02c", "name": "dpu.w7.i1", "expr": N, "occ": [1]},
            {"word": "DPU+0x030", "name": "dpu.w8.i1", "expr": "0x04440000 + 32 * %s" % N, "occ": [1]},
            {"word": "DPU+0x030", "name": "dpu.w8.i3", "expr": "0x04440000 + 64 * %s + 512" % N, "occ": [3]},
            {"word": "DPU+0x038", "name": "dpu.w10.i0", "expr": N, "occ": [0]},
            {"word": "DPU+0x038", "name": "dpu.w10.i1", "expr": "%s // 16" % N, "occ": [1]},
            {"word": "DPU+0x038", "name": "dpu.w10.i2", "expr": "1", "occ": [2]},
            {"word": "DPU+0x03c", "name": "dpu.w11.i1", "expr": "15 * (%s // 16)" % N, "occ": [1]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i0", "expr": G, "occ": [0]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i1",
             "expr": "(rows - 1) << 16 | (cols - 1)", "occ": [1]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i2", "expr": "0", "occ": [2]},
            {"word": "DPU_RDMA+0x038", "name": "rdma.w5.i2",
             "expr": "(%s // 16 - 1) << 8 | 255" % N, "occ": [2]},
            {"word": "DPU_RDMA+0x054", "name": "rdma.w7.i2", "expr": "0x04440000 + 32 * %s" % N, "occ": [2]},
            {"word": "DPU_RDMA+0x054", "name": "rdma.w7.i4",
             "expr": "0x04440000 + 64 * %s + 512" % N, "occ": [4]},
        ]
    else:
        FA = "(fac_a(%s) - 1) << 16 | (fac_b(%s) - 1)" % (T, T)
        fw += [
            {"word": "DPU+0x020", "name": "dpu.w4.i0", "expr": G, "occ": [0]},
            {"word": "DPU+0x020", "name": "dpu.w4.i1", "expr": "%s - 1" % N, "occ": [1]},
            {"word": "DPU+0x020", "name": "dpu.w4.i2", "expr": "(%s // 16) << 16 | (oc - 1)" % N, "occ": [2]},
            {"word": "DPU+0x020", "name": "dpu.w4.i3", "expr": FA, "occ": [3]},
            {"word": "DPU+0x020", "name": "dpu.w4.i4", "expr": "0", "occ": [4]},
            {"word": "DPU+0x024", "name": "dpu.w5.i2", "expr": "(oc - 1 - ic) << 16 | (ic - 1)", "occ": [2]},
            {"word": "DPU+0x024", "name": "dpu.w5.i3", "expr": "255", "occ": [3]},
            {"word": "DPU+0x024", "name": "dpu.w5.i4", "expr": "((%s - 1) << 4 | 15) * 0x10001" % N, "occ": [4]},
            {"word": "DPU+0x028", "name": "dpu.w6.i0", "expr": G, "occ": [0]},
            {"word": "DPU+0x028", "name": "dpu.w6.i1", "expr": "%s - 1" % N, "occ": [1]},
            {"word": "DPU+0x028", "name": "dpu.w6.i2", "expr": FA, "occ": [2]},
            {"word": "DPU+0x028", "name": "dpu.w6.i3", "expr": "%s - 1" % N, "occ": [3]},
            {"word": "DPU+0x028", "name": "dpu.w6.i4", "expr": "0", "occ": [4]},
            {"word": "DPU+0x02c", "name": "dpu.w7.i2", "expr": "16 * %s" % T, "occ": [2]},
            {"word": "DPU+0x030", "name": "dpu.w8.i1", "expr": "0x04440000 + 512 * %s" % T, "occ": [1]},
            {"word": "DPU+0x030", "name": "dpu.w8.i3", "expr": "0x04440000 + 512 * (3 * %s + 1)" % T, "occ": [3]},
            {"word": "DPU+0x030", "name": "dpu.w8.i5", "expr": "0x04440000 + 512 * %s" % T, "occ": [5]},
            {"word": "DPU+0x030", "name": "dpu.w8.i7", "expr": "0x04440000 + 512 * (2 * %s + 1)" % T, "occ": [7]},
            {"word": "DPU+0x038", "name": "dpu.w10.i0", "expr": N, "occ": [0]},
            {"word": "DPU+0x038", "name": "dpu.w10.i1", "expr": "16 * %s" % T, "occ": [1]},
            {"word": "DPU+0x038", "name": "dpu.w10.i2", "expr": T, "occ": [2]},
            {"word": "DPU+0x038", "name": "dpu.w10.i3", "expr": "0", "occ": [3]},
            {"word": "DPU+0x038", "name": "dpu.w10.i4", "expr": "1", "occ": [4]},
            {"word": "DPU+0x03c", "name": "dpu.w11.i1", "expr": "16 * %s - oh * ow" % T, "occ": [1]},
            {"word": "DPU+0x03c", "name": "dpu.w11.i2", "expr": "15 * %s" % T, "occ": [2]},
            {"word": "DPU+0x058", "name": "dpu.w18.i3", "expr": "0x900 + 2 * ((oh * ow) % 16)", "occ": [3]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i0", "expr": G, "occ": [0]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i1", "expr": "%s - 1" % N, "occ": [1]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i2", "expr": "(%s // 16) << 16 | (oc - 1)" % N, "occ": [2]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i3", "expr": FA, "occ": [3]},
            {"word": "DPU_RDMA+0x030", "name": "rdma.w4.i4", "expr": "0", "occ": [4]},
            {"word": "DPU_RDMA+0x038", "name": "rdma.w5.i0", "expr": "oc - 1", "occ": [0]},
            {"word": "DPU_RDMA+0x038", "name": "rdma.w5.i1", "expr": "oc - 1", "occ": [1]},
            {"word": "DPU_RDMA+0x038", "name": "rdma.w5.i2", "expr": "ic - 1", "occ": [2]},
            {"word": "DPU_RDMA+0x038", "name": "rdma.w5.i3", "expr": "255", "occ": [3]},
            {"word": "DPU_RDMA+0x038", "name": "rdma.w5.i4", "expr": "((%s - 1) << 4) | 15" % N, "occ": [4]},
            {"word": "DPU_RDMA+0x054", "name": "rdma.w7.i2", "expr": "0x04440000 + 512 * %s" % T, "occ": [2]},
            {"word": "DPU_RDMA+0x054", "name": "rdma.w7.i4", "expr": "0x04440000 + 512 * (3 * %s + 1)" % T, "occ": [4]},
            {"word": "DPU_RDMA+0x054", "name": "rdma.w7.i6", "expr": "0x04440000 + 512 * %s" % T, "occ": [6]},
            {"word": "DPU_RDMA+0x054", "name": "rdma.w7.i8", "expr": "0x04440000 + 512 * (2 * %s + 1)" % T, "occ": [8]},
        ]
    _apply_oc_formulas(fw, seg)
    return {"name": "geom-driven-%s" % seg, "template_trace": template,
            "template_geometry": read_geometry(os.path.join(
                os.path.dirname(template), "..", "..", "e17", "r-target", "source.onnx"))
            if False else _template_geometry(template),
            "target_geometry": {"ih": g["ih"], "iw": g["iw"], "ic": g["ic"], "oc": g["oc"],
                                "k": g["k"], "s": g["s"], "p": g["p"]},
            "formula_words": fw,
            "frozen_values": {
                "DPU+0x030 i9 = 0x03330000": "identical in every traced geometry (A and B)",
                "DPU+0x090[*] = 0": "zero in every traced geometry",
                "everything else": "no dependence observed across the traced samples of this segmentation"},
            "acceptance": {"reference": "numpy reference from the ONNX",
                           "budget": "ref_max/256 per input",
                           "health": "0x15ad8318e64ce586 before and after every device call"}}


_TEMPLATE_GEOMETRY = {
    os.path.abspath(DEFAULT_TEMPLATE["A"]): {"ih": 20, "iw": 16, "ic": 8, "oc": 16,
                                             "k": 3, "s": 1, "p": 1},
    os.path.abspath(DEFAULT_TEMPLATE["B"]): {"ih": 14, "iw": 14, "ic": 8, "oc": 16,
                                             "k": 3, "s": 1, "p": 1},
    os.path.abspath(DEFAULT_TEMPLATE_BY_OC[("A", 8)]): {"ih": 18, "iw": 16, "ic": 8,
                                                       "oc": 8, "k": 3, "s": 1, "p": 1},
    os.path.abspath(DEFAULT_TEMPLATE_BY_OC[("A", 32)]): {"ih": 18, "iw": 16, "ic": 8,
                                                        "oc": 32, "k": 3, "s": 1, "p": 1},
    os.path.abspath(DEFAULT_TEMPLATE_BY_OC[("B", 8)]): {"ih": 14, "iw": 14, "ic": 8,
                                                       "oc": 8, "k": 3, "s": 1, "p": 1},
    os.path.abspath(DEFAULT_TEMPLATE_BY_OC[("B", 32)]): {"ih": 14, "iw": 14, "ic": 8,
                                                        "oc": 32, "k": 3, "s": 1, "p": 1},
}


def _template_geometry(template: str) -> dict:
    g = _TEMPLATE_GEOMETRY.get(os.path.abspath(template))
    if g is None:
        raise SystemExit("unknown template %r: known templates are %s"
                         % (template, sorted(_TEMPLATE_GEOMETRY)))
    return dict(g)


def default_template(seg: str, oc: int) -> str:
    try:
        return DEFAULT_TEMPLATE_BY_OC[(seg, oc)]
    except KeyError:
        raise SystemExit("no template for segmentation=%s oc=%s" % (seg, oc))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out-trace", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--template", default=None, help="override the retarget base trace")
    ap.add_argument("--compare-trace", default=None, help="reference trace for a full-plan check")
    ap.add_argument("--build", default=None, help="container to patch (produces a runnable model)")
    ap.add_argument("--build-json", default=None)
    ap.add_argument("--code-sub", default="0x1502c")
    ap.add_argument("--allow-experimental-oc", action="store_true",
                    help="enable the experimental oc=8/32 generation path (hold-out gates still apply)")
    ap.add_argument("--allow-experimental-ksp", action="store_true",
                    help="enable the experimental k/s/p fit variants")
    a = ap.parse_args()

    g = read_geometry(a.onnx, allow_experimental_oc=a.allow_experimental_oc,
                      allow_experimental_ksp=a.allow_experimental_ksp)
    seg = segmentation(g)
    template = a.template or default_template(seg, g["oc"])
    spec = build_spec(g, seg, template)
    template = cr.resolve_path(template)
    gen, rec = cr.retarget(json.load(open(template)), spec)
    json.dump(gen, open(a.out_trace, "w"), indent=1)
    env = cr.geometry_env(spec["target_geometry"])
    N = env["N"]
    out = {"onnx": os.path.abspath(a.onnx), "geometry": g, "segmentation": seg,
           "N": N, "tiles": -(-N // 16), "cols": env.get("cols"), "rows": env.get("rows"),
           "writes": len(cr.flatten(gen)), "rules": len(spec["formula_words"]),
           "template_trace": os.path.abspath(template),
           "template_trace_sha256": hashlib.sha256(open(template, "rb").read()).hexdigest(),
           "spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
           "out_trace": os.path.abspath(a.out_trace),
           "out_trace_sha256": hashlib.sha256(open(a.out_trace, "rb").read()).hexdigest()}
    print("geometry %s -> %s-type, N=%d, tiles=%d%s, %d writes, %d rules"
          % (g, seg, N, -(-N // 16),
             (", cols=%d rows=%d" % (env["cols"], env["rows"])) if seg == "A" else "",
             out["writes"], out["rules"]))
    rc = 0
    if a.compare_trace:
        diffs = cr.compare_plans(gen, json.load(open(a.compare_trace)))
        out["compare_trace"] = os.path.abspath(a.compare_trace)
        out["compare_differences"] = diffs
        print("full-plan comparison: %d difference(s)" % len(diffs))
        for d in diffs[:10]:
            print("   ", d)
        rc = 0 if not diffs else 3
    if a.build:
        # the emitter needs capstone/llvm-mc (system python); this tool needs onnx (venv)
        cmd = [os.environ.get("RK1828_EMIT_PY", "python3"), os.path.join(HERE, "rk1828_emit_minconv.py"),
               "--trace", a.out_trace, "--model", a.build, "--out",
               a.build.replace(".rknn", ".ours.rknn"), "--vector", "--runtime-branch",
               "--code-sub", a.code_sub]
        if a.build_json:
            cmd += ["--json", a.build_json]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout.strip()[-400:] or r.stderr.strip()[-400:])
        out["build"] = {"returncode": r.returncode}
        if r.returncode:
            rc = r.returncode
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
