#!/usr/bin/env python3
"""Derive descriptor geometry from a segment role and the tensor shape.

Measured on device-produced containers (CLAIMS C-1636..C-1646):

  read      0x40802215  w4 = ((rows-1)<<16) | (cols/16-1); w6 = w4;
                      w10 = ceil(rows/16)*cols; w11 = (pad16(rows)-rows)*cols/16
  compute   0x40802215  w4 = w6 = cols-1; w10 = cols; w11 = 0
  pack-in   0x40804411  w11 = -(pad16(rows)*cols/16-cols-15), in uint32 form
  pack-out  0x40804411  w4 = ((cols/G-1)<<16)|(G-1), G = 16 (cols<=256) or 32 (cols<=1024);
                        w10 = cols/16; w11 = 15*cols/16

Pack geometry is checked against multi-shape compiler artifacts (C-1712).
Non-geometry words still come from a class template. Wide output grouping uses
three measured exceptions; its general policy is unresolved. Write-back chunking
is outside this module, as is selecting the submission sequence.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_layer0_segment_gen as S

READ, COMPUTE, PACK_IN, PACK_OUT = "read", "compute", "pack-in", "pack-out"


def group_width(cols):
    if cols <= 1024:
        return 16 if cols <= 256 else 32
    measured = {1152: 48, 1280: 32, 1536: 48}
    if cols not in measured:
        raise ValueError('output grouping above 1024 columns requires a measured configuration')
    return measured[cols]


def pack_factors(elements):
    """Choose the closest ordered factor pair for the panel-count lane."""
    if elements <= 0:
        raise ValueError('factor dimensions must be positive')
    for first in range(math.isqrt(elements), 0, -1):
        if elements % first == 0:
            return first, elements // first


def apply(role, rows, cols, words):
    if rows <= 0 or cols <= 0 or cols % 16:
        raise ValueError('requires positive rows and a positive multiple of 16 columns')
    padded_rows = (rows + 15) // 16 * 16
    row_tiles = padded_rows // 16
    w = list(words)
    if role == READ:
        w[4] = ((rows - 1) << 16) | (cols // 16 - 1)
        w[6] = w[4]
        w[10] = row_tiles * cols
        w[11] = (padded_rows - rows) * (cols // 16)
    elif role == COMPUTE:
        w[4] = cols - 1
        extent = padded_rows - 1
        w[5] = (extent << 16) | extent
        w[6] = cols - 1
        w[10] = cols
        w[11] = 0
    elif role == PACK_IN:
        w[4] = (padded_rows - 1) << 16
        dup = cols // 2 - 1
        w[5] = (dup << 16) | dup
        w[6] = (row_tiles - 1) << 16
        w[7] = padded_rows * row_tiles
        w[9] = cols - 1
        w[10] = 1
        w[11] = (-(padded_rows * cols // 16 - cols - 15)) & 0xFFFFFFFF
    elif role == PACK_OUT:
        g = group_width(cols)
        w[4] = ((cols // g - 1) << 16) | (g - 1)
        extent = padded_rows // 2 - 1
        w[5] = (extent << 16) | extent
        first, second = pack_factors(cols // 16)
        w[6] = ((first - 1) << 16) | (second - 1)
        w[7] = row_tiles * cols
        w[9] = 0
        w[10] = cols // 16
        w[11] = 15 * cols // 16
    else:
        raise SystemExit("unknown role " + repr(role))
    return w


def classify(words):
    if len(words) < 12:
        return None
    if words[0] == 0x40802215:
        return COMPUTE if words[11] == 0 else READ
    if words[0] == 0x40804411:
        if words[1] != 0x0927BDEF:
            return None
        return PACK_OUT if words[9] == 0 else PACK_IN
    return None


def descriptors(container, emu):
    img = open(container, "rb").read()
    trace = json.load(open(emu))["trace"]
    out = []
    for seg in S.segments(trace):
        spec = S.spec(seg, img)
        vec = [p for p in spec["parts"] if p["part"] == "v" and p["addr"] == 0xFFF04010]
        if vec:
            out.append([int(x) for x in vec[0]["words"]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=(READ, COMPUTE, PACK_IN, PACK_OUT))
    ap.add_argument("--rows", type=int)
    ap.add_argument("--cols", type=int)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--container")
    ap.add_argument("--emulate")
    ap.add_argument("--template")
    ap.add_argument("--template-emulate")
    a = ap.parse_args()

    if not a.check:
        words = apply(a.role, a.rows, a.cols, [0] * 40)
        print("%s rows=%d cols=%d -> w4=%#010x w6=%#010x w10=%#x w11=%#x"
              % (a.role, a.rows, a.cols, words[4], words[6], words[10], words[11]))
        return 0

    tgt = descriptors(a.container, a.emulate)
    tmpl = descriptors(a.template, a.template_emulate)
    checked = bad = 0
    for words in tgt:
        role = classify(words)
        if role is None:
            continue
        base = next((t for t in tmpl if classify(t) == role), None)
        if base is None:
            continue
        want = apply(role, a.rows, a.cols, base)
        diff = [(i, hex(words[i]), hex(want[i])) for i in range(min(len(words), len(want)))
                if words[i] != want[i]]
        checked += 1
        print("%-9s %s %s" % (role, "ok" if not diff else "differs", "" if not diff else diff))
        bad += 1 if diff else 0
    print("segments checked %d, differing %d" % (checked, bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
