#!/usr/bin/env python3
"""Diff two write plans field by field (address -> ordered sequence of u32 values).

The interpretation work of this project is "line up our generated plan against the
vendor one and explain every difference".  This tool is that comparison: it prints
only the addresses whose value sequences differ, with both sides, so an empty output
means the two plans are identical at register-write granularity.

Event kinds: "w" = one 32-bit write; "v"/"v16"/"v8" = vector writes with strides 4/2/1.
"""
import argparse
import json
import sys

STRIDE = {"w": None, "v": 4, "v16": 2, "v8": 1}


def flatten(trace):
    fields = {}
    for ev in trace:
        kind = ev.get("kind")
        if kind not in STRIDE:
            continue
        if kind == "w":
            fields.setdefault(ev["addr"], []).append(ev["value"] & 0xFFFFFFFF)
            continue
        st = STRIDE[kind]
        for i, word in enumerate(ev["words"]):
            fields.setdefault(ev["addr"] + st * i, []).append(word & 0xFFFFFFFF)
    return fields


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--max-report", type=int, default=40)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    ta = flatten(json.load(open(args.a)).get("trace", []))
    tb = flatten(json.load(open(args.b)).get("trace", []))
    addrs = sorted(set(ta) | set(tb))
    diffs = [(a, ta.get(a), tb.get(a)) for a in addrs if ta.get(a) != tb.get(a)]
    same = len(addrs) - len(diffs)
    print("%d addresses, %d identical, %d differing" % (len(addrs), same, len(diffs)))
    if not args.quiet:
        for a, va, vb in diffs[:args.max_report]:
            print("  %s\n     %s: %s\n     %s: %s"
                  % (hex(a), args.label_a, [hex(v) for v in (va or [])] or "(absent)",
                     args.label_b, [hex(v) for v in (vb or [])] or "(absent)"))
    return 0 if not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
