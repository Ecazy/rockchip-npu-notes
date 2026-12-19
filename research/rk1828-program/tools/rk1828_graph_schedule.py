#!/usr/bin/env python3
"""Derive a submit plan for a 2-input elementwise graph (CLAIMS item 5, small scale).

Input: a graph description (n_inputs, op, rows, cols).
Output: a plan in the same format as schedule-rules.json — the segment sequence is produced by
the recipe of C-1451/C-1453/C-1454, using the class templates of a reference container for the
payload bytes (the templates are the "kernel library", the sequence is ours).

Supported recipe (validated against the vendor compiler for Add(x,y) at 280x576):
    init                                   1 segment   (engine enable + DDMA handshake)
    per input: copy io -> stage, conv stage -> tile      2 segments each
    op: tile[*] -> out                     1 segment   (5 writes: dst + 3 sources)
    out -> io_out                          3 segments  (0x20000-byte chunks)
    epilogue                               1 segment
"""
import argparse
import json
import sys

HERE = __file__.rsplit("/", 1)[0]
sys.path.insert(0, HERE)
import rk1828_layer0_segment_gen as S
import rk1828_trace_sub as T


def derive(n_inputs, op, rows, cols):
    if op not in ("Add", "Sub", "Mul", "Div"):
        raise SystemExit("unsupported op %s" % op)
    if n_inputs != 2:
        raise SystemExit("only 2-input elementwise graphs are supported")
    seq = [("init", None)]
    for i in range(n_inputs):
        seq.append(("copy_io_to_stage", i))
        seq.append(("convert", i))
    seq.append(("op", op))
    seq += [("copy_out", k) for k in range(3)]
    seq.append(("epilogue", None))
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, help='{"n_inputs":2,"op":"Add","rows":280,"cols":576}')
    ap.add_argument("--reference-model", required=True)
    ap.add_argument("--reference-trace", required=True, help="emulated trace of the reference container")
    ap.add_argument("--out", required=True)
    ap.add_argument('--arena-size', type=lambda value: int(value, 0), help='native-DAG profile arena capacity')
    ap.add_argument('--materialize', action='store_true', help='round-trip native DAG intermediates through planar layout')
    a = ap.parse_args()

    g = json.load(open(a.graph))
    if 'nodes' in g:
        if a.arena_size is None:
            ap.error('native-DAG lowering requires --arena-size')
        from rk1828_binary_graph import lower
        profile = json.load(open(a.reference_trace))
        plan, report = lower(g, profile, a.arena_size, a.materialize)
        with open(a.out, 'w') as stream:
            json.dump(plan, stream, indent=2)
        with open(a.out + '.report.json', 'w') as stream:
            json.dump(report, stream, indent=2)
        print(json.dumps(report))
        return 0
    seq = derive(g["n_inputs"], g["op"], g["rows"], g["cols"])

    image = open(a.reference_model, "rb").read()
    trace = json.load(open(a.reference_trace))["trace"]
    segs = S.segments(trace)
    if len(segs) != len(seq):
        raise SystemExit("recipe expects %d segments, reference has %d" % (len(seq), len(segs)))

    out = []
    for (kind, _), seg in zip(seq, segs):
        out += S.emit(S.spec(seg, image), image)
    json.dump({"header": T.parse_header(image), "trace": out}, open(a.out, "w"))
    print("derived %d segments (%d events) from graph %s" % (len(seq), len(out), json.dumps(g)))


if __name__ == "__main__":
    main()
