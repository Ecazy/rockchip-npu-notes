#!/usr/bin/env python3
"""Segment a layer plan into hardware submissions and describe each one.

Why: replacing a whole layer plan piece by piece needs a unit of replacement and a name for
each unit.  A submission is the interval between two kick writes (0xFFF00808); what it *is*
follows from its descriptor words and from the internal buffers its address words name, not
from any vendor source listing.

The signature of a submission is:
  w0        DPU+0x010 lane 0 -- the op class flag word (0x40802290 = conv/GEMM,
            0x40802215 = 2-operand elementwise, 0x40802211 = 1-operand, ...)
  w4        DPU+0x010 lane 4
  w16/w17   DPU+0x010 lanes 16/17 -- block counts seen to track N and channel blocks
  rdma      number of words in the DPU_RDMA+0x20 group (0 when the instance has no RDMA leg)
  src       the {slot,addend} pairs of this submission's runtime address words
  kick      the value written to 0xFFF00808

Usage:
  python3 tools/rk1828_layer0_segments.py --plan P.json --json out.json
  python3 tools/rk1828_layer0_segments.py --plan P.json --compare OTHER.json   # masked diff
"""
import argparse, collections, json, sys

BLOCKS = [(0xFFF00000, "PC"), (0xFFF01000, "CNA"), (0xFFF03000, "CORE"),
          (0xFFF04000, "DPU"), (0xFFF05000, "DPU_RDMA"), (0xFFF02400, "DDMA")]


def block_of(addr):
    if addr is None:
        return "-"
    for base, name in BLOCKS:
        if base <= addr < base + 0x1000:
            return name
    return "low" if addr < 0x1000 else hex(addr)


def submissions(trace):
    out, cur = [], []
    for ev in trace:
        cur.append(ev)
        if ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def signature(sub):
    groups = {ev["addr"]: [int(w) for w in ev["words"]] for ev in sub if ev.get("kind") == "v"}
    d = groups.get(0xFFF04010, [])
    return {"w0": hex(d[0]) if d else None,
            "w4": hex(d[4]) if len(d) > 4 else None,
            "w16": hex(d[16]) if len(d) > 16 else None,
            "w17": hex(d[17]) if len(d) > 17 else None,
            "rdma_words": len(groups.get(0xFFF05020, [])),
            "dpu_words": len(d),
            "kick": next((hex(ev.get("value") or 0) for ev in sub
                          if ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808), None),
            "src": sorted({(ev["src"]["slot"], ev["src"]["addend"])
                           for ev in sub if isinstance(ev.get("src"), dict)}),
            "blocks": dict(collections.Counter(block_of(ev.get("addr")) for ev in sub
                                               if ev.get("kind") in ("w", "v")))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--variance", action="store_true",
                    help="per-lane statistics of the DPU+0x010 group over all submissions")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    subs = submissions(plan["trace"])
    recs = []
    for i, s in enumerate(subs):
        r = signature(s)
        r["index"] = i
        r["events"] = len(s)
        recs.append(r)
    rec = {"plan": a.plan, "submissions": len(subs),
           "kicks": sum(1 for s in subs for ev in s
                        if ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808),
           "segments": recs}
    if a.compare:
        other = submissions(json.load(open(a.compare))["trace"])
        cmp_rows = []
        for i in range(min(len(subs), len(other))):
            ga = {ev["addr"]: [int(w) for w in ev["words"]] for ev in subs[i] if ev.get("kind") == "v"}
            gb = {ev["addr"]: [int(w) for w in ev["words"]] for ev in other[i] if ev.get("kind") == "v"}
            rows = {}
            for addr in sorted(set(ga) & set(gb)):
                diff = [(j, ga[addr][j], gb[addr][j]) for j in range(len(ga[addr]))
                        if ga[addr][j] != gb[addr][j]]
                rows[hex(addr)] = {"lanes": len(ga[addr]), "differing": len(diff),
                                   "first": [[j, hex(x), hex(y)] for j, x, y in diff[:6]]}
            cmp_rows.append({"index": i, "groups": rows,
                             "same_src": signature(subs[i])["src"] == signature(other[i])["src"]})
        rec["compare"] = {"other": a.compare, "rows": cmp_rows}
    if a.variance:
        rows = []
        for s in subs:
            g = {ev["addr"]: [int(w) for w in ev["words"]] for ev in s if ev.get("kind") == "v"}
            d = g.get(0xFFF04010)
            if d:
                rows.append(d)
        n = max((len(r) for r in rows), default=0)
        lanes = []
        for i in range(n):
            vals = collections.Counter(r[i] for r in rows if len(r) > i)
            lanes.append({"lane": i, "distinct": len(vals),
                          "top": [[hex(v), c] for v, c in vals.most_common(3)]})
        rec["variance"] = {"dpu_submissions": len(rows), "lanes": lanes,
                           "varying": [l["lane"] for l in lanes if l["distinct"] > 1],
                           "constant": [l["lane"] for l in lanes if l["distinct"] == 1]}
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=1)
    # compact human output
    if a.variance:
        v = rec["variance"]
        print("dpu submissions", v["dpu_submissions"], "varying lanes", v["varying"])
        for l in v["lanes"]:
            if l["distinct"] > 1:
                print("  lane %-2d distinct %-2d %s" % (l["lane"], l["distinct"], l["top"]))
    elif not a.compare:
        for r in recs:
            print("%3d ev=%-3d w0=%s w4=%s w16=%s rdma=%d kick=%s src=%s" %
                  (r["index"], r["events"], r["w0"], r["w4"], r["w16"], r["rdma_words"],
                   r["kick"], [(s, hex(v)) for s, v in r["src"]]))
    else:
        for row in rec["compare"]["rows"]:
            print(row["index"], {k: v["differing"] for k, v in row["groups"].items()},
                  "src_same", row["same_src"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
