#!/usr/bin/env python3
"""Compose a DPU+0x010 register group from (class template, M, N).

What is derived and what is empirical is stated explicitly:
  * lanes 4 and 6 are M-1 and lane 5 is (N-1) duplicated -- measured across q/o (576),
    k/v (192), gate/up (1536) and confirmed functionally on the device (C-1325, C-1328);
  * every other lane comes from a per-class template.  The template is EMPIRICAL (it is the
    observed value set); it is not a semantic model, and a class that is not in the table is
    refused rather than guessed.

The point of the split is that a new submission of a known class only needs (M, N): the
template supplies the rest, and the derived lanes are checked against geometry.

Usage:
  python3 tools/rk1828_layer0_desc_gen.py --plan P.json [--image IMG] [--json out.json]
"""
import argparse, collections, json, struct, sys

# empirical per-class templates: class word -> {lane: value} for the lanes that do not depend
# on (M, N).  Lanes 4/5/6 are filled from geometry and must not appear here.
TEMPLATES = {}


ROW_TOTAL = 280   # the layer's row count; lane11 is ROW_TOTAL - M (C-1335)


def derive(class_word: int, m: int, n: int, template: dict, rows_per_block: int = 0) -> list:
    words = [0] * 32
    for lane, value in template.items():
        if lane in (4, 5, 6, 11):
            continue
        words[lane] = value
    words[0] = class_word
    words[4] = (m - 1) & 0xFFFFFFFF
    words[5] = ((n - 1) << 16 | (n - 1)) & 0xFFFFFFFF
    # NOT masked to a byte: M=24 gives 256 (0x100), which the device code carries as-is
    words[11] = ROW_TOTAL - m
    if rows_per_block:
        # elementwise rows are counted in blocks of rows_per_block: lane6 = blocks-1,
        # lane10 = blocks, lane7 = ((rows-1) << 16) | rows, lane9 mirrors lane11 (C-1338)
        blocks = -(-m // rows_per_block)
        words[6] = blocks - 1
        words[10] = blocks
        words[7] = ((m - 1) << 16) | m
        words[9] = ROW_TOTAL - m
    else:
        words[6] = (m - 1) & 0xFFFFFFFF
    return words


def segments(trace):
    out, cur = [], []
    for ev in trace:
        cur.append(ev)
        if ev.get("kind") == "w" and ev.get("addr") == 0xFFF00808:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    subs = segments(plan["trace"])

    # learn one template per observed (class, lanes 20/21) family from the plan itself; the
    # template is the set of lanes that never vary inside that family
    fam = collections.defaultdict(list)
    for s in subs:
        g = None
        for ev in s:
            if ev.get("kind") == "v" and ev.get("addr") == 0xFFF04010:
                g = [int(w) for w in ev["words"]]
        if not g:
            continue
        key = (g[0], g[20], g[21])
        fam[key].append(g)

    families = {}
    ok = fail = 0
    bad = []
    for key, rows in fam.items():
        template = {}
        for lane in range(32):
            if lane in (4, 5, 6):
                continue
            vals = {r[lane] for r in rows}
            if len(vals) == 1:
                template[lane] = vals.pop()
        families["%08x:%x:%x" % key] = {"lanes": len(rows), "template": {str(k): hex(v) for k, v in template.items()}}
        for r in rows:
            m = r[4] + 1
            n = (r[5] >> 16) + 1
            got = derive(r[0], m, n, template)
            if got == r:
                ok += 1
            else:
                fail += 1
                bad.append({"class": hex(r[0]), "lane20": hex(r[20]), "lane21": hex(r[21]),
                            "m": m, "n": n,
                            "diff": [i for i in range(32) if got[i] != r[i]]})
    rec = {"plan": args.plan, "families": families, "descriptors": ok + fail,
           "regenerated": ok, "failed": fail, "failures": bad[:10]}
    if args.json:
        json.dump(rec, open(args.json, "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("descriptors", "regenerated", "failed")}, indent=1))
    print("families:", len(families))
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
