#!/usr/bin/env python3
"""Lifetime analysis for a plan's internal buffers (goal phase 3).

Ownership is EXPLICIT and TIME-AWARE (C-501):

  * a buffer exists from its FIRST write instance onwards;
  * a read at instance k belongs to the most recently created buffer that was already written
    at or before k -- a read can never belong to a buffer created later (that produced inverted
    lifetimes like [2, 0] while still reporting "no unmatched reads");
  * a buffer's live range covers ALL its writes, not just the first one: a re-write after the last
    read still needs the storage, otherwise two buffers get the same address and the later write
    clobbers the other one.

Ownership cannot be decided by address containment alone: the generator parks the delivery staging
tensor 512 bytes inside a compute slot, so ranges overlap almost entirely.

Output feeds rk1828_interval_alloc: [{"name", "bytes", "live": [first, last]}]
"""
import argparse, json, sys

KICK = 0xFFF00808
OUT = 0xFFF04030
RD = 0xFFF05054


def _flat(seq):
    out = []
    for e in seq:
        if e.get("kind") == "w":
            out.append((e["addr"], e.get("value") or 0, e.get("src")))
        elif e.get("kind") in ("v", "v16", "v8"):
            st = 4 if e["kind"] == "v" else (2 if e["kind"] == "v16" else 1)
            for i, x in enumerate(e.get("words") or []):
                out.append((e["addr"] + st * i, x, None))
    return out


def instances(trace):
    out, cur = [], []
    for e in trace:
        cur.append(e)
        if e.get("kind") == "w" and e.get("addr") == KICK:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def analyse(trace, bytes_per_tensor, spans=None):
    """Time-aware inventory.  `spans` overrides the per-buffer size (defaults to bytes_per_tensor)."""
    inst = instances(trace)
    writes, names = {}, {}
    for k, ins in enumerate(inst):
        for a, _v, s in _flat(ins):
            if a == OUT and (s or {}).get("slot") == "internal_addr":
                b = int(s.get("addend") or 0)
                if b not in writes:
                    writes[b] = []
                    names[b] = "t%d_%x" % (len(writes) - 1, b)
                writes[b].append(k)
    size = lambda b: (spans or {}).get(b, bytes_per_tensor)
    reads, unmatched = {b: [] for b in writes}, []
    for k, ins in enumerate(inst):
        for a, _v, s in _flat(ins):
            if a != RD or (s or {}).get("slot") != "internal_addr":
                continue
            x = int(s.get("addend") or 0)
            cand = [b for b in writes if b <= x < b + size(b) and min(writes[b]) <= k]
            if not cand:
                unmatched.append((k, hex(x)))
                continue
            owner = max(cand, key=lambda b: min(writes[b]))
            reads[owner].append(k)
    tensors = []
    for b in sorted(writes, key=lambda b: min(writes[b])):
        first = min(writes[b])
        last = max(writes[b] + reads[b])
        tensors.append({"name": names[b], "bytes": size(b), "live": [first, last], "base": b,
                        "writes": sorted(set(writes[b])), "readers": sorted(set(reads[b]))})
    for t in tensors:
        if t["live"][1] < t["live"][0]:
            raise SystemExit("inverted lifetime for %s: %s" % (t["name"], t["live"]))
    return tensors, unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--bytes", type=int, required=True, help="bytes per tensor")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    plan = json.loads(open(a.plan).read())
    tensors, unmatched = analyse(plan["trace"], a.bytes)
    for t in tensors:
        print("  %-10s base 0x%06x live [%d, %d] writes %s readers %s"
              % (t["name"], t["base"], t["live"][0], t["live"][1], t["writes"], t["readers"]))
    peak = 0
    for k in range(max((t["live"][1] for t in tensors), default=0) + 1):
        peak = max(peak, sum(1 for t in tensors if t["live"][0] <= k <= t["live"][1]))
    print("tensors %d | peak concurrent %d | unmatched reads %d" % (len(tensors), peak, len(unmatched)))
    if unmatched:
        print("  unmatched:", unmatched[:6])
    if a.json:
        open(a.json, "w").write(json.dumps({"tensors": tensors, "unmatched": unmatched}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
