#!/usr/bin/env python3
"""Static interval allocator for internal buffers (goal phase 1).

The current generator gives every tensor a WHOLE slot of one fixed size and reuses slots by
liveness (`fuse.allocation`).  This allocator works on BYTES: each tensor gets a [start, end)
range inside one region, and a range is reusable as soon as its tensor is dead.

Placement is a static two-order best-of: by first use, and largest-first.  Taking the better peak
makes byte-level allocation never worse than the whole-slot scheme on the inventories we measured
(the largest-first order matters when live tensors differ a lot in size).

Input  (JSON): {"region_bytes": int, "tensors": [{"name": str, "bytes": int, "live": [first, last]}]}
Output (JSON): offsets per tensor, peak bytes, whole-slot peak for contrast, and the gain.

`live` uses instance indices; a tensor is live on the closed interval [first, last].
"""
import argparse, json, sys


def _align(n, alignment):
    return (n + alignment - 1) // alignment * alignment


def _place(tensors, alignment, order):
    placed, peak = [], 0
    for t in order:
        size = _align(int(t["bytes"]), alignment)
        lo, hi = int(t["live"][0]), int(t["live"][1])
        if hi < lo:
            raise SystemExit("%s: live range %s is inverted" % (t["name"], t["live"]))
        cand = 0
        while True:
            cand = _align(cand, alignment)
            clash = None
            for s, e, f, l, _nm in placed:
                if (not (hi < f or lo > l)) and cand < e and cand + size > s:
                    clash = e
                    break
            if clash is None:
                break
            cand = clash
        placed.append((cand, cand + size, lo, hi, t["name"]))
        peak = max(peak, cand + size)
    return placed, peak


def allocate(tensors, region_bytes=0, alignment=512):
    if not tensors:
        return {"region_bytes": region_bytes, "alignment": alignment, "peak_bytes": 0,
                "fits": True if region_bytes else None, "offsets": {}, "ranges": []}
    orders = [sorted(tensors, key=lambda x: (x["live"][0], x["name"])),
              sorted(tensors, key=lambda x: (-int(x["bytes"]), x["live"][0], x["name"]))]
    placed, peak = min((_place(tensors, alignment, o) for o in orders), key=lambda p: p[1])
    return {"region_bytes": region_bytes, "alignment": alignment, "peak_bytes": peak,
            "fits": (peak <= region_bytes) if region_bytes else None,
            "offsets": {nm: s for s, _e, _f, _l, nm in placed},
            "ranges": sorted([[s, e, nm] for s, e, _f, _l, nm in placed])}


def whole_slot_peak(tensors):
    """Peak of the current scheme: one fixed slot per live tensor, slot = largest tensor."""
    if not tensors:
        return 0, 0
    slot = max(int(t["bytes"]) for t in tensors)
    events = []
    for t in tensors:
        events.append((int(t["live"][0]), +1))
        events.append((int(t["live"][1]) + 1, -1))
    events.sort()
    live = peak = 0
    for _at, d in events:
        live += d
        peak = max(peak, live)
    return peak * slot, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--json", dest="out", default="")
    ap.add_argument("--alignment", type=int, default=512)
    a = ap.parse_args()
    spec = json.loads(open(a.inp).read())
    tensors = spec["tensors"]
    rec = allocate(tensors, int(spec.get("region_bytes") or 0), a.alignment)
    slot_peak, slot_live = whole_slot_peak(tensors)
    rec["whole_slot_peak_bytes"] = slot_peak
    rec["whole_slot_live"] = slot_live
    rec["gain"] = (slot_peak / rec["peak_bytes"]) if rec["peak_bytes"] else None
    print("tensors %d | byte-level peak %d B | whole-slot peak %d B (%d live) | gain %.2fx"
          % (len(tensors), rec["peak_bytes"], slot_peak, slot_live, rec["gain"] or 0))
    if rec["fits"] is not None:
        print("fits in %d B: %s" % (rec["region_bytes"], rec["fits"]))
    if a.out:
        open(a.out, "w").write(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
