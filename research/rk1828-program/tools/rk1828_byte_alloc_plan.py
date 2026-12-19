#!/usr/bin/env python3
"""Rewrite a plan onto byte-level internal offsets (goal phases 1-4).

Pipeline: buffer inventory -> rk1828_interval_alloc.allocate -> rewrite `src.addend`.

Two inventory modes:

  bases   (default) the resource is a PHYSICAL BUFFER.  The generator double-buffers, so one base
          serves y1, y3, y5, y7; its live range is the union over everything parked there.  Allocating
          per logical tensor instead lets the allocator collapse those onto one offset and destroys
          the double buffering -- that produced max|d|=2.567 on device (C-496).

  tensors the resource is a logical tensor (only sound for plans that never share a base).

A buffer's SIZE comes from its own write descriptors and is OFFSET-INDEPENDENT (C-499): a
row-structured DPU write covers rows x (len*2 + gap*2) bytes, while a whole-block copy (`rows = 0`)
is sized at one buffer (`fallback`).  Deriving sizes from reader extents instead would make them
move with the buffer and the re-placement check could never be idempotent.

`--check` re-analyses the output and asserts the peak is stable (the offline self-check).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_interval_alloc as ia
import rk1828_lifetimes as lt

OUT, RD = lt.OUT, lt.RD


def _desc(ins):
    """(rows, elements_per_row, gap_elements) from one instance, or None when it is not row-structured."""
    w = {}
    for a, v, _s in lt._flat(ins):
        if a in (0xFFF04024, 0xFFF04038, 0xFFF0403C):
            w[a] = v
    if 0xFFF04038 not in w or 0xFFF04024 not in w:
        return None
    rows = w[0xFFF04038]
    if not rows:
        return None
    per_row = (w[0xFFF04024] & 0xFFFF) + 1
    return rows, per_row, w.get(0xFFF0403C, 0)


def base_spans(trace, fallback=0):
    """base -> bytes, from the writer descriptors only (offset-independent)."""
    spans = {}
    for ins in lt.instances(trace):
        base = None
        for a, _v, s in lt._flat(ins):
            if a == OUT and (s or {}).get("slot") == "internal_addr":
                base = int(s.get("addend") or 0)
                break
        if base is None:
            continue
        d = _desc(ins)
        if d is None:
            spans.setdefault(base, 0)
            continue
        rows, per_row, gap = d
        spans[base] = max(spans.get(base, 0), rows * (per_row * 2 + gap * 2))
    floor = fallback or max(list(spans.values()) + [0])
    # an explicit floor wins: a whole-block copy can move more than its own write descriptor says
    return {b: (max(v, floor) if fallback else (v if v else floor)) for b, v in spans.items()}


def base_inventory(trace, spans):
    """Time-aware base inventory; the ownership rule lives in rk1828_lifetimes (C-501)."""
    tensors, unmatched = lt.analyse(trace, 0, spans)
    if unmatched:
        raise SystemExit("refusing: %d read(s) match no existing buffer: %s"
                         % (len(unmatched), unmatched[:4]))
    return tensors




def rewrite(plan, mode="bases", bytes_per_tensor=0, alignment=512, margin=4096):
    trace = plan["trace"]
    if mode == "bases":
        spans = base_spans(trace, bytes_per_tensor)
        if not spans:
            raise SystemExit("no internal output descriptors found")
        tensors = base_inventory(trace, spans)
    else:
        if bytes_per_tensor <= 0:
            raise SystemExit("--bytes is required in tensors mode")
        tensors, unmatched = lt.analyse(trace, bytes_per_tensor)
        if unmatched:
            raise SystemExit("refusing: %d read(s) match no tensor: %s" % (len(unmatched), unmatched[:4]))
        spans = {t["base"]: bytes_per_tensor for t in tensors}
    rec = ia.allocate([{k: t[k] for k in ("name", "bytes", "live")} for t in tensors], 0, alignment)
    new_base = {k: int(v) for k, v in rec["offsets"].items()}
    old_base = {t["name"]: t["base"] for t in tensors}
    created = {t["base"]: t["live"][0] for t in tensors}
    bases = sorted(created)

    def owner(x, k):
        # TIME-AWARE (C-501): a buffer only exists from its first write onwards, so an access at
        # instance k can never be rewritten through a buffer created later.
        cand = [b for b in bases if b <= x < b + spans[b] and created[b] <= k]
        return max(cand, key=lambda b: created[b]) if cand else None

    changed = 0
    for k, ins in enumerate(lt.instances(plan["trace"])):
      for e in ins:
        src = e.get("src") if isinstance(e, dict) else None
        if not isinstance(src, dict) or src.get("slot") != "internal_addr":
            continue
        x = int(src.get("addend") or 0)
        b = owner(x, k)
        if b is None:
            if x:
                raise SystemExit("refusing: addend 0x%x at instance %d matches no existing buffer" % (x, k))
            continue
        name = next(n for n, v in old_base.items() if v == b)
        src["addend"] = new_base[name] + (x - b)
        changed += 1
    internal_size = int(rec["peak_bytes"]) + margin
    plan.setdefault("fuse", {})["internal_size"] = internal_size
    report = {"mode": mode, "peak_bytes": int(rec["peak_bytes"]), "internal_size": internal_size,
              "alignment": alignment, "margin": margin, "rewritten": changed,
              "buffers": len(tensors), "old_base": old_base, "new_base": new_base,
              "spans": {hex(k): v for k, v in spans.items()},
              "lifetimes": {t["name"]: t["live"] for t in tensors}}
    return plan, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("bases", "tensors"), default="bases")
    ap.add_argument("--bytes", type=int, default=0,
                    help="buffer size for whole-block copies, or bytes per tensor in tensors mode")
    ap.add_argument("--alignment", type=int, default=512)
    ap.add_argument("--margin", type=int, default=4096)
    ap.add_argument("--json", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    plan = json.loads(open(a.plan).read())
    out, rep = rewrite(plan, a.mode, a.bytes, a.alignment, a.margin)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("mode %s | buffers %d | peak %d B | internal_size %d | rewritten %d"
          % (rep["mode"], rep["buffers"], rep["peak_bytes"], rep["internal_size"], rep["rewritten"]))
    print("spans:", rep["spans"])
    print("old bases:", {k: hex(v) for k, v in sorted(rep["old_base"].items())})
    print("new bases:", {k: hex(v) for k, v in sorted(rep["new_base"].items())})
    if a.check:
        _o2, rep2 = rewrite(json.loads(json.dumps(out)), a.mode, a.bytes, a.alignment, a.margin)
        print("CHECK peak stable: %s (%d vs %d)" % (rep2["peak_bytes"] == rep["peak_bytes"],
                                                    rep2["peak_bytes"], rep["peak_bytes"]))
        if rep2["peak_bytes"] != rep["peak_bytes"]:
            return 1
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
