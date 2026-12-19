#!/usr/bin/env python3
"""Identity ("blocked") delivery: a PLAN TRANSFORM, not a per-model patch.

The vendor delivery stage rotates the producer's output through three internal staging copies and
then streams it to the io slot in chunks (that rotation IS the planar rearrange -- C-452/C-453).
To deliver the producer's own bytes instead, drop the staging instances and point the io copies
at the producer's output buffer.

The producer output slot, the chunk size and the io copy list are all read from the plan itself,
so the transform does not depend on the node count, the op or a hand-maintained slot table.

APPLICABILITY (C-471, device-tested) -- READ THIS BEFORE USING IT ON A NEW PRODUCER:

    The transform is valid only where the producer's delivery stage is a NO-OP rearrangement, i.e.
    an ELEMENTWISE producer whose output is already in the consumer's blocked order.
    Verified working: mul576 / mul1536 (C-459, C-461: blocked delivery bit-identical to the packed
    mirror; -45 ms/layer in place).  Verified NOT working: nk0 (1x1 conv) and ndown (1536->576
    GEMM) -- their staging instances carry real work or a genuine permute, so dropping them gives
    a different byte order (nk0 max|d|=7.727, ndown max|d|=30.08).

    No metadata flag separates the two cases, so a new producer must be checked on device against
    an independent reference before the transform is trusted for it.

Invariants a caller should assert:

    instances_after == nodes + copies + 1                      (tail preserved)
    every io copy reads [producer, producer + span)            (check_source_spans)
"""
import argparse, copy, json, sys
from pathlib import Path

KICK = 0xFFF00808
OUT = 0xFFF04030
RD = 0xFFF05054
LEN_RDMA = 0xFFF05038


def instances(trace):
    out, cur = [], []
    for e in trace:
        cur.append(e)
        if e.get("kind") == "w" and e.get("addr") == KICK:
            out.append(cur); cur = []
    if cur: out.append(cur)
    return out


def word(seq, addr):
    for e in seq:
        if e.get("kind") == "w" and e.get("addr") == addr:
            return e
    return None


def _ref(seq, addr):
    """(container, key) that holds the value written to `addr`, bursts included; or None."""
    for e in seq:
        if e.get("kind") == "w" and e.get("addr") == addr:
            return e, "value"
        if e.get("kind") in ("v", "v16", "v8"):
            st = 4 if e["kind"] == "v" else (2 if e["kind"] == "v16" else 1)
            for i, x in enumerate(e.get("words") or []):
                if e["addr"] + st * i == addr:
                    return e["words"], i
    return None


def _flat(seq):
    """Every (address, value, src) a sequence of events writes, bursts expanded."""
    out = []
    for e in seq:
        if e.get("kind") == "w":
            out.append((e["addr"], e.get("value") or 0, e.get("src")))
        elif e.get("kind") in ("v", "v16", "v8"):
            st = 4 if e["kind"] == "v" else (2 if e["kind"] == "v16" else 1)
            for i, x in enumerate(e.get("words") or []):
                out.append((e["addr"] + st * i, x, None))
    return out


def classify(inst):
    """(writes_io, reads_internal, writes_internal)"""
    o, r = word(inst, OUT), word(inst, RD)
    w_io = bool(o) and str((o.get("src") or {}).get("slot", "")).startswith("io_addr")
    r_int = bool(r) and (r.get("src") or {}).get("slot") == "internal_addr"
    w_int = bool(o) and (o.get("src") or {}).get("slot") == "internal_addr"
    return w_io, r_int, w_int


def transform(plan, nodes_override=0):
    """Drop the staging rotation, keep the plan's own node instances, retarget the io copies.

    The node count comes from the plan's OWN metadata (fuse.n_nodes) unless the caller states it;
    the tool refuses rather than guessing.
    """
    trace = plan["trace"]
    inst = instances(trace)
    fuse = plan.get("fuse") or {}
    n_nodes = int(nodes_override or fuse.get("n_nodes") or 0)
    if n_nodes <= 0:
        raise SystemExit("plan carries no fuse.n_nodes; refusing to guess the compute count")
    if len(inst) < n_nodes + 3:
        raise SystemExit("plan has %d instances but claims %d nodes" % (len(inst), n_nodes))
    body, tail = inst[:-1], inst[-1]
    compute = body[:n_nodes]
    copies = [i for i in body[n_nodes:] if classify(i)[0]]
    staging = [i for i in body[n_nodes:] if not classify(i)[0]]
    node_out = word(compute[-1], OUT)
    if node_out is None:
        raise SystemExit("last node instance has no output pointer")
    slot_addend = int((node_out.get("src") or {}).get("addend") or 0)
    w = [int((word(c, OUT).get("src") or {}).get("addend") or 0) for c in copies]
    chunk = w[1] - w[0] if len(w) > 1 else 0
    if chunk <= 0:
        raise SystemExit("cannot infer the chunk size from the io copies: %s" % w)
    for k, c in enumerate(copies):
        e = word(c, RD)
        e["src"] = {"slot": "internal_addr", "addend": slot_addend + k * chunk}
        e["value"] = 0
    new_trace = [x for ins in compute + copies + [tail] for x in ins]
    return new_trace, {"nodes_kept": len(compute), "staging_dropped": len(staging),
                       "copies": len(copies), "producer_addend": slot_addend, "chunk": chunk,
                       "write_offsets": w, "instances_before": len(inst),
                       "instances_after": len(compute) + len(copies) + 1}


def check_source_spans(trace, producer_addend, span):
    """Every delivery copy's source range must lie inside the producer span (C-466/C-467)."""
    inst = instances(trace)
    bad, rows = [], []
    for k, ins in enumerate(inst[:-1]):
        f = {a: (v, s) for a, v, s in _flat(ins)}
        if RD not in f or LEN_RDMA not in f:
            continue
        src = f[RD][1] or {}
        if src.get("slot") != "internal_addr":
            continue
        start = int(src.get("addend") or 0)
        length = (f[LEN_RDMA][0] + 1) * 2
        end = start + length
        rows.append((k, start, length, end))
        if start < producer_addend or end > producer_addend + span:
            bad.append(k)
    return {"producer": [producer_addend, span], "copies": rows, "violations": bad,
            "ok": not bad}


def rebuild_copies(trace, out_elems, chunk=65536, nodes=None):
    """Rebuild the delivery as N explicit chunks (C-509, generalised).

    Some vendor plans leave the length words of several delivery copies unprogrammed, so whole
    chunks are never transferred (1536-wide produced an all-zero output that way).  This rebuilds
    the delivery from a copy instance that DOES carry a length, cloned to cover `out_elems`:

        out_elems = q * chunk + r      ->  q copies of `chunk` plus one of `r`

    Invariants asserted here, and the contract a caller can rely on:
      * the chunks sum to `out_elems` (full coverage),
      * write offsets are k*chunk*2, read offsets are producer + k*chunk*2 (no overlap between
        a chunk's read range and the next chunk's write range),
      * every read stays inside [producer, producer + out_elems*2) (no overrun).
    """
    inst = instances(trace)
    n = int(nodes if nodes is not None else 0)
    if not n:
        raise SystemExit("rebuild_copies needs the compute instance count")
    compute, tail = inst[:n], inst[-1]
    copies = [i for i in inst[n:-1] if classify(i)[0]]
    if not copies:
        raise SystemExit("no io copy instance to use as a template")
    def length_of(ins):
        ref = _ref(ins, LEN_RDMA)
        if ref is None:
            return None
        holder, key = ref
        return (holder[key] or 0) + 1
    template = next((c for c in copies if length_of(c) == chunk), None)
    if template is None:
        template = next((c for c in copies if length_of(c)), None)
    if template is None:
        raise SystemExit("no copy instance carries a length word")
    producer = int((word(compute[-1], OUT).get("src") or {}).get("addend") or 0)
    chunks, left = [], int(out_elems)
    if left <= 0:
        raise SystemExit("out_elems must be positive")
    while left > 0:
        take = min(chunk, left)
        chunks.append(take)
        left -= take
    if sum(chunks) != out_elems:
        raise SystemExit("chunk plan does not cover out_elems")
    new_copies = []
    for k, take in enumerate(chunks):
        ins = copy.deepcopy(template)
        for a, v, _s in _flat(ins):
            pass
        off = k * chunk * 2
        out_w = word(ins, OUT)
        rd_w = word(ins, RD)
        refs = {a: _ref(ins, a) for a in (0xFFF04024, LEN_RDMA, 0xFFF04038, 0xFFF0403C)}
        if out_w is None or rd_w is None or refs[0xFFF04024] is None or refs[LEN_RDMA] is None:
            raise SystemExit("template copy lacks a required descriptor word")
        # keep the template's own output slot: a one-input container delivers through io_addr1,
        # a two-input one through io_addr2 (hardcoding a2 zeroed every one-input build -- C-517).
        out_slot = (out_w.get("src") or {}).get("slot") or "io_addr2"
        out_w["src"] = {"slot": out_slot, "addend": off}
        rd_w["src"] = {"slot": "internal_addr", "addend": producer + off}
        h, k_ = refs[0xFFF04024]; h[k_] = (take - 1) | ((take - 1) << 16)
        h, k_ = refs[LEN_RDMA]; h[k_] = take - 1
        if refs[0xFFF04038] is not None:
            h, k_ = refs[0xFFF04038]; h[k_] = 1
        if refs[0xFFF0403C] is not None:
            h, k_ = refs[0xFFF0403C]; h[k_] = 0
        new_copies.append(ins)
    total_bytes = out_elems * 2
    for k, take in enumerate(chunks):
        start = producer + k * chunk * 2
        end = start + take * 2
        if end > producer + total_bytes:
            raise SystemExit("chunk %d reads past the producer span" % k)
    # The plan's tail belongs to the epilogue we are replacing: keeping it leaves one extra
    # instance that re-programs registers after our copies (C-509 dropped it and was exact).
    new_trace = [x for ins in compute + new_copies for x in ins]
    rep = {"chunks": chunks, "copies": len(new_copies), "producer_addend": producer,
           "out_slot": (word(new_copies[0], OUT).get("src") or {}).get("slot"),
           "out_bytes": total_bytes, "chunk_elems": chunk,
           "instances_after": len(compute) + len(new_copies), "tail_dropped": True,
           "read_ranges": [[producer + k * chunk * 2, producer + k * chunk * 2 + take * 2]
                           for k, take in enumerate(chunks)],
           "write_offsets": [k * chunk * 2 for k in range(len(chunks))]}
    return new_trace, rep


def graft_delivery(plan, donor_plan, nodes_override=0):
    """Take the donor plan's delivery stage, keep this plan's compute instances.

    Needed when the producer must write a WIDER output than its own plan covers.  NOTE (C-469):
    this breaks containers on device (all-zero output) and is kept only for the audit trail.
    """
    trace, rep = transform(plan, nodes_override)
    this_inst = instances(trace)
    donor_inst = instances(donor_plan["trace"])
    donor_copies = [i for i in donor_inst[:-1] if classify(i)[0]]
    donor_tail = donor_inst[-1]
    compute = this_inst[:-1 - rep["copies"]] if rep["copies"] else this_inst[:-1]
    slot = rep["producer_addend"]
    dw = [int((word(c, OUT).get("src") or {}).get("addend") or 0) for c in donor_copies]
    chunk = dw[1] - dw[0]
    for k, c in enumerate(donor_copies):
        e = word(c, RD)
        e["src"] = {"slot": "internal_addr", "addend": slot + k * chunk}
        e["value"] = 0
    new_trace = [x for ins in compute + donor_copies + [donor_tail] for x in ins]
    rep = dict(rep, copies=len(donor_copies), write_offsets=dw,
               instances_after=len(compute) + len(donor_copies) + 1,
               out_bytes=max(dw[-1] + chunk, 0))
    return new_trace, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--nodes", type=int, default=0,
                    help="compute count for plans without fuse.n_nodes")
    ap.add_argument("--rebuild-copies", type=int, default=0, metavar="OUT_ELEMS",
                    help="rebuild the delivery as N explicit chunks covering OUT_ELEMS")
    ap.add_argument("--chunk", type=int, default=65536, help="elements per chunk (max 65536)")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    if a.rebuild_copies:
        if a.chunk > 65536:
            raise SystemExit("chunk > 65536 elements is not encodable (16-bit length)")
        trace, rep = rebuild_copies(plan["trace"], a.rebuild_copies, a.chunk, a.nodes)
        out = dict(plan); out["trace"] = trace
        out.setdefault("rewrite", {})["rebuild_copies"] = rep
        Path(a.out).write_text(json.dumps(out, indent=1))
        print("rebuilt delivery: %s" % json.dumps({k: rep[k] for k in ("chunks", "copies", "out_bytes", "instances_after")}))
        print("  read ranges:", [[hex(s), hex(e)] for s, e in rep["read_ranges"]][:4], "...")
        print("  write offsets:", [hex(x) for x in rep["write_offsets"]][:4], "...")
        if a.report:
            Path(a.report).write_text(json.dumps(rep, indent=1))
        return 0
    trace, rep = transform(plan, a.nodes)
    out = dict(plan); out["trace"] = trace
    out.setdefault("rewrite", {})["identity_delivery"] = rep
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("identity delivery: %s" % json.dumps(rep))
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())