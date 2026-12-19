#!/usr/bin/env python3
"""Dump a write-plan's register fields as unsigned 32-bit sequences.

Why: ad-hoc scripts kept reading only the first element of multi-valued fields and
printing signed JSON values through hex(), which produced misleading tables
(see results/2026-12-03-oc-descriptor/README.md rounds 151-153).  This tool is the
single canonical reader: every address keeps its full ordered sequence, every value
is reported as u32.

Plan format: JSON with a "trace" list of events.  kind "w" is one 32-bit write;
kinds "v"/"v16"/"v8" are vector writes with element strides 4/2/1.
"""
import argparse
import copy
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
            fields.setdefault(ev["addr"], []).append(ev["value"])
            continue
        st = STRIDE[kind]
        for i, word in enumerate(ev["words"]):
            fields.setdefault(ev["addr"] + st * i, []).append(word)
    return fields


def u32(v):
    return v & 0xFFFFFFFF


def effective_at_kicks(trace, addresses, kick_addr=0xFFF00808, provenance=False):
    """Selected 32-bit registers immediately before each kick, with writer indices.

    A raw sequence includes burst defaults subsequently overwritten by scalar writes.
    It is not a sequence of task configurations. Track bytes to respect v16/v8 writes;
    absent bytes remain unknown. Values are the trace literals, not resolved src slots.
    This describes software write order, not hardware latch or timing semantics.
    With provenance=True, retain each byte's writer and only expose src when a
    complete scalar runtime expression survives without partial overwrites.
    """
    addresses = sorted(set(addresses))
    memory, writers, origins, snapshots = {}, {}, {}, []
    for index, event in enumerate(trace):
        kind = event.get("kind")
        if kind not in STRIDE:
            continue
        width = 4 if kind == "w" else STRIDE[kind]
        values = [event["value"]] if kind == "w" else event["words"]
        for offset, value in enumerate(values):
            addr = event["addr"] + offset * width
            if addr == kick_addr and width == 4:
                fields = {}
                for target in addresses:
                    complete = all(target + b in memory for b in range(4))
                    fields[target] = {
                        "value": sum(memory[target + b] << (8 * b) for b in range(4))
                                 if complete else None,
                        "writer_events": sorted({writers[target + b] for b in range(4)
                                                 if target + b in writers}),
                    }
                    if provenance:
                        byte_origins = [origins.get(target + byte) for byte in range(4)]
                        dynamic = [origin for origin in byte_origins
                                   if origin is not None and origin.get("src") is not None]
                        source_kind, source = "unknown", None
                        if complete:
                            source_kind = "literal"
                            if dynamic:
                                source_kind = "mixed_runtime"
                                first = byte_origins[0]
                                if (all(origin == first for origin in byte_origins)
                                        and first["address"] == target and first["width"] == 4):
                                    source_kind, source = "runtime", copy.deepcopy(first["src"])
                        fields[target].update({"source_kind": source_kind, "src": source,
                                               "byte_origins": copy.deepcopy(byte_origins)})
                snapshots.append({"event_index": index, "kick": u32(value),
                                  "fields": fields})
            for b in range(width):
                memory[addr + b] = (value >> (8 * b)) & 0xFF
                writers[addr + b] = index
                if provenance:
                    origins[addr + b] = {"event_index": index, "element_index": offset,
                                        "address": addr, "width": width,
                                        "src": copy.deepcopy(event.get("src"))
                                               if kind == "w" else None}
    return snapshots


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--base", action="append", default=[],
                    help="BASE:OFF[,OFF...] in hex, e.g. 0xfff01000:0x2c,0x34")
    ap.add_argument("--kick-addr", default="0xfff00808")
    ap.add_argument("--at-kicks", action="store_true",
                    help="show final values at each kick, not every transient write; needs --base")
    ap.add_argument("--json", help="write the full flattened table here")
    args = ap.parse_args(argv)

    plan = json.load(open(args.plan))
    trace = plan.get("trace", [])
    fields = flatten(trace)
    selected = []
    for spec in args.base:
        base, offsets = spec.split(":", 1)
        selected.extend(int(base, 16) + int(off, 16) for off in offsets.split(","))
    if args.at_kicks:
        if not selected:
            ap.error("--at-kicks requires --base to select registers")
        snapshots = effective_at_kicks(trace, selected, int(args.kick_addr, 16))
        if args.json:
            with open(args.json, "w") as f:
                json.dump(snapshots, f, indent=2)
        for snapshot in snapshots:
            print("event=%d kick=%#x" % (snapshot["event_index"], snapshot["kick"]))
            for addr, field in snapshot["fields"].items():
                value = field["value"]
                print("  %#x = %s  writer_events=%s" %
                      (addr, hex(value) if value is not None else "unknown",
                       field["writer_events"]))
        return 0
    if args.json:
        json.dump({hex(a): [u32(v) for v in vs] for a, vs in sorted(fields.items())},
                  open(args.json, "w"), indent=1)
    kicks = [u32(v) for v in fields.get(int(args.kick_addr, 16), [])]
    print("plan=%s  events=%d  addrs=%d  kicks=%d %s"
          % (args.plan, len(trace), len(fields), len(kicks), [hex(k) for k in kicks]))
    for spec in args.base:
        b, offs = spec.split(":", 1)
        base_addr = int(b, 16)
        for off in offs.split(","):
            addr = base_addr + int(off, 16)
            seq = fields.get(addr)
            if seq is None:
                print("  +%s : (absent)" % off)
            else:
                print("  +%s : %s" % (off, [hex(u32(v)) for v in seq]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
