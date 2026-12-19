#!/usr/bin/env python3
"""Bounded recursive walk of the FlatBuffers model block (read-only, no device).

Scope discipline (from review): this walker reports **proved edges** and
**ambiguous candidates** separately.  In FlatBuffers a uoffset is only a reference
if the field's schema says so; with an unknown schema, an in-range integer is a
*candidate*, not an edge.  The tree therefore marks:

  child_table   a uoffset pointing at bytes that pass bounded-table validation
  child_vector  a uoffset pointing at a length-prefixed run that fits
  child_string  a uoffset pointing at a NUL-terminated printable run that fits
  ambiguous     an in-range integer that would also validate as a table/vector/string
                but whose type cannot be decided

Cycles and repeated objects are recorded once and referenced by id.

Usage:
  python3 rk1828_fbs_tree.py --model m.rknn [--start 0x3d8] [--size 1536] --json out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rk1828_fbs_scan as fb  # noqa: E402


def _u32(b: bytes, o: int) -> int:
    if o < 0 or o + 4 > len(b):
        raise fb.Bad("u32 out of buffer")
    return struct.unpack_from("<I", b, o)[0]


def try_table(b: bytes, pos: int, limit: int):
    try:
        return fb.scan_table(b, pos, limit)
    except fb.Bad:
        return None


def try_vector(b: bytes, pos: int, limit: int):
    try:
        n = _u32(b, pos)
    except fb.Bad:
        return None
    if not (0 < n <= (limit - pos - 4) // 4):
        return None
    return {"len": n, "data_at": pos + 4}


def try_string(b: bytes, pos: int, limit: int):
    try:
        n = _u32(b, pos)
    except fb.Bad:
        return None
    if not (0 < n <= 64) or pos + 4 + n > limit:
        return None
    s = b[pos + 4:pos + 4 + n]
    if b[pos + 4 + n:pos + 5 + n] not in (b"\x00", b""):
        return None
    if all(32 <= c < 127 for c in s):
        return {"len": n, "text": s.decode()}
    return None


def walk(b: bytes, limit: int, root: int, max_depth: int = 6) -> dict:
    nodes, edges, ambiguous = {}, [], []
    seen = {}

    def visit_table(pos: int, path: str, depth: int):
        key = ("t", pos)
        if key in seen:
            edges.append({"from": path, "to": seen[key], "kind": "revisit"})
            return
        t = try_table(b, pos, limit)
        if t is None:
            return
        nid = "t@%x" % pos
        seen[key] = nid
        nodes[nid] = {"root": pos, "certified": False, "vtable": t["vtable"],
                      "vtable_after_table": t["vtable"] > t["root"],
                      "vtable_len": t["vtable_len"],
                      "object_size": t["object_size"],
                      "field_offsets": t["field_offsets"]}
        if depth >= max_depth:
            return
        for f in t["fields"]:
            if f["width"] < 4:
                edges.append({"from": nid, "field": f["index"], "kind": "narrow",
                              "width": f["width"], "value": f.get("u8") or f.get("u16")})
                continue
            here = f["abs_offset"]
            target = here + f["u32"]
            if not (0 <= target < limit):
                edges.append({"from": nid, "field": f["index"], "kind": "scalar",
                              "value": f["u32"]})
                continue
            kinds = []
            if try_table(b, target, limit):
                kinds.append("table")
            v = try_vector(b, target, limit)
            if v:
                kinds.append("vector")
            s = try_string(b, target, limit)
            if s:
                kinds.append("string")
            # A field is NEVER a certified reference without schema evidence.
            # Even a single matching shape is only a structural coincidence candidate.
            if kinds:
                ambiguous.append({"from": nid, "field": f["index"], "target": target,
                                  "candidates": kinds + ["scalar"],
                                  "value": f["u32"]})
                edges.append({"from": nid, "field": f["index"], "kind": "candidate",
                              "candidates": kinds, "target": target})
                if kinds == ["table"]:
                    visit_table(target, "t?@%x" % target, depth + 1)
                continue
            if False:
                child = "t@%x" % target
                edges.append({"from": nid, "field": f["index"], "kind": "child_table",
                              "to": child})
                visit_table(target, child, depth + 1)
            elif kinds == ["vector"]:
                nid2 = "v@%x" % target
                nodes[nid2] = {"len": v["len"], "data_at": v["data_at"]}
                edges.append({"from": nid, "field": f["index"], "kind": "child_vector",
                              "to": nid2})
                # Element type is unknown without a schema: every element is a
                # candidate reference, never a proved edge.
                if depth + 1 <= max_depth:
                    for k in range(min(v["len"], 64)):
                        ep = v["data_at"] + 4 * k
                        if ep + 4 > limit:
                            break
                        et = ep + _u32(b, ep)
                        if 0 <= et < limit and try_table(b, et, limit):
                            ambiguous.append({"from": nid2, "element": k,
                                              "target": et,
                                              "candidates": ["table-or-scalar"],
                                              "value": _u32(b, ep)})
                            visit_table(et, "t@%x" % et, depth + 2)
            elif kinds == ["string"]:
                nid2 = "s@%x" % target
                nodes[nid2] = {"text": s["text"]}
                edges.append({"from": nid, "field": f["index"], "kind": "child_string",
                              "to": nid2})
            else:
                edges.append({"from": nid, "field": f["index"], "kind": "scalar",
                              "value": f["u32"]})

    visit_table(root, "t@%x" % root, 0)
    # With an unknown schema the walk can never be called complete: vector element
    # types are undecided, so unresolved candidates always remain.
    return {"nodes": nodes, "edges": edges, "ambiguous": ambiguous,
            "tree_complete": False,
            "certified_edges": 0,
            "note": "no field is a certified reference without schema evidence: every "
                    "in-range uoffset is recorded as a candidate (structure shape match is "
                    "NOT type certification), so this graph is heuristic only"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0x3d8")
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    start, size = int(args.start, 0), args.size
    data = open(args.model, "rb").read()
    block = data[start:start + size]
    root = _u32(block, 0)
    r = walk(block, size, root)
    r.update({"model": args.model,
              "model_sha256": hashlib.sha256(data).hexdigest(),
              "block": {"start": hex(start), "size": size},
              "root": hex(start + root)})
    text = json.dumps(r, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
