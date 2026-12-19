#!/usr/bin/env python3
"""Bounded structural scan of the FlatBuffers block in an .rknn container.

Read-only, no device.  This tool answers exactly one question: "can a given root be
read as a FlatBuffers table with every reference inside the block?".  It does not
recover a schema and must not be reported as one.

Corrections carried from review:
  * the block starts at 0x3d8 (an earlier revision sampled 0x3e0, 8 bytes late);
  * a vtable may sit *after* its table (shared vtable, negative soffset) -- the
    same model contains such a case at 0x70c with soffset -452 -> vtable 0x8d0;
  * every non-zero field offset must fall inside the object before `valid` is set,
    and reads are width-checked against the object size and the buffer length.

Usage:
  python3 rk1828_fbs_scan.py --model m.rknn [--start 0x3d8] [--size 1536]
  python3 rk1828_fbs_scan.py --root-off 0x70c --model m.rknn     # other candidates
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys


class Bad(Exception):
    """Structured failure: the bytes do not form a bounded table."""


def _u32(buf: bytes, off: int) -> int:
    if off < 0 or off + 4 > len(buf):
        raise Bad("u32 read out of buffer at 0x%x" % off)
    return struct.unpack_from("<I", buf, off)[0]


def _i32(buf: bytes, off: int) -> int:
    if off < 0 or off + 4 > len(buf):
        raise Bad("i32 read out of buffer at 0x%x" % off)
    return struct.unpack_from("<i", buf, off)[0]


def _u16(buf: bytes, off: int) -> int:
    if off < 0 or off + 2 > len(buf):
        raise Bad("u16 read out of buffer at 0x%x" % off)
    return struct.unpack_from("<H", buf, off)[0]


def scan_table(buf: bytes, root: int, limit: int) -> dict:
    """Bounded read of the table at `root` inside buf[0:limit]."""
    if limit > len(buf):
        raise Bad("limit exceeds buffer")
    if root < 0 or root + 4 > limit:
        raise Bad("root outside block")
    soff = _i32(buf, root)
    vt = root - soff                      # signed: vtable may be after the table
    if vt < 0 or vt + 4 > limit:
        raise Bad("vtable outside block")
    vlen = _u16(buf, vt)
    vsize = _u16(buf, vt + 2)
    if vlen < 4 or vlen % 2 or vt + vlen > limit:
        raise Bad("vtable length invalid")
    if vsize < 4 or root + vsize > limit:
        raise Bad("object size invalid")
    n = (vlen - 4) // 2
    offs = [_u16(buf, vt + 4 + 2 * i) for i in range(n)]
    fields = []
    for i, o in enumerate(offs):
        if not o:
            continue
        if o >= vsize:                    # field must live inside the object
            raise Bad("field %d offset %d >= object size %d" % (i, o, vsize))
        f = root + o
        # Width tier: only read what both the object and the block can hold.
        # A field may sit on the object's last byte; then it is a 1-byte candidate,
        # which must not be widened to u16 (that would read past the object).
        avail = min(vsize - o, limit - f)
        rec = {"index": i, "rel_offset": o, "abs_offset": f}
        if avail >= 4:
            rec.update({"width": 4, "u32": _u32(buf, f)})
        elif avail >= 2:
            rec.update({"width": 2, "u16": _u16(buf, f)})
        elif avail == 1:
            rec.update({"width": 1, "u8": buf[f], "width_note": "only one byte fits; width unknown"})
        else:
            raise Bad("field %d has no bytes inside the object" % i)
        fields.append(rec)
    return {"root": root, "vtable": vt, "vtable_len": vlen, "object_size": vsize,
            "field_offsets": offs, "fields": fields}


def scan(model: str, start: int, size: int, root_off: int | None) -> dict:
    data = open(model, "rb").read()
    out: dict = {"model": model, "model_sha256": hashlib.sha256(data).hexdigest(),
                 "block": {"start": start, "size": size, "end": start + size}}
    if start + size > len(data):
        out["checks"] = {"valid": False, "reason": "block exceeds file"}
        return out
    block = data[start:start + size]
    try:
        if root_off is None:
            rel = _u32(block, 0)
            if rel < 4 or rel >= size:
                raise Bad("root offset %d outside block" % rel)
            root = rel
        else:
            root = root_off - start
            if root < 0 or root >= size:
                raise Bad("root offset outside block")
        t = scan_table(block, root, size)
    except Bad as e:
        out["checks"] = {"valid": False, "reason": str(e)}
        return out
    out["checks"] = {"valid": True, "root_table": hex(start + t["root"]),
                     "vtable": hex(start + t["vtable"]),
                     "vtable_len": t["vtable_len"], "object_size": t["object_size"],
                     "field_offsets": t["field_offsets"],
                     "vtable_after_table": t["vtable"] > t["root"]}
    out["fields"] = [dict(f, abs_offset=hex(start + f["abs_offset"])) for f in t["fields"]]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0x3d8")
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--root-off", default=None,
                    help="scan a specific candidate table instead of the block root")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    r = scan(args.model, int(args.start, 0), args.size,
             int(args.root_off, 0) if args.root_off else None)
    text = json.dumps(r, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0 if r["checks"].get("valid") else 1


if __name__ == "__main__":
    sys.exit(main())
