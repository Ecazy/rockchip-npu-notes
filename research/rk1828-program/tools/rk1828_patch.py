#!/usr/bin/env python3
"""Apply and verify byte patches to an .rknn container, without executing anything.

Two intended uses (PLAN P1-1b / 1c):

  b (bit-exact)  patch bytes the program never reads -- the zero padding inside a
                 128-byte register-slot record past its VL -- and require the model
                 output to stay bit-identical.  Proves the image with our bytes is
                 accepted and still computes correctly.
  c (sentinel)   patch a word the program *does* load into a block register group
                 and require the output to change.  Proves our bytes reach execution.

Both need G-safe first; this tool only builds and audits the artifacts.

Every patch must declare its expected old bytes.  The tool refuses to write if any
expectation does not match, and it re-derives the set of differing ranges afterwards
so an accidental second edit cannot hide.

Usage:
  # build both probe images from an analysed model
  python3 rk1828_patch.py --model m.rknn --tasktable tasktable.json \
      --gen-both --outdir results/<date>/patched

  # apply an explicit spec
  python3 rk1828_patch.py --model m.rknn --spec spec.json --out patched.rknn
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

SUB_OFF = 0x9E0
SLOT_STRIDE = 128
CONTAINER_MAGIC = b"RKNX"
SUB_MAGIC = b"RKNX_SUB"


def sha256_b(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def diff_ranges(a: bytes, b: bytes) -> list[tuple[int, int]]:
    """Return [(start, length)] of contiguous differing ranges."""
    out, i, n = [], 0, min(len(a), len(b))
    while i < n:
        if a[i] != b[i]:
            j = i
            while j < n and a[j] != b[j]:
                j += 1
            out.append((i, j - i))
            i = j
        else:
            i += 1
    if len(a) != len(b):
        raise SystemExit("patched image changed length; refusing")
    return out


def load(model: str) -> bytes:
    d = open(model, "rb").read()
    if d[:4] != CONTAINER_MAGIC:
        raise SystemExit("not an RKNN3 container (missing RKNX)")
    if SUB_MAGIC not in d:
        raise SystemExit("no RKNX_SUB descriptor")
    return d


def gen_padding_patch(data: bytes, table: dict) -> dict:
    """Pick a zero word inside a slot's padding (word index >= VL) as the b probe."""
    for p in sorted(table["pairs"], key=lambda x: x["src"]):
        vl = p["vl"]
        try:
            n = int(vl)
        except ValueError:
            continue
        if n >= 32:
            continue
        pad_off = p["src"] + n * 4
        old = data[pad_off:pad_off + 4]
        if old == b"\0\0\0\0":
            return {"offset": pad_off, "expect": old.hex(), "new": "a5a5a5a5",
                    "note": "slot padding word (index %d >= VL %d), never loaded" % (n, n)}
    raise SystemExit("no zero padding word found to build the b probe")


def gen_value_patch(data: bytes, table: dict) -> dict:
    """Pick a live word inside a slot's VL window as the c probe."""
    for p in sorted(table["pairs"], key=lambda x: x["src"]):
        try:
            n = int(p["vl"])
        except ValueError:
            continue
        if n < 4:
            continue
        old = data[p["src"]:p["src"] + 4]
        if old != b"\0\0\0\0" and old != b"\xff\xff\xff\xff":
            new_val = struct.unpack("<I", old)[0] ^ 0x00010000
            return {"offset": p["src"], "expect": old.hex(),
                    "new": new_val.to_bytes(4, "little").hex(),
                    "note": "live word of a %d-word group feeding %s" % (n, p["dst"])}
    raise SystemExit("no live word found to build the c probe")


def apply(model: str, patches: list[dict], out_path: str) -> dict:
    data = bytearray(load(model))
    applied = []
    for p in patches:
        off = int(p["offset"])
        old = bytes.fromhex(p["expect"])
        new = bytes.fromhex(p["new"])
        if len(old) != len(new):
            raise SystemExit("patch %d changes length" % off)
        if data[off:off + len(old)] != old:
            raise SystemExit("patch at 0x%x: expected %s, found %s"
                             % (off, old.hex(), data[off:off + len(old)].hex()))
        data[off:off + len(new)] = new
        applied.append({"offset": off, "old": old.hex(), "new": new.hex(),
                        "note": p.get("note", "")})
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(data)
    src = load(model)
    ranges = diff_ranges(src, bytes(data))
    # What *should* differ is the old-vs-new delta of each patch, not the patch length:
    # a patch that rewrites a word may only flip one bit.
    expected = []
    for p in patches:
        off = int(p["offset"])
        old_b, new_b = bytes.fromhex(p["expect"]), bytes.fromhex(p["new"])
        for s0, l0 in diff_ranges(old_b, new_b):
            expected.append((off + s0, l0))
    expected.sort()
    ok = sorted(ranges) == expected
    return {"model": os.path.abspath(model), "output": os.path.abspath(out_path),
            "source_sha256": sha256_b(src), "patched_sha256": sha256_b(bytes(data)),
            "patches": applied,
            "diff_ranges": [{"start": hex(s), "length": l} for s, l in ranges],
            "diff_matches_declared": ok}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasktable")
    ap.add_argument("--spec")
    ap.add_argument("--gen-both", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--outdir")
    ap.add_argument("--json")
    args = ap.parse_args()

    if args.gen_both:
        table = json.load(open(args.tasktable))
        data = load(args.model)
        probes = {"b_padding": gen_padding_patch(data, table),
                  "c_value": gen_value_patch(data, table)}
        reports = {}
        for name, patch in probes.items():
            out = os.path.join(args.outdir, name + ".rknn")
            reports[name] = apply(args.model, [patch], out)
        text = json.dumps(reports, indent=1)
        print(text)
        if args.json:
            open(args.json, "w").write(text + "\n")
        return 0 if all(r["diff_matches_declared"] for r in reports.values()) else 1

    if not (args.spec and args.out):
        ap.error("need --spec and --out, or --gen-both with --outdir")
    patches = json.load(open(args.spec))
    if isinstance(patches, dict):
        patches = patches["patches"]
    report = apply(args.model, patches, args.out)
    text = json.dumps(report, indent=1)
    print(text)
    if args.json:
        open(args.json, "w").write(text + "\n")
    return 0 if report["diff_matches_declared"] else 1


if __name__ == "__main__":
    sys.exit(main())
