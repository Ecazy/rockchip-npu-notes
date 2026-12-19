#!/usr/bin/env python3
"""Sanity-check a .weight file before shipping a container.

Format (observed on every archive we have):

    offset 0x00  "RKNX-W"  magic
    offset 0x04  u32       0x5739 (constant across all archives)
    offset 0x10  u32       PAYLOAD BYTES
    offset 0x200           payload (bare fp16 weights, or nothing for an elementwise container)

The declared payload has to equal file_size - 0x200.  Whether the runtime *enforces* that is not
established (C-469: the all-zero output there is fully explained by the broken delivery graft, so
the header was not proven to be the cause); this check is prudence, not a proven requirement.
"""
import argparse, sys
from pathlib import Path

HEADER = 0x200
MAGIC = b"RKNX-W"


def check(path: Path) -> dict:
    raw = path.read_bytes()
    rec = {"path": str(path), "bytes": len(raw), "problems": []}
    if len(raw) < HEADER:
        rec["problems"].append("file smaller than the %d-byte header" % HEADER)
        rec["ok"] = False
        return rec
    if raw[:6] != MAGIC:
        rec["problems"].append("bad magic %r (want %r)" % (raw[:6], MAGIC))
    declared = int.from_bytes(raw[0x10:0x14], "little")
    actual = len(raw) - HEADER
    rec.update(declared_payload=declared, actual_payload=actual)
    if declared != actual:
        rec["problems"].append("declared payload %d != actual %d (diff %d)"
                               % (declared, actual, actual - declared))
    rec["ok"] = not rec["problems"]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("weight", nargs="+")
    ap.add_argument("--expect-elements", type=int, default=0,
                    help="optional: payload/2 must equal this (e.g. oc*ic)")
    a = ap.parse_args()
    bad = 0
    for w in a.weight:
        rec = check(Path(w))
        line = "%-52s %s declared=%-8s actual=%s" % (Path(w).name,
                                                    "OK  " if rec["ok"] else "FAIL",
                                                    rec.get("declared_payload", "-"),
                                                    rec.get("actual_payload", "-"))
        print(line)
        for p in rec["problems"]:
            print("     ", p)
        if a.expect_elements and rec.get("actual_payload", 0) // 2 != a.expect_elements:
            print("      payload/2 = %d, expected %d" % (rec.get("actual_payload", 0) // 2,
                                                         a.expect_elements))
            bad += 1
        bad += 0 if rec["ok"] else 1
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
