#!/usr/bin/env python3
"""Extract per-task register-group tables from a *compiler-generated* RK1828 program.

Vendor images and toolkit output share the same emission idiom but not the same register
allocation, and the CFG-based `rk1828_groupdump.py` needs per-image entry points.  This
tool instead matches the local pattern the compiler actually emits:

    auipc aV, K          # table page
    addi  aU, aV, IMM    # table address
    vle32.v vX, (aU)     # load the group
    ...
    lui   aZ, HI         # block base (0xFFF01000 / 0xFFF03000 / ...)
    addi  aY, aZ, OFF    # register offset inside the block
    vse32.v vX, (aY)     # store the group

Both addresses are resolved from the immediately preceding definitions only, so no CFG is
needed; a pattern that does not resolve is reported as unresolved rather than guessed.

Usage:
  python3 rk1828_groups_local.py --model m.rknn --start 0xa000 --end 0xc400 --out d/
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_retarget as rt  # noqa: E402

BLOCKS = {0xFFF00000: "PC", 0xFFF01000: "CNA", 0xFFF02400: "DDMA", 0xFFF03000: "CORE",
          0xFFF04000: "DPU", 0xFFF05000: "DPU_RDMA"}


def sx(v: int, bits: int = 12) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0xa000")
    ap.add_argument("--end", default="0xc400")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    blob, insns = rt.disassemble(args.model, int(args.start, 0), int(args.end, 0))
    bypc = {i["pc"]: i for i in insns}
    order = [i["pc"] for i in insns]

    def defs_of(pc, reg, lookback=6):
        """Last definition of `reg` at or before pc - 4, within `lookback` insns."""
        out = []
        idx = order.index(pc)
        for j in range(idx - 1, max(-1, idx - 1 - lookback), -1):
            i = bypc[order[j]]
            ops = [x.strip() for x in i["ops"].split(",")] if i["ops"] else []
            if not ops:
                continue
            dst = ops[0]
            if dst == reg:
                out.append(i)
                break
        return out[0] if out else None

    groups, unresolved = [], 0
    for i in insns:
        if not i["mnemonic"].startswith("vse32"):
            continue
        base_reg = i["ops"].split(",")[-1].strip().strip("()")
        d1 = defs_of(i["pc"], base_reg)
        target = None
        if d1 and d1["mnemonic"] == "addi":
            o = [x.strip() for x in d1["ops"].split(",")]
            off = int(o[2], 0)
            d2 = defs_of(d1["pc"], o[1])
            if d2 and d2["mnemonic"] == "lui":
                target = (int(d2["ops"].split(",")[1], 0) << 12) + sx(off)
        if target is None:
            unresolved += 1
            continue
        block = BLOCKS.get(target & 0xFFFFF000)
        # source table: previous vle32 of the same vector register
        src = None
        idx = order.index(i["pc"])
        for j in range(idx - 1, max(-1, idx - 12), -1):
            k = bypc[order[j]]
            if k["mnemonic"].startswith("vle32"):
                reg = k["ops"].split(",")[1].strip().strip("()")
                a1 = defs_of(k["pc"], reg)
                if a1 and a1["mnemonic"] == "addi":
                    o = [x.strip() for x in a1["ops"].split(",")]
                    a2 = defs_of(a1["pc"], o[1])
                    if a2 and a2["mnemonic"] == "auipc":
                        base = a2["pc"] + (int(a2["ops"].split(",")[1], 0) << 12)
                        src = base + sx(int(o[2], 0))
                break
        # vector length: nearest preceding vset(v)li
        vl = None
        for j in range(idx - 1, max(-1, idx - 16), -1):
            k = bypc[order[j]]
            if k["mnemonic"] == "vsetivli":
                vl = int(k["ops"].split(",")[1], 0)
                break
            if k["mnemonic"] == "vsetvli":
                reg = k["ops"].split(",")[1].strip()
                d = defs_of(k["pc"], reg, lookback=4)
                if d and d["mnemonic"] in ("li", "addi"):
                    vl = int(d["ops"].split(",")[1], 0)
                break
        words = None
        if src is not None and vl and 0 <= src < len(blob) - 3:
            words = [int.from_bytes(blob[src + 4 * n:src + 4 * n + 4], "little") for n in range(vl)]
        groups.append({"store_pc": i["pc"], "dst_addr": target,
                       "dst": "%s+0x%x" % (block, target & 0xFFF) if block else None,
                       "table_addr": src, "words": words})

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "groups.json"), "w") as fh:
        json.dump({"model": args.model, "groups": groups, "unresolved": unresolved}, fh, indent=1)
    named = [g for g in groups if g["dst"]]
    print("vse32 stores: %d (resolved %d, unresolved %d)" % (len(groups), len(named), unresolved))
    for g in named:
        print("  0x%05x -> %-14s table=0x%x words=%s"
              % (g["store_pc"], g["dst"], g["table_addr"] or 0,
                 "None" if g["words"] is None else len(g["words"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
