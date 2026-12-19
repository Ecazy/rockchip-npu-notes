#!/usr/bin/env python3
"""Dump the *contents* of every per-task register-group table in an RKNN3 program.

Background
----------
The vendor program does not emit register values inline.  Each task body loads a
contiguous run of words from an `auipc`-relative table and stores it into
`block base + offset` with a vector store:

    lui  t3, 0xfff01      # 0xfff01000
    addi t3, t3, 32       # -> CNA+0x20
    vse32.v v8, (t3)

The table pointer may be formed locally, or *carried* in a saved register
(`s7`/`s10`/`s11`/`ra`) from an earlier body that wrote an identical slot -- the
compiler CSEs equal runs.  A linear scan clears those registers at every branch
and then either reports the group as absent or attributes a stale value.

This tool therefore resolves sources with a CFG-level constant propagation
(`rk1828_cfgvals.py`) and reports, per vector store into the MMIO window:

    block+offset | vector length | table address | how the address was formed
                 | the words read out of the file | the decoded field values (axis-neutral)

Provenance is explicit and never guessed: a group whose address is not
statically known is reported as unresolved and its words are NOT emitted.

Static only: nothing is executed, no vendor library is loaded.

Usage:
  python3 rk1828_groupdump.py --model <model.rknn> --start 0xaee0 --end 0xfabc \
      --entry 0xaee0 --out results/<dir> [--task-pc 0xd628]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_command_scan as base  # noqa: E402
import rk1828_cfgvals as cv  # noqa: E402

GROUP_WORDS = {"CNA": 0x20, "CORE": 0x20, "DPU": 0x10, "DPU_RDMA": 0x20}


def decode(words: list[int]) -> dict:
    """Unpack the CNA `+0x20` field pairs as *stored*, with no axis naming.

    Each value is reported as `field + 1`, because the vendor stores `value-1`
    in these fields (established by the `e_ic31` device patch).

    Deliberately NEUTRAL about which halfword is height and which is width:
    the container is a single 224x224 model whose spatial dimensions are square
    except under width/height tiling, so this model cannot separate the two.
    Two earlier documents disagreed on the order (`w4 = (ow-1)<<16|(oh-1)` in
    `rk1828_cfg_gen.py` vs `(oh-1)<<16|(ow-1)` in specs); rather than pick one,
    callers must refer to `w4_hi_v` / `w4_lo_v` until independent evidence
    settles it.  See specs/cna-dpu-fields.md §9.
    """
    if len(words) < 6:
        return {}
    return {"w3_lo_v": (words[3] & 0xFFFF) + 1,
            "w4_hi_v": ((words[4] >> 16) & 0xFFFF) + 1,
            "w4_lo_v": (words[4] & 0xFFFF) + 1,
            "w5_hi_v": ((words[5] >> 16) & 0xFFFF) + 1,
            "w5_lo_v": (words[5] & 0xFFFF) + 1}


def collect(model_bytes: bytes, insns: list[dict], entry: int) -> dict:
    res = cv.analyse(insns, entry)
    groups = []
    for ev in res["events"]:
        dst = ev["dst"]
        if dst is None or not (base.MMIO_LO <= dst < base.MMIO_HI):
            continue
        blk = base.block_name(dst).split("+")[0]
        g = {"store_pc": ev["pc"], "block": blk,
             "dst_addr": dst, "dst": base.block_name(dst),
             "dst_expr": ev["dst_expr"], "dst_def_pc": ev["dst_pc"],
             "vl": ev["vl"].value if ev["vl"] else None,
             "vl_expr": ev["vl"].expr if ev["vl"] else None,
             "src": ev["src"], "src_expr": ev["src_expr"],
             "src_def_pc": ev["src_pc"], "words": None}
        if ev["src"] is not None and ev["vl"] is not None:
            need = 4 * ev["vl"].value
            if 0 <= ev["src"] and ev["src"] + need <= len(model_bytes):
                raw = model_bytes[ev["src"]:ev["src"] + need]
                g["words"] = list(struct.unpack("<%dI" % ev["vl"].value, raw))
        groups.append(g)
    return {"groups": groups, "iterations": res["iterations"]}


def split_tasks(groups: list[dict]) -> list[list[dict]]:
    """A task body emits CNA first; a new CNA group starts a new task."""
    tasks: list[list[dict]] = []
    cur: list[dict] = []
    for g in groups:
        if g["block"] == "CNA" and cur:
            tasks.append(cur)
            cur = []
        cur.append(g)
    if cur:
        tasks.append(cur)
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-pc", default=None,
                    help="also print the groups of the task body containing this pc")
    args = ap.parse_args()

    start, end, entry = int(args.start, 0), int(args.end, 0), int(args.entry, 0)
    blob = open(args.model, "rb").read()
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(blob[start:end], start, td)
    insns, unknown = base.parse_llvm(text)
    res = collect(blob, insns, entry)
    groups = res["groups"]
    tasks = split_tasks(groups)

    per_task = []
    for k, t in enumerate(tasks):
        geo = {}
        for g in t:
            if g["block"] == "CNA" and g["words"]:
                geo = decode(g["words"])
        per_task.append({"index": k,
                         "first_pc": t[0]["store_pc"],
                         "last_pc": t[-1]["store_pc"],
                         "fields": geo,
                         "blocks": [{"block": g["block"], "dst": g["dst"],
                                     "vl": g["vl"], "src": g["src"],
                                     "words": g["words"]} for g in t]})

    counters = collections.Counter(g["dst"] for g in groups)
    unresolved = [g for g in groups if g["words"] is None]

    print("instructions: %d (undecodable %d) | propagation steps: %d"
          % (len(insns), unknown, res["iterations"]))
    print("vector stores into MMIO: %d" % len(groups))
    for dst, n in sorted(counters.items()):
        print("   %-14s %d" % (dst, n))
    print("groups with unresolved table: %d" % len(unresolved))
    print("task bodies: %d" % len(tasks))

    if args.task_pc:
        want = int(args.task_pc, 0)
        sel = []
        for k, t in enumerate(per_task):
            hi = per_task[k + 1]["first_pc"] if k + 1 < len(per_task) else t["last_pc"] + 1
            if t["first_pc"] <= want < hi:
                sel = [t]
                break
        for t in sel[:1]:
            print("\ntask body #%d  [0x%x,0x%x]  fields=%s"
                  % (t["index"], t["first_pc"], t["last_pc"], t["fields"]))
            for b in t["blocks"]:
                print("  %-14s vl=%-3s table=%s" %
                      (b["dst"], b["vl"],
                       "0x%06x" % b["src"] if b["src"] is not None else "UNRESOLVED"))
                if b["words"]:
                    for i in range(0, len(b["words"]), 4):
                        print("      [%2d] %s" % (i, " ".join("0x%08x" % w
                              for w in b["words"][i:i + 4])))

    os.makedirs(args.out, exist_ok=True)
    payload = {"model": os.path.abspath(args.model),
               "sha256": base.sha256_file(args.model),
               "code": [hex(start), hex(end)], "entry": hex(entry),
               "instructions": len(insns), "undecodable": unknown,
               "propagation_steps": res["iterations"],
               "store_histogram": dict(counters),
               "unresolved_groups": len(unresolved),
               "tasks": per_task, "groups": groups}
    path = os.path.join(args.out, "groups.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)
    print("\nwrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
