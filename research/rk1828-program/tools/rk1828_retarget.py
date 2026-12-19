#!/usr/bin/env python3
"""Retarget a layer's weight pointers and prove the edit is *local* before running it.

Why: the per-layer weight base is a compile-time constant baked into the task body, but
the compiler **shares** those constants between neighbouring layers (`lui t4, 47` feeds
both 0x29200 and 0x2f600).  Patching such a constant silently moves an unrelated layer's
weights too -- which is exactly what the first relocation attempts did on the device
(the checksum changed for that reason, not because the idea was wrong).

So this tool does not "patch and hope".  It:

  1. locates, for every weight pointer of a layer, the instruction(s) that materialise
     the constant (a local `lui/li(+addi/slli)` chain, or reports that the base is
     *carried* from another body and therefore cannot be retargeted locally);
  2. builds the candidate patch for a requested base change (or a swap of two layers);
  3. applies it to a scratch copy, re-runs the symbolic analysis, and compares the
     **full set of resolved pointers** before/after;
  4. accepts only if the changed pointers are exactly the intended ones (the layer's
     four pointers, and for a swap the partner's four).  Anything else is a refusal,
     with the collateral listed -- so nobody has to find out on the device.

IMPLEMENTED TODAY: only step 1 (`--layer`/`--scan` description).  Steps 2-4 are NOT
implemented: `--to`/`--swap` refuse with a message pointing at the manual gate
(`rk1828_access_map` vendor-vs-patched full mapping diff).  `--scan`'s "private
constant" classification is **unsound** (it gives up on constants carried across task
bodies, which is exactly how sharing happens) and is labelled as such in its output.

Static only: nothing is executed, no device is touched.

Usage:
  python3 rk1828_retarget.py --model M --layer 0x29200 --to 0x48200
  python3 rk1828_retarget.py --model M --swap 0x29200 0x48200
  python3 rk1828_retarget.py --model M --scan           # which layers are retargetable
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_command_scan as base  # noqa: E402
import rk1828_access_map as amap  # noqa: E402

WEIGHT_SLOT = "0x2cfe4"
POINTER_REGS = ("CNA+0x70", "CNA+0x74", "CNA+0x78", "DPU_RDMA+0x58", "DPU_RDMA+0x5c")


def disassemble(model: str, start: int, end: int):
    blob = open(model, "rb").read()
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(blob[start:end], start, td)
    insns, _ = base.parse_llvm(text)
    return blob, insns


def pointers(model: str, start: int, end: int, entries: list[int]) -> dict:
    blob, insns = disassemble(model, start, end)
    acc, _ = [], 0
    for e in entries:
        part, st = amap.analyse(insns, e, len(blob))
        acc.extend(part)
        _ += st
    out = {}
    for a in acc:
        if a["cls"] == "mmio" and a["value"] and a["value"].startswith("*" + WEIGHT_SLOT):
            out[a["pc"]] = {"name": a["name"], "off": int(a["value"].split("+")[1], 16)}
    return out


def _ops(o):
    return [x.strip() for x in o.split(",")] if o else []


def const_sites(insns: list[dict], store_pc: int, max_steps: int = 10,
                window: int | None = None):
    """Data-flow walk from one pointer store back to the constant materialisation.

    `*slot + const` is built as e.g. `lw t3, -664(a7)` (the slot) followed by
    `add t0, t0, t3` (constant + slot).  Which operand holds the slot and which holds
    the constant is *not* fixed: in `add t0, t0, t3` the slot may be `t3` and the
    constant `t0`.  So both operands are explored and a branch that dead-ends in a slot
    load simply contributes nothing, instead of aborting the whole walk (that abort was
    the single missed store in the calibration).

    Returns (sites, status):
      sites  -- pcs of the `lui`/`li` instructions whose immediate feeds the offset
      status -- "local"      : at least one constant site was found
                "carried"    : no constant found within the walk (unknown)
                "not-pointer": the store pc is not in the instruction stream
    """
    idx = {i["pc"]: n for n, i in enumerate(insns)}
    if store_pc not in idx:
        return [], "not-pointer"

    def walk(reg, k, depth, seen):
        if reg is None or depth <= 0 or k <= 0:
            return set()
        lo = max(-1, k - window) if window else -1
        for j in range(k - 1, lo, -1):
            ins = insns[j]
            d = _ops(ins["ops"])
            if not d or d[0] != reg:
                continue
            m = ins["mnemonic"]
            if m in ("lui", "li"):
                return {ins["pc"]}
            if m == "addi" and len(d) == 3:
                return walk(d[1], j, depth - 1, seen)
            if m == "slli" and len(d) == 3:
                return walk(d[1], j, depth - 1, seen)
            if m == "add" and len(d) == 3:
                key = (d[1], d[2])
                if key in seen:                      # avoid re-walking the same pair
                    return set()
                seen.add(key)
                return walk(d[1], j, depth - 1, seen) | walk(d[2], j, depth - 1, seen)
            if m in ("lw", "lh", "lb", "lbu", "lhu"):
                return set()                         # this operand is the slot, not const
            return walk(d[1], j, depth - 1, seen) if len(d) > 1 else set()
        return set()

    parts = _ops(insns[idx[store_pc]]["ops"])
    sites = walk(parts[0] if parts else None, idx[store_pc], max_steps, set())
    return sorted(sites), "local" if sites else "carried"


def layer_pointers(ptr: dict, layer: int, span: int) -> dict:
    return {pc: v for pc, v in ptr.items()
            if v["name"] in POINTER_REGS and layer <= v["off"] < layer + span}


def describe(model: str, start: int, end: int, entries: list[int], layer: int, span: int):
    blob, insns = disassemble(model, start, end)
    ptr = pointers(model, start, end, entries)
    mine = layer_pointers(ptr, layer, span)
    rows = []
    for pc in sorted(mine):
        sites, status = const_sites(insns, pc)
        rows.append({"store_pc": pc, "name": mine[pc]["name"],
                     "off": mine[pc]["off"],
                     "chain": {"kind": status, "sites": sites}})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0xabe0")
    ap.add_argument("--end", default="0xfabc")
    ap.add_argument("--entries", default="0xabe0,0xaee0")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--span", default="0x6400")
    ap.add_argument("--to", default=None)
    ap.add_argument("--swap", nargs=2, default=None)
    ap.add_argument("--scan", action="store_true")
    args = ap.parse_args()
    start, end = int(args.start, 0), int(args.end, 0)
    entries = [int(x, 0) for x in args.entries.split(",")]
    span = int(args.span, 0)

    if args.scan:
        blob, insns = disassemble(args.model, start, end)
        acc = []
        for e in entries:
            part, _ = amap.analyse(insns, e, len(blob))
            acc.extend(part)
        stores = {}          # pc -> (name, off)
        for a in acc:
            if a["cls"] == "mmio" and a["value"] and a["value"].startswith("*"):
                stores[a["pc"]] = (a["name"], a["value"])
        site_users = {}      # const site pc -> set(store pc)
        for pc, (nm, val) in stores.items():
            sites, status = const_sites(insns, pc)
            for s in sites:
                site_users.setdefault(s, set()).add(pc)
        # group weight pointers by layer base
        lay_ptrs = {}
        for pc, (nm, val) in stores.items():
            if not val.startswith("*" + WEIGHT_SLOT) or nm not in POINTER_REGS:
                continue
            off = int(val.split("+")[1], 16)
            lay_ptrs.setdefault(off & ~0xFFF, []).append(pc)
        print("%-9s %-6s %-9s %s" % ("layer~", "ptrs", "private?", "shared const sites"))
        n_private = 0
        for lay in sorted(lay_ptrs):
            pcs = lay_ptrs[lay]
            sites = set()
            for pc in pcs:
                sites.update(const_sites(insns, pc)[0])
            shared = {s: sorted(site_users[s]) for s in sites
                      if len(site_users.get(s, ())) > len(pcs)}
            private = bool(sites) and not shared
            n_private += private
            print("%-9s %-6d %-9s %s" % (hex(lay), len(pcs), "YES" if private else "no",
                  "" if private else ("%d site(s) shared with %d other pointer(s)" %
                                      (len(shared), len({p for v in shared.values() for p in v} - set(pcs))))))
        print("\nlayers with a fully private constant: %d / %d" % (n_private, len(lay_ptrs)))
        print("\n**THIS SCAN IS UNSOUND -- do not use it as a gate.**\n"
              "  The def-chain walk stops when a constant lives in a register that was\n"
              "  written in a *previous* task body (`carried`).  The compiler does that a\n"
              "  lot, and those are exactly the shared constants.  On this model the scan\n"
              "  reports every layer as private, while a real patch of `0x3200` moved 21\n"
              "  pointers (measured with rk1828_access_map patch-diff, and confirmed on the\n"
              "  device).  The only trustworthy gate we have is the patch-diff: apply the\n"
              "  patch to a copy, re-run the symbolic analysis, and compare the *set* of\n"
              "  resolved pointer values.  Fixing this needs provenance-tracking\n"
              "  propagation (constant pcs carried inside the symbolic value).")
        return 0

    layers = [int(args.layer, 0)] if args.layer else []
    if args.swap:
        layers = [int(args.swap[0], 0), int(args.swap[1], 0)]
    if not layers:
        raise SystemExit("need --layer/--scan")
    if args.to or args.swap:
        raise SystemExit(
            "NOT IMPLEMENTED: this tool only *describes* a layer's pointer constants.\n"
            "  It does not build patch candidates and does not auto-reject non-local edits.\n"
            "  For a candidate, apply the patch to a copy and run the only gate we trust:\n"
            "    rk1828_access_map.py on vendor vs patched, then compare the FULL mapping\n"
            "    (store pc, MMIO target, source slot, old offset, new offset).\n"
            "  See results/2026-11-23-address-reloc/README.md.")
    for lay in layers:
        rows = describe(args.model, start, end, entries, lay, span)
        print("layer 0x%x:" % lay)
        for r in rows:
            kind = r["chain"]["kind"]
            print("  %-14s +0x%-6x pc=0x%06x const=%-8s sites=%s" %
                  (r["name"], r["off"] - lay, r["store_pc"], kind,
                   " ".join("0x%x" % s for s in r["chain"]["sites"]) or "-"))
        if any(r["chain"]["kind"] == "carried" for r in rows):
            print("  -> NOT retargetable locally: at least one base is carried from "
                  "another body (patching it would move other layers too)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
