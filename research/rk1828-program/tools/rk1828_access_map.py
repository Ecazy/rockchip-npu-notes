#!/usr/bin/env python3
"""Map every memory access an RKNN3 command program makes: MMIO, image, and CSR.

Why: three open questions on the "own task" path are all about *who touches what*:

  * what the program does to the `PC` block at `0xfff00000` (in particular `PC+0x40`),
  * which `exec_params` fields the program consumes (i.e. what the Host must provide),
  * what our self-built sub-image is missing relative to the vendor program.

Answering them needs a complete, provenance-carrying access list, not a per-block
field decode.  This tool re-uses `rk1828_weight_layout.transfer` (a symbolic forward
propagation: a register is either a plain constant or `*(image slot) + const`; a sum of
two slot values is dropped instead of being turned into an address) and records:

    read   lw/lh/lb/lbu/lhu        -> address of the load
    write  sw/sh/sb                -> address + symbolic value
    csr    csrr/csrw               -> CSR number + direction (+ value if constant)
    vector vse32.v                 -> destination address (register-group writes)

Each access is classified as `mmio` (0xfff00000..0xfff20000, named `BLOCK+off` by the
same convention as `rk1828_command_scan`), `image` (inside the .rknn file, so a
compiled-in table / header field / patch slot) or `other`.  Accesses are grouped per
task body, split at the `csrr ..., 2000` completion poll, and the position relative to
that poll is reported, because "before the poll" and "after the poll" are different
statements about a device register.

Evidence discipline: an access whose address cannot be proven is reported with
`addr: null` and never contributes to a per-address count.  Nothing is executed.

Usage:
  python3 rk1828_access_map.py --model ../rk182x-re/refs/models/mobilenet_v2_v120.rknn \
      --start 0xabe0 --end 0xfabc --entry 0xaee0 --out results/<dir>/access-map.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_command_scan as base  # noqa: E402
import rk1828_weight_layout as wl  # noqa: E402

MMIO_LO, MMIO_HI = base.MMIO_LO, base.MMIO_HI
POLL_CSR = base.POLL_CSR
LOADS = ("lw", "lh", "lb", "lbu", "lhu")


def classify(addr: int | None, image_len: int) -> str:
    if addr is None:
        return "unresolved"
    if MMIO_LO <= addr < MMIO_HI:
        return "mmio"
    if 0 <= addr < image_len:
        return "image"
    return "other"


def name(addr: int, kind: str) -> str | None:
    if kind == "csr":
        return "csr#%d" % addr
    if kind == "mmio":
        return base.block_name(addr)
    if kind == "image":
        return "image+0x%x" % addr
    if kind == "other":
        return "abs+0x%x" % addr
    return None


def analyse(insns: list[dict], entry: int, image_len: int) -> tuple[list[dict], int]:
    """CFG worklist over `wl.transfer`, recording reads/writes/CSR accesses."""
    import rk1828_cfgvals as cv
    prog = cv.Program(insns)
    if entry not in prog.by_pc:
        raise SystemExit("entry 0x%x not decoded" % entry)
    states = {entry: {}}
    work = [entry]
    seen: dict[int, list[dict]] = {}
    steps = 0
    while work:
        steps += 1
        if steps > 400000:
            raise SystemExit("propagation did not converge")
        pc = work.pop()
        ins = prog.by_pc[pc]
        state = states[pc]
        out, extras = wl.transfer(ins, state)

        accs: list[dict] = []
        mn, ops = ins["mnemonic"], ins["ops"]
        parts = [p.strip() for p in ops.split(",")] if ops else []

        if "store" in extras:
            ev = extras["store"]
            accs.append({"rw": "w", "kind": ev["kind"], "addr": ev["dst_addr"],
                         "value": repr(ev.get("val")) if ev["kind"] == "scalar" else None,
                         "vl": ev["vl"].off if ev.get("vl") else None})
        if mn in LOADS and len(parts) == 2:
            m = base.MEM_RE.match(parts[1])
            a = state.get(m.group(2)) if m else None
            off = base._imm(m.group(1)) if (m and m.group(1)) else 0
            addr = (a.off + off) & 0xFFFFFFFF if (a is not None and a.mem is None) else None
            accs.append({"rw": "r", "kind": "scalar", "addr": addr, "value": None, "vl": None})
        if mn in ("csrr", "csrw", "csrwi", "csrrw", "csrrs", "csrrc"):
            num = None
            for p in reversed(parts):
                try:
                    num = base._imm(p)
                    break
                except (ValueError, TypeError):
                    continue
            val = None
            if mn != "csrr" and len(parts) >= 2:
                src = state.get(parts[-2]) if parts[-2] in state else None
                val = repr(src) if src is not None else "unknown"
            accs.append({"rw": "r" if mn == "csrr" else "w", "kind": "csr",
                         "addr": num, "value": val, "vl": None})

        for a in accs:
            a["pc"] = pc
            a["cls"] = "csr" if a["kind"] == "csr" else classify(a["addr"], image_len)
            a["name"] = name(a["addr"], a["cls"])
            seen.setdefault(pc, []).append(a)

        if mn == "jal" and cv.parts_is_call(ops):
            out = {k: v for k, v in out.items()
                   if k not in cv.CALLER_SAVED and not k.startswith("$v")}
        for nx in prog.succ[pc]:
            old = states.get(nx)
            if old is None:
                states[nx] = dict(out)
                work.append(nx)
            else:
                merged = {k: v for k, v in old.items() if k in out and out[k] == v}
                if merged.keys() != old.keys():
                    states[nx] = merged
                    work.append(nx)
    flat = [a for pc in sorted(seen) for a in seen[pc]]
    return flat, steps


def split_tasks(accesses: list[dict], insns: list[dict]) -> list[list[dict]]:
    order = [i["pc"] for i in insns if not i["unknown"]]
    idx = {pc: n for n, pc in enumerate(order)}
    poll_idx = [idx[i["pc"]] for i in insns
                if i["mnemonic"] == "csrr" and ("%d" % POLL_CSR) in i["ops"] and i["pc"] in idx]
    if not poll_idx:
        return [accesses]
    tasks: list[list[dict]] = [[] for _ in range(len(poll_idx) + 1)]
    for a in accesses:
        k = 0
        while k < len(poll_idx) and idx.get(a["pc"], -1) > poll_idx[k]:
            k += 1
        a["task"] = k
        tasks[k].append(a)
    return tasks


def summarise(tasks: list[list[dict]]) -> dict:
    """Per (class, name, direction): count, distinct values, task positions."""
    agg: dict[tuple, dict] = {}
    for k, evs in enumerate(tasks):
        # position of the completion poll inside this task body
        poll_pc = None
        for a in evs:
            if a["kind"] == "csr" and a["rw"] == "r" and a["addr"] == POLL_CSR:
                poll_pc = a["pc"] if poll_pc is None else min(poll_pc, a["pc"])
        for a in evs:
            if a["addr"] is None:
                key = (a["cls"], "unresolved:" + a["kind"], a["rw"])
            else:
                key = (a["cls"], a["name"], a["rw"])
            rec = agg.setdefault(key, {"cls": key[0], "name": key[1], "rw": key[2],
                                       "count": 0, "values": collections.Counter(),
                                       "before_poll": 0, "after_poll": 0, "tasks": set()})
            rec["count"] += 1
            rec["tasks"].add(k)
            if a["value"] is not None:
                rec["values"][a["value"]] += 1
            if poll_pc is None or a["pc"] < poll_pc:
                rec["before_poll"] += 1
            else:
                rec["after_poll"] += 1
    out = []
    for rec in sorted(agg.values(), key=lambda r: (r["cls"], r["name"], r["rw"])):
        rec["task_count"] = len(rec.pop("tasks"))
        rec["values"] = {v: n for v, n in rec["values"].most_common(6)}
        out.append(rec)
    return {"groups": out, "task_bodies": len(tasks)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--entry", required=True,
                    help="one or more entry points, comma separated (e.g. 0xabe0,0xaee0); "
                         "the prologue and the task function are not reachable from each other "
                         "because `jalr` ends a path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    start, end = int(args.start, 0), int(args.end, 0)
    entries = [int(x, 0) for x in args.entry.split(",")]
    blob = open(args.model, "rb").read()
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(blob[start:end], start, td)
    insns, unknown = base.parse_llvm(text)
    accesses, steps = [], 0
    for e in entries:
        part, st = analyse(insns, e, len(blob))
        steps += st
        accesses.extend(part)
    seen = set()
    uniq = []
    for a in accesses:
        key = (a["pc"], a["rw"], a["addr"], a["value"], a["kind"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(a)
    accesses = uniq
    tasks = split_tasks(accesses, insns)
    summary = summarise(tasks)
    doc = {"model": os.path.abspath(args.model), "sha256": base.sha256_file(args.model),
           "code": ["0x%x" % start, "0x%x" % end],
           "entries": ["0x%x" % e for e in entries],
           "instructions": len(insns), "undecodable": unknown, "steps": steps,
           "summary": summary, "accesses": accesses}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    print("instructions %d (undecodable %d) | steps %d | task bodies %d | accesses %d" %
          (len(insns), unknown, steps, summary["task_bodies"], len(accesses)))
    print("%-9s %-18s %-2s %5s %6s %6s  %s" %
          ("class", "target", "rw", "count", "before", "after", "values"))
    for g in summary["groups"]:
        print("%-9s %-18s %-2s %5d %6d %6d  %s" %
              (g["cls"], g["name"], g["rw"], g["count"], g["before_poll"],
               g["after_poll"], g["values"] or ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
