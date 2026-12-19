#!/usr/bin/env python3
"""SUPERSEDED (2026-11-23) by rk1828_groupdump.py / rk1828_cfgvals.py.

This tool pairs `vle32.v` -> `vse32.v` with a *linear* register tracker that
clears every register at a control transfer.  It therefore loses the table
pointers that the compiler carries across task bodies (`s7`/`s10`/`s11`/`ra`),
which made 81 vector stores look unpaired (296/377) and produced the wrong
conclusion "seg 42 is missing the CORE and DPU_RDMA groups".

Use `rk1828_groupdump.py`, which resolves the same pairs over a CFG with a
worklist constant propagation and also reports the table *contents*.
Kept only so older result files remain reproducible.

----

Original docstring follows.

Recover the per-task register-group tables from an RKNN3 command program.

Why: the vendor program does not emit register values inline.  Each task loads a
contiguous run of words from an `auipc`-relative table and stores it into
`block base + offset` with a vector store.  To author our own operator we need the
table layout: where each run lives, how long it is, and which block offset it feeds.

This tool pairs every `vle32.v` source with the following `vse32.v` destination and
reports, per task segment (segments open at the `csrr 0x7D0` completion poll):

    segment | # | source (file offset) | words | -> block+offset

It also reports how the program reaches `exec_params`, i.e. which registers hold the
`const_addr` / `io_addr` bases, because those are the values the runtime rewrites
before a run (specs/container-v3.md, H3).

Static only: nothing is executed.

Usage:
  python3 rk1828_tasktable.py --model ../rk182x-re/refs/models/mobilenet_v2_v120.rknn \
      --start 0xabe0 --end 0xfabc --out results/<dir>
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

MMIO_LO, MMIO_HI = base.MMIO_LO, base.MMIO_HI
BLOCKS = base.BLOCKS


def block_name(addr: int) -> str:
    off = addr - MMIO_LO
    b = max((k for k in BLOCKS if off >= k), default=0)
    return "%s+0x%x" % (BLOCKS[b], off - b)


def track(insns: list[dict]) -> dict:
    """Track immediates and auipc-relative address expressions per register."""
    imm: dict[str, int] = {}
    expr: dict[str, int] = {}          # register -> resolved absolute address
    vl: str = "unknown"
    seg = 0
    segments: dict[int, dict] = {0: {"loads": [], "stores": 0}}
    pending_load: dict[str, dict] = {}  # vector reg -> last load record
    pairs: list[dict] = []
    exec_params_hits: list[dict] = []

    for ins in insns:
        if ins["unknown"]:
            imm.clear(); expr.clear(); pending_load.clear()
            continue
        pc, mnem, ops = ins["pc"], ins["mnemonic"], ins["ops"]
        parts = [p.strip() for p in ops.split(",")] if ops else []
        dest = parts[0] if parts and re.fullmatch(r"\w+", parts[0]) else ""

        if mnem == "csrr" and len(parts) == 2 and base._imm(parts[1]) == base.POLL_CSR:
            seg += 1
            segments.setdefault(seg, {"loads": [], "stores": 0})
            continue

        if mnem in base.CONTROL_TRANSFER:
            imm.clear(); expr.clear(); pending_load.clear()
            continue

        if mnem == "auipc" and len(parts) == 2:
            expr[dest] = (pc + (base._imm(parts[1]) << 12)) & 0xFFFFFFFF
            imm.pop(dest, None)
            continue
        if mnem == "lui" and len(parts) == 2:
            imm[dest] = (base._imm(parts[1]) << 12) & 0xFFFFFFFF
            expr.pop(dest, None)
            continue
        if mnem in ("addi", "add") and len(parts) == 3:
            src, x = parts[1], parts[2]
            if src in expr:
                try:
                    expr[dest] = (expr[src] + (base._imm(x) if mnem == "addi" else 0)) & 0xFFFFFFFF
                    imm.pop(dest, None)
                except ValueError:
                    expr.pop(dest, None)
            elif src in imm:
                try:
                    v = base._imm(x) if mnem == "addi" else imm.get(x)
                    if v is None:
                        raise ValueError
                    imm[dest] = (v + imm[src]) & 0xFFFFFFFF if mnem == "add" else (imm[src] + v) & 0xFFFFFFFF
                except (ValueError, TypeError):
                    imm.pop(dest, None)
                expr.pop(dest, None)
            else:
                imm.pop(dest, None); expr.pop(dest, None)
            continue

        if mnem == "li" and len(parts) == 2:
            try:
                imm[dest] = base._imm(parts[1]) & 0xFFFFFFFF; expr.pop(dest, None)
            except ValueError:
                imm.pop(dest, None)
            continue

        m = base.VL_RE.match(mnem + " " + ops)
        if m:
            src = m.group(2)
            if src.isdigit():
                vl = src
            elif src in imm:                      # e.g. `li a5, 32` then `vsetvli zero, a5, ...`
                vl = str(imm[src])
            else:
                vl = "dyn:%s" % src
            continue

        if mnem == "vle32.v" and len(parts) == 2:
            mm = base.MEM_RE.match(parts[1])
            if mm:
                reg = mm.group(2)
                if reg in expr:
                    pending_load[parts[0]] = {"pc": pc, "src": expr[reg], "vl": vl, "seg": seg}
                elif reg in imm:
                    src = imm[reg]
                    pending_load[parts[0]] = {"pc": pc, "src": src, "vl": vl, "seg": seg,
                                              "kind": "imm-abs" if src >= MMIO_LO else "imm"}
                    if src >= MMIO_LO:
                        exec_params_hits.append({"pc": pc, "target": block_name(src), "how": "imm"})
            continue

        if mnem == "vse32.v" and len(parts) == 2:
            mm = base.MEM_RE.match(parts[1])
            rec = pending_load.pop(parts[0], None)
            if mm and mm.group(2) in imm:
                off = base._imm(mm.group(1)) if mm.group(1) else 0
                tgt = (imm[mm.group(2)] + off) & 0xFFFFFFFF
                if MMIO_LO <= tgt < MMIO_HI:
                    segments.setdefault(rec["seg"] if rec else seg, {"loads": [], "stores": 0})
                    segments[rec["seg"] if rec else seg]["stores"] += 1
                    if rec:
                        pairs.append({"seg": rec["seg"], "src": rec["src"], "vl": rec["vl"],
                                      "dst": block_name(tgt), "dst_addr": tgt, "pc": pc})
            continue

        if dest:
            imm.pop(dest, None); expr.pop(dest, None)

    return {"pairs": pairs, "segments": segments, "exec_params_hits": exec_params_hits}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    start, end = int(args.start, 0), int(args.end, 0)
    data = open(args.model, "rb").read()
    blob = data[start:end]
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(blob, start, td)
    insns, unknown = base.parse_llvm(text)
    res = track(insns)

    data_lo, data_hi = 0x19000, 0x22F7A
    in_data = [p for p in res["pairs"] if data_lo <= p["src"] < data_hi]
    outside = [p for p in res["pairs"] if not (data_lo <= p["src"] < data_hi)]
    srcs = sorted({p["src"] for p in in_data})
    gaps = [b - a for a, b in zip(srcs, srcs[1:])]
    vls = collections.Counter(p["vl"] for p in res["pairs"])
    dsts = collections.Counter(p["dst"] for p in res["pairs"])

    summary = {
        "model": os.path.abspath(args.model), "code": [hex(start), hex(end)],
        "instructions": len(insns), "unknown": unknown,
        "pairs_recovered": len(res["pairs"]),
        "pairs_in_data_region": len(in_data),
        "pairs_outside_data_region": len(outside),
        "distinct_table_offsets": len(srcs),
        "table_span": [hex(srcs[0]), hex(srcs[-1])] if srcs else None,
        "gap_histogram": dict(sorted(collections.Counter(gaps).items())[:12]),
        "vl_histogram": dict(vls), "dest_histogram": dict(dsts),
        "exec_params_hits": res["exec_params_hits"][:10],
        "per_segment": {},
    }
    by_seg = collections.defaultdict(list)
    for p in res["pairs"]:
        by_seg[p["seg"]].append({"src": hex(p["src"]), "vl": p["vl"], "dst": p["dst"]})
    summary["per_segment"] = {str(k): v for k, v in sorted(by_seg.items())[:6]}

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "tasktable.json")
    json.dump({"summary": summary, "pairs": res["pairs"]}, open(out, "w"), indent=1)

    print("pairs recovered:", summary["pairs_recovered"],
          "| in data region:", summary["pairs_in_data_region"],
          "| distinct src offsets:", summary["distinct_table_offsets"])
    print("table span:", summary["table_span"])
    print("vl:", summary["vl_histogram"])
    print("dest:", summary["dest_histogram"])
    print("gap histogram (top):", summary["gap_histogram"])
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
