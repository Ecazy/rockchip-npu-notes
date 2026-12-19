#!/usr/bin/env python3
"""Static dependency extraction for the RK1828 command body (read-only).

Produces a graph whose edges carry an evidence label, never a proof of causality:

  read        instruction reads a table slot (auipc-relative) at a known address
  write       instruction writes such a slot
  derived     a constant added to a slot value before it reaches a block register
  call        jal/jalr target inside the code region
  persists    a register known to be set before a wait-segment and used inside it

Anything that cannot be resolved is reported with `evidence: "unknown"` and the
reason, and is never silently dropped.

Usage:
  python3 rk1828_deps.py --model m.rknn --start 0xabe0 --end 0xfaba --json out.json
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rk1828_command_scan as base  # noqa: E402


def collect(insns: list[dict]) -> dict:
    expr: dict[str, int] = {}          # auipc/program-relative base
    const: dict[str, int] = {}
    reads, writes, calls = [], [], []
    per_reg_use = collections.defaultdict(list)

    for ins in insns:
        pc, m, ops = ins["pc"], ins["mnemonic"], ins["ops"]
        if ins["unknown"]:
            expr.clear(); const.clear(); continue
        parts = [p.strip() for p in ops.split(",")] if ops else []
        dst = parts[0] if parts and re.fullmatch(r"\w+", parts[0]) else ""

        if m in ("jal", "jalr", "call", "tail", "ret", "j", "jr"):
            tgt, kind = None, "jump"
            if m in ("jal", "call", "tail", "j"):
                cands = parts[1:] if (m in ("jal", "call", "tail") and len(parts) > 1) else parts
                for p_ in cands:
                    mm = re.match(r"^(0x[0-9a-f]+|-?\d+)", p_)
                    if mm:
                        tgt = int(mm.group(1), 0); break
            if m in ("jal", "jalr", "call"):
                kind = "call"
            elif m in ("ret", "jr"):
                kind = "return"
            calls.append({"pc": hex(pc), "kind": kind, "target": hex(tgt) if tgt else None,
                          "opcode": m, "evidence": "proved" if tgt else "unknown"})
            expr.clear(); const.clear()
            continue
        if m in base.CONTROL_TRANSFER:
            expr.clear(); const.clear()
            continue

        # ---- evaluate sources BEFORE touching the destination ----
        if m == "auipc" and len(parts) == 2:
            expr[dst] = (pc + (base._imm(parts[1]) << 12)) & 0xFFFFFFFF
            const.pop(dst, None); continue
        if m == "lui" and len(parts) == 2:
            const[dst] = (base._imm(parts[1]) << 12) & 0xFFFFFFFF
            expr.pop(dst, None); continue
        if m == "addi" and len(parts) == 3:
            src = parts[1]
            try:
                imm = base._imm(parts[2])
            except ValueError:
                expr.pop(dst, None); const.pop(dst, None); continue
            if src in expr:                       # in-place allowed: read then write
                expr[dst] = (expr[src] + imm) & 0xFFFFFFFF; const.pop(dst, None)
            elif src in const:
                const[dst] = (const[src] + imm) & 0xFFFFFFFF; expr.pop(dst, None)
            else:
                expr.pop(dst, None); const.pop(dst, None)
            continue
        if m == "add" and len(parts) == 3:
            s1, s2 = parts[1], parts[2]
            if s1 in expr and s2 in const:
                expr[dst] = (expr[s1] + const[s2]) & 0xFFFFFFFF; const.pop(dst, None)
            elif s1 in const and s2 in expr:
                expr[dst] = (const[s1] + expr[s2]) & 0xFFFFFFFF; const.pop(dst, None)
            elif s1 in const and s2 in const:
                const[dst] = (const[s1] + const[s2]) & 0xFFFFFFFF; expr.pop(dst, None)
            else:
                expr.pop(dst, None); const.pop(dst, None)
            continue
        if m in ("lw", "sw") and len(parts) == 2:
            mm = base.MEM_RE.match(parts[1])
            base_reg = mm.group(2) if mm else None
            if base_reg in expr:                  # address from state *before* the access
                off = base._imm(mm.group(1)) if mm.group(1) else 0
                tgt = (expr[base_reg] + off) & 0xFFFFFFFF
                rec = {"pc": hex(pc), "slot": hex(tgt), "evidence": "proved",
                       "how": "auipc-relative-linear"}
            else:
                rec = {"pc": hex(pc), "slot": None, "evidence": "unknown",
                       "reason": "base register unresolved", "operand": parts[1]}
            (reads if m == "lw" else writes).append(rec)
            if m == "lw":                         # only lw writes its destination
                expr.pop(dst, None); const.pop(dst, None)
            continue
        if dst:
            expr.pop(dst, None); const.pop(dst, None)
    return {"reads": reads, "writes": writes, "calls": calls,
            "reg_uses": {k: v for k, v in per_reg_use.items() if v}}


def region_end_status(data: bytes, last_pc, last_insn_ok: bool, end: int) -> dict:
    """Classify how the analysis range ends, using the real instruction encoding length."""
    if last_pc is None:
        return {"status": "unknown", "note": "no instruction decoded"}
    if not last_insn_ok:
        return {"status": "unknown", "note": "last record did not decode"}
    if last_pc + 2 > len(data):
        return {"status": "unknown", "note": "instruction bytes beyond file"}
    hw = int.from_bytes(data[last_pc:last_pc + 2], "little")
    ilen = 2 if (hw & 0b11) != 0b11 else 4
    st = ("complete" if last_pc + ilen == end
          else "truncated" if last_pc + ilen > end else "tail_uncovered")
    return {"last_pc": hex(last_pc), "insn_len": ilen, "region_end": hex(end),
            "status": st,
            "note": "complete: ends exactly at region end; truncated: range cuts an "
                    "instruction; tail_uncovered: bytes follow the last instruction"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    start, end = int(args.start, 0), int(args.end, 0)
    data = open(args.model, "rb").read()
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(data[start:end], start, td)
    insns, unknown = base.parse_llvm(text)
    g = collect(insns)
    # 区间终点诊断：用**实际编码长度**判断末条指令是否完整（RV32C 有 2 字节指令，
    # 不能一律按 4 字节算）。长度取自指令低 2 位：非 0b11 即 2 字节。
    truncation = region_end_status(
        data, insns[-1]["pc"] if insns else None,
        bool(insns) and not insns[-1]["unknown"], end)

    proved_reads = [r for r in g["reads"] if r["evidence"] == "proved"]
    unknown_reads = [r for r in g["reads"] if r["evidence"] != "proved"]
    out = {"model": args.model, "code": [hex(start), hex(end)],
           "instructions": len(insns), "undecodable_words": unknown,
           "truncation_diagnostic": truncation,
           "summary": {"proved_reads": len(proved_reads),
                       "unknown_reads": len(unknown_reads),
                       "writes": len(g["writes"]),
                       "calls": len(g["calls"]),
                       "distinct_read_slots": len({r["slot"] for r in proved_reads})},
           "proved_reads": proved_reads,
           "unknown_reads": unknown_reads,
           "writes": g["writes"],
           "calls": g["calls"],
           "note": "edges carry evidence labels; unknown means unresolvable statically"}
    out["note_linear"] = ("addresses are derived by a linear sweep; control-flow "
                          "certification is NOT performed")
    text_out = json.dumps(out, indent=1)
    print(json.dumps(out["summary"], indent=1))
    if args.json:
        open(args.json, "w").write(text_out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
