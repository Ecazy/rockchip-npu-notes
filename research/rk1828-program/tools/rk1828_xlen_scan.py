#!/usr/bin/env python3
"""Decide, from BYTES alone, whether a RISC-V code region is compatible with RV32 / RV64.

Why: the engine that runs our control program is assumed to be RV32 because the vendor
toolkit's makefile template compiles model programs with `-march=rv32imfv_zicsr_zvfh
-mabi=ilp32f`.  That is a *tool-side default*, not a certificate from any artifact: the
`.rknn` payload is produced by `objcopy -O binary`, so ELF class and `.riscv.attributes`
are gone, and the firmware images contain neither an ELF header nor an arch string (see
`results/.../e26-xlen/`).  XLEN decides pointer width and sign extension, and three earlier
main-line conclusions in this project already died on a wrong coordinate/width premise, so
it has to be treated as an unverified premise (`U-25`) until measured.

What this scanner can and cannot do
-----------------------------------
* A **hard RV64-only encoding** in executed code is *proof of RV64* (RV32 would trap).
* The absence of such encodings is NOT proof of RV32: an RV64 program that never needs
  64-bit arithmetic looks identical.
* The compressed slots that mean different things depending on XLEN are reported as
  ambiguous, and the `c.jal`/`c.addiw` reading is additionally *checked for consistency*
  (`c.jal` targets must land inside the region and on instruction boundaries).

Every 2-byte slot of the region is classified (no reliance on a disassembler's stopping
behaviour -- capstone silently stops at the first undecodable word, which already caused one
misjudgement in this project), and the covered byte count is printed so truncation cannot go
unnoticed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def classify(w: int) -> str:
    """Classify one 4-byte word by its *encoding* (never by a disassembler's XLEN choice)."""
    op = w & 0x7F
    funct3 = (w >> 12) & 0x7
    funct7 = (w >> 25) & 0x7F
    if op == 0x1B:
        return "rv64-only:OP-IMM-32(addiw/slliw/srliw/sraiw)"
    if op == 0x3B:
        return "rv64-only:OP-32(addw/sllw/srlw/sraw/subw)"
    if op == 0x03 and funct3 == 0b011:
        return "rv64-only:ld"
    if op == 0x03 and funct3 == 0b110:
        return "rv64-only:lwu"
    if op == 0x23 and funct3 == 0b011:
        return "rv64-only:sd"
    if op == 0x13 and funct3 in (0b001, 0b101) and ((w >> 25) & 0x7F):
        return "rv64-only:shift>=32(OP-IMM)"
    if op == 0x33 and funct3 in (0b001, 0b101) and funct7 in (0x00, 0x20) and ((w >> 25) & 0x20):
        return "rv64-only:shift>=32(OP)"
    return ""


def compressed_class(h: int) -> tuple:
    """(kind, note) for one 2-byte parcel, where kind is
    'ok' | 'rv32-only' | 'rv64-only' | 'ambiguous' | 'illegal'."""
    q = h & 0x3
    f3 = (h >> 13) & 0x7
    if q == 0:
        if f3 == 0b011:
            return ("ambiguous", "c.flw(RV32C+F) / c.ld(RV64C)")
        if f3 == 0b111:
            return ("ambiguous", "c.fsw(RV32C+F) / c.sd(RV64C)")
        if h == 0x0000:
            return ("zero", "0x0000: defined-illegal encoding; in this image it is padding")
        return ("ok", "")
    if q == 1:
        if f3 == 0b001:
            return ("ambiguous", "c.jal(RV32 only) / c.addiw(RV64 only)")
        if f3 == 0b000:
            return ("rv32-only", "c.addi4spn(RV32C) / c.addi4spn(RV64C, same)")
        return ("ok", "")
    if q == 2:
        if f3 == 0b100:
            return ("ok", "c.lw/c.srli.. (XLEN-independent)")
        return ("ok", "")
    return ("ok", "")


def scan(blob: bytes, base: int, jal_targets_out: list) -> dict:
    """Walk the region 2 bytes at a time; count classes and check c.jal target validity."""
    n = len(blob) - (len(blob) % 2)
    res = {"bytes": len(blob), "parcels": 0, "rv64_only_32": [], "rv32_only_16": [],
           "ambiguous_16": {}, "illegal_16": [], "zero_16": 0, "jal_vs_addiw": []}
    i = 0
    while i + 1 < n:
        h = int.from_bytes(blob[i:i + 2], "little")
        if (h & 0x3) == 0x3:                      # 32-bit instruction
            if i + 4 > n:
                res.setdefault("truncated_tail", []).append(base + i)
                break
            w = int.from_bytes(blob[i:i + 4], "little")
            c = classify(w)
            if c.startswith("rv64-only"):
                res["rv64_only_32"].append({"pc": base + i, "word": "0x%08x" % w, "kind": c})
            i += 4
        else:
            kind, note = compressed_class(h)
            res["parcels"] += 1
            if kind == "rv64-only":
                res["rv64_only_32"].append({"pc": base + i, "half": "0x%04x" % h, "kind": note})
            elif kind == "rv32-only":
                res["rv32_only_16"].append({"pc": base + i, "half": "0x%04x" % h, "kind": note})
            elif kind == "ambiguous":
                res["ambiguous_16"][note] = res["ambiguous_16"].get(note, 0) + 1
                if note.startswith("c.jal"):
                    imm = ((h >> 12) & 0x1) << 11 | ((h >> 11) & 0x1) << 4 | \
                          ((h >> 9) & 0x3) << 8 | ((h >> 8) & 0x1) << 10 | \
                          ((h >> 7) & 0x1) << 6 | ((h >> 6) & 0x1) << 7 | \
                          ((h >> 3) & 0x7) << 1 | ((h >> 2) & 0x1) << 5
                    imm = (imm ^ 0x800) - 0x800
                    tgt = base + i + imm
                    inside = base <= tgt < base + len(blob)
                    res["jal_vs_addiw"].append({"pc": base + i, "half": "0x%04x" % h,
                                                "jal_target": tgt, "inside_region": inside})
                    jal_targets_out.append(tgt)
            elif kind == "zero":
                res["zero_16"] += 1
            elif kind == "illegal":
                res["illegal_16"].append({"pc": base + i, "half": "0x%04x" % h})
            i += 2
    res["covered_bytes"] = i
    res["coverage_ok"] = (i >= n)
    return res


def jal_target_alignment(res: dict, blob: bytes, base: int) -> dict:
    """Are the c.jal targets consistent with being jump targets (else c.addiw is likelier)?"""
    # walk the instruction boundaries the decode itself produces
    bounds, i = [], 0
    while i + 1 < len(blob):
        h = int.from_bytes(blob[i:i + 2], "little")
        bounds.append(base + i)
        i += 4 if (h & 0x3) == 0x3 else 2
    bset = set(bounds)
    hits = res["jal_vs_addiw"]
    aligned = sum(1 for h in hits if h["jal_target"] in bset)
    return {"count": len(hits), "inside_region": sum(1 for h in hits if h["inside_region"]),
            "on_instruction_boundary": aligned,
            "verdict": ("c.jal plausible" if hits and aligned >= 0.8 * len(hits)
                        else "c.jal implausible -> c.addiw (RV64) likelier" if hits
                        else "no c.jal/c.addiw slots")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="container or raw file")
    ap.add_argument("--sub-base", default=None, help="sub-image base inside the file (default: from NNRV)")
    ap.add_argument("--start", required=True, help="region start, sub-relative")
    ap.add_argument("--length", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    d = open(a.image, "rb").read()
    if a.sub_base:
        sub = int(a.sub_base, 0)
    else:
        m = d.find(b"NNRV")
        if m < 0:
            raise SystemExit("no NNRV in %s; pass --sub-base" % a.image)
        sub = m - 0x10
    start, length = int(a.start, 0), int(a.length, 0)
    blob = d[sub + start:sub + start + length]
    if len(blob) != length:
        raise SystemExit("region runs past the file (%d < %d)" % (len(blob), length))
    jal = []
    res = scan(blob, start, jal)
    res.update({
        "label": a.label or os.path.basename(a.image),
        "image": os.path.abspath(a.image), "sub_base": hex(sub),
        "region": {"start": hex(start), "length": hex(length)},
        "hard_rv64_evidence": len(res["rv64_only_32"]) > 0,
        "hard_rv32_evidence": len(res["rv32_only_16"]) > 0,
        "jal_check": jal_target_alignment(res, blob, start),
    })
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
