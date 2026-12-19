#!/usr/bin/env python3
"""Offline audit of recorded device experiments: decode what was *actually* written.

Why this exists
---------------
The first device round produced four runs whose *labels* did not match the bytes they
patched: `addi` takes a 12-bit **signed** immediate and a hand-written `lui` imm field
was off by one literal, so "0x0fff" really wrote 0x000fffff and "0xffffffff" really wrote
0xffffefff.  Those runs then entered a results table under the wrong value.  A label is
not evidence; only the bytes in `patched.rknn` are.

This tool re-derives, for every experiment directory:

  * the vendor image and the patched image it was built from (sha256 of both);
  * every differing byte range, and which *known patch site* it falls in;
  * for the `PC+0x40` value builder: the value the two instructions actually leave in
    `a4` (decoded from the instruction words, not from the label);
  * for the `ret` site: whether the instruction is still `ret` or became a self-loop;
  * the recorded run outcome (checksum / wall clock / health check) or the reason there
    is none.

Nothing is executed and no device is touched.  The output is `audit.json` plus a table.

Usage:
  python3 rk1828_experiment_audit.py --dir results/2026-11-24-pc40-device \
      --model ../rk182x-re/refs/models/mobilenet_v2_v120.rknn --json <out>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

PC40_LUI = 0xAF9C
PC40_ADDI = 0xAFA0
RET_PC = 0xFAB8
ORACLE = "0x15ad8318e64ce586"

# What the *vendor* image has at those sites (see tests/test_pc40_patch_sites.py).
VENDOR = {"pc40_lui": "37078000", "pc40_addi": "1307f7ff", "ret": "67800000"}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sext(v: int, bits: int) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def decode_lui_addi(lui: bytes, addi: bytes):
    """Return (value_of_a4, description) or (None, reason) if the words are not lui/addi."""
    wl = int.from_bytes(lui, "little")
    wa = int.from_bytes(addi, "little")
    if wl & 0x7F != 0x37:
        return None, "0x%x is not lui (opcode 0x%x)" % (wl, wl & 0x7F)
    if wa & 0x7F != 0x13 or (wa >> 12) & 7 != 0:
        return None, "0x%x is not addi" % wa
    rd_l = (wl >> 7) & 0x1F
    imm20 = (wl >> 12) & 0xFFFFF
    rs1 = (wa >> 15) & 0x1F
    rd_a = (wa >> 7) & 0x1F
    imm12 = _sext((wa >> 20) & 0xFFF, 12)
    if not (rs1 == rd_l == rd_a):
        return None, "not a self-add (rd_l=%d rs1=%d rd_a=%d)" % (rd_l, rs1, rd_a)
    if imm20 & 0x80000:            # sign-extended 20-bit imm, as the ISA specifies
        imm20 -= 1 << 20
    value = ((imm20 << 12) + imm12) & 0xFFFFFFFF
    return value, "lui a%d, %d ; addi a%d, a%d, %d" % (rd_l, imm20, rd_a, rs1, imm12)


def label_value(label: str):
    """Best-effort value a label claims: `...-0x1234`, `...-0fff`, `...-zero`, `...-bit11`."""
    tail = label.split("-")[-1]
    if tail == "zero":
        return 0
    if tail.startswith("bit") and tail[3:].isdigit():
        return 1 << int(tail[3:])
    t = tail[2:] if tail.lower().startswith("0x") else tail
    if t and all(c in "0123456789abcdefABCDEF" for c in t):
        try:
            return int(t, 16)
        except ValueError:
            return None
    return None


def classify_sites(vendor: bytes, patched: bytes) -> dict:
    """Which known patch sites differ, and what the patched bytes decode to."""
    out = {"pc40_value": None, "pc40_decode": None, "ret_is_selfloop": None,
           "other_diffs": [], "diff_bytes": 0}
    if len(vendor) != len(patched):
        out["length_mismatch"] = [len(vendor), len(patched)]
        return out
    diffs, i = [], 0
    while i < len(vendor):
        if vendor[i] != patched[i]:
            j = i
            while j < len(vendor) and vendor[j] != patched[j]:
                j += 1
            diffs.append((i, j - i))
            i = j
        else:
            i += 1
    out["diff_bytes"] = sum(n for _, n in diffs)
    for off, n in diffs:
        touched = {name for name, pc in (("pc40_lui", PC40_LUI), ("pc40_addi", PC40_ADDI),
                                         ("ret", RET_PC))
                   if off < pc + 4 and pc < off + n}
        out["other_diffs"].extend([{"offset": off, "len": n, "sites": sorted(touched)}])
    if patched[PC40_LUI:PC40_LUI + 8] != vendor[PC40_LUI:PC40_LUI + 8]:
        v, why = decode_lui_addi(patched[PC40_LUI:PC40_LUI + 4],
                                 patched[PC40_ADDI:PC40_ADDI + 4])
        out["pc40_value"] = v
        out["pc40_decode"] = why
    else:
        v, why = decode_lui_addi(vendor[PC40_LUI:PC40_LUI + 4],
                                 vendor[PC40_ADDI:PC40_ADDI + 4])
        out["pc40_value"] = v
        out["pc40_decode"] = why + " (vendor)"
    ret = patched[RET_PC:RET_PC + 4]
    out["ret_is_selfloop"] = ret.hex() != VENDOR["ret"]
    out["ret_bytes"] = ret.hex()
    return out


def audit(directory: str, model: str) -> dict:
    vendor = open(model, "rb").read()
    rows = []
    for name in sorted(os.listdir(directory)):
        d = os.path.join(directory, name)
        if not os.path.isdir(d):
            continue
        p = os.path.join(d, "patched.rknn")
        rec_path = os.path.join(d, "record.json")
        rec = json.load(open(rec_path)) if os.path.exists(rec_path) else None
        patched = open(p, "rb").read() if os.path.exists(p) else vendor
        row = {"label": name, "has_patched_image": os.path.exists(p),
               "has_record": rec is not None}
        row.update(classify_sites(vendor, patched))
        if rec:
            run, health = rec.get("run") or {}, rec.get("health") or {}
            row.update({"declared_label": rec.get("label"),
                        "checksum": run.get("checksum"),
                        "run_ms": run.get("run_ms"),
                        "run_status": run.get("status"),
                        "wall_s": run.get("wall_s"),
                        "health_checksum": health.get("checksum"),
                        "health_ok": health.get("checksum") == ORACLE,
                        # a hash prefix, NOT a value: named so nobody reads it as the
                        # intended PC+0x40 value (that is `label_value`)
                        "patched_sha256_prefix": (rec.get("patched_sha256") or "")[:8] or None})
        else:
            log = os.path.join(d, "run.log")
            size = os.path.getsize(log) if os.path.exists(log) else 0
            row.update({"checksum": None, "run_ms": None, "run_status": "no record",
                        "wall_s": None, "health_checksum": None, "health_ok": None,
                        "patched_sha256_prefix": None,
                        "note": "run.log %d bytes, no record.json (interrupted run)" % size})
        # Is the label consistent with what the bytes really write?  Labels are the
        # *intent* ("0x0fff", "zero", "bit11"); only the bytes are evidence.
        lab = (row.get("declared_label") or name)
        claimed = label_value(lab)
        row["label_value"] = claimed
        row["value_matches_label"] = (None if claimed is None or row["pc40_value"] is None
                                      else claimed == row["pc40_value"])
        rows.append(row)
    # Three different counts, deliberately not collapsed into one "usable":
    #   with_checksum      -- the run produced an output checksum at all
    #   decodable          -- ...and the patched bytes really encode a PC+0x40 value, so
    #                         the row may enter the field judgement
    #   timeout_no_output  -- ran out of wall clock and produced nothing (a different
    #                         failure class from "wrong checksum"; must not be merged)
    with_cs = [r for r in rows if r["has_record"] and r["checksum"]]
    decodable = [r for r in with_cs if r["pc40_value"] is not None]
    no_out = [r for r in rows if r.get("run_status") in ("timeout", "no record") or
              (r["has_record"] and not r["checksum"])]
    for r in rows:
        if not r["checksum"]:
            r["outcome"] = "no_output_timeout" if r.get("run_status") == "timeout" else "no_output"
        elif r["checksum"].lower() == ORACLE:
            r["outcome"] = "oracle"
        else:
            r["outcome"] = "wrong_checksum"
    return {"directory": os.path.abspath(directory), "model": os.path.abspath(model),
            "model_sha256": sha256(vendor), "oracle": ORACLE,
            "n_dirs": len(rows),
            "n_with_checksum": len(with_cs),
            "n_decodable_pc40_samples": len(decodable),
            "n_no_output": len(no_out),
            "n_label_mismatch": sum(1 for r in rows if r["value_matches_label"] is False),
            "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    doc = audit(args.dir, args.model)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(doc, fh, indent=1)
    print("%d dirs | %d with checksum | %d decodable PC+0x40 samples | %d with no output"
          " | %d label/value mismatches" %
          (doc["n_dirs"], doc["n_with_checksum"], doc["n_decodable_pc40_samples"],
           doc["n_no_output"], doc["n_label_mismatch"]))
    print("%-24s %-10s %-10s %-4s %-20s %8s %s" %
          ("dir", "label_val", "actual", "ok", "checksum", "run_ms", "health"))
    for r in doc["rows"]:
        lv = "0x%x" % r["label_value"] if r["label_value"] is not None else "-"
        av = "0x%x" % r["pc40_value"] if r["pc40_value"] is not None else "-"
        ok = {True: "yes", False: "NO", None: "-"}[r["value_matches_label"]]
        print("%-24s %-10s %-10s %-4s %-16s %-20s %8s %s" %
              (r["label"], lv, av, ok, r["outcome"], r["checksum"] or "-",
               r["run_ms"] if r["run_ms"] is not None else "-",
               "ok" if r["health_ok"] else ("FAIL" if r["health_ok"] is False else "-")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
