#!/usr/bin/env python3
"""Field-decode evidence for the RKNN3 per-task register groups.

Given the group tables recovered by `rk1828_groupdump.py`, this tool answers two
questions for every word of every group:

  1. is the word *constant* across all tasks ("fixed" -- part of the template)?
  2. does it track a task-geometry quantity ("candidate"), and if so, exactly?

Every hypothesis is stated as a predicate and reported with an exact match count
over the task population.  A hypothesis that does not match every task is NOT
promoted to a decode; it is reported with its counterexamples so the failure is
visible instead of being rounded to "probably right".

Static only: nothing is executed.

Usage:
  python3 rk1828_core_dpu_decode.py --model <model.rknn> --out results/<dir>
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import rk1828_command_scan as base  # noqa: E402
import rk1828_groupdump as gd  # noqa: E402

# A single-field perturbation that changes the output proves the field *influences
# this input on this path*.  It does NOT establish a semantics (channel count vs
# stride vs layout vs length all change the output too), and no numeric prediction
# was checked.  These entries are therefore recorded as functional sensitivity
# only; the field names stay candidates.
DEVICE_EVIDENCE = [
    {"field": "w5.lo", "observation": "e_ic31 (32 -> 31): ran to completion, checksum changed",
     "candidate_semantics": "input-channel count - 1",
     "not_shown": "that the field IS a channel count; stride/layout/length changes would "
                  "also change the output, and no predicted value was verified",
     "tier": "functional-sensitivity"},
    {"field": "w4.lo", "observation": "e_ow27 (27 -> 26): ran to completion, checksum changed",
     "candidate_semantics": "one of the two output spatial dims - 1 (which axis unknown)",
     "not_shown": "which axis, or that it is a spatial dim rather than another length",
     "tier": "functional-sensitivity"},
    {"field": "w3.lo", "observation": "c_value_seg42 (0xbf -> 0xbe): ran, checksum UNCHANGED",
     "candidate_semantics": "channel-count field (correlation only)",
     "not_shown": "any influence on the result at all -> no sensitivity evidence",
     "tier": "correlation"},
]

BLOCKS = ("CNA+0x20", "CORE+0x20", "DPU+0x10", "DPU+0x90", "DPU_RDMA+0x20")


def channels(geo: dict) -> int:
    """CANDIDATE channel count, not an established semantic.

    Working hypothesis under test: when `w3_lo_v` is 2 the operator is
    depth-separable and the CORE/DPU walk the input channels (`w5_lo_v`);
    otherwise they walk `w3_lo_v`.  Nothing in this model independently labels
    an operator as depthwise, so this rule is a *correlation* that happens to
    fit; it is not evidence about the hardware.
    """
    return geo["w5_lo_v"] if geo["w3_lo_v"] <= 2 else geo["w3_lo_v"]


def add(tasks: list[dict], block: str, lo: int, hi: int | None = None) -> None:
    for t in tasks:
        t[block] = None
        for b in t["blocks"]:
            if b["block"] != block:
                continue
            if b["words"] is None:
                continue
            start = (b["len_table"] if "len_table" in b else lo)
            t[block] = b["words"][lo:hi] if hi else b["words"][lo:]
            break


def build(model: str, start: int, end: int, entry: int) -> dict:
    blob = open(model, "rb").read()
    with tempfile.TemporaryDirectory() as td:
        text = base.disassemble_llvm(blob[start:end], start, td)
    insns, unknown = base.parse_llvm(text)
    res = gd.collect(blob, insns, entry)
    tasks = []
    for t in gd.split_tasks(res["groups"]):
        geo = {}
        for g in t:
            if g["block"] == "CNA" and g["words"]:
                geo = gd.decode(g["words"])
        if geo:
            tasks.append({"geometry": geo, "blocks": t})
    out = []
    for t in tasks:
        rec = {"geometry": t["geometry"]}
        # key by the full register-block address: DPU has two groups (0x10, 0x90)
        for blk in BLOCKS:
            rec[blk] = None
            for b in t["blocks"]:
                if b["dst"] == blk and b["words"] is not None:
                    rec[blk] = b["words"]
                    break
        out.append(rec)
    return {"tasks": out, "undecodable": unknown, "stores": len(res["groups"])}


def constancy(tasks: list[dict], block: str) -> dict:
    n = sum(1 for t in tasks if t[block])
    widths = collections.Counter(len(t[block]) for t in tasks if t[block])
    fixed, varying = {}, {}
    for w in range(max(widths) if widths else 0):
        vals = collections.Counter(t[block][w] for t in tasks
                                   if t[block] and w < len(t[block]))
        if len(vals) == 1:
            fixed[w] = "0x%08x" % next(iter(vals))
        else:
            varying[w] = {"distinct": len(vals),
                          "top": [["0x%08x" % k, v] for k, v in vals.most_common(4)]}
    return {"tasks": n, "widths": dict(widths), "fixed": fixed, "varying": varying}


def hypotheses(tasks: list[dict]) -> list[dict]:
    """Each entry: name, block, word, predicate(geo, words) -> bool, notes."""
    H = []

    def add_h(name, block, word, fn, note="", tier="correlation"):
        """tier is the evidence class, not a confidence score:

          correlation   -- exactly matches all 70 tasks of THIS one model
          partial       -- matches some tasks, counterexamples recorded
          refuted       -- 0 matches, kept as a recorded negative result
          device        -- backed by a real device patch experiment
        """
        H.append({"name": name, "block": block, "word": word,
                  "fn": fn, "note": note, "tier": tier})

    # ---- CORE+0x20 -------------------------------------------------------
    add_h("w2 == candidate channels-1", "CORE+0x20", 2,
          lambda g, w: w[2] == channels(g) - 1,
          "candidate rule: channels = w5_lo_v when w3_lo_v<=2 else w3_lo_v")
    add_h("w2 == w3_lo_v-1", "CORE+0x20", 2, lambda g, w: w[2] == g["w3_lo_v"] - 1,
          "refuted on the rows where w3_lo_v==2")
    add_h("w1.lo == w5_hi_v-1", "CORE+0x20", 1,
          lambda g, w: (w[1] & 0xFFFF) == g["w5_hi_v"] - 1)
    add_h("w1.lo == w4_lo_v-1", "CORE+0x20", 1,
          lambda g, w: (w[1] & 0xFFFF) == g["w4_lo_v"] - 1)
    add_h("w1.hi == w4_lo_v-1", "CORE+0x20", 1,
          lambda g, w: (w[1] >> 16) == g["w4_lo_v"] - 1)
    add_h("w1.hi == (w4_lo_v>>1)-1", "CORE+0x20", 1,
          lambda g, w: (w[1] >> 16) == (g["w4_lo_v"] >> 1) - 1)
    add_h("w0 == w3_lo_v<=2 marker", "CORE+0x20", 0,
          lambda g, w: (w[0] == 0x10014808) == (g["w3_lo_v"] <= 2),
          "0x10014808 iff w3_lo_v<=2, else 0x100a0801 (correlation only)")
    add_h("w3 == 0", "CORE+0x20", 3, lambda g, w: w[3] == 0)

    # ---- DPU+0x10 --------------------------------------------------------
    add_h("w4 == CORE.w1 (tile pair)", "DPU+0x10", 4,
          lambda g, w: g["_core"] is not None and w[4] == g["_core"][1],
          "same packed geometry pair as CORE+0x20 word 1")
    add_h("w6 == w4", "DPU+0x10", 6, lambda g, w: w[6] == w[4])
    add_h("w5 == (channels-1)*0x10001", "DPU+0x10", 5,
          lambda g, w: w[5] == ((channels(g) - 1) & 0xFFFF) * 0x10001,
          "same value in both halves")
    add_h("w5 == (w3_lo_v-1)*0x10001", "DPU+0x10", 5,
          lambda g, w: w[5] == ((g["w3_lo_v"] - 1) & 0xFFFF) * 0x10001,
          "refuted on the rows where w3_lo_v==2")
    add_h("bit18 == w3_lo_v<=2", "DPU+0x10", 0,
          lambda g, w: bool(w[0] & 0x40000) == (g["w3_lo_v"] <= 2),
          "w0 in {0x400000d0, 0x400400d0}; the label 'depthwise' is unverified")
    add_h("w1 high form iff w3_lo_v>2", "DPU+0x10", 1,
          lambda g, w: (w[1] == 0xF8000000) == (g["w3_lo_v"] > 2),
          "0x78008021/0x78008421 only appear on w3_lo_v<=2 rows")
    add_h("w10 == w5_hi_v^2", "DPU+0x10", 10,
          lambda g, w: w[10] == g["w5_hi_v"] * g["w5_hi_v"],
          "holds for w5_hi_v in {14,28,56,112}; breaks at 7 -> 52 and 1 -> 1")
    add_h("w10 == w4_hi_v*w4_lo_v", "DPU+0x10", 10,
          lambda g, w: w[10] == g["w4_hi_v"] * g["w4_lo_v"])
    add_h("w13 == -128", "DPU+0x10", 13, lambda g, w: w[13] == 0xFFFFFF80)
    add_h("w17 == 0x1f", "DPU+0x10", 17, lambda g, w: w[17] == 0x1F)
    add_h("w18 == 0x10", "DPU+0x10", 18, lambda g, w: w[18] == 0x10)
    add_h("w20 == 0x301f", "DPU+0x10", 20, lambda g, w: w[20] == 0x301F)
    add_h("w21 == 1", "DPU+0x10", 21, lambda g, w: w[21] == 1)
    add_h("w22 == 1", "DPU+0x10", 22, lambda g, w: w[22] == 1)
    add_h("w28 == 0x000f0500", "DPU+0x10", 28, lambda g, w: w[28] == 0x000F0500)
    add_h("w29 == 0xffffffff", "DPU+0x10", 29, lambda g, w: w[29] == 0xFFFFFFFF)
    for z in (3, 7, 8, 15, 19, 23, 31):
        add_h("w%d == 0" % z, "DPU+0x10", z, lambda g, w, z=z: w[z] == 0)
    return H


def evaluate(tasks: list[dict]) -> list[dict]:
    for t in tasks:
        t["geometry"]["_core"] = t["CORE+0x20"]
    out = []
    for h in hypotheses(tasks):
        ok = bad = 0
        counter = []
        for t in tasks:
            words = t[h["block"]]
            if not words or len(words) <= h["word"]:
                continue
            try:
                good = h["fn"](t["geometry"], words)
            except (KeyError, TypeError, IndexError):
                continue
            if good:
                ok += 1
            else:
                bad += 1
                if len(counter) < 5:
                    counter.append({"geometry": {k: v for k, v in t["geometry"].items()
                                                 if not k.startswith("_")},
                                    "word": "0x%08x" % words[h["word"]]})
        out.append({"name": h["name"], "block": h["block"], "word": h["word"],
                    "match": ok, "mismatch": bad, "tier": h["tier"],
                    # "exact-in-sample" deliberately does NOT say "decoded":
                    # 70/70 on one model is a correlation, not hardware semantics.
                    "status": "exact-in-sample" if bad == 0 and ok > 0 else
                              ("refuted" if ok == 0 else "partial"),
                    "counterexamples": counter, "note": h["note"]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--start", default="0xaee0")
    ap.add_argument("--end", default="0xfabc")
    ap.add_argument("--entry", default="0xaee0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = build(args.model, int(args.start, 0), int(args.end, 0),
                 int(args.entry, 0))
    tasks = data["tasks"]
    print("tasks with decoded CNA geometry: %d (%d vector stores)"
          % (len(tasks), data["stores"]))
    for blk in BLOCKS:
        c = constancy(tasks, blk)
        print("\n%s: %d tasks, word widths %s, constant words %d/%d"
              % (blk, c["tasks"], c["widths"], len(c["fixed"]),
                 max(c["widths"]) if c["widths"] else 0))
        for w, v in sorted(c["fixed"].items()):
            print("   w%-2d = %s (constant)" % (w, v))

    print("\nhypotheses:")
    res = evaluate(tasks)
    for h in res:
        print("  %-30s %-10s w%-2d  %2d ok / %2d bad  %-11s %s"
              % (h["name"], h["block"], h["word"], h["match"], h["mismatch"],
                 h["status"], h["note"]))
        for c in h["counterexamples"][:3]:
            print("        counterexample %s word=%s" % (c["geometry"], c["word"]))

    os.makedirs(args.out, exist_ok=True)
    payload = {"model": os.path.abspath(args.model),
               "tasks": len(tasks),
               "device_evidence": DEVICE_EVIDENCE,
               "status_legend": {
                   "exact-in-sample": "matches all 70 tasks of this one model; a correlation, not a decoded hardware semantic",
                   "partial": "matches some tasks; counterexamples listed",
                   "refuted": "matches none; kept as a recorded negative",
                   "tier=functional-sensitivity": "a device patch changed the output; proves influence only, not semantics",
                   "admission": "no field in this report reaches generation admission: that needs a per-field applicable domain plus a falsifiable NUMERIC prediction that was checked",
               },
               "constancy": {blk: constancy(tasks, blk) for blk in BLOCKS},
               "hypotheses": res}
    path = os.path.join(args.out, "decode.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)
    print("\nwrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
