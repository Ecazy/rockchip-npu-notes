#!/usr/bin/env python3
"""Offline gate for an address patch: encode it, verify it, and compare the full mapping.

An address patch is three claims that can each be wrong independently:

  1. the instruction really is what the patch spec says (a hand-written `lui` word with
     the wrong `rd` silently retargets a *different* register -- this actually happened:
     `0x37020000` is `lui tp, 0`, not `lui t0, 0`, and the address under test became
     unknown instead of 0x800);
  2. the pointer it feeds resolves to the *declared* new address;
  3. nothing else moved.

This tool checks all three: it applies the patch to a copy, re-runs the symbolic
analysis (`rk1828_access_map`), and fails unless
  * every patch site decodes to the expected mnemonic + destination register,
  * the declared (store pc, old value, new value) list matches the measured diff exactly,
  * and no access that was resolved before became unresolved.

Usage:
  python3 rk1828_patch_check.py --model M --patch '{"offset":..,"expect":"..","new":"..",
      "mnemonic":"lui","rd":"t0"}' --expect '[{"pc":48356,"name":"DPU+0x30",
      "old":"*0x2cfe0+0xb9800","new":"*0x2cfe0+0x510800"}]'
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_patch as patch  # noqa: E402

R_REGS = {**{"x%d" % i: "x%d" % i for i in range(32)},
          **{n: "x%d" % i for i, n in enumerate(
              ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
               "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3",
               "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4",
               "t5", "t6"])}}


def decode(word: bytes) -> dict:
    w = int.from_bytes(word, "little")
    opcode = w & 0x7F
    rd = (w >> 7) & 0x1F
    names = {0x37: "lui", 0x13: "addi", 0x6F: "jal", 0x67: "jalr", 0x23: "sw",
             0x03: "lw", 0x63: "branch"}
    return {"opcode": opcode, "mnemonic": names.get(opcode, "0x%02x" % opcode),
            "rd": rd, "rd_name": "x%d" % rd}


def mapping(model: str, out_json: str) -> dict:
    subprocess.run([sys.executable,
                    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "rk1828_access_map.py"),
                    "--model", model, "--start", "0xabe0", "--end", "0xfabc",
                    "--entry", "0xabe0,0xaee0", "--out", out_json],
                   capture_output=True, check=True)
    d = json.load(open(out_json))
    return {(a["pc"], a["name"]): a["value"] for a in d["accesses"] if a["value"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--patch", action="append", required=True)
    ap.add_argument("--expect", required=True,
                    help='JSON list of {pc,name,old,new} that must be the whole diff')
    args = ap.parse_args()
    patches = [json.loads(p) for p in args.patch]
    expect = {(e["pc"], e["name"]): (e["old"], e["new"]) for e in json.loads(args.expect)}
    vendor_bytes = open(args.model, "rb").read()

    ok = True
    for p in patches:
        off = int(p["offset"])
        got = vendor_bytes[off:off + 4]
        if got.hex() != p["expect"]:
            print("FAIL 0x%x: expected old bytes %s, found %s" % (off, p["expect"], got.hex()))
            ok = False
            continue
        d = decode(bytes.fromhex(p["new"]))
        want_rd = R_REGS.get(p.get("rd", ""), None)
        if p.get("mnemonic") and d["mnemonic"] != p["mnemonic"]:
            print("FAIL 0x%x: new bytes are %s, spec says %s" % (off, d["mnemonic"], p["mnemonic"]))
            ok = False
        if want_rd is not None and d["rd_name"] != want_rd:
            print("FAIL 0x%x: new bytes write %s, spec says %s" % (off, d["rd_name"], want_rd))
            ok = False
    if not ok:
        return 2

    with tempfile.TemporaryDirectory() as td:
        patched = os.path.join(td, "patched.rknn")
        patch.apply(args.model, patches, patched)
        before = mapping(args.model, os.path.join(td, "a.json"))
        after = mapping(patched, os.path.join(td, "b.json"))

    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    if changed != set(expect):
        print("FAIL changed set != expected:")
        for k in sorted(changed - set(expect)):
            print("   unexpected change 0x%x %s: %s -> %s" %
                  (k[0], k[1], before.get(k), after.get(k)))
        for k in sorted(set(expect) - changed):
            print("   expected change missing 0x%x %s" % k)
        return 3
    for k, (old, new) in expect.items():
        if before.get(k) != old or after.get(k) != new:
            print("FAIL 0x%x %s: %s -> %s, spec says %s -> %s" %
                  (k[0], k[1], before.get(k), after.get(k), old, new))
            return 4
    # no access may go from resolved to unresolved
    lost = [k for k in before if before.get(k) and not after.get(k)]
    if lost:
        print("FAIL %d access(es) became unresolved" % len(lost))
        for k in sorted(lost)[:5]:
            print("   0x%x %s" % k)
        return 5
    print("PASS: %d patch site(s) verified, diff == declared mapping (%d entr%s)" %
          (len(patches), len(expect), "y" if len(expect) == 1 else "ies"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
