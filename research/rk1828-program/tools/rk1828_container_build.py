#!/usr/bin/env python3
"""Build a generated program into a vendor container without hand-tuned offsets.

The container template measured on four models (CLAIMS C-1602/C-1604/C-1608) is:

    entry -> prologue (DDMA setup, handshake, sp) -> jal -> 0x7f0-byte body prologue -> code

so the generated code must land at jal_target + 0x7f0 and the header entry must stay the
vendor's. This tool finds both automatically and then runs the emitter, so a new container
needs no manual patching.

Usage
  tools/rk1828_container_build.py --model vendor.rknn --trace trace.json --out out.rknn
"""
import argparse
import os
import struct
import json
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUB_BASE = None   # set from the trace header; the header block layout varies
BODY_PROLOGUE = 0x7F0        # bytes between the jal target and the first generated instruction
EMIT = os.path.join(HERE, "rk1828_emit_minconv.py")


def _jumps(blob):
    for off in range(0, len(blob) - 4, 4):
        w = struct.unpack_from("<I", blob, off)[0]
        if (w & 0x7F) != 0x6F:
            continue
        if ((w >> 7) & 0x1F) != 1:   # only jal ra,... calls boot into the body
            continue
        imm = ((((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12)
               | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1))
        if imm & (1 << 20):
            imm -= (1 << 21)
        yield off, off + imm


def placement(blob):
    """Return (code_file, code_sub, jal_site, jal_target, entry, sub)."""
    magic = blob.find(b"NNRV")
    if magic < 0:
        raise SystemExit("no NNRV header")
    entry = struct.unpack_from("<I", blob, magic + 0x08)[0]
    sub = SUB_BASE if SUB_BASE is not None else struct.unpack_from("<I", blob, magic - 0x10)[0]
    entry_file = entry + sub
    target = None
    site = None
    for off, dst in _jumps(blob[entry_file:entry_file + 0x400]):
        if dst > 0:
            site = entry_file + off
            target = entry_file + dst
            break
    if target is None:
        raise SystemExit("no boot-stub jal found near the entry %#x" % entry_file)
    code_file = target + BODY_PROLOGUE
    return code_file, code_file - sub, site, target, entry, sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--scratch-sub", help="defaults to the code start plus 0x12000")
    ap.add_argument("--payload-sub", help="defaults to the code start plus 0x1000")
    ap.add_argument("--dry-run", action="store_true")
    a, extra = ap.parse_known_args()

    global SUB_BASE
    try:
        SUB_BASE = int(str(json.load(open(a.trace))["header"]["sub_base"]), 0)
    except (KeyError, ValueError, TypeError):
        SUB_BASE = None
    blob = open(a.model, "rb").read()
    code_file, code_sub, site, target, entry, sub = placement(blob)
    payload = a.payload_sub   # None lets the emitter place it after the code
    scratch = a.scratch_sub or hex(code_sub + 0x12000)
    print("container: entry=%#x sub_base=%#x jal@%#x -> %#x  code_file=%#x code_sub=%#x"
          % (entry, sub, site, target, code_file, code_sub))
    cmd = [sys.executable, EMIT, "--trace", a.trace, "--model", a.model, "--out", a.out,
           "--vector", "--code-sub", hex(code_sub), "--keep-entry",
           "--scratch-sub", scratch,
           "--replace-code-region", "--no-verify"]
    if payload:
        cmd += ["--payload-sub", payload]
    if a.json:
        cmd += ["--json", a.json]
    cmd += [x for x in extra if x != "--"]
    if a.dry_run:
        print("would run:", " ".join(cmd[:8]), "...")
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
