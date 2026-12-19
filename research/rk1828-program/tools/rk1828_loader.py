#!/usr/bin/env python3
"""Offline skeleton of a self-written loader: build exec_params, patch the command image.

Why this exists: to drop `librknn3` we must supply, ourselves, everything it writes into
the `exec_params` block before dispatch.  That block is all zeros in the file; the runtime
fills it.  This tool builds it from an explicit spec and patches it into the image, so the
contract can be exercised and diffed without the vendor runtime.

Field layout (measured 2026-12-11, CLAIMS pending merge; see specs/load-contract.md):

    +0x00 u32  magic 0x45584d44 ("DMXE")
    +0x04 u32  core index (program does 8*core, then reads internal_addr)
    +0x08 u32  const / weight base        <- must be supplied (zeroing breaks run 2)
    +0x0c u32  (may be zero)
    +0x10 u32  internal_addr[0]   } table read as 32-bit words at 8-byte stride,
    +0x18 u32  internal_addr[1]   } i.e. 0x10 + 8*core
    +0x50 u32  (may be zero)
    +0x80 u32  (may be zero)
    +0x84 u32  (may be zero)
    +0x88 u32  io_addr[0]
    +0x90 u32  io_addr[1]
    +0x98 u32  io_addr[2] (unused in the two-IO containers we have)

The 32-bit reads are confirmed by disassembly (lw a5, 16(t1) / lw a3, 136(a0)); the words
at +0x14, +0x8c, +0x94 hold the value 4 in the one container we dumped and are not read.

Out of scope (deliberately): PCIe allocation, mapping and DMA.  Those live below this tool;
here the image is patched on the host and can then be handed to any loader that owns memory.

Usage
  tools/rk1828_loader.py --image sub.bin --out patched.bin \
      --const 0xd4c00 --internal 0x7d1000 --io0 0xdd2000 --io1 0xe22000 --check
  tools/rk1828_loader.py --container model.rknn --out patched.rknn --from-device-dump dump.json
"""
import argparse
import json
import os
import struct
import sys

MAGIC = 0x45584D44
BLOCK = 0xC0
EXEC_PARAMS_FIELD = 0x18      # boot params: exec_params offset, relative to the NNRV header


def build_exec_params(const=0, internal=(), io=(), core=0, extras=None):
    """Return the 0xC0-byte exec_params block.

    internal / io are sequences of 32-bit device base addresses; entry k of internal lands
    at 0x10 + 8*k and entry k of io at 0x88 + 8*k, matching the program-side 32-bit reads.
    """
    blk = bytearray(BLOCK)
    def put32(off, val):
        struct.pack_into("<I", blk, off, val & 0xFFFFFFFF)
    put32(0x00, MAGIC)
    put32(0x04, core)
    put32(0x08, const)
    for k, val in enumerate(internal):
        put32(0x10 + 8 * k, val)
    for k, val in enumerate(io):
        put32(0x88 + 8 * k, val)
    for off, val in (extras or {}).items():
        put32(int(off, 0), int(val))
    return bytes(blk)


def read_exec_params(blk):
    """Decode a block into a dict (inverse of build_exec_params)."""
    def u32(off):
        return struct.unpack_from("<I", blk, off)[0]
    out = {"magic": u32(0x00), "core": u32(0x04), "const": u32(0x08),
           "internal": [], "io": [], "raw_0c": u32(0x0C), "raw_50": u32(0x50),
           "raw_80": u32(0x80), "raw_84": u32(0x84)}
    for k in range(2):
        out["internal"].append(u32(0x10 + 8 * k))
    for k in range(3):
        out["io"].append(u32(0x88 + 8 * k))
    return out


def exec_params_offset(image):
    """Offset of the exec_params block inside a command image (from the NNRV header)."""
    pos = image.find(b"NNRV")
    if pos < 0:
        raise SystemExit("NNRV magic not found; is this a command image?")
    off = struct.unpack_from("<I", image, pos + EXEC_PARAMS_FIELD)[0]
    if not 0 < off < len(image) - pos:
        raise SystemExit("implausible exec_params offset 0x%x" % off)
    return pos, off


def patch_image(image, blk):
    pos, off = exec_params_offset(image)
    out = bytearray(image)
    start = pos + off
    if start + len(blk) > len(out):
        raise SystemExit("exec_params block runs past the end of the image")
    out[start:start + len(blk)] = blk
    return bytes(out)


def image_from_container(path):
    raw = open(path, "rb").read()
    pos = raw.find(b"NNRV")
    if pos < 0:
        raise SystemExit("no NNRV in %s" % path)
    return pos, raw[pos:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="command sub-image (NNRV at the start)")
    ap.add_argument("--container", help="container with the image inside")
    ap.add_argument("--out", required=True)
    ap.add_argument("--const", default="0")
    ap.add_argument("--internal", default="", help="comma separated, 32-bit")
    ap.add_argument("--io", default="", help="comma separated, 32-bit")
    ap.add_argument("--core", default="0")
    ap.add_argument("--extras", default="", help="off=val,off=val (hex allowed)")
    ap.add_argument("--from-device-dump", help="json {offset: value} from the dump probe")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    nums = lambda s: [int(x, 0) for x in s.split(",") if x.strip()]
    extras = {}
    if a.extras:
        for kv in a.extras.split(","):
            k, v = kv.split("=")
            extras[int(k, 0)] = int(v, 0)
    if a.from_device_dump:
        for k, v in json.load(open(a.from_device_dump)).items():
            extras[int(k, 0)] = int(v, 0)

    blk = build_exec_params(const=int(a.const, 0), internal=nums(a.internal),
                            io=nums(a.io), core=int(a.core, 0), extras=extras)

    if a.container:
        pos, image = image_from_container(a.container)
        patched = patch_image(image, blk)
        out = bytearray(open(a.container, "rb").read())
        out[pos:pos + len(patched)] = patched
    elif a.image:
        image = open(a.image, "rb").read()
        out = patch_image(image, blk)
    else:
        raise SystemExit("need --image or --container")

    open(a.out, "wb").write(bytes(out))
    print("patched %s (%d bytes)" % (a.out, len(out)))
    if a.check:
        d = read_exec_params(blk)
        print("magic   0x%08x  %s" % (d["magic"], "ok" if d["magic"] == MAGIC else "BAD"))
        print("core    %d" % d["core"])
        print("const   0x%08x" % d["const"])
        print("internal %s" % ["0x%08x" % v for v in d["internal"]])
        print("io      %s" % ["0x%08x" % v for v in d["io"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
