#!/usr/bin/env python3
"""Decode the 28-word diagnostic scratch block from an output .npy.

The diagnostic program stores 32-bit words into the FP16 output buffer.  The host
converts each FP16 half to float32 in the saved .npy; casting back to float16 and
pairing the recovered 16-bit values reconstructs the original words.
"""
from __future__ import annotations
import argparse
import json
import sys

import numpy as np

NAMES = ["stage", "reason", "polls", "iters", "raw_first", "raw_gate",
         "io0", "io1", "const", "internal", "ep78", "ep80", "dev04",
         "csr_last", "mark", "zero", "poll_raw0", "poll_raw1", "poll_raw2",
         "poll_raw3", "poll_raw4", "poll_raw5", "poll_it0", "poll_it1",
         "poll_it2", "poll_it3", "poll_it4", "poll_it5"]


def decode(path: str) -> dict:
    a = np.load(path)
    # The host exposes output as float32 (FP16 values widened).  Recover the exact
    # 16-bit FP16 representation before pairing little-endian halves.
    flat = np.asarray(a).reshape(-1)
    if flat.dtype == np.float16:
        h = flat.view(np.uint16)
    elif flat.dtype == np.float32:
        h = flat.astype(np.float16).view(np.uint16)
    else:
        h = flat.astype(np.float16).view(np.uint16)
    if len(h) < 2 * len(NAMES):
        raise SystemExit("output has only %d FP16 slots; need %d" % (len(h), 2 * len(NAMES)))
    h = h[:2 * len(NAMES)]
    words = (h[0::2].astype(np.uint32) | (h[1::2].astype(np.uint32) << 16))
    return {
        "path": path,
        "shape": list(np.asarray(a).shape),
        "dtype": str(np.asarray(a).dtype),
        "words": {name: int(words[i]) for i, name in enumerate(NAMES)},
        "words_hex": {name: "0x%08x" % words[i] for i, name in enumerate(NAMES)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npy")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = decode(a.npy)
    text = json.dumps(out, indent=1)
    print(text)
    if a.json:
        open(a.json, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
