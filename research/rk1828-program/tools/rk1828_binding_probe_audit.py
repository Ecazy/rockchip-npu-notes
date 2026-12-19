#!/usr/bin/env python3
"""Offline audit of an existing two-output binding-probe run.

The C-138 runner originally decoded only the first three u32 words of each output.
That was sufficient for task0, whose output pointer happened to land at the output
base, but it missed task1's marker when the runtime's output pointer landed at a
nonzero offset inside the saved tensor.  This tool scans the full saved array for the
unique ``(io0, io1, marker)`` triple and reports every hit with its byte offset.

It never touches a device and never treats a hit as completion evidence.  A marker
only proves that the command path reached the patched cave and wrote to the pointer it
read from exec_params.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _words(path: str) -> np.ndarray:
    """Return the tensor as u32 words formed from consecutive FP16 halfwords.

    ``rknn3_model_test`` saves FP16 tensors as a float32 npy.  Casting back to FP16
    and viewing the raw uint16 values preserves the exact halfword bit pattern; this
    is the same representation the original runner used.
    """
    x = np.load(path)
    h = x.astype(np.float16).view(np.uint16).ravel()
    if len(h) < 2:
        return np.zeros(0, dtype=np.uint32)
    return np.asarray(
        [int(h[i]) | (int(h[i + 1]) << 16) for i in range(0, len(h) - 1, 2)],
        dtype=np.uint32,
    )


def scan(words: np.ndarray, marker: int, *, require_nonzero_io: bool = True) -> list[dict]:
    """Find every ``(io0, io1, marker)`` triple in the full word array."""
    hits: list[dict] = []
    for i in range(max(0, len(words) - 2)):
        if int(words[i + 2]) != int(marker):
            continue
        io0, io1 = int(words[i]), int(words[i + 1])
        if require_nonzero_io and (io0 == 0 or io1 == 0):
            continue
        hits.append({
            "word_index": i,
            "byte_offset": i * 4,
            "halfword_offset": i * 2,
            "io0": f"0x{io0:08x}",
            "io1": f"0x{io1:08x}",
            "marker": int(marker),
            # A small context window makes it obvious whether this is the probe
            # triple or an accidental marker in model data.
            "context_words": [f"0x{int(w):08x}" for w in words[max(0, i - 2):i + 5]],
        })
    return hits


def audit(out0: str, out1: str, expected_markers: tuple[int, int] = (1, 2)) -> dict:
    w0 = _words(out0)
    w1 = _words(out1)
    h0 = scan(w0, expected_markers[0])
    h1 = scan(w1, expected_markers[1])
    return {
        "out0": str(Path(out0).resolve()),
        "out1": str(Path(out1).resolve()),
        "out0_shape": list(np.load(out0).shape),
        "out1_shape": list(np.load(out1).shape),
        "expected_markers": list(expected_markers),
        "out0_words": len(w0),
        "out1_words": len(w1),
        "out0_hits": h0,
        "out1_hits": h1,
        "out0_marker_found": bool(h0),
        "out1_marker_found": bool(h1),
        "verdict": "BOTH_MARKERS_FOUND" if h0 and h1 else "MARKER_MISSING",
        # Deliberately narrow: this verdict says nothing about completion or
        # isolated output ranges.
        "scope": "marker/path evidence only; not completion or output-isolation proof",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out0", required=True)
    ap.add_argument("--out1", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--marker0", type=int, default=1)
    ap.add_argument("--marker1", type=int, default=2)
    a = ap.parse_args()
    rec = audit(a.out0, a.out1, (a.marker0, a.marker1))
    Path(a.json).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return 0 if rec["verdict"] == "BOTH_MARKERS_FOUND" else 2


if __name__ == "__main__":
    raise SystemExit(main())
