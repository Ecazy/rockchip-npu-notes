#!/usr/bin/env python3
"""Run a two-Task binding probe and decode its evidence anywhere in each output.

C-138 showed why a fixed "first three words" decoder is unsafe: task0's pointer
landed at the output base, but task1's marker was at byte offset 4096.  The runner
therefore scans the complete saved tensor for the probe marker (and, for newer probes,
for the unique tag word) instead of assuming offset zero.

A marker hit proves only that the command path reached the patched cave and wrote to
the pointer read from exec_params.  It is not completion or output-isolation proof.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_serial_calib as sc


def sha(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def words_of(path: str | Path):
    import numpy as np
    x = np.load(path)
    h = x.astype(np.float16).view(np.uint16).ravel()
    if len(h) < 2:
        return np.zeros(0, dtype=np.uint32), x
    w = np.asarray([int(h[i]) | (int(h[i + 1]) << 16)
                    for i in range(0, len(h) - 1, 2)], dtype=np.uint32)
    return w, x


def decode(path: str | Path, marker: int, tag: int | None = None,
           record_words: int = 7, end_tag: int | None = None) -> dict:
    """Decode one FP16 tensor and locate the probe record.

    New probes write seven words at the destination:
        io0, io1, marker, local_core_id, ep_task_id, core_mask, tag
    Old probes (C-138) wrote only the first three.  For old probes, fall back to the
    exact (io0, io1, marker) triple, requiring both pointer words to be nonzero.
    """
    import numpy as np
    w, raw = words_of(path)
    hits: list[dict] = []

    if tag is not None:
        # Strict protocol: a requested tag must be present.  Never fall back to a
        # marker-only record, because that is exactly how a missing/wrong tag could
        # be reported as PASS in the C-138 follow-up.
        for i in range(max(0, len(w) - int(record_words) + 1)):
            if int(w[i + 6]) != int(tag):
                continue
            start = i
            vals = [int(v) for v in w[start:start + int(record_words)]]
            if vals[2] != int(marker):
                continue
            if end_tag is not None and vals[-1] != int(end_tag):
                continue
            rec = {
                "kind": "tag",
                "word_index": start,
                "byte_offset": start * 4,
                "halfword_offset": start * 2,
                "io0": f"0x{vals[0]:08x}",
                "io1": f"0x{vals[1]:08x}",
                "marker": vals[2],
                "local_core_id": vals[3],
                "ep_task_id": vals[4],
                "core_mask": vals[5],
                "tag": f"0x{vals[6]:08x}",
                "record_words": len(vals),
                "context_words": [f"0x{int(v):08x}" for v in w[max(0, start - 2):start + len(vals) + 2]],
            }
            if len(vals) >= 11:
                rec.update({
                    "const_addr_low": f"0x{vals[7]:08x}",
                    "internal_addr0_low": f"0x{vals[8]:08x}",
                    "internal_addr1_low": f"0x{vals[9]:08x}",
                    "end_tag": f"0x{vals[10]:08x}",
                })
            hits.append(rec)
    else:
        # Historical marker-only scan, used only for the already-captured C-138
        # output.  The main caller passes tags for all new probes.
        for i in range(max(0, len(w) - 2)):
            if int(w[i + 2]) != int(marker):
                continue
            io0, io1 = int(w[i]), int(w[i + 1])
            if io0 == 0 or io1 == 0:
                continue
            hits.append({
                "kind": "marker_only",
                "word_index": i,
                "byte_offset": i * 4,
                "halfword_offset": i * 2,
                "io0": f"0x{io0:08x}",
                "io1": f"0x{io1:08x}",
                "marker": int(marker),
                "context_words": [f"0x{int(v):08x}" for v in w[max(0, i - 2):i + 5]],
            })

    h = raw.astype(np.float16).view(np.uint16).ravel()
    nonfinite = [int(i) for i, v in enumerate(h[:64])
                 if (int(v) & 0x7C00) == 0x7C00]
    rec = hits[0] if hits else None
    record_nonfinite = []
    if rec is not None:
        # Every word in the actual hit window is a defined probe halfword pair.
        # Check the whole window, not just the start of the saved tensor.
        nwords = int(rec.get("record_words", 7)) if rec.get("kind") == "tag" else 3
        start = int(rec["halfword_offset"])
        record_nonfinite = [
            int(i) for i in range(start, min(len(h), start + 2 * nwords))
            if (int(h[i]) & 0x7C00) == 0x7C00
        ]
        rec["nonfinite_halfwords"] = record_nonfinite
    return {
        "shape": list(raw.shape),
        "raw_halfwords_first": [f"0x{int(v):04x}" for v in h[:12]],
        "nonfinite_first64": nonfinite,
        "record_nonfinite_halfwords": record_nonfinite,
        "record_finite": not record_nonfinite,
        "record_words": int(record_words) if tag is not None else 3,
        "end_tag": None if end_tag is None else f"0x{int(end_tag):08x}",
        "marker": int(marker),
        "tag": None if tag is None else f"0x{int(tag):08x}",
        "hits": hits,
        "record": rec,
    }


def acceptance(rc, rec_fresh, rec, fresh0, fresh1, d0, d1,
               marker0, marker1, tag0, tag1, expected_shape,
               end_tag0=None, end_tag1=None):
    """Pure acceptance predicate, shared with the negative-path tests."""
    p0 = d0.get("record")
    p1 = d1.get("record")
    shape0_ok = expected_shape is None or tuple(d0.get("shape") or ()) == expected_shape
    shape1_ok = expected_shape is None or tuple(d1.get("shape") or ()) == expected_shape
    tag0_ok = tag0 is None or bool(
        p0 and p0.get("kind") == "tag" and p0.get("tag") == f"0x{int(tag0):08x}"
    )
    tag1_ok = tag1 is None or bool(
        p1 and p1.get("kind") == "tag" and p1.get("tag") == f"0x{int(tag1):08x}"
    )
    finite_ok = bool(d0.get("record_finite") and d1.get("record_finite"))
    end0_ok = end_tag0 is None or bool(p0 and p0.get("end_tag") == f"0x{int(end_tag0):08x}")
    end1_ok = end_tag1 is None or bool(p1 and p1.get("end_tag") == f"0x{int(end_tag1):08x}")
    ok = bool(
        rc == 0 and rec_fresh and rec.get("verdict") == "PASS"
        and rec.get("health_before", {}).get("ok")
        and rec.get("health_after", {}).get("ok")
        and fresh0 and fresh1 and p0 and p1
        and shape0_ok and shape1_ok and finite_ok and tag0_ok and tag1_ok
        and end0_ok and end1_ok
        and p0.get("marker") == marker0 and p1.get("marker") == marker1
    )
    return ok, {
        "shape0_ok": shape0_ok, "shape1_ok": shape1_ok,
        "tag0_ok": tag0_ok, "tag1_ok": tag1_ok,
        "end_tag0_ok": end0_ok, "end_tag1_ok": end1_ok,
        "record_finite": finite_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", default="p0")
    ap.add_argument("--core-mask", default="0x3")
    ap.add_argument("--marker0", type=int, default=1)
    ap.add_argument("--marker1", type=int, default=2)
    ap.add_argument("--probe-tag0", type=lambda x: int(x, 0), default=None,
                    help="new-probe unique tag for task0 (omit for old C-138 outputs)")
    ap.add_argument("--probe-tag1", type=lambda x: int(x, 0), default=None,
                    help="new-probe unique tag for task1")
    ap.add_argument("--expected-shape", default="1,16,16,16",
                    help="comma-separated exact expected tensor shape (empty disables)")
    ap.add_argument("--record-words", type=int, default=7,
                    help="strict tag record length; 7 for r6, 11 for internal-address probe")
    ap.add_argument("--end-tag0", type=lambda x: int(x, 0), default=None)
    ap.add_argument("--end-tag1", type=lambda x: int(x, 0), default=None)
    a = ap.parse_args()

    root = Path(a.out_root).resolve()
    wd = (root / a.tag).resolve()
    outd = (root / (a.tag + "-out")).resolve()
    rknn = Path(a.rknn).resolve()
    weight = Path(a.weight).resolve()
    inp = Path(a.input).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    outd.mkdir(parents=True, exist_ok=True)
    for p in [outd / ("out-%s.npy" % a.tag), outd / ("out-%s-1.npy" % a.tag),
              wd / "rt_output1.npy"]:
        if p.exists():
            p.unlink()

    start = time.time()
    old = os.getcwd()
    os.chdir(wd)
    try:
        rc, rec, rec_fresh = sc.run_one(str(rknn), str(weight), str(inp), str(outd),
                                        a.tag, core_mask=a.core_mask)
    finally:
        os.chdir(old)
    recp = outd / ("ours-%s.json" % a.tag)
    rec = rec if rec_fresh else {}
    rec_fresh = bool(rec)
    out0 = outd / ("out-%s.npy" % a.tag)
    out1 = wd / "rt_output1.npy"
    out1c = outd / ("out-%s-1.npy" % a.tag)
    fresh0 = out0.exists() and out0.stat().st_mtime >= start
    fresh1 = out1.exists() and out1.stat().st_mtime >= start
    if fresh1:
        shutil.copyfile(out1, out1c)

    d0 = decode(out0, a.marker0, a.probe_tag0, a.record_words, a.end_tag0) if fresh0 else {"record": None, "hits": []}
    d1 = decode(out1c, a.marker1, a.probe_tag1, a.record_words, a.end_tag1) if fresh1 else {"record": None, "hits": []}
    p0 = d0.get("record")
    p1 = d1.get("record")
    expected_shape = tuple(int(x) for x in a.expected_shape.split(",") if x.strip()) if a.expected_shape.strip() else None
    ok, checks = acceptance(rc, rec_fresh, rec, fresh0, fresh1, d0, d1,
                            a.marker0, a.marker1, a.probe_tag0, a.probe_tag1,
                            expected_shape, a.end_tag0, a.end_tag1)
    out = {
        "tag": a.tag,
        "rc": rc,
        "record": str(recp),
        "health_before": rec.get("health_before"),
        "health_after": rec.get("health_after"),
        "output0_fresh": fresh0,
        "output1_fresh": fresh1,
        "expected_shape": list(expected_shape) if expected_shape is not None else None,
        **checks,
        "output0": d0,
        "output1": d1,
        "probe0": p0,
        "probe1": p1,
        "verdict": "PASS" if ok else "FAIL",
        "scope": "path/marker evidence only; not completion or output-isolation proof",
    }
    (root / (a.tag + "-binding.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
