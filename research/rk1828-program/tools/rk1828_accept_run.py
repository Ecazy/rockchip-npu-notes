#!/usr/bin/env python3
"""Strict acceptance run for an rknn3 container (CLAIMS C-1513).

Why this exists: earlier single-run comparisons silently read a *stale* rt_output0.npy, which
made broken variants look correct. This tool refuses to compare unless the output file is fresh.

Checks
  1. the run exits 0 and the harness reports no loop-to-loop checksum mismatch (>=2 loops),
  2. rt_output0.npy is newer than the run start (freshness),
  3. optional: element-wise equality against a reference .npy,
  4. the vendor health oracle passes before and after.

Usage
  tools/rk1828_accept_run.py --model m.rknn --weight w.weight --input x.npy \
      --workdir out/ --loops 5 [--reference ref.npy]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_onboard as ob

CHECKSUM = re.compile(r"baseline checksum: (0x[0-9a-f]+)")
RUN_MS = re.compile(r"run ([0-9.]+) ms")


def accept(model, weight, inputs, workdir, loops, reference=None, max_ratio=2.0, ref_ms=None):
    import numpy as np
    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    model = os.path.abspath(model)
    weight = os.path.abspath(weight)
    paths = []
    inputs = [os.path.abspath(p) for p in inputs]
    for i, p in enumerate(inputs):
        dst = os.path.join(workdir, "i%d.npy" % i)
        shutil.copyfile(p, dst)
        paths.append(dst)
    ins = "#".join(paths)
    fresh = os.path.join(workdir, "rt_output0.npy")
    if os.path.exists(fresh):
        os.remove(fresh)
    pre = ob.health_check(workdir, "pre")
    t0 = time.time()
    log = open(os.path.join(workdir, "device.log"), "wb")
    rc = subprocess.run(["rknn3_model_test", model, weight, "0x1", ins, "", "0", str(loops), "0",
                         "path", "none", "1"], stdout=log, stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL, timeout=600, cwd=workdir).returncode
    log.close()
    post = ob.health_check(workdir, "post")
    text = open(os.path.join(workdir, "device.log"), "rb").read().decode("utf-8", "replace")
    rec = {"rc": rc, "loops": loops, "health_pre": pre.get("ok"), "health_post": post.get("ok"),
           "checksum_mismatch": "mismatch" in text,
           "checksum": (CHECKSUM.search(text).group(1) if CHECKSUM.search(text) else None)}
    got = None
    if os.path.exists(fresh) and os.path.getmtime(fresh) >= t0:
        got = np.load(fresh)
        np.save(os.path.join(workdir, "out.npy"), got)
        os.remove(fresh)
    rec["fresh"] = got is not None
    if got is not None and reference:
        ref = np.load(reference)
        rec["identical"] = bool(np.array_equal(got, ref))
        rec["max_abs"] = float(np.abs(got.astype("float64") - ref.astype("float64")).max())
    times = [float(t) for t in RUN_MS.findall(text)]
    rec["run_ms"] = times[:3]
    if ref_ms and times:
        rec["ratio"] = round(times[0] / ref_ms, 2)
        rec["timing_ok"] = times[0] <= max_ratio * ref_ms
    else:
        rec["timing_ok"] = True
    rec["pass"] = bool(rc == 0 and not rec["checksum_mismatch"] and rec["fresh"]
                       and rec["health_pre"] and rec["health_post"] and rec["timing_ok"]
                       and rec.get("identical", True))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--loops", type=int, default=5)
    ap.add_argument("--reference")
    ap.add_argument("--ref-ms", type=float, help="reference per-loop run time; a run above 2x fails")
    a = ap.parse_args()
    rec = accept(a.model, a.weight, a.input, a.workdir, a.loops, a.reference, ref_ms=a.ref_ms)
    print(json.dumps(rec))
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
