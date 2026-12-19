#!/usr/bin/env python3
"""Run OUR OWN submitted model on the device with a mandatory vendor-baseline check after.

Why: hand-running `rknn3_model_test` bypassed the per-call health gate that
`rk1828_onboard.run_device` enforces, and two self-written runs went out back-to-back with a
single trailing check (`U-17(g)`, reviewer R29/R30).  This is the entry point that makes the
gate impossible to skip: the health check runs *inside* the call and a failure raises before
the caller can start another device run.

Usage:
  python3 rk1828_run_ours.py --rknn ours.rknn --weight w.weight --input in.npy \
      --out-dir results/<dir>/run1 [--tag a]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_onboard as ob          # noqa: E402


def sha(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--core-mask", default="0x1")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # ---- 0) validate everything BEFORE touching the device -------------------------------
    for label, path in (("rknn", a.rknn), ("weight", a.weight), ("input", a.input)):
        if not os.path.exists(path):
            raise SystemExit("%s file missing: %s -- refusing to start a device call"
                             % (label, path))
    pre_hashes = {"rknn_sha256": sha(a.rknn), "weight_sha256": sha(a.weight),
                  "input_sha256": sha(a.input)}
    out_npy = os.path.join(a.out_dir, "out-%s.npy" % a.tag)
    if os.path.exists(out_npy):
        os.remove(out_npy)          # never let a stale array be mistaken for this run

    pre = ob.health_check(a.out_dir, "before-%s" % a.tag)
    log = os.path.join(a.out_dir, "ours-%s.log" % a.tag)
    fresh = os.path.join(os.getcwd(), "rt_output0.npy")
    rec = {"tag": a.tag, "log": log, "health_before": pre, "core_mask": a.core_mask, **pre_hashes}
    rc = None
    try:
        if os.path.exists(fresh):
            os.remove(fresh)
        with open(log, "wb") as fh:
            rc = subprocess.call(["timeout", str(int(a.timeout)), "rknn3_model_test",
                                  a.rknn, a.weight, a.core_mask, a.input, "",
                                  "0", "1", "0", "path", "none", "1"],
                                 stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
        txt = open(log, "rb").read().decode("utf-8", "replace")
        cs = ob.ORACLE_RE.findall(txt)
        completed = "All 1 loops completed successfully" in txt
        # an output is only "fresh" if this run produced it
        got_fresh = os.path.exists(fresh) and os.path.getmtime(fresh) >= os.path.getmtime(log) - 1
        if got_fresh:
            shutil.copyfile(fresh, out_npy)
        rec.update({"exit_code": rc, "checksum": cs[0] if cs else None,
                    "completed": completed, "output_fresh": got_fresh,
                    "out_npy": out_npy if got_fresh else None})
    finally:
        # ---- 1) MANDATORY baseline AFTER the run, on every path (even on exceptions) -----
        # A failure here raises and therefore blocks any subsequent device call.
        rec["health_after"] = ob.health_check(a.out_dir, "after-%s" % a.tag)

    # ---- 2) one success definition ------------------------------------------------------
    ok = (rc == 0 and rec.get("completed") and rec.get("checksum")
          and rec.get("output_fresh"))
    rec["verdict"] = "PASS" if ok else "FAIL"
    json.dump(rec, open(os.path.join(a.out_dir, "ours-%s.json" % a.tag), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("tag", "exit_code", "checksum", "completed",
                                          "output_fresh", "verdict", "rknn_sha256")}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
