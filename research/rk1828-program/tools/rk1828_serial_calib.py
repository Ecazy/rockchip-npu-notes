#!/usr/bin/env python3
"""Run several inputs through `rk1828_run_ours` SERIALLY, stopping at the first failure.

Why this exists (reviewer R31/R33): `rk1828_run_ours.py` is a single-call entry, and its
`finally`-based health gate raises SystemExit only inside its own process.  The 2026-11-25
wedged incident happened because a shell loop kept going and issued another device call after
the first one had already failed its post-run health check.  Short-circuiting therefore has to
live in a driver that owns the sequence -- this one.

Contract:
  * inputs are processed in the given order, one device call at a time;
  * after each call the driver re-reads that run's record and requires
        verdict == PASS  and  health_before.ok  and  health_after.ok
    before it will start the next one;
  * any failure (non-PASS, missing record, or a health check that raised) stops the sequence
    and returns non-zero -- the remaining inputs are NOT executed.

Usage:
  python3 rk1828_serial_calib.py --rknn ours.rknn --weight w.weight \
      --out-root results/<dir> --tag-prefix a --inputs in1.npy in2.npy
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(rknn: str, weight: str, inp: str, out_dir: str, tag: str,
            runner: str = None, core_mask: str = "0x1", runner_args=None) -> tuple:
    """Invoke the single-call entry; return (returncode, record, record_is_fresh).

    Two ways a naive driver gets this wrong (reviewer R34 P2):
      * ignoring the child's exit code -- a crashed child with an old PASS record on disk
        would look healthy;
      * accepting a record that this invocation did not write -- reused directories keep the
        previous attempt's file.
    So the old record is removed first, and a record only counts if it exists afterwards
    with an mtime at or after the moment we started the child.
    """
    runner = runner or os.path.join(HERE, "rk1828_run_ours.py")
    os.makedirs(out_dir, exist_ok=True)
    rec_path = os.path.join(out_dir, "ours-%s.json" % tag)
    if os.path.exists(rec_path):
        os.replace(rec_path, rec_path + ".prev")     # keep it as history, never as this run
    started = time.time() - 1.0
    cmd = [sys.executable, runner, "--rknn", rknn, "--weight", weight,
           "--input", inp, "--out-dir", out_dir, "--tag", tag,
           "--core-mask", core_mask]
    if runner_args:
        cmd.extend([str(x) for x in runner_args])
    rc = subprocess.run(cmd, check=False).returncode
    fresh = os.path.exists(rec_path) and os.path.getmtime(rec_path) >= started
    rec = {}
    if fresh:
        try:
            rec = json.load(open(rec_path))
        except Exception:
            rec = {}
    return rc, rec, fresh


def is_ok(rec: dict) -> bool:
    """The single acceptance predicate for "may we start another device call?"."""
    if not rec:
        return False
    if rec.get("verdict") != "PASS":
        return False
    for k in ("health_before", "health_after"):
        h = rec.get(k)
        if not isinstance(h, dict) or not h.get("ok"):
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rknn", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag-prefix", default="run")
    ap.add_argument("--core-mask", default="0x1")
    a = ap.parse_args()
    done = []
    for i, inp in enumerate(a.inputs):
        tag = "%s%d" % (a.tag_prefix, i)
        rc, rec, fresh = run_one(a.rknn, a.weight, inp,
                                 os.path.join(a.out_root, tag), tag,
                                 core_mask=a.core_mask)
        ok = (rc == 0) and fresh and is_ok(rec)
        done.append({"tag": tag, "input": inp, "core_mask": a.core_mask, "ok": ok, "child_exit_code": rc,
                     "record_fresh": fresh, "checksum": rec.get("checksum")})
        if not ok:
            json.dump({"stopped_at": tag, "runs": done},
                      open(os.path.join(a.out_root, "serial-summary.json"), "w"), indent=1)
            print("STOP after %s: verdict/health gate not satisfied; %d input(s) not run"
                  % (tag, len(a.inputs) - i - 1))
            return 3
    json.dump({"stopped_at": None, "runs": done},
              open(os.path.join(a.out_root, "serial-summary.json"), "w"), indent=1)
    print("all %d input(s) passed the gate" % len(done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
