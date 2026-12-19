#!/usr/bin/env python3
"""Judge one execution-flow design against the layer baseline (CLAIMS C-1531, C-1530).

A design is accepted only when all four checks pass:
  1. numeric   : element-wise equal to the reference output,
  2. repeatable: >= 2 loops with no checksum mismatch,
  3. completes : first-loop run time <= --ref-ms * --max-ratio  (43 ms means a poll timed out),
  4. no regression: the stock baseline container still passes (checked with --baseline).
It also reports the submission (kick) count of the candidate plan against the baseline plan.

Usage
  tools/rk1828_design_probe.py --plan /tmp/plan-variant.json --model base.rknn \
      --weight w.weight --input x.npy --reference ref.npy \
      --workdir /tmp/design-x [--baseline plan-final.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rk1828_accept_run as A


def kicks(plan_path):
    d = json.load(open(plan_path))
    return sum(1 for e in d["trace"] if e.get("kind") == "w" and e.get("addr") == 0xFFF00808)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, help="candidate plan json")
    ap.add_argument("--model", required=True, help="base container whose code region is replaced")
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--reference", required=True, help="reference output .npy")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--ref-ms", type=float, required=True, help="vendor per-loop time")
    ap.add_argument("--max-ratio", type=float, default=2.0)
    ap.add_argument("--baseline", help="baseline plan json, for the kick comparison")
    ap.add_argument("--emit-flags", default="--vector --code-sub 0xaa40 --scratch-sub 0x1ca40 "
                                           "--replace-code-region --diagnose --shared-diagnose "
                                           "--branch-too --preserve-output --no-verify")
    a = ap.parse_args()

    os.makedirs(a.workdir, exist_ok=True)
    model = os.path.join(a.workdir, "candidate.rknn")
    build = os.path.join(a.workdir, "build.json")
    flags = a.emit_flags.split()
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(HERE, "rk1828_emit_minconv.py"),
                        "--trace", a.plan, "--model", a.model, "--out", model, "--json", build] + flags,
                       capture_output=True, text=True)
    if r.returncode:
        print(json.dumps({"pass": False, "stage": "emit", "error": r.stdout[-800:] + r.stderr[-800:]}))
        return 1
    rec = A.accept(model, a.weight, a.input, a.workdir, a.loops, a.reference,
                   max_ratio=a.max_ratio, ref_ms=a.ref_ms)
    rec["kicks"] = kicks(a.plan)
    if a.baseline:
        rec["baseline_kicks"] = kicks(a.baseline)
        rec["kick_delta"] = rec["kicks"] - rec["baseline_kicks"]
    print(json.dumps(rec))
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
