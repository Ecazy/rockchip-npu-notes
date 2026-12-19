#!/usr/bin/env python3
"""Build a generated program into a container and set its I/O declaration in one command.

Two steps, each in the venv it needs:
  1. tools/rk1828_container_build.py  (repo venv) - our RV32 program, auto placement
  2. tools/rk1828_io_contract.py      (toolkit venv) - host-visible tensor declaration

Measured contract behaviour: CLAIMS C-1610..C-1616 and specs/run-design-model.md section 13.

Usage
  tools/rk1828_contract_build.py --model vendor.rknn --trace trace.json --out out.rknn \
      --declare-size y=0x8000 --declare-shape y=1,128,128 --declare-stride y=16384 \
      -- emitter flags...
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "rk1828_container_build.py")
CONTRACT = os.path.join(HERE, "rk1828_io_contract.py")
TOOLKIT_PY = os.environ.get("RKNN_TOOLKIT_PY", "/tmp/rknnvenv/bin/python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    ap.add_argument("--declare-size", action="append", default=[])
    ap.add_argument("--declare-shape", action="append", default=[])
    ap.add_argument("--declare-stride", action="append", default=[])
    ap.add_argument("--in-count", type=int)
    ap.add_argument("--out-count", type=int)
    a, extra = ap.parse_known_args()

    stage = a.out + ".program.rknn"
    cmd = [sys.executable, BUILD, "--model", a.model, "--trace", a.trace, "--out", stage]
    if a.json:
        cmd += ["--json", a.json]
    cmd += [x for x in extra if x != "--"]
    rc = subprocess.call(cmd)
    if rc:
        return rc

    declare = bool(a.declare_size or a.declare_shape or a.declare_stride
                   or a.in_count or a.out_count)
    if not declare:
        os.replace(stage, a.out)
        print("no declaration changes requested")
        return 0

    cmd = [TOOLKIT_PY, CONTRACT, "--model", stage, "--out", a.out]
    for v in a.declare_size:
        cmd += ["--plan-size", v]
    for v in a.declare_shape:
        cmd += ["--shape", v]
    for v in a.declare_stride:
        cmd += ["--stride", v]
    if a.in_count is not None:
        cmd += ["--in-count", str(a.in_count)]
    if a.out_count is not None:
        cmd += ["--out-count", str(a.out_count)]
    rc = subprocess.call(cmd)
    if rc == 0:
        os.remove(stage)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
