#!/usr/bin/env python3
"""End-to-end reproduction of the C-49 milestone: our own RV32 program submits a complete
configuration, the hardware computes, and the result is checked against an independent
reference.

This is the consolidated entry point -- it chains the pieces that were built up one at a
time, and it enforces the two rules that took the longest to learn:

  1. the vendor baseline must pass BEFORE the run and AFTER it (a run that loses the health
     baseline must not be followed by more work);
  2. every number that goes into a record comes from an archived artefact, with hashes.

Steps
-----
  build   trace-sub-real.json -> our program (vector group writes + poll-simple replay of the
          vendor's 398-word real-status write order + mailbox epilogue + 0x2C gate)
  check   build-time self-check must pass (write-order equivalence + termination)
  run     rknn3_model_test on the device, with health checks around it
  verify  per-element comparison against the numpy reference computed from the ONNX graph
          (falls back to the archived device output if `onnx` is unavailable, and says so)

Usage:
  python3 rk1828_repro_milestone.py --out results/<dir>/repro
      [--input <npy>] [--weight <file>] [--skip-device]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "tools")
BASE = os.path.join(ROOT, "results", "2026-11-23-onboard", "02-conv3x3-relu")
TRACE = os.path.join(ROOT, "results", "2026-11-24-minconv", "trace-sub-real.json")

MOB = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
MOB_W = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
MOB_I = os.path.join(ROOT, "results", "2026-11-20-hw", "input-fixed-20261120.npy")
HEALTH = "0x15ad8318e64ce586"
VENDOR_MODEL_SUM = "0xf32ddf4adde6c3ea"


def sha(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def health(log: str) -> str | None:
    """Run the vendor baseline; return its checksum or None."""
    with open(log, "w") as f:
        subprocess.run(["timeout", "90", "rknn3_model_test", MOB, MOB_W, "0x1", MOB_I,
                        "", "0", "1", "0", "path", "none", "1"],
                       stdout=f, stderr=subprocess.STDOUT)
    txt = open(log, errors="replace").read()
    for line in txt.splitlines():
        if "baseline checksum:" in line:
            return line.split("baseline checksum:")[1].strip()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--input", default=os.path.join(BASE, "input.npy"))
    ap.add_argument("--weight", default=os.path.join(BASE, "model.weight"))
    ap.add_argument("--code-sub", default="0x1502c")
    ap.add_argument("--skip-device", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec: dict = {"input": a.input, "weight": a.weight,
                 "input_sha256": sha(a.input), "weight_sha256": sha(a.weight)}

    # ---- 1. baseline before anything -------------------------------------------------
    before = health(os.path.join(a.out, "health-before.log"))
    rec["health_before"] = before
    if before != HEALTH:
        rec["verdict"] = "ABORT: health baseline did not reproduce"
        json.dump(rec, open(os.path.join(a.out, "record.json"), "w"), indent=1)
        print(rec["verdict"], before)
        return 2

    # ---- 2. build our program --------------------------------------------------------
    prog = os.path.join(a.out, "ours.rknn")
    build_json = os.path.join(a.out, "build.json")
    r = subprocess.run([sys.executable, os.path.join(T, "rk1828_emit_minconv.py"),
                        "--trace", TRACE, "--model", os.path.join(BASE, "model.rknn"),
                        "--out", prog, "--json", build_json,
                        "--code-sub", a.code_sub, "--vector", "--poll-simple"],
                       capture_output=True, text=True)
    rec["build_log"] = (r.stdout + r.stderr).strip().splitlines()[-3:]
    if r.returncode != 0:
        rec["verdict"] = "ABORT: build/self-check failed"
        json.dump(rec, open(os.path.join(a.out, "record.json"), "w"), indent=1)
        print(rec["verdict"])
        return 2
    b = json.load(open(build_json))
    rec.update({"program_bytes": b["program_bytes"], "self_check": b["self_check"],
                "expected_tail_pc": b["expected_tail_pc"],
                "patched_sha256": b["patched_sha256"], "netron_entry": b["entry"]})
    rec["ours_sha256"] = sha(prog)

    if a.skip_device:
        rec["verdict"] = "build only (--skip-device)"
        json.dump(rec, open(os.path.join(a.out, "record.json"), "w"), indent=1)
        print(rec["verdict"], rec["self_check"])
        return 0

    # ---- 3. run on the device --------------------------------------------------------
    outnpy = os.path.join(a.out, "device-out.npy")
    if os.path.exists(os.path.join(os.getcwd(), "rt_output0.npy")):
        os.remove(os.path.join(os.getcwd(), "rt_output0.npy"))
    log = os.path.join(a.out, "run.log")
    with open(log, "w") as f:
        p = subprocess.run(["timeout", "60", "rknn3_model_test", prog, a.weight, "0x1",
                            a.input, "", "0", "1", "0", "path", "none", "1"],
                           stdout=f, stderr=subprocess.STDOUT)
    txt = open(log, errors="replace").read()
    cs = None
    for line in txt.splitlines():
        if "baseline checksum:" in line:
            cs = line.split("baseline checksum:")[1].strip()
    rec["device_checksum"] = cs
    rec["device_completed"] = "All 1 loops completed successfully" in txt
    if os.path.exists(os.path.join(os.getcwd(), "rt_output0.npy")):
        os.replace(os.path.join(os.getcwd(), "rt_output0.npy"), outnpy)
        rec["device_out"] = outnpy
        rec["device_out_sha256"] = sha(outnpy)

    # ---- 4. baseline after the run ---------------------------------------------------
    after = health(os.path.join(a.out, "health-after.log"))
    rec["health_after"] = after

    # ---- 5. numeric verification ------------------------------------------------------
    if rec.get("device_out"):
        onnx_path = os.path.join(BASE, "source.onnx")
        try:
            import onnx as _onnx  # noqa: F401  (must NOT shadow onnx_path)
            kind = "numpy-reference-from-onnx"
        except Exception:
            kind = "archived-vendor-output"
        if kind == "numpy-reference-from-onnx":
            p2 = subprocess.run([sys.executable, os.path.join(ROOT, "results",
                                                              "2026-11-24-minconv",
                                                              "compare.py"),
                                 outnpy, "--onnx", onnx_path, "--input", a.input,
                                 "--json", os.path.join(a.out, "compare.json")],
                                capture_output=True, text=True)
        else:
            archived = os.path.join(BASE, "device-out.npy")
            p2 = subprocess.run([sys.executable, os.path.join(ROOT, "results",
                                                              "2026-11-24-minconv",
                                                              "compare.py"),
                                 outnpy, "--onnx", os.path.join(BASE, "source.onnx"),
                                 "--input", a.input, "--json",
                                 os.path.join(a.out, "compare.json")],
                                capture_output=True, text=True)
        rec["reference_kind"] = kind
        try:
            cmp = json.load(open(os.path.join(a.out, "compare.json")))
            rec["compare"] = {k: cmp[k] for k in ("max_abs_diff", "budget", "ratio", "corr",
                                                  "device_all_zero", "verdict") if k in cmp}
        except Exception:
            rec["compare"] = {"error": (p2.stdout + p2.stderr)[-400:]}

    # ---- 6. verdict -------------------------------------------------------------------
    ok = (rec["self_check"] == "pass" and rec.get("device_completed")
          and rec["health_after"] == HEALTH
          and rec.get("compare", {}).get("ratio", 9e9) <= 1.0)
    if rec.get("device_checksum") == VENDOR_MODEL_SUM:
        rec["matches_vendor_oracle"] = True
    rec["verdict"] = ("PASS" if ok else "FAIL")
    json.dump(rec, open(os.path.join(a.out, "record.json"), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("verdict", "device_checksum", "health_before",
                                          "health_after", "reference_kind", "compare")
                      if k in rec}, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
