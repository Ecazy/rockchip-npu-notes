#!/usr/bin/env python3
"""Score one already-completed numeric run and return non-zero unless all gates pass.

This is the per-input gate that must sit between two `rk1828_serial_calib.py`
invocations.  It never touches the device: it checks the archived run record,
the expected checksum, bitwise equality with the E44 control output, and the
independent numpy reference budget from `compare.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARE = os.path.join(HERE, "..", "results", "2026-11-24-minconv", "compare.py")


def arr_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--expected-checksum", default=None,
                    help="optional frozen checksum; omit for a new geometry/oc blind run")
    ap.add_argument("--output", required=True)
    ap.add_argument("--expected-output", default=None,
                    help="optional prior device output for exact regression; omit for blind")
    ap.add_argument("--budget", type=float, default=None,
                    help="optional numeric budget override (w8a8 quant budget)")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--min-corr", type=float, default=0.999)
    a = ap.parse_args()

    checks = {}
    rec = json.load(open(a.record))
    checks["record_verdict_PASS"] = rec.get("verdict") == "PASS"
    checks["exit_zero"] = rec.get("exit_code") == 0
    checks["completed"] = bool(rec.get("completed"))
    checks["output_fresh"] = bool(rec.get("output_fresh"))
    checks["checksum_expected"] = (True if not a.expected_checksum
                                   else rec.get("checksum") == a.expected_checksum)
    checks["health_before_ok"] = bool((rec.get("health_before") or {}).get("ok"))
    checks["health_after_ok"] = bool((rec.get("health_after") or {}).get("ok"))

    out = np.load(a.output)
    if a.expected_output:
        ref = np.load(a.expected_output)
        checks["output_bitwise_equal_e44"] = arr_equal(out, ref)
    else:
        checks["output_regression"] = "not requested (blind/new-output run)"

    py = os.environ.get("RK1828_ONNX_PY", "/tmp/onnxenv/bin/python")
    cmp_json = os.path.splitext(a.json)[0] + "-compare.json"
    cmd = [py, COMPARE, a.output, "--onnx", a.onnx, "--input", a.input,
           "--json", cmp_json]
    if a.budget is not None:
        cmd += ["--budget", repr(a.budget)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    checks["compare_exit_zero"] = proc.returncode == 0
    cmp = {}
    if os.path.exists(cmp_json):
        cmp = json.load(open(cmp_json))
    checks["compare_shape_ok"] = bool(cmp.get("shape_match"))
    checks["compare_size_ok"] = bool(cmp.get("size_match", cmp.get("shape_match")))
    checks["full_output_shape_size"] = bool(cmp.get("shape_match") and
                                             cmp.get("size_match", cmp.get("shape_match")))
    checks["within_budget"] = bool(cmp.get("max_abs_diff", float("inf")) <=
                                   cmp.get("budget", -1))
    checks["corr_ok"] = bool(cmp.get("corr", -1) >= a.min_corr)
    checks["not_all_zero"] = not bool(cmp.get("device_all_zero", True))

    ok = all(checks.values())
    rec_out = {
        "record": os.path.abspath(a.record),
        "output": os.path.abspath(a.output),
        "expected_output": (os.path.abspath(a.expected_output)
                            if a.expected_output else None),
        "expected_checksum": a.expected_checksum,
        "actual_checksum": rec.get("checksum"),
        "checks": checks,
        "compare": cmp,
        "compare_stdout": proc.stdout[-2000:],
        "compare_stderr": proc.stderr[-2000:],
        "verdict": "PASS" if ok else "FAIL",
    }
    os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
    json.dump(rec_out, open(a.json, "w"), indent=1)
    print(json.dumps(rec_out, indent=1)[:4000])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
