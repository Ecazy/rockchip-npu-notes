#!/usr/bin/env python3
"""Re-check every recorded onboard experiment from its archived artefacts, offline.

The point of the acceptance path is that a third party can redo the numbers.  So this
tool ignores the metrics stored in `record.json` and recomputes them from:

  * `<out>/source.onnx`     -- the archived model (hash must match the record),
  * `<out>/case-*/input.npy` -- the exact input used for that case,
  * `<out>/case-*/device-out.npy` -- the device output captured at run time,
  * the ONNX Runtime CPU implementation (the independent reference).

For each case it recomputes the reference, the element-wise comparison, the error budget
and the pass/fail verdict, and reports any disagreement with the stored record.  Records
that predate the archive layout are reported as `legacy` and skipped, not silently passed.

Usage:
  HOME=/tmp/rk3home /tmp/rk3env/bin/python tools/rk1828_audit_records.py \
      --root results --json /tmp/audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rk1828_onboard as ob  # noqa: E402


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def audit_one(rec_path: str) -> dict:
    import numpy as np
    d = os.path.dirname(rec_path)
    rec = json.load(open(rec_path))
    out = {"record": rec_path, "label": os.path.basename(d)}
    src = os.path.join(d, "source.onnx")
    if not os.path.exists(src):
        out["status"] = "legacy"
        out["reason"] = "no archived source.onnx (record predates the archive layout)"
        return out
    if sha256_file(src) != rec.get("onnx_sha256"):
        out["status"] = "FAIL"
        out["reason"] = "archived source.onnx hash does not match the record"
        return out

    wstats = ob.onnx_weight_stats(src)
    qdq = rec.get("reference_mode") == "qdq"
    cases, mismatches, superseded = 0, [], []
    # older records kept a single (input.npy, device-out.npy) pair at the top level
    if not rec.get("inputs") and os.path.exists(os.path.join(d, "input.npy")):
        # these records predate the per-case budget, so only the metric is re-checked
        rec["inputs"] = [{"case": "", "comparison": rec.get("comparison", {}),
                          "pass": None, "informational": False}]
    for e in rec.get("inputs", []):
        case = e["case"]
        # single-case (older) records keep the artefacts directly in the record dir
        sub = d if case == "" else os.path.join(d, "case-" + case)
        ip, op = os.path.join(sub, "input.npy"), os.path.join(sub, "device-out.npy")
        if not (os.path.exists(ip) and os.path.exists(op)):
            mismatches.append((case, "missing artefacts"))
            continue
        x = np.load(ip)
        dev = np.load(op)
        logp0 = os.path.join(sub, "device.log")
        in_q = out_q = None
        if os.path.exists(logp0):
            text0 = open(logp0, "rb").read().decode("utf-8", "replace")
            mi0, mo0 = ob.IN_QNT_RE.search(text0), ob.OUT_QNT_RE.search(text0)
            if mi0:
                in_q = (float(mi0.group(3)), int(mi0.group(4)))
            if mo0:
                out_q = (float(mo0.group(3)), int(mo0.group(4)))
        if qdq:
            logp = os.path.join(sub, "device.log")
            if not os.path.exists(logp):
                mismatches.append((case, "qdq record without device log")); continue
            text = open(logp, "rb").read().decode("utf-8", "replace")
            mi, mo = ob.IN_QNT_RE.search(text), ob.OUT_QNT_RE.search(text)
            if not (mi and mo):
                mismatches.append((case, "quant params missing from device log")); continue
            in_q = (float(mi.group(3)), int(mi.group(4)))
            out_q = (float(mo.group(3)), int(mo.group(4)))
            ref, _ = ob.qdq_reference(src, x, in_q, out_q)
        else:
            ref, _ = ob.run_reference(src, x)
        c = ob.compare(dev, ref)
        if "shape_mismatch" in c:
            mismatches.append((case, "shape mismatch"))
            continue
        ref_info = rec.get("reference", {})
        out_dtype = ref_info.get("out_dtype_on_device") or "FP16"
        out_scale = ref_info.get("out_scale_on_device")
        b = ob.error_budget(ref, out_dtype, out_scale,
                            (in_q[0] if in_q else None), wstats)
        stored = e.get("comparison", {})
        # 1e-6 absolute: the stored value is float64 but the reference is rebuilt from a
        # float32 device capture, so agreement to 1e-9 is not physically meaningful.
        ok_metric = abs(c["max_abs_diff"] - stored.get("max_abs_diff", -1)) < 1e-6
        # If the stored budget differs from what the tool computes now, the record was
        # produced by an older budget formula: its pass/fail is not comparable, so only
        # the metric is re-checked and the row is reported as `superseded`.
        sb = (e.get("budget") or {}).get("budget")
        if sb is not None and abs(sb - b["budget"]) > 1e-9:
            # Only call it superseded when the stored number is *exactly* explained by a
            # known earlier formula (v1 = no input-error propagation).  Any other
            # difference is an inconsistency, not a version story.
            v1 = b.get("budget_v1_no_propagation")
            if v1 is not None and abs(sb - v1) < 1e-9:
                superseded.append(case)
            else:
                mismatches.append((case, "budget differs and is not explained by a known "
                                          "formula (stored %.6g, now %.6g)"
                                   % (sb, b["budget"])))
        ok_pass = (e.get("pass") is None) or case in superseded or \
                  ((c["max_abs_diff"] <= b["budget"]) == bool(e["pass"]))
        if not (ok_metric and ok_pass):
            mismatches.append((case, "metric/pass mismatch: recomputed %.6g vs stored %s"
                               % (c["max_abs_diff"], stored.get("max_abs_diff"))))
        cases += 1
    out["cases"] = cases
    if cases == 0:
        out["status"] = "FAIL"
        out["reason"] = "no artefact case could be re-verified"
        return out
    if mismatches:
        out["status"] = "FAIL"
        out["mismatches"] = mismatches
    elif superseded:
        out["status"] = "superseded"
        out["reason"] = ("%d case(s) were scored with an older error-budget formula; "
                         "metrics re-verified, verdict not comparable" % len(superseded))
    else:
        out["status"] = "ok"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    recs = []
    for dirpath, _, names in os.walk(args.root):
        if "record.json" in names:
            recs.append(os.path.join(dirpath, "record.json"))
    res = [audit_one(p) for p in sorted(recs)]
    counts = {}
    for r in res:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("%-52s %-7s %s" % ("record", "status", "detail"))
    for r in res:
        detail = r.get("reason", "") or ("%d cases re-verified" % r.get("cases", 0))
        if r["status"] == "FAIL":
            detail = "; ".join("%s: %s" % m for m in r.get("mismatches", []))[:120]
        print("%-52s %-7s %s" % (r["label"], r["status"], detail))
    print("\nsummary:", counts)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump({"results": res, "counts": counts}, fh, indent=1)
    return 0 if counts.get("FAIL", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
