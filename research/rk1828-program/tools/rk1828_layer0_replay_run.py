#!/usr/bin/env python3
"""Run our replay program inside the official layer-0 container and judge it.

Predicates, fixed before the run:
  D1 container integrity: the image data range [0x20b40,0x2545a) is byte-identical to the
     vendor container, and the NNRV entry (+0x10 base) addresses the program this build wrote
  D2 device: exit 0, fresh output file, post-run vendor baseline hits the frozen oracle
  D3 vendor-equivalence: same shape as the vendor's archived device output and
     max|d| <= 1e-3 (the same program under a different control flow should be identical)
  D4 reference: max|d| against the NumPy layer-0 reference is not worse than the vendor's own
     archived deviation (the vendor itself is 1.53x the strict budget, C-370)

All compared arrays must have the complete Layer 0 shape and finite values.
--strict-fp16 additionally requires D5: p99 normalised error <= 0.1%, with no
elements above 1%, as declared for strict FP16 stages in CLAIMS C-1143.
New inputs require their own independent reference and vendor output.

Exit 0 only when D1..D4 and any requested D5 hold.
"""
import argparse, json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rk1828_onboard as ob

VENDOR = os.path.join(BASE, "results/2026-12-01-official-layer/vendor/model_full.rknn")
WEIGHT = os.path.join(BASE, "results/2026-12-01-official-layer/vendor/model_full.weight")
INPUT = os.path.join(BASE, "results/2026-12-01-official-layer/x.npy")
VENDOR_OUT = os.path.join(BASE, "results/2026-12-01-official-layer/device_out_raw.npy")
REF = os.path.join(BASE, "results/2026-12-01-official-layer/ref.npy")
TABLE = (0x20b40, 0x2545a)
SHAPE = (1, 280, 576)


def compare_outputs(device, vendor, reference):
    arrays = [np.asarray(value, dtype=np.float64) for value in (device, vendor, reference)]
    valid = all(value.shape == SHAPE and np.isfinite(value).all() for value in arrays)
    if not valid:
        failure = {"ok": False, "reason": "all arrays must have full Layer 0 shape and finite values"}
        return dict(failure), dict(failure), dict(failure)
    device, vendor, reference = arrays
    difference = np.abs(device - reference)
    scale = float(np.abs(reference).max())
    d3 = {"shape_same": True, "finite": True,
          "max_abs": float(np.abs(device - vendor).max()),
          "identical": bool(np.array_equal(device, vendor))}
    d3["ok"] = d3["max_abs"] <= 1e-3
    d4 = {"shape_same": True, "finite": True, "max_abs": float(difference.max()),
          "vendor_max_abs": float(np.abs(vendor - reference).max())}
    d4["ok"] = d4["max_abs"] <= d4["vendor_max_abs"] + 1e-4
    d5 = {"n": int(reference.size), "reference_absmax": scale,
          "p99_abs": float(np.quantile(difference, 0.99)), "p99_budget": scale * 0.001,
          "tail_gt_1pct": int(np.count_nonzero(difference > scale * 0.01)),
          "budget_source": "CLAIMS C-1143 strict FP16 stage budget"}
    d5["ok"] = d5["p99_abs"] <= d5["p99_budget"] and d5["tail_gt_1pct"] == 0
    return d3, d4, d5


def check_container(model: str, build_json: str) -> dict:
    v = open(VENDOR, "rb").read()
    b = open(model, "rb").read()
    rec = {"model": model, "vendor": VENDOR, "same_length": len(b) == len(v)}
    lo, hi = TABLE
    rec["table_changed_bytes"] = sum(1 for i in range(lo, hi) if b[i] != v[i]) if rec["same_length"] else None
    pos = b.find(b"NNRV")
    entry = struct.unpack_from("<I", b, pos + 8)[0] if pos >= 0 else None
    rec["entry_field"] = hex(entry) if entry is not None else None
    rec["entry_file"] = hex(pos - 0x10 + entry + 0x10) if entry is not None else None
    try:
        bj = json.load(open(build_json))
    except Exception:
        bj = {}
    code_sub = bj.get("code_sub")
    rec["build_code_sub"] = code_sub
    rec["build_code_file"] = bj.get("code_file")
    if code_sub is not None and entry is not None:
        rec["entry_matches_program"] = (entry + 0x10) == int(code_sub, 0)
        rec["program_end_sub"] = hex(int(code_sub, 0) + bj.get("program_bytes", 0))
        rec["window_ok"] = int(code_sub, 0) + bj.get("program_bytes", 0) <= 0x20210
    else:
        rec["entry_matches_program"] = None
        rec["window_ok"] = None
    rec["d1"] = bool(rec["same_length"] and rec["table_changed_bytes"] == 0
                     and rec["entry_matches_program"] and rec["window_ok"])
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--build-json", required=True)
    ap.add_argument("--weight", default=WEIGHT)
    ap.add_argument("--input", default=INPUT)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--vendor-output", default=None)
    ap.add_argument("--strict-fp16", action="store_true")
    ap.add_argument("--out", default="results/2026-12-08-layer0-replay/run0")
    a = ap.parse_args()
    if os.path.abspath(a.input) != os.path.abspath(INPUT) and not (a.reference and a.vendor_output):
        ap.error("a new input requires its own --reference and --vendor-output")
    reference_path = a.reference or REF
    vendor_path = a.vendor_output or VENDOR_OUT
    reference = np.load(reference_path)
    vendor_out = np.load(vendor_path)
    if any(value.shape != SHAPE or not np.isfinite(value).all() for value in (reference, vendor_out)):
        ap.error("reference and vendor output must have full Layer 0 shape and finite values")
    out = os.path.join(BASE, a.out) if not os.path.isabs(a.out) else a.out
    os.makedirs(out, exist_ok=True)
    rec = {"model": a.model, "model_sha256": ob.sha256_file(a.model),
           "weight": a.weight, "weight_sha256": ob.sha256_file(a.weight),
           "input": a.input, "input_sha256": ob.sha256_file(a.input)}
    rec.update({"reference": reference_path, "reference_sha256": ob.sha256_file(reference_path),
                "vendor_output": vendor_path, "vendor_output_sha256": ob.sha256_file(vendor_path),
                "strict_fp16_required": a.strict_fp16})
    rec["container"] = check_container(a.model, a.build_json)
    if not rec["container"]["d1"]:
        rec["verdict"] = "FAIL D1"
        json.dump(rec, open(os.path.join(out, "run.json"), "w"), indent=1)
        print(json.dumps(rec["container"], indent=1))
        return 1
    x = np.load(a.input)
    ob.health_check(out, "replay-pre")
    run = ob.run_device(a.model, a.weight, x, out, 240)
    rec["run"] = run
    ok = run["output_fresh"] and run["health"]["ok"]
    dev = np.load(run["out_npy"]).astype(np.float64) if run["out_npy"] else None
    if dev is None:
        rec.update({"d2": ok, "verdict": "FAIL D2"})
        json.dump(rec, open(os.path.join(out, "run.json"), "w"), indent=1)
        print(json.dumps({"d2": ok}, indent=1))
        return 1
    d3, d4, d5 = compare_outputs(dev, vendor_out, reference)
    rec.update({"d2": ok, "d3": d3, "d4": d4, "d5": d5,
                "verdict": "PASS" if (ok and d3["ok"] and d4["ok"] and
                                       (d5["ok"] or not a.strict_fp16)) else "FAIL"})
    json.dump(rec, open(os.path.join(out, "run.json"), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("d2", "d3", "d4", "d5", "verdict")}, indent=1))
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
