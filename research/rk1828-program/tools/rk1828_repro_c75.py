#!/usr/bin/env python3
"""Re-run the archived C-75 sample ("our own program submits a full conv config").

Purpose: decide whether the *one* numerically accepted self-written DPU sample still
reproduces on this machine/firmware today, before using it as the control for the
layer-0 work.  Nothing is rebuilt: the archived container, weight and input are pinned
by SHA256 and only re-executed.

Predicates (fixed before the run):
  P1 model/weight/input hashes equal results/2026-11-24-minconv/e25/r0/ours-r0.json
  P2 device exits 0, output fresh, post-run vendor baseline hits 0x15ad8318e64ce586
  P3 device output == independent numpy reference (ONNX -> Conv/Relu interpreter),
     same shape, max|d| <= 8 * 2**-11 * max|ref|
  P4 device output equals the archived r0 output byte for byte (determinism)

Exit 0 only when P1..P4 all hold.  --skip-device evaluates P1 and the reference only.
"""
import argparse, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rk1828_onboard as ob

MODEL = "results/2026-11-24-minconv/e25/ours-18x16-rt-fixed.rknn"
WEIGHT = "results/2026-11-24-minconv/e17/r-target/model.weight"
INPUT = "results/2026-11-24-minconv/e17/input.npy"
ONNX = "results/2026-11-24-minconv/e17/r-target/source.onnx"
ARCHIVED_OUT = "results/2026-11-24-minconv/e25/r0/out-r0.npy"
ARCHIVED_REC = "results/2026-11-24-minconv/e25/r0/ours-r0.json"


def _reference():
    spec = importlib.util.spec_from_file_location(
        "minconv_compare", os.path.join(BASE, "results/2026-11-24-minconv/compare.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reference


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/2026-12-08-c-layer0/repro-c75")
    ap.add_argument("--skip-device", action="store_true")
    a = ap.parse_args()
    out = os.path.join(BASE, a.out)
    os.makedirs(out, exist_ok=True)
    rec = {"predicates": ["P1 assets match the archived r0 record",
                          "P2 device exit 0 + fresh output + vendor baseline",
                          "P3 independent numpy reference within FP16 budget",
                          "P4 byte-identical to archived r0 output"]}
    arch = json.load(open(os.path.join(BASE, ARCHIVED_REC)))
    want = {"model": (MODEL, arch["rknn_sha256"]), "weight": (WEIGHT, arch["weight_sha256"]),
            "input": (INPUT, arch["input_sha256"])}
    rec["assets"] = {}
    p1 = True
    for name, (rel, sha) in want.items():
        got = ob.sha256_file(os.path.join(BASE, rel))
        rec["assets"][name] = {"path": rel, "sha256": got, "want": sha, "ok": got == sha}
        p1 = p1 and got == sha
    rec["p1"] = p1

    x = np.load(os.path.join(BASE, INPUT))
    ref = _reference()(os.path.join(BASE, ONNX), x).ravel()
    rec["reference"] = {"n": int(ref.size), "shape": list(np.load(os.path.join(BASE, ARCHIVED_OUT)).shape),
                        "max": float(np.abs(ref).max())}
    if a.skip_device or not p1:
        rec["verdict"] = "P1_ONLY" if not p1 else "OFFLINE"
        json.dump(rec, open(os.path.join(out, "repro.json"), "w"), indent=1)
        print(json.dumps({k: rec[k] for k in ("p1", "verdict")}, indent=1))
        return 0 if p1 else 1

    ob.health_check(out, "c75-pre")
    run = ob.run_device(os.path.join(BASE, MODEL), os.path.join(BASE, WEIGHT), x, out, 240)
    rec["run"] = run
    ok = run["output_fresh"] and run["health"]["ok"]
    dev = np.load(run["out_npy"]) if run["out_npy"] else None
    if dev is not None:
        d = np.abs(dev.astype(np.float64).ravel() - ref)
        budget = 8 * 2.0 ** -11 * float(np.abs(ref).max())
        arch_out = np.load(os.path.join(BASE, ARCHIVED_OUT))
        rec["compare"] = {"shape_match": tuple(dev.shape) == tuple(arch_out.shape),
                          "max_abs_diff": float(d.max()), "budget": budget,
                          "ratio": float(d.max() / budget),
                          "all_zero": bool(np.all(dev == 0)),
                          "vs_archived_identical": bool(np.array_equal(dev, arch_out)),
                          "n": int(d.size)}
        p3 = rec["compare"]["shape_match"] and rec["compare"]["max_abs_diff"] <= budget
        p4 = rec["compare"]["vs_archived_identical"]
    else:
        p3 = p4 = False
    rec.update({"p2": ok, "p3": p3, "p4": p4,
                "verdict": "PASS" if (p1 and ok and p3 and p4) else "FAIL"})
    json.dump(rec, open(os.path.join(out, "repro.json"), "w"), indent=1)
    print(json.dumps({k: rec.get(k) for k in ("p1", "p2", "p3", "p4", "verdict")}, indent=1))
    print(json.dumps(rec.get("compare", {}), indent=1))
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
