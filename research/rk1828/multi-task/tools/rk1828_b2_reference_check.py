#!/usr/bin/env python3
"""Recompute B2 independent CPU references and compare archived copies. Offline only."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant-onnx", required=True)
    ap.add_argument("--original-onnx", required=True)
    ap.add_argument("--input-a", required=True)
    ap.add_argument("--input-b", required=True)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    var = ort.InferenceSession(a.variant_onnx, providers=["CPUExecutionProvider"])
    orig = ort.InferenceSession(a.original_onnx, providers=["CPUExecutionProvider"])
    inp = {"A": np.load(a.input_a).astype("float32"), "B": np.load(a.input_b).astype("float32")}
    rec = {"schema": "rk1828-b2-reference-check/v1", "offline_only": True,
           "onnxruntime": {"version": ort.__version__, "providers": var.get_providers()},
           "sources": {"variant_onnx": sha(a.variant_onnx), "original_onnx": sha(a.original_onnx),
                       "input_a": sha(a.input_a), "input_b": sha(a.input_b)}, "tags": {}}
    refdir = Path(a.ref_dir)
    for tag, x in inp.items():
        z = var.run(None, {var.get_inputs()[0].name: x})[0].astype("float32")
        z16 = z.astype(np.float16).astype(np.float32)
        zs = np.ascontiguousarray(z16[:, :8])
        y = orig.run(None, {orig.get_inputs()[0].name: zs})[0].astype("float32")
        out = {}
        for name, arr in (("zfull", z), ("zfull-fp16", z16),
                          ("zslice-fp16", zs), ("y-fp16", y)):
            p = refdir / f"{name}-{tag}.npy"
            ref = np.load(p).astype("float32")
            diff = float(np.max(np.abs(arr - ref))) if arr.size else 0.0
            out[name] = {"path": str(p.resolve()), "sha256": sha(p),
                         "recomputed_sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
                         "max_abs_diff": diff, "exact": diff == 0.0,
                         "shape": list(arr.shape)}
        rec["tags"][tag] = out
    ok = all(v["exact"] for tag in rec["tags"].values() for v in tag.values())
    rec["status"] = "PASS" if ok else "FAIL"
    Path(a.json_out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"status": rec["status"],
                      "tags": {k: {n: v["max_abs_diff"] for n, v in d.items()}
                               for k, d in rec["tags"].items()}}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
