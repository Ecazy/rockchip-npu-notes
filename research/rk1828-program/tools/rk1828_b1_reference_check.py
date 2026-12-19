#!/usr/bin/env python3
"""Offline ONNX-CPU reference provenance check for B1 Task0/Task1.

Runs onnxruntime CPU only.  It does not touch the NPU, model files or any device state.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path


def sha_file(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--archived-reference", required=True)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    inp = np.load(a.input).astype(np.float32)
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: inp})[0].astype(np.float32)
    ref = np.load(a.archived_reference).astype(np.float32)
    if out.shape != ref.shape:
        raise SystemExit("reference shape mismatch: %r != %r" % (out.shape, ref.shape))
    diff = float(np.max(np.abs(out - ref))) if out.size else 0.0
    budget = float(np.max(np.abs(ref))) / 256.0
    rec = {
        "schema": "rk1828-b1-reference-check/v1",
        "offline_only": True,
        "device_calls": 0,
        "onnx": {"path": str(Path(a.onnx).resolve()), "sha256": sha_file(a.onnx)},
        "input": {"path": str(Path(a.input).resolve()), "sha256": sha_file(a.input),
                  "shape": list(inp.shape)},
        "archived_reference": {"path": str(Path(a.archived_reference).resolve()),
                               "sha256": sha_file(a.archived_reference),
                               "shape": list(ref.shape), "max_abs": float(np.max(np.abs(ref)))},
        "recomputed": {"shape": list(out.shape), "max_abs": float(np.max(np.abs(out))),
                       "dtype": str(out.dtype)},
        "check": {"max_abs_diff_to_archived": diff, "exact_match": diff == 0.0,
                  "budget_refmax_over_256": budget},
        "onnxruntime": {"version": ort.__version__,
                        "providers": sess.get_providers()},
    }
    rec["status"] = "PASS" if diff == 0.0 else "FAIL"
    Path(a.json_out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"status": rec["status"],
                      "onnx": rec["onnx"]["sha256"],
                      "reference_sha256": rec["archived_reference"]["sha256"],
                      "max_abs_diff": diff,
                      "budget": budget}, indent=1))
    return 0 if diff == 0.0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
