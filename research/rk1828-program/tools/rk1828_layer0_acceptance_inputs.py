#!/usr/bin/env python3
"""Prepare fixed unseen inputs and independent NumPy/ONNX CPU references for Layer 0."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import rk1828_layer0_onnx as layer

BASE = Path(__file__).resolve().parents[1]
CASES = (("random-half", 20261208, 0.5), ("random-wide", 20261209, 1.0),
         ("random-small", 20261210, 0.125), ("zero", None, 0.0))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    target = Path(arguments.out).resolve()
    target.mkdir(parents=True, exist_ok=False)
    model = BASE / "results/2026-12-01-official-layer/layer0.onnx"
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    weights = layer.weights()
    record = {"onnx": str(model), "onnx_sha256": sha256(model),
              "bf16_weights": str(layer.SAFETENSORS), "bf16_weights_sha256": sha256(layer.SAFETENSORS),
              "numpy_version": np.__version__, "onnxruntime_version": ort.__version__,
              "input_contract": "FP16-rounded float32 [1,280,576], matches device boundary",
              "reference_contract": "NumPy float32 layer arithmetic from BF16 weights; ONNX CPU cross-check",
              "acceptance": {"p99_normalised_max": 0.001, "tail_gt_1pct_max": 0,
                             "vendor_max_abs": 0.001, "cpu_excess_over_vendor_max": 0.0001,
                             "cpu_crosscheck_max_abs": 0.0001}, "cases": []}
    for name, seed, scale in CASES:
        case = target / name
        case.mkdir()
        original = (np.random.RandomState(seed).randn(1, 280, 576).astype(np.float32) * scale
                    if seed is not None else np.zeros((1, 280, 576), dtype=np.float32))
        value = original.astype(np.float16).astype(np.float32)
        numpy_reference = layer.numpy_reference(value[0], weights)[None].astype(np.float32)
        onnx_reference = session.run(None, {session.get_inputs()[0].name: value})[0]
        difference = float(np.max(np.abs(numpy_reference - onnx_reference)))
        if not np.isfinite(numpy_reference).all() or difference > record["acceptance"]["cpu_crosscheck_max_abs"]:
            raise SystemExit("independent CPU cross-check failed for %s: %g" % (name, difference))
        np.save(case / "input.npy", value)
        np.save(case / "reference.npy", numpy_reference)
        np.save(case / "onnx-reference.npy", onnx_reference)
        record["cases"].append({"name": name, "seed": seed, "scale": scale,
                                "cpu_crosscheck_max_abs": difference,
                                "input_sha256": sha256(case / "input.npy"),
                                "reference_sha256": sha256(case / "reference.npy"),
                                "onnx_reference_sha256": sha256(case / "onnx-reference.npy")})
    (target / "inputs.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
