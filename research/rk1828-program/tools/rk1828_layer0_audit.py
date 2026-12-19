#!/usr/bin/env python3
"""Recompute full Layer 0 acceptance and repeatability from archived arrays; no device access."""
import argparse
import json
from pathlib import Path

import numpy as np

import rk1828_layer0_replay_run as replay
import rk1828_onboard as onboard


def audit(root):
    root = Path(root).resolve()
    model = root / "model.rknn"
    model_hash = onboard.sha256_file(str(model))
    weight_hash = onboard.sha256_file(replay.WEIGHT)
    build = json.loads((root / "build.json").read_text())
    container = replay.check_container(str(model), str(root / "build.json"))
    if not (container["d1"] and build["self_check"] == "pass" and
            build["patched_sha256"] == model_hash and build.get("preserve_output")):
        raise ValueError("container/build identity failed")
    inputs = root / "acceptance-inputs"
    manifest = json.loads((inputs / "inputs.json").read_text())
    if len(manifest["cases"]) != 4 or len({case["name"] for case in manifest["cases"]}) != 4:
        raise ValueError("the four prepared acceptance cases are required")
    cases = [("original", Path(replay.INPUT), Path(replay.REF), Path(replay.VENDOR_OUT),
              (root / "run0", root / "repeat0"))]
    for case in manifest["cases"]:
        directory = inputs / case["name"]
        for filename, key in (("input.npy", "input_sha256"), ("reference.npy", "reference_sha256"),
                              ("onnx-reference.npy", "onnx_reference_sha256")):
            if onboard.sha256_file(str(directory / filename)) != case[key]:
                raise ValueError("prepared case hash mismatch: " + case["name"])
        reference = np.load(directory / "reference.npy")
        crosscheck = np.load(directory / "onnx-reference.npy")
        if (reference.shape != replay.SHAPE or crosscheck.shape != replay.SHAPE or
                not np.isfinite(crosscheck).all() or
                float(np.max(np.abs(reference - crosscheck))) > 1e-4):
            raise ValueError("independent CPU cross-check failed: " + case["name"])
        directory = root / "acceptance" / case["name"]
        vendor_record = json.loads((directory / "vendor/run.json").read_text())
        if not (vendor_record["model_sha256"] == onboard.sha256_file(replay.VENDOR) and
                vendor_record["weight_sha256"] == weight_hash and
                vendor_record["run"]["output_fresh"] and vendor_record["run"]["health"]["ok"]):
            raise ValueError("vendor control binding failed: " + case["name"])
        cases.append((case["name"], inputs / case["name"] / "input.npy",
                      inputs / case["name"] / "reference.npy", directory / "vendor/device-out.npy",
                      (directory / "ours", directory / "repeat")))
    reports = []
    for name, input_path, reference_path, vendor_path, attempts in cases:
        reference, vendor = np.load(reference_path), np.load(vendor_path)
        outputs, runs = [], []
        for attempt in attempts:
            record = json.loads((attempt / "run.json").read_text())
            run = record["run"]
            output_path = attempt / "device-out.npy"
            if not (record["model_sha256"] == model_hash and record["weight_sha256"] == weight_hash and
                    record["input_sha256"] == onboard.sha256_file(str(input_path)) and
                    run["exit_code"] == 0 and run["output_fresh"] and run["health"]["ok"] and
                    run["health"]["checksum"] == onboard.HEALTH_ORACLE and
                    run["out_sha256"] == onboard.sha256_file(str(output_path))):
                raise ValueError("device attempt binding failed: " + str(attempt))
            if not np.array_equal(np.load(attempt / "input.npy"), np.load(input_path)):
                raise ValueError("actual device input differs: " + str(attempt))
            output = np.load(output_path)
            d3, d4, d5 = replay.compare_outputs(output, vendor, reference)
            if not all(gate["ok"] for gate in (d3, d4, d5)):
                raise ValueError("full numerical acceptance failed: " + str(attempt))
            outputs.append(output.astype(np.float16).view(np.uint16))
            runs.append({"path": str(attempt), "d3": d3, "d4": d4, "d5": d5})
        identical = bool(np.array_equal(*outputs))
        if not identical:
            raise ValueError("full repeatability failed: " + name)
        reports.append({"case": name, "fp16_bits_identical": identical, "runs": runs})
    health_logs = sorted(root.rglob("health-*.log"))
    if len(health_logs) != 28 or not all(onboard.HEALTH_ORACLE in path.read_text() for path in health_logs):
        raise ValueError("all 28 pre/post numeric/control health logs are required")
    return {"verdict": "PASS", "scope": "SmolLM2-135M Layer 0 FP16 prefill [1,280,576]",
            "container": container, "model_sha256": model_hash, "weight_sha256": weight_hash,
            "cases": reports, "numeric_calls": 10, "vendor_control_calls": 4,
            "health_logs": len(health_logs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--json", required=True)
    arguments = parser.parse_args()
    result = audit(arguments.root)
    Path(arguments.json).write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in ("verdict", "scope", "numeric_calls",
                                                  "vendor_control_calls", "health_logs")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
