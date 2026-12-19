#!/usr/bin/env python3
"""Prepare native input, independent CPU phase references and a frozen pipeline run.

Offline only. ONNX models must correspond, in order, to the packed weight blocks
used by rk1828_pipeline.py. Every phase uses its own refmax/256 error budget.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import onnxruntime as ort

from rk1828_pipeline import PipelinePlan, pin
from rk1828_pipeline_run import verify_pins
from rk1828_onboard import HEALTH_ORACLE


def pack_input(array, injection, stages):
    if array.shape != (1, 8, 20, 14) or not np.isfinite(array).all():
        raise ValueError("input must be finite NCHW (1,8,20,14)")
    if type(injection) is not int or not 0 <= injection <= stages:
        raise ValueError("injection must be 0 or a 1-based phase index")
    with np.errstate(over="ignore"):
        rounded = array.astype(np.float16)
    if not np.isfinite(rounded).all():
        raise ValueError("input overflows native FP16")
    native = np.zeros((20, 14, 16), dtype="<f2")
    native[:, :, :8] = rounded[0].transpose(1, 2, 0)
    raw = bytearray(native.tobytes() + bytes(256))
    struct.pack_into("<I", raw, 8968, injection)
    return bytes(raw), rounded.astype(np.float32)


def prepare(build_path, input_path, onnx_models, native_executable, health_freeze, output_dir, injection=0):
    build_path, output_dir = Path(build_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output directory must be absent or empty")
    build = json.loads(build_path.read_text())
    verify_pins(build)
    plan = PipelinePlan(build["stages"], build["completion"])
    if len(onnx_models) != plan.stages:
        raise ValueError("one independent CPU ONNX model is required per phase")
    health = json.loads(Path(health_freeze).read_text())["health"]
    verify_pins(health)
    if health["oracle"] != HEALTH_ORACLE:
        raise ValueError("health oracle differs from the frozen vendor baseline")
    raw, value = pack_input(np.load(input_path), injection, plan.stages)
    arrays = []
    for model in onnx_models:
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
            raise ValueError("each phase CPU model must have one input and output")
        result = session.run(None, {session.get_inputs()[0].name: value})[0].astype(np.float32)
        if result.shape != (1, 16, 20, 14) or not np.isfinite(result).all():
            raise ValueError("phase CPU output must be finite (1,16,20,14)")
        if float(np.max(np.abs(result))) == 0:
            raise ValueError("zero reference requires separate exact-zero acceptance, unsupported here")
        arrays.append(result)
        with np.errstate(over="ignore"):
            value = result[:, :8].astype(np.float16).astype(np.float32)
        if not np.isfinite(value).all():
            raise ValueError("intermediate output overflows native FP16")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "input-native.bin"
    raw_path.write_bytes(raw)
    expected = []
    for phase, array in enumerate(arrays):
        path = output_dir / f"reference-{phase}.npy"
        np.save(path, array)
        expected.append(dict(**pin(path), phase=phase, budget=float(np.max(np.abs(array))) / 256))
    tools = Path(__file__).resolve().parent
    frozen = dict(schema="rk1828-pipeline-freeze/v1", experiment="prepared fixed E43 pipeline",
        candidate=dict(model=build["outputs"]["model.rknn"], weight=build["outputs"]["model.weight"],
            input=pin(input_path), raw_input=pin(raw_path), stages=plan.stages, completion=plan.completion,
            injection=injection, core_mask="0x2", timeout_s=60, expected=expected,
            baselines=[None] * plan.stages, logical_bytes=plan.logical_bytes, capacity=plan.capacity),
        native_executable=pin(native_executable), health=health,
        provenance=dict(build=pin(build_path), reference_builder=pin(__file__),
            CPU_models=[pin(path) for path in onnx_models], onnxruntime_version=ort.__version__,
            providers=["CPUExecutionProvider"], health_source=pin(health_freeze),
            tools=[pin(tools / name) for name in ("rk1828_pipeline.py", "rk1828_pipeline_run.py", "rk1828_pipeline_entry.py",
                "rknn3_pipeline_runner.cpp", "rk1828_serial_calib.py", "rk1828_onboard.py")]),
        run=dict(runs=1, no_retry=True),
        scope="independent CPU references and software stage acceptance; not HW IRQ or firmware multiTask ABI")
    (output_dir / "freeze.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--onnx-models", nargs="+", required=True)
    parser.add_argument("--native-executable", type=Path, required=True)
    parser.add_argument("--health-freeze", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--injection", type=int, default=0)
    args = parser.parse_args(argv)
    frozen = prepare(args.build, args.input, args.onnx_models, args.native_executable,
                     args.health_freeze, args.out_dir, args.injection)
    print(json.dumps(dict(status="PREPARED_OFFLINE", stages=frozen["candidate"]["stages"],
        budgets=[item["budget"] for item in frozen["candidate"]["expected"]],
        freeze=str((args.out_dir / "freeze.json").resolve()), device_calls=0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
