#!/usr/bin/env python3
"""Generate GEMM (1x1 conv) experiments for the RK1828 LLM ladder, with an independent FP16 reference.

Offline only.  Three sub-commands:
  onnx      write a seeded 1x1-conv ONNX + weight .npy + raw input .bin for (K, N, M)
  reference compute the independent numpy FP16 reference for that experiment
  plan      drive tools/rk1828_gen_config.py on the ONNX and report the emitted write count

The device path is deliberately not implemented here: a run must go through
tools/rk1828_serial_calib.py with the vendor health oracle before and after.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def pack_nc1hwc2(matrix, channels_pad=16):
    """[M, K] row-major features -> NC1HWC2 bytes, M as height, 1 wide, padded channels."""
    rows, kd = matrix.shape
    out = np.zeros((rows, 1, channels_pad), dtype="<f2")
    if kd > channels_pad:
        raise SystemExit("channel pad too small: %d > %d" % (kd, channels_pad))
    out[:, 0, :kd] = matrix.astype(np.float16)
    return out.tobytes()


def unpack_output(raw, n, m):
    """NCHW fp16 bytes -> [M, N]."""
    data = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    return data.reshape(1, n, m, 1)[0, :, :, 0].T


def cmd_onnx(args):
    import onnx
    from onnx import TensorProto, helper
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    weight = (rng.randn(args.n, args.k, 1, 1).astype(np.float32) * args.weight_scale)
    x = (rng.randn(args.m, args.k).astype(np.float32) * args.input_scale)
    init = helper.make_tensor("w", TensorProto.FLOAT, [args.n, args.k, 1, 1],
                              weight.tobytes(), raw=True)
    node = helper.make_node("Conv", ["input", "w"], ["conv_out"], kernel_shape=[1, 1],
                            strides=[1, 1], pads=[0, 0, 0, 0], group=1, dilations=[1, 1])
    relu = helper.make_node("Relu", ["conv_out"], ["output"])
    graph = helper.make_graph(
        [node, relu], "gemm%dx%d_%d" % (args.k, args.n, args.m),
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, args.k, args.m, 1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, args.n, args.m, 1])],
        [init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    (out / "model.onnx").write_bytes(model.SerializeToString())
    np.save(out / "weight.npy", weight)
    np.save(out / "input.npy", x)
    (out / "input-native.bin").write_bytes(pack_nc1hwc2(x))
    manifest = {"schema": "rk1828-llm-gemm/v1", "k": args.k, "n": args.n, "m": args.m,
                "seed": args.seed, "weight_scale": args.weight_scale,
                "input_scale": args.input_scale, "onnx": str(out / "model.onnx")}
    (out / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=1))
    return 0


def cmd_reference(args):
    row = json.loads((Path(args.experiment) / "experiment.json").read_text())
    d = Path(args.experiment)
    weight = np.load(d / "weight.npy").reshape(row["n"], row["k"])
    x = np.load(d / "input.npy")
    # FP16 semantics: operands rounded to fp16, accumulate in fp32, output rounded to fp16.
    w16 = weight.astype(np.float16).astype(np.float32)
    x16 = x.astype(np.float16).astype(np.float32)
    acc = x16 @ w16.T
    out = acc.astype(np.float16)
    np.save(d / "reference.npy", out)
    ref_max = float(np.max(np.abs(out.astype(np.float32))))
    info = {"reference": str(d / "reference.npy"), "dtype": "float16",
            "shape": list(out.shape), "ref_max": ref_max, "budget": ref_max / 256.0,
            "finite": bool(np.isfinite(out.astype(np.float32)).all())}
    (d / "reference.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=1))
    return 0


def cmd_plan(args):
    import subprocess
    d = Path(args.experiment)
    out = d / "plan.json"
    record = d / "plan-record.json"
    command = [sys.executable, str(HERE / "rk1828_gen_config.py"), "--onnx", str(d / "model.onnx"),
               "--out-trace", str(out), "--json", str(record)]
    if args.allow_experimental:
        command.append("--allow-experimental-ksp")
    run = subprocess.run(command, capture_output=True, text=True)
    tail = (run.stdout + run.stderr).strip().splitlines()[-6:]
    print(json.dumps({"returncode": run.returncode, "tail": tail}, indent=1))
    return run.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    onnx = sub.add_parser("onnx")
    onnx.add_argument("--out-dir", required=True)
    onnx.add_argument("--k", type=int, required=True)
    onnx.add_argument("--n", type=int, required=True)
    onnx.add_argument("--m", type=int, required=True)
    onnx.add_argument("--seed", type=int, default=20261202)
    onnx.add_argument("--weight-scale", type=float, default=0.02)
    onnx.add_argument("--input-scale", type=float, default=1.0)
    onnx.set_defaults(func=cmd_onnx)
    ref = sub.add_parser("reference")
    ref.add_argument("--experiment", required=True)
    ref.set_defaults(func=cmd_reference)
    plan = sub.add_parser("plan")
    plan.add_argument("--experiment", required=True)
    plan.add_argument("--allow-experimental", action="store_true")
    plan.set_defaults(func=cmd_plan)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
