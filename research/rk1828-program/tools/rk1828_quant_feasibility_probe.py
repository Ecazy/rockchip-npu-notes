#!/usr/bin/env python3
"""Offline RK1828 MoE-expert quantization feasibility probe (no device access).

Compiles single MatMul shapes matching one routed MoE expert with rknn3-toolkit 1.2.0:
  up/gate shape:   [1, 8, 2048] x [2048, 512]
  down shape:      [1, 8, 512]  x [512, 2048]
for FP16, W4A16 (group32/group128), and W8A8, then records container/weight sizes,
IO qtypes, submodel weight payloads, projected 3-matrix expert footprint, and first
segment register-group differences vs FP16.  Compile-only: no device execution and no
accuracy validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(WORKSPACE / "tmp/rknn120site") not in sys.path:
    sys.path.insert(0, str(WORKSPACE / "tmp/rknn120site"))

import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from rknn.fbs.Header import Header  # noqa: E402
from rknn.fbs.SubModel import SubModel  # noqa: E402
import rk1828_container_assemble as CA  # noqa: E402
from rk1828_shell_build import parse_header, parse_submodel  # noqa: E402

SHAPES = {
    "up_gate_8x2048x512": (8, 2048, 512),
    "down_8x512x2048": (8, 512, 2048),
}
VARIANTS = {
    "fp16": ({"float_dtype": "float16"}, False),
    "w4a16_g32": ({"quantized_dtype": "w4a16", "quantized_method": "group32"}, True),
    "w4a16_g128": ({"quantized_dtype": "w4a16", "quantized_method": "group128"}, True),
    "w8a8": ({"quantized_dtype": "w8a8", "quantized_method": "channel"}, True),
}
HEAP_TOTAL_DECODED_MIB = 5051.8  # C-1961 sum of eight decoded RAW heaps


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _make_onnx(path: Path, rows: int, k: int, n: int, seed: int) -> None:
    rs = np.random.RandomState(seed)
    w = rs.normal(0.0, 0.03, (k, n)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "weight"], ["z"])], "mm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, rows, k])],
        [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, rows, n])],
        [numpy_helper.from_array(w, "weight")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _make_calib(out: Path, tag: str, rows: int, k: int) -> Path:
    cal = out / "calib"
    cal.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(4):
        rs = np.random.RandomState(1000 + i)
        a = (rs.standard_normal((1, rows, k)).astype(np.float32) * 0.1)
        f = cal / f"{tag}_x{i}.npy"
        np.save(f, a)
        lines.append(str(f))
    list_path = out / f"calib_{tag}.txt"
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def _compile(out: Path, onnx_path: Path, tag: str, cfg: dict, do_quant: bool,
             dataset: Path | None) -> dict:
    script = out / f"run_{tag}.py"
    full_cfg = dict(target_platform="rk1820", quantized_algorithm="normal", **cfg)
    script.write_text(
        "from rknn.api import RKNN\n"
        f"r=RKNN(verbose=False)\n"
        f"assert r.config(**{full_cfg!r})==0, 'config'\n"
        f"assert r.load_onnx(model={str(onnx_path)!r})==0, 'load_onnx'\n"
        f"rc=r.build(do_quantization={do_quant!r}, dataset={str(dataset) if dataset else None!r})\n"
        "print('build_rc',rc)\n"
        "assert rc==0, 'build'\n"
        f"rc=r.export_rknn({str(out / (tag + '.rknn'))!r})\n"
        "print('export_rc',rc)\n"
        "assert rc==0, 'export'\n", encoding="utf-8")
    env = dict(os.environ, HOME="/tmp/rk3home",
               PYTHONPATH=str(WORKSPACE / "tmp/rknn120site"))
    t0 = time.monotonic()
    p = subprocess.run([str(WORKSPACE / ".venv/bin/python"), str(script)],
                       env=env, cwd=str(out), capture_output=True, text=True, timeout=900)
    wall = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"compile {tag} failed rc={p.returncode}\n"
                           f"{(p.stdout + p.stderr)[-4000:]}")
    return {"compile_wall_s": round(wall, 3), "rknn": out / f"{tag}.rknn",
            "weight": out / f"{tag}.weight"}


def _inspect(rknn_path: Path, weight_path: Path) -> dict:
    blob = rknn_path.read_bytes()
    lay = CA.parse_layout(blob)
    header = Header.GetRootAs(blob[CA.HEADER_OFF:CA.HEADER_OFF + lay["header_size"]], 0)
    sub = SubModel.GetRootAs(
        blob[lay["sub_fbs_offset"]:lay["sub_fbs_offset"] + lay["sub_fbs_size"]], 0)
    hd = parse_header(header)
    sd = parse_submodel(sub)
    io = []
    for t in hd["io"]["inputs"] + hd["io"]["outputs"]:
        io.append({"name": t["name"].decode(), "shape": t["shape"], "type": t["type"],
                   "qtype": t["qtype"].decode(), "qmethod": t["qmethod"].decode(),
                   "scale": t["scale"][:4], "zp": t["zp"][:4],
                   "plan_size": t["plan_size"]})
    weights = sd["task"]["weights"]
    payload = sum(int(w["size"]) for w in weights)
    return {
        "rknn_bytes": len(blob),
        "rknn_sha256": _sha_file(rknn_path),
        "weight_file_bytes": weight_path.stat().st_size,
        "weight_file_sha256": _sha_file(weight_path),
        "submodel_weight_size": sd["weight_size"],
        "task_weights": weights,
        "task_weight_payload_bytes": payload,
        "command_size": sd["command_size"],
        "internal_size": sd["internal_size"],
        "io": io,
    }


def _trace_prefix_diff(model: Path, out: Path, ref_plan: Path | None) -> tuple[dict, Path]:
    plan = out / (model.stem + ".prefix_trace.json")
    cmd = [str(WORKSPACE / ".venv/bin/python"), str(WORKSPACE / "tools/rk1828_trace_sub.py"),
           "--model", str(model), "--start", "0xa100", "--entry", "0xa210",
           "--end", "0xc100", "--budget", "2000000", "--dev-0x04", "0x00030067",
           "--out", str(plan)]
    p = subprocess.run(cmd, cwd=str(WORKSPACE), capture_output=True, text=True, timeout=300)
    if not plan.exists():
        raise RuntimeError(f"trace failed rc={p.returncode}: {(p.stdout + p.stderr)[-2000:]}")
    data = json.loads(plan.read_text())
    groups = [{"kind": e["kind"], "addr": e["addr"], "words": e.get("words")}
              for e in data.get("trace", []) if e.get("kind") in ("v", "v16")]
    summary = {"trace_status": data.get("status"), "steps": data.get("steps"),
               "polls": data.get("polls"), "counts": data.get("counts"),
               "vector_group_count": len(groups)}
    if ref_plan is not None and ref_plan.exists():
        ref = json.loads(ref_plan.read_text())
        rg = [{"addr": e["addr"], "words": e.get("words")}
              for e in ref.get("trace", []) if e.get("kind") in ("v", "v16")]
        diffs = []
        for i, (a, b) in enumerate(zip(rg, groups)):
            if a["addr"] != b["addr"] or a["words"] != b["words"]:
                word_diffs = []
                for wi, (x, y) in enumerate(zip(a.get("words") or [], b.get("words") or [])):
                    if x != y:
                        word_diffs.append({"word": wi, "fp16": hex(x), "variant": hex(y)})
                diffs.append({"group_index": i, "fp16_addr": hex(a["addr"]),
                              "variant_addr": hex(b["addr"]), "word_diffs": word_diffs})
        summary["group_diffs_vs_fp16"] = diffs
        summary["group_diffs_count"] = len(diffs)
    return summary, plan


def run(out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-quant-feasibility-offline-v1",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device_calls": 0,
        "toolkit": "rknn3-toolkit 1.2.0 (tmp/rknn120site)",
        "shapes": {k: list(v) for k, v in SHAPES.items()},
        "variants": list(VARIANTS),
        "ok": False,
    }
    try:
        matrix = {}
        artifacts = {}
        trace_plans = {}
        for shape_name, (rows, k, n) in SHAPES.items():
            onnx_path = out / f"{shape_name}.onnx"
            _make_onnx(onnx_path, rows, k, n, seed=7 if shape_name.startswith("up") else 8)
            ds = _make_calib(out, shape_name, rows, k)
            matrix[shape_name] = {}
            for vname, (cfg, do_quant) in VARIANTS.items():
                tag = f"{shape_name}_{vname}"
                comp = _compile(out, onnx_path, tag, cfg, do_quant, ds if do_quant else None)
                info = _inspect(comp["rknn"], comp["weight"])
                info["compile_wall_s"] = comp["compile_wall_s"]
                info["onnx_sha256"] = _sha_file(onnx_path)
                matrix[shape_name][vname] = info
                artifacts[tag] = {"rknn": comp["rknn"].name, "weight": comp["weight"].name}
                print(f"[quant] {tag}: weight_payload={info['task_weight_payload_bytes']} "
                      f"io={[x['qtype'] for x in info['io']]}", flush=True)
                if shape_name == "up_gate_8x2048x512":
                    ref = (trace_plans.get("up_gate_8x2048x512_fp16")
                           if vname != "fp16" else None)
                    # for fp16 we only produce the reference plan here
                    if vname == "fp16":
                        summary, plan = _trace_prefix_diff(comp["rknn"], out, None)
                        trace_plans[f"{shape_name}_{vname}"] = plan
                    else:
                        summary, plan = _trace_prefix_diff(
                            comp["rknn"], out, trace_plans.get("up_gate_8x2048x512_fp16"))
                    matrix[shape_name][vname]["prefix_trace"] = summary
        # Projected one-expert (3 matrices) and layer/3-layer footprints.
        projections = {}
        up = matrix["up_gate_8x2048x512"]
        down = matrix["down_8x512x2048"]
        for vname in VARIANTS:
            up_bytes = int(up[vname]["task_weight_payload_bytes"])
            down_bytes = int(down[vname]["task_weight_payload_bytes"])
            expert_bytes = 2 * up_bytes + down_bytes
            layer_256 = 256 * expert_bytes
            three_layers = 3 * layer_256
            projections[vname] = {
                "up_gate_weight_payload_bytes": up_bytes,
                "down_weight_payload_bytes": down_bytes,
                "expert_3_matrices_bytes": expert_bytes,
                "expert_3_matrices_mib": round(expert_bytes / 1048576.0, 3),
                "pct_of_fp16_expert": None,
                "layer_256_experts_mib": round(layer_256 / 1048576.0, 3),
                "three_layers_768_experts_mib": round(three_layers / 1048576.0, 3),
                "three_layers_768_experts_gib": round(three_layers / 1073741824.0, 3),
                "pct_of_decoded_heap_5051p8mib": round(
                    100.0 * (three_layers / 1048576.0) / HEAP_TOTAL_DECODED_MIB, 2),
                "approx_max_layers_in_heap_no_overhead": int(
                    HEAP_TOTAL_DECODED_MIB // (layer_256 / 1048576.0)),
            }
        fp16_expert = projections["fp16"]["expert_3_matrices_bytes"]
        for v in projections.values():
            v["pct_of_fp16_expert"] = round(100.0 * v["expert_3_matrices_bytes"] / fp16_expert, 2)
        result["matrix"] = matrix
        result["projections"] = projections
        result["artifacts"] = artifacts
        result["scope"] = ("offline toolkit compile only; no device execution, no numerical "
                           "accuracy validation, no self-generated container/plan, no Layer2 "
                           "weight download")
        result["ok"] = True
    except BaseException as exc:
        import traceback
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["ok"] = False
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"ok": result["ok"],
                      "projections": {k: {kk: v[kk] for kk in (
                          "expert_3_matrices_mib", "pct_of_fp16_expert",
                          "three_layers_768_experts_mib",
                          "approx_max_layers_in_heap_no_overhead")}
                          for k, v in result.get("projections", {}).items()}},
                     indent=2))
    return 0 if result["ok"] else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    return run(a.out_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
