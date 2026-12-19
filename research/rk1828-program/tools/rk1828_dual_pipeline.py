#!/usr/bin/env python3
"""Compose two identical own pipelines using the verified C-200 local-I/O layout.

Offline only. This preserves two runtime-dispatched RV32 programs, each with its
own input/output/workspace. It does not create a cross-Core supervisor ABI.
"""
import argparse
import copy
import json
from pathlib import Path

from rk1828_pipeline import carrier, shell, container, PipelinePlan, pin
from rk1828_pipeline_run import verify_pins


def metadata(header, submodel, pipeline_header, pipeline_submodel):
    header, submodel = copy.deepcopy(header), copy.deepcopy(submodel)
    graph = submodel["compute_graphs"][0]
    if header["hardware"]["npu"] != 2 or submodel["npu_per_vrv"] != 2:
        raise ValueError("source must declare two C-200 Core resources")
    tasks = graph["tasks"]
    if len(tasks) != 2 or [task["plan_core"] for task in tasks] != [0, 1]:
        raise ValueError("source must have Task plan_core0/1")
    if ([task["inputs"] for task in tasks] != [[0], [0]] or
        [task["outputs"] for task in tasks] != [[1], [1]] or
        [task["internals"] for task in tasks] != [[2], [5]]):
        raise ValueError("source is not the verified local-I/O/global-internal layout")
    if [tensor["category"] for tensor in graph["tensors"]] != [1, 2, 7, 1, 2, 7]:
        raise ValueError("source tensor ordering differs from C-200")
    if [tensor["plan_core"] for tensor in graph["tensors"]] != [0, 0, 0, 1, 1, 1]:
        raise ValueError("source tensor Core declarations differ from C-200")
    if ([a["core"] for a in graph["allocs"]] != [0, 1] or
        len(header["io_configs"][0]["inputs"]) != 2 or len(header["io_configs"][0]["outputs"]) != 2):
        raise ValueError("source allocation/header I/O layout differs")
    pg = pipeline_submodel["compute_graphs"][0]
    if pipeline_header["hardware"]["npu"] != 1 or len(pg["tasks"]) != 1:
        raise ValueError("pipeline must be one Core and one Task")
    source_task = pg["tasks"][0]
    output = pipeline_header["io_configs"][0]["outputs"][0]
    stages = output["shape"][1] // 16
    plan = PipelinePlan(stages, "diagnostic")
    if output["shape"] != [1, stages * 16, 20, 14] or output["plan_size"] != plan.capacity:
        raise ValueError("pipeline output is not the E43 PIPE layout")
    command_bytes = source_task["memory_info"]["cmd_size"]
    if any(task["commands"] != [[0, command_bytes]] for task in tasks):
        raise ValueError("source per-Core command regions must match pipeline capacity")
    fields = ("type", "layout", "shape", "orig", "stride", "plan_size", "qtype", "qmethod",
              "scale", "zp", "max", "min", "surf_align", "stride_align", "memtype")
    for core, task in enumerate(tasks):
        for tensor in (header["io_configs"][0]["outputs"][core], graph["tensors"][1 + core * 3]):
            tensor.update({key: copy.deepcopy(output[key]) for key in fields})
        graph["tensors"][2 + core * 3]["plan_size"] = source_task["memory_info"]["internal"]
        task["memory_info"] = copy.deepcopy(source_task["memory_info"])
        task["commands"] = [[0, command_bytes]]
        task["weights"] = copy.deepcopy(source_task["weights"])
        allocation = graph["allocs"][core]
        allocation.update(cmd=command_bytes, internal=task["memory_info"]["internal"],
                          weight=task["memory_info"]["weight"], kv=0)
        allocation["total"] = sum(allocation[key] for key in ("cmd", "internal", "weight", "kv"))
    for total, key in [("command_size", "cmd"), ("internal_size", "internal"), ("weight_size", "weight")]:
        submodel[total] = sum(allocation[key] for allocation in graph["allocs"])
    return header, submodel


def compose(source_model, pipeline_build):
    build = json.loads(Path(pipeline_build).read_text())
    verify_pins(build)
    if build["completion"] != "diagnostic":
        raise ValueError("dual pipeline composition currently requires explicit diagnostic completion")
    _, _, header, submodel = carrier.load(source_model)
    data, layout, ph, ps = carrier.load(build["outputs"]["model.rknn"]["path"])
    command = Path(build["outputs"]["command.bin"]["path"]).read_bytes()
    weight = Path(build["outputs"]["model.weight"]["path"]).read_bytes()
    if data[layout["network_offset"]:] != command or len(weight) != 10240 * build["stages"]:
        raise ValueError("pipeline final command/weight bytes differ from its build")
    hd, sm = metadata(header, submodel, ph, ps)
    model, _ = container.make_container(shell.build_header(hd), shell.build_submodel(sm), command + command,
                                        header_fbs_size=2048, sub_fbs_size=4096)
    return model, weight + weight, dict(stages=build["stages"], header=hd, submodel=sm,
        per_Core_command_exact=True, per_Core_weights_exact=True, source=pin(source_model),
        pipeline_build=pin(pipeline_build), offline_only=True, device_calls=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--pipeline-build", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("output directory must be absent or empty")
    model, weights, report = compose(args.source_model, args.pipeline_build)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "model.rknn").write_bytes(model)
    (args.out_dir / "model.weight").write_bytes(weights)
    data, layout, header, submodel = carrier.load(args.out_dir / "model.rknn")
    if header != report["header"] or submodel != report["submodel"]:
        raise ValueError("final model metadata roundtrip mismatch")
    source = json.loads(Path(args.pipeline_build).read_text())
    command = Path(source["outputs"]["command.bin"]["path"]).read_bytes()
    if data[layout["network_offset"]:] != command * 2:
        raise ValueError("final model command roundtrip mismatch")
    report.update(model=pin(args.out_dir / "model.rknn"), weight=pin(args.out_dir / "model.weight"), builder=pin(__file__))
    (args.out_dir / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="OFFLINE_PASS", tasks=2, stages_each=report["stages"], device_calls=0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
