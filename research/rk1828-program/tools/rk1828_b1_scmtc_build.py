#!/usr/bin/env python3
"""Build the B1 single-core two-Task carrier from the C-160 single-Task assets.

Scope: offline only.  This tool reuses the already-validated E43 RV32 command image and
the C-160 single-Task FBS layout.  It creates *new* FBS metadata for two independent Tasks
on the same logical core (plan_core/allocation core 0, Header npu=1, npu_per_vrv=1):

  * Task0: input-a + variant weight + output0 (variant ONNX reference)
  * Task1: input-b + original weight + output1 (original ONNX reference)

Both command segments are independent copies of the C-160/E43 NNRV command image.  The
tool does not run a device, change the core-mask mechanism, add markers, or touch Q1.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rk1828_min_container as mc
import rk1828_build_multicore_shell as shell
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: str | Path) -> str:
    return sha_bytes(Path(path).read_bytes())


def load(path: str | Path) -> tuple[bytes, dict, dict, dict]:
    data = Path(path).read_bytes()
    layout = mc.top_layout_parse(data)
    header = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    submodel = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, layout["sub_fbs_offset"])))
    return data, layout, header, submodel


def _rename_tensor(t: dict, name: str, connect: str, plan_core: int = 0) -> dict:
    t = copy.deepcopy(t)
    t["name"] = name
    t["connect"] = connect
    t["plan_core"] = plan_core
    return t


def make_fbs(header0: dict, submodel0: dict,
             task1_weight_offset: int | None = None) -> tuple[dict, dict, list[dict]]:
    if int(header0["hardware"]["npu"]) != 1:
        raise SystemExit("source carrier is not Header npu=1")
    if int(submodel0["npu_per_vrv"]) != 1:
        raise SystemExit("source carrier is not npu_per_vrv=1")
    s0 = submodel0["compute_graphs"][0]
    if len(s0["tasks"]) != 1:
        raise SystemExit("source carrier must have exactly one Task")

    t_src = s0["tensors"]
    by_cat = {}
    for idx, t in enumerate(t_src):
        by_cat.setdefault(int(t["category"]), []).append((idx, t))
    if 1 not in by_cat or 2 not in by_cat or 7 not in by_cat:
        raise SystemExit("source tensor categories input/output/internal missing")
    input_src = by_cat[1][0][1]
    output_src = by_cat[2][0][1]
    internal_src = by_cat[7][0][1]

    # Two independent graph inputs, two independent graph outputs and two per-Task internal
    # regions.  Names are unique and the graph index vectors below are the sole binding.
    tensors = [
        _rename_tensor(input_src, "input0", "input0", 0),
        _rename_tensor(output_src, "output0", "output0", 0),
        _rename_tensor(internal_src, "task_sub_0_internal", "", 0),
        _rename_tensor(input_src, "input1", "input1", 0),
        _rename_tensor(output_src, "output1", "output1", 0),
        _rename_tensor(internal_src, "task_sub_1_internal", "", 0),
    ]

    hdr = copy.deepcopy(header0)
    hdr["hardware"] = {"target": "p1", "vrv": 1, "npu": 1}
    io = hdr["io_configs"][0]
    io["inputs"] = [copy.deepcopy(tensors[0]), copy.deepcopy(tensors[3])]
    io["outputs"] = [copy.deepcopy(tensors[1]), copy.deepcopy(tensors[4])]
    for t in io["inputs"] + io["outputs"]:
        t["plan_core"] = 0

    task_src = copy.deepcopy(s0["tasks"][0])
    cmd_size = int(task_src["memory_info"]["cmd_size"])
    if cmd_size != int(task_src["commands"][0][1]):
        raise SystemExit("source Task command sizes disagree")
    internal = int(task_src["memory_info"]["internal"])
    weight_total = int(task_src["memory_info"]["weight"])
    if len(task_src["weights"]) != 1:
        raise SystemExit("source Task must have one weight region")

    def task(name: str, cmd_ofs: int, input_idx: int, output_idx: int, internal_idx: int) -> dict:
        t = copy.deepcopy(task_src)
        t["id"] = 0                    # C-169 proven same-core convention: id == graph id
        t["type"] = 0
        t["plan_core"] = 0
        t["name"] = name
        t["inputs"] = [input_idx]
        t["outputs"] = [output_idx]
        t["internals"] = [internal_idx]
        t["commands"] = [[cmd_ofs, cmd_size]]
        t["weights"] = copy.deepcopy(task_src["weights"])
        t["memory_info"] = copy.deepcopy(task_src["memory_info"])
        t["memory_info"]["cmd_ofs"] = cmd_ofs
        t["memory_info"]["cmd_size"] = cmd_size
        return t

    tasks = [
        task("task_sub_0_segment_0", 0, 0, 1, 2),
        task("task_sub_1_segment_0", cmd_size, 3, 4, 5),
    ]
    if task1_weight_offset is not None:
        # Same-core weight regions live in one per-core weight buffer.  The proven
        # C-169 carrier used local [512,9728] for both Tasks, which is fine for marker
        # diagnostics but aliases the weight payload when distinct weights are required.
        # The R1 device fingerprint (Task1 == variant weight on input-b) identified this
        # exact alias; R2 moves only Task1's weight region to the second 10240-byte slot.
        tasks[1]["weights"][0][0] = int(task1_weight_offset)
    alloc = {
        "cmd": 2 * cmd_size,
        "internal": 2 * internal,
        "weight": 2 * weight_total,
        "kv": 0,
        "total": 2 * cmd_size + 2 * internal + 2 * weight_total,
        "core": 0,
    }
    sm = {
        "vrv_id": int(submodel0["vrv_id"]),
        "npu_per_vrv": 1,
        "inference_mode": int(submodel0["inference_mode"]),
        "command_size": 2 * cmd_size,
        "internal_size": 2 * internal,
        "weight_size": 2 * weight_total,
        "kvcache_size": 0,
        "compute_graphs": [{
            "mode": 0,
            "inputs": [0, 3],
            "outputs": [1, 4],
            "tensors": tensors,
            "tasks": tasks,
            "allocs": [alloc],
        }],
        # One shape combination with one shape entry per graph input.
        "input_shape_infos": [copy.deepcopy(submodel0["input_shape_infos"][0][0:1]) * 2],
    }
    sm["input_shape_infos"] = [[
        copy.deepcopy(sm["input_shape_infos"][0][0]),
        copy.deepcopy(sm["input_shape_infos"][0][1]),
    ]]
    return hdr, sm, tensors


def validate_built(header: dict, submodel: dict, cmd_size: int, segment_sha: str,
                   cmd_segments: list[bytes], w0: bytes, w1: bytes,
                   weight_built: bytes, task1_weight_offset: int | None = None) -> dict:
    s = submodel["compute_graphs"][0]
    tasks = s["tasks"]
    tensors = s["tensors"]
    checks = {}
    checks["header_npu_1"] = int(header["hardware"]["npu"]) == 1
    checks["npu_per_vrv_1"] = int(submodel["npu_per_vrv"]) == 1
    checks["task_count_2"] = len(tasks) == 2
    checks["alloc_count_1"] = len(s["allocs"]) == 1
    checks["alloc_core_0"] = [int(a["core"]) for a in s["allocs"]] == [0]
    checks["task_plan_cores_0"] = [int(t["plan_core"]) for t in tasks] == [0, 0]
    checks["all_io_plan_core_0"] = all(int(t["plan_core"]) == 0
                                       for t in tensors if int(t["category"]) in (1, 2, 7))
    checks["graph_inputs_2"] = s["inputs"] == [0, 3]
    checks["graph_outputs_2"] = s["outputs"] == [1, 4]
    checks["header_inputs_2"] = len(header["io_configs"][0]["inputs"]) == 2
    checks["header_outputs_2"] = len(header["io_configs"][0]["outputs"]) == 2
    checks["input_names_unique"] = len({t["name"] for t in tensors if int(t["category"]) == 1}) == 2
    checks["output_names_unique"] = len({t["name"] for t in tensors if int(t["category"]) == 2}) == 2
    checks["internal_names_unique"] = len({t["name"] for t in tensors if int(t["category"]) == 7}) == 2
    checks["task_names_unique"] = len({t["name"] for t in tasks}) == 2
    checks["task_outputs_distinct"] = tasks[0]["outputs"] != tasks[1]["outputs"]
    checks["task_inputs_distinct"] = tasks[0]["inputs"] != tasks[1]["inputs"]
    checks["task_internals_distinct"] = tasks[0]["internals"] != tasks[1]["internals"]
    c0, c1 = tasks[0]["commands"][0], tasks[1]["commands"][0]
    checks["command_ranges_nonoverlap"] = int(c0[0]) + int(c0[1]) <= int(c1[0])
    checks["command_ranges_contiguous"] = [list(map(int, c0)), list(map(int, c1))] == [[0, cmd_size], [cmd_size, cmd_size]]
    checks["command_size_sum"] = sum(int(t["commands"][0][1]) for t in tasks) == int(submodel["command_size"])
    checks["internal_size_sum"] = sum(int(t["memory_info"]["internal"]) for t in tasks) == int(submodel["internal_size"])
    checks["weight_size_sum"] = sum(int(t["memory_info"]["weight"]) for t in tasks) == int(submodel["weight_size"])
    checks["cmd_ofs_match"] = [int(t["memory_info"]["cmd_ofs"]) for t in tasks] == [0, cmd_size]
    checks["segment_count_2"] = len(cmd_segments) == 2
    checks["segment_sha_match"] = all(sha_bytes(x) == segment_sha for x in cmd_segments)
    checks["weight_stream_concat"] = weight_built == w0 + w1
    if task1_weight_offset is None:
        checks["task0_weight_local"] = tasks[0]["weights"] == tasks[1]["weights"]
    else:
        checks["task0_weight_region"] = tasks[0]["weights"] == [[512, len(w0) - 512]]
        checks["task1_weight_region_fixed"] = tasks[1]["weights"] == [[int(task1_weight_offset), len(w1) - 512]]
        checks["task1_weight_region_in_stream"] = int(task1_weight_offset) + len(w1) - 512 <= len(weight_built)
    return {"ok": all(checks.values()), "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-model", required=True)
    ap.add_argument("--single-weight", required=True,
                    help="variant weight used by Task0; Task0 source provenance")
    ap.add_argument("--task1-weight", required=True,
                    help="original weight used by Task1")
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-weight", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--descriptor-dir", required=True)
    ap.add_argument("--task1-weight-offset", type=lambda x: int(x, 0), default=None,
                    help="absolute offset of Task1's weight region in the same-core weight buffer; "
                         "omit for the R1 local-offset control")
    a = ap.parse_args()

    data0, layout0, header0, submodel0 = load(a.single_model)
    cmd_size = int(layout0["command_size"])
    segment = data0[layout0["network_offset"]:layout0["network_offset"] + cmd_size]
    segment_sha = sha_bytes(segment)
    w0 = Path(a.single_weight).read_bytes()
    w1 = Path(a.task1_weight).read_bytes()

    hdr, sm, tensors = make_fbs(header0, submodel0, a.task1_weight_offset)
    hfbs = shell.build_header(hdr)
    sfbs = shell.build_submodel(sm)
    command = segment + segment
    weight = w0 + w1
    model, layout = mc.make_container(hfbs, sfbs, command,
                                      header_fbs_size=2048, sub_fbs_size=4096)
    Path(a.out_model).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_weight).write_bytes(weight)
    Path(a.out_model).write_bytes(model)

    data1 = Path(a.out_model).read_bytes()
    layout1 = mc.top_layout_parse(data1)
    h1 = normalize_bytes(mc.dump_header(Header.GetRootAs(data1, 0x50)))
    s1 = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data1, layout1["sub_fbs_offset"])))
    built_cmd = data1[layout1["network_offset"]:layout1["network_offset"] + layout1["command_size"]]
    segs = [built_cmd[i * cmd_size:(i + 1) * cmd_size] for i in range(2)]
    val = validate_built(h1, s1, cmd_size, segment_sha, segs, w0, w1, weight,
                         a.task1_weight_offset)
    if not val["ok"]:
        raise SystemExit("built model failed structural validation: %r" % val)

    s = s1["compute_graphs"][0]
    desc_dir = Path(a.descriptor_dir)
    desc_dir.mkdir(parents=True, exist_ok=True)
    for i, task in enumerate(s["tasks"]):
        (desc_dir / ("task%d-descriptor.json" % i)).write_text(
            json.dumps({"task_index": i, "descriptor": task,
                        "input_tensor": s["tensors"][task["inputs"][0]],
                        "output_tensor": s["tensors"][task["outputs"][0]],
                        "internal_tensor": s["tensors"][task["internals"][0]],
                        "command_region": task["commands"][0],
                        "weight_region": task["weights"][0]}, indent=1) + "\n")
        c0, c1 = task["commands"][0]
        (desc_dir / ("task%d-command.bin" % i)).write_bytes(
            built_cmd[int(c0):int(c0) + int(c1)])

    rec = {
        "schema": "rk1828-b1-scmtc-build/v1",
        "offline_only": True,
        "device_calls": 0,
        "single_core": True,
        "same_logical_core": 0,
        "core_mask_for_run": "0x2",
        "source": {
            "single_model": {"path": str(Path(a.single_model).resolve()),
                             "sha256": sha_file(a.single_model),
                             "layout": layout0},
            "single_weight": {"path": str(Path(a.single_weight).resolve()),
                              "sha256": sha_file(a.single_weight), "bytes": len(w0)},
            "task1_weight": {"path": str(Path(a.task1_weight).resolve()),
                             "sha256": sha_file(a.task1_weight), "bytes": len(w1)},
        },
        "outputs": {
            "model": {"path": str(Path(a.out_model).resolve()),
                      "sha256": sha_file(a.out_model), "bytes": len(model),
                      "layout": layout1},
            "weight": {"path": str(Path(a.out_weight).resolve()),
                       "sha256": sha_file(a.out_weight), "bytes": len(weight)},
        },
        "command": {
            "segment_bytes": cmd_size,
            "segment_sha256": segment_sha,
            "total_bytes": len(command),
            "task_command_ranges": [t["commands"] for t in s["tasks"]],
            "task_command_offsets": [t["memory_info"]["cmd_ofs"] for t in s["tasks"]],
            "both_segments_exact_c160": True,
        },
        "weights": {
            "task0_source": "single_weight/variant",
            "task1_source": "task1_weight/original",
            "task_weight_regions": [t["weights"] for t in s["tasks"]],
            "same_core_absolute_offsets": a.task1_weight_offset is not None,
            "task1_weight_offset": a.task1_weight_offset,
            "stream_sha256": sha_file(a.out_weight),
        },
        "header": h1,
        "submodel": s1,
        "task_descriptors": s["tasks"],
        "validation": val,
        "comparison_bindings": {
            "task0": {"input": "input-a.npy", "output": "output0",
                      "reference": "reference-a-variant.npy"},
            "task1": {"input": "input-b.npy", "output": "output1",
                      "reference": "reference-b.npy"},
        },
        "scope": {
            "proves": "offline construction of two independent same-core Task descriptors/commands with distinct inputs, weights and outputs",
            "does_not_prove": ["device execution", "per-task hardware completion",
                               "numeric correctness", "repeatability", "M2", "M3"],
        },
    }
    Path(a.out_json).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({
        "status": "PASS",
        "model": rec["outputs"]["model"],
        "weight": rec["outputs"]["weight"],
        "task_cores": [t["plan_core"] for t in s["tasks"]],
        "command_ranges": rec["command"]["task_command_ranges"],
        "task0_descriptor": str(desc_dir / "task0-descriptor.json"),
        "task1_descriptor": str(desc_dir / "task1-descriptor.json"),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
