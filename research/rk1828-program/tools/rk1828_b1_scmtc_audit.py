#!/usr/bin/env python3
"""Offline pre-freeze audit for the B1 same-core two-Task carrier.

This is deliberately narrower than a runtime audit: it verifies the constructed FBS,
the two independent command regions, exact command provenance, weight/input/reference
bindings and the pre-registered structural conditions.  Device execution is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rk1828_min_container as mc
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel


def sha(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(path: str | Path):
    data = Path(path).read_bytes()
    layout = mc.top_layout_parse(data)
    h = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    s = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, layout["sub_fbs_offset"])))
    return data, layout, h, s


def check(ok, detail, **extra):
    return {"status": "pass" if ok else "fail", "detail": detail, **extra}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--reference-check-task0", required=True)
    ap.add_argument("--reference-check-task1", required=True)
    ap.add_argument("--source-command-model", required=True)
    ap.add_argument("--expected-core-mask", default="0x2")
    ap.add_argument("--expected-task1-weight-offset", type=lambda x: int(x, 0), default=None)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()

    build = json.loads(Path(a.build).read_text())
    prov = json.loads(Path(a.provenance).read_text())
    rc0 = json.loads(Path(a.reference_check_task0).read_text())
    rc1 = json.loads(Path(a.reference_check_task1).read_text())
    data, layout, h, s = load(a.model)
    sdata, slayout, sh, ss = load(a.source_command_model)
    source_cmd = sdata[slayout["network_offset"]:slayout["network_offset"] + slayout["command_size"]]
    built_cmd = data[layout["network_offset"]:layout["network_offset"] + layout["command_size"]]
    cg = s["compute_graphs"][0]
    tasks = cg["tasks"]
    tensors = cg["tensors"]
    checks = {}

    checks["model_hash"] = check(
        build["outputs"]["model"]["sha256"] == sha(a.model),
        "model bytes match the build record",
        declared=build["outputs"]["model"]["sha256"], actual=sha(a.model))
    checks["weight_hash"] = check(
        build["outputs"]["weight"]["sha256"] == sha(a.weight),
        "weight stream matches the build record",
        declared=build["outputs"]["weight"]["sha256"], actual=sha(a.weight))
    checks["source_hash_pins"] = check(
        all(build["source"][k]["sha256"] == sha(build["source"][k]["path"])
            for k in ("single_model", "single_weight", "task1_weight")),
        "all source assets still match their build pins")

    checks["header_single_core"] = check(
        int(h["hardware"]["npu"]) == 1 and int(s["npu_per_vrv"]) == 1,
        "Header npu=1 and npu_per_vrv=1", header_npu=h["hardware"]["npu"],
        npu_per_vrv=s["npu_per_vrv"])
    checks["two_tasks_same_core"] = check(
        len(tasks) == 2 and [int(t["plan_core"]) for t in tasks] == [0, 0]
        and [int(x["core"]) for x in cg["allocs"]] == [0],
        "exactly two Tasks, both plan_core 0, one allocation on core 0",
        task_plan_cores=[t["plan_core"] for t in tasks],
        allocation_cores=[x["core"] for x in cg["allocs"]])
    checks["io_plan_core"] = check(
        all(int(t["plan_core"]) == 0 for t in tensors if int(t["category"]) in (1, 2, 7)),
        "all graph input/output/internal tensors have plan_core 0")
    checks["independent_tensor_bindings"] = check(
        tasks[0]["inputs"] != tasks[1]["inputs"]
        and tasks[0]["outputs"] != tasks[1]["outputs"]
        and tasks[0]["internals"] != tasks[1]["internals"]
        and len({t["name"] for t in tensors if int(t["category"]) == 1}) == 2
        and len({t["name"] for t in tensors if int(t["category"]) == 2}) == 2
        and len({t["name"] for t in tensors if int(t["category"]) == 7}) == 2,
        "inputs, outputs and internal regions are distinct and uniquely named")
    checks["header_io_counts"] = check(
        len(h["io_configs"][0]["inputs"]) == 2 and len(h["io_configs"][0]["outputs"]) == 2,
        "Header exports two inputs and two outputs",
        inputs=[t["name"] for t in h["io_configs"][0]["inputs"]],
        outputs=[t["name"] for t in h["io_configs"][0]["outputs"]])

    cmd_size = int(build["command"]["segment_bytes"])
    c0, c1 = tasks[0]["commands"][0], tasks[1]["commands"][0]
    checks["command_ranges"] = check(
        [list(map(int, c0)), list(map(int, c1))] == [[0, cmd_size], [cmd_size, cmd_size]]
        and [int(t["memory_info"]["cmd_ofs"]) for t in tasks] == [0, cmd_size]
        and sum(int(t["commands"][0][1]) for t in tasks) == int(s["command_size"]),
        "Task command regions are non-overlapping, contiguous and sum to CommandSize",
        ranges=[c0, c1], cmd_ofs=[t["memory_info"]["cmd_ofs"] for t in tasks],
        command_size=s["command_size"])
    segs = [built_cmd[i * cmd_size:(i + 1) * cmd_size] for i in range(2)]
    src_sha = hashlib.sha256(source_cmd).hexdigest()
    checks["command_segments_exact_source"] = check(
        len(built_cmd) == 2 * cmd_size
        and all(hashlib.sha256(x).hexdigest() == src_sha for x in segs),
        "both independent command segments are byte-identical to the C-160/E43 command",
        source_command_sha256=src_sha,
        candidate_segment_sha256=[hashlib.sha256(x).hexdigest() for x in segs])

    checks["weight_stream_split"] = check(
        Path(a.weight).read_bytes()
        == Path(build["source"]["single_weight"]["path"]).read_bytes()
           + Path(build["source"]["task1_weight"]["path"]).read_bytes(),
        "weight file is task0 variant weight followed by task1 original weight")
    tw0, tw1 = tasks[0]["weights"], tasks[1]["weights"]
    if a.expected_task1_weight_offset is None:
        weight_regions_ok = (tw0 == tw1 and
                             int(s["weight_size"]) == 2 * int(tasks[0]["memory_info"]["weight"]))
        weight_region_detail = "both Tasks use identical local weight regions (R1 alias control)"
    else:
        expected_one = [[int(a.expected_task1_weight_offset), int(tasks[1]["memory_info"]["weight"]) - 512]]
        weight_regions_ok = (tw0 == [[512, int(tasks[0]["memory_info"]["weight"]) - 512]]
                             and tw1 == expected_one
                             and int(s["weight_size"]) == 2 * int(tasks[0]["memory_info"]["weight"])
                             and int(a.expected_task1_weight_offset) + expected_one[0][1]
                                 <= Path(a.weight).stat().st_size)
        weight_region_detail = ("Task1 weight region uses an explicit same-core absolute offset "
                                "into the combined weight buffer")
    checks["weight_regions"] = check(
        weight_regions_ok, weight_region_detail,
        regions=[tw0, tw1], expected_task1_weight_offset=a.expected_task1_weight_offset,
        weight_size=s["weight_size"], weight_bytes=Path(a.weight).stat().st_size)

    checks["provenance_record"] = check(
        prov.get("status") == "PASS" and len(prov.get("segments", [])) == 2
        and all(x.get("exact_reemission", {}).get("status") == "pass"
                and x.get("source_program_match") is True
                and x.get("vendor_program_copy") is False
                for x in prov.get("segments", [])),
        "per-segment exact re-emission, source match, no vendor copy",
        provenance_status=prov.get("status"), problems=prov.get("problems", []))
    checks["reference_task0"] = check(
        rc0.get("status") == "PASS" and rc0.get("check", {}).get("exact_match") is True,
        "Task0 ONNX CPU reference matches archived reference-a-variant",
        budget=rc0.get("check", {}).get("budget_refmax_over_256"))
    checks["reference_task1"] = check(
        rc1.get("status") == "PASS" and rc1.get("check", {}).get("exact_match") is True,
        "Task1 ONNX CPU reference matches archived reference-b",
        budget=rc1.get("check", {}).get("budget_refmax_over_256"))
    checks["references_distinct"] = check(
        rc0["archived_reference"]["sha256"] != rc1["archived_reference"]["sha256"],
        "the two Task references are independent and distinct",
        ref0=rc0["archived_reference"]["sha256"], ref1=rc1["archived_reference"]["sha256"])
    try:
        import numpy as np
        a0 = np.load(rc0["archived_reference"]["path"]).astype("float32")
        a1 = np.load(rc1["archived_reference"]["path"]).astype("float32")
        cross = float(np.max(np.abs(a0 - a1))) if a0.size else 0.0
        refs_cross_ok = a0.shape == a1.shape and cross > 0.006397332530468702
    except Exception as exc:
        cross, refs_cross_ok = None, False
    checks["references_cross_distinct"] = check(
        refs_cross_ok, "references differ by more than the per-output budget",
        cross_max_abs=cross)

    failed = [k for k, v in checks.items() if v["status"] != "pass"]
    rec = {
        "schema": "rk1828-b1-scmtc-audit/v1",
        "status": "PASS" if not failed else "FAIL",
        "tool": {"path": str(Path(__file__).resolve()), "sha256": sha(__file__)},
        "inputs": {k: str(Path(getattr(a, k)).resolve()) for k in
                   ("model", "weight", "build", "provenance",
                    "reference_check_task0", "reference_check_task1",
                    "source_command_model")},
        "core_mask_expected": a.expected_core_mask,
        "expected_task1_weight_offset": a.expected_task1_weight_offset,
        "checks": checks,
        "failed_checks": failed,
        "model": {"path": str(Path(a.model).resolve()), "sha256": sha(a.model),
                  "bytes": len(data), "layout": layout},
        "weight": {"path": str(Path(a.weight).resolve()), "sha256": sha(a.weight),
                   "bytes": Path(a.weight).stat().st_size},
        "descriptors": {
            "task0": tasks[0], "task1": tasks[1],
            "task0_input": tensors[tasks[0]["inputs"][0]],
            "task0_output": tensors[tasks[0]["outputs"][0]],
            "task1_input": tensors[tasks[1]["inputs"][0]],
            "task1_output": tensors[tasks[1]["outputs"][0]],
        },
        "scope": {
            "proves": "offline same-core two-Task structure, independent descriptors, exact command provenance, independent inputs/weights/outputs/references",
            "does_not_prove": ["device execution", "per-task hardware completion",
                               "numeric PASS", "repeatability", "M2", "M3"],
        },
    }
    Path(a.json_out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"status": rec["status"], "failed_checks": failed,
                      "command_source_sha256": src_sha,
                      "task_plan_cores": [t["plan_core"] for t in tasks],
                      "outputs": [t["name"] for t in h["io_configs"][0]["outputs"]]}, indent=1))
    return 0 if rec["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
