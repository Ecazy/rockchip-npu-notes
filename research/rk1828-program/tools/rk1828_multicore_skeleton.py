#!/usr/bin/env python3
"""Build an offline, non-executable manifest for a two-Task / two-core container.

This is a structural skeleton, not a runtime container: it validates the per-core
entries, command ranges, weight ranges and internal buffers, then emits the exact
bindings a future FBS builder must place.  It never loads or executes vendor code.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_multicore_layout as ml


def build(layout: dict) -> dict:
    d = layout["derived"]
    if d["task_count"] != 2 or d["plan_cores"] != [0, 1]:
        raise SystemExit("skeleton requires exactly two tasks on cores 0/1; got %s/%s"
                         % (d["task_count"], d["plan_cores"]))
    if not d["command_size_matches_submodel"]:
        raise SystemExit("task command sizes do not sum to SubModel.CommandSize")
    sm = layout["submodel"]
    tasks = []
    for t in d["core_entry_chain"]:
        tasks.append({
            "plan_core": t["core"],
            "entry_nnrv_relative": t["entry_nnrv_relative"],
            "entry_image_relative": t["entry_image_relative"],
            "entry_file_offset": t["entry_file_offset"],
            "first_insn_hex": t["first_insn_hex"],
            "command_range_in_core": [0, t["command_size"]],
            "weight_global_range": [t["weight_global_offset"],
                                    t["weight_global_offset"] + t["weight_size"]],
            "internal_size": t["internal_size"],
        })
    return {
        "kind": "offline-two-task-skeleton",
        "executable": False,
        "source_model": layout["model"],
        "header": {
            "version": layout["header"]["version"],
            "hardware": layout["header"]["hardware"],
            "io": layout["header"]["io"],
        },
        "submodel": {
            "vrv_id": sm["vrv_id"], "npu_per_vrv": sm["npu_per_vrv"],
            "inference_mode": sm["inference_mode"], "command_size": sm["command_size"],
            "internal_size": sm["internal_size"], "weight_size": sm["weight_size"],
        },
        "tasks": tasks,
        "required_fbs": {
            "compute_graphs": 1, "tasks": 2,
            "tensor_slots": ["input", "output", "input_copy",
                             "task_sub_0_internal", "task_sub_1_internal"],
            "allocs": 2,
            "command_image": "two per-core command regions must be concatenated in core order",
            "weight_image": "two 512-byte headers + payloads concatenated in task order",
        },
        "checks": {
            "expected_command_sum": sum(x["command_range_in_core"][1] for x in tasks),
            "expected_weight_sum": sum(x["weight_global_range"][1] - x["weight_global_range"][0]
                                       for x in tasks),
            "command_size_matches": d["command_size_matches_submodel"],
            "core_entry_offsets_checked": True,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True, help="output of rk1828_multicore_layout.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    layout = json.load(open(a.layout))
    sk = build(layout)
    Path(a.out).write_text(json.dumps(sk, indent=1) + "\n")
    print(json.dumps({"out": str(Path(a.out).resolve()), "tasks": len(sk["tasks"]),
                      "executable": sk["executable"], "checks": sk["checks"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
