#!/usr/bin/env python3
"""Inspect RKNN3 profile metadata offline; never loads a model onto a device.

PROFILE graphs and per-operator command regions are preparation evidence only.
They do not establish the runtime's No-profile branch condition, physical core
identity, or equivalence between layer-by-layer and fused execution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import rk1828_min_container as mc
from rknn.fbs.SubModel import SubModel


def inspect_model(path: str | Path) -> dict:
    path = Path(path).resolve()
    data = path.read_bytes()
    layout = mc.top_layout_parse(data)
    sub = SubModel.GetRootAs(data, layout["sub_fbs_offset"])
    graphs = []
    for gi in range(sub.ComputeGraphsLength()):
        graph = sub.ComputeGraphs(gi)
        allocations = []
        core_bases = {}
        cursor = 0
        for ai in range(graph.MemoryAllocationsLength()):
            allocation = graph.MemoryAllocations(ai)
            core = int(allocation.CoreIndex())
            if core in core_bases:
                raise ValueError("duplicate core allocation")
            size = int(allocation.CommandSize())
            core_bases[core] = (cursor, size)
            allocations.append({"core": core, "command_offset_candidate": cursor,
                                "command_size": size})
            cursor += size
        # This file mapping is only supported for the one-graph paired models.
        mapped = sub.ComputeGraphsLength() == 1 and cursor == sub.CommandSize()

        def region_info(region, core):
            offset, size = int(region.Offset()), int(region.Size())
            result = {"offset": offset, "size": size}
            if not mapped or core not in core_bases:
                result["file_mapping"] = "UNKNOWN"
                return result
            base, capacity = core_bases[core]
            if offset < 0 or size <= 0 or offset > capacity or size > capacity - offset:
                raise ValueError("region outside per-core command allocation")
            start = layout["network_offset"] + base + offset
            blob = data[start:start + size]
            if len(blob) != size:
                raise ValueError("truncated command region")
            result.update(file_offset=start, sha256=hashlib.sha256(blob).hexdigest(),
                          magic_hex=blob[:4].hex())
            if blob[:4] == b"NNRV" and len(blob) >= 28:
                result["entry_nnrv_relative"] = struct.unpack_from("<I", blob, 8)[0]
                result["exec_params_nnrv_relative"] = struct.unpack_from("<I", blob, 24)[0]
            return result

        tasks = []
        for ti in range(graph.TasksLength()):
            task = graph.Tasks(ti)
            operators = []
            for oi in range(task.OperatorsLength()):
                op = task.Operators(oi)
                regions = []
                for ci in range(op.CommandsLength()):
                    region = op.Commands(ci)
                    regions.append(region_info(region, int(task.PlanCoreId())))
                operators.append({
                    "index": oi, "id": op.Id(),
                    "name": (op.Name() or b"").decode("utf-8", "replace"),
                    "target": op.Target(), "type": op.Type(),
                    "commands": regions,
                })
            tasks.append({"index": ti, "id": task.Id(),
                          "name": (task.Name() or b"").decode("utf-8", "replace"),
                          "type": task.Type(),
                          "plan_core_id": task.PlanCoreId(),
                          "commands": [region_info(task.Commands(k), int(task.PlanCoreId()))
                                       for k in range(task.CommandsLength())],
                          "private_regions": [region_info(task.PrivateRknnRegion(k), int(task.PlanCoreId()))
                                              for k in range(task.PrivateRknnRegionLength())],
                          "operator_count": len(operators), "operators": operators})
        graphs.append({"index": gi, "execution_mode": graph.Mode(),
                       "mode_name": {0: "RELEASE", 1: "PROFILE"}.get(graph.Mode(), "UNKNOWN"),
                       "allocations": allocations,
                       "file_mapping_basis": ("one graph; allocation order; sum matches command size"
                                              if mapped else "UNKNOWN"),
                       "tasks": tasks})
    return {
        "schema": "rk1828-profile-metadata/v1",
        "model": str(path), "sha256": hashlib.sha256(data).hexdigest(),
        "command_size": sub.CommandSize(), "npu_per_vrv": sub.NpuNumberPerVrv(),
        "graphs": graphs,
        "profile_graph_count": sum(g["execution_mode"] == 1 for g in graphs),
        "scope": "offline metadata only; runtime branch and physical execution unproven",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="+")
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    reports = [inspect_model(path) for path in args.model]
    Path(args.json).write_text(json.dumps(reports, indent=2) + "\n")
    for report in reports:
        print(report["model"], "graphs=", len(report["graphs"]),
              "profile_graphs=", report["profile_graph_count"])


if __name__ == "__main__":
    main()
