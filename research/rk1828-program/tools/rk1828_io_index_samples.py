#!/usr/bin/env python3
"""Compare compiler-emitted Task I/O indices with generated ONNX names offline.

This reports sample-supported indexing hypotheses, not a serialization ABI or
runtime contract.  In particular, agreeing prefixes do not identify which unused
tensor categories belong to the candidate index table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import rk1828_min_container as mc
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.SubModel import SubModel


def asset(path: Path) -> dict:
    return {"path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def compare(model: Path, task_sources: dict[int, Path]) -> dict:
    import onnx

    data = model.read_bytes()
    layout = mc.top_layout_parse(data)
    sub = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, layout["sub_fbs_offset"])))
    if len(sub["compute_graphs"]) != 1:
        raise ValueError("only one compute graph is supported")
    graph = sub["compute_graphs"][0]
    if set(task_sources) != set(range(len(graph["tasks"]))):
        raise ValueError("provide one generated ONNX for every Task, by positional index")
    rows = []
    for ti, task in enumerate(graph["tasks"]):
        path = task_sources[ti]
        source = onnx.load(path, load_external_data=False)
        initializers = {t.name for t in source.graph.initializer}
        expected = {
            "inputs": [t.name for t in source.graph.input if t.name not in initializers],
            "outputs": [t.name for t in source.graph.output],
        }
        tensors = graph["tensors"]
        tables = {
            "global_position": tensors,
            "core_filtered_all_categories": [t for t in tensors if t["plan_core"] == task["plan_core"]],
            "core_filtered_input_output_categories": [
                t for t in tensors if t["plan_core"] == task["plan_core"] and t["category"] in (1, 2)],
        }
        views = {}
        for name, table in tables.items():
            roles = {}
            for role, category in (("inputs", 1), ("outputs", 2)):
                indexes = task[role]
                selected = [table[i] if 0 <= i < len(table) else None for i in indexes]
                names = [t["name"] if t is not None else None for t in selected]
                sizes = [t["plan_size"] if t is not None else None for t in selected]
                roles[role] = {
                    "indices": indexes, "names": names,
                    "names_match_generated_onnx": names == expected[role],
                    "categories_match_role": all(t is not None and t["category"] == category for t in selected),
                    "tensor_plan_sizes": sizes,
                    "task_memory_sizes": task["memory_info"][role],
                    "sizes_match": sizes == task["memory_info"][role],
                }
            views[name] = {"table_names": [t["name"] for t in table], "roles": roles}
        # Internals are reported separately; no I/O hypothesis is propagated here.
        internals = [{"index": i, "global_tensor": tensors[i] if 0 <= i < len(tensors) else None}
                     for i in task["internals"]]
        rows.append({"task_index": ti, "name": task["name"], "plan_core": task["plan_core"],
                     "source": asset(path), "generated_onnx_io": expected,
                     "initializer_count": len(initializers),
                     "index_hypotheses": views, "internals_global_position_candidate": internals})
    return {"schema": "rk1828-io-index-samples/v1", "model": asset(model), "tasks": rows,
            "scope": "compiler samples only; writer code, complete table composition and runtime semantics unproven",
            "runtime_contract_certified": False, "device_calls": 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--task-onnx", action="append", required=True, help="Task positional index=ONNX path")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    sources = {}
    for value in args.task_onnx:
        index, path = value.split("=", 1)
        index = int(index)
        if index in sources:
            raise ValueError("duplicate task source index")
        sources[index] = Path(path)
    result = compare(args.model, sources)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print("recorded", len(result["tasks"]), "Task samples; runtime contract unproven")


if __name__ == "__main__":
    main()
