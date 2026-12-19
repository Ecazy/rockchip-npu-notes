#!/usr/bin/env python3
"""Static task-path audit for an RKNX two-Task container.

This is deliberately offline.  It does four things:

1. parses the Header/SubModel and every per-core ``NNRV`` command segment;
2. binds each Task to its command segment, entry, exec_params and referenced tensors;
3. checks FBS invariants that are directly visible in the completed vendor
   ``core2-3op`` reference (unique task names, task ids matching the compute graph,
   internal tensors unique and on the task's own core, output tensors on the task's
   own core, graph/header output consistency);
4. emits explicit runtime code anchors from the V1.2.0 firmware for command loading,
   task input/output/internal-parameter updates and submit/wait validation.

It does NOT execute the command image, fill runtime exec_params, or prove scheduling /
completion.  In particular, a clean static report is not a generation-admission claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_min_container as mc
import rk1828_multicore_layout as ml
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel


def sha_file(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_segments(model: str) -> list[dict]:
    data = Path(model).read_bytes()
    positions = []
    pos = data.find(b"NNRV")
    while pos >= 0:
        positions.append(pos)
        pos = data.find(b"NNRV", pos + 1)
    rows = []
    for i, start in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(data)
        w = list(struct.unpack_from("<12I", data, start)) if start + 48 <= len(data) else []
        if len(w) != 12:
            raise SystemExit("truncated NNRV header at 0x%x" % start)
        entry, ep = w[2], w[6]
        # hdr[6] is NNRV-relative; the FBS/layout dump reports image-relative
        # (NNRV - 0x10), so both are recorded explicitly.
        ep_file = start + ep
        if ep_file + 0xA0 > len(data):
            raise SystemExit("exec_params outside file for segment at 0x%x" % start)
        rows.append({
            "segment_index": i,
            "nnrv_file_offset": start,
            "segment_file_range": [start, end],
            "segment_size": end - start,
            "header_words": [f"0x{x:08x}" for x in w],
            "local_entry_nnrv_relative": entry,
            "local_exec_params_nnrv_relative": ep,
            "local_exec_params_image_relative": ep + 0x10,
            "entry_file_offset": start + entry,
            "exec_params_file_offset": ep_file,
            "exec_params": {
                "magic": f"0x{struct.unpack_from('<I', data, ep_file)[0]:08x}",
                "local_core_id": struct.unpack_from("<I", data, ep_file + 4)[0],
                "const_addr": f"0x{struct.unpack_from('<Q', data, ep_file + 8)[0]:016x}",
                "core_mask": struct.unpack_from("<I", data, ep_file + 0x50)[0],
                "task_id": struct.unpack_from("<I", data, ep_file + 0x54)[0],
                "input_num": struct.unpack_from("<I", data, ep_file + 0x80)[0],
                "output_num": struct.unpack_from("<I", data, ep_file + 0x84)[0],
                "io_addr_file_values": [
                    f"0x{struct.unpack_from('<Q', data, ep_file + 0x88 + 8 * j)[0]:016x}"
                    for j in range(4)
                ],
            },
        })
    return rows


def runtime_anchor_audit(image: str) -> dict:
    """Verify exact string/xref anchors in the V1.2.0 firmware (read-only)."""
    import rk1828_exec_type_audit as ea

    data = Path(image).read_bytes()
    parsed = ea.parse_rkaf(data)
    specs = [
        ("subsoc_os", b"Loading command for core %d, src=%p, dst=%p, size=%ld"),
        ("subsoc_os", b"Submodel command size mismatch, expected %llu, got %llu"),
        ("node2_os", b"rknpu_tasks_submit: invalid param"),
        ("node2_os", b"rknpu_tasks_wait: invalid param"),
        ("node2_os", b"Updated NPU task %s input[%d] global addr:0x%lx, local addr:0x%x (from tensor %s)"),
        ("node2_os", b"Updated NPU task %s output[%d] global addr:0x%lx, local addr:0x%x (from tensor %s)"),
        ("node2_os", b"Updated task %d internal_addr[%d]: global_addr=0x%lx, local_addr=0x%x"),
        ("node2_os", b"Update Task: %s(id:%d) task_id set to %d"),
        ("node2_os", b"Failed to update task output params for output %d, task %d, index %d"),
        ("node2_os", b"Failed to update task parameters"),
    ]
    out = {
        "image": str(Path(image).resolve()),
        "image_sha256": ea.sha(data),
        "anchors": [],
        "scope": "string/xref anchors only; not a call graph or relocation proof",
    }
    for partition, needle in specs:
        blob = parsed["payloads"].get(partition)
        if blob is None:
            out["anchors"].append({"partition": partition, "needle": needle.decode(), "found": False})
            continue
        base = parsed["partitions"][partition]["load_address_field"]
        i = blob.find(needle)
        if i < 0:
            out["anchors"].append({"partition": partition, "needle": needle.decode(), "found": False})
            continue
        start = blob.rfind(b"\0", 0, i) + 1
        end = blob.find(b"\0", i)
        target = base + start
        hits = ea.find_xrefs(blob, base, target)
        out["anchors"].append({
            "partition": partition,
            "needle": needle.decode(),
            "found": True,
            "string_va": f"0x{target:08x}",
            "string": blob[start:end].decode("latin1"),
            "xrefs": [{"pc": f"0x{h['pc']:08x}", "bytes": h["bytes"]} for h in hits],
        })
    return out


def audit(model: str, reference: str | None = None, firmware: str | None = None) -> dict:
    layout = ml.parse(model)
    data = Path(model).read_bytes()
    parsed = mc.top_layout_parse(data)
    header = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    submodel = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, parsed["sub_fbs_offset"])))
    cg = submodel["compute_graphs"][0]
    tensors = cg["tensors"]
    tasks = cg["tasks"]
    segments = parse_segments(model)

    tensor_rows = []
    for i, t in enumerate(tensors):
        tensor_rows.append({
            "index": i,
            "name": t["name"],
            "connect": t["connect"],
            "category": t["category"],
            "plan_core": t["plan_core"],
            "plan_offset": t["plan_offset"],
            "plan_size": t["plan_size"],
            "shape": t["shape"],
        })

    task_rows = []
    for ti, t in enumerate(tasks):
        refs = {}
        for role, key in (("inputs", "inputs"), ("outputs", "outputs"), ("internals", "internals")):
            refs[role] = [tensor_rows[j] for j in t[key] if 0 <= j < len(tensor_rows)]
        seg = segments[ti] if ti < len(segments) else None
        task_rows.append({
            "index": ti,
            "id": t["id"],
            "name": t["name"],
            "plan_core": t["plan_core"],
            "type": t["type"],
            "inputs": t["inputs"],
            "outputs": t["outputs"],
            "internals": t["internals"],
            "references": refs,
            "commands": t["commands"],
            "weights": t["weights"],
            "memory_info": t["memory_info"],
            "segment": seg,
        })

    # Tensor uniqueness is a name/index invariant used by the vendor reference.
    names = [x["name"] for x in tensor_rows]
    internal_names = [
        tensor_rows[j]["name"]
        for t in tasks for j in t["internals"] if 0 <= j < len(tensor_rows)
    ]
    output_names = [
        tensor_rows[j]["name"]
        for t in tasks for j in t["outputs"] if 0 <= j < len(tensor_rows)
    ]
    internal_ok = []
    output_ok = []
    for t in task_rows:
        for r in t["references"]["internals"]:
            internal_ok.append({
                "task": t["index"],
                "tensor_index": r["index"],
                "tensor_name": r["name"],
                "tensor_plan_core": r["plan_core"],
                "task_plan_core": t["plan_core"],
                "ok": r["plan_core"] == t["plan_core"] and r["category"] == 7,
            })
        for r in t["references"]["outputs"]:
            output_ok.append({
                "task": t["index"],
                "tensor_index": r["index"],
                "tensor_name": r["name"],
                "tensor_plan_core": r["plan_core"],
                "task_plan_core": t["plan_core"],
                "ok": r["plan_core"] == t["plan_core"] and r["category"] == 2,
            })

    graph_outputs = cg["outputs"]
    header_outputs = [x for io in header["io_configs"] for x in io["outputs"]]
    allocs = cg.get("allocs", [])
    alloc_cores = [int(a.get("core", -1)) for a in allocs]
    task_cores = [int(t.get("plan_core", -1)) for t in tasks]
    alloc_by_core = {}
    for a in allocs:
        alloc_by_core.setdefault(int(a.get("core", -1)), []).append(a)
    task_alloc_core_matches = bool(tasks) and all(c in alloc_by_core for c in task_cores)
    task_alloc_capacity = True
    for c in sorted(set(task_cores)):
        group = [t for t in tasks if int(t.get("plan_core", -1)) == c]
        if c not in alloc_by_core:
            task_alloc_capacity = False
            continue
        a = alloc_by_core[c][0]
        cmd_need = sum(int(t["commands"][0][1]) for t in group)
        int_need = sum(int(t["memory_info"]["internal"]) for t in group)
        w_need = sum(int(t["memory_info"]["weight"]) for t in group)
        if cmd_need > int(a.get("cmd", 0)) or int_need > int(a.get("internal", 0)) or w_need > int(a.get("weight", 0)):
            task_alloc_capacity = False
    task_cmd_ranges_ok = True
    for c in sorted(set(task_cores)):
        group = [t for t in tasks if int(t.get("plan_core", -1)) == c]
        intervals = []
        alloc = alloc_by_core.get(c, [{}])[0] if c in alloc_by_core else {}
        for t in group:
            off = int(t["commands"][0][0]); size = int(t["commands"][0][1])
            intervals.append((off, off + size))
            if off < 0 or off + size > int(alloc.get("cmd", 0)):
                task_cmd_ranges_ok = False
        intervals.sort()
        if any(intervals[i][1] > intervals[i+1][0] for i in range(len(intervals)-1)):
            task_cmd_ranges_ok = False
    checks = {
        "task_allocation_core_matches": task_alloc_core_matches,
        "task_allocation_capacity": task_alloc_capacity,
        "task_command_ranges_nonoverlap_in_core": task_cmd_ranges_ok,
        "allocation_cores_unique": len(set(alloc_cores)) == len(alloc_cores),
        "task_count_matches_segments": len(tasks) == len(segments),
        "command_sizes_sum": sum(int(t["commands"][0][1]) for t in tasks) == int(submodel["command_size"]),
        "segments_sizes_match_tasks": all(
            i < len(segments) and int(t["commands"][0][1]) == segments[i]["segment_size"]
            for i, t in enumerate(tasks)
        ),
        "task_names_unique": len({t["name"] for t in tasks}) == len(tasks),
        "task_ids_match_compute_graph": all(int(t["id"]) == 0 for t in tasks),
        "tensor_names_unique": len(set(names)) == len(names),
        "internal_tensors_unique": len(set(internal_names)) == len(internal_names),
        "internal_plan_core_matches_task": all(x["ok"] for x in internal_ok),
        "output_tensors_unique": len(set(output_names)) == len(output_names),
        "output_plan_core_matches_task": all(x["ok"] for x in output_ok),
        "graph_outputs_cover_task_outputs": set(graph_outputs) == {j for t in tasks for j in t["outputs"]},
        "header_output_count_matches_graph": len(header_outputs) == len(graph_outputs),
        "header_output_names_align": {
            h["name"]: h["connect"] for h in header_outputs
        } == {tensor_rows[j]["name"]: tensor_rows[j]["connect"] for j in graph_outputs},
        "each_task_has_nnrv_segment": len(segments) == len(tasks),
        "exec_params_present_in_each_segment": all(s["local_exec_params_nnrv_relative"] == 0x60 for s in segments),
        "exec_params_io_file_slots_are_zero": all(
            s["exec_params"]["io_addr_file_values"][j] == "0x0000000000000000"
            for s in segments for j in range(4)
        ),
    }

    ref = None
    if reference:
        r = ml.parse(reference)
        rdata = Path(reference).read_bytes()
        rparsed = mc.top_layout_parse(rdata)
        rs = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(rdata, rparsed["sub_fbs_offset"])))
        rcg = rs["compute_graphs"][0]
        rtensors = rcg["tensors"]
        rtasks = rcg["tasks"]
        ref = {
            "model": str(Path(reference).resolve()),
            "model_sha256": sha_file(reference),
            "task_rows": [
                {
                    "index": i,
                    "id": t["id"],
                    "name": t["name"],
                    "plan_core": t["plan_core"],
                    "outputs": t["outputs"],
                    "internals": t["internals"],
                    "internal_tensor_names": [rtensors[j]["name"] for j in t["internals"]],
                    "internal_tensor_plan_core": [rtensors[j]["plan_core"] for j in t["internals"]],
                }
                for i, t in enumerate(rtasks)
            ],
        }

    rec = {
        "schema": "rk1828-task-path-static-v1",
        "model": str(Path(model).resolve()),
        "model_sha256": sha_file(model),
        "model_file_size": len(data),
        "fbs_sha256": hashlib.sha256(data[parsed["sub_fbs_offset"]:parsed["sub_fbs_offset"] + parsed["sub_fbs_size"]]).hexdigest(),
        "header": header,
        "allocation_rows": [{"core": int(a.get("core",-1)), "cmd": int(a.get("cmd",0)), "internal": int(a.get("internal",0)), "weight": int(a.get("weight",0)), "total": int(a.get("total",0))} for a in allocs],
        "submodel": {
            "npu_per_vrv": submodel["npu_per_vrv"],
            "command_size": submodel["command_size"],
            "internal_size": submodel["internal_size"],
            "weight_size": submodel["weight_size"],
            "graph_inputs": cg["inputs"],
            "graph_outputs": graph_outputs,
            "tasks": task_rows,
            "tensors": tensor_rows,
        },
        "segments": segments,
        "checks": checks,
        "reference": ref,
        "runtime_anchors": runtime_anchor_audit(firmware) if firmware else None,
        "scope": {
            "proves": "static FBS/command-segment structure and exact firmware string/xref anchors",
            "does_not_prove": [
                "task1 actually loaded or started",
                "runtime-filled exec_params values",
                "per-task output address isolation",
                "host completion covers every task",
                "dependent scheduling",
            ],
        },
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--reference")
    ap.add_argument("--firmware")
    a = ap.parse_args()
    rec = audit(a.model, a.reference, a.firmware)
    Path(a.json).write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "model": rec["model"],
        "model_sha256": rec["model_sha256"],
        "checks": rec["checks"],
        "tasks": [
            {"index": t["index"], "id": t["id"], "name": t["name"], "plan_core": t["plan_core"],
             "segment": t["segment"]["nnrv_file_offset"] if t["segment"] else None}
            for t in rec["submodel"]["tasks"]
        ],
    }, indent=1, ensure_ascii=False))
    return 0 if all(v is True for v in rec["checks"].values() if isinstance(v, bool)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
