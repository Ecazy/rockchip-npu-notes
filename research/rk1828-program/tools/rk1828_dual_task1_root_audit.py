#!/usr/bin/env python3
"""Offline root-cause audit / candidate builder for the R3 two-Task task1-output-zero case.

This tool is **purely offline**:

  * it reads ``.rknn`` / ``.weight`` bytes and parses Header/SubModel through the
    toolkit's generated ``rknn.fbs`` bindings (serializer/parser only);
  * it never launches ``rknn3_model_test`` / ``rknn-console`` / ``rknn-smi`` and never
    imports the runtime API;
  * it never executes an RV32 program and never fills runtime ``exec_params``.

What it answers
---------------
1. *Field comparison*: every substantive Header / SubModel / Tensor / Task /
   Allocation / command / weight layout difference between a candidate and a set of
   carriers (vendor core2-3op, same-core dual-Task, vendor-like 7-tensor probe).
2. *Structural completeness of the task1 independent-output write*: does the tensor,
   PlanCore, allocation capacity, plan_offset, graph/header output coverage and
   memory_info binding of task1's output actually agree?
3. *Candidate construction*: apply a declared, minimal edit set to the parsed
   metadata, rebuild Header/SubModel with the existing FBS serializer, keep the
   command image and weight file byte-identical, and re-audit the result.  The
   semantic leaf diff is asserted to equal exactly the declared edit set.

Decision policy (fails closed)
------------------------------
A candidate is reported ``freezeable`` **only** if

  (a) every static invariant passes for the *candidate*, and
  (b) the declared single semantic variable has both a vendor precedent and a
      pre-registered, probe-free discriminator that can attribute a runtime
      pass/fail to that field alone.

(b) is a property of the hypothesis, not of the bytes, and is declared in
``CANDIDATES`` below.  No entry in this round satisfies (b), so every build is
reported ``freezeable: false`` with an explicit blocker list.  The tool is meant to
make a *guess* visibly a guess instead of letting a builder silently promote one.

CLI
---
    # single-model audit + decision
    python3 tools/rk1828_dual_task1_root_audit.py audit \
        --model results/.../m1-dualcore-r3.rknn \
        --reference results/.../core2-3op/target/model.rknn \
        --json out.json [--md out.md]

    # cross-carrier comparison
    python3 tools/rk1828_dual_task1_root_audit.py compare \
        --r3 ... --vendor ... --same-core ... --vendor-like ... \
        --probe ... --json out.json [--md out.md]

    # offline single-variable candidate
    python3 tools/rk1828_dual_task1_root_audit.py candidate \
        --model ... --variable output1-tensor-core-0 \
        --out-rknn candidate.rknn --json journal.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rk1828_min_container as mc  # noqa: E402
import rk1828_build_multicore_shell as sh  # noqa: E402
from rk1828_multicore_layout import normalize_bytes  # noqa: E402

import rknn.fbs.Header as H  # noqa: E402
import rknn.fbs.SubModel as SM  # noqa: E402

SCHEMA = "rk1828-dual-task1-root-audit-v1"
TASK1_FOCUS_CHECKS = (
    "two_tasks",
    "task1_has_output_refs",
    "task1_output_is_independent",
    "task1_output_category_output",
    "task1_output_plan_core_matches_task",
    "task1_output_plan_offset_vendor_normal",
    "task1_meminfo_outputs_matches_tensor",
    "task1_output_in_graph_outputs",
    "task1_output_in_header",
    "task1_internal_core_local",
    "task1_core_has_allocation",
    "task1_alloc_capacity",
    "allocation_cores_unique",
    "command_sizes_sum",
    "task_weight_regions_cover_weight_size",
)
COMMAND_SEGMENT_CHECKS = (
    "every_task_has_nnrv_segment",
    "segment_entry_inside_segment",
    "segment_exec_params_magic",
    "segment_io_addr_file_slots_zero",
    "command_chain_sums_to_command_size",
    "segments_do_not_overlap",
)

# --------------------------------------------------------------------------------------
# Carriers and candidate variables
# --------------------------------------------------------------------------------------

# Carriers compared in this round.  Only ``vendor`` is a *known-working carrier that
# the runtime demonstrated end to end*; ``same_core`` is a known-working marker carrier
# but same-core only; ``vendor_like`` and ``probe`` are observational carriers whose
# task1 publication is either missing or only visible as a sparse probe record.
CARRIERS = {
    "r3": "results/2026-11-27-m1-dualcore/m1-dualcore-r3.rknn",
    "vendor": "results/2026-11-25-multicore-fit/core2-3op/target/model.rknn",
    "vendor_shell": "results/2026-11-25-multicore-fit/core2-3op/self-built-shell.rknn",
    "same_core": "results/2026-11-27-m1-dualcore/m1-shared-marker-task1core0-r2.rknn",
    "vendor_like": "results/2026-11-27-m1-dualcore/m1-shared-marker-vendorlike.rknn",
    "probe": "results/2026-11-25-task-binding/binding-probe-r3.rknn",
}

# Declared single-variable candidates.  ``edits`` are semantic leaf edits against the
# parsed metadata; header mirrors of a compute-graph tensor count as one variable.
# ``offline_sufficient`` stays False for all of them: this round has no probe-free
# discriminator that isolates the field from the runtime-side unknowns.
CANDIDATES = {
    "output1-tensor-core-0": {
        "variable": "output1 Tensor.PlanCoreId 1 -> 0 (header mirror kept consistent)",
        "hypothesis": (
            "All carrier outputs that the host ever exported are TensorCore=0; the "
            "vendor's only graph output is TensorCore=0.  Maybe host output allocation / "
            "export only works on the zero core."),
        "edits": [
            ("tensor[3].plan_core", 0),
            ("header.io_configs[0].outputs[1].plan_core", 0),
        ],
        "vendor_precedent": (
            "partial: every known-exported output is TensorCore 0, but no vendor sample "
            "has a second independent output at all."),
        "discriminator": (
            "requires a probe-free numeric reference for output1 plus a way to attribute "
            "a change to TensorCore rather than to the host export base."),
        "offline_sufficient": False,
        "why_not": (
            "changing the field is statically expressible, but the observed failure mode "
            "(exact all-zero output1) is equally explained by a disjoint device/host "
            "output buffer; no offline evidence says TensorCore is the cause."),
    },
    "task1-cmd-absolute-offset": {
        "variable": "task1 commands[0].offset 0 -> 127488 and MemoryInfo.CmdOfs 0 -> 127488",
        "hypothesis": (
            "The runtime may read Task.commands[0].offset as an offset inside one combined "
            "command blob (the C-169 same-core PASS used that convention)."),
        "edits": [
            ("task[1].commands", [[127488, 127488]]),
            ("task[1].memory_info.cmd_ofs", 127488),
        ],
        "vendor_precedent": (
            "contradicted by the vendor carrier: task1 commands offset 0 with per-core "
            "allocations; C-169 instead used a single allocation."),
        "discriminator": (
            "would need the loader's per-core source pointer, which is not observable "
            "offline and is not implied by 'host completed'."),
        "offline_sufficient": False,
        "why_not": (
            "R3 already matches the vendor per-core allocation convention; the edit would "
            "place task1's command offset outside its own core's 127488 B allocation, so "
            "it is a layout contradiction rather than a candidate fix."),
    },
    "task1-id-1": {
        "variable": "task1 Task.Id 0 -> 1",
        "hypothesis": "Maybe a distinct static Task.Id is required per task.",
        "edits": [("task[1].id", 1)],
        "vendor_precedent": (
            "contradicted: the vendor carrier has Task.Id=0 for both tasks, and the "
            "runtime assigns the mutable task_id at run time (RUNTIME-DATAFLOW-R6 §3)."),
        "discriminator": "none that is probe-free; Task.Id is not the runtime task_id.",
        "offline_sufficient": False,
        "why_not": "vendor uses 0/0; the edit is contradicted by the known-working carrier.",
    },
    "task1-internal-core-0": {
        "variable": "task1 internal tensor PlanCoreId 1 -> 0",
        "hypothesis": (
            "Maybe task1's internal buffer must be declared on core0 (the r6b probe shape, "
            "which did publish a sparse task1 record)."),
        "edits": [("tensor[4].plan_core", 0)],
        "vendor_precedent": (
            "contradicted: vendor declares task1's internal tensor on core1."),
        "discriminator": (
            "was already exercised by r7-r2; output1 checksum changed but the record "
            "positions did not, so it does not isolate execution vs export."),
        "offline_sufficient": False,
        "why_not": (
            "contradicts the vendor reference and was already run as r7-r2 without "
            "resolving the task1 mechanism."),
    },
}


# --------------------------------------------------------------------------------------
# Container parsing
# --------------------------------------------------------------------------------------


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_container(model: str | Path, weight: str | Path | None = None) -> dict:
    """Parse one ``.rknn`` (and optional ``.weight``) into normalized semantic dicts."""
    path = Path(model)
    data = path.read_bytes()
    layout = mc.top_layout_parse(data)
    header = normalize_bytes(mc.dump_header(H.Header.GetRootAs(data, 0x50)))
    submodel = normalize_bytes(
        mc.dump_submodel(SM.SubModel.GetRootAs(data, layout["sub_fbs_offset"])))
    command = data[layout["network_offset"]:
                   layout["network_offset"] + layout["command_size"]]
    wpath = Path(weight) if weight else path.with_suffix(".weight")
    wbytes = wpath.read_bytes() if wpath.exists() else None
    return {
        "model": str(path.resolve()),
        "model_sha256": sha256(data),
        "model_file_size": len(data),
        "layout": layout,
        "sub_fbs_sha256": sha256(
            data[layout["sub_fbs_offset"]:
                 layout["sub_fbs_offset"] + layout["sub_fbs_size"]]),
        "header": header,
        "submodel": submodel,
        "command_image": command,
        "command_sha256": sha256(command),
        "weight": {
            "path": str(wpath.resolve()) if wbytes is not None else None,
            "sha256": sha256(wbytes) if wbytes is not None else None,
            "bytes": len(wbytes) if wbytes is not None else None,
        },
        "_raw": data,
    }


def public_container(c: dict) -> dict:
    """JSON-safe view without the raw bytes."""
    return {k: v for k, v in c.items() if not k.startswith("_")}


def semantic_root(c: dict) -> dict:
    """Resolve-root exposing ``header``, ``submodel``, ``cg`` and list aliases."""
    cg = c["submodel"]["compute_graphs"][0]
    return {
        "header": c["header"],
        "submodel": c["submodel"],
        "cg": cg,
        "task": cg["tasks"],
        "tensor": cg["tensors"],
        "alloc": cg.get("allocs", []),
    }


# --------------------------------------------------------------------------------------
# Path editing / leaf diff
# --------------------------------------------------------------------------------------

TOKEN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]")


def _tokens(path: str) -> list[tuple[str | None, int | None]]:
    out = []
    for name, idx in TOKEN.findall(path):
        out.append((name or None, int(idx) if idx else None))
    if not out:
        raise ValueError("empty semantic path %r" % path)
    return out


def resolve_path(root: dict, path: str):
    node = root
    for name, idx in _tokens(path):
        node = node[name] if name is not None else node[idx]
    return node


def apply_edit(root: dict, path: str, value) -> None:
    tokens = _tokens(path)
    node = root
    for name, idx in tokens[:-1]:
        if name is not None:
            if name not in node:
                raise KeyError("unknown semantic path %r" % path)
            node = node[name]
        else:
            if not (0 <= idx < len(node)):
                raise KeyError("index out of range in %r" % path)
            node = node[idx]
    name, idx = tokens[-1]
    if name is not None:
        if name not in node:
            raise KeyError("unknown semantic path %r" % path)
        node[name] = copy.deepcopy(value)
    else:
        if not (0 <= idx < len(node)):
            raise KeyError("index out of range in %r" % path)
        node[idx] = copy.deepcopy(value)


def _leaves(obj, prefix: str = ""):
    """Flatten a semantic tree to leaf paths.

    Dicts are always recursed.  A list is recursed only when every element is a dict
    (tensors/tasks/allocs/io_configs), so a per-task field change shows up as
    ``tasks[1].outputs`` instead of hiding inside a whole compute-graph leaf.  Lists of
    scalars or lists of lists (``commands``/``weights``) stay leaves: a change there is
    one semantic value.
    """
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _leaves(obj[k], "%s.%s" % (prefix, k) if prefix else k)
        return
    if isinstance(obj, list) and obj and all(isinstance(v, dict) for v in obj):
        for i, v in enumerate(obj):
            yield from _leaves(v, "%s[%d]" % (prefix, i))
        return
    yield prefix, obj


def semantic_diff(a: dict, b: dict) -> list[dict]:
    """Leaf-level diff over the canonical header+submodel tree (lists are leaves)."""
    root_a = {"header": a["header"], "submodel": a["submodel"]}
    root_b = {"header": b["header"], "submodel": b["submodel"]}
    la = dict(_leaves(root_a))
    lb = dict(_leaves(root_b))
    rows = []
    for path in sorted(set(la) | set(lb)):
        if la.get(path, "<missing>") != lb.get(path, "<missing>"):
            rows.append({"path": path, "before": la.get(path, "<missing>"),
                         "after": lb.get(path, "<missing>")})
    return rows


def _canonical_path(path: str) -> str:
    """Map an alias path onto the canonical header/submodel path used by the diff."""
    tokens = _tokens(path)
    first = tokens[0][0]
    rest = path[path.index(".") + 1:] if "." in path else ""
    if first == "header":
        return path
    if first == "submodel":
        return path
    if first == "cg":
        return "submodel.compute_graphs[0]" + ("." + rest if rest else "")
    if first in ("task", "tensor", "alloc"):
        key = {"task": "tasks", "tensor": "tensors", "alloc": "allocs"}[first]
        head = "submodel.compute_graphs[0].%s" % key
        # translate the alias index into the canonical bracket + rest
        if path.startswith(first + "["):
            close = path.index("]")
            return head + path[len(first):close + 1] + ("." + rest if rest else "")
        return head
    raise ValueError("unknown alias %r in %r" % (first, path))


# --------------------------------------------------------------------------------------
# Static checks
# --------------------------------------------------------------------------------------


def focus_checks(c: dict) -> dict:
    """Task1 independent-output structural completeness, plus allocation/command/weight."""
    sm = c["submodel"]
    cg = sm["compute_graphs"][0]
    tasks = cg["tasks"]
    tensors = cg["tensors"]
    checks: dict[str, object] = {}

    checks["two_tasks"] = len(tasks) == 2
    if len(tasks) < 2:
        return checks
    task0, task1 = tasks[0], tasks[1]
    checks["task1_has_output_refs"] = bool(task1["outputs"])
    if not task1["outputs"]:
        return checks

    out_idx = int(task1["outputs"][0])
    out = tensors[out_idx]
    checks["task1_output_is_independent"] = not (
        set(int(i) for i in task1["outputs"]) & set(int(i) for i in task0["outputs"]))
    checks["task1_output_category_output"] = int(out["category"]) == 2
    checks["task1_output_plan_core_matches_task"] = (
        int(out["plan_core"]) == int(task1["plan_core"]))
    checks["task1_output_plan_offset_vendor_normal"] = int(out["plan_offset"]) == 0
    checks["task1_meminfo_outputs_matches_tensor"] = (
        [int(x) for x in task1["memory_info"]["outputs"]] == [int(out["plan_size"])])
    checks["task1_output_in_graph_outputs"] = all(
        int(i) in [int(x) for x in cg["outputs"]] for i in task1["outputs"])
    header_out = {}
    for io in c["header"]["io_configs"]:
        for t in io["outputs"]:
            header_out[str(t["name"])] = str(t["connect"])
    checks["task1_output_in_header"] = (
        str(out["name"]) in header_out
        and header_out[str(out["name"])] == str(out["connect"]))
    checks["task1_internal_core_local"] = all(
        int(tensors[int(i)]["category"]) == 7
        and int(tensors[int(i)]["plan_core"]) == int(task1["plan_core"])
        for i in task1["internals"])

    allocs = cg.get("allocs", [])
    by_core = {}
    for a in allocs:
        by_core.setdefault(int(a["core"]), []).append(a)
    core1 = int(task1["plan_core"])
    checks["task1_core_has_allocation"] = core1 in by_core
    checks["allocation_cores_unique"] = len(by_core) == len(allocs)
    if core1 in by_core:
        a = by_core[core1][0]
        checks["task1_alloc_capacity"] = (
            int(a["cmd"]) >= sum(int(t["commands"][0][1]) for t in tasks
                                 if int(t["plan_core"]) == core1)
            and int(a["internal"]) >= sum(int(t["memory_info"]["internal"]) for t in tasks
                                          if int(t["plan_core"]) == core1)
            and int(a["weight"]) >= sum(int(t["memory_info"]["weight"]) for t in tasks
                                        if int(t["plan_core"]) == core1))
    checks["command_sizes_sum"] = (
        sum(int(t["commands"][0][1]) for t in tasks) == int(sm["command_size"]))
    checks["task_declared_command_ranges_within_alloc"] = all(
        int(t["plan_core"]) in by_core
        and int(t["commands"][0][0]) + int(t["commands"][0][1])
        <= int(by_core[int(t["plan_core"])][0]["cmd"]) for t in tasks)
    checks["task_weight_regions_cover_weight_size"] = (
        sum(int(off) + int(size) for t in tasks for off, size in t["weights"])
        == int(sm["weight_size"]))
    return checks


def command_segment_checks(c: dict) -> dict:
    """Per-task NNRV segment layout using the task-order chaining rule."""
    sm = c["submodel"]
    tasks = sm["compute_graphs"][0]["tasks"]
    data = c["_raw"]
    net = int(c["layout"]["network_offset"])
    checks: dict[str, object] = {}
    rows = []
    off = 0
    for i, t in enumerate(tasks):
        size = int(t["commands"][0][1])
        start = net + off
        chunk = data[start:start + size]
        entry = struct.unpack_from("<I", chunk, 0x08)[0] if len(chunk) >= 0x20 else None
        ep_sub = struct.unpack_from("<I", chunk, 0x18)[0] if len(chunk) >= 0x20 else None
        ep_magic = None
        io_slots = []
        if ep_sub is not None and ep_sub + 0x98 <= len(chunk):
            ep_magic = chunk[ep_sub:ep_sub + 4].decode("latin1")
            io_slots = [struct.unpack_from("<Q", chunk, ep_sub + 0x88 + 8 * j)[0]
                        for j in range(4)]
        rows.append({
            "task_index": i,
            "nnrv_file_offset": start,
            "segment_size": size,
            "declared_commands_offset": int(t["commands"][0][0]),
            "declared_cmd_ofs": int(t["memory_info"]["cmd_ofs"]),
            "nnrv_magic": chunk[:4].decode("latin1") if len(chunk) >= 4 else None,
            "local_entry_nnrv_relative": entry,
            "local_exec_params_nnrv_relative": ep_sub,
            "exec_params_magic": ep_magic,
            "exec_params_io_addr_file_values": ["0x%016x" % v for v in io_slots],
            "command_sha256": sha256(chunk),
        })
        off += size
    checks["every_task_has_nnrv_segment"] = (
        len(rows) == len(tasks) and all(r["nnrv_magic"] == "NNRV" for r in rows))
    checks["segment_entry_inside_segment"] = all(
        r["local_entry_nnrv_relative"] is not None
        and 0 <= r["local_entry_nnrv_relative"] < r["segment_size"] for r in rows)
    checks["segment_exec_params_magic"] = all(
        r["exec_params_magic"] == "DMXE" for r in rows)
    checks["segment_io_addr_file_slots_zero"] = all(
        all(v == "0x0000000000000000" for v in r["exec_params_io_addr_file_values"])
        for r in rows)
    checks["command_chain_sums_to_command_size"] = off == int(sm["command_size"])
    checks["segments_do_not_overlap"] = all(
        rows[i]["nnrv_file_offset"] + rows[i]["segment_size"]
        <= rows[i + 1]["nnrv_file_offset"] for i in range(len(rows) - 1))
    return {"checks": checks, "segments": rows,
            "chaining_rule": "segment_i starts at network_offset + sum(prior task command sizes)"}


def weight_layout_checks(c: dict) -> dict:
    sm = c["submodel"]
    tasks = sm["compute_graphs"][0]["tasks"]
    rows = []
    woff = 0
    for i, t in enumerate(tasks):
        for off, size in t["weights"]:
            rows.append({
                "task_index": i,
                "region_offset": int(off),
                "region_size": int(size),
                "global_payload_start": woff + int(off),
                "global_payload_end": woff + int(off) + int(size),
                "memory_info_weight": int(t["memory_info"]["weight"]),
            })
            # The vendor weight stream is [512 B header][payload] per task.
            woff += 512 + int(size)
    checks = {
        "weight_size_matches_file": (
            c["weight"]["bytes"] is not None
            and int(sm["weight_size"]) == int(c["weight"]["bytes"])),
        "weight_region_span_matches_weight_size": (
            sum(int(off) + int(size) for t in tasks for off, size in t["weights"])
            == int(sm["weight_size"])),
        "per_task_memory_info_weight_matches_region": all(
            int(t["memory_info"]["weight"]) == sum(512 + int(s) for _, s in t["weights"])
            for t in tasks),
    }
    return {"checks": checks, "regions": rows,
            "rule": "task weight stream = 512 B header + payload; global payload = sum(prior 512+size) + region.offset"}


def vendor_reference_checks(model: str | Path, reference: str | Path) -> dict:
    import rk1828_task_path_static as tps
    rec = tps.audit(str(model), str(reference), None)
    return {"checks": rec["checks"],
            "reference": str(Path(reference).resolve()),
            "reference_sha256": sha256(Path(reference).read_bytes())}


# --------------------------------------------------------------------------------------
# Cross-carrier diff
# --------------------------------------------------------------------------------------

# Leaf suffixes that describe the real geometry (conv shape/stride/padding/quantisation)
# rather than the task wiring.  They are still recorded in ``all_differences`` but are
# kept out of the "substantive" table so the wiring differences stay readable.
GEOMETRY_SUFFIXES = (
    ".shape", ".orig", ".stride", ".plan_size", ".qtype", ".qmethod", ".scale", ".zp",
    ".max", ".min", ".surf_align", ".stride_align", ".layout", ".memtype",
)


def is_substantive_path(path: str) -> bool:
    if path.endswith(GEOMETRY_SUFFIXES):
        return False
    if ".input_shape_infos" in path:
        return False
    return True


def _carrier_summary(c: dict) -> dict:
    sm = c["submodel"]
    cg = sm["compute_graphs"][0]
    tasks = cg["tasks"]
    tensors = cg["tensors"]
    return {
        "header_npu": c["header"]["hardware"]["npu"],
        "header_vrv": c["header"]["hardware"]["vrv"],
        "npu_per_vrv": sm["npu_per_vrv"],
        "header_outputs": [
            {"name": t["name"], "connect": t["connect"], "plan_core": t["plan_core"],
             "plan_offset": t["plan_offset"], "plan_size": t["plan_size"]}
            for io in c["header"]["io_configs"] for t in io["outputs"]],
        "graph_inputs": cg["inputs"],
        "graph_outputs": cg["outputs"],
        "tensors": [
            {"index": i, "name": t["name"], "category": t["category"],
             "plan_core": t["plan_core"], "plan_offset": t["plan_offset"],
             "plan_size": t["plan_size"], "connect": t["connect"]}
            for i, t in enumerate(tensors)],
        "tasks": [
            {"index": i, "id": t["id"], "name": t["name"], "plan_core": t["plan_core"],
             "inputs": t["inputs"], "outputs": t["outputs"],
             "internals": t["internals"], "commands": t["commands"],
             "weights": t["weights"],
             "memory_info": {
                 "cmd_ofs": t["memory_info"]["cmd_ofs"],
                 "inputs": t["memory_info"]["inputs"],
                 "outputs": t["memory_info"]["outputs"],
                 "internal": t["memory_info"]["internal"],
                 "weight": t["memory_info"]["weight"]}}
            for i, t in enumerate(tasks)],
        "allocs": cg.get("allocs", []),
        "command_size": sm["command_size"],
        "internal_size": sm["internal_size"],
        "weight_size": sm["weight_size"],
        "command_sha256": c["command_sha256"],
    }


def _task_signature(t: dict) -> dict:
    return {"id": t["id"], "plan_core": t["plan_core"], "name": t["name"],
            "inputs": t["inputs"], "outputs": t["outputs"], "internals": t["internals"],
            "commands": t["commands"], "weights": t["weights"],
            "cmd_ofs": t["memory_info"]["cmd_ofs"],
            "meminfo_inputs": t["memory_info"]["inputs"],
            "meminfo_outputs": t["memory_info"]["outputs"],
            "meminfo_internal": t["memory_info"]["internal"],
            "meminfo_weight": t["memory_info"]["weight"]}


def _tensor_signature(t: dict) -> dict:
    return {"name": t["name"], "connect": t["connect"], "category": t["category"],
            "plan_core": t["plan_core"], "plan_offset": t["plan_offset"],
            "plan_size": t["plan_size"]}


def carrier_findings(base: dict, other: dict) -> list[dict]:
    """Curated, human-readable substantive differences ``other`` vs ``base``."""
    findings: list[dict] = []

    def add(path, b, o):
        if b != o:
            findings.append({"path": path, "base": b, "other": o})

    bh, oh = base["header"], other["header"]
    add("header.hardware.npu", bh["hardware"]["npu"], oh["hardware"]["npu"])
    add("header.hardware.vrv", bh["hardware"]["vrv"], oh["hardware"]["vrv"])
    add("submodel.npu_per_vrv", base["submodel"]["npu_per_vrv"],
        other["submodel"]["npu_per_vrv"])
    add("header.outputs",
        [[t["name"], t["plan_core"], t["plan_offset"], t["plan_size"]]
         for io in bh["io_configs"] for t in io["outputs"]],
        [[t["name"], t["plan_core"], t["plan_offset"], t["plan_size"]]
         for io in oh["io_configs"] for t in io["outputs"]])
    add("header.inputs",
        [[t["name"], t["plan_core"], t["plan_offset"], t["plan_size"]]
         for io in bh["io_configs"] for t in io["inputs"]],
        [[t["name"], t["plan_core"], t["plan_offset"], t["plan_size"]]
         for io in oh["io_configs"] for t in io["inputs"]])

    bcg = base["submodel"]["compute_graphs"][0]
    ocg = other["submodel"]["compute_graphs"][0]
    add("cg.inputs", bcg["inputs"], ocg["inputs"])
    add("cg.outputs", bcg["outputs"], ocg["outputs"])
    add("cg.tensors",
        [_tensor_signature(t) for t in bcg["tensors"]],
        [_tensor_signature(t) for t in ocg["tensors"]])
    add("cg.tasks",
        [_task_signature(t) for t in bcg["tasks"]],
        [_task_signature(t) for t in ocg["tasks"]])
    add("cg.allocs", bcg.get("allocs", []), ocg.get("allocs", []))
    add("submodel.command_size", base["submodel"]["command_size"],
        other["submodel"]["command_size"])
    add("submodel.internal_size", base["submodel"]["internal_size"],
        other["submodel"]["internal_size"])
    add("submodel.weight_size", base["submodel"]["weight_size"],
        other["submodel"]["weight_size"])
    add("command_sha256", base["command_sha256"], other["command_sha256"])
    add("weight.sha256", base["weight"]["sha256"], other["weight"]["sha256"])
    return findings


def compare_carriers(paths: dict[str, str]) -> dict:
    carriers = {name: load_container(p) for name, p in paths.items() if Path(p).exists()}
    missing = [name for name, p in paths.items() if not Path(p).exists()]
    base_name = "r3" if "r3" in carriers else next(iter(carriers), None)
    if base_name is None:
        raise SystemExit("compare: none of the given carriers exist")
    base = carriers[base_name]
    summary = {name: _carrier_summary(c) for name, c in carriers.items()}
    diffs = {}
    for name, c in carriers.items():
        if name == base_name:
            continue
        rows = semantic_diff(base, c)
        substantive = [r for r in rows if is_substantive_path(r["path"])]
        diffs[name] = {"all_differences": rows,
                       "substantive_differences": substantive,
                       "findings": carrier_findings(base, c)}
    return {"schema": SCHEMA + "-compare", "base_name": base_name,
            "base": base["model"], "missing": missing,
            "summaries": summary, "diffs_vs_base": diffs}


# --------------------------------------------------------------------------------------
# Candidate construction
# --------------------------------------------------------------------------------------

def _align_up(x: int, a: int = 0x100) -> int:
    return (x + a - 1) // a * a


def build_candidate(model: str | Path, variable: str, out_rknn: str | Path,
                    weight: str | Path | None = None) -> dict:
    """Build an offline single-variable FBS candidate and audit it.

    The command image and the weight file are copied byte-for-byte from the source; only
    the Header/SubModel metadata is reserialized.  The semantic leaf diff between source
    and candidate is asserted to equal exactly the declared edit set.
    """
    if variable not in CANDIDATES:
        raise SystemExit("unknown candidate variable %r (known: %s)"
                         % (variable, ", ".join(sorted(CANDIDATES))))
    spec = CANDIDATES[variable]
    src = load_container(model, weight)

    edited = {"header": copy.deepcopy(src["header"]),
              "submodel": copy.deepcopy(src["submodel"])}
    root = semantic_root({"header": edited["header"], "submodel": edited["submodel"]})
    for path, value in spec["edits"]:
        apply_edit(root, path, value)

    header_fbs = sh.build_header(edited["header"])
    submodel_fbs = sh.build_submodel(edited["submodel"])
    command = src["command_image"]
    header_size = max(int(src["layout"]["header_size"]), _align_up(len(header_fbs)))
    sub_size = max(int(src["layout"]["sub_fbs_size"]), _align_up(len(submodel_fbs)))
    data, layout = mc.make_container(
        header_fbs, submodel_fbs, command,
        header_fbs_size=header_size, sub_fbs_size=sub_size)
    out_path = Path(out_rknn)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)

    cand = load_container(out_path, weight if weight else src["weight"]["path"])
    diff = semantic_diff(src, cand)
    expected = sorted(_canonical_path(p) for p, _ in spec["edits"])
    observed = sorted(r["path"] for r in diff)
    if observed != expected:
        raise SystemExit(
            "candidate %r changed an unexpected semantic leaf set:\n  expected=%r\n  observed=%r"
            % (variable, expected, observed))

    focus = focus_checks(cand)
    segments = command_segment_checks(cand)
    weights = weight_layout_checks(cand)
    static_ok = (all(v is True for v in focus.values())
                 and all(v is True for v in segments["checks"].values())
                 and all(v is True for v in weights["checks"].values()))
    blockers = []
    if not static_ok:
        blockers.append(
            "candidate violates static invariants: "
            + ", ".join(sorted(k for k, v in {**focus, **segments["checks"],
                                              **weights["checks"]}.items() if v is not True)))
    if not spec.get("offline_sufficient", False):
        blockers.append("no probe-free discriminator: " + spec["why_not"])
    return {
        "schema": SCHEMA + "-candidate",
        "variable": variable,
        "hypothesis": spec["hypothesis"],
        "declared_edits": [{"path": p, "value": v} for p, v in spec["edits"]],
        "semantic_leaf_diff": diff,
        "exactly_declared_edits": True,
        "command_unchanged": cand["command_sha256"] == src["command_sha256"],
        "weight_unchanged": cand["weight"]["sha256"] == src["weight"]["sha256"],
        "source": {"model": src["model"], "model_sha256": src["model_sha256"],
                   "command_sha256": src["command_sha256"],
                   "weight_sha256": src["weight"]["sha256"]},
        "candidate": {"model": cand["model"], "model_sha256": cand["model_sha256"],
                      "layout": cand["layout"]},
        "static": {"focus_checks": focus, "command_segment_checks": segments["checks"],
                   "weight_checks": weights["checks"], "all_pass": static_ok},
        "vendor_precedent": spec["vendor_precedent"],
        "discriminator": spec["discriminator"],
        "freezeable": bool(static_ok and spec.get("offline_sufficient", False)
                           and not blockers),
        "verdict": ("CANDIDATE_STATICALLY_CONSISTENT_BUT_NOT_FREEZEABLE"
                    if static_ok else "CANDIDATE_STATICALLY_INVALID"),
        "blockers": blockers or ["none"],
    }


# --------------------------------------------------------------------------------------
# Full audit + decision
# --------------------------------------------------------------------------------------


def audit(model: str | Path, reference: str | Path | None = None,
          weight: str | Path | None = None) -> dict:
    c = load_container(model, weight)
    focus = focus_checks(c)
    segments = command_segment_checks(c)
    weights = weight_layout_checks(c)
    vendor = (vendor_reference_checks(model, reference)
              if reference and Path(reference).exists() else None)
    local_ok = (all(v is True for v in focus.values())
                and all(v is True for v in segments["checks"].values())
                and all(v is True for v in weights["checks"].values()))
    vendor_ok = (all(v is True for v in vendor["checks"].values())
                 if vendor else None)
    structural = "PASS" if (local_ok and vendor_ok is not False) else "FAIL"

    summary = _carrier_summary(c)
    blockers = []
    if structural == "PASS":
        blockers.append(
            "no static invariant is violated: the candidate passes all %d task1 "
            "independent-output/allocation/command/weight checks and all %d "
            "vendor-reference checks, so no FBS field is identified as wrong."
            % (len(focus) + len(segments["checks"]) + len(weights["checks"]),
               len(vendor["checks"]) if vendor else 0))
        blockers.append(
            "static canonicality does not predict runtime task1 publication: "
            "the carriers that did publish a sparse task1 record into output1 "
            "(binding-probe-r3/r6b) actually violate several of the same vendor-reference "
            "checks, so the failure is not a canonical-field defect.")
        blockers.append(
            "the unresolved relation is runtime-side (per-core output address domain / "
            "host export base and the exec_params fill target). It is not addressable by "
            "any single FBS field with offline justification.")
        blockers.append(
            "all declared candidate variables are either contradicted by the vendor "
            "carrier or lack a probe-free discriminator; applying one would be a guess.")
    decision = {
        "freezeable": False,
        "verdict": "INCONCLUSIVE" if structural == "PASS" else "STATIC_INVALID",
        "structural_completeness": structural,
        "blockers": blockers or ["static invariants failed; fix them before any candidate"],
        "next_minimal_evidence": [
            "offline (no device): re-scan the archived R3 rt_output1.npy at every byte "
            "shift against reference-a-variant to rule out a clipped/shifted numeric write "
            "(done: the array is exactly zero, so no shift exists).",
            "future device run (separate freeze/authorization): change only the task1 "
            "RV32 program, not the FBS: a probe-free minimal real-compute program that "
            "writes a deterministic function of the shared input to io_addr[1] and uses no "
            "internal buffer. Nonzero output1 then attributes io_addr[1]+export; an exact "
            "zero isolates the export path from internal/input binding.",
            "future device run (separate freeze/authorization): capture priv_data[0], "
            "virt_addr, phys_addr, offset, core_id and both tasks' filled exec_params, "
            "per C-149 §4, before attributing any FBS field.",
        ],
    }
    return {
        "schema": SCHEMA,
        "model": c["model"],
        "model_sha256": c["model_sha256"],
        "model_file_size": c["model_file_size"],
        "layout": c["layout"],
        "sub_fbs_sha256": c["sub_fbs_sha256"],
        "command_sha256": c["command_sha256"],
        "weight": c["weight"],
        "summary": summary,
        "focus_checks": focus,
        "command_segments": segments,
        "weight_layout": weights,
        "vendor_reference_checks": vendor,
        "decision": decision,
        "scope": {
            "proves": [
                "Header/SubModel field values and their cross-carrier differences",
                "task1 output tensor / PlanCore / allocation / plan_offset / memory_info "
                "structural completeness",
                "command segment boundaries, NNRV/exec_params presence and non-overlap",
                "byte-identity of command image and weight file under an FBS-only edit",
            ],
            "does_not_prove": [
                "that task1 was loaded or started",
                "runtime-filled exec_params values or per-task output address isolation",
                "that host completion/export covers every task",
                "any numeric attribution for a candidate that was never run",
            ],
        },
    }


# --------------------------------------------------------------------------------------
# Offline numeric scan (no device, no markers)
# --------------------------------------------------------------------------------------


def numeric_scan(out_npy: str | Path, expected_npy: str | Path | None = None,
                 sibling_npy: str | Path | None = None) -> dict:
    """Probe-free scan of an archived device output array.

    Answers two questions that marker experiments cannot: (1) is the exported array
    *exactly* all-zero, and (2) does the array contain a clipped/shifted copy of a known
    reference (or of the sibling output) at any element offset?  Exact zeros plus "no
    shift matches" rules out a numeric write that merely landed at the wrong offset
    inside the exported window.
    """
    import numpy as np

    a = np.load(out_npy).astype("float32")
    rec = {
        "out_npy": str(Path(out_npy).resolve()),
        "shape": list(a.shape),
        "dtype": str(np.load(out_npy).dtype),
        "n_elements": int(a.size),
        "all_zero": bool(not np.any(a)),
        "nonzero": int(np.count_nonzero(a)),
        "max_abs": float(np.abs(a).max()) if a.size else 0.0,
        "finite": bool(np.isfinite(a).all()),
    }
    candidates = []
    if expected_npy and Path(expected_npy).exists():
        candidates.append(("expected", np.load(expected_npy).astype("float32")))
    if sibling_npy and Path(sibling_npy).exists():
        candidates.append(("sibling", np.load(sibling_npy).astype("float32")))
    shifts = {}
    for name, ref in candidates:
        if ref.shape != a.shape:
            shifts[name] = {"shape_mismatch": [list(ref.shape), list(a.shape)]}
            continue
        flat_a = a.ravel()
        flat_r = ref.ravel()
        # k > 0 means "a is ref delayed by k elements" (a[k:] == ref[:n-k]).
        # Reject degenerate tiny overlaps that would compare only a handful of zeros.
        min_overlap = max(16, flat_a.size // 8)
        best = None
        for k in range(0, flat_a.size):
            if k == 0:
                seg_a, seg_r = flat_a, flat_r
            else:
                seg_a, seg_r = flat_a[k:], flat_r[:flat_a.size - k]
            if seg_a.size < min_overlap:
                break
            err = float(np.abs(seg_a - seg_r).max())
            if best is None or err < best[1]:
                best = (k, err)
        shifts[name] = {
            "shape_ok": True,
            "min_overlap_elements": int(min_overlap),
            "best_shift_elements": best[0] if best else None,
            "best_max_abs_diff": best[1] if best else None,
            "max_abs_at_shift_zero": float(np.abs(flat_a - flat_r).max()),
            "any_shift_within_1e-3": bool(best and best[1] <= 1e-3),
        }
    rec["shift_scan"] = shifts
    return rec


# --------------------------------------------------------------------------------------
# Markdown rendering
# --------------------------------------------------------------------------------------


def render_markdown(rec: dict) -> str:
    if rec.get("schema") == SCHEMA + "-compare":
        return _render_compare(rec)
    lines = ["# Offline root audit: %s" % rec["model"], ""]
    lines += ["- model sha256: `%s`" % rec["model_sha256"],
              "- command sha256: `%s`" % rec["command_sha256"],
              "- weight: %s" % rec["weight"], ""]
    s = rec["summary"]
    lines += ["## Carrier summary", "",
              "| field | value |", "|---|---|",
              "| header npu / vrv | %s / %s |" % (s["header_npu"], s["header_vrv"]),
              "| npu_per_vrv | %s |" % s["npu_per_vrv"],
              "| graph outputs | %s |" % s["graph_outputs"],
              "| command / internal / weight size | %s / %s / %s |"
              % (s["command_size"], s["internal_size"], s["weight_size"]), ""]
    lines += ["## Static checks", ""]
    for group in ("focus_checks",):
        lines += ["### %s" % group, "", "| check | result |", "|---|---|"]
        lines += ["| %s | %s |" % (k, v) for k, v in rec[group].items()]
        lines.append("")
    lines += ["### command segments", "", "| check | result |", "|---|---|"]
    lines += ["| %s | %s |" % (k, v) for k, v in rec["command_segments"]["checks"].items()]
    lines.append("")
    lines += ["### weight layout", "", "| check | result |", "|---|---|"]
    lines += ["| %s | %s |" % (k, v) for k, v in rec["weight_layout"]["checks"].items()]
    lines.append("")
    if rec.get("vendor_reference_checks"):
        lines += ["### vendor-reference checks", "", "| check | result |", "|---|---|"]
        lines += ["| %s | %s |" % (k, v)
                  for k, v in rec["vendor_reference_checks"]["checks"].items()]
        lines.append("")
    d = rec["decision"]
    lines += ["## Decision", "",
              "- structural completeness: **%s**" % d["structural_completeness"],
              "- freezeable: **%s**" % d["freezeable"],
              "- verdict: **%s**" % d["verdict"], "", "### Blockers", ""]
    lines += ["- %s" % b for b in d["blockers"]]
    lines += ["", "### Next minimal evidence", ""]
    lines += ["- %s" % b for b in d["next_minimal_evidence"]]
    lines.append("")
    return "\n".join(lines)


def _render_compare(rec: dict) -> str:
    base_name = rec.get("base_name", "r3")
    lines = ["# Cross-carrier comparison (base: %s)" % base_name, ""]
    if rec["missing"]:
        lines += ["missing carriers: %s" % ", ".join(rec["missing"]), ""]
    lines += ["## Summaries", "",
              "| carrier | npu | npu_per_vrv | graph outputs | tasks (core:outputs/internals/id) | allocs (core/cmd) |",
              "|---|---|---|---|---|---|"]
    for name, s in rec["summaries"].items():
        tasks = "; ".join("%d:%s/%s/%s" % (t["plan_core"], t["outputs"], t["internals"],
                                           t["id"]) for t in s["tasks"])
        allocs = "; ".join("%s/%s" % (a["core"], a["cmd"]) for a in s["allocs"])
        lines.append("| %s | %s | %s | %s | %s | %s |"
                     % (name, s["header_npu"], s["npu_per_vrv"], s["graph_outputs"],
                        tasks, allocs))
    lines.append("")
    for name, d in rec["diffs_vs_base"].items():
        lines += ["## %s vs %s" % (name, base_name), "",
                  "| path | %s | %s |" % (base_name, name), "|---|---|---|"]
        for r in d["findings"]:
            lines.append("| `%s` | `%s` | `%s` |"
                         % (r["path"], r["base"], r["other"]))
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit")
    a.add_argument("--model", required=True)
    a.add_argument("--reference")
    a.add_argument("--weight")
    a.add_argument("--json", required=True)
    a.add_argument("--md")

    cp = sub.add_parser("compare")
    for name in CARRIERS:
        cp.add_argument("--" + name.replace("_", "-"), dest=name)
    cp.add_argument("--json", required=True)
    cp.add_argument("--md")

    cb = sub.add_parser("candidate")
    cb.add_argument("--model", required=True)
    cb.add_argument("--variable", required=True, choices=sorted(CANDIDATES))
    cb.add_argument("--weight")
    cb.add_argument("--out-rknn", required=True)
    cb.add_argument("--json", required=True)

    ns = sub.add_parser("numeric-scan")
    ns.add_argument("--out-npy", required=True)
    ns.add_argument("--expected-npy")
    ns.add_argument("--sibling-npy")
    ns.add_argument("--json", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "numeric-scan":
        rec = numeric_scan(args.out_npy, args.expected_npy, args.sibling_npy)
        Path(args.json).write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec[k] for k in ("shape", "dtype", "all_zero", "nonzero",
                                              "max_abs", "finite", "shift_scan")},
                         indent=1))
        return 0
    if args.cmd == "audit":
        rec = audit(args.model, args.reference, args.weight)
        Path(args.json).write_text(json.dumps(rec, indent=1, default=mc.json_default) + "\n")
        if args.md:
            Path(args.md).write_text(render_markdown(rec) + "\n")
        print(json.dumps({"model": rec["model"],
                          "structural_completeness": rec["decision"]["structural_completeness"],
                          "freezeable": rec["decision"]["freezeable"],
                          "verdict": rec["decision"]["verdict"],
                          "focus_checks": rec["focus_checks"],
                          "vendor_reference_checks": (
                              rec["vendor_reference_checks"]["checks"]
                              if rec["vendor_reference_checks"] else None)},
                         indent=1, default=mc.json_default))
        return 0 if rec["decision"]["structural_completeness"] == "PASS" else 1
    if args.cmd == "compare":
        paths = {name: getattr(args, name) for name in CARRIERS if getattr(args, name)}
        rec = compare_carriers(paths)
        Path(args.json).write_text(json.dumps(rec, indent=1, default=mc.json_default) + "\n")
        if args.md:
            Path(args.md).write_text(render_markdown(rec) + "\n")
        print(json.dumps({"base": rec["base"], "missing": rec["missing"],
                          "carriers": list(rec["summaries"])}, indent=1))
        return 0
    rec = build_candidate(args.model, args.variable, args.out_rknn, args.weight)
    Path(args.json).write_text(json.dumps(rec, indent=1, default=mc.json_default) + "\n")
    print(json.dumps({"variable": rec["variable"],
                      "candidate": rec["candidate"],
                      "exactly_declared_edits": rec["exactly_declared_edits"],
                      "command_unchanged": rec["command_unchanged"],
                      "weight_unchanged": rec["weight_unchanged"],
                      "static_all_pass": rec["static"]["all_pass"],
                      "freezeable": rec["freezeable"],
                      "verdict": rec["verdict"],
                      "blockers": rec["blockers"]}, indent=1, default=mc.json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
