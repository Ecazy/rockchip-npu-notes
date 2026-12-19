#!/usr/bin/env python3
"""Bind each Task/core to its exact command, weight and internal ranges (offline).

Consumes layout.json (rk1828_multicore_layout.py), reads the model/weight files and emits
hashes plus contiguous-range checks.  This is a metadata/binding manifest only; it does
not execute or validate scheduling.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_min_container as mc


def sha_range(data: bytes, off: int, size: int) -> str:
    return hashlib.sha256(data[off:off + size]).hexdigest()


def build(layout: dict, model: str, weight: str) -> dict:
    d = layout["derived"]
    m = Path(model).read_bytes()
    w = Path(weight).read_bytes()
    lay = mc.top_layout_parse(m)
    # Each core has its own NNRV command segment.  Find the segment headers and slice the
    # file by the Task CommandSize; local entry/exec_params fields are reinterpreted
    # relative to each segment's own NNRV.
    positions = []
    pos = m.find(b"NNRV")
    while pos >= 0:
        positions.append(pos)
        pos = m.find(b"NNRV", pos + 1)
    rows = []
    for i, t in enumerate(d["core_entry_chain"]):
        if i >= len(positions):
            raise SystemExit("missing per-core NNRV segment header")
        start = positions[i]
        end = positions[i + 1] if i + 1 < len(positions) else len(m)
        cmd_alloc = t["command_size"]
        if end - start != cmd_alloc:
            raise SystemExit("core%d segment size %d != CommandSize %d"
                             % (i, end - start, cmd_alloc))
        w0 = struct.unpack_from("<12I", m, start)
        local_entry = w0[2]
        local_exec = w0[6]
        cmd_off = start + local_entry
        available = end - cmd_off
        if available <= 0:
            raise SystemExit("entry outside core segment")
        w_off = t["weight_global_offset"]
        w_size = t["weight_size"]
        if w_off + w_size > len(w):
            raise SystemExit("weight range outside weight file")
        rows.append({
            "plan_core": t["core"],
            "segment_nnrv_file_offset": start,
            "segment_file_range": [start, end],
            "segment_size": end - start,
            "local_entry_nnrv_relative": local_entry,
            "local_exec_params_nnrv_relative": local_exec,
            "local_exec_params_file_offset": start + local_exec,
            "entry_image_relative": local_entry + 0x10,
            "entry_file_offset": cmd_off,
            "entry_nnrv_global": start - positions[0] + local_entry,
            "command_alloc_size": cmd_alloc,
            "command_bytes_available_from_entry": available,
            "command_entry_sha256_16": sha_range(m, cmd_off, min(16, available)),
            "weight_payload_range": [w_off, w_off + w_size],
            "weight_size": w_size,
            "weight_sha256": sha_range(w, w_off, w_size),
            "internal_size": t["internal_size"],
        })
    # weight payloads have a 512-byte header before each payload; check global accounting
    payload_total = sum(r["weight_size"] for r in rows)
    return {"model": str(Path(model).resolve()), "weight": str(Path(weight).resolve()),
            "model_sha256": hashlib.sha256(m).hexdigest(),
            "weight_sha256": hashlib.sha256(w).hexdigest(),
            "weight_file_size": len(w), "model_file_size": len(m),
            "npu_per_vrv": layout["submodel"]["npu_per_vrv"],
            "task_count": len(rows), "bindings": rows,
            "command_image_range": [positions[0], positions[-1] + rows[-1]["segment_size"]],
            "checks": {"segment_count": len(positions),
                       "segment_count_matches_tasks": len(positions) == len(rows),
                       "command_alloc_sum": sum(r["command_alloc_size"] for r in rows),
                       "submodel_command_size": layout["submodel"]["command_size"],
                       "command_sum_matches": sum(r["command_alloc_size"] for r in rows) == layout["submodel"]["command_size"],
                       "segments_match_command_alloc": all(r["segment_size"] == r["command_alloc_size"] for r in rows),
                       "all_entries_inside_segments": all(r["command_bytes_available_from_entry"] >= 4 for r in rows),
                       "local_entries_equal": len({r["local_entry_nnrv_relative"] for r in rows}) == 1,
                       "weight_payload_sum": payload_total,
                       "weight_payload_plus_headers": payload_total + 512 * len(rows),
                       "weight_size_matches": payload_total + 512 * len(rows) == len(w)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    r = build(json.load(open(a.layout)), a.model, a.weight)
    Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({"task_count": r["task_count"],
                      "npu_per_vrv": r["npu_per_vrv"],
                      "checks": r["checks"],
                      "bindings": [{k: b[k] for k in ("plan_core", "segment_file_range",
                                                      "local_entry_nnrv_relative", "local_exec_params_nnrv_relative",
                                                      "entry_file_offset", "command_alloc_size",
                                                      "command_bytes_available_from_entry",
                                                      "weight_payload_range", "internal_size")}
                                   for b in r["bindings"]]}, indent=1))
    return 0 if all((v is True) for k, v in r["checks"].items() if isinstance(v, bool)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
