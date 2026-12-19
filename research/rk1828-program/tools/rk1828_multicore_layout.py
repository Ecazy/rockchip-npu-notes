#!/usr/bin/env python3
"""Offline structural parser for a multi-Task / multi-core RKNX container.

This does NOT execute the command image and does not certify scheduling.  It records:
  * Header hardware/IO metadata and SubModel task descriptors;
  * each task's plan_core, command vocabulary, command/weight/internal sizes;
  * the core-entry chain (core i entry = first code offset + sum of prior task command sizes);
  * validation that the task command sizes sum to SubModel.CommandSize.

Usage:
  python3 rk1828_multicore_layout.py --model m.rknn --json out.json
"""
from __future__ import annotations
import argparse, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rk1828_min_container as mc
from rk1828_trace_sub import parse_header
import rknn.fbs.Header as H
import rknn.fbs.SubModel as SM


def normalize_bytes(o):
    """Recursively decode FlatBuffers UTF-8 bytes to str; reject unknown objects."""
    if isinstance(o, bytes):
        return o.decode("utf-8")
    if isinstance(o, dict):
        return {k: normalize_bytes(v) for k, v in o.items()}
    if isinstance(o, list):
        return [normalize_bytes(v) for v in o]
    if isinstance(o, tuple):
        return [normalize_bytes(v) for v in o]
    return o


def parse(model: str) -> dict:
    d = Path(model).read_bytes()
    hdr = parse_header(d)
    hs = struct.unpack_from("<Q", d, 0x38)[0]
    desc = 0x50 + hs + struct.unpack_from("<Q", d, 0x48)[0]
    sf = desc + 0x58
    h = H.Header.GetRootAs(d, 0x50)
    s = SM.SubModel.GetRootAs(d, sf)
    hd = mc.dump_header(h)
    sd = mc.dump_submodel(s)
    tasks = []
    for ci, cg in enumerate(sd["compute_graphs"]):
        for t in cg["tasks"]:
            tasks.append({"compute_graph": ci, **t})
    cmds = [int(t["commands"][0][1]) for t in tasks]
    weights = [int(t["weights"][0][1]) if t["weights"] else 0 for t in tasks]
    internals = [int(t["memory_info"]["internal"]) for t in tasks]
    # parse_header().entry is NNRV-relative.  The actual first instruction sits 0x10
    # later in image-base-relative/sub-container coordinates (image_base = NNRV - 0x10).
    entry_nnrv0 = hdr["entry"]
    entry_image0 = entry_nnrv0 + 0x10
    file_base = hdr["sub_base"]
    chain = []
    off = 0
    woff = 0
    data = d
    for i, t in enumerate(tasks):
        wr = t["weights"][0]
        nnrv = entry_nnrv0 + off
        image = entry_image0 + off
        file_off = file_base + image
        first_insn = data[file_off:file_off + 4]
        chain.append({"core": int(t["plan_core"]),
                      "entry_nnrv_relative": nnrv,
                      "entry_image_relative": image,
                      "entry_file_offset": file_off,
                      "first_insn_hex": first_insn.hex(),
                      "command_size": cmds[i], "weight_region": t["weights"],
                      "weight_global_offset": woff + int(wr[0]),
                      "weight_size": int(wr[1]), "internal_size": internals[i]})
        off += cmds[i]
        woff += 512 + int(wr[1])
    return normalize_bytes({"model": str(Path(model).resolve()),
            "header": {"version": hdr["version"], "entry": hdr["entry"],
                       "sub_base": hdr["sub_base"], "exec_params_sub": hdr["exec_params_sub"],
                       "hardware": hd["hardware"], "io": hd["io_configs"]},
            "submodel": {"vrv_id": s.VrvId(), "npu_per_vrv": s.NpuNumberPerVrv(),
                         "inference_mode": s.InferenceMode(), "command_size": s.CommandSize(),
                         "internal_size": s.InternalSize(), "weight_size": s.WeightSize(),
                         "tasks": tasks},
            "derived": {"task_count": len(tasks),
                        "plan_cores": sorted({int(t["plan_core"]) for t in tasks}),
                        "command_sizes": cmds, "command_sum": sum(cmds),
                        "command_size_matches_submodel": sum(cmds) == s.CommandSize(),
                        "weights": weights, "weight_sum": sum(weights),
                        "internals": internals,
                        "core_entry_chain": chain,
                        "entry_chain_rule": "image_i = header_entry + 0x10 + sum(prior command_sizes); nnrv_i = image_i - 0x10; file_i = sub_base + image_i",
                        "entry_coordinate_note": "header_entry and entry_nnrv_relative are relative to NNRV magic; entry_image_relative is relative to image_base/sub-container (NNRV - 0x10); entry_file_offset is absolute file offset",
                        "weight_global_rule": "global_i = sum(prior task weight sizes) + weight_region.offset"}})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    r = parse(a.model)
    # Never str(bytes): FlatBuffers returns UTF-8 bytes and "b'p1'" would poison the
    # manifest.  json_default decodes bytes explicitly; other unknown types fail closed.
    Path(a.json).write_text(json.dumps(r, indent=1, default=mc.json_default) + "\n")
    print(json.dumps({"task_count": r["derived"]["task_count"],
                      "npu_per_vrv": r["submodel"]["npu_per_vrv"],
                      "plan_cores": r["derived"]["plan_cores"],
                      "command_sum": r["derived"]["command_sum"],
                      "command_size_matches_submodel": r["derived"]["command_size_matches_submodel"],
                      "core_entry_chain": r["derived"]["core_entry_chain"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
