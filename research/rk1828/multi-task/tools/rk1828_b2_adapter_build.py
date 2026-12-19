#!/usr/bin/env python3
"""Build a Task1-only adapter model: host Zfull (NCHW 16ch) -> adapter -> Y."""
from __future__ import annotations
import argparse, copy, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
B1 = REPO / "research" / "rk1828-program"
sys.path.insert(0, str(B1 / "tools")); sys.path.insert(0, str(HERE))
import rk1828_min_container as mc
import rk1828_build_multicore_shell as shell
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel
import rk1828_b2_build as b2


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c160-model", required=True)
    ap.add_argument("--emitter-build", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--task1-weight", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-weight", required=True)
    ap.add_argument("--out-build", required=True)
    ap.add_argument("--descriptor-dir", required=True)
    a = ap.parse_args()
    data, lay0, h0, s0 = b2.load(a.c160_model)
    base_cmd = data[lay0["network_offset"]:lay0["network_offset"] + lay0["command_size"]]
    build_rec = json.loads(Path(a.emitter_build).read_text())
    trace = json.loads(Path(a.trace).read_text())
    cmd, cmd_rec = b2.build_task1_command(base_cmd, build_rec, trace, 0x9200)
    cg = s0["compute_graphs"][0]
    by = {}
    for t in cg["tensors"]: by.setdefault(int(t["category"]), []).append(t)
    tsrc = cg["tasks"][0]
    zfull = copy.deepcopy(by[1][0])
    zfull.update({"name": "zfull", "connect": "zfull", "layout": 2,
                  "shape": [1, 16, 20, 14], "orig": [1, 16, 20, 14],
                  "stride": [4480, 280, 14, 1], "plan_size": 9216,
                  "plan_offset": 0, "plan_core": 0, "category": 1,
                  "surf_align": 1, "stride_align": 1})
    y = copy.deepcopy(by[2][0]); y.update({"name": "output1", "connect": "output1", "plan_core": 0})
    internal = copy.deepcopy(by[7][0]); internal.update({"name": "task_sub_0_internal", "plan_size": 46592, "plan_core": 0})
    hdr = copy.deepcopy(h0); hdr["hardware"] = {"target": "p1", "vrv": 1, "npu": 1}
    hdr["io_configs"][0]["inputs"] = [copy.deepcopy(zfull)]
    hdr["io_configs"][0]["outputs"] = [copy.deepcopy(y)]
    t = copy.deepcopy(tsrc); t.update({"id": 0, "type": 0, "plan_core": 0,
        "name": "task_sub_0_segment_0", "inputs": [0], "outputs": [1], "internals": [2],
        "commands": [[0, 127488]], "weights": [[512, 9728]]})
    t["memory_info"] = copy.deepcopy(tsrc["memory_info"])
    t["memory_info"].update({"cmd_ofs": 0, "cmd_size": 127488, "internal": 46592})
    sm = {"vrv_id": 0, "npu_per_vrv": 1, "inference_mode": 0,
          "command_size": 127488, "internal_size": 46592, "weight_size": 10240,
          "kvcache_size": 0,
          "compute_graphs": [{"mode": 0, "inputs": [0], "outputs": [1],
                              "tensors": [zfull, y, internal], "tasks": [t],
                              "allocs": [{"cmd": 127488, "internal": 46592,
                                          "weight": 10240, "kv": 0,
                                          "total": 127488 + 46592 + 10240, "core": 0}]}],
          "input_shape_infos": [[[1, 16, 20, 14]]]}
    hfbs = shell.build_header(hdr); sfbs = shell.build_submodel(sm)
    model, layout = mc.make_container(hfbs, sfbs, cmd, header_fbs_size=2048, sub_fbs_size=4096)
    Path(a.out_model).write_bytes(model)
    weight = Path(a.task1_weight).read_bytes(); Path(a.out_weight).write_bytes(weight)
    d = Path(a.out_model).read_bytes(); lay = mc.top_layout_parse(d)
    h = normalize_bytes(mc.dump_header(Header.GetRootAs(d, 0x50)))
    s = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(d, lay["sub_fbs_offset"])))
    built_cmd = d[lay["network_offset"]:lay["network_offset"] + lay["command_size"]]
    checks = {
        "npu1": int(h["hardware"]["npu"]) == 1,
        "input_nchw_16ch": h["io_configs"][0]["inputs"][0]["layout"] == 2
                           and h["io_configs"][0]["inputs"][0]["shape"] == [1, 16, 20, 14],
        "one_task": len(s["compute_graphs"][0]["tasks"]) == 1,
        "adapter_command": built_cmd == cmd,
        "internal_46592": int(s["compute_graphs"][0]["tasks"][0]["memory_info"]["internal"]) == 46592,
    }
    dd = Path(a.descriptor_dir); dd.mkdir(parents=True, exist_ok=True)
    (dd / "task1-adapter-descriptor.json").write_text(
        json.dumps({"task": s["compute_graphs"][0]["tasks"][0],
                    "input_tensor": s["compute_graphs"][0]["tensors"][0],
                    "output_tensor": s["compute_graphs"][0]["tensors"][1],
                    "adapter": cmd_rec}, indent=1) + "\n")
    rec = {"schema": "rk1828-b2-adapter-build/v1", "checks": checks,
           "model": {"path": str(Path(a.out_model).resolve()), "sha256": sha(a.out_model),
                     "bytes": len(model), "layout": lay},
           "weight": {"path": str(Path(a.out_weight).resolve()), "sha256": sha(a.out_weight)},
           "command": cmd_rec, "header": h, "submodel": s}
    Path(a.out_build).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"status": "PASS" if all(checks.values()) else "FAIL",
                      "model": rec["model"], "weight": rec["weight"],
                      "command_sha": hashlib.sha256(cmd).hexdigest()}, indent=1))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
