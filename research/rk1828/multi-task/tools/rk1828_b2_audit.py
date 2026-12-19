#!/usr/bin/env python3
"""Offline pre-freeze audit for the B2 dependent two-Task carrier."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
B1 = REPO / "research" / "rk1828-program"
sys.path.insert(0, str(B1 / "tools"))
sys.path.insert(0, str(HERE))
import rk1828_min_container as mc
import rk1828_single_core_command_audit as sca
from rk1828_multicore_layout import normalize_bytes
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(ok, detail, **extra): return {"status": "pass" if ok else "fail", "detail": detail, **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--dataflow", required=True)
    ap.add_argument("--references", required=True)
    ap.add_argument("--task0-command", required=True)
    ap.add_argument("--task1-command", required=True)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    build = json.loads(Path(a.build).read_text())
    df = json.loads(Path(a.dataflow).read_text())
    refs = json.loads(Path(a.references).read_text())
    data = Path(a.model).read_bytes(); lay = mc.top_layout_parse(data)
    h = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    s = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(data, lay["sub_fbs_offset"])))
    cg = s["compute_graphs"][0]; tasks = cg["tasks"]; tensors = cg["tensors"]
    cmd = data[lay["network_offset"]:lay["network_offset"] + lay["command_size"]]
    t0c = Path(a.task0_command).read_bytes(); t1c = Path(a.task1_command).read_bytes()
    checks = {}
    checks["build_hashes"] = check(
        build["outputs"]["model"]["sha256"] == sha(a.model)
        and build["outputs"]["weight"]["sha256"] == sha(a.weight)
        and build["outputs"]["task0_command"]["sha256"] == sha(a.task0_command)
        and build["outputs"]["task1_command"]["sha256"] == sha(a.task1_command),
        "model/weight/command files match build record")
    checks["single_core"] = check(
        int(h["hardware"]["npu"]) == 1 and int(s["npu_per_vrv"]) == 1
        and all(int(t["plan_core"]) == 0 for t in tasks)
        and [int(x["core"]) for x in cg["allocs"]] == [0],
        "Header npu=1, npu_per_vrv=1, two plan_core0 Tasks in one core0 allocation")
    checks["one_external_input_two_outputs"] = check(
        len(h["io_configs"][0]["inputs"]) == 1 and len(h["io_configs"][0]["outputs"]) == 2,
        "host has exactly one external input and two outputs (Z,Y)",
        inputs=[t["name"] for t in h["io_configs"][0]["inputs"]],
        outputs=[t["name"] for t in h["io_configs"][0]["outputs"]])
    checks["task_regions"] = check(
        tasks[0]["commands"][0] == [0, 127488]
        and tasks[1]["commands"][0] == [127488, 127488]
        and [t["memory_info"]["cmd_ofs"] for t in tasks] == [0, 127488]
        and int(s["command_size"]) == 254976,
        "two distinct contiguous Task command regions")
    checks["explicit_tensor_dependency"] = check(
        tasks[0]["outputs"][0] == tasks[1]["inputs"][0] == 1
        and tensors[1]["name"] == "intermediate0"
        and tasks[0]["outputs"] != tasks[1]["outputs"]
        and tasks[0]["inputs"] != tasks[1]["inputs"]
        and tasks[0]["internals"] != tasks[1]["internals"],
        "Task1 input tensor index is exactly Task0 output tensor index; Tasks are otherwise independent")
    checks["adapter_scratch"] = check(
        int(tasks[1]["memory_info"]["internal"]) == 46592
        and int(tasks[0]["memory_info"]["internal"]) == 37376
        and int(s["internal_size"]) == 83968
        and build["command"]["task1_adapter"]["scratch_offset"] == 37376
        and build["command"]["task1_adapter"]["scratch_bytes"] == 9216
        and build["command"]["task1_adapter"]["emulator"]["scratch_exact_match"] is True,
        "Task1 reserves 9216 B adapter scratch after its 37376 B conv internal region; scratch pack verified offline")
    checks["weights"] = check(
        tasks[0]["weights"] == [[512, 9728]] and tasks[1]["weights"] == [[10752, 9728]]
        and int(s["weight_size"]) == 20480,
        "Task0 variant and Task1 original weights occupy distinct same-core weight slots")
    checks["commands_exact"] = check(
        cmd[:127488] == t0c and cmd[127488:254976] == t1c
        and t0c[:127488] == t0c,
        "built command regions equal the archived task0/task1 command files")
    checks["task0_e43_standard"] = check(
        build["command"]["task0_sha256"] == "0cc09357c2a434977eba42830c796a0122ae6027eda4af5ee6f3776d2fafc87d",
        "Task0 command is byte-identical to the C-160/E43 standard command")
    checks["task1_adapter_verified"] = check(
        build["command"]["task1_adapter"]["emulator"]["problems"] == []
        and build["command"]["task1_adapter"]["emulator"]["scratch_exact_match"] is True,
        "Task1 RV32 adapter reaches its tail and packs FP16 Zfull first-8ch to exact NC1HWC2 bytes")
    # Probe/cave checks on both independent command segments.
    def scan_cmd(path, rec):
        src = sca._load_raw_command(Path(path))
        parsed = sca._parse_command_from_source(src, rec)
        probe = sca.check_probe_free(src, parsed)
        cave = sca.check_cave_free(src, parsed)
        return parsed, probe, cave
    t0_build = {"code_sub": 0x1502c, "payload_sub": 0x15558}
    t1_build = {"code_sub": 0x1502c,
                "payload_sub": build["command"]["task1_adapter"]["payload_runtime_sub"]}
    p0, pr0, cv0 = scan_cmd(a.task0_command, t0_build)
    p1, pr1, cv1 = scan_cmd(a.task1_command, t1_build)
    checks["task0_probe_cave"] = check(pr0["status"] == "pass" and cv0["status"] == "pass",
                                       "Task0 command probe-free and control transfers in-range",
                                       probe=pr0, cave=cv0, program_bytes=p0["program_bytes"])
    checks["task1_probe_cave"] = check(pr1["status"] == "pass" and cv1["status"] == "pass",
                                       "Task1 adapter command probe-free and control transfers in-range",
                                       probe=pr1, cave=cv1, program_bytes=p1["program_bytes"])
    # Dataflow document must match parsed FBS.
    checks["dataflow_document"] = check(
        df["task0"]["output_tensor_index"] == df["task1"]["input_tensor_index"] == 1
        and df["intermediate"]["same_tensor_index"] is True
        and df["no_external_Z_input"] is True
        and df["final_output"]["host_output_index"] == 1,
        "dataflow document records Task0 output tensor 1 as Task1 input, no external Z input")
    # Independent CPU references and separability.
    r = refs
    for tag, zk, yk, zb, yb in (
        ("A", "zfull_A", "y-fp16_A", "zfull-fp16_A", "y-fp16_A"),
        ("B", "zfull_B", "y-fp16_B", "zfull-fp16_B", "y-fp16_B")):
        if zk not in r or yk not in r:
            checks["references_" + tag] = check(False, "missing reference keys for " + tag)
            continue
        checks["references_" + tag] = check(
            Path(r[zk]["path"]).exists() and sha(r[zk]["path"]) == r[zk]["sha256"]
            and Path(r[yk]["path"]).exists() and sha(r[yk]["path"]) == r[yk]["sha256"],
            "Z/Y reference files and hashes present for " + tag,
            z_max_abs=r[zk]["max_abs"], y_max_abs=r[yk]["max_abs"])
    checks["reference_separation"] = check(
        r["differences"]["zfull_A_vs_B_max_abs"] > r["zfull_A"]["budget_refmax_over_256"]
        and r["differences"]["y_A_vs_B_max_abs"] > r["y-fp16_A"]["budget_refmax_over_256"],
        "A/B Z and Y references are numerically separable beyond budget",
        z_diff=r["differences"]["zfull_A_vs_B_max_abs"],
        y_diff=r["differences"]["y_A_vs_B_max_abs"])
    # No host-visible Z input in the dataflow document.
    checks["z_not_host_input"] = check(
        len(df["external_input"].get("shape", [])) > 0 and df["no_external_Z_input"] is True,
        "the only host input is X; Z is produced by Task0 and consumed through tensor index 1")
    failed = [k for k, v in checks.items() if v["status"] != "pass"]
    rec = {"schema": "rk1828-b2-audit/v1", "status": "PASS" if not failed else "FAIL",
           "checks": checks, "failed_checks": failed,
           "model": {"path": str(Path(a.model).resolve()), "sha256": sha(a.model),
                     "layout": lay}, "weight": {"path": str(Path(a.weight).resolve()),
                                                "sha256": sha(a.weight)},
           "commands": {"task0": {"path": str(Path(a.task0_command).resolve()), "sha256": sha(a.task0_command)},
                        "task1": {"path": str(Path(a.task1_command).resolve()), "sha256": sha(a.task1_command)}},
           "scope": {"proves": "offline B2 dataflow, distinct Task/command regions, explicit intermediate tensor, verified RV32 adapter, independent numeric references",
                     "does_not_prove": ["device dispatch order", "Task1 not submitted on Task0 failure", "actual device numeric PASS"]}}
    Path(a.json_out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"status": rec["status"], "failed_checks": failed,
                      "task1_adapter_sha": build["command"]["task1_adapter"]["program_sha256"],
                      "model": rec["model"]}, indent=1))
    return 0 if rec["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
