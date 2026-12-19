#!/usr/bin/env python3
"""One global run, independent per-pipeline validation and explicit application aggregate."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from rk1828_pipeline import PipelinePlan
from rk1828_pipeline_run import verify_pins, validate_buffers, onboard, common


def evaluate_archive(frozen, folder):
    rows=frozen["candidate"]["pipelines"]
    metadata=json.loads((folder/"native.json").read_text())
    if len(rows) not in (1,2) or len(metadata["inputs"])!=len(rows) or len(metadata["outputs"])!=len(rows):
        raise ValueError("native pipeline I/O count mismatch")
    results=[]
    for i,row in enumerate(rows):
        plan=PipelinePlan(row["stages"],row["completion"])
        result=validate_buffers(plan,Path(row["raw_input"]["path"]).read_bytes(),
            (folder/f"input-after-{i}.bin").read_bytes(),(folder/f"output-{i}.bin").read_bytes(),
            [np.load(x["path"]) for x in row["expected"]],[x["budget"] for x in row["expected"]],
            row["injection"],[np.load(x["path"]) if x else None for x in row["baselines"]])
        result["pipeline_index"]=i
        results.append(result)
    ok=metadata["api_run_ret"]==0 and metadata["stages"]==rows[0]["stages"] and all(x["gate_pass"] for x in results)
    failure=any(row["injection"]!=0 for row in rows)
    return dict(gate_pass=bool(ok),pipelines=results,native=metadata,
        complete_all_pipelines_inference_PASS=bool(ok and not failure),
        expected_application_failure=failure,
        numerical_verdict="FAIL_EXPECTED_APPLICATION_FAILURE" if failure else "PASS" if ok else "FAIL",
        aggregation="Host reads independent software PIPE records; not device global IRQ merge")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    for option in ("--core-mask", "--rknn", "--weight", "--input"):
        parser.add_argument(option)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    frozen = json.loads(args.freeze.read_text())
    verify_pins(frozen)
    if frozen["health"]["oracle"] != onboard.HEALTH_ORACLE:
        raise ValueError("health oracle differs from the frozen vendor baseline")
    candidate = frozen["candidate"]
    plan = PipelinePlan(candidate["pipelines"][0]["stages"], candidate["pipelines"][0]["completion"])
    if any(row["stages"] != plan.stages for row in candidate["pipelines"]):
        raise ValueError("all native outputs must have the same stage count")
    mask = args.core_mask or candidate["core_mask"]
    if mask != candidate["core_mask"]:
        raise ValueError("core mask differs from freeze")
    common.check_mask_declaration(candidate["model"]["path"], mask)
    command = [frozen["native_executable"]["path"], "--model", candidate["model"]["path"],
               "--weight", candidate["weight"]["path"], "--core-mask", mask,
               "--stages", str(plan.stages), "--inputs", "#".join(row["raw_input"]["path"] for row in candidate["pipelines"]),
               "--out-dir", str(args.out_dir / "native")]
    if args.dry_run:
        return subprocess.run(command + ["--dry-run"], check=False).returncode
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def health(tag):
        health_assets = frozen["health"]
        try:
            return onboard.health_check(str(args.out_dir), tag, model=health_assets["model"]["path"],
                weight=health_assets["weight"]["path"], input_path=health_assets["input"]["path"],
                executable=health_assets["executable"]["path"], oracle=health_assets["oracle"])
        except SystemExit as error:
            print("DEVICE_HEALTH_LOST_STOP: " + str(error), flush=True)
            raise SystemExit(86)

    before = health("before-" + args.tag)
    started, timed_out = time.time(), False
    try:
        with (args.out_dir / f"ours-{args.tag}.log").open("wb") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                code = child.wait(timeout=candidate.get("timeout_s", 60))
            except subprocess.TimeoutExpired:
                timed_out = True
                child.kill()
                code = child.wait()
    finally:
        after = health("after-" + args.tag)
    result = dict(gate_pass=False)
    folder = args.out_dir / "native"
    if code == 0 and not timed_out and (folder / "native.json").exists():
        if (folder / "native.json").stat().st_mtime < started - 1:
            raise ValueError("stale native result")
        result = evaluate_archive(frozen, folder)
    record = dict(schema="rk1828-multi-pipeline-run/v1", tag=args.tag, verdict="PASS" if result["gate_pass"] else "FAIL",
                  rc=code, timed_out=timed_out, freeze=str(args.freeze.resolve()),
                  freeze_sha256=hashlib.sha256(args.freeze.read_bytes()).hexdigest(), health_before=before,
                  health_after=after, result=result, host_run_calls=1, per_task_HW_IRQ_exposed=False)
    (args.out_dir / f"ours-{args.tag}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(verdict=record["verdict"], result=result,
                         health_before=before["checksum"], health_after=after["checksum"]), indent=2))
    return 0 if result["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
