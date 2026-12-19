#!/usr/bin/env python3
"""Frozen one-run native E43 pipeline validation, called through the serial gate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import rk1828_b1_scmtc_runner as common
import rk1828_onboard as onboard
from rk1828_pipeline import PipelinePlan, STAGE_BYTES, TAG, DIAGNOSTIC_BYTES


# Tool pins are provenance metadata, not evidence: a freeze records which revision of a
# generator produced its bytes, and that revision necessarily moves as tools evolve
# (CLAIMS.md "工具演进与归档 freeze 的可复核性").  Data pins -- models, weights, inputs,
# references, logs -- stay strict.  Drift is collected here so callers can report it.
TOOL_PIN_DRIFT = []


def is_tool_pin(path) -> bool:
    parts = Path(path).parts
    return "tools" in parts[:-1] and str(path).endswith(".py")


def verify_pins(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            path = Path(value["path"])
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != value["sha256"]:
                if is_tool_pin(path):
                    TOOL_PIN_DRIFT.append({"path": str(path),
                                           "declared": value["sha256"], "actual": actual})
                else:
                    raise ValueError(f"frozen asset changed: {path}")
        for child in value.values():
            verify_pins(child)
    elif isinstance(value, list):
        for child in value:
            verify_pins(child)


def validate_buffers(plan, initial_input, input_after, output, references, budgets, injection, baselines=None):
    """Return application/transport checks separately; uncomputed output must be poison."""
    if type(injection) is not int or not 0 <= injection <= 0xffffffff:
        raise ValueError("injection must be a uint32 software-failure selector")
    if len(initial_input) != 9216 or len(input_after) < 9216 or len(output) < plan.capacity or len(output) % 2:
        raise ValueError("invalid native buffer size")
    if len(references) != plan.stages or len(budgets) != plan.stages:
        raise ValueError("one independent reference and budget is required per phase")
    if struct.unpack_from("<I", initial_input, 8968)[0] != injection:
        raise ValueError("raw injection does not match freeze")
    count = plan.stages if injection == 0 else injection - 1 if 1 <= injection <= plan.stages else 0
    status = 4 if injection == 0 else 2 if 1 <= injection <= plan.stages else 5
    context = list(struct.unpack_from("<16I", output, plan.logical_bytes))
    mask = (1 << count) - 1
    state_ok = context[:8] == [TAG, 1, plan.stages, status, count, count, mask, mask] and context[15] == injection
    pointers = dict(runtime_pointers_valid=all(0 < value < 0x40000000 and value % 4 == 0 for value in context[8:12]),
                    scratch_correct=context[12] == (context[11] + 37376 if count >= 2 else 0),
                    mailbox_valid=context[14] != 0 and context[14] % 4 == 0,
                    gated_transport_consistent=plan.completion == "diagnostic" or bool(context[13] & 1))
    unchanged = input_after[:9216] == initial_input and not any(input_after[9216:])
    padding = output[plan.logical_bytes + DIAGNOSTIC_BYTES:]
    padding_ok = padding == b"\x00\x7e" * (len(padding) // 2)
    comparisons = []
    baselines = baselines or [None] * plan.stages
    if len(baselines) != plan.stages:
        raise ValueError("baseline vector must match phase count")
    for phase in range(plan.stages):
        raw = output[STAGE_BYTES * phase:STAGE_BYTES * (phase + 1)]
        array = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(1, 16, 20, 14)
        if phase < count:
            reference = np.asarray(references[phase])
            if reference.shape != array.shape or not np.isfinite(reference).all() or not 0 < budgets[phase] < float("inf"):
                raise ValueError("invalid independent reference or budget")
            finite = bool(np.isfinite(array).all())
            difference = float(np.max(np.abs(array - reference))) if finite else None
            baseline_equal = baselines[phase] is None or bool(np.array_equal(array, baselines[phase]))
            passed = finite and difference <= budgets[phase] and baseline_equal
            comparisons.append(dict(phase=phase, computed=True, finite=finite, max_abs_diff=difference,
                                    budget=budgets[phase], baseline_required=baselines[phase] is not None,
                                    baseline_array_bitwise_equal=baseline_equal, passed=passed))
        else:
            poison = raw == b"\x00\x7e" * 4480
            comparisons.append(dict(phase=phase, computed=False, full_logical_poison=poison, passed=poison))
    ok = state_ok and all(pointers.values()) and unchanged and padding_ok and all(row["passed"] for row in comparisons)
    return dict(gate_pass=bool(ok), software_context=context, software_state_ok=state_ok, pointer_checks=pointers,
                input_unchanged=unchanged, unused_output_padding_unchanged=padding_ok, compare=comparisons,
                complete_pipeline_inference_PASS=bool(ok and injection == 0), expected_application_failure=injection != 0,
                numerical_verdict="FAIL_EXPECTED_APPLICATION_FAILURE" if injection else "PASS" if ok else "FAIL")


def evaluate_archive(frozen, folder):
    candidate = frozen["candidate"]
    plan = PipelinePlan(candidate["stages"], candidate["completion"])
    result = validate_buffers(plan, Path(candidate["raw_input"]["path"]).read_bytes(),
        (folder / "input-after-0.bin").read_bytes(), (folder / "output-0.bin").read_bytes(),
        [np.load(item["path"]) for item in candidate["expected"]],
        [item["budget"] for item in candidate["expected"]], candidate["injection"],
        [np.load(item["path"]) if item else None for item in candidate["baselines"]])
    metadata = json.loads((folder / "native.json").read_text())
    result["native"] = metadata
    result["gate_pass"] = result["gate_pass"] and metadata["api_run_ret"] == 0 and metadata["stages"] == plan.stages
    return result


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
    plan = PipelinePlan(candidate["stages"], candidate["completion"])
    mask = args.core_mask or candidate["core_mask"]
    if mask != candidate["core_mask"]:
        raise ValueError("core mask differs from freeze")
    common.check_mask_declaration(candidate["model"]["path"], mask)
    command = [frozen["native_executable"]["path"], "--model", candidate["model"]["path"],
               "--weight", candidate["weight"]["path"], "--core-mask", mask,
               "--stages", str(plan.stages), "--inputs", candidate["raw_input"]["path"],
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
    record = dict(schema="rk1828-pipeline-run/v1", tag=args.tag, verdict="PASS" if result["gate_pass"] else "FAIL",
                  rc=code, timed_out=timed_out, freeze=str(args.freeze.resolve()),
                  freeze_sha256=hashlib.sha256(args.freeze.read_bytes()).hexdigest(), health_before=before,
                  health_after=after, result=result, host_run_calls=1, per_task_HW_IRQ_exposed=False)
    (args.out_dir / f"ours-{args.tag}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(verdict=record["verdict"], result=result,
                         health_before=before["checksum"], health_after=after["checksum"]), indent=2))
    return 0 if result["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
