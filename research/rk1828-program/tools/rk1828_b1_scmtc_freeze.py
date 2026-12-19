#!/usr/bin/env python3
"""Generate the B1 Task1-baseline and dual-Task freeze manifests.

All hashes are computed from local files; no device is touched.  The dual freeze must be
generated after the Task1 baseline output exists, so its cross-run baseline binding is
also fixed before any dual-Task device run.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_onboard as ob


def sha(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pin(p: str | Path) -> dict:
    return {"path": str(Path(p).resolve()), "sha256": sha(p), "bytes": Path(p).stat().st_size}


def health_block() -> dict:
    exe = shutil.which("rknn3_model_test") or "rknn3_model_test"
    return {
        "oracle": ob.HEALTH_ORACLE,
        "executable": pin(exe),
        "model": pin(ob.HEALTH_MODEL),
        "weight": pin(ob.HEALTH_WEIGHT),
        "input": pin(ob.HEALTH_INPUT),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--task0-baseline-output", required=True)
    ap.add_argument("--task1-baseline-output")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--single-model", required=True)
    ap.add_argument("--task1-weight", required=True)
    ap.add_argument("--task0-input", required=True)
    ap.add_argument("--task1-input", required=True)
    ap.add_argument("--task0-reference", required=True)
    ap.add_argument("--task1-reference", required=True)
    ap.add_argument("--reference-check-task0", required=True)
    ap.add_argument("--reference-check-task1", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    build = json.loads(Path(a.build).read_text())
    rc0 = json.loads(Path(a.reference_check_task0).read_text())
    rc1 = json.loads(Path(a.reference_check_task1).read_text())
    b0 = float(rc0["check"]["budget_refmax_over_256"])
    b1 = float(rc1["check"]["budget_refmax_over_256"])
    provenance = {
        "build": pin(a.build),
        "audit": pin(a.audit),
        "dual_command_provenance": pin(a.provenance),
        "layout": pin(a.layout),
        "prediction": pin(a.prediction),
        "reference_task0": pin(a.reference_check_task0),
        "reference_task1": pin(a.reference_check_task1),
        "source_single_model": pin(a.single_model),
        "emitter": pin(HERE / "rk1828_emit_minconv.py"),
        "builder": pin(HERE / "rk1828_b1_scmtc_build.py"),
        "runner": pin(HERE / "rk1828_b1_scmtc_runner.py"),
        "entry": pin(HERE / "rk1828_b1_scmtc_entry.py"),
    }
    hb = health_block()

    task1_freeze = {
        "schema": "rk1828-b1-scmtc-freeze/v1",
        "experiment": "B1 Task1 single-Task baseline",
        "frozen_at_local": "2026-11-28",
        "status": "frozen_for_single_attempt",
        "candidate": {
            "model": pin(a.single_model),
            "weight": pin(a.task1_weight),
            "inputs": [{"name": "input", **pin(a.task1_input)}],
            "expected": [{"task_index": 0, "name": "output",
                          **pin(a.task1_reference), "budget": b1}],
            "expected_shape": [1, 16, 20, 14],
            "single_output": True,
            "require_distinct_outputs": False,
            "core_mask": "0x2",
            "loops": 1,
            "timeout_s": 60,
        },
        "health": hb,
        "provenance": provenance,
        "run": {"runs": 1, "no_retry": True, "device_calls_per_run": 1},
        "acceptance": [
            "exit0 and global 'All 1 loops completed successfully'",
            "fresh output0 and health before/after oracle",
            "output shape (1,16,20,14), finite, non-zero",
            "max_abs_diff vs reference-b <= %.15g" % b1,
        ],
        "scope": "single-Task Task1 functional baseline; not M1/M2/M3",
    }
    p1 = out / "freeze-b1-task1-baseline.json"
    p1.write_text(json.dumps(task1_freeze, indent=1) + "\n")

    if a.task1_baseline_output:
        dual = {
            "schema": "rk1828-b1-scmtc-freeze/v1",
            "experiment": "B1 same-core dual-Task sequential execution and repeatability",
            "frozen_at_local": "2026-11-28",
            "status": "frozen_for_single_attempt",
            "candidate": {
                "model": pin(build["outputs"]["model"]["path"]),
                "weight": pin(build["outputs"]["weight"]["path"]),
                "inputs": [
                    {"name": "input0", **pin(a.task0_input)},
                    {"name": "input1", **pin(a.task1_input)},
                ],
                "expected": [
                    {"task_index": 0, "name": "output0", **pin(a.task0_reference), "budget": b0},
                    {"task_index": 1, "name": "output1", **pin(a.task1_reference), "budget": b1},
                ],
                "baseline_outputs": [
                    {"task_index": 0, **pin(a.task0_baseline_output)},
                    {"task_index": 1, **pin(a.task1_baseline_output)},
                ],
                "expected_shape": [1, 16, 20, 14],
                "single_output": False,
                "require_distinct_outputs": True,
                "core_mask": "0x2",
                "loops": 1,
                "timeout_s": 60,
            },
            "health": hb,
            "provenance": provenance,
            "run": {
                "planned_invocations": ["run1", "run2"],
                "runs": 2,
                "no_retry": True,
                "device_calls_per_run": 1,
                "run1_must_pass_before_run2": True,
            },
            "acceptance": [
                "two input paths accepted and two output files saved in one model_test call",
                "global 'All 1 loops completed successfully' and both loop output checksums present",
                "each output shape (1,16,20,14), finite, non-zero and within its own budget",
                "output0 vs reference-b and output1 vs reference-a-variant exceed their budgets",
                "output0 and output1 are mutually distinct beyond budget",
                "each output agrees with its corresponding single-Task baseline within the same budget",
                "two planned runs each pass; no failure retry",
                "per-Task hardware completion state is recorded as not exposed, never fabricated",
            ],
            "scope": "B1 same-core dual-Task functional completion/isolation/repeatability; not M2 dependency or M3",
        }
        p2 = out / "freeze-b1-dual.json"
        p2.write_text(json.dumps(dual, indent=1) + "\n")
        print(json.dumps({"task1_baseline_freeze": str(p1), "dual_freeze": str(p2),
                          "budgets": [b0, b1]}, indent=1))
    else:
        print(json.dumps({"task1_baseline_freeze": str(p1), "dual_freeze": None,
                          "budgets": [b0, b1]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
