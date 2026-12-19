#!/usr/bin/env python3
"""Host control-layer supervisor for B2 failure propagation.

This runs the frozen Task0 candidate once.  It starts Task1 only when the fresh Task0
record is PASS and both health checks are ok.  In the B2 failure-injection run, Task0's
expected value is deliberately B while its input is A, so the Task0 acceptance verdict is
FAIL; the supervisor must then record FAILED and NOT invoke Task1.  This is a host
software-layer gate, not a claim about an unobserved per-Task hardware completion state.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
B1 = REPO / "research" / "rk1828-program"
ENTRY = B1 / "tools" / "rk1828_b1_scmtc_entry.py"


def load_record(out_root: Path, tag: str):
    p = out_root / tag / ("ours-%s.json" % tag)
    return p, (json.loads(p.read_text()) if p.exists() else None)


def run_entry(freeze: str, out_root: Path, tag: str, core_mask: str = "0x2"):
    cmd = [sys.executable, str(ENTRY), "--freeze", freeze,
           "--out-root", str(out_root), "--tag", tag, "--core-mask", core_mask]
    p = subprocess.run(cmd, capture_output=True, text=True)
    rec_path, rec = load_record(out_root, tag)
    return p.returncode, rec_path, rec, p.stdout, p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task0-freeze", required=True)
    ap.add_argument("--task1-freeze", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", default="failure")
    ap.add_argument("--core-mask", default="0x2")
    a = ap.parse_args()
    root = Path(a.out_root); root.mkdir(parents=True, exist_ok=True)
    t0_rc, t0_path, t0, t0_out, t0_err = run_entry(a.task0_freeze, root, "task0", a.core_mask)
    health_ok = bool(t0 and (t0.get("health_before") or {}).get("ok")
                     and (t0.get("health_after") or {}).get("ok"))
    t0_pass = bool(t0 and t0.get("verdict") == "PASS" and t0_rc == 0 and health_ok)
    task1_invoked = False
    t1_rc = t1_path = t1 = None
    t1_out = t1_err = None
    if t0_pass:
        # This path is intentionally not taken by the injected-failure freeze.
        task1_invoked = True
        t1_rc, t1_path, t1, t1_out, t1_err = run_entry(a.task1_freeze, root, "task1", a.core_mask)
    elif not health_ok:
        t0_status = "DEVICE_HEALTH_FAIL"
    else:
        t0_status = "FAILED"
    if not health_ok:
        t0_status = "DEVICE_HEALTH_FAIL"
    elif t0_pass:
        t0_status = "COMPLETED"
    else:
        t0_status = "FAILED"
    propagated = bool(t0_status == "FAILED" and not task1_invoked)
    rec = {
        "schema": "rk1828-b2-failure-injection/v1",
        "tag": a.tag,
        "freeze_task0": str(Path(a.task0_freeze).resolve()),
        "freeze_task1_unused": str(Path(a.task1_freeze).resolve()),
        "state_machine": {
            "PREPARED": True,
            "SUBMITTED": True,
            "RUNNING": True,
            "COMPLETED": t0_status == "COMPLETED",
            "FAILED": t0_status == "FAILED",
        },
        "task0": {"invoked": True, "child_exit_code": t0_rc,
                  "record_path": str(t0_path), "record": t0,
                  "status": t0_status,
                  "failure_reason": None if t0_pass else "injected_expected_value_mismatch"},
        "task1": {"invoked": task1_invoked, "child_exit_code": t1_rc,
                  "record_path": None if t1_path is None else str(t1_path),
                  "record": t1, "status": "NOT_SUBMITTED" if not task1_invoked else "INVOKED"},
        "final_result": {"normal_completion_reported": False if not t0_pass else True,
                         "task1_output_present": bool(t1_path and t1_path.exists())},
        "propagation": {"status": "PASS_HOST_SOFTWARE_LAYER" if propagated else "INCONCLUSIVE_OR_FAIL",
                        "task1_invocation_count": 1 if task1_invoked else 0,
                        "scope": "host control layer; not per-Task hardware completion or same-RV32-run failure injection"},
    }
    p = root / ("b2-failure-%s.json" % a.tag)
    p.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"verdict": rec["propagation"]["status"],
                      "task0_status": t0_status,
                      "task1_invoked": task1_invoked,
                      "task1_invocation_count": rec["propagation"]["task1_invocation_count"],
                      "record": str(p)}, indent=1))
    return 0 if propagated else 3


if __name__ == "__main__":
    raise SystemExit(main())
