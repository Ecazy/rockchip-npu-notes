#!/usr/bin/env python3
"""Single-call frozen entry for the offline-built `rknn3_profile_ops` harness.

This tool intentionally does not provide a generic device command interface.  It:
  1. verifies frozen model/weight/harness and health assets before any device call;
  2. runs one `rknn3_profile_ops` harness invocation with a frozen core mask/log level;
  3. captures stdout/stderr and parses per-op `NPU core:N task:M ...` and
     `Total(core N)` records;
  4. runs the mandatory health gate before and after;
  5. writes a record and never retries.

`profile_ops` performs layer-by-layer execution.  A parsed core/task/op record is
an observation of that execution mode only; it is not evidence for fused dual-core
scheduling, task completion, or numerical correctness.

Device use requires a reviewed freeze and explicit authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_onboard as ob  # noqa: E402

HEALTH_ORACLE = "0x15ad8318e64ce586"
REQUIRED_HEALTH_ASSETS = ("health_model", "health_weight", "health_input")
HEALTH_ENV = {
    "health_model": "RK1828_HEALTH_MODEL",
    "health_weight": "RK1828_HEALTH_WEIGHT",
    "health_input": "RK1828_HEALTH_INPUT",
}
RE_NPU_OP = re.compile(
    r"NPU core:(?P<core>\d+)\s+task:(?P<task>\d+).*?"
    r"\bop:(?P<op>\S+).*?\btime:(?P<time>\d+)\s+us\b.*?"
    r"\bcycles:(?P<cycles>\d+)"
)
RE_TOTAL_CORE = re.compile(r"Total\(core\s+(?P<core>\d+)\).*?NPU_Cycles:(?P<cycles>\d+)", re.I)
RE_OP_CYCLES_TABLE = re.compile(r"Bandwidth Table \(core\s+(?P<core>\d+)\)", re.I)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _asset(label: str, item: dict) -> dict:
    if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
        raise SystemExit("freeze asset %s missing path/sha256" % label)
    p = Path(item["path"]).resolve()
    if not p.is_file():
        raise SystemExit("frozen asset missing: %s" % p)
    got = sha256_file(str(p))
    if got != item["sha256"]:
        raise SystemExit("frozen asset hash mismatch %s: %s != %s"
                         % (label, got, item["sha256"]))
    return {"path": str(p), "sha256": got, "bytes": p.stat().st_size}


def _check_tool_binding(f: dict) -> dict:
    tb = f.get("tool_binding")
    if not isinstance(tb, dict):
        raise SystemExit("freeze.tool_binding missing")
    entry = tb.get("entry")
    if not isinstance(entry, dict):
        raise SystemExit("freeze.tool_binding.entry missing")
    this = Path(__file__).resolve()
    if Path(entry.get("path", "")).resolve() != this:
        raise SystemExit("freeze entry tool path mismatch")
    if entry.get("sha256") != sha256_file(str(this)):
        raise SystemExit("freeze entry tool hash mismatch")
    helpers = tb.get("helpers")
    if not isinstance(helpers, list) or not helpers:
        raise SystemExit("freeze.tool_binding.helpers missing")
    seen = set()
    for item in helpers:
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise SystemExit("invalid helper binding")
        p = Path(item["path"]).resolve()
        if sha256_file(str(p)) != item["sha256"]:
            raise SystemExit("freeze helper hash mismatch: %s" % p)
        seen.add(p)
    if (HERE / "rk1828_onboard.py").resolve() not in seen:
        raise SystemExit("freeze helpers must bind rk1828_onboard.py")
    return {"entry": str(this), "helpers": [str(x) for x in sorted(seen)]}


def load_freeze(path: str) -> dict:
    f = json.loads(Path(path).read_text())
    model = _asset("model", f.get("model"))
    weight = _asset("weight", f.get("weight"))
    harness = _asset("harness", f.get("harness"))
    if Path(harness["path"]).name != "rknn3_profile_ops_runner":
        raise SystemExit("frozen harness basename must be rknn3_profile_ops_runner")
    health_executable = _asset("health_executable", f.get("health_executable"))
    if Path(health_executable["path"]).name != "rknn3_model_test":
        raise SystemExit("frozen health_executable must be rknn3_model_test")
    try:
        core_mask = int(str(f["core_mask"]), 0)
    except Exception:
        raise SystemExit("freeze.core_mask must be an integer/hex string")
    if core_mask <= 0:
        raise SystemExit("freeze.core_mask must be nonzero")
    log_level = f.get("log_level")
    if not isinstance(log_level, int) or log_level not in (0, 1, 2):
        raise SystemExit("freeze.log_level must be 0/1/2")
    if f.get("shape_id") != 0:
        raise SystemExit("only static shape 0 is supported")
    expected_cores = (f.get("prediction") or {}).get("expected_per_op_cores")
    if (not isinstance(expected_cores, list) or not expected_cores
            or not all(isinstance(x, int) and x >= 0 for x in expected_cores)):
        raise SystemExit("freeze.prediction.expected_per_op_cores must be a non-empty int list")
    assets = {}
    raw_assets = f.get("health_assets")
    if not isinstance(raw_assets, dict):
        raise SystemExit("freeze.health_assets missing")
    for role in REQUIRED_HEALTH_ASSETS:
        if role not in raw_assets:
            raise SystemExit("freeze.health_assets.%s missing" % role)
        assets[role] = _asset(role, raw_assets[role])
    for role, env in HEALTH_ENV.items():
        override = os.environ.get(env)
        if override and Path(override).resolve() != Path(assets[role]["path"]).resolve():
            raise SystemExit("environment override %s does not match freeze" % env)
    oracle = f.get("expected_health_checksum")
    if not isinstance(oracle, str) or oracle.lower() != HEALTH_ORACLE.lower():
        raise SystemExit("freeze.expected_health_checksum must be %s" % HEALTH_ORACLE)
    tool_binding = _check_tool_binding(f)
    return {
        "raw": f,
        "model": model,
        "weight": weight,
        "harness": harness,
        "health_executable": health_executable,
        "core_mask": core_mask,
        "log_level": log_level,
        "health_assets": assets,
        "oracle": oracle,
        "expected_per_op_cores": expected_cores,
        "tool_binding": tool_binding,
    }


def parse_profile_output(text: str) -> dict:
    ops = []
    totals = []
    tables = []
    for line in text.splitlines():
        m = RE_NPU_OP.search(line)
        if m:
            d = m.groupdict()
            ops.append({"core": int(d["core"]), "task": int(d["task"]),
                        "op": d["op"], "time_us": int(d["time"]),
                        "cycles": int(d["cycles"]), "line": line})
            continue
        m = RE_TOTAL_CORE.search(line)
        if m:
            d = m.groupdict()
            totals.append({"core": int(d["core"]), "cycles": int(d["cycles"]),
                           "line": line})
            continue
        m = RE_OP_CYCLES_TABLE.search(line)
        if m:
            tables.append({"core": int(m.group("core")), "line": line})
    op_cores = sorted({x["core"] for x in ops})
    summary_cores = sorted({x["core"] for x in totals + tables})
    all_cores = sorted(set(op_cores) | set(summary_cores))
    pairs = sorted({(x["core"], x["task"]) for x in ops})
    return {
        "ops": ops,
        "totals": totals,
        "bandwidth_tables": tables,
        "op_core_ids": op_cores,
        "summary_core_ids": summary_cores,
        "core_ids": all_cores,
        "core_task_pairs": [{"core": c, "task": t} for c, t in pairs],
        "has_core0": 0 in op_cores,
        "has_core1": 1 in op_cores,
        "record_count": len(ops),
        "event_status": ("PER_CORE_TASK_RECORDS" if ops else
                         "CORE_SUMMARY_ONLY" if (totals or tables) else
                         "NO_PROFILE_RECORDS"),
    }


def run_entry(freeze_path: str, out_root: str, tag: str, dry_run: bool = False) -> tuple[int, dict]:
    f = load_freeze(freeze_path)
    outd = Path(out_root) / tag
    outd.mkdir(parents=True, exist_ok=True)
    cmd = [f["harness"]["path"],
           "--model", f["model"]["path"],
           "--weight", f["weight"]["path"],
           "--core-mask", hex(f["core_mask"]),
           "--log-level", str(f["log_level"]),
           "--shape-id", "0"]
    if dry_run:
        print(json.dumps({"dry_run": True, "argv": cmd,
                          "freeze": str(Path(freeze_path).resolve()),
                          "assets": {"model": f["model"], "weight": f["weight"],
                                     "harness": f["harness"],
                                     "health_executable": f["health_executable"]},
                          "health_assets": f["health_assets"],
                          "tool_binding": f["tool_binding"]}, indent=1))
        return 0, {"dry_run": True, "argv": cmd}

    work = outd / "wd"
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rec = {"tag": tag, "freeze": str(Path(freeze_path).resolve()),
           "argv": cmd, "core_mask": hex(f["core_mask"]),
           "log_level": f["log_level"], "shape_id": 0,
           "model": f["model"], "weight": f["weight"], "harness": f["harness"],
           "health_executable": f["health_executable"],
           "health_oracle": f["oracle"], "tool_binding": f["tool_binding"],
           "scope": "layer-by-layer profile observation only; not fused dual-core execution/completion proof"}
    # Pre-health is outside the capture try/finally: failure stops before device use.
    rec["health_before"] = ob.health_check(
        str(work), "before-%s" % tag,
        model=f["health_assets"]["health_model"]["path"],
        weight=f["health_assets"]["health_weight"]["path"],
        input_path=f["health_assets"]["health_input"]["path"],
        oracle=f["oracle"],
        executable=f["health_executable"]["path"])
    log_path = outd / ("profile-%s.log" % tag)
    try:
        with open(log_path, "wb") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, check=False,
                               timeout=float(f["raw"].get("timeout_s", 180)))
        rec["exit_code"] = p.returncode
        rec["log"] = str(log_path)
        rec["output"] = log_path.read_bytes().decode("utf-8", "replace")
        if p.returncode < 0:
            # A signal-terminated host child does not prove the device task
            # stopped.  Treat it exactly like a timeout: stop before post-health.
            rec["device_state"] = "UNKNOWN_STOP"
            rec["health_after"] = None
            rec["profile"] = parse_profile_output(rec.get("output", ""))
            rec["process_ok"] = False
            rec["distribution_evidence"] = "INCONCLUSIVE"
            rec["verdict"] = "PROFILE_DEVICE_UNKNOWN_STOP"
            (outd / "profile-record.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(json.dumps({k: rec.get(k) for k in
                              ("tag", "exit_code", "device_state", "verdict",
                               "profile", "health_before", "health_after")}, indent=1))
            return 2, rec
    except subprocess.TimeoutExpired as exc:
        # The host child deadline firing does not prove the device task stopped.
        # Do not submit a health (or any other) device task in this state.
        rec["exit_code"] = None
        rec["error"] = "profile_ops timeout"
        rec["device_state"] = "UNKNOWN_STOP"
        rec["health_after"] = None
        rec["output"] = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        rec["profile"] = parse_profile_output(rec.get("output", ""))
        rec["process_ok"] = False
        rec["distribution_evidence"] = "INCONCLUSIVE"
        rec["verdict"] = "PROFILE_DEVICE_UNKNOWN_STOP"
        (outd / "profile-record.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec.get(k) for k in
                          ("tag", "exit_code", "device_state", "verdict",
                           "profile", "health_before", "health_after")}, indent=1))
        return 2, rec
    except OSError as exc:
        # The harness did not start; there is no basis to submit a follow-up
        # device task merely to satisfy a post-health template.
        rec["exit_code"] = None
        rec["error"] = "profile_ops process failed: %s" % exc
        rec["device_state"] = "UNKNOWN_STOP"
        rec["health_after"] = None
        rec["output"] = ""
        rec["profile"] = parse_profile_output("")
        rec["process_ok"] = False
        rec["distribution_evidence"] = "INCONCLUSIVE"
        rec["verdict"] = "PROFILE_FAIL"
        (outd / "profile-record.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec.get(k) for k in
                          ("tag", "exit_code", "device_state", "verdict",
                           "profile", "health_before", "health_after")}, indent=1))
        return 2, rec

    # Normal process completion: the mandatory post-health gate still runs.
    rec["health_after"] = ob.health_check(
        str(work), "after-%s" % tag,
        model=f["health_assets"]["health_model"]["path"],
        weight=f["health_assets"]["health_weight"]["path"],
        input_path=f["health_assets"]["health_input"]["path"],
        oracle=f["oracle"],
        executable=f["health_executable"]["path"])

    rec["profile"] = parse_profile_output(rec.get("output", ""))
    rec["process_ok"] = (rec.get("exit_code") == 0
                         and rec.get("health_before", {}).get("ok")
                         and rec.get("health_after", {}).get("ok"))
    observed = set(rec["profile"]["op_core_ids"])
    expected = set(f["expected_per_op_cores"])
    rec["distribution"] = {
        "expected_per_op_cores": sorted(expected),
        "observed_per_op_cores": sorted(observed),
        "missing_per_op_cores": sorted(expected - observed),
        "extra_per_op_cores": sorted(observed - expected),
        "per_op_coverage_ok": expected.issubset(observed) and bool(expected),
        "summary_only": bool((rec["profile"]["totals"] or rec["profile"]["bandwidth_tables"])
                             and not rec["profile"]["ops"]),
    }
    rec["distribution_evidence"] = (
        "OBSERVED" if rec["process_ok"] and rec["distribution"]["per_op_coverage_ok"]
        else "INCONCLUSIVE")
    if not rec["process_ok"]:
        rec["verdict"] = "PROFILE_FAIL"
        rc = 2
    elif rec["distribution"]["per_op_coverage_ok"]:
        rec["verdict"] = "PROFILE_PASS_PER_CORE_TASK_RECORDS"
        rc = 0
    else:
        rec["verdict"] = "PROFILE_PASS_DISTRIBUTION_INCONCLUSIVE"
        rc = 0
    (outd / "profile-record.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec.get(k) for k in
                      ("tag", "exit_code", "process_ok", "verdict", "profile",
                       "health_before", "health_after")}, indent=1))
    return rc, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", default="p1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rc, _ = run_entry(a.freeze, a.out_root, a.tag, a.dry_run)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
