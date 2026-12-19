#!/usr/bin/env python3
"""Frozen PCIe-VUART console command capture with the mandatory health gate.

This is the console counterpart to `rk1828_log_capture.py`.  The freezed command
must be exactly one of a small allowlist of endpoint shell commands that are
useful for read-only observation (`dmesg`, `dmesg -h`, `help`, `ulog_filter`,
or `rknpu3_load_test`).  The tool never accepts a command from the command line
and never enables a retry.

Why both this and `rknn-smi log` exist: the SMI log API and the PCIe-VUART
shell are different host-visible paths.  A failure of one is not evidence that
the other is unavailable.  Neither path is allowed to be described as numerical
computation or task-completion proof merely because a line was observed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_onboard as ob  # noqa: E402
import rk1828_log_capture as lc  # noqa: E402

# Read-only observations only.  `dmesg -c/-D/-E` are deliberately excluded:
# they clear or reconfigure the device logging backend and are not read-only.
_ALLOWED_CONSOLE_COMMANDS = (
    re.compile(r"help"),
    re.compile(r"dmesg"),
    re.compile(r"dmesg -h"),
    re.compile(r"ulog_filter"),
    re.compile(r"rknpu3_load_test(?:\s+\d+\s+\d+)?"),
)


def load_freeze(path: str) -> dict:
    f = json.loads(Path(path).read_text())
    cap = f.get("capture", {})
    argv = cap.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise SystemExit("capture.argv must be a non-empty string array")
    if Path(argv[0]).name != "rknn-console":
        raise SystemExit("capture.argv[0] must be the installed rknn-console")
    if len(argv) < 4 or argv[1] != "rk1820" or argv[2] != "run":
        raise SystemExit("only `rknn-console rk1820 run <command>` is allowed")
    shell_cmd = " ".join(argv[3:]).strip()
    if not any(rx.fullmatch(shell_cmd) for rx in _ALLOWED_CONSOLE_COMMANDS):
        raise SystemExit("console command is not in the read-only observation allowlist: %r"
                         % shell_cmd)
    if any(tok in shell_cmd for tok in ("|", ">", "<", "`", "$(", "\n", "\r")):
        raise SystemExit("shell composition is not allowed in the console command")
    assets_in = f.get("health_assets")
    if not isinstance(assets_in, dict):
        raise SystemExit("freeze.health_assets missing")
    missing = [k for k in lc.REQUIRED_HEALTH_ASSETS if k not in assets_in]
    if missing:
        raise SystemExit("freeze.health_assets missing required roles: %s" % missing)
    assets = {k: lc._check_frozen_asset(k, assets_in[k])
              for k in lc.REQUIRED_HEALTH_ASSETS}
    for label, env in lc.HEALTH_ENV.items():
        override = os.environ.get(env)
        if override and Path(override).resolve() != Path(assets[label]["path"]).resolve():
            raise SystemExit("environment override %s=%s does not match frozen %s"
                             % (env, override, assets[label]["path"]))
    oracle = f.get("expected_health_checksum")
    if not isinstance(oracle, str) or oracle.lower() != lc.HEALTH_ORACLE.lower():
        raise SystemExit("freeze.expected_health_checksum must be %s" % lc.HEALTH_ORACLE)
    f["_verified_health_assets"] = assets
    f["_health_oracle"] = oracle
    f["_tool_binding"] = lc._tool_binding_ok(
        f, entry_path=Path(__file__).resolve(),
        required_helpers=[HERE / "rk1828_onboard.py",
                          HERE / "rk1828_log_capture.py"])
    f["_executables"] = lc._executable_binding_ok(
        f, ["rknn3_model_test", "rknn-console"])
    if lc.resolve_command_path(argv[0]) != Path(f["_executables"]["rknn-console"]["path"]).resolve():
        raise SystemExit("capture.argv[0] is not the frozen rknn-console executable")
    return f


def run_capture(freeze_path: str, out_dir: str, tag: str, dry_run: bool = False) -> tuple[int, dict]:
    f = load_freeze(freeze_path)
    cap = f["capture"]
    argv = list(cap["argv"])
    outd = Path(out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    work = outd / ("wd-%s" % tag)
    work.mkdir(parents=True, exist_ok=True)
    if dry_run:
        print(json.dumps({"dry_run": True, "argv": argv,
                          "freeze": str(Path(freeze_path).resolve()),
                          "health_assets": f.get("_verified_health_assets", {})}, indent=1))
        return 0, {"dry_run": True, "argv": argv}

    started = time.time()
    rec = {"tag": tag, "freeze": str(Path(freeze_path).resolve()),
           "capture_argv": argv, "health_assets": f.get("_verified_health_assets", {}),
           "health_oracle": f.get("_health_oracle"),
           "tool_binding": f.get("_tool_binding"),
           "scope": "PCIe-VUART console command capture; observed text is not execution/completion proof"}
    # Pre-health failure must stop before any capture; keep this outside the
    # try/finally that owns only the post-run health gate.
    rec["health_before"] = ob.health_check(
        str(work), "before-%s" % tag,
        model=f["_verified_health_assets"]["health_model"]["path"],
        weight=f["_verified_health_assets"]["health_weight"]["path"],
        input_path=f["_verified_health_assets"]["health_input"]["path"],
        oracle=f["_health_oracle"],
        executable=f["_executables"]["rknn3_model_test"]["path"])
    try:
        stdout_path = outd / ("console-%s.log" % tag)
        with open(stdout_path, "wb") as fh:
            p = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, check=False,
                               timeout=float(cap.get("timeout_s", 90)))
        rec["capture_log"] = str(stdout_path)
        rec["capture_exit_code"] = p.returncode
        rec["capture_output"] = stdout_path.read_bytes().decode("utf-8", "replace")
    except subprocess.TimeoutExpired as exc:
        rec["capture_exit_code"] = None
        rec["capture_error"] = "timeout after %ss" % cap.get("timeout_s", 90)
        rec["capture_output"] = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    except OSError as exc:
        rec["capture_exit_code"] = None
        rec["capture_error"] = "capture process failed: %s" % exc
        rec["capture_output"] = ""
    finally:
        rec["health_after"] = ob.health_check(
            str(work), "after-%s" % tag,
            model=f["_verified_health_assets"]["health_model"]["path"],
            weight=f["_verified_health_assets"]["health_weight"]["path"],
            input_path=f["_verified_health_assets"]["health_input"]["path"],
            oracle=f["_health_oracle"],
            executable=f["_executables"]["rknn3_model_test"]["path"])

    parsed = lc.parse_log_text(rec.get("capture_output", ""), "console-stdout")
    rec["parsed"] = parsed
    rec["capture_process_ok"] = bool(rec.get("capture_exit_code") == 0
                                     and parsed["lines"] > 0
                                     and rec.get("health_before", {}).get("ok")
                                     and rec.get("health_after", {}).get("ok"))
    if not rec["capture_process_ok"]:
        rec["verdict"] = "CAPTURE_FAIL"
        rc = 2
    elif parsed["event_kinds"]:
        rec["verdict"] = "CAPTURE_PASS_WITH_NPU_EVENTS"
        rc = 0
    else:
        rec["verdict"] = "CAPTURE_PASS_NO_NPU_EVENTS"
        rc = 0
    (outd / ("console-observation-%s.json" % tag)).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec.get(k) for k in
                      ("tag", "capture_exit_code", "capture_process_ok", "verdict",
                       "parsed", "health_before", "health_after")}, indent=1))
    return rc, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="console1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rc, _ = run_capture(a.freeze, a.out_dir, a.tag, a.dry_run)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
