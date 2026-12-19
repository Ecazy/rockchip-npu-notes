#!/usr/bin/env python3
"""Frozen, read-only device-log capture for RK1828 observation work.

Why this exists
---------------
The current dual-core carriers have no validated Core1 task status readback.  The
V1.2.0 endpoint exposes two other potential host-visible sources: its SMI log
collection API (`rknn-smi log -t collect`) and the PCIe VUART shell (`dmesg`).
This tool freezes one log-capture command, applies the mandatory vendor health
gate before/after the single invocation, and parses only the bytes returned by
that call.  It does **not** run a model, generate an FBS, or claim that a log
line proves execution/completion.

The command is not supplied on the command line.  It must be present as an
array in the freeze file, and is restricted to `rknn-smi log -t collect`.
That keeps an accidental shell command from becoming an unreviewed device
operation.

Usage:
  python3 rk1828_log_capture.py --freeze freeze-log-capture.json \
      --out-dir results/<date>/log-capture --tag log1
  python3 rk1828_log_capture.py --freeze ... --dry-run

Record: <out-dir>/observation-<tag>.json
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

# These are observation markers, not success predicates.  A line matching one of
# them establishes that the device emitted that record in the captured window.
RE_REQUEST_CORE = re.compile(
    r"request\[(?P<request>\d+)\]\s+core\[(?P<core>\d+)\].*?"
    r"INTR\[(?P<intr>0x[0-9a-fA-F]+)\].*?"
    r"HW_STATUS\[(?P<hw>0x[0-9a-fA-F]+)\].*?"
    r"CMD_STATUS\[(?P<cmd>0x[0-9a-fA-F]+)\].*?"
    r"WORK_CYCLE\[(?P<cycle>0x[0-9a-fA-F]+)(?:\((?P<cycle_dec>\d+)\))?\]"
)
RE_NPU_TASK = re.compile(
    r"NPU core:(?P<core>\d+)\s+task:(?P<task>\d+)(?P<rest>.*)$"
)
RE_IRQ_TASK = re.compile(
    r"IRQ for core\s*(?P<core>\d+)\s*,\s*task\s*(?P<task>\d+)", re.I
)
RE_IRQ_CORE = re.compile(
    r"IRQ for core\s*(?P<core>\d+)", re.I
)
RE_IRQ_ANY = re.compile(r"\birq handler\b", re.I)
RE_RESET = re.compile(
    r"Core\s+(?P<core>\d+)\s+reset:.*?pc:\s*(?P<pc>0x[0-9a-fA-F]+).*?"
    r"raw_status:\s*(?P<raw>0x[0-9a-fA-F]+)"
)
RE_TASK_TIMEOUT = re.compile(
    r"Task\s+(?P<task>\d+)\s+timeout.*?core\s+(?P<core>\d+).*?"
    r"task state:\s*(?P<state>\d+)"
)
RE_QUEUE = re.compile(
    r"(?:core\s+(?P<core>\d+).*?queue|task\s+(?P<task>\d+).*?core\s+(?P<core2>\d+))",
    re.I,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_frozen_asset(label: str, item: dict) -> dict:
    p = item.get("path")
    want = item.get("sha256")
    if not p or not want:
        raise SystemExit("freeze missing %s.path/sha256" % label)
    if not os.path.isfile(p):
        raise SystemExit("frozen %s missing: %s -- refusing device call" % (label, p))
    got = sha256_file(p)
    if got != want:
        raise SystemExit("frozen %s hash mismatch: %s != %s" % (label, got, want))
    return {"path": p, "sha256": got, "bytes": os.path.getsize(p)}


def _tool_binding_ok(f: dict, entry_path=None, required_helpers=None) -> dict:
    """Bind the executing tool and helper files to the reviewed freeze."""
    entry_path = Path(entry_path or __file__).resolve()
    required_helpers = [Path(p).resolve() for p in
                        (required_helpers or [HERE / "rk1828_onboard.py"])]
    tb = f.get("tool_binding")
    if not isinstance(tb, dict):
        raise SystemExit("freeze.tool_binding missing")
    entry = tb.get("entry")
    if not isinstance(entry, dict):
        raise SystemExit("freeze.tool_binding.entry missing")
    recorded_entry = Path(entry.get("path", "")).resolve()
    if recorded_entry != entry_path:
        raise SystemExit("freeze entry tool path %s != executing %s"
                         % (recorded_entry, entry_path))
    if not entry.get("sha256") or sha256_file(str(entry_path)) != entry["sha256"]:
        raise SystemExit("freeze entry tool hash mismatch: %s" % entry_path)
    helpers = tb.get("helpers")
    if not isinstance(helpers, list) or not helpers:
        raise SystemExit("freeze.tool_binding.helpers missing")
    seen = set()
    for item in helpers:
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise SystemExit("invalid helper binding: %r" % (item,))
        p = Path(item["path"]).resolve()
        if sha256_file(str(p)) != item["sha256"]:
            raise SystemExit("freeze helper hash mismatch: %s" % p)
        seen.add(p)
    for p in required_helpers:
        if p not in seen:
            raise SystemExit("freeze.tool_binding.helpers does not bind %s" % p)
    return {"entry": str(entry_path),
            "helpers": [str(x) for x in sorted(seen)]}


def resolve_command_path(command: str) -> Path:
    resolved = shutil.which(command)
    return Path(resolved or command).resolve()


def _executable_binding_ok(f: dict, required: list[str]) -> dict:
    ex = f.get("executables")
    if not isinstance(ex, dict):
        raise SystemExit("freeze.executables missing")
    bound = {}
    for name in required:
        item = ex.get(name)
        if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
            raise SystemExit("freeze.executables.%s missing/invalid" % name)
        p = Path(item["path"]).resolve()
        if not p.is_file():
            raise SystemExit("frozen executable missing: %s" % p)
        if sha256_file(str(p)) != item["sha256"]:
            raise SystemExit("frozen executable hash mismatch: %s" % p)
        bound[name] = {"path": str(p), "sha256": item["sha256"]}
    return bound


def load_and_check_freeze(path: str) -> dict:
    f = json.loads(Path(path).read_text())
    cmd = f.get("capture", {}).get("argv")
    if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
        raise SystemExit("freeze capture.argv must be a non-empty string array")
    if Path(cmd[0]).name != "rknn-smi":
        raise SystemExit("capture.argv[0] must be the installed rknn-smi")
    # Keep this to one exact, parameter-light command.  A frozen command that
    # can be extended with arbitrary rknn-smi options would defeat the review.
    dev = f.get("capture", {}).get("device_id", -1)
    if not isinstance(dev, int) or dev < -1:
        raise SystemExit("capture.device_id must be an integer >= -1")
    expected = ["rknn-smi", "log", "-t", "collect"]
    if dev >= 0:
        expected += ["-d", str(dev)]
    expected += ["-s", "{log_dir}"]
    if cmd != expected:
        raise SystemExit("capture.argv must be exactly %r (got %r)" % (expected, cmd))
    assets_in = f.get("health_assets")
    if not isinstance(assets_in, dict):
        raise SystemExit("freeze.health_assets missing")
    missing = [k for k in REQUIRED_HEALTH_ASSETS if k not in assets_in]
    if missing:
        raise SystemExit("freeze.health_assets missing required roles: %s" % missing)
    h = {}
    for label in REQUIRED_HEALTH_ASSETS:
        h[label] = _check_frozen_asset(label, assets_in[label])
    # The capture tool passes these explicit paths into health_check; reject a
    # process environment that would make the actual execution differ from the
    # frozen assets.
    for label, env in HEALTH_ENV.items():
        override = os.environ.get(env)
        if override and Path(override).resolve() != Path(h[label]["path"]).resolve():
            raise SystemExit("environment override %s=%s does not match frozen %s"
                             % (env, override, h[label]["path"]))
    oracle = f.get("expected_health_checksum")
    if not isinstance(oracle, str) or oracle.lower() != HEALTH_ORACLE.lower():
        raise SystemExit("freeze.expected_health_checksum must be %s" % HEALTH_ORACLE)
    f["_verified_health_assets"] = h
    f["_health_oracle"] = oracle
    f["_tool_binding"] = _tool_binding_ok(f)
    f["_executables"] = _executable_binding_ok(
        f, ["rknn3_model_test", "rknn-smi"])
    if resolve_command_path(cmd[0]) != Path(f["_executables"]["rknn-smi"]["path"]).resolve():
        raise SystemExit("capture.argv[0] is not the frozen rknn-smi executable")
    return f


def parse_log_text(text: str, source: str = "") -> dict:
    """Extract device-emitted event shapes without upgrading their semantics.

    In particular, `request[N]` is kept as a request id.  It is not copied into
    a task field because no evidence establishes request id == FBS task id.
    """
    records = {"request_core": [], "task_core": [], "npu_task": [],
               "irq": [], "reset": [], "timeout": [], "queue": []}
    lines = text.splitlines()
    for line in lines:
        m = RE_REQUEST_CORE.search(line)
        if m:
            d = m.groupdict()
            records["request_core"].append({
                "request": int(d["request"]), "core": int(d["core"]),
                "intr": d["intr"], "hw_status": d["hw"],
                "cmd_status": d["cmd"], "work_cycle": d["cycle"],
                "work_cycle_dec": int(d["cycle_dec"]) if d["cycle_dec"] else None,
                "source": source, "line": line,
            })
            continue
        m = RE_NPU_TASK.search(line)
        if m:
            d = m.groupdict()
            time_m = re.search(r"\btime:(\d+)\s+us\b", line)
            cycles_m = re.search(r"\bcycles:(\d+)\b", line)
            op_m = re.search(r"\bop:([^\s]+)", line)
            records["npu_task"].append({
                "core": int(d["core"]), "task": int(d["task"]),
                "op": op_m.group(1) if op_m else None,
                "time_us": int(time_m.group(1)) if time_m else None,
                "cycles": int(cycles_m.group(1)) if cycles_m else None,
                "source": source, "line": line,
            })
            continue
        m = RE_RESET.search(line)
        if m:
            d = m.groupdict()
            records["reset"].append({"core": int(d["core"]), "pc": d["pc"],
                                     "raw_status": d["raw"], "source": source,
                                     "line": line})
            continue
        m = RE_TASK_TIMEOUT.search(line)
        if m:
            d = m.groupdict()
            records["timeout"].append({"task": int(d["task"]), "core": int(d["core"]),
                                       "state": int(d["state"]), "source": source,
                                       "line": line})
            continue
        m = RE_IRQ_TASK.search(line)
        if m:
            records["task_core"].append({"core": int(m.group("core")),
                                         "task": int(m.group("task")),
                                         "kind": "irq_for_core_task",
                                         "source": source, "line": line})
            continue
        m = RE_IRQ_CORE.search(line)
        if m:
            records["irq"].append({"core": int(m.group("core")),
                                   "source": source, "line": line})
            continue
        m = RE_QUEUE.search(line)
        if m:
            d = m.groupdict()
            rec = {"source": source, "line": line}
            if d.get("core") is not None:
                rec["core"] = int(d["core"])
            if d.get("core2") is not None:
                rec["core"] = int(d["core2"])
            if d.get("task") is not None:
                rec["task"] = int(d["task"])
            records["queue"].append(rec)
            continue
        if RE_IRQ_ANY.search(line):
            records["irq"].append({"core": None, "source": source, "line": line})
    task_pairs = {(r["core"], r["task"]) for kind in ("task_core", "npu_task")
                  for r in records[kind]}
    request_pairs = {(r["core"], r["request"]) for r in records["request_core"]}
    return {
        "sources": [source] if source else [],
        "lines": len(lines),
        "records": records,
        "counts": {k: len(v) for k, v in records.items()},
        "core_ids": sorted({r["core"] for kind in records.values()
                            for r in kind if r.get("core") is not None}),
        "core_task_pairs": [{"core": c, "task": t}
                            for c, t in sorted(task_pairs)],
        "request_core_pairs": [{"core": c, "request": r}
                               for c, r in sorted(request_pairs)],
        "has_core1_event": any(r.get("core") == 1 for kind in records.values()
                                for r in kind),
        "has_request_core": bool(records["request_core"]),
        "has_task_core": bool(records["task_core"]),
        "has_npu_task": bool(records["npu_task"]),
        "has_irq": bool(records["irq"]),
        "event_kinds": [k for k, v in records.items() if v],
    }


def collect_capture_files(log_dir: str, started: float) -> list[dict]:
    out = []
    root = Path(log_dir)
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        st = p.stat()
        out.append({"path": str(p), "bytes": st.st_size,
                    "sha256": sha256_file(str(p)),
                    "fresh": st.st_mtime >= started - 1.0})
    return out


def _read_log_file(path: str) -> str:
    data = Path(path).read_bytes()
    return data.decode("utf-8", "replace")


def run_capture(freeze_path: str, out_dir: str, tag: str, dry_run: bool = False) -> tuple[int, dict]:
    f = load_and_check_freeze(freeze_path)
    cap = f["capture"]
    cmd = list(cap["argv"])
    outd = Path(out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    log_dir = str(outd / ("logs-%s" % tag))
    # The freeze must use a path placeholder so the caller cannot silently point
    # the command at a different directory.
    if "{log_dir}" in cmd:
        cmd = [x.replace("{log_dir}", log_dir) for x in cmd]
    else:
        raise SystemExit("capture.argv must contain the {log_dir} placeholder")
    if dry_run:
        print(json.dumps({"dry_run": True, "freeze": str(Path(freeze_path).resolve()),
                          "argv": cmd, "log_dir": log_dir,
                          "health_assets": f.get("_verified_health_assets", {})}, indent=1))
        return 0, {"dry_run": True, "argv": cmd}

    # Clear only this invocation's log directory; a previous run's files must
    # never be accepted as fresh evidence.
    if os.path.isdir(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)
    work = outd / ("wd-%s" % tag)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rec = {"tag": tag, "freeze": str(Path(freeze_path).resolve()),
           "capture_argv": cmd, "log_dir": log_dir,
           "health_assets": f.get("_verified_health_assets", {}),
           "health_oracle": f.get("_health_oracle"),
           "tool_binding": f.get("_tool_binding"),
           "scope": "read-only device-log capture; event presence is not execution proof"}
    # A pre-health failure must stop before any capture; therefore this call is
    # deliberately outside the try/finally that owns the post-run health gate.
    rec["health_before"] = ob.health_check(
        str(work), "before-%s" % tag,
        model=f["_verified_health_assets"]["health_model"]["path"],
        weight=f["_verified_health_assets"]["health_weight"]["path"],
        input_path=f["_verified_health_assets"]["health_input"]["path"],
        oracle=f["_health_oracle"],
        executable=f["_executables"]["rknn3_model_test"]["path"])
    try:
        log_path = outd / ("capture-%s.log" % tag)
        with open(log_path, "wb") as fh:
            p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, check=False,
                               timeout=float(cap.get("timeout_s", 90)))
        rec["capture_log"] = str(log_path)
        rec["capture_exit_code"] = p.returncode
        rec["capture_output"] = _read_log_file(str(log_path))
    except subprocess.TimeoutExpired as exc:
        rec["capture_exit_code"] = None
        rec["capture_error"] = "timeout after %ss" % cap.get("timeout_s", 90)
        rec["capture_output"] = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    except OSError as exc:
        rec["capture_exit_code"] = None
        rec["capture_error"] = "capture process failed: %s" % exc
        rec["capture_output"] = ""
    finally:
        # Mandatory: even a failed capture gets a post-run baseline.  A health
        # failure raises and blocks any subsequent device call.  Explicit
        # assets/oracle keep the executed baseline identical to the freeze.
        rec["health_after"] = ob.health_check(
            str(work), "after-%s" % tag,
            model=f["_verified_health_assets"]["health_model"]["path"],
            weight=f["_verified_health_assets"]["health_weight"]["path"],
            input_path=f["_verified_health_assets"]["health_input"]["path"],
            oracle=f["_health_oracle"],
            executable=f["_executables"]["rknn3_model_test"]["path"])

    files = collect_capture_files(log_dir, started)
    rec["capture_files"] = files
    parsed = {}
    for item in files:
        parsed[item["path"]] = parse_log_text(_read_log_file(item["path"]), item["path"])
    rec["parsed_files"] = parsed
    # Also parse the CLI's own stdout/stderr; some builds echo device text there.
    rec["parsed_stdout"] = parse_log_text(rec.get("capture_output", ""), "capture-stdout")
    all_counts = {k: 0 for k in ("request_core", "task_core", "npu_task",
                                 "irq", "reset", "timeout", "queue")}
    all_core_ids = set()
    all_task_pairs = set()
    all_request_pairs = set()
    for one in list(parsed.values()) + [rec["parsed_stdout"]]:
        for k, n in one["counts"].items():
            all_counts[k] += n
        all_core_ids.update(one["core_ids"])
        all_task_pairs.update((x["core"], x["task"]) for x in one["core_task_pairs"])
        all_request_pairs.update((x["core"], x["request"]) for x in one["request_core_pairs"])
    rec["event_summary"] = {
        "counts": all_counts,
        "core_ids": sorted(all_core_ids),
        "core_task_pairs": [{"core": c, "task": t}
                            for c, t in sorted(all_task_pairs)],
        "request_core_pairs": [{"core": c, "request": r}
                               for c, r in sorted(all_request_pairs)],
        "has_core1_event": 1 in all_core_ids,
        "has_request_core": all_counts["request_core"] > 0,
        "has_task_core": all_counts["task_core"] > 0,
        "has_npu_task": all_counts["npu_task"] > 0,
        "has_irq": all_counts["irq"] > 0,
    }
    fresh_nonempty = any(x["fresh"] and x["bytes"] > 0 for x in files)
    rec["capture_process_ok"] = (rec.get("capture_exit_code") == 0
                                 and rec.get("health_before", {}).get("ok")
                                 and rec.get("health_after", {}).get("ok"))
    rec["fresh_nonempty_log"] = fresh_nonempty
    if not rec["capture_process_ok"]:
        rec["verdict"] = "CAPTURE_FAIL"
        rc = 2
    elif not fresh_nonempty:
        rec["verdict"] = "CAPTURE_EMPTY"
        rc = 0
    else:
        any_event = any(v > 0 for v in all_counts.values())
        rec["verdict"] = "CAPTURE_PASS_WITH_NPU_EVENTS" if any_event else "CAPTURE_PASS_NO_NPU_EVENTS"
        rc = 0
    (outd / ("observation-%s.json" % tag)).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec.get(k) for k in
                      ("tag", "capture_exit_code", "capture_process_ok", "verdict",
                       "event_summary", "health_before", "health_after")}, indent=1))
    return rc, rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="log1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rc, _ = run_capture(a.freeze, a.out_dir, a.tag, a.dry_run)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
