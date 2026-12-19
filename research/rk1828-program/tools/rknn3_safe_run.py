#!/usr/bin/env python3
"""Safety harness for device probes — currently a NO-GO gate, not a launcher.

Review outcome that shaped this file: the earlier version converted "the runtime still
answers" into "safe to reclaim", and started the probe as an ordinary child process that
can release its own device fd on error/crash.  Both were wrong.  So this tool now:

  * REFUSES to launch any probe (A1 "controlled resource holder" is not implemented);
  * only offers read-only helpers: a per-run baseline check and device-query health log;
  * never emits a reclaim authorisation -- DMA quiescence is reported as `unknown`.

Every check uses a per-run log file and parses only the bytes written by *this* run, so a
historical checksum in a shared log can no longer satisfy a gate.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, uuid

ORACLE = "0x15ad8318e64ce586"


def run_new_log(cmd, log_path, timeout=180, held=None):
    """Run once into a fresh file.

    Returns a record that always carries the child's identity, so a timeout can never
    silently lose the holder information.  On timeout the child is NOT killed and is
    appended to `held` (the caller must stop issuing further device commands).
    """
    try:
        with open(log_path, "wb") as f:                  # fresh file, not append
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            status = "running"
            try:
                rc = p.wait(timeout=timeout)
                status = "exited"
            except subprocess.TimeoutExpired:
                rc = None
                status = "timeout_observed_not_killed"
        pid = p.pid
    except OSError as e:                                  # launch failure: structured
        rec = {"cmd": cmd, "pid": None, "exit_code": None, "status": "launch_failed",
               "error": str(e), "log": log_path,
               "log_bytes": os.path.getsize(log_path) if os.path.exists(log_path) else 0,
               "still_running": False}
        if held is not None:
            held.append(rec)
        return rec, ""
    text = open(log_path, "rb").read().decode("utf-8", "replace")
    rec = {"cmd": cmd, "pid": pid, "exit_code": rc, "status": status,
           "log": log_path, "log_bytes": os.path.getsize(log_path),
           "still_running": status != "exited"}
    if status != "exited" and held is not None:
        held.append(rec)
    return rec, text


def baseline_check(model, weight, inp, log_path, held):
    rec, text = run_new_log(["rknn3_model_test", model, weight, "0x1", inp, "", "0", "1",
                             "0", "path", "none", "1"], log_path, held=held)
    hits = text.count(ORACLE)
    rec.update({"oracle_hits_this_run": hits,
                "passed": rec.get("exit_code") == 0 and hits == 1})
    return rec


def device_health(model, log_path, held):
    """Stops issuing device commands at the first failure/timeout."""
    times, recs = [], []
    for i in range(3):
        t0 = time.time()
        rec, _ = run_new_log(["rknn3_model_info", model], log_path + ".%d" % i,
                             timeout=60, held=held)
        recs.append(rec)
        times.append(round(time.time() - t0, 1))
        if rec.get("exit_code") != 0:
            return {"ok": False, "times_s": times, "stopped_after_failure": i + 1,
                    "records": recs}
    return {"ok": True, "times_s": times, "records": recs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--launch-probe", default=None,
                    help="accepted for planning, but REFUSED until A1 is implemented")
    args = ap.parse_args()

    # Refuse BEFORE any device command: A1 is not satisfied.
    if args.launch_probe:
        print(json.dumps({"refused": True, "probe": args.launch_probe,
                          "reason": "A1 (controlled resource holder) is not satisfied; "
                                    "no device command was issued",
                          "device_commands_issued": 0}, indent=1))
        return 5

    os.makedirs(args.out, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    held: list[dict] = []

    base = baseline_check(args.model, args.weight, args.input,
                          os.path.join(args.out, "baseline-%s.log" % run_id), held)
    if not base["passed"]:
        rec = {"run_id": run_id, "baseline": base, "held_resources": held,
               "device_ops_stopped": True, "admission": {"verdict": "NO-GO"},
               "dma_quiescent": "unknown", "reclaim_authorized": False,
               "reason": "baseline failed or timed out; no further device commands issued"}
        json.dump(rec, open(os.path.join(args.out, "admission-%s.json" % run_id), "w"), indent=1)
        print(json.dumps(rec, indent=1))
        return 6
    health = device_health(args.model, os.path.join(args.out, "query-%s.log" % run_id), held)
    if not health["ok"]:
        rec = {"run_id": run_id, "baseline": base, "device_health": health,
               "held_resources": held, "device_ops_stopped": True,
               "stop_reason": "device query failed or timed out",
               "admission": {"verdict": "NO-GO"}, "dma_quiescent": "unknown",
               "reclaim_authorized": False}
        json.dump(rec, open(os.path.join(args.out, "admission-%s.json" % run_id), "w"), indent=1)
        print(json.dumps(rec, indent=1))
        return 7

    rec = {
        "run_id": run_id,
        "baseline": base,
        "device_health": health,
        "admission": {
            "A1_controlled_resource_holder": "NOT SATISFIED - not implemented; a plain "
                                             "child process can release its own device fd",
            "A2_bounded_observation": "implemented (timeout recorded, child not killed)",
            "A3_quiescence": "implemented as *observation only*",
            "A4_log_preservation": "implemented (per-run file, no PIPE)",
            "verdict": "NO-GO",
        },
        "dma_quiescent": "unknown",
        "reclaim_authorized": False,
        "why_no_reclaim": "service health is not DMA quiescence; only task-bound "
                          "completion/drain evidence or a verified DMA-stopping recovery "
                          "path would authorise reclaim",
        "probe_launched": False,
        "held_resources": held,
    }
    if args.launch_probe:
        rec["probe_launch_refused"] = ("A1 is not satisfied: refusing to start %s"
                                       % args.launch_probe)
    json.dump(rec, open(os.path.join(args.out, "admission-%s.json" % run_id), "w"), indent=1)
    print(json.dumps(rec, indent=1))
    return 5 if args.launch_probe else 0


if __name__ == "__main__":
    sys.exit(main())
