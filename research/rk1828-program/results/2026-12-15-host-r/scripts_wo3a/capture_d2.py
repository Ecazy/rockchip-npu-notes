#!/usr/bin/env python3
"""D2 orchestrator: first-client runner v5 under the R-stage gdb page traps + bpftrace.

Handshake:
  1. fresh preflight (device, lock purpose, one proxy with 0 pcie-rkep maps)
  2. launch runner v5 with a start gate (it waits before open(DEV))
  3. launch bpftrace (same trace_kernel.bt as R) and gdb (ioctl breakpoint on libc ioctl)
  4. release runner start gate; runner maps bars, forks read-only snapshot helper, then
     raises SIGUSR1; gdb's SIGUSR1 stop callback installs the BAR0 page traps
  5. wait for runner evidence/HOLD marker; SIGINT gdb + bpftrace; write trace metadata
  6. if runner is in HOLD, keep this orchestrator alive (and ignore SIGINT/SIGTERM)
     so the HOLD process is not killed; only whole-machine power-off ends it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
DEVICE = "/dev/pcie-rkep-0000:02:00.0"
LOCK = "/tmp/rk1828-device.lock"
RUNNER = HERE / "p2_runner_v5.py"
GDB_PY = HERE / "gdb_trace_runner.py"
BPF = WIN / "scripts" / "trace_kernel.bt"
PROXY_MATCH = "rknn3_transfer_proxy_e8b2b4e1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    tmp = str(p) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def pcie_maps(pid):
    out = []
    try:
        for ln in open("/proc/%d/maps" % pid):
            parts = ln.split()
            if len(parts) >= 6 and parts[5] == DEVICE:
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                out.append({"lo": lo, "hi": hi, "size": hi - lo, "perms": parts[1]})
    except OSError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--reference", default=str(WIN / "cold-2"))
    ap.add_argument("--runner", default=str(RUNNER),
                    help="runner script to launch under the gdb page traps (default v5)")
    args = ap.parse_args()
    runner_path = Path(args.runner).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    gate = outdir / "gate"
    if gate.exists():
        for p in gate.iterdir():
            try: p.unlink()
            except Exception: pass
    gate.mkdir(exist_ok=True)
    os.chdir(str(outdir))
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    result = {
        "tool": "capture_d2.py", "run_id": args.run_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "lock_text": lock_text, "device": DEVICE, "oracle": "0x15ad8318e64ce586",
        "runner_script": str(runner_path), "runner_sha256": sha(runner_path),
        "gdb_script": str(GDB_PY), "gdb_script_sha256": sha(GDB_PY),
        "bpftrace_script": str(BPF), "bpftrace_sha256": sha(BPF),
        "ok": False, "checks": {}, "errors": [],
    }
    if os.geteuid() != 0:
        result["errors"].append("needs root inside container"); write_json(outdir / "run.json", result); return 2
    if not os.path.exists(DEVICE):
        result["errors"].append("device node missing"); write_json(outdir / "run.json", result); return 2
    if ("purpose=" + args.purpose) not in lock_text:
        result["errors"].append("not under expected lock: %r" % lock_text)
        write_json(outdir / "run.json", result); return 2
    pids = subprocess.check_output(["pgrep", "-f", "^" + PROXY_MATCH], text=True).split()
    pids = [int(x) for x in pids if x.isdigit()]
    if len(pids) != 1:
        result["errors"].append("expected one proxy, got %r" % pids)
        write_json(outdir / "run.json", result); return 2
    proxy_pid = pids[0]
    result["proxy_pid"] = proxy_pid
    pre_maps = pcie_maps(proxy_pid)
    result["proxy_pcie_maps_before"] = len(pre_maps)
    if pre_maps:
        result["errors"].append("proxy is not fresh: %s" % pre_maps)
        write_json(outdir / "run.json", result); return 2
    if subprocess.run(["pgrep", "-f", "^/usr/bin/rknn3_model_test"],
                      stdout=subprocess.DEVNULL).returncode == 0:
        result["errors"].append("rknn3_model_test already running")
        write_json(outdir / "run.json", result); return 2

    # 1. Start runner with start gate (it writes gate/runner_ready.json then waits for gate/go)
    runner_log = open(outdir / "runner.log", "wb")
    runner_cmd = [sys.executable, str(runner_path), "--run-id", args.run_id,
                  "--outdir", str(outdir), "--purpose", args.purpose,
                  "--reference", args.reference, "--gate-dir", str(gate),
                  "--trace-signal-gate"]
    runner = subprocess.Popen(runner_cmd, stdout=runner_log, stderr=subprocess.STDOUT)
    result["runner_pid"] = runner.pid
    # For analysis/analyze_r.py compatibility, the traced process is the runner (it
    # performs both client and device-proxy operations in this replay).
    result["proxy_pid"] = runner.pid
    result["traced_process"] = runner_path.name
    result["runner_cmd"] = runner_cmd
    ready_path = gate / "runner_ready.json"
    deadline = time.time() + 20
    while not ready_path.exists() and time.time() < deadline:
        if runner.poll() is not None:
            break
        time.sleep(0.02)
    if not ready_path.exists():
        result["errors"].append("runner did not reach start gate")
        try: runner.terminate()
        except Exception: pass
        write_json(outdir / "run.json", result); runner_log.close(); return 3
    rready = json.loads(ready_path.read_text())
    result["runner_ready"] = rready
    if rready.get("pid") != runner.pid:
        result["errors"].append("runner_ready pid mismatch %r vs %d" % (rready, runner.pid))
        write_json(outdir / "run.json", result); runner_log.close(); return 3

    # 2. bpftrace (same script as R)
    bpf_log = outdir / "raw-bpftrace.log"
    bpf_err = outdir / "raw-bpftrace.stderr"
    bpf = subprocess.Popen(["bpftrace", "-B", "none", "-o", str(bpf_log), str(BPF)],
                           stdout=subprocess.DEVNULL, stderr=open(bpf_err, "wb"))
    bpf_started = False
    for _ in range(50):
        time.sleep(0.2)
        if bpf.poll() is not None:
            break
        if bpf_log.exists() and "Attaching" in bpf_log.read_text(errors="replace"):
            bpf_started = True
            break
    if not bpf_started or bpf.poll() is not None:
        result["errors"].append("bpftrace failed to attach")
        try: bpf.terminate()
        except Exception: pass
        # runner is waiting at gate before any device action; release it? It would run
        # untraced; instead leave gate unset and let it time out/exits safely.
        try:
            runner.wait(timeout=130)
        except Exception:
            pass
        write_json(outdir / "run.json", result); runner_log.close(); return 3
    result["bpftrace_started"] = True
    time.sleep(0.3)

    # 3. gdb attached to runner before any device open; breakpoint on libc ioctl
    cfg_path = outdir / "gdb_config.json"
    write_json(cfg_path, {"pid": runner.pid, "outdir": str(outdir), "mode": "d2"})
    gdb_cmds = outdir / "gdb_cmds.gdb"
    gdb_cmds.write_text(
        "set pagination off\nset confirm off\nset debuginfod enabled off\n"
        "handle SIGSEGV stop print nopass\nhandle SIGUSR1 stop print nopass\n"
        "set follow-fork-mode parent\nset detach-on-fork on\n"
        "python\nimport os\nexec(compile(open(%r).read(), %r, 'exec'))\nend\n"
        % (str(GDB_PY), str(GDB_PY)))
    gdb_env = dict(os.environ); gdb_env["R_GDB_CONFIG"] = str(cfg_path)
    gdb_log = open(outdir / "raw-gdb.log", "wb")
    gdb = subprocess.Popen(["gdb", "-q", "-batch", "-nx", "-x", str(gdb_cmds),
                            "-p", str(runner.pid)],
                           stdout=gdb_log, stderr=subprocess.STDOUT, env=gdb_env)
    ready2 = outdir / "gdb_ready.json"
    gready = None
    for _ in range(100):
        time.sleep(0.1)
        if gdb.poll() is not None:
            break
        if ready2.exists():
            try:
                gready = json.loads(ready2.read_text())
                if gready.get("ready"):
                    break
            except Exception:
                pass
    if not gready or not gready.get("ready"):
        result["errors"].append("gdb tracer did not become ready")
        try: gdb.terminate()
        except Exception: pass
        try: bpf.send_signal(signal.SIGINT); bpf.wait(timeout=5)
        except Exception: pass
        try: runner.terminate()
        except Exception: pass
        write_json(outdir / "run.json", result); gdb_log.close(); runner_log.close(); return 4
    result["gdb_ready"] = gready

    # 4. release runner
    (gate / "go").write_text("go\n")
    result["runner_released_ns"] = time.time_ns()

    # 5. wait for runner HOLD marker or early exit
    hold_marker = outdir / "p2_hold_ready.txt"
    runner_done = False
    deadline = time.time() + 240.0
    while time.time() < deadline:
        if hold_marker.exists():
            runner_done = True; break
        if runner.poll() is not None:
            break
        time.sleep(0.05)
    result["runner_done_marker"] = runner_done
    result["runner_poll_after_wait"] = runner.poll()
    if not runner_done:
        result["errors"].append("runner finished without HOLD marker (rc=%r)" % runner.poll())
    # give gdb a moment to consume last events, then stop gdb + bpftrace
    time.sleep(0.2)
    try:
        gdb.send_signal(signal.SIGINT)
        gdb.wait(timeout=30)
    except subprocess.TimeoutExpired:
        result["gdb_timeout"] = True
        try: gdb.terminate()
        except Exception: pass
    except Exception as e:
        result["errors"].append("gdb stop: %r" % (e,))
    gdb_log.close()
    result["gdb_rc"] = gdb.returncode
    try:
        bpf.send_signal(signal.SIGINT)
        bpf.wait(timeout=10)
    except subprocess.TimeoutExpired:
        bpf.terminate()
        try: bpf.wait(timeout=5)
        except Exception: bpf.kill()
    result["bpftrace_rc"] = bpf.returncode
    cleanup_path = outdir / "gdb_cleanup.json"
    if cleanup_path.exists():
        result["gdb_cleanup"] = json.loads(cleanup_path.read_text())
    else:
        result["errors"].append("gdb_cleanup.json missing")
    if (outdir / "p2.json").exists():
        try:
            pj = json.loads((outdir / "p2.json").read_text())
            result["p2_status"] = pj.get("status")
            result["create_ack"] = pj.get("create_ack")
            result["snapshot_labels"] = [s.get("label") for s in pj.get("snapshots", [])]
        except Exception as e:
            result["errors"].append("p2.json parse: %r" % (e,))
    cleanup = result.get("gdb_cleanup", {})
    result["checks"] = {
        "runner_hold": bool(runner_done),
        "gdb_cleanup_all_restored": cleanup.get("all_restored") is True,
        "gdb_cleanup_no_errors": cleanup.get("errors") == [],
        "signal_gate_seen": cleanup.get("signal_gate_seen") is True,
        "bpftrace_log_complete": (bpf_log.exists() and "R_TRACE_BEGIN" in bpf_log.read_text(errors="replace")
                                  and "R_TRACE_END" in bpf_log.read_text(errors="replace")),
        "p2_evidence_saved": (outdir / "hold.json").exists() and (outdir / "p2.json").exists(),
    }
    result["ok"] = all(result["checks"].values()) and not result["errors"]
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(outdir / "run.json", result)
    print(json.dumps({"run_id": args.run_id, "ok": result["ok"], "checks": result["checks"],
                      "errors": result["errors"], "p2_status": result.get("p2_status"),
                      "create_ack": result.get("create_ack")}, indent=1), flush=True)

    if runner_done:
        # Mandatory HOLD: keep process tree/container alive; discard signals; only power-off ends it.
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGPIPE):
            try: signal.signal(sig, signal.SIG_IGN)
            except Exception: pass
        while True:
            time.sleep(3600)
    try:
        runner.wait(timeout=1)
    except Exception:
        pass
    runner_log.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
