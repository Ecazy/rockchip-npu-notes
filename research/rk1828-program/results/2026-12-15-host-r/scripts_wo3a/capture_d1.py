#!/usr/bin/env python3
"""D1 orchestrator: vendor golden snapshots on fresh boot, first client = rknn3_model_test.

gdb attaches to the vendor proxy and sets exactly one breakpoint: ioctl@plt filtered to
RAISE_IRQ_USER.  No page traps.  At the first RAISE breakpoint it takes the pre-RAISE
snapshot through the proxy's own mappings and writes raise_trigger.json.  A timed ptrace
helper (ptrace_snapshot) takes read-only snapshots at RAISE+50 ms and RAISE+3 s through
the same proxy mappings without code breakpoints.  Same bpftrace script as R is run for
the kernel timeline.  Health post-check is a new process after the traced client.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402
sys.path.insert(0, str(HERE))
import snapshot_common as SC  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
LOCK = "/tmp/rk1828-device.lock"
PROXY_MATCH = "rknn3_transfer_proxy_e8b2b4e1"
PROXY_BIN = "/usr/bin/rknn3_transfer_proxy"
IOCTL_PLT = 0x406AB0
MODEL = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT = str(ROOT / "results/2026-11-20-hw/input-fixed-20261120.npy")
ORACLE = "0x15ad8318e64ce586"
BPF = WIN / "scripts" / "trace_kernel.bt"
GDB_PY = HERE / "gdb_d1_raise.py"
PTRACE_SNAP = HERE / "ptrace_snapshot"
CONFIG_PATH = SC.DEVICE_CONFIG_PATH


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
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def checksum_from_log(p):
    try:
        txt = Path(p).read_text(errors="replace")
    except OSError:
        return None
    ms = re.findall(r"baseline checksum: (0x[0-9a-fA-F]+)", txt)
    return ms[0] if ms else None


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


def finalize_timed_snapshot(outdir: Path, tag: str, reason: str, t_anchor_ns: int,
                            mapping: dict):
    snap_dir = outdir / "snapshots"
    meta_path = snap_dir / ("meta_%s.json" % tag)
    meta = json.loads(meta_path.read_text())
    contents = {}
    for name in SC.FIXED_NAMES:
        contents[name] = (snap_dir / ("snap_%s_%s.bin" % (tag, name))).read_bytes()
    cfg = (snap_dir / ("snap_%s_config.bin" % tag)).read_bytes()
    return SC.write_snapshot(
        outdir, tag, reason, contents, cfg,
        int(meta["t_stopped_ns"]), int(meta["t_detached_ns"]),
        t_raise_anchor_ns=t_anchor_ns, helper_pid=int(meta["pid"]),
        extra={"capture": "ptrace_snapshot via vendor proxy mapping",
               "ptrace_meta": meta, "mapping": mapping})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True)
    os.chdir(str(outdir))
    (outdir / "snapshots").mkdir(exist_ok=True)
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    result = {
        "tool": "capture_d1.py", "run_id": args.run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "lock_text": lock_text, "device": DEVICE, "oracle": ORACLE,
        "pre_health_gate": "previous boot post-health oracle PASS (C-1855); first client on this boot must be traced vendor model_test",
        "proxy_binary": PROXY_BIN, "proxy_binary_sha256": sha(PROXY_BIN),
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
    premaps = pcie_maps(proxy_pid)
    result["proxy_pcie_maps_before"] = [{"lo": hex(m["lo"]), "size": m["size"], "perms": m["perms"]}
                                        for m in premaps]
    if premaps:
        result["errors"].append("D1 fresh-boot mode requires proxy with no pre-existing pcie mappings")
        write_json(outdir / "run.json", result); return 2
    if subprocess.run(["pgrep", "-f", "^/usr/bin/rknn3_model_test"],
                      stdout=subprocess.DEVNULL).returncode == 0:
        result["errors"].append("rknn3_model_test already running")
        write_json(outdir / "run.json", result); return 2

    # bpftrace same kernel timeline as R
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
        write_json(outdir / "run.json", result); return 3
    result["bpftrace_started"] = True
    time.sleep(0.3)

    # gdb attaches to proxy BEFORE model_test; only RAISE breakpoint, no page traps
    cfg_path = outdir / "gdb_config.json"
    write_json(cfg_path, {"pid": proxy_pid, "outdir": str(outdir), "mode": "d1",
                          "ioctl_plt": hex(IOCTL_PLT), "scripts_dir": str(HERE)})
    gdb_cmds = outdir / "gdb_cmds.gdb"
    gdb_cmds.write_text(
        "set pagination off\nset confirm off\nset debuginfod enabled off\n"
        "python\nimport os\nexec(compile(open(%r).read(), %r, 'exec'))\nend\n"
        % (str(GDB_PY), str(GDB_PY)))
    gdb_env = dict(os.environ); gdb_env["R_GDB_CONFIG"] = str(cfg_path)
    gdb_log = open(outdir / "raw-gdb.log", "wb")
    gdb = subprocess.Popen(["gdb", "-q", "-batch", "-nx", "-x", str(gdb_cmds),
                            "-p", str(proxy_pid)],
                           stdout=gdb_log, stderr=subprocess.STDOUT, env=gdb_env)
    ready_path = outdir / "gdb_ready.json"
    gready = None
    for _ in range(100):
        time.sleep(0.1)
        if gdb.poll() is not None:
            break
        if ready_path.exists():
            try:
                gready = json.loads(ready_path.read_text())
                if gready.get("ready"):
                    break
            except Exception:
                pass
    if not gready or not gready.get("ready"):
        result["errors"].append("gdb D1 tracer did not become ready")
        try: gdb.terminate()
        except Exception: pass
        try: bpf.send_signal(signal.SIGINT); bpf.wait(timeout=5)
        except Exception: pass
        write_json(outdir / "run.json", result); gdb_log.close(); return 4
    result["gdb_ready"] = gready

    timed = {"results": [], "errors": [], "done": False}

    def timed_snapshots(trigger_path: Path):
        deadline = time.time() + 120
        while not trigger_path.exists():
            if time.time() > deadline:
                timed["errors"].append("raise_trigger timeout"); return
            time.sleep(0.005)
        try:
            trig = json.loads(trigger_path.read_text())
            if not trig.get("mapping"):
                timed["errors"].append("raise_trigger has mapping=null: %r" % (trig,))
                return
        except Exception as e:
            timed["errors"].append("trigger parse: %r" % (e,)); return
        t_anchor = int(trig["t_anchor_ns"])
        mapping = trig["mapping"]
        timed["trigger"] = trig
        req_path = outdir / "snapshot_request.json"
        for tag, target, reason in [
            ("raise_plus_50ms", t_anchor + 50_000_000, "vendor RAISE+50ms"),
            ("raise_plus_3s", t_anchor + 3_000_000_000, "vendor RAISE+3s (same timepoint as D0.3 timeout)"),
        ]:
            while time.time_ns() < target:
                time.sleep(0.0005)
            t_send = time.time_ns()
            write_json(req_path, {"label": tag, "reason": reason,
                                  "t_requested_ns": t_send, "t_anchor_ns": t_anchor})
            try:
                # SIGWINCH stops the proxy under the already-attached gdb; gdb script
                # takes the snapshot through the proxy's own mapping via inferior write.
                os.kill(proxy_pid, signal.SIGWINCH)
            except Exception as e:
                timed["errors"].append("kill SIGUSR1 %s: %r" % (tag, e)); continue
            ack = outdir / ("snapshot_ack_%s.json" % tag)
            snap_json = outdir / "snapshots" / ("snap_%s.json" % tag)
            snap_deadline = time.time() + 8.0
            while time.time() < snap_deadline and not (ack.exists() and snap_json.exists()):
                time.sleep(0.002)
            if not (ack.exists() and snap_json.exists()):
                timed["errors"].append("timed snapshot %s not acknowledged within 8s" % tag)
                continue
            try:
                meta = json.loads(snap_json.read_text())
                timed["results"].append({"label": tag,
                                         "json": str(snap_json.relative_to(outdir)),
                                         "t_sent_ns": t_send,
                                         "delta_from_anchor_ms": meta.get("delta_from_anchor_ms"),
                                         "files": {k: v["sha256"] for k, v in meta.get("files", {}).items()},
                                         "ulog_strings_file": meta.get("ulog", {}).get("strings_file")})
            except Exception as e:
                timed["errors"].append("read snap %s: %r" % (tag, e))
        timed["done"] = True

    # Start traced vendor model_test as first client
    trigger_path = outdir / "raise_trigger.json"
    t_thread = threading.Thread(target=timed_snapshots, args=(trigger_path,), daemon=True)
    t_thread.start()
    model_log_path = outdir / "model_test.log"
    cmd = ["/usr/bin/rknn3_model_test", MODEL, WEIGHT, "0x1", INPUT, "", "0", "1", "0", "path", "none", "1"]
    t0 = time.time()
    with open(model_log_path, "wb") as mf:
        p = subprocess.Popen(cmd, stdout=mf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            rc = p.wait(timeout=180)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); rc = -9
            result["errors"].append("traced model_test timeout")
    model_done_ns = time.time_ns()
    result["traced"] = {"cmd": cmd, "rc": rc, "wall_s": round(time.time() - t0, 3),
                        "checksum": checksum_from_log(model_log_path),
                        "log": str(model_log_path), "done_ns": model_done_ns}
    if (outdir / "rt_output0.npy").exists():
        try:
            (outdir / "traced_rt_output0.npy").write_bytes((outdir / "rt_output0.npy").read_bytes())
        except Exception as e:
            result["errors"].append("copy rt_output0: %r" % (e,))
    # wait for pre? trigger / timed snapshots up to 3s after RAISE (or model end)
    t_thread.join(timeout=10)
    result["timed_snapshot_done"] = timed.get("done")
    result["timed_snapshot_errors"] = timed.get("errors", [])
    result["raise_trigger"] = timed.get("trigger")
    result["timed_snapshots"] = timed.get("results", [])
    if not result["timed_snapshot_done"]:
        result["errors"].append("timed snapshots did not complete")

    # Stop gdb/bpftrace (D1 gdb normally exited after detaching at the pre-RAISE point)
    try:
        if gdb.poll() is None:
            gdb.send_signal(signal.SIGINT)
        gdb.wait(timeout=20)
    except subprocess.TimeoutExpired:
        gdb.terminate()
        try: gdb.wait(timeout=5)
        except Exception: pass
    except Exception as e:
        result["errors"].append("gdb stop: %r" % (e,))
    gdb_log.close()
    result["gdb_rc"] = gdb.returncode
    try:
        bpf.send_signal(signal.SIGINT); bpf.wait(timeout=10)
    except subprocess.TimeoutExpired:
        bpf.terminate()
        try: bpf.wait(timeout=5)
        except Exception: bpf.kill()
    result["bpftrace_rc"] = bpf.returncode
    if (outdir / "gdb_cleanup.json").exists():
        result["gdb_cleanup"] = json.loads((outdir / "gdb_cleanup.json").read_text())

    # post-health as second client process
    health_error = None
    try:
        result["health_post"] = ONB.health_check(str(outdir), "post")
    except SystemExit as e:
        health_error = str(e)
        result["errors"].append("health post failed: %s" % health_error)
    pre_snap = outdir / "snapshots" / "snap_pre_raise.json"
    result["pre_raise_snapshot"] = json.loads(pre_snap.read_text()) if pre_snap.exists() else None
    cleanup = result.get("gdb_cleanup", {})
    checks = {
        "proxy_fresh_before_client": not premaps,
        "raise_triggered": bool(result.get("raise_trigger")),
        "pre_raise_snapshot": pre_snap.exists(),
        "timed_snapshots_present": all((outdir / "snapshots" / ("snap_%s.json" % tag)).exists()
                                       for tag in ("raise_plus_50ms", "raise_plus_3s")),
        "traced_oracle": rc == 0 and result["traced"].get("checksum") == ORACLE,
        "health_post": result.get("health_post", {}).get("ok") is True,
        "gdb_triggered_cleanup": cleanup.get("triggered") is True,
        "bpftrace_log_complete": (bpf_log.exists()
                                  and "R_TRACE_BEGIN" in bpf_log.read_text(errors="replace")
                                  and "R_TRACE_END" in bpf_log.read_text(errors="replace")),
    }
    result["checks"] = checks
    result["ok"] = all(checks.values()) and not result["errors"]
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(outdir / "run.json", result)
    print(json.dumps({"run_id": args.run_id, "ok": result["ok"], "checks": checks,
                      "errors": result["errors"], "traced": result["traced"]}, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
