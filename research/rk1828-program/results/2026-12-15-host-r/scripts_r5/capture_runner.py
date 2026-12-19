#!/usr/bin/env python3
"""WO-3 stage R5 capture orchestrator (buffer snapshots + full-map stats).

Fixes from steady-1 failure:
  * BAR0 page setup is done with gdb scheduler-locking on (no other proxy thread runs
    during mprotect calls) and the entire setup/loop is inside try/finally that restores
    all protected pages;
  * cold mode finds BAR0 dynamically at the proxy's mmap@plt return points;
  * emergency restore runs even when gdb did not become ready;
  * tracefs is mounted rw inside the container before bpftrace starts.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parents[0]
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_onboard as ONB  # noqa: E402

ORACLE = "0x15ad8318e64ce586"
DEVICE = "/dev/pcie-rkep-0000:02:00.0"
LOCK = os.environ.get("RK1828_DEVICE_LOCK", "/tmp/rk1828-device.lock")
PROXY_MATCH = "rknn3_transfer_proxy_e8b2b4e1"
PROXY_BIN = "/usr/bin/rknn3_transfer_proxy"
IOCTL_PLT = 0x406AB0
MMAP_RETS = ["0x41edaa", "0x4211fa", "0x4461cc", "0x452686", "0x452d99", "0x453096", "0x45329d", "0x457cb2", "0x45870a", "0x458fd8", "0x459d90"]
MODEL = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
WEIGHT = "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
INPUT = str(ROOT / "results/2026-11-20-hw/input-fixed-20261120.npy")
BPF = ROOT / "results/2026-12-15-host-r/scripts/trace_kernel.bt"
GDB_PY = HERE / "gdb_capture.py"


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


def checksum_from_log(path):
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    ms = re.findall(r"baseline checksum: (0x[0-9a-fA-F]+)", txt)
    return ms[0] if ms else None


def run_model_test(log_path, timeout=420):
    cmd = ["/usr/bin/rknn3_model_test", MODEL, WEIGHT, "0x1", INPUT, "", "0", "1", "0", "path", "none", "1"]
    t0 = time.time()
    with open(log_path, "wb") as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    return {"cmd": cmd, "rc": p.returncode, "wall_s": round(time.time() - t0, 3),
            "checksum": checksum_from_log(str(log_path)), "log": str(log_path)}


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


def bar0_base(pid):
    maps = sorted((m for m in pcie_maps(pid) if m["perms"].startswith("rw")), key=lambda m: m["lo"])
    runs = []
    for m in maps:
        if runs and runs[-1][-1]["hi"] == m["lo"]:
            runs[-1].append(m)
        else:
            runs.append([m])
    cands = []
    for run in runs:
        for i in range(len(run)):
            for j in range(i, len(run)):
                if run[j]["hi"] - run[i]["lo"] == 0x400000:
                    cands.append(run[i]["lo"])
    return cands[0] if len(cands) == 1 else None


def emergency_restore(pid, pages, outdir=None):
    ranges = []
    if outdir is not None:
        rp = Path(outdir) / "gdb_protected_ranges.json"
        try:
            if rp.exists():
                ranges = json.loads(rp.read_text()).get("ranges", [])
        except Exception:
            ranges = []
    if not pages and not ranges:
        return {"attempted": False, "reason": "no pages/ranges known"}
    if not os.path.exists("/proc/%d" % pid):
        return {"attempted": False, "reason": "proxy not alive"}
    cmd = ["gdb", "-q", "-batch", "-nx", "-p", str(pid)]
    for r in ranges:
        lo = int(r["lo"]); hi = int(r["hi"])
        cmd += ["-ex", "call (int) mprotect((void*)%d, %d, 3)" % (lo, hi - lo)]
    for p in pages:
        if any(int(r["lo"]) <= int(p) < int(r["hi"]) for r in ranges):
            continue
        cmd += ["-ex", "call (int) mprotect((void*)%s, 4096, 3)" % p]
    cmd += ["-ex", "detach"]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=30, text=True)
        return {"attempted": True, "pages": pages, "ranges": ranges,
                "rc": r.returncode, "tail": r.stdout[-800:]}
    except Exception as e:
        return {"attempted": True, "pages": pages, "ranges": ranges, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--mode", choices=("cold", "steady"), required=True)
    ap.add_argument("--full-map-stats", action="store_true")
    args = ap.parse_args()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    result = {
        "run_id": args.run_id, "mode": args.mode,
        "lock_file": LOCK, "lock_text_while_held": lock_text,
        "device_node": DEVICE, "device_node_exists": os.path.exists(DEVICE),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "oracle": ORACLE,
        "health_assets": {
            "model": MODEL, "model_sha256": sha(MODEL),
            "weight": WEIGHT, "weight_sha256": sha(WEIGHT),
            "input": INPUT, "input_sha256": sha(INPUT),
        },
        "proxy_binary": PROXY_BIN, "proxy_binary_sha256": sha(PROXY_BIN),
        "bpftrace": str(BPF), "bpftrace_sha256": sha(BPF),
        "gdb_capture_python": str(GDB_PY), "gdb_capture_python_sha256": sha(GDB_PY),
        "ok": False,
    }
    if ("purpose=" + args.purpose) not in lock_text:
        result["error"] = "not under expected lock: %r" % lock_text
        write_json(outdir / "run.json", result)
        return 2
    if not os.path.exists(DEVICE):
        result["error"] = "device node missing"
        write_json(outdir / "run.json", result)
        return 2
    os.chdir(str(outdir))

    if args.mode == "steady":
        try:
            result["health_pre"] = ONB.health_check(str(outdir), "pre")
        except SystemExit as e:
            result["error"] = "health pre failed: %s" % e
            write_json(outdir / "run.json", result)
            return 1

    pids = subprocess.check_output(["pgrep", "-f", PROXY_MATCH], text=True).split()
    pids = [int(x) for x in pids if x.isdigit()]
    if len(pids) != 1:
        result["error"] = "expected one transfer proxy, got %r" % pids
        write_json(outdir / "run.json", result)
        return 2
    proxy_pid = pids[0]
    if subprocess.run(["pgrep", "-f", "^/usr/bin/rknn3_model_test"], stdout=subprocess.DEVNULL).returncode == 0:
        result["error"] = "rknn3_model_test still running before traced run"
        write_json(outdir / "run.json", result)
        return 2
    result["proxy_pid"] = proxy_pid
    result["proxy_cmdline"] = Path("/proc/%d/cmdline" % proxy_pid).read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    maps_pre = pcie_maps(proxy_pid)
    result["pre_pcie_mappings"] = [{"lo": hex(m["lo"]), "size": m["size"], "perms": m["perms"]} for m in maps_pre]
    if args.mode == "cold" and maps_pre:
        result["error"] = "cold mode requires an untouched first-client proxy; pre-existing pcie mappings: %s" % result["pre_pcie_mappings"]
        write_json(outdir / "run.json", result)
        return 2
    b0 = bar0_base(proxy_pid)
    result["bar_base_at_start"] = hex(b0) if b0 else None
    if args.mode == "steady" and b0 is None:
        result["error"] = "steady mode requires an existing 4MiB BAR0 mapping"
        write_json(outdir / "run.json", result)
        return 2

    # ---- start bpftrace ----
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
        try:
            bpf.terminate()
        except Exception:
            pass
        result["error"] = "bpftrace failed to attach"
        result["bpftrace_stderr"] = bpf_err.read_text(errors="replace")[-1500:]
        write_json(outdir / "run.json", result)
        return 3
    result["bpftrace_started"] = True
    time.sleep(0.5)

    # ---- start gdb tracer ----
    cfg_path = outdir / "gdb_config.json"
    write_json(cfg_path, {"pid": proxy_pid, "outdir": str(outdir), "ioctl_plt": hex(IOCTL_PLT),
                          "mmap_rets": MMAP_RETS, "mode": args.mode,
                          "bar_base": hex(b0) if (args.mode == "steady" and b0) else None,
                          "full_map_stats": bool(args.full_map_stats)})
    gdb_cmds = outdir / "gdb_cmds.gdb"
    gdb_cmds.write_text(
        "set pagination off\nset confirm off\nset debuginfod enabled off\n"
        "handle SIGSEGV stop print nopass\n"
        "python\nimport os\nexec(compile(open(%r).read(), %r, 'exec'))\nend\n"
        % (str(GDB_PY), str(GDB_PY)))
    gdb_env = dict(os.environ)
    gdb_env["R_GDB_CONFIG"] = str(cfg_path)
    gdb_log = open(outdir / "raw-gdb.log", "wb")
    gdb = subprocess.Popen(["gdb", "-q", "-batch", "-nx", "-x", str(gdb_cmds), "-p", str(proxy_pid)],
                           stdout=gdb_log, stderr=subprocess.STDOUT, env=gdb_env)
    ready_path = outdir / "gdb_ready.json"
    ready = None
    for _ in range(100):
        time.sleep(0.2)
        if gdb.poll() is not None:
            break
        if ready_path.exists():
            try:
                ready = json.loads(ready_path.read_text())
                if ready.get("ready"):
                    break
            except Exception:
                pass
    if not ready or not ready.get("ready"):
        result["error"] = "gdb tracer did not become ready"
        result["gdb_rc"] = gdb.poll()
        try:
            gdb.send_signal(signal.SIGINT)
            gdb.wait(timeout=5)
        except Exception:
            pass
        gdb_log.close()
        # restore any pages if a bar state or ready record exists
        bar_state = None
        if (outdir / "gdb_bar_state.json").exists():
            try:
                bar_state = json.loads((outdir / "gdb_bar_state.json").read_text())
            except Exception:
                pass
        pages = (bar_state or {}).get("pages") or (ready or {}).get("pages") or []
        result["emergency_restore"] = emergency_restore(proxy_pid, pages, outdir)
        try:
            bpf.send_signal(signal.SIGINT)
            bpf.wait(timeout=5)
        except Exception:
            pass
        write_json(outdir / "run.json", result)
        return 4
    result["gdb_ready"] = ready

    # ---- recorded vendor run ----
    time.sleep(0.1)
    traced = run_model_test(outdir / "model_test.log")
    result["traced"] = traced
    try:
        if (outdir / "rt_output0.npy").exists():
            shutil.copyfile(outdir / "rt_output0.npy", outdir / "traced_rt_output0.npy")
    except Exception as e:
        result["traced_copy_error"] = str(e)
    time.sleep(0.4)
    try:
        gdb.send_signal(signal.SIGINT)
        gdb.wait(timeout=30)
    except subprocess.TimeoutExpired:
        result["gdb_timeout"] = True
        try:
            gdb.send_signal(signal.SIGINT)
            gdb.wait(timeout=10)
        except Exception:
            result["gdb_force_stop"] = True
    gdb_log.close()
    result["gdb_rc"] = gdb.returncode
    cleanup_path = outdir / "gdb_cleanup.json"
    bar_state = None
    if (outdir / "gdb_bar_state.json").exists():
        try:
            bar_state = json.loads((outdir / "gdb_bar_state.json").read_text())
        except Exception:
            pass
    if cleanup_path.exists():
        result["gdb_cleanup"] = json.loads(cleanup_path.read_text())
    else:
        result["cleanup_missing"] = True
        pages = (bar_state or {}).get("pages") or (ready or {}).get("pages") or []
        result["emergency_restore"] = emergency_restore(proxy_pid, pages, outdir)

    try:
        bpf.send_signal(signal.SIGINT)
        bpf.wait(timeout=10)
    except subprocess.TimeoutExpired:
        bpf.terminate()
        try:
            bpf.wait(timeout=5)
        except Exception:
            bpf.kill()
    result["bpftrace_rc"] = bpf.returncode

    try:
        result["health_post"] = ONB.health_check(str(outdir), "post")
    except SystemExit as e:
        result["health_error"] = str(e)
        result["error"] = "health post failed"
        write_json(outdir / "run.json", result)
        return 1

    cleanup = result.get("gdb_cleanup", {})
    if args.mode == "cold":
        cold_sanity = bool(result.get("device_node_exists") and result.get("proxy_pid")
                           and not result.get("pre_pcie_mappings") and "purpose=" in lock_text)
        checks = {
            "cold_sanity_no_preexisting_bar0": cold_sanity,
            "traced_oracle": traced.get("rc") == 0 and traced.get("checksum") == ORACLE,
            "health_post": result.get("health_post", {}).get("ok") is True,
            "gdb_cleanup_all_restored": cleanup.get("all_restored") is True,
            "gdb_cleanup_no_errors": cleanup.get("errors") == [],
            "bpftrace_log_complete": (outdir / "raw-bpftrace.log").exists() and
                                     "R_TRACE_BEGIN" in (outdir / "raw-bpftrace.log").read_text(errors="replace") and
                                     "R_TRACE_END" in (outdir / "raw-bpftrace.log").read_text(errors="replace"),
            "model_test_log_has_oracle": checksum_from_log(str(outdir / "model_test.log")) == ORACLE,
        }
    else:
        checks = {
            "health_pre": result.get("health_pre", {}).get("ok") is True,
            "traced_oracle": traced.get("rc") == 0 and traced.get("checksum") == ORACLE,
            "health_post": result.get("health_post", {}).get("ok") is True,
            "gdb_cleanup_all_restored": cleanup.get("all_restored") is True,
            "gdb_cleanup_no_errors": cleanup.get("errors") == [],
            "bpftrace_log_complete": (outdir / "raw-bpftrace.log").exists() and
                                     "R_TRACE_BEGIN" in (outdir / "raw-bpftrace.log").read_text(errors="replace") and
                                     "R_TRACE_END" in (outdir / "raw-bpftrace.log").read_text(errors="replace"),
            "model_test_log_has_oracle": checksum_from_log(str(outdir / "model_test.log")) == ORACLE,
        }
    result["checks"] = checks
    result["ok"] = all(checks.values())
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(outdir / "run.json", result)
    print(json.dumps({"run_id": args.run_id, "mode": args.mode, "ok": result["ok"],
                      "checks": checks, "traced": traced,
                      "gdb_cleanup": cleanup,
                      "counts": {"bar": cleanup.get("bar_accesses"),
                                 "ioctl": cleanup.get("ioctl_hits"),
                                 "dma_dumps": cleanup.get("dma_dumps")}}, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
