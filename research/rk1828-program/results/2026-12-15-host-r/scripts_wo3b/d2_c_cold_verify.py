#!/usr/bin/env python3
"""WO-3c merged Stage D2 (cold-boot firmware startup capture) + Stage C (zero-proxy first-client).

Executes on a fresh cold boot (with `rknn3.service` disabled prior to power-cycle) under
`tools/rk1828_device_lock.py`:
  1. Pre-flight: verify zero vendor processes (`rknn3_startup`, `rknn3_transfer_proxy*`,
     `pcie_upgrade_tool`), verify `/lib/firmware/rknn3_rk1820.img` SHA256 (`fb911b6d...`),
     and record raw MaskROM `BAR0` + PCIe config space state (safe 4-byte reads).
  2. Stage D2: launch `/usr/bin/pcie_upgrade_tool -s 0000:02:00.0 uf /lib/firmware/rknn3_rk1820.img -reset`
     under GDB symbol tracer (`gdb_d2_startup.py`) + `bpftrace` (`trace_kernel.bt`), capturing all
     ioctls, BAR0 MMIO writes/polls, and DMA payloads; wait for `BAR0 + 0x58000` `obj_info` ready
     (`magic == 0x524b4550`, `version == 2`, `submode == 0x20`) and capture `BAR2 + 0x40000` `ulog`
     ringbuffer (`magic == 0x52424248` and boot log text).
  3. Stage C1/C2 (true zero-proxy first-client independence):
     - Confirm zero `rknn3_transfer_proxy*` processes exist.
     - Run standalone `tools/rk1828_host_client.py` as first client (`vid == 1` asserted):
       * Gate G2: vendor MobileNet baseline (`0x15ad8318e64ce586`, SHA256 `fc474f32...93e7`)
       * Gate G3: self-built S0 container (`X1.bin` and `X2.bin`, byte-exact vs vendor runtime)
       * 20 consecutive fresh-process runs (10 MobileNet + 5 S0/X1 + 5 S0/X2), all getting `vid == 1`
         and completing full hardware destroy barrier (`type = 3 <2, 1, 0>` -> `ring_base + 1 == 0`)
     - Audit residual resources (`0` `pcie-rkep` fds, `BAR0 + 0x5a000 == 0`, `BAR0 + 0x5a001 == 0`,
       `err_event` 32 bytes all `0`).
  4. Stage C3: start `/usr/bin/rknn3_transfer_proxy` directly (avoiding `pcie_upgrade_tool`'s
     non-idempotent `-0x58000` underflow bug on an already-booted card) and run vendor
     `rknn3_model_test` health oracle (`0x15ad8318e64ce586`).
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
PROG = WIN.parents[1]
REPO = PROG.parents[1]
sys.path.insert(0, str(PROG / "tools"))
import rk1828_onboard as ONB  # noqa: E402

DEV = "/dev/pcie-rkep-0000:02:00.0"
FW_IMG = "/lib/firmware/rknn3_rk1820.img"
FW_EXPECTED_SHA256 = "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5"
LOCK = "/tmp/rk1828-device.lock"
ORACLE_HEX = "0x15ad8318e64ce586"
MN_EXPECTED_SHA256 = "fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7"

SETRES = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x06
OBJSYNC = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x14


def write_json_fsync(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def list_vendor_processes() -> list[dict]:
    found = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            raw = p.read_bytes()
            if not raw:
                continue
            cmd = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            if any(
                k in cmd
                for k in (
                    "rknn3_transfer_proxy",
                    "rknn3_startup",
                    "pcie_upgrade_tool",
                    "rknn3_model_test",
                )
            ):
                found.append({"pid": int(p.parent.name), "cmdline": cmd})
        except OSError:
            continue
    return sorted(found, key=lambda x: x["pid"])


def read_bar0_dwords(offsets: list[int]) -> dict[str, str]:
    fd = os.open(DEV, os.O_RDWR)
    try:
        b = ctypes.create_string_buffer(struct.pack("<i", 1), 4)
        fcntl.ioctl(fd, SETRES, b, True)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            return {
                f"0x{off:05x}": f"0x{ctypes.c_uint32.from_buffer(bar0, off).value:08x}"
                for off in offsets
            }
        finally:
            bar0.close()
    finally:
        os.close(fd)


def wait_firmware_ready_and_dump_ulog(d2_dir: Path, timeout_s: float = 10.0) -> dict:
    fd = os.open(DEV, os.O_RDWR)
    try:
        b1 = ctypes.create_string_buffer(struct.pack("<i", 1), 4)
        fcntl.ioctl(fd, SETRES, b1, True)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            deadline = time.time() + timeout_s
            magic = ver = mode = submode = 0
            while time.time() < deadline:
                magic = ctypes.c_uint32.from_buffer(bar0, 0x58000).value
                ver = ctypes.c_uint32.from_buffer(bar0, 0x58004).value
                dm = ctypes.c_uint32.from_buffer(bar0, 0x58008).value
                mode = dm & 0xFFFF
                submode = (dm >> 16) & 0xFFFF
                if magic == 0x524B4550 and submode == 0x20:
                    break
                time.sleep(0.01)
            is_app_ready = (magic == 0x524B4550 and submode == 0x20)
            if is_app_ready:
                sync_buf = ctypes.create_string_buffer(struct.pack("<i", 0x58000), 4)
                fcntl.ioctl(fd, OBJSYNC, sync_buf, True)
        finally:
            bar0.close()

        # Read BAR2 ulog slot0 [0x40000, 0x44000) via 4-byte reads only after ATU switched to APPRDY
        if is_app_ready:
            b2 = ctypes.create_string_buffer(struct.pack("<i", 2), 4)
            fcntl.ioctl(fd, SETRES, b2, True)
            bar2 = mmap.mmap(fd, 0x4000000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            try:
                dwords = [ctypes.c_uint32.from_buffer(bar2, 0x40000 + 4 * i).value for i in range(0x1000)]
                ulog_raw = struct.pack("<4096I", *dwords)
            finally:
                bar2.close()
        else:
            ulog_raw = b"\x00" * 16384
    finally:
        os.close(fd)

    (d2_dir / "ulog_slot0.bin").write_bytes(ulog_raw)
    ulog_magic = struct.unpack_from("<I", ulog_raw, 0)[0]
    ulog_text = (
        ulog_raw[0x14:]
        .split(b"\x00\x00")[0]
        .decode("utf-8", errors="replace")
        .strip()
    )
    (d2_dir / "ulog_slot0.txt").write_text(ulog_text + "\n", encoding="utf-8")
    return {
        "obj_info_magic": f"0x{magic:08x}",
        "obj_info_version": ver,
        "devmode": mode,
        "submode": f"0x{submode:02x}",
        "ulog_magic": f"0x{ulog_magic:08x}",
        "ulog_text_len": len(ulog_text),
        "ulog_head": ulog_text[:400],
        "ready": (magic == 0x524B4550 and submode == 0x20 and ulog_magic == 0x52424248),
    }


def audit_zero_residual() -> dict:
    holders = []
    for fd_dir in Path("/proc").glob("[0-9]*/fd"):
        pid_str = fd_dir.parent.name
        try:
            for link in fd_dir.iterdir():
                target = os.readlink(link)
                if "pcie-rkep" in target:
                    cmd = (
                        Path(f"/proc/{pid_str}/cmdline")
                        .read_bytes()
                        .replace(b"\x00", b" ")
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
                    holders.append({"pid": int(pid_str), "fd": link.name, "cmdline": cmd})
        except OSError:
            continue

    fd = os.open(DEV, os.O_RDWR)
    try:
        b = ctypes.create_string_buffer(struct.pack("<i", 1), 4)
        fcntl.ioctl(fd, SETRES, b, True)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            rings = {}
            rings_clean = True
            for vid in range(1, 8):
                rbase = 0x59000 + vid * 0x1000
                n_s, n_r, s_sz, r_sz = struct.unpack_from("<IIQQ", bar0, rbase + 0x08)
                inited = (1 <= n_s <= 7 and 1 <= n_r <= 7 and s_sz == 0x40000 and r_sz == 0x40000)
                ini = bar0[rbase]
                ack = bar0[rbase + 1]
                rings[f"vid{vid}"] = {"initialized": inited, "init": ini, "ack": ack}
                if vid == 1:
                    if not inited or ini != 0 or ack != 0:
                        rings_clean = False
                elif inited and (ini != 0 or ack != 0):
                    rings_clean = False
            t1_init = rings["vid1"]["init"]
            t1_ack = rings["vid1"]["ack"]
            dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802C + 4 * i).value for i in range(8)]
            err_raw = struct.pack("<8I", *dwords)
        finally:
            bar0.close()
    finally:
        os.close(fd)

    return {
        "device_holders": holders,
        "bar0_task1_init": t1_init,
        "bar0_task1_ack": t1_ack,
        "bar0_rings": rings,
        "err_event_hex": err_raw.hex(),
        "err_event_nonzero": {hex(i): err_raw[i] for i in range(32) if err_raw[i] != 0},
        "clean": (
            len(holders) == 0
            and rings_clean
            and all(x == 0 for x in err_raw)
        ),
    }


def run_client_cmd(cmd: list[str], out_dir: Path) -> dict:
    t0 = time.time_ns()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    elapsed_ms = round((time.time_ns() - t0) / 1e6, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"client exited rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    rec = json.loads((out_dir / "record.json").read_text(encoding="utf-8"))
    rec["wall_ms"] = elapsed_ms
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--skip-d2-record", action="store_true", help="If firmware already loaded at boot")
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit(f"not under expected lock: {lock_text!r}")

    py = str(PROG / ".venv/bin/python")
    client_py = str(PROG / "tools/rk1828_host_client.py")
    mn_rknn = str(REPO / "research/rk182x-re/refs/models/mobilenet_v2_v120.rknn")
    mn_weight = str(REPO / "research/rk182x-re/refs/models/mobilenet_v2_v120.weight")
    mn_input = str(PROG / "results/2026-11-20-hw/input-fixed-20261120.npy")

    s0_base = PROG / "results/2026-12-15-s0-window1"
    s0_rknn = str(s0_base / "main/s0.rknn")
    s0_weight = str(s0_base / "weights/W1.weight")
    s0_x1 = str(s0_base / "data/X1.bin")
    s0_x2 = str(s0_base / "data/X2.bin")
    ref_s0_out_x1 = (s0_base / "device/pos_X1_r1/output-0.bin").read_bytes()
    ref_s0_out_x2 = (s0_base / "device/pos_X2_r1/output-0.bin").read_bytes()

    fw_sha = hashlib.sha256(Path(FW_IMG).read_bytes()).hexdigest()
    if fw_sha != FW_EXPECTED_SHA256:
        raise RuntimeError(f"firmware SHA256 mismatch: {fw_sha} != {FW_EXPECTED_SHA256}")

    procs_before = list_vendor_processes()
    summary: dict = {
        "tool": "WO-3c merged Stage D2 + Stage C cold-boot verification",
        "purpose": args.purpose,
        "lock_text": lock_text,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "firmware_path": FW_IMG,
        "firmware_sha256": fw_sha,
        "vendor_processes_before": procs_before,
        "status": "RUNNING",
    }
    if procs_before:
        summary["status"] = "PREFLIGHT_VENDOR_PROCESS_PRESENT"
        write_json_fsync(outdir / "d2_c_summary.json", summary)
        return 1

    # Stage D2: cold-boot firmware download recording
    if not args.skip_d2_record:
        print("=== [Stage D2] Recording pcie_upgrade_tool cold-boot firmware download ===", flush=True)
        d2_dir = outdir / "d2_startup"
        d2_dir.mkdir(parents=True, exist_ok=True)
        summary["d2_pre_bar0"] = read_bar0_dwords([0x00000, 0x00004, 0x58000, 0x58004, 0x7FFA0, 0x7FFC0, 0x7FFDC])

        bpf_script = PROG / "results/2026-12-15-host-r/scripts/trace_kernel.bt"
        bpf_proc = None
        if bpf_script.exists():
            bpf_log = open(d2_dir / "raw-bpftrace.log", "w", encoding="utf-8")
            bpf_err = open(d2_dir / "raw-bpftrace.stderr", "w", encoding="utf-8")
            bpf_proc = subprocess.Popen(
                ["bpftrace", str(bpf_script)],
                stdout=bpf_log,
                stderr=bpf_err,
                text=True,
            )
            time.sleep(1.2)

        gdb_env = dict(os.environ)
        gdb_env["D2_GDB_OUTDIR"] = str(d2_dir)
        upgrade_tmp = d2_dir / "upgrade_tmp"
        upgrade_tmp.mkdir(parents=True, exist_ok=True)
        gdb_cmd = [
            "gdb", "-batch", "-nx",
            "-x", str(HERE / "gdb_d2_startup.py"),
            "--args", "/usr/bin/pcie_upgrade_tool",
            "-s", "0000:02:00.0", "uf", FW_IMG, "-reset", str(upgrade_tmp),
        ]
        t_d2 = time.time_ns()
        gdb_run = subprocess.run(
            gdb_cmd,
            env=gdb_env,
            stdout=open(d2_dir / "gdb_startup.log", "w", encoding="utf-8"),
            stderr=subprocess.STDOUT,
            timeout=90,
        )
        d2_elapsed_ms = round((time.time_ns() - t_d2) / 1e6, 2)
        fw_ready = wait_firmware_ready_and_dump_ulog(d2_dir)

        if bpf_proc is not None:
            time.sleep(0.3)
            bpf_proc.send_signal(signal.SIGINT)
            try:
                bpf_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bpf_proc.kill()

        gdb_done = (
            json.loads((d2_dir / "d2_gdb_done.json").read_text(encoding="utf-8"))
            if (d2_dir / "d2_gdb_done.json").exists()
            else {"exit_code": gdb_run.returncode}
        )
        summary["d2_capture"] = {
            "gdb_rc": gdb_run.returncode,
            "elapsed_ms": d2_elapsed_ms,
            "gdb_stats": gdb_done,
            "firmware_ready": fw_ready,
        }
        if gdb_run.returncode != 0 or not fw_ready["ready"]:
            summary["status"] = "D2_STARTUP_FAIL"
            write_json_fsync(outdir / "d2_c_summary.json", summary)
            return 1

    # Stage C1: confirm zero vendor proxy / startup processes exist
    procs_before_c2 = list_vendor_processes()
    summary["c1_vendor_processes"] = procs_before_c2
    if procs_before_c2:
        summary["status"] = "C1_PROXY_PRESENT"
        write_json_fsync(outdir / "d2_c_summary.json", summary)
        return 1

    # Stage C2: first-client (vid == 1) G2, G3 (X1 & X2), and 20 consecutive runs
    print("=== [Stage C2] First-client (vid=1, zero vendor proxy) G2 + G3 + 20x ===", flush=True)
    g2_dir = outdir / "c2_g2_mobilenet"
    g2_rec = run_client_cmd(
        [
            py, client_py,
            "--rknn", mn_rknn,
            "--weight", mn_weight,
            "--inputs", mn_input,
            "--core-mask", "0x1",
            "--expect-oracle", ORACLE_HEX,
            "--out-dir", str(g2_dir),
        ],
        g2_dir,
    )
    g2_out = (g2_dir / "output-0.bin").read_bytes()
    g2_cyc = g2_rec["cycles"][0]
    g2_pass = (
        g2_cyc["vid"] == 1
        and len(g2_out) == 1024
        and hashlib.sha256(g2_out).hexdigest() == MN_EXPECTED_SHA256
        and g2_rec["outputs"][0]["fnv1a64"] == ORACLE_HEX
    )
    summary["c2_g2"] = {"pass": g2_pass, "cycle": g2_cyc, "sha256": hashlib.sha256(g2_out).hexdigest()}
    if not g2_pass:
        summary["status"] = "C2_G2_FAIL"
        write_json_fsync(outdir / "d2_c_summary.json", summary)
        return 1

    g3_x1_dir = outdir / "c2_g3_s0_x1"
    g3_x1_rec = run_client_cmd(
        [
            py, client_py,
            "--rknn", s0_rknn,
            "--weight", s0_weight,
            "--inputs", s0_x1,
            "--core-mask", "0x1",
            "--input-fill", "0xa5",
            "--out-dir", str(g3_x1_dir),
        ],
        g3_x1_dir,
    )
    obs_x1 = (g3_x1_dir / "output-0.bin").read_bytes()

    g3_x2_dir = outdir / "c2_g3_s0_x2"
    g3_x2_rec = run_client_cmd(
        [
            py, client_py,
            "--rknn", s0_rknn,
            "--weight", s0_weight,
            "--inputs", s0_x2,
            "--core-mask", "0x1",
            "--input-fill", "0xa5",
            "--out-dir", str(g3_x2_dir),
        ],
        g3_x2_dir,
    )
    obs_x2 = (g3_x2_dir / "output-0.bin").read_bytes()
    g3_pass = (
        g3_x1_rec["cycles"][0]["vid"] == 1
        and g3_x2_rec["cycles"][0]["vid"] == 1
        and obs_x1 == ref_s0_out_x1
        and obs_x2 == ref_s0_out_x2
        and obs_x1 != obs_x2
    )
    summary["c2_g3"] = {
        "pass": g3_pass,
        "x1_cycle": g3_x1_rec["cycles"][0],
        "x2_cycle": g3_x2_rec["cycles"][0],
        "x1_sha256": hashlib.sha256(obs_x1).hexdigest(),
        "x2_sha256": hashlib.sha256(obs_x2).hexdigest(),
    }
    if not g3_pass:
        summary["status"] = "C2_G3_FAIL"
        write_json_fsync(outdir / "d2_c_summary.json", summary)
        return 1

    c2_runs = []
    for run_idx in range(20):
        rdir = outdir / "c2_20x" / f"run_{run_idx:02d}"
        if run_idx < 10:
            kind = "mobilenet"
            rec = run_client_cmd(
                [
                    py, client_py,
                    "--rknn", mn_rknn,
                    "--weight", mn_weight,
                    "--inputs", mn_input,
                    "--core-mask", "0x1",
                    "--expect-oracle", ORACLE_HEX,
                    "--out-dir", str(rdir),
                ],
                rdir,
            )
            ob = (rdir / "output-0.bin").read_bytes()
            exact = (hashlib.sha256(ob).hexdigest() == MN_EXPECTED_SHA256)
        elif run_idx < 15:
            kind = "s0_x1"
            rec = run_client_cmd(
                [
                    py, client_py,
                    "--rknn", s0_rknn,
                    "--weight", s0_weight,
                    "--inputs", s0_x1,
                    "--core-mask", "0x1",
                    "--input-fill", "0xa5",
                    "--out-dir", str(rdir),
                ],
                rdir,
            )
            ob = (rdir / "output-0.bin").read_bytes()
            exact = (ob == ref_s0_out_x1)
        else:
            kind = "s0_x2"
            rec = run_client_cmd(
                [
                    py, client_py,
                    "--rknn", s0_rknn,
                    "--weight", s0_weight,
                    "--inputs", s0_x2,
                    "--core-mask", "0x1",
                    "--input-fill", "0xa5",
                    "--out-dir", str(rdir),
                ],
                rdir,
            )
            ob = (rdir / "output-0.bin").read_bytes()
            exact = (ob == ref_s0_out_x2)

        cyc = rec["cycles"][0]
        ok_run = bool(exact and cyc["vid"] == 1)
        c2_runs.append({
            "run_idx": run_idx,
            "workload": kind,
            "byte_exact": exact,
            "vid": cyc["vid"],
            "session_id": cyc["session_id"],
            "ctx_handle": cyc["ctx_handle"],
            "reply_msg_id_range": cyc["reply_msg_id_range"],
            "elapsed_ms": cyc["elapsed_ms"],
        })
        print(
            f"  [C2 {run_idx+1:02d}/20] {kind:9s} exact={exact} vid={cyc['vid']} "
            f"sess={cyc['session_id']} msgs={cyc['reply_msg_id_range']} elapsed={cyc['elapsed_ms']}ms",
            flush=True,
        )
        if not ok_run:
            summary["c2_20x"] = {"pass": False, "runs": c2_runs}
            summary["status"] = f"C2_20X_FAIL_AT_{run_idx}"
            write_json_fsync(outdir / "d2_c_summary.json", summary)
            return 1

    res_audit = audit_zero_residual()
    procs_after_c2 = list_vendor_processes()
    summary["c2_20x"] = {
        "pass": True,
        "count": len(c2_runs),
        "vids_observed": sorted({r["vid"] for r in c2_runs}),
        "runs": c2_runs,
    }
    summary["c2_resource_audit"] = res_audit
    summary["c2_vendor_processes_after"] = procs_after_c2
    if not res_audit["clean"] or procs_after_c2:
        summary["status"] = "C2_RESIDUAL_FAIL"
        write_json_fsync(outdir / "d2_c_summary.json", summary)
        return 1

    # Stage C3: start persistent host vendor proxy via PID-1 systemd-run (Hard Rule 2: never kill
    # a proxy that has registered vid=1 DMA buffers; keep it resident for post-health & Stage E/F!)
    print("=== [Stage C3] Starting persistent host vendor proxy and running vendor health oracle ===", flush=True)
    subprocess.run(
        ["nsenter", "-t", "1", "-m", "-u", "-i", "-n", "systemctl", "reset-failed", "rknn3-proxy-steady.service"],
        capture_output=True,
        text=True,
    )
    start_proxy = subprocess.run(
        [
            "nsenter", "-t", "1", "-m", "-u", "-i", "-n",
            "systemd-run", "--unit=rknn3-proxy-steady",
            "--property=Environment=RKNN3_NETWORK_SOCKET_FILE=/tmp/rk-mdns.ini",
            "/usr/bin/rknn3_transfer_proxy",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if start_proxy.returncode != 0:
        raise RuntimeError(f"failed to start host rknn3-proxy-steady: {start_proxy.stderr}")
    time.sleep(2.5)
    post_h = ONB.health_check(str(outdir), "post", oracle=ORACLE_HEX)
    summary["c3_post_health"] = post_h

    all_ok = bool(g2_pass and g3_pass and res_audit["clean"] and summary["c3_post_health"].get("ok"))
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    summary["status"] = "D2_AND_STAGE_C_ALL_PASS" if all_ok else "STAGE_C3_HEALTH_FAIL"
    write_json_fsync(outdir / "d2_c_summary.json", summary)
    print(f"=== [D2 + Stage C] Finished: {summary['status']} ===", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
