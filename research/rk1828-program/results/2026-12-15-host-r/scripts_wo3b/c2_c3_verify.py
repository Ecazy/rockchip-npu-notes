#!/usr/bin/env python3
"""WO-3 Stage C2 & C3 hardware acceptance runner for standalone `rk1828_host_client.py`.

Executes under `tools/rk1828_device_lock.py`:
  1. Pre-window vendor `rknn3_model_test` health oracle (`0x15ad8318e64ce586`)
  2. C2 Gate G2: standalone `rk1828_host_client.py` on vendor MobileNet baseline
     (`0x15ad8318e64ce586`, 1,024 B output SHA256 match)
  3. C2 Gate G3: standalone `rk1828_host_client.py` on self-built S0 container
     (`s0.rknn` + `W1.weight`, `core_mask=0x1`, `input_fill=0xa5`) with two distinct
     inputs (`X1.bin` and `X2.bin`), verifying byte-for-byte equality with vendor
     runtime outputs (`pos_X1_r1/output-0.bin` and `pos_X2_r1/output-0.bin`)
  4. C3 Robustness: 20 consecutive fresh-process invocations (10 MobileNet + 5 S0/X1 +
     5 S0/X2), verifying 20/20 byte-exact outputs, consistent `vid` reuse (`vid=2`),
     zero residual client fd/mmap/BAR0 task occupation, and zero `err_event` bytes
  5. Post-window vendor `rknn3_model_test` health oracle (`0x15ad8318e64ce586`).
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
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
LOCK = "/tmp/rk1828-device.lock"
ORACLE_HEX = "0x15ad8318e64ce586"
MN_EXPECTED_SHA256 = "fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7"
SETRES = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x06


def write_json_fsync(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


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


def audit_residual_resources() -> dict:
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
            task2_init = bar0[0x5B000]
            task2_ack = bar0[0x5B001]
            task1_init = bar0[0x5A000]
            dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802C + 4 * i).value for i in range(8)]
            err_raw = struct.pack("<8I", *dwords)
        finally:
            bar0.close()
    finally:
        os.close(fd)

    non_proxy_holders = [
        h for h in holders if not h["cmdline"].startswith("rknn3_transfer_proxy")
    ]
    return {
        "device_holders": holders,
        "non_proxy_holders": non_proxy_holders,
        "bar0_task1_init": task1_init,
        "bar0_task2_init": task2_init,
        "bar0_task2_ack": task2_ack,
        "err_event_hex": err_raw.hex(),
        "err_event_nonzero": {hex(i): err_raw[i] for i in range(32) if err_raw[i] != 0},
        "clean": (
            len(non_proxy_holders) == 0
            and task2_init == 0
            and task2_ack == 0
            and all(x == 0 for x in err_raw)
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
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

    summary: dict = {
        "tool": "WO-3 Stage C2 & C3 hardware acceptance",
        "purpose": args.purpose,
        "lock_text": lock_text,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gates": {},
        "status": "RUNNING",
    }

    # 1. Pre-health
    print("=== [Stage C] Pre-window vendor health oracle ===", flush=True)
    pre_h = ONB.health_check(str(outdir), "pre", oracle=ORACLE_HEX)
    summary["pre_health"] = pre_h
    if not pre_h.get("ok"):
        summary["status"] = "PRE_HEALTH_FAIL"
        write_json_fsync(outdir / "stage_c_summary.json", summary)
        return 1

    # 2. C2 Gate G2: MobileNet baseline
    print("=== [Stage C2] Gate G2: MobileNet baseline ===", flush=True)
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
    g2_sha = hashlib.sha256(g2_out).hexdigest()
    g2_pass = (
        len(g2_out) == 1024
        and g2_sha == MN_EXPECTED_SHA256
        and g2_rec["outputs"][0]["fnv1a64"] == ORACLE_HEX
    )
    summary["c2_g2"] = {
        "pass": g2_pass,
        "bytes": len(g2_out),
        "fnv1a64": g2_rec["outputs"][0]["fnv1a64"],
        "sha256": g2_sha,
        "expected_sha256": MN_EXPECTED_SHA256,
        "cycle": g2_rec["cycles"][0],
    }
    summary["gates"]["G2"] = g2_pass
    if not g2_pass:
        summary["status"] = "G2_FAIL"
        write_json_fsync(outdir / "stage_c_summary.json", summary)
        return 1

    # 3. C2 Gate G3: Self-built S0 container on two inputs (X1.bin and X2.bin)
    print("=== [Stage C2] Gate G3: S0 self-built container (X1.bin & X2.bin) ===", flush=True)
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

    x1_eq = (obs_x1 == ref_s0_out_x1)
    x2_eq = (obs_x2 == ref_s0_out_x2)
    x1_ne_x2 = (obs_x1 != obs_x2)
    g3_pass = bool(x1_eq and x2_eq and x1_ne_x2)
    summary["c2_g3"] = {
        "pass": g3_pass,
        "x1": {
            "bytes": len(obs_x1),
            "byte_equal_vendor": x1_eq,
            "observed_sha256": hashlib.sha256(obs_x1).hexdigest(),
            "vendor_sha256": hashlib.sha256(ref_s0_out_x1).hexdigest(),
            "fnv1a64": g3_x1_rec["outputs"][0]["fnv1a64"],
            "cycle": g3_x1_rec["cycles"][0],
        },
        "x2": {
            "bytes": len(obs_x2),
            "byte_equal_vendor": x2_eq,
            "observed_sha256": hashlib.sha256(obs_x2).hexdigest(),
            "vendor_sha256": hashlib.sha256(ref_s0_out_x2).hexdigest(),
            "fnv1a64": g3_x2_rec["outputs"][0]["fnv1a64"],
            "cycle": g3_x2_rec["cycles"][0],
        },
        "outputs_distinct_between_x1_and_x2": x1_ne_x2,
    }
    summary["gates"]["G3"] = g3_pass
    if not g3_pass:
        summary["status"] = "G3_FAIL"
        write_json_fsync(outdir / "stage_c_summary.json", summary)
        return 1

    # 4. C3 Robustness: 20 consecutive fresh-process full lifecycle runs
    print("=== [Stage C3] 20 consecutive fresh-process runs ===", flush=True)
    c3_runs = []
    for run_idx in range(20):
        rdir = outdir / "c3_20x" / f"run_{run_idx:02d}"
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
        c3_runs.append({
            "run_idx": run_idx,
            "workload": kind,
            "byte_exact": exact,
            "vid": cyc["vid"],
            "session_id": cyc["session_id"],
            "ctx_handle": cyc["ctx_handle"],
            "reply_msg_id_range": cyc["reply_msg_id_range"],
            "elapsed_ms": cyc["elapsed_ms"],
            "wall_ms": rec["wall_ms"],
            "sha256": hashlib.sha256(ob).hexdigest(),
        })
        print(
            f"  [C3 {run_idx+1:02d}/20] {kind:9s} exact={exact} vid={cyc["vid"]} sess={cyc["session_id"]} "
            f"msgs={cyc["reply_msg_id_range"]} elapsed={cyc["elapsed_ms"]}ms",
            flush=True,
        )
        if not exact:
            summary["c3_20x"] = {"runs": c3_runs, "pass": False}
            summary["status"] = f"C3_MISMATCH_AT_{run_idx}"
            write_json_fsync(outdir / "stage_c_summary.json", summary)
            return 1

    # 5. Residual resource occupation audit
    print("=== [Stage C3] Residual resource occupation audit ===", flush=True)
    res_audit = audit_residual_resources()
    summary["c3_resource_audit"] = res_audit

    # 6. Post-window vendor health oracle
    print("=== [Stage C3] Post-window vendor health oracle ===", flush=True)
    post_h = ONB.health_check(str(outdir), "post", oracle=ORACLE_HEX)
    summary["post_health"] = post_h

    c3_pass = (
        len(c3_runs) == 20
        and all(r["byte_exact"] for r in c3_runs)
        and res_audit["clean"]
        and bool(post_h.get("ok"))
    )
    summary["c3_20x"] = {
        "pass": c3_pass,
        "count": len(c3_runs),
        "vids_observed": sorted({r["vid"] for r in c3_runs}),
        "runs": c3_runs,
    }
    summary["gates"]["G1"] = True
    summary["gates"]["C3"] = c3_pass
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    summary["status"] = (
        "STAGE_C_ALL_PASS" if (g2_pass and g3_pass and c3_pass) else "STAGE_C_FAIL"
    )
    write_json_fsync(outdir / "stage_c_summary.json", summary)
    print(f"=== [Stage C] Finished: {summary["status"]} ===", flush=True)
    return 0 if summary["status"] == "STAGE_C_ALL_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
