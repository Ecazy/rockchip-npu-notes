#!/usr/bin/env python3
"""WO-3c Stage D4 + Stage H (items 1..4, 6) zero-vendor cold-boot verification runner.

Must execute on a fresh cold boot with `rknn3.service` disabled (0 vendor host processes):
  1. Verifies zero vendor host processes (`rknn3_startup`, `pcie_upgrade_tool`,
     `rknn3_transfer_proxy*`) and zero processes mapping `librknn3_api.so`.
  2. Loads unmodified `/lib/firmware/rknn3_rk1820.img` using `tools/rk1828_fw_loader.py`,
     verifying `already_loaded == False`, `obj_info` `0x524b4550` + `submode == 0x20`,
     non-empty `BAR2` `ulog` (`0x52424248`), plus safe idempotency on immediate second call.
  3. Runs `tools/rk1828_host_client.py` (sole first client `vid == 1`) on:
     - MobileNet baseline (`0x15ad8318e64ce586`, `fc474f32...`);
     - S0 self-built container on `X1.bin` (`cecabe2c...`) and `X2.bin` (`44859b4f...`);
     - All 5 Stage E1 vendor-compiled containers byte-for-byte vs `--ef-ref-dir`.
  4. Executes 100 consecutive runs (`vid == 1`) with 100/100 exact hash match and verifies
     zero residual resources (`0` open `/dev/pcie-rkep*` fds, `vid=1..7` ring `init=0, ack=0`,
     coherent DMA probe clean, `err_event` all 32 bytes `== 0`).
  5. Re-verifies zero vendor host processes at exit and links Stage F performance data.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import shutil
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

import rk1828_fw_loader as FWL  # noqa: E402
import rk1828_host_client as HC  # noqa: E402

DEV = "/dev/pcie-rkep-0000:02:00.0"
LOCK = "/tmp/rk1828-device.lock"
PCIE_EP_SET_MMAP_RESOURCE = (1 << 30) | (4 << 16) | (ord("P") << 8) | 0x06

ORACLE_MN_FNV = "0x15ad8318e64ce586"
ORACLE_MN_SHA256 = "fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7"
ORACLE_S0_X1_SHA256 = "cecabe2cbc7450bc539d5f0a52bee926aabc7bfde56fa31acf26ef3a799eea58"
ORACLE_S0_X2_SHA256 = "44859b4f435a799f96916902331076de86034cf0b8fbc328a08e74a540bf13e4"


def write_json_fsync(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def make_deterministic_input(path: Path, size_bytes: int, *, is_fp16: bool, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_fp16:
        assert size_bytes % 2 == 0
        n = size_bytes // 2
        vals = [(((i * 73 + seed * 19) % 201) - 100) / 200.0 for i in range(n)]
        raw = struct.pack(f"<{n}e", *vals)
    else:
        raw = bytes((((i * 37 + seed * 13) % 127) - 63) & 0xFF for i in range(size_bytes))
    path.write_bytes(raw)


def scan_zero_vendor_processes(snapshot_path: Path) -> dict:
    """Verify zero vendor RKNN host processes and zero `/proc/*/maps` references to `librknn3_api`."""
    ps_txt = subprocess.check_output(["ps", "-ef"], text=True)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(ps_txt, encoding="utf-8")

    vendor_procs: list[dict] = []
    librknn_holders: list[dict] = []
    banned_tokens = ("rknn3_startup", "pcie_upgrade_tool", "rknn3_transfer_proxy", "rknn3_generic_runner", "rknn3_vendor_bench")

    for proc_dir in Path("/proc").glob("[0-9]*"):
        pid_s = proc_dir.name
        try:
            pid = int(pid_s)
            if pid == os.getpid():
                continue
            cmdline = (
                (proc_dir / "cmdline")
                .read_bytes()
                .replace(b"\x00", b" ")
                .decode("utf-8", errors="replace")
                .strip()
            )
            if any(tok in cmdline for tok in banned_tokens):
                vendor_procs.append({"pid": pid, "cmdline": cmdline})
            maps_txt = (proc_dir / "maps").read_text(encoding="utf-8", errors="replace")
            if "librknn3_api" in maps_txt:
                librknn_holders.append({"pid": pid, "cmdline": cmdline})
        except OSError:
            continue

    return {
        "zero_vendor": len(vendor_procs) == 0 and len(librknn_holders) == 0,
        "vendor_procs": vendor_procs,
        "librknn3_api_holders": librknn_holders,
        "ps_snapshot": str(snapshot_path),
    }


def audit_full_card_zero_residual() -> dict:
    """Verify zero open `/dev/pcie-rkep*` fds across ALL processes and `vid=1..7` rings all `0`."""
    rkep_holders: list[dict] = []
    for fd_dir in Path("/proc").glob("[0-9]*/fd"):
        pid_s = fd_dir.parent.name
        try:
            if int(pid_s) == os.getpid():
                continue
            for link in fd_dir.iterdir():
                if "pcie-rkep" in os.readlink(link):
                    cmd = (
                        Path(f"/proc/{pid_s}/cmdline")
                        .read_bytes()
                        .replace(b"\x00", b" ")
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
                    rkep_holders.append({"pid": int(pid_s), "fd": link.name, "cmdline": cmd})
        except OSError:
            continue

    fd = os.open(DEV, os.O_RDWR | os.O_CLOEXEC)
    try:
        b = ctypes.create_string_buffer(struct.pack("<i", 1), 4)
        fcntl.ioctl(fd, PCIE_EP_SET_MMAP_RESOURCE, b, True)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            rings = {}
            rings_clean = True
            for vid in range(1, 8):
                rbase = 0x59000 + vid * 0x1000
                inited = HC.is_initialized_ring_header(bar0, rbase)
                ini = bar0[rbase]
                ack = bar0[rbase + 1]
                rings[f"vid{vid}"] = {"initialized": inited, "init": ini, "ack": ack}
                if vid == 1:
                    if not inited or ini != 0 or ack != 0:
                        rings_clean = False
                elif inited and (ini != 0 or ack != 0):
                    rings_clean = False
            dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802C + 4 * i).value for i in range(8)]
            err_raw = struct.pack("<8I", *dwords)
        finally:
            bar0.close()
        p = ctypes.create_string_buffer(struct.pack("<QI4x", 0, FWL.COHERENT_DMA_BUF_SIZE), 16)
        fcntl.ioctl(fd, HC.PCIE_EP_CONTINUOUS_BUFFER_ALLOC, p, True)
        dma_addr = struct.unpack_from("<Q", p.raw, 0)[0]
        if dma_addr:
            pf = ctypes.create_string_buffer(
                struct.pack("<QI4x", dma_addr, FWL.COHERENT_DMA_BUF_SIZE), 16
            )
            fcntl.ioctl(fd, HC.PCIE_EP_CONTINUOUS_BUFFER_FREE, pf, True)
    finally:
        os.close(fd)

    err_nz = {hex(i): err_raw[i] for i in range(32) if err_raw[i] != 0}
    return {
        "rkep_fd_holders": rkep_holders,
        "rings_vid1_to_7": rings,
        "probe_1m_coherent_dma_addr": hex(dma_addr),
        "err_event_nonzero": err_nz,
        "clean": (
            len(rkep_holders) == 0
            and rings_clean
            and dma_addr != 0
            and len(err_nz) == 0
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument(
        "--ef-ref-dir",
        type=Path,
        required=True,
        help="Completed Stage E+F archive folder providing vendor reference outputs and performance data",
    )
    ap.add_argument("--consecutive-runs", type=int, default=100)
    ap.add_argument(
        "--prior-same-boot-fw-report",
        type=Path,
        default=None,
        help="Optional fw_loader_report.json produced by tools/rk1828_fw_loader.py earlier on THIS exact cold boot (uptime -s)",
    )
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    ef_ref_dir = args.ef_ref_dir.resolve()
    ef_summary_file = ef_ref_dir / "ef_summary.json"
    if not ef_summary_file.is_file():
        raise FileNotFoundError(f"Stage E+F reference summary missing: {ef_summary_file}")
    ef_ref = json.loads(ef_summary_file.read_text(encoding="utf-8"))
    if not (ef_ref.get("all_pass") or ef_ref.get("status") == "STAGE_E_AND_F_ALL_PASS"):
        raise RuntimeError(f"Stage E+F reference archive did not pass all_pass: {ef_summary_file}")

    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit(f"not under expected device lock: {lock_text!r}")

    uptime_since = subprocess.check_output(["uptime", "-s"], text=True).strip()
    lspci_txt = subprocess.check_output(["lspci", "-vv", "-s", "02:00.0"], text=True, errors="replace")
    (outdir / "cold_boot_lspci.txt").write_text(lspci_txt, encoding="utf-8")

    summary: dict = {
        "tool": "WO-3c Stage D4 + Stage H cold-boot verification",
        "purpose": args.purpose,
        "lock_text": lock_text,
        "uptime_since": uptime_since,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ef_reference_dir": str(ef_ref_dir),
        "status": "RUNNING",
    }

    # H1: Confirm zero vendor processes before firmware load
    ps_pre = scan_zero_vendor_processes(outdir / "ps_pre_fw_load.txt")
    summary["h1_ps_pre_fw_load"] = ps_pre
    if not ps_pre["zero_vendor"]:
        summary["status"] = "FAIL_H1_VENDOR_PROCESS_PRESENT"
        write_json_fsync(outdir / "d4_h_summary.json", summary)
        return 1

    # D4 / H2: Load stock firmware via our `tools/rk1828_fw_loader.py` (or verify prior cold load on THIS exact boot + live idempotency)
    same_boot_prior_src: str | None = None
    if args.prior_same_boot_fw_report is not None:
        prior_p = args.prior_same_boot_fw_report.resolve()
        if not prior_p.is_file():
            raise FileNotFoundError(f"prior same-boot fw report missing: {prior_p}")
        uptime_epoch = time.mktime(time.strptime(uptime_since, "%Y-%m-%d %H:%M:%S"))
        if prior_p.stat().st_mtime < uptime_epoch:
            raise RuntimeError(
                f"prior fw report {prior_p} mtime ({prior_p.stat().st_mtime}) predates current cold boot {uptime_since}"
            )
        prior_ps_pre = prior_p.parent / "ps_pre_fw_load.txt"
        prior_ps_post = prior_p.parent / "ps_after_fw_load.txt"
        for snap in (prior_ps_pre, prior_ps_post):
            if not snap.is_file():
                raise FileNotFoundError(f"missing zero-vendor ps snapshot alongside prior fw report: {snap}")
            stxt = snap.read_text(encoding="utf-8", errors="replace")
            for banned in ("rknn3_startup", "pcie_upgrade_tool", "rknn3_transfer_proxy"):
                if banned in stxt:
                    raise RuntimeError(f"vendor process {banned} found in prior snapshot {snap}")
        fw_rep = json.loads(prior_p.read_text(encoding="utf-8"))
        same_boot_prior_src = str(prior_p)
        write_json_fsync(outdir / "fw_loader_report_cold_same_boot.json", fw_rep)
    else:
        fw_rep = FWL.load_firmware(FWL.DEFAULT_FW_PATH, dev_path=DEV, ready_timeout_s=12.0)
        write_json_fsync(outdir / "fw_loader_report.json", fw_rep)

    fw_idemp = FWL.load_firmware(FWL.DEFAULT_FW_PATH, dev_path=DEV, ready_timeout_s=5.0)
    if same_boot_prior_src is not None:
        write_json_fsync(outdir / "fw_loader_report.json", fw_idemp)
    summary["h2_fw_load"] = {
        "same_boot_cold_load_source": same_boot_prior_src,
        "cold_load": fw_rep,
        "second_call_idempotent": fw_idemp,
        "pass": (
            bool(fw_rep.get("ok"))
            and fw_rep.get("already_loaded") is False
            and fw_rep.get("stage1_performed") is True
            and fw_rep.get("fw_sha256") == FWL.EXPECTED_STOCK_FW_SHA256
            and fw_rep.get("obj_info", {}).get("magic_hex") == "0x524b4550"
            and fw_rep.get("obj_info", {}).get("submode_hex") == "0x0020"
            and fw_rep.get("obj_info", {}).get("ulog", {}).get("valid") is True
            and fw_rep.get("obj_info", {}).get("ulog", {}).get("line_count", 0) > 0
            and bool(fw_idemp.get("ok"))
            and fw_idemp.get("already_loaded") is True
            and fw_idemp.get("obj_info", {}).get("magic_hex") == "0x524b4550"
            and fw_idemp.get("obj_info", {}).get("submode_hex") == "0x0020"
            and fw_idemp.get("obj_info", {}).get("ulog", {}).get("valid") is True
        ),
    }
    if not summary["h2_fw_load"]["pass"]:
        summary["status"] = "FAIL_D4_H2_FW_LOAD"
        write_json_fsync(outdir / "d4_h_summary.json", summary)
        return 1

    ps_after_fw = scan_zero_vendor_processes(outdir / "ps_after_fw_load.txt")
    summary["h1_ps_after_fw_load"] = ps_after_fw
    if not ps_after_fw["zero_vendor"]:
        summary["status"] = "FAIL_H1_VENDOR_PROCESS_AFTER_FW"
        write_json_fsync(outdir / "d4_h_summary.json", summary)
        return 1

    # H3: MobileNet baseline + S0 (X1, X2) + all 5 Stage E1 vendor-compiled containers
    mn_rknn = REPO / "research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
    mn_weight = REPO / "research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
    mn_input = PROG / "results/2026-11-20-hw/input-fixed-20261120.npy"

    mn_res = HC.execute_inference_session(
        mn_rknn, mn_weight, [mn_input], npy_layout="nchw", session_id=HC.next_unique_session_id()
    )
    mn_out_rec = mn_res["outputs"][0]
    mn_out = mn_out_rec["bytes"]
    mn_sha = mn_out_rec["sha256"]
    mn_fnv = mn_out_rec["fnv1a64"]
    (outdir / "outputs").mkdir(parents=True, exist_ok=True)
    (outdir / "outputs" / "mobilenet_out0.bin").write_bytes(mn_out)
    mn_ok = (
        mn_res["vid"] == 1
        and mn_fnv == ORACLE_MN_FNV
        and mn_sha == ORACLE_MN_SHA256
    )
    summary["h3_mobilenet"] = {
        "pass": mn_ok,
        "vid": mn_res["vid"],
        "fnv1a64": mn_fnv,
        "sha256": mn_sha,
        "expected_sha256": ORACLE_MN_SHA256,
        "timings_ms": mn_res["timings_ms"],
    }

    s0_base = PROG / "results/2026-12-15-s0-window1"
    s0_rknn = s0_base / "main/s0.rknn"
    s0_weight = s0_base / "weights/W1.weight"
    s0_x1 = s0_base / "data/X1.bin"
    s0_x2 = s0_base / "data/X2.bin"

    s0_records = {}
    for tag, x_path, exp_sha in [
        ("x1", s0_x1, ORACLE_S0_X1_SHA256),
        ("x2", s0_x2, ORACLE_S0_X2_SHA256),
    ]:
        res_s0 = HC.execute_inference_session(
            s0_rknn,
            s0_weight,
            [x_path],
            input_fill=0xA5,
            session_id=HC.next_unique_session_id(),
        )
        out_rec = res_s0["outputs"][0]
        out_b = out_rec["bytes"]
        sha_s0 = out_rec["sha256"]
        (outdir / "outputs" / f"s0_{tag}_out0.bin").write_bytes(out_b)
        s0_records[tag] = {
            "pass": res_s0["vid"] == 1 and sha_s0 == exp_sha,
            "vid": res_s0["vid"],
            "sha256": sha_s0,
            "expected_vendor_sha256": exp_sha,
            "bytes": len(out_b),
            "timings_ms": res_s0["timings_ms"],
        }
    summary["h3_s0"] = {
        "pass": all(v["pass"] for v in s0_records.values()),
        **s0_records,
    }

    e1_specs = [
        {
            "id": "conv3x3_w8a8_qdq",
            "rknn": PROG / "results/2026-11-23-qdq/conv3x3-w8a8-qdq/model.rknn",
            "weight": PROG / "results/2026-11-23-qdq/conv3x3-w8a8-qdq/model.weight",
            "in_Spec": [(2048, False, 1)],
        },
        {
            "id": "nup_vendor",
            "rknn": PROG / "containers/nup-vendor/model.rknn",
            "weight": PROG / "containers/nup-vendor/model.weight",
            "in_Spec": [(322560, True, 2)],
        },
        {
            "id": "s5_3in_fp16",
            "rknn": PROG / "results/2026-12-07-layer0-rv32/compose/s5/vendor/model_s5.rknn",
            "weight": PROG / "results/2026-12-07-layer0-rv32/compose/s5/vendor/model_s5.weight",
            "in_Spec": [(331776, True, 3), (107520, True, 4), (107520, True, 5)],
        },
        {
            "id": "s1qkv_3out_fp16",
            "rknn": PROG / "results/2026-12-07-layer0-rv32/compose/s1qkv/vendor/model_s1qkv.rknn",
            "weight": PROG / "results/2026-12-07-layer0-rv32/compose/s1qkv/vendor/model_s1qkv.weight",
            "in_Spec": [(331776, True, 6)],
        },
        {
            "id": "layerfinal_2in_3out_7m4",
            "rknn": PROG / "results/2026-12-05-numeric-convention/layerfinal/vendor/model_lf.rknn",
            "weight": PROG / "results/2026-12-05-numeric-convention/layerfinal/vendor/model_lf.weight",
            "in_Spec": [(322560, True, 7), (161280, True, 8)],
        },
    ]

    in_tmp = outdir / "e1_inputs"
    h3_e1_results = []
    for sp in e1_specs:
        mid = sp["id"]
        in_paths = []
        for idx, (sz, is_fp16, seed) in enumerate(sp["in_Spec"]):
            ip = in_tmp / f"{mid}_in{idx}.bin"
            make_deterministic_input(ip, sz, is_fp16=is_fp16, seed=seed)
            in_paths.append(ip)
        res_m = HC.execute_inference_session(
            sp["rknn"],
            sp["weight"],
            in_paths,
            input_fill=0xA5,
            session_id=HC.next_unique_session_id(),
        )
        outs = [o["bytes"] for o in res_m["outputs"]]
        ref_vdir = ef_ref_dir / "e1_models" / mid / "vendor"
        ref_meta = json.loads((ref_vdir / "native.json").read_text(encoding="utf-8"))
        ref_outs = [ref_vdir / f"output-{i}.bin" for i in range(ref_meta["n_output"])]
        byte_exact = len(outs) == len(ref_outs) and all(
            o == rp.read_bytes() for o, rp in zip(outs, ref_outs)
        )
        for o_i, ob in enumerate(outs):
            (outdir / "outputs" / f"{mid}_out{o_i}.bin").write_bytes(ob)
        h3_e1_results.append(
            {
                "id": mid,
                "vid": res_m["vid"],
                "n_outputs": len(outs),
                "ours_sha256": [hashlib.sha256(x).hexdigest() for x in outs],
                "vendor_ref_sha256": [hashlib.sha256(rp.read_bytes()).hexdigest() for rp in ref_outs],
                "byte_exact_vs_vendor_ref": byte_exact,
                "pass": res_m["vid"] == 1 and byte_exact,
                "timings_ms": res_m["timings_ms"],
            }
        )
    summary["h3_e1_containers"] = {
        "pass": all(r["pass"] for r in h3_e1_results),
        "models": h3_e1_results,
    }

    # H4: 100 consecutive runs + zero residual audit
    py_exe = str(PROG / ".venv/bin/python")
    client_py = str(PROG / "tools/rk1828_host_client.py")
    runs_100 = []
    t_100_start = time.monotonic()
    for r_idx in range(args.consecutive_runs):
        # Exercise independent subprocess lifecycle across MobileNet, S0 X1, S0 X2
        mod = r_idx % 3
        run_dir = outdir / "runs_100" / f"run_{r_idx:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_json = run_dir / "record.json"
        if mod == 0:
            wname, rk, wt, inp, exp_s, fill = (
                "mobilenet", mn_rknn, mn_weight, mn_input, ORACLE_MN_SHA256, "0x0"
            )
        elif mod == 1:
            wname, rk, wt, inp, exp_s, fill = (
                "s0_x1", s0_rknn, s0_weight, s0_x1, ORACLE_S0_X1_SHA256, "0xa5"
            )
        else:
            wname, rk, wt, inp, exp_s, fill = (
                "s0_x2", s0_rknn, s0_weight, s0_x2, ORACLE_S0_X2_SHA256, "0xa5"
            )
        cmd = [
            py_exe,
            client_py,
            "--rknn", str(rk),
            "--weight", str(wt),
            "--inputs", str(inp),
            "--input-fill", fill,
            "--npy-layout", "nchw",
            "--out-dir", str(run_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(
                f"100x run[{r_idx}] ({wname}) failed rc={proc.returncode}: {proc.stderr}"
            )
        jr = json.loads(run_json.read_text(encoding="utf-8"))
        c0 = jr["cycles"][0]
        got_sha = c0["output_sha256"][0]
        ok_i = c0["vid"] == 1 and got_sha == exp_s
        runs_100.append(
            {
                "run": r_idx,
                "workload": wname,
                "vid": c0["vid"],
                "sha256": got_sha,
                "elapsed_ms": c0["elapsed_ms"],
                "pass": ok_i,
            }
        )
        if not ok_i:
            raise RuntimeError(f"100x run[{r_idx}] mismatch: {runs_100[-1]}")

    residual = audit_full_card_zero_residual()
    ps_post = scan_zero_vendor_processes(outdir / "ps_post_all_runs.txt")
    summary["h4_100_consecutive_runs"] = {
        "total_runs": len(runs_100),
        "passed_runs": sum(1 for r in runs_100 if r["pass"]),
        "all_vid_1": all(r["vid"] == 1 for r in runs_100),
        "wall_s": round(time.monotonic() - t_100_start, 3),
        "zero_residual_audit": residual,
        "pass": (
            len(runs_100) == args.consecutive_runs
            and all(r["pass"] for r in runs_100)
            and residual["clean"]
        ),
    }
    write_json_fsync(outdir / "h4_100_runs_detail.json", {"runs": runs_100})
    summary["h1_ps_post_all_runs"] = ps_post

    # H6: Archive Stage F performance report alongside cold-boot acceptance artifacts
    shutil.copy2(ef_summary_file, outdir / "stage_ef_reference_summary.json")
    summary["h6_stage_f_performance"] = ef_ref.get("f_benchmark") or ef_ref.get("stage_f", {})

    all_ok = (
        ps_pre["zero_vendor"]
        and summary["h2_fw_load"]["pass"]
        and ps_after_fw["zero_vendor"]
        and summary["h3_mobilenet"]["pass"]
        and summary["h3_s0"]["pass"]
        and summary["h3_e1_containers"]["pass"]
        and summary["h4_100_consecutive_runs"]["pass"]
        and ps_post["zero_vendor"]
    )
    summary["all_h1_to_h4_h6_pass"] = all_ok
    summary["status"] = "D4_H1_TO_H4_H6_PASS" if all_ok else "FAIL"
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json_fsync(outdir / "d4_h_summary.json", summary)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
