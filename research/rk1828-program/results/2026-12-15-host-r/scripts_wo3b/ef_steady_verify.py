#!/usr/bin/env python3
"""WO-3c Stage E (E1..E5 coverage, core_mask, error handling, 1000+100 long-haul, mutex)
and Stage F (F1..F3 >=32x interleaved latency comparison & phase breakdown) verification.

Runs on a steady-state boot under `tools/rk1828_device_lock.py` (0 power-cycles required)
with mandatory pre/post vendor oracle health checks (`0x15ad8318e64ce586`).
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import math
import mmap
import os
import random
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

import rk1828_host_client as HC  # noqa: E402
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


def audit_client_residual() -> dict:
    """Verify zero non-proxy fds to `/dev/pcie-rkep*`, zero client ring flags (`vid=2..7`), and `err_event==0`."""
    non_proxy_holders = []
    for fd_dir in Path("/proc").glob("[0-9]*/fd"):
        pid_str = fd_dir.parent.name
        try:
            if int(pid_str) == os.getpid():
                continue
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
                    if "rknn3_transfer_proxy" not in cmd:
                        non_proxy_holders.append({"pid": int(pid_str), "fd": link.name, "cmdline": cmd})
        except OSError:
            continue

    fd = os.open(DEV, os.O_RDWR)
    try:
        b = ctypes.create_string_buffer(struct.pack("<i", 1), 4)
        fcntl.ioctl(fd, SETRES, b, True)
        bar0 = mmap.mmap(fd, 0x400000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            client_rings = {}
            rings_clean = True
            for vid in range(2, 8):
                rbase = 0x59000 + vid * 0x1000
                inited = HC.is_initialized_ring_header(bar0, rbase)
                ini = bar0[rbase]
                ack = bar0[rbase + 1]
                client_rings[f"vid{vid}"] = {"initialized": inited, "init": ini, "ack": ack}
                if inited and (ini != 0 or ack != 0):
                    rings_clean = False
            dwords = [ctypes.c_uint32.from_buffer(bar0, 0x5802C + 4 * i).value for i in range(8)]
            err_raw = struct.pack("<8I", *dwords)
        finally:
            bar0.close()
        p = ctypes.create_string_buffer(struct.pack("<QI4x", 0, HC.RING_SLOT_BYTES), 16)
        fcntl.ioctl(fd, HC.PCIE_EP_CONTINUOUS_BUFFER_ALLOC, p, True)
        dma_addr = struct.unpack_from("<Q", p.raw, 0)[0]
        if dma_addr:
            pf = ctypes.create_string_buffer(struct.pack("<QI4x", dma_addr, HC.RING_SLOT_BYTES), 16)
            fcntl.ioctl(fd, HC.PCIE_EP_CONTINUOUS_BUFFER_FREE, pf, True)
    finally:
        os.close(fd)

    err_nz = {hex(i): err_raw[i] for i in range(32) if err_raw[i] != 0}
    return {
        "non_proxy_holders": non_proxy_holders,
        "client_rings_vid2_to_7": client_rings,
        "probe_coherent_dma_addr": hex(dma_addr),
        "err_event_nonzero": err_nz,
        "clean": (len(non_proxy_holders) == 0 and rings_clean and dma_addr != 0 and len(err_nz) == 0),
    }


def run_generic_vendor(
    generic_bin: str,
    rknn: Path,
    weight: Path,
    inputs: list[Path],
    out_dir: Path,
    *,
    core_mask: str = "0x1",
    input_fill: str = "0xa5",
) -> list[bytes]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        generic_bin,
        "--model", str(rknn),
        "--weight", str(weight),
        "--inputs", "#".join(str(p) for p in inputs),
        "--out-dir", str(out_dir),
        "--core-mask", core_mask,
        "--input-fill", input_fill,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if res.returncode != 0:
        raise RuntimeError(
            f"rknn3_generic_runner rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    meta = json.loads((out_dir / "native.json").read_text(encoding="utf-8"))
    return [(out_dir / f"output-{i}.bin").read_bytes() for i in range(meta["n_output"])]


def run_our_cli(
    py: str,
    client_py: str,
    rknn: Path,
    weight: Path,
    inputs: list[Path],
    out_dir: Path,
    *,
    core_mask: str = "0x1",
    input_fill: str = "0xa5",
    npy_layout: str = "nchw",
) -> tuple[dict, list[bytes]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        py, client_py,
        "--rknn", str(rknn),
        "--weight", str(weight),
        "--inputs", "#".join(str(p) for p in inputs),
        "--out-dir", str(out_dir),
        "--core-mask", core_mask,
        "--input-fill", input_fill,
        "--npy-layout", npy_layout,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if res.returncode != 0:
        raise RuntimeError(
            f"rk1828_host_client rc={res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    rec = json.loads((out_dir / "record.json").read_text(encoding="utf-8"))
    outs = [(out_dir / o["file"]).read_bytes() for o in rec["outputs"]]
    return rec, outs


def median_and_ci95(xs: list[float]) -> tuple[float, list[float]]:
    s = sorted(xs)
    n = len(s)
    med = 0.5 * (s[n // 2 - 1] + s[n // 2]) if n % 2 == 0 else s[n // 2]
    z = 1.96
    lo_idx = max(0, int(math.floor(0.5 * n - 0.5 * z * math.sqrt(n))))
    hi_idx = min(n - 1, int(math.ceil(0.5 * n + 0.5 * z * math.sqrt(n))) - 1)
    return round(med, 4), [round(s[lo_idx], 4), round(s[hi_idx], 4)]


def paired_signflip_pvalue(diffs: list[float], n_perm: int = 20000, seed: int = 20261216) -> dict:
    """Two-sided Monte-Carlo paired sign-flip permutation test on median paired difference."""
    obs_med, ci95 = median_and_ci95(diffs)
    abs_obs = abs(obs_med)
    rng = random.Random(seed)
    n = len(diffs)
    ge = 0
    for _ in range(n_perm):
        flipped = [d if (rng.getrandbits(1) == 0) else -d for d in diffs]
        flipped.sort()
        m = 0.5 * (flipped[n // 2 - 1] + flipped[n // 2]) if n % 2 == 0 else flipped[n // 2]
        if abs(m) >= abs_obs - 1e-12:
            ge += 1
    pval = (ge + 1) / (n_perm + 1)
    return {
        "median_diff_ours_minus_vendor_ms": obs_med,
        "diff_ci95_ms": ci95,
        "two_sided_signflip_p_value": round(pval, 5),
        "significant_alpha_0_05": bool(pval < 0.05),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--generic-bin", default="/tmp/rknn3_generic_runner")
    ap.add_argument("--vendor-bench-bin", default="/tmp/rknn3_vendor_bench")
    ap.add_argument("--e4-inproc-runs", type=int, default=1000)
    ap.add_argument("--e4-subproc-runs", type=int, default=100)
    ap.add_argument("--f1-pairs", type=int, default=32)
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    lock_text = Path(LOCK).read_text(errors="replace").strip() if os.path.exists(LOCK) else ""
    if ("purpose=" + args.purpose) not in lock_text:
        raise SystemExit(f"not under expected device lock: {lock_text!r}")

    py = str(PROG / ".venv/bin/python")
    client_py = str(PROG / "tools/rk1828_host_client.py")

    mn_rknn = REPO / "research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
    mn_weight = REPO / "research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
    mn_input_npy = PROG / "results/2026-11-20-hw/input-fixed-20261120.npy"

    s0_base = PROG / "results/2026-12-15-s0-window1"
    s0_rknn = s0_base / "main/s0.rknn"
    s0_weight = s0_base / "weights/W1.weight"
    s0_x1 = s0_base / "data/X1.bin"

    summary: dict = {
        "tool": "WO-3c Stage E + Stage F steady-state verification",
        "purpose": args.purpose,
        "lock_text": lock_text,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "RUNNING",
    }

    print("=== [Pre-Health] Running vendor health oracle ===", flush=True)
    summary["pre_health"] = ONB.health_check(str(outdir), "pre", oracle=ORACLE_HEX)

    # Stage E1: 5 diverse existing vendor-compiled containers
    print("=== [Stage E1] Verifying 5 diverse vendor-compiled containers byte-for-byte ===", flush=True)
    e1_dir = outdir / "e1_models"
    in_dir = e1_dir / "inputs"
    e1_specs = [
        {
            "id": "conv3x3_w8a8_qdq",
            "category": "INT8 input/output W8A8",
            "rknn": REPO / "research/rk1828-program/results/2026-11-23-qdq/conv3x3-w8a8-qdq/model.rknn",
            "weight": REPO / "research/rk1828-program/results/2026-11-23-qdq/conv3x3-w8a8-qdq/model.weight",
            "in_Spec": [(2048, False, 1)],
        },
        {
            "id": "nup_vendor",
            "category": "FP16 output 860,160 B (>256 KiB, 4-slot reply)",
            "rknn": REPO / "research/rk1828-program/containers/nup-vendor/model.rknn",
            "weight": REPO / "research/rk1828-program/containers/nup-vendor/model.weight",
            "in_Spec": [(322560, True, 2)],
        },
        {
            "id": "s5_3in_fp16",
            "category": "Multi-input (3 FP16 inputs -> 1 output 322,560 B >256 KiB)",
            "rknn": REPO / "research/rk1828-program/results/2026-12-07-layer0-rv32/compose/s5/vendor/model_s5.rknn",
            "weight": REPO / "research/rk1828-program/results/2026-12-07-layer0-rv32/compose/s5/vendor/model_s5.weight",
            "in_Spec": [(331776, True, 3), (107520, True, 4), (107520, True, 5)],
        },
        {
            "id": "s1qkv_3out_fp16",
            "category": "Multi-output (1 FP16 input -> 3 outputs, max 322,560 B >256 KiB)",
            "rknn": REPO / "research/rk1828-program/results/2026-12-07-layer0-rv32/compose/s1qkv/vendor/model_s1qkv.rknn",
            "weight": REPO / "research/rk1828-program/results/2026-12-07-layer0-rv32/compose/s1qkv/vendor/model_s1qkv.weight",
            "in_Spec": [(331776, True, 6)],
        },
        {
            "id": "layerfinal_2in_3out_7m4",
            "category": "Weight 7.37 MB (>3.7 MB, 4x 2MiB DMA) + 2 FP16 inputs + 3 outputs (3x 322,560 B)",
            "rknn": REPO / "research/rk1828-program/results/2026-12-05-numeric-convention/layerfinal/vendor/model_lf.rknn",
            "weight": REPO / "research/rk1828-program/results/2026-12-05-numeric-convention/layerfinal/vendor/model_lf.weight",
            "in_Spec": [(322560, True, 7), (161280, True, 8)],
        },
    ]

    e1_results = []
    e1_inputs_map: dict[str, list[Path]] = {}
    for sp in e1_specs:
        mid = sp["id"]
        in_paths = []
        for idx, (sz, is_fp16, seed) in enumerate(sp["in_Spec"]):
            ip = in_dir / f"{mid}_in{idx}.bin"
            make_deterministic_input(ip, sz, is_fp16=is_fp16, seed=seed)
            in_paths.append(ip)
        e1_inputs_map[mid] = in_paths

        v_outs = run_generic_vendor(
            args.generic_bin, sp["rknn"], sp["weight"], in_paths, e1_dir / mid / "vendor"
        )
        _, o_outs = run_our_cli(
            py, client_py, sp["rknn"], sp["weight"], in_paths, e1_dir / mid / "ours"
        )
        exact_per_out = [vo == oo for vo, oo in zip(v_outs, o_outs)]
        all_exact = (len(v_outs) == len(o_outs)) and all(exact_per_out)
        rec_item = {
            "id": mid,
            "category": sp["category"],
            "rknn": str(sp["rknn"].relative_to(REPO)),
            "weight": str(sp["weight"].relative_to(REPO)),
            "weight_bytes": sp["weight"].stat().st_size,
            "n_inputs": len(in_paths),
            "n_outputs": len(o_outs),
            "output_bytes": [len(x) for x in o_outs],
            "vendor_sha256": [hashlib.sha256(x).hexdigest() for x in v_outs],
            "ours_sha256": [hashlib.sha256(x).hexdigest() for x in o_outs],
            "byte_exact_per_output": exact_per_out,
            "byte_exact": all_exact,
        }
        e1_results.append(rec_item)
        print(
            f"  [E1] {mid:24s} W={rec_item['weight_bytes']:8d} outs={rec_item['output_bytes']} exact={all_exact}",
            flush=True,
        )
        if not all_exact:
            summary["e1_models"] = {"pass": False, "models": e1_results}
            summary["status"] = f"E1_MISMATCH_{mid}"
            write_json_fsync(outdir / "ef_summary.json", summary)
            return 1
    summary["e1_models"] = {"pass": True, "count": len(e1_results), "models": e1_results}

    # Stage E2: core_mask 0x1 / 0x2 / 0x4 / 0x8 and combinations (0x3, 0x5, 0xf)
    print("=== [Stage E2] Verifying core_mask 0x1/0x2/0x4/0x8 and combinations ===", flush=True)
    e2_dir = outdir / "e2_core_mask"
    _, mn_shape, _, mn_nchw = HC.parse_npy_bytes(mn_input_npy.read_bytes())
    mn_nhwc_bytes = HC._transpose_4d_u8_0231(mn_nchw, *mn_shape)
    mn_nhwc_bin = e2_dir / "mobilenet_nhwc_in0.bin"
    mn_nhwc_bin.parent.mkdir(parents=True, exist_ok=True)
    mn_nhwc_bin.write_bytes(mn_nhwc_bytes)

    # 2a. Valid single-core masks 0x1 / 0x2 / 0x4 / 0x8 on 1-core containers
    e2_single_masks = ["0x1", "0x2", "0x4", "0x8"]
    e2_rows = []
    for cm in e2_single_masks:
        for mtag, mrknn, mwt, minps, mfill in [
            ("mobilenet", mn_rknn, mn_weight, [mn_nhwc_bin], "0x0"),
            ("nup_vendor", e1_specs[1]["rknn"], e1_specs[1]["weight"], e1_inputs_map["nup_vendor"], "0xa5"),
        ]:
            v_outs = run_generic_vendor(
                args.generic_bin, mrknn, mwt, minps, e2_dir / f"{mtag}_{cm}" / "vendor",
                core_mask=cm, input_fill=mfill,
            )
            _, o_outs = run_our_cli(
                py, client_py, mrknn, mwt, minps, e2_dir / f"{mtag}_{cm}" / "ours",
                core_mask=cm, input_fill=mfill, npy_layout="raw",
            )
            exact = (v_outs == o_outs)
            e2_rows.append({
                "model": mtag,
                "npu_core_number": 1,
                "core_mask": cm,
                "expected": "execute_byte_exact",
                "byte_exact": exact,
                "sha256": [hashlib.sha256(x).hexdigest() for x in o_outs],
            })
            print(f"  [E2] {mtag:18s} core_mask={cm:4s} exact={exact}", flush=True)
            if not exact:
                summary["e2_core_mask"] = {"pass": False, "cases": e2_rows}
                summary["status"] = f"E2_FAIL_{mtag}_{cm}"
                write_json_fsync(outdir / "ef_summary.json", summary)
                return 1

    # 2b. Valid contiguous multi-core combinations (0x3, 0x6, 0xc) on 2-core dual_pipeline container
    dual_rknn = PROG / "results/2026-11-29-dual-pipeline/model/model.rknn"
    dual_wt = PROG / "results/2026-11-29-dual-pipeline/model/model.weight"
    dual_in0 = e2_dir / "dual_in0.bin"
    dual_in1 = e2_dir / "dual_in1.bin"
    make_deterministic_input(dual_in0, 9216, is_fp16=True, seed=21)
    make_deterministic_input(dual_in1, 9216, is_fp16=True, seed=22)
    for cm in ["0x3", "0x6", "0xc"]:
        v_dual = run_generic_vendor(
            args.generic_bin, dual_rknn, dual_wt, [dual_in0, dual_in1],
            e2_dir / f"dual_pipeline_{cm}" / "vendor", core_mask=cm, input_fill="0xa5",
        )
        _, o_dual = run_our_cli(
            py, client_py, dual_rknn, dual_wt, [dual_in0, dual_in1],
            e2_dir / f"dual_pipeline_{cm}" / "ours", core_mask=cm, input_fill="0xa5",
        )
        dual_exact = (v_dual == o_dual)
        e2_rows.append({
            "model": "dual_pipeline_2core",
            "npu_core_number": 2,
            "core_mask": cm,
            "expected": "execute_byte_exact",
            "byte_exact": dual_exact,
            "sha256": [hashlib.sha256(x).hexdigest() for x in o_dual],
        })
        print(f"  [E2] dual_pipeline_2core core_mask={cm:4s} exact={dual_exact}", flush=True)
        if not dual_exact:
            summary["e2_core_mask"] = {"pass": False, "cases": e2_rows}
            summary["status"] = f"E2_FAIL_DUAL_{cm}"
            write_json_fsync(outdir / "ef_summary.json", summary)
            return 1

    # 2c. Invalid / non-contiguous combinations (0x3, 0x5, 0xf on 1-core; 0x5 and 0xf on 2-core):
    # verify BOTH vendor librknn3_api.so and our client deterministically reject with clean state!
    for mtag, nc, mrknn, mwt, minps, cm in [
        ("mobilenet", 1, mn_rknn, mn_weight, [mn_nhwc_bin], "0x3"),
        ("mobilenet", 1, mn_rknn, mn_weight, [mn_nhwc_bin], "0x5"),
        ("mobilenet", 1, mn_rknn, mn_weight, [mn_nhwc_bin], "0xf"),
        ("dual_pipeline_2core", 2, dual_rknn, dual_wt, [dual_in0, dual_in1], "0x5"),
        ("dual_pipeline_2core", 2, dual_rknn, dual_wt, [dual_in0, dual_in1], "0xf"),
    ]:
        rdir = e2_dir / f"reject_{mtag}_{cm}"
        (rdir / "vendor").mkdir(parents=True, exist_ok=True)
        (rdir / "ours").mkdir(parents=True, exist_ok=True)
        vp = subprocess.run(
            [
                args.generic_bin, str(mrknn), "#".join(str(x) for x in minps),
                str(rdir / "vendor"), str(rdir / "vendor/summary.json"),
                "--weight", str(mwt), "--core-mask", cm,
            ],
            capture_output=True, text=True, timeout=30,
        )
        op = subprocess.run(
            [
                py, client_py, "--rknn", str(mrknn), "--weight", str(mwt),
                "--inputs", *([str(x) for x in minps]),
                "--core-mask", cm, "--npy-layout", "raw", "--out-dir", str(rdir / "ours"),
            ],
            capture_output=True, text=True, timeout=30,
        )
        ra = audit_client_residual()
        parity_reject = (vp.returncode != 0 and op.returncode != 0 and ra["clean"])
        e2_rows.append({
            "model": mtag,
            "npu_core_number": nc,
            "core_mask": cm,
            "expected": "reject_both",
            "vendor_rc": vp.returncode,
            "ours_rc": op.returncode,
            "vendor_err_tail": (vp.stderr or vp.stdout).strip()[-180:],
            "ours_err_tail": (op.stderr or op.stdout).strip()[-180:],
            "residual_clean": ra["clean"],
            "parity": parity_reject,
        })
        print(
            f"  [E2] {mtag:18s} core_mask={cm:4s} reject_parity={parity_reject} (vendor_rc={vp.returncode}, ours_rc={op.returncode})",
            flush=True,
        )
        if not parity_reject:
            summary["e2_core_mask"] = {"pass": False, "cases": e2_rows}
            summary["status"] = f"E2_REJECT_PARITY_FAIL_{mtag}_{cm}"
            write_json_fsync(outdir / "ef_summary.json", summary)
            return 1

    summary["e2_core_mask"] = {"pass": True, "cases": e2_rows}

    # Stage E3: Bounded error handling & destroy-barrier recovery on hardware
    print("=== [Stage E3] Verifying 4 bounded error-handling & destroy-barrier cases on hardware ===", flush=True)
    e3_dir = outdir / "e3"
    e3_dir.mkdir(parents=True, exist_ok=True)
    e3_cases = []

    h_pre = ONB.health_check(str(e3_dir), "c1-bad-container-pre", oracle=ORACLE_HEX)
    t0 = time.time_ns()
    caught = None
    with HC.Rk1828HostClient() as cl:
        try:
            cl.load(b"BAD_CONTAINER_BYTES" + b"\x00" * 128, s0_weight.read_bytes())
        except ValueError as exc:
            caught = repr(exc)
    dt_ms = round((time.time_ns() - t0) / 1e6, 2)
    res_aud = audit_client_residual()
    h_post = ONB.health_check(str(e3_dir), "c1-bad-container-post", oracle=ORACLE_HEX)
    e3_cases.append({
        "case": "bad_container",
        "caught": caught,
        "elapsed_ms": dt_ms,
        "residual_clean": res_aud["clean"],
        "pre_health_ok": h_pre["ok"],
        "post_health_ok": h_post["ok"],
        "pass": bool(caught and dt_ms < 5000 and res_aud["clean"] and h_post["ok"]),
    })

    h_pre = ONB.health_check(str(e3_dir), "c2-input-mismatch-pre", oracle=ORACLE_HEX)
    t0 = time.time_ns()
    caught = None
    with HC.Rk1828HostClient() as cl:
        cl.load(s0_rknn, s0_weight)
        try:
            cl.set_input(0, b"\x00" * 17)
        except ValueError as exc:
            caught = repr(exc)
    dt_ms = round((time.time_ns() - t0) / 1e6, 2)
    res_aud = audit_client_residual()
    h_post = ONB.health_check(str(e3_dir), "c2-input-mismatch-post", oracle=ORACLE_HEX)
    e3_cases.append({
        "case": "input_size_mismatch",
        "caught": caught,
        "elapsed_ms": dt_ms,
        "residual_clean": res_aud["clean"],
        "pre_health_ok": h_pre["ok"],
        "post_health_ok": h_post["ok"],
        "pass": bool(caught and dt_ms < 5000 and res_aud["clean"] and h_post["ok"]),
    })

    h_pre = ONB.health_check(str(e3_dir), "c3-no-reply-pre", oracle=ORACLE_HEX)
    t0 = time.time_ns()
    caught = None
    tr_nr = HC.RkepTransport(DEV)
    cl_nr = HC.Rk1828HostClient(tr_nr)
    try:
        cl_nr.open_session()
        assert cl_nr.ctx_handle is not None
        _ = cl_nr._rpc_call(HC.OP_DEINIT, HC.build_msg_deinit(cl_nr._next_seq(), cl_nr.ctx_handle))
        cl_nr.ctx_handle = None
        silent_chunks = HC.build_send_chunks(cl_nr.session_id, cl_nr.host_msg_id, b"")
        cl_nr.host_msg_id += 1
        tr_nr.send_chunks(silent_chunks)
        try:
            _ = tr_nr.recv_frame(timeout_s=0.25)
        except TimeoutError as exc:
            caught = repr(exc)
    finally:
        cl_nr.close_session()
    dt_ms = round((time.time_ns() - t0) / 1e6, 2)
    res_aud = audit_client_residual()
    h_post = ONB.health_check(str(e3_dir), "c3-no-reply-post", oracle=ORACLE_HEX)
    e3_cases.append({
        "case": "firmware_no_reply",
        "caught": caught,
        "elapsed_ms": dt_ms,
        "residual_clean": res_aud["clean"],
        "pre_health_ok": h_pre["ok"],
        "post_health_ok": h_post["ok"],
        "pass": bool(caught and 200 <= dt_ms < 5000 and res_aud["clean"] and h_post["ok"]),
    })

    h_pre = ONB.health_check(str(e3_dir), "c4-rpc-timeout-pre", oracle=ORACLE_HEX)
    t0 = time.time_ns()
    caught = None
    lf_spec = e1_specs[4]
    lf_ins = e1_inputs_map["layerfinal_2in_3out_7m4"]
    with HC.Rk1828HostClient() as cl:
        cl.load(lf_spec["rknn"], lf_spec["weight"])
        cl.set_input(0, lf_ins[0], input_fill=0xA5)
        cl.set_input(1, lf_ins[1], input_fill=0xA5)
        try:
            cl.run(timeout_s=0.00005)
        except TimeoutError as exc:
            caught = repr(exc)
    dt_ms = round((time.time_ns() - t0) / 1e6, 2)
    res_aud = audit_client_residual()
    h_post = ONB.health_check(str(e3_dir), "c4-rpc-timeout-post", oracle=ORACLE_HEX)
    e3_cases.append({
        "case": "rpc_timeout",
        "caught": caught,
        "elapsed_ms": dt_ms,
        "residual_clean": res_aud["clean"],
        "pre_health_ok": h_pre["ok"],
        "post_health_ok": h_post["ok"],
        "pass": bool(caught and dt_ms < 5000 and res_aud["clean"] and h_post["ok"]),
    })

    for c in e3_cases:
        print(f"  [E3] {c['case']:20s} pass={c['pass']} elapsed={c['elapsed_ms']}ms caught={c['caught']}", flush=True)
    if not all(c["pass"] for c in e3_cases):
        summary["e3_errors"] = {"pass": False, "cases": e3_cases}
        summary["status"] = "E3_ERROR_HANDLING_FAIL"
        write_json_fsync(outdir / "ef_summary.json", summary)
        return 1
    summary["e3_errors"] = {"pass": True, "cases": e3_cases}

    # Stage E5: Mutual exclusion on hardware
    print("=== [Stage E5] Verifying singleton active-client mutual exclusion on hardware ===", flush=True)
    e5_dir = outdir / "e5_mutex"
    e5_dir.mkdir(parents=True, exist_ok=True)
    with HC.Rk1828HostClient() as active_cl:
        active_cl.load(mn_rknn, mn_weight)
        active_cl.set_input(0, mn_nhwc_bytes)
        second_proc = subprocess.run(
            [
                py, client_py,
                "--rknn", str(mn_rknn),
                "--weight", str(mn_weight),
                "--inputs", str(mn_input_npy),
                "--out-dir", str(e5_dir / "second_blocked"),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        active_cl.run()
        out0 = active_cl.get_output(0)
    e5_res = audit_client_residual()
    e5_ok = (
        second_proc.returncode != 0
        and "Active RK1828 client" in (second_proc.stderr + second_proc.stdout)
        and hashlib.sha256(out0).hexdigest() == MN_EXPECTED_SHA256
        and e5_res["clean"]
    )
    summary["e5_mutex"] = {
        "pass": e5_ok,
        "second_client_rc": second_proc.returncode,
        "second_client_stderr_tail": (second_proc.stderr or second_proc.stdout).strip()[-300:],
        "first_client_output_sha256": hashlib.sha256(out0).hexdigest(),
        "residual_after": e5_res,
    }
    print(f"  [E5] pass={e5_ok} second_rc={second_proc.returncode}", flush=True)
    if not e5_ok:
        summary["status"] = "E5_MUTEX_FAIL"
        write_json_fsync(outdir / "ef_summary.json", summary)
        return 1

    # Stage E4: Long-haul (1000 runs in 1 process + 100 independent processes + zero residual)
    print(f"=== [Stage E4] Long-haul: {args.e4_inproc_runs} runs in-process + {args.e4_subproc_runs} subprocesses ===", flush=True)
    t_1000 = time.time_ns()
    inproc_exact = 0
    with HC.Rk1828HostClient() as cl:
        cl.load(mn_rknn, mn_weight)
        for r in range(args.e4_inproc_runs):
            cl.set_input(0, mn_nhwc_bytes)
            cl.run()
            ob = cl.get_output(0)
            if hashlib.sha256(ob).hexdigest() == MN_EXPECTED_SHA256:
                inproc_exact += 1
            else:
                break
            if (r + 1) % 250 == 0:
                print(f"  [E4 in-proc] {r+1}/{args.e4_inproc_runs} exact", flush=True)
    inproc_ms = round((time.time_ns() - t_1000) / 1e6, 2)
    res_after_1000 = audit_client_residual()

    ref_s0_x1 = (s0_base / "device/pos_X1_r1/output-0.bin").read_bytes()
    ref_qdq = (e1_dir / "conv3x3_w8a8_qdq" / "vendor" / "output-0.bin").read_bytes()
    qdq_spec = e1_specs[0]
    qdq_in = e1_inputs_map["conv3x3_w8a8_qdq"]

    t_100 = time.time_ns()
    subproc_exact = 0
    e4_sub_dir = outdir / "e4_100proc"
    for p_idx in range(args.e4_subproc_runs):
        pdir = e4_sub_dir / f"p_{p_idx:03d}"
        if p_idx % 4 in (0, 1):
            _, outs = run_our_cli(
                py, client_py, mn_rknn, mn_weight, [mn_nhwc_bin], pdir,
                input_fill="0x0", npy_layout="raw",
            )
            ok_p = (hashlib.sha256(outs[0]).hexdigest() == MN_EXPECTED_SHA256)
        elif p_idx % 4 == 2:
            _, outs = run_our_cli(
                py, client_py, s0_rknn, s0_weight, [s0_x1], pdir, input_fill="0xa5",
            )
            ok_p = (outs[0] == ref_s0_x1)
        else:
            _, outs = run_our_cli(
                py, client_py, qdq_spec["rknn"], qdq_spec["weight"], qdq_in, pdir, input_fill="0xa5",
            )
            ok_p = (outs[0] == ref_qdq)
        for bf in pdir.glob("output-*.bin"):
            bf.unlink(missing_ok=True)
        if ok_p:
            subproc_exact += 1
        else:
            break
        if (p_idx + 1) % 25 == 0:
            print(f"  [E4 subproc] {p_idx+1}/{args.e4_subproc_runs} exact", flush=True)
    subproc_ms = round((time.time_ns() - t_100) / 1e6, 2)
    res_after_100 = audit_client_residual()

    e4_ok = (
        inproc_exact == args.e4_inproc_runs
        and subproc_exact == args.e4_subproc_runs
        and res_after_1000["clean"]
        and res_after_100["clean"]
    )
    summary["e4_long_haul"] = {
        "pass": e4_ok,
        "in_process_target": args.e4_inproc_runs,
        "in_process_exact": inproc_exact,
        "in_process_wall_ms": inproc_ms,
        "residual_after_in_process": res_after_1000,
        "subprocess_target": args.e4_subproc_runs,
        "subprocess_exact": subproc_exact,
        "subprocess_wall_ms": subproc_ms,
        "residual_after_subprocesses": res_after_100,
    }
    if not e4_ok:
        summary["status"] = "E4_LONG_HAUL_FAIL"
        write_json_fsync(outdir / "ef_summary.json", summary)
        return 1

    # Stage F (F1..F3): >=32 interleaved runs per model
    print(f"=== [Stage F] Interleaved benchmark ({args.f1_pairs} pairs x 4 models) ===", flush=True)
    f_dir = outdir / "f_bench"
    f_dir.mkdir(parents=True, exist_ok=True)
    f_models = [
        {
            "id": "mobilenet_v2",
            "rknn": mn_rknn,
            "weight": mn_weight,
            "inputs": [mn_nhwc_bin],
            "input_fill": 0x00,
            "expect_fnv0": ORACLE_HEX,
        },
        {
            "id": "s0_selfbuilt",
            "rknn": s0_rknn,
            "weight": s0_weight,
            "inputs": [s0_x1],
            "input_fill": 0xA5,
            "expect_fnv0": f"0x{HC.fnv1a64_custom(ref_s0_x1):016x}",
        },
        {
            "id": "nup_vendor",
            "rknn": e1_specs[1]["rknn"],
            "weight": e1_specs[1]["weight"],
            "inputs": e1_inputs_map["nup_vendor"],
            "input_fill": 0xA5,
            "expect_fnv0": f"0x{HC.fnv1a64_custom((e1_dir / 'nup_vendor' / 'vendor' / 'output-0.bin').read_bytes()):016x}",
        },
        {
            "id": "layerfinal_2in_3out_7m4",
            "rknn": e1_specs[4]["rknn"],
            "weight": e1_specs[4]["weight"],
            "inputs": e1_inputs_map["layerfinal_2in_3out_7m4"],
            "input_fill": 0xA5,
            "expect_fnv0": f"0x{HC.fnv1a64_custom((e1_dir / 'layerfinal_2in_3out_7m4' / 'vendor' / 'output-0.bin').read_bytes()):016x}",
        },
    ]

    def one_vendor_trial(fm: dict, jpath: Path) -> dict:
        cmd = [
            args.vendor_bench_bin,
            "--model", str(fm["rknn"]),
            "--weight", str(fm["weight"]),
            "--inputs", "#".join(str(p) for p in fm["inputs"]),
            "--core-mask", "0x1",
            "--input-fill", hex(fm["input_fill"]),
            "--runs", "2",
            "--out-json", str(jpath),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        time.sleep(0.01)  # let resident proxy finish forwarding trailing 0-byte close frame
        if r.returncode != 0:
            raise RuntimeError(f"vendor_bench failed: {r.stderr}")
        d = json.loads(jpath.read_text(encoding="utf-8"))
        if d["output0_fnv1a64"] != fm["expect_fnv0"]:
            raise RuntimeError(f"vendor_bench checksum mismatch on {fm['id']}: {d['output0_fnv1a64']} != {fm['expect_fnv0']}")
        return d

    def one_ours_trial(fm: dict) -> dict:
        res = HC.execute_inference_session(
            fm["rknn"],
            fm["weight"],
            fm["inputs"],
            device=DEV,
            core_mask=0x1,
            input_fill=fm["input_fill"],
            npy_layout="raw",
            session_id=HC.next_unique_session_id(),
            runs_per_session=2,
        )
        got_fnv = res["outputs"][0]["fnv1a64"]
        if got_fnv != fm["expect_fnv0"]:
            raise RuntimeError(f"ours checksum mismatch on {fm['id']}: {got_fnv} != {fm['expect_fnv0']}")
        return res["timings_ms"]

    f_results = {}
    for fm in f_models:
        mid = fm["id"]
        mdir = f_dir / mid
        mdir.mkdir(parents=True, exist_ok=True)
        _ = one_vendor_trial(fm, mdir / "warmup_vendor.json")
        _ = one_ours_trial(fm)

        v_trials = []
        o_trials = []
        for k in range(args.f1_pairs):
            vj = mdir / f"vendor_{k:02d}.json"
            if k % 2 == 0:
                vt = one_vendor_trial(fm, vj)
                time.sleep(0.005)
                ot = one_ours_trial(fm)
                time.sleep(0.005)
            else:
                ot = one_ours_trial(fm)
                time.sleep(0.005)
                vt = one_vendor_trial(fm, vj)
                time.sleep(0.005)
            v_trials.append(vt)
            o_trials.append(ot)

        v_sub = [float(t["submit_to_output_latencies_ms"][1]) for t in v_trials]
        o_sub = [float(t["submit_to_output_latencies_ms"][1]) for t in o_trials]
        diffs_sub = [o - v for o, v in zip(o_sub, v_sub)]

        v_tot = [float(t["total_ms"]) for t in v_trials]
        o_tot = [float(t["total_ms"]) for t in o_trials]
        diffs_tot = [o - v for o, v in zip(o_tot, v_tot)]

        phases = ("connect_ms", "load_ms", "alloc_io_ms", "set_input_ms", "run_ms", "readback_ms", "release_ms", "total_ms")
        phase_breakdown = {
            ph: {
                "vendor_median_ms": median_and_ci95([float(t[ph]) for t in v_trials])[0],
                "ours_median_ms": median_and_ci95([float(t[ph]) for t in o_trials])[0],
            }
            for ph in phases
        }
        v_med, v_ci = median_and_ci95(v_sub)
        o_med, o_ci = median_and_ci95(o_sub)
        vt_med, vt_ci = median_and_ci95(v_tot)
        ot_med, ot_ci = median_and_ci95(o_tot)

        f_results[mid] = {
            "interleaved_pairs": args.f1_pairs,
            "submit_to_output_ms": {
                "vendor_median_ms": v_med,
                "vendor_ci95_ms": v_ci,
                "ours_median_ms": o_med,
                "ours_ci95_ms": o_ci,
                **paired_signflip_pvalue(diffs_sub),
            },
            "full_session_total_ms": {
                "vendor_median_ms": vt_med,
                "vendor_ci95_ms": vt_ci,
                "ours_median_ms": ot_med,
                "ours_ci95_ms": ot_ci,
                **paired_signflip_pvalue(diffs_tot),
            },
            "phase_breakdown_median_ms": phase_breakdown,
        }
        st_sub = f_results[mid]["submit_to_output_ms"]
        print(
            f"  [F1] {mid:24s} submit->out vendor={v_med:.3f}ms ours={o_med:.3f}ms "
            f"diff={st_sub['median_diff_ours_minus_vendor_ms']:+.3f}ms p={st_sub['two_sided_signflip_p_value']}",
            flush=True,
        )

    summary["f_benchmark"] = f_results

    print("=== [Post-Health] Running vendor health oracle ===", flush=True)
    summary["post_health"] = ONB.health_check(str(outdir), "post", oracle=ORACLE_HEX)
    summary["final_residual"] = audit_client_residual()
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    all_ok = bool(
        summary["pre_health"].get("ok")
        and summary["e1_models"]["pass"]
        and summary["e2_core_mask"]["pass"]
        and summary["e3_errors"]["pass"]
        and summary["e4_long_haul"]["pass"]
        and summary["e5_mutex"]["pass"]
        and summary["post_health"].get("ok")
        and summary["final_residual"]["clean"]
    )
    summary["status"] = "STAGE_E_AND_F_ALL_PASS" if all_ok else "STAGE_E_OR_F_FAIL"
    write_json_fsync(outdir / "ef_summary.json", summary)
    print(f"=== [Stage E + F] Finished: {summary['status']} ===", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
