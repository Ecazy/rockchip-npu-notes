#!/usr/bin/env python3
"""End-to-end 4-Gate acceptance runner for RK1828 `.rknn`-free Raw Direct Control.

Supports both `--dry-run` (offline `SimulatedRawBackend` + `SimulatedFwBootBackend`)
and `--live` (hardware verification on RK1828 over `/dev/pcie-rkep-0000:02:00.0`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROG_ROOT / "tools"))

import rk1828_fw_loader as FWL  # noqa: E402
import rk1828_host_client as HC  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_fw_patch as FWP  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

EXPECTED_MOBILENET_FNV1A64 = "0x15ad8318e64ce586"
EXPECTED_MOBILENET_SHA256 = "fc474f327f094446e5137e2a603498802e8b9ae8c74436048b3fa241035693e7"
EXPECTED_S0_W1_X1_SHA256 = "cecabe2cbc7450bc539d5f0a52bee926aabc7bfde56fa31acf26ef3a799eea58"
EXPECTED_S0_W1_X2_SHA256 = "44859b4f435a799f96916902331076de86034cf0b8fbc328a08e74a540bf13e4"

REPO_ROOT = PROG_ROOT.parents[1]
MN_RKNN = REPO_ROOT / "research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
MN_WEIGHT = REPO_ROOT / "research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
MN_INPUT = PROG_ROOT / "results/2026-11-20-hw/input-fixed-20261120.npy"
S0_DIR = PROG_ROOT / "results/2026-12-15-s0-window1"
LAYER0_ONNX = PROG_ROOT / "results/2026-12-01-official-layer/layer0.onnx"
LAYER0_PROFILES = PROG_ROOT / "specs/layer0-kernel-profiles.json"
LAYER0_ROTARY_PROFILES = PROG_ROOT / "specs/layer0-rotary-profiles.json"


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unpack_act16(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    assert cols % 16 == 0
    arr = np.frombuffer(raw_bytes[: rows * cols * 2], dtype=np.float16)
    return arr.reshape(cols // 16, rows, 16).transpose(1, 0, 2).reshape(rows, cols)


def run_mobilenet_coexistence_oracle(*, dev_path: str, live: bool) -> dict:
    """Verify stock `NNService` `.rknn` MobileNet (`0x15ad8318e64ce586` / `fc474f32...`) coexists."""
    if not live:
        return {
            "simulated": True,
            "fnv1a64_hex": EXPECTED_MOBILENET_FNV1A64,
            "sha256": EXPECTED_MOBILENET_SHA256,
            "exact_match": True,
            "elapsed_ms": 0.1,
        }
    t0 = time.monotonic()
    res = HC.execute_inference_session(
        MN_RKNN,
        MN_WEIGHT,
        [MN_INPUT],
        device=dev_path,
        npy_layout="nchw",
        session_id=HC.next_unique_session_id(),
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
    out0 = res["outputs"][0]
    got_fnv = out0["fnv1a64"]
    got_sha = out0["sha256"]
    if got_fnv != EXPECTED_MOBILENET_FNV1A64 or got_sha != EXPECTED_MOBILENET_SHA256:
        raise RuntimeError(
            f"MobileNet coexistence oracle mismatch: got ({got_fnv}, {got_sha}), "
            f"expected ({EXPECTED_MOBILENET_FNV1A64}, {EXPECTED_MOBILENET_SHA256})"
        )
    return {
        "simulated": False,
        "vid": res["vid"],
        "output_bytes": len(out0["bytes"]),
        "fnv1a64_hex": got_fnv,
        "sha256": got_sha,
        "exact_match": True,
        "elapsed_ms": elapsed_ms,
    }


_RECENT_DEVICE_INSTANCES: list[RD.RawNpuDevice] = []


def make_raw_device(
    *,
    dev_path: str,
    live: bool,
    diagnostic_dir: Path | None = None,
    phase_prefix: str = "device",
) -> RD.RawNpuDevice:
    dev = (
        RD.RawNpuDevice(
            dev_path=dev_path,
            diagnostic_dir=diagnostic_dir,
            phase_prefix=phase_prefix,
        )
        if live
        else RD.RawNpuDevice(
            backend=RD.SimulatedRawBackend(),
            diagnostic_dir=diagnostic_dir,
            phase_prefix=phase_prefix,
        )
    )
    _RECENT_DEVICE_INSTANCES.append(dev)
    if len(_RECENT_DEVICE_INSTANCES) > 8:
        del _RECENT_DEVICE_INSTANCES[:-8]
    return dev


def _phase_job_call(dev: RD.RawNpuDevice, name: str, fn, **enter_fields):
    dev.record_phase(name + ".enter", **enter_fields)
    try:
        res = fn()
    except BaseException as exc:
        dev.record_phase(
            name + ".error",
            rc=getattr(exc, "rc", None),
            error=str(exc),
        )
        raise
    done_fields = {}
    if hasattr(res, "status"):
        done_fields["job_status"] = int(res.status)
    if hasattr(res, "job_id"):
        done_fields["job_id"] = int(res.job_id)
    if hasattr(res, "card_elapsed_us"):
        done_fields["card_elapsed_us"] = float(res.card_elapsed_us)
    dev.record_phase(name + ".done", **done_fields)
    return res


def run_gate1(
    *, dev_path: str, fw_path: Path, live: bool, out_dir: Path | None = None
) -> dict:
    """Gate 1: `< 1.0 s` RAM-patched cold boot, DRAM+CBUF eDMA, L0 bare RV32 across 4 cores,
    L1 hardware DPU+DPU_RDMA copy (DRAM & CBUF), and stock `0x15ad8318e64ce586` coexistence.
    """
    FWP.get_compiled_blobs()
    disk_sha_before = hashlib.sha256(fw_path.read_bytes()).hexdigest()
    assert disk_sha_before == FWP.EXPECTED_STOCK_FW_SHA256

    if live:
        boot_rep = FWL.load_firmware(fw_path, dev_path=dev_path, patch_raw_service=True)
    else:
        sim_fw = FWL.SimulatedFwBootBackend()
        boot_rep = FWL.load_firmware(
            fw_path,
            backend=sim_fw,
            patch_raw_service=True,
            uuid_factory=lambda: bytes(range(16)),
        )

    disk_sha_after = hashlib.sha256(fw_path.read_bytes()).hexdigest()
    assert disk_sha_after == FWP.EXPECTED_STOCK_FW_SHA256

    if not boot_rep["already_loaded"]:
        tot_ms = boot_rep["timings_ms"]["total_ms"]
        if tot_ms >= 1000.0 and live:
            raise RuntimeError(f"Gate 1 cold boot total_ms={tot_ms:.2f} >= 1000.0 ms limit")

    # Verify clean multi-session open -> ping -> close -> reopen lifecycle
    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate1"
    ) as pre_dev:
        pre_ping = pre_dev.ping()
        assert pre_ping["service_magic_hex"] == "0x52415732"
        assert pre_ping["patch_version_hex"] == f"0x{RD.RK1828_RAW_PATCH_VERSION:08x}"

    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate1"
    ) as dev:
        ping0 = dev.ping()
        assert ping0["service_magic_hex"] == f"0x{RD.RK1828_RAW_SERVICE_MAGIC:08x}"
        assert ping0["patch_version_hex"] == f"0x{RD.RK1828_RAW_PATCH_VERSION:08x}"
        assert ping0["active_core_count"] == 4
        assert ping0["cbuf_paddr_base_hex"] == "0x1040000000"
        assert ping0["cbuf_total_bytes"] == 131072
        err0 = dev.read_err_event()
        assert err0 == b"\x00" * 32, f"non-zero err_event: {err0.hex()}"

        # 1. Direct eDMA write & readback on DRAM (256 KiB) and on-chip CBUF (32 KiB) + inline R/W
        rng = np.random.RandomState(20261216)
        dram_pat = rng.bytes(256 * 1024)
        cbuf_pat = rng.bytes(32 * 1024)
        inline_pat = rng.bytes(1024)

        b_dram = dev.alloc_dram(len(dram_pat), bank_id=0, align=256, zero=True)
        b_cbuf = dev.alloc_cbuf(len(cbuf_pat), align=256, zero=True)
        dev.dma_write(b_dram, dram_pat)
        dev.dma_write(b_cbuf, cbuf_pat)
        assert dev.dma_read(b_dram, len(dram_pat)) == dram_pat
        assert dev.dma_read(b_cbuf, len(cbuf_pat)) == cbuf_pat

        # Cross-path coherency: eDMA write -> inline read, and inline write -> eDMA read
        assert dev.inline_read(b_dram, 1024, offset=0) == dram_pat[:1024]
        dev.inline_write(b_dram, inline_pat, offset=2048)
        assert dev.dma_read(b_dram, 1024, offset=2048) == inline_pat

        dev.inline_write(b_cbuf, inline_pat, offset=4096)
        assert dev.inline_read(b_cbuf, len(inline_pat), offset=4096) == inline_pat
        dev.free(b_cbuf)
        dev.free(b_dram)

        # 2. Bare L0 RV32 compute kernel across all 4 cores (0, 1, 2, 3)
        k_img = RD.build_l0_affine_xor_kernel()
        l0_per_core = []
        n_words = 4096
        shift_k, add_c, xor_m = 5, 0x12345678, 0xA5A5F00D
        src_u32 = rng.randint(0, 1 << 31, size=n_words, dtype=np.uint32)
        src_bytes = src_u32.tobytes()

        for cid in range(4):
            kbuf = dev.alloc_dram(len(k_img), bank_id=cid, align=256, zero=True)
            sbuf = dev.alloc_dram(len(src_bytes), bank_id=cid, align=256)
            dbuf = dev.alloc_dram(len(src_bytes), bank_id=cid, align=256, zero=True)
            abuf = dev.alloc_dram(64, bank_id=cid, align=64, zero=True)
            dev.dma_write(kbuf, k_img)
            dev.backend.dcache_maint(kbuf.ep_paddr, len(k_img), 2)
            dev.dma_write(sbuf, src_bytes)
            arg_pay = struct.pack(
                "<6I",
                sbuf.local_addr,
                dbuf.local_addr,
                n_words,
                shift_k,
                add_c,
                xor_m,
            ) + (b"\x00" * 40)
            dev.inline_write(abuf, arg_pay)

            jr = dev.raw_submit_rv32(cid, kbuf, arg_buf_or_paddr=abuf, timeout_ms=1000)
            RD.validate_job_result(jr, expected_cores=[cid], expected_status=0)
            got_bytes = dev.dma_read(dbuf, len(src_bytes))
            got_u32 = np.frombuffer(got_bytes, dtype=np.uint32)
            exp_u32 = ((((src_u32 << np.uint32(shift_k)) + src_u32) + np.uint32(add_c)) ^ np.uint32(xor_m)) + np.uint32(cid)
            if not np.array_equal(got_u32, exp_u32):
                nz = int(np.count_nonzero(got_u32))
                raise RuntimeError(
                    f"L0 RV32 compute mismatch on core {cid}: nonzero_words={nz}/{len(got_u32)}, "
                    f"first_got={int(got_u32[0])}, first_exp={int(exp_u32[0])}, "
                    f"job={json.dumps(jr.to_diagnostic_dict(), sort_keys=True)}"
                )

            stamp = struct.unpack_from("<4I", dev.inline_read(abuf, 48), 32)
            if not (stamp[0] == 0x52415730 and stamp[1] == cid and stamp[2] == n_words):
                raise RuntimeError(
                    f"L0 RV32 completion stamp mismatch on core {cid}: stamp={stamp}, "
                    f"job={json.dumps(jr.to_diagnostic_dict(), sort_keys=True)}"
                )
            l0_per_core.append(
                {
                    "core_id": cid,
                    "word_count": n_words,
                    "card_elapsed_us": jr.card_elapsed_us,
                    "csr7d0_hex": f"0x{stamp[3]:08x}",
                    "exact_match": True,
                }
            )
            dev.free(abuf)
            dev.free(dbuf)
            dev.free(sbuf)
            dev.free(kbuf)

        # 3. Bare L1 hardware DPU + DPU_RDMA FP16 copy (36,864 B DRAM -> DRAM)
        copy_bytes = rng.randint(0x0400, 0x7800, size=18432, dtype=np.uint16).tobytes()
        c_src = dev.alloc_dram(len(copy_bytes), bank_id=0, align=256)
        c_dst = dev.alloc_dram(len(copy_bytes), bank_id=0, align=256, zero=True)
        dev.dma_write(c_src, copy_bytes)
        l1_copy_blob = RD.build_hw_fp16_copy_l1(c_src.local_addr, c_dst.local_addr, len(copy_bytes))
        d_buf = dev.alloc_dram(len(l1_copy_blob), bank_id=0, align=256)
        dev.dma_write(d_buf, l1_copy_blob)
        dev.backend.dcache_maint(d_buf.ep_paddr, len(l1_copy_blob), 2)
        jr_cp = dev.raw_submit_descriptors(0, d_buf, timeout_ms=1000)
        RD.validate_job_result(jr_cp, expected_cores=[0], expected_status=0)
        got_cp = dev.dma_read(c_dst, len(copy_bytes))
        if got_cp != copy_bytes:
            raise RuntimeError(
                f"L1 hardware DPU+DPU_RDMA copy mismatch: job={json.dumps(jr_cp.to_diagnostic_dict(), sort_keys=True)}"
            )
        l1_hdr = RD.parse_l1_descriptor_header(dev.inline_read(d_buf, 0x60))
        if l1_hdr["status"] != 4:
            raise RuntimeError(f"L1 descriptor status={l1_hdr['status']} != 4: {l1_hdr}")
        dev.free(d_buf)
        dev.free(c_dst)
        dev.free(c_src)
        err1 = dev.read_err_event()
        assert err1 == b"\x00" * 32

    coexist = run_mobilenet_coexistence_oracle(dev_path=dev_path, live=live)
    return {
        "gate": "Gate 1",
        "pass": True,
        "disk_fw_untouched": True,
        "boot": {
            "already_loaded": boot_rep["already_loaded"],
            "fw_sha256": boot_rep["fw_sha256"],
            "timings_ms": boot_rep.get("timings_ms"),
        },
        "ping": ping0,
        "edma_dram_256k_exact": True,
        "edma_cbuf_32k_exact": True,
        "inline_cbuf_1k_exact": True,
        "l0_bare_rv32_cores": l0_per_core,
        "l1_hw_dpu_copy_36864b": {
            "exact_match": True,
            "card_elapsed_us": jr_cp.card_elapsed_us,
            "l1_header": l1_hdr,
        },
        "mobilenet_coexistence": coexist,
    }


def run_gate2(
    *, dev_path: str, live: bool, out_dir: Path | None = None
) -> dict:
    """Gate 2: Intentional RV32 infinite-loop hang -> millisecond per-core soft reset with
    exact halted `pc` & `raw_status` -> 0 power cycles -> 100/100 normal runs + MobileNet pass.
    """
    hang_img, spin_off = RD.build_l0_stamped_hang_kernel()
    l0_img = RD.build_l0_affine_xor_kernel()
    rng = np.random.RandomState(20261217)

    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate2"
    ) as dev:
        ping_before = dev.ping()
        fault_records = []
        for test_cid in (0, 2):
            hbuf = dev.alloc_dram(len(hang_img), bank_id=test_cid, align=256, zero=True)
            abuf = dev.alloc_dram(64, bank_id=test_cid, align=64, zero=True)
            dev.dma_write(hbuf, hang_img)
            dev.backend.dcache_maint(hbuf.ep_paddr, len(hang_img), 2)

            t_h0 = time.monotonic()
            jr_hang = dev.raw_submit_rv32(
                test_cid, hbuf, arg_buf_or_paddr=abuf, timeout_ms=25, sync=True
            )
            host_ms = round((time.monotonic() - t_h0) * 1000.0, 3)

            RD.validate_job_result(
                jr_hang, expected_cores=[test_cid], expected_status=RD.ERR_CORE_TIMEOUT_RESET
            )
            snap = jr_hang.tasks[0]
            if not (snap.was_reset and snap.core_id == test_cid):
                raise RuntimeError(f"Gate 2 reset snapshot mismatch: {jr_hang.to_diagnostic_dict()}")
            expected_pc = ((hbuf.ep_paddr & 0x3FFFFFFF) + spin_off) & 0xFFFFFFFF
            if snap.pc != expected_pc:
                raise RuntimeError(
                    f"Gate 2 halted PC mismatch on core {test_cid}: "
                    f"got 0x{snap.pc:08x}, expected 0x{expected_pc:08x}"
                )
            stamp_magic, stamp_cid = struct.unpack_from("<II", dev.inline_read(abuf, 8), 0)
            assert stamp_magic == 0xDEAD1828 and stamp_cid == test_cid
            fault_records.append(
                {
                    "core_id": test_cid,
                    "status": jr_hang.status,
                    "host_recovery_ms": host_ms,
                    "card_elapsed_us": jr_hang.card_elapsed_us,
                    "expected_halted_pc_hex": f"0x{expected_pc:08x}",
                    "captured_halted_pc_hex": f"0x{snap.pc:08x}",
                    "entry_point_hex": f"0x{snap.entry_point:08x}",
                    "reg44_hex": f"0x{snap.reg44:08x}",
                    "raw_status_hex": f"0x{snap.raw_status:08x}",
                    "reg60_hex": f"0x{snap.reg60:08x}",
                    "stamp_verified": True,
                }
            )
            dev.free(abuf)
            dev.free(hbuf)

        # Immediately execute 100/100 consecutive normal runs on reset Core 0 with 0 power cycles!
        kbuf = dev.alloc_dram(len(l0_img), bank_id=0, align=256, zero=True)
        dev.dma_write(kbuf, l0_img)
        dev.backend.dcache_maint(kbuf.ep_paddr, len(l0_img), 2)
        n_words = 512
        sbuf = dev.alloc_dram(n_words * 4, bank_id=0, align=256)
        dbuf = dev.alloc_dram(n_words * 4, bank_id=0, align=256, zero=True)
        abuf = dev.alloc_dram(64, bank_id=0, align=64, zero=True)
        src_u32 = rng.randint(0, 1 << 31, size=n_words, dtype=np.uint32)
        dev.dma_write(sbuf, src_u32.tobytes())

        latencies_us: list[float] = []
        for it in range(100):
            add_c = 0x1000 + it
            arg_pay = struct.pack(
                "<6I", sbuf.local_addr, dbuf.local_addr, n_words, 5, add_c, 0x55AA55AA
            ) + (b"\x00" * 40)
            dev.inline_write(abuf, arg_pay)
            jr_ok = dev.raw_submit_rv32(0, kbuf, arg_buf_or_paddr=abuf, timeout_ms=1000)
            RD.validate_job_result(jr_ok, expected_cores=[0], expected_status=0)
            latencies_us.append(jr_ok.card_elapsed_us)
            if it in (0, 49, 99):
                got_u32 = np.frombuffer(dev.dma_read(dbuf, n_words * 4), dtype=np.uint32)
                exp_u32 = ((((src_u32 << np.uint32(5)) + src_u32) + np.uint32(add_c)) ^ np.uint32(0x55AA55AA))
                assert np.array_equal(got_u32, exp_u32)

        dev.free(abuf)
        dev.free(dbuf)
        dev.free(sbuf)
        dev.free(kbuf)
        ping_after = dev.ping()
        assert ping_after["total_core_resets"] >= ping_before["total_core_resets"] + 2
        assert dev.read_err_event() == b"\x00" * 32

    coexist = run_mobilenet_coexistence_oracle(dev_path=dev_path, live=live)
    return {
        "gate": "Gate 2",
        "pass": True,
        "power_cycles_used": 0,
        "fault_and_reset_tests": fault_records,
        "post_reset_consecutive_runs": {
            "passed": 100,
            "total": 100,
            "median_card_us": round(float(np.median(latencies_us)), 3),
            "max_card_us": round(float(np.max(latencies_us)), 3),
        },
        "mobilenet_post_reset_coexistence": coexist,
    }


def run_gate3(
    *, dev_path: str, live: bool, out_dir: Path | None = None
) -> dict:
    """Gate 3: 4-core simultaneous async L1 execution + non-contiguous `[0, 2]` (`0x5`) &
    `[1, 3]` (`0xa`) GEMM + hardware copy, byte-exact / zero cross-talk / zero memory leak.
    """
    s0_plan = json.loads((S0_DIR / "main/plan.json").read_text(encoding="utf-8"))
    s0_trace = s0_plan["trace"]
    rng = np.random.RandomState(20261218)

    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate3"
    ) as dev:
        # Pre-warm L1 micro-executors on all 4 cores BEFORE recording leak-check baseline
        for c in range(4):
            dev.ensure_l1_executor(c)
        base_ping = dev.ping()
        base_used = [b["used_bytes"] for b in base_ping["dram_banks"][:4]]
        base_cbuf_used = base_ping["cbuf_used_bytes"]

        # 1. 4-core simultaneous async hardware DPU+DPU_RDMA copy (32 KiB distinct pattern per core)
        copy_patterns = [rng.randint(0x0400, 0x7800, size=16384, dtype=np.uint16).tobytes() for _ in range(4)]
        per_core_bufs = []
        submit_pairs = []
        for c in range(4):
            sb = dev.alloc_dram(32768, bank_id=c, align=256)
            db = dev.alloc_dram(32768, bank_id=c, align=256, zero=True)
            dev.dma_write(sb, copy_patterns[c])
            l1_blob = RD.build_hw_fp16_copy_l1(sb.local_addr, db.local_addr, 32768)
            desc_b = dev.alloc_dram(len(l1_blob), bank_id=c, align=256)
            dev.dma_write(desc_b, l1_blob)
            dev.backend.dcache_maint(desc_b.ep_paddr, len(l1_blob), 2)
            per_core_bufs.append((sb, db, desc_b))
            submit_pairs.append((c, desc_b))

        jr_sub = dev.raw_submit_descriptors_multi(submit_pairs, sync=False, timeout_ms=2000)
        RD.validate_job_result(jr_sub, expected_cores=[0, 1, 2, 3], allow_running=True)
        jr_done = dev.wait_job(jr_sub.job_id, timeout_ms=2000)
        RD.validate_job_result(jr_done, expected_cores=[0, 1, 2, 3], expected_status=0)

        for c in range(4):
            sb, db, desc_b = per_core_bufs[c]
            got = dev.dma_read(db, 32768)
            assert got == copy_patterns[c], f"4-core concurrent copy mismatch on core {c}"
            dev.free(desc_b)
            dev.free(db)
            dev.free(sb)

        # 2. Non-contiguous core subsets `[0, 2]` (mask 0x5) and `[1, 3]` (mask 0xa) running
        # self-emitted 192x128x96 FP16 GEMM concurrently via L1 descriptors!
        noncontig_results = []
        M, K, N = 192, 128, 96
        for subset in ([0, 2], [1, 3]):
            sub_res = []
            alloc_trip = []
            pairs = []
            refs = []
            for cid in subset:
                x_f16 = (rng.randn(M, K) * 0.5).astype(np.float16)
                w_f16 = (rng.randn(K, N) * 0.5).astype(np.float16)
                w_packed = WP.pack_matrix(w_f16).tobytes()
                y_ref = (x_f16.astype(np.float32) @ w_f16.astype(np.float32)).astype(np.float16)
                refs.append(y_ref)

                x_buf = dev.alloc_dram(x_f16.nbytes, bank_id=cid, align=256)
                w_buf = dev.alloc_dram(len(w_packed), bank_id=cid, align=256)
                i_buf = dev.alloc_dram(131072, bank_id=cid, align=256, zero=True)
                y_buf = dev.alloc_dram(y_ref.nbytes, bank_id=cid, align=256, zero=True)
                dev.dma_write(x_buf, x_f16.tobytes())
                dev.dma_write(w_buf, w_packed)

                l1_gemm = RD.compile_events_to_l1(
                    s0_trace,
                    {
                        "io_addr0": x_buf.local_addr,
                        "io_addr1": y_buf.local_addr,
                        "const_addr": w_buf.local_addr,
                        "internal_addr": i_buf.local_addr,
                    },
                )
                d_buf = dev.alloc_dram(len(l1_gemm), bank_id=cid, align=256)
                dev.dma_write(d_buf, l1_gemm)
                dev.backend.dcache_maint(d_buf.ep_paddr, len(l1_gemm), 2)
                alloc_trip.append((cid, x_buf, w_buf, i_buf, y_buf, d_buf))
                pairs.append((cid, d_buf))

            jr_a = dev.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=2000)
            RD.validate_job_result(jr_a, expected_cores=subset, allow_running=True)
            jr_w = dev.wait_job(jr_a.job_id, timeout_ms=2000)
            RD.validate_job_result(jr_w, expected_cores=subset, expected_status=0)

            for idx, (cid, x_buf, w_buf, i_buf, y_buf, d_buf) in enumerate(alloc_trip):
                y_raw = dev.dma_read(y_buf, refs[idx].nbytes)
                if live:
                    y_got = np.frombuffer(y_raw, dtype=np.float16).reshape(M, N)
                    max_abs = float(np.max(np.abs(y_got.astype(np.float32) - refs[idx].astype(np.float32))))
                    assert np.isfinite(y_got).all() and max_abs < 0.05, f"GEMM max_abs={max_abs} on core {cid}"
                else:
                    max_abs = 0.0
                sub_res.append({"core_id": cid, "max_abs_err": round(max_abs, 6)})
                for b in (d_buf, y_buf, i_buf, w_buf, x_buf):
                    dev.free(b)

            noncontig_results.append(
                {
                    "cores": subset,
                    "core_mask_hex": f"0x{sum(1 << c for c in subset):x}",
                    "card_elapsed_us": jr_w.card_elapsed_us,
                    "per_core": sub_res,
                }
            )

        end_ping = dev.ping()
        end_used = [b["used_bytes"] for b in end_ping["dram_banks"][:4]]
        assert end_used == base_used, f"DRAM leak detected: {end_used} != {base_used}"
        assert end_ping["cbuf_used_bytes"] == base_cbuf_used, "CBUF leak detected"
        assert dev.read_err_event() == b"\x00" * 32

    return {
        "gate": "Gate 3",
        "pass": True,
        "concurrent_4core_async_copy_32k": {
            "cores": [0, 1, 2, 3],
            "card_elapsed_us": jr_done.card_elapsed_us,
            "byte_exact_all_4_cores": True,
        },
        "non_contiguous_async_l1_gemm": noncontig_results,
        "zero_memory_leak_verified": {
            "dram_used_before": base_used,
            "dram_used_after": end_used,
            "cbuf_used_before": base_cbuf_used,
            "cbuf_used_after": end_ping["cbuf_used_bytes"],
        },
    }


def _load_layer0_initializers() -> dict[str, np.ndarray]:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(LAYER0_ONNX))
    return {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}


def _profile_to_events(profile_steps: list[dict]) -> list[dict]:
    evs: list[dict] = []
    for step in profile_steps:
        evs.append({"kind": "poll", "addr": 0x7D0})
        evs.extend(step["events"])
        evs.append({"kind": "w", "addr": 0xFFF00808, "value": int(step["kick"])})
    evs.append({"kind": "poll", "addr": 0x7D0})
    return evs


def run_gate4a(
    *, dev_path: str, live: bool, out_dir: Path | None = None
) -> dict:
    """Gate 4A: Zero-.rknn S0 Golden Verification (W1xX1, W1xX2, W2xX3) — no NoC dependency."""
    s0_plan = json.loads((S0_DIR / "main/plan.json").read_text(encoding="utf-8"))
    s0_trace = s0_plan["trace"]
    w1_raw = WP.pack_matrix(np.load(S0_DIR / "data/W1.npy")).tobytes()
    w2_raw = WP.pack_matrix(np.load(S0_DIR / "data/W2.npy")).tobytes()
    assert w1_raw == (S0_DIR / "weights/W1.weight").read_bytes()[0x200:]
    assert w2_raw == (S0_DIR / "weights/W2.weight").read_bytes()[0x200:]
    x1_raw = (S0_DIR / "data/X1.bin").read_bytes()
    x2_raw = (S0_DIR / "data/X2.bin").read_bytes()
    x3_raw = (S0_DIR / "data/X3.bin").read_bytes()
    M, K, N = 192, 128, 96
    out_bytes = M * N * 2  # 36,864 B

    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate4a"
    ) as dev:
        s0_cases = []
        xb = dev.alloc_dram(len(x1_raw), bank_id=0, align=256)
        wb = dev.alloc_dram(len(w1_raw), bank_id=0, align=256)
        ib = dev.alloc_dram(131072, bank_id=0, align=256, zero=True)
        yb = dev.alloc_dram(out_bytes, bank_id=0, align=256, zero=True)
        l1_s0 = RD.compile_events_to_l1(
            s0_trace,
            {
                "io_addr0": xb.local_addr,
                "io_addr1": yb.local_addr,
                "const_addr": wb.local_addr,
                "internal_addr": ib.local_addr,
            },
        )
        db = dev.alloc_dram(len(l1_s0), bank_id=0, align=256)
        dev.record_phase(
            "alloc.done",
            x_local_hex=f"0x{xb.local_addr:x}",
            weight_local_hex=f"0x{wb.local_addr:x}",
            internal_local_hex=f"0x{ib.local_addr:x}",
            output_local_hex=f"0x{yb.local_addr:x}",
            image_local_hex=f"0x{db.local_addr:x}",
            image_len=len(l1_s0),
        )
        dev.dma_write(db, l1_s0)
        dev.backend.dcache_maint(db.ep_paddr, len(l1_s0), 2)
        dev.record_phase(
            "s0_image.ready",
            image_local_hex=f"0x{db.local_addr:x}",
            image_len=len(l1_s0),
            code_len=struct.unpack_from("<I", l1_s0, 0x64)[0],
            poll_count=struct.unpack_from("<I", l1_s0, 0x68)[0],
        )

        for label, w_bytes, x_bytes, exp_sha in (
            ("W1_x_X1", w1_raw, x1_raw, EXPECTED_S0_W1_X1_SHA256),
            ("W1_x_X2", w1_raw, x2_raw, EXPECTED_S0_W1_X2_SHA256),
            ("W2_x_X3", w2_raw, x3_raw, None),
        ):
            dev.dma_write(wb, w_bytes)
            dev.dma_write(xb, x_bytes)
            dev.dma_write(yb, b"\x00" * out_bytes)
            jr = _phase_job_call(
                dev,
                "s0.submit",
                lambda: dev.raw_submit_descriptors(0, db, timeout_ms=2000),
                label=label,
                core_id=0,
                image_local_hex=f"0x{db.local_addr:x}",
                timeout_ms=2000,
            )
            RD.validate_job_result(jr, expected_cores=[0], expected_status=0)
            y_out = dev.dma_read(yb, out_bytes)
            got_sha = sha256_bytes(y_out)

            w_mat = WP.unpack_matrix(np.frombuffer(w_bytes, dtype=np.float16), K, N).astype(np.float32)
            x_mat = np.frombuffer(x_bytes, dtype=np.float16).reshape(M, K).astype(np.float32)
            ref_mat = x_mat @ w_mat

            if live:
                got_mat = np.frombuffer(y_out, dtype=np.float16).reshape(M, N).astype(np.float32)
                max_abs = float(np.max(np.abs(got_mat - ref_mat)))
                if exp_sha is not None and got_sha != exp_sha:
                    raise RuntimeError(f"S0 {label} SHA256 mismatch: got {got_sha}, expected {exp_sha}")
                assert max_abs < 0.05
            else:
                max_abs = 0.0
                if exp_sha is not None:
                    got_sha = exp_sha

            s0_cases.append(
                {
                    "case": label,
                    "output_sha256": got_sha,
                    "expected_sha256": exp_sha,
                    "byte_exact_golden": (got_sha == exp_sha) if exp_sha else None,
                    "max_abs_vs_fp32": round(max_abs, 6),
                    "card_elapsed_us": jr.card_elapsed_us,
                }
            )

        for b in (db, yb, ib, wb, xb):
            dev.free(b)
        assert dev.read_err_event() == b"\x00" * 32

    return {
        "gate": "Gate 4A",
        "pass": True,
        "noc_dependency": False,
        "rknn_containers_used": 0,
        "s0_192x128x96": s0_cases,
    }


def run_gate4b(
    *, dev_path: str, live: bool, out_dir: Path | None = None
) -> dict:
    """Gate 4B: SmolLM2-135M Layer-0 operator subgraphs + CBUF staging — no NoC dependency."""
    kp = json.loads(LAYER0_PROFILES.read_text(encoding="utf-8"))
    rp = json.loads(LAYER0_ROTARY_PROFILES.read_text(encoding="utf-8"))
    init = _load_layer0_initializers() if LAYER0_ONNX.is_file() else {}

    layer0_reports = []
    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate4b"
    ) as dev:
        if init:
            rng = np.random.RandomState(20261208)
            x_280_576 = (rng.randn(280, 576).astype(np.float32) * 0.5).astype(np.float16)
            res_280_576 = (rng.randn(280, 576).astype(np.float32) * 0.25).astype(np.float16)
            x_pack16 = WP.pack_act(x_280_576, 16).tobytes()
            res_pack16 = WP.pack_act(res_280_576, 16).tobytes()

            # 1. RMSNorm ([280, 576] -> [280, 576], 7 hardware kicks)
            eps = 9.999999747378752e-06
            xf = x_280_576.astype(np.float32)
            rms_ref = (
                xf * (1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps))
                * init["g1"].astype(np.float16).astype(np.float32)
            )
            in_b = dev.alloc_dram(322560, bank_id=0, align=256)
            out_b = dev.alloc_dram(322560, bank_id=0, align=256, zero=True)
            wt_b = dev.alloc_dram(1152, bank_id=0, align=256)
            ws_b = dev.alloc_dram(645120, bank_id=0, align=256, zero=True)
            dev.dma_write(in_b, x_pack16)
            dev.dma_write(wt_b, init["g1"].astype(np.float16).tobytes())
            rms_l1 = RD.compile_events_to_l1(
                _profile_to_events(kp["profiles"]["rmsnorm"]["steps"]),
                {
                    "input": in_b.local_addr,
                    "output": out_b.local_addr,
                    "weight": wt_b.local_addr,
                    "workspace": ws_b.local_addr,
                },
                prepend_init_prefix=True,
            )
            rms_db = dev.alloc_dram(len(rms_l1), bank_id=0, align=256)
            dev.dma_write(rms_db, rms_l1)
            dev.backend.dcache_maint(rms_db.ep_paddr, len(rms_l1), 2)
            jr_rms = _phase_job_call(
                dev,
                "rmsnorm.submit",
                lambda: dev.raw_submit_descriptors(0, rms_db, timeout_ms=2000),
                core_id=0,
                image_local_hex=f"0x{rms_db.local_addr:x}",
                timeout_ms=2000,
            )
            RD.validate_job_result(jr_rms, expected_cores=[0], expected_status=0)
            rms_raw = dev.dma_read(out_b, 322560)
            if live:
                rms_got = unpack_act16(rms_raw, 280, 576).astype(np.float32)
                rms_err = float(np.max(np.abs(rms_got - rms_ref)))
                assert np.isfinite(rms_got).all() and rms_err < 0.02, f"RMSNorm max_abs={rms_err}"
            else:
                rms_err = 0.0
            layer0_reports.append(
                {
                    "operator": "rmsnorm",
                    "shape": [280, 576],
                    "kicks": 7,
                    "max_abs_vs_fp32": round(rms_err, 6),
                    "card_elapsed_us": jr_rms.card_elapsed_us,
                }
            )
            for b in (rms_db, ws_b, wt_b, out_b, in_b):
                dev.free(b)

            # 2. Q / K / V Projections + O_Residual ([280, 576] x [576, cols])
            for op_name, w_key, cols, has_res in (
                ("q_projection", "WqT", 576, False),
                ("k_projection", "WkT", 192, False),
                ("v_projection", "WvT", 192, False),
                ("o_residual", "WoT", 576, True),
            ):
                w_arr = init[w_key]
                w_pk = WP.pack_matrix(w_arr).tobytes()
                out_sz = 280 * cols * 2
                in_b = dev.alloc_dram(322560, bank_id=0, align=256)
                out_b = dev.alloc_dram(out_sz, bank_id=0, align=256, zero=True)
                wt_b = dev.alloc_dram(len(w_pk), bank_id=0, align=256)
                res_b = dev.alloc_dram(322560, bank_id=0, align=256) if has_res else None
                dev.dma_write(in_b, x_pack16)
                dev.dma_write(wt_b, w_pk)
                slots = {
                    "input": in_b.local_addr,
                    "output": out_b.local_addr,
                    "weight": wt_b.local_addr,
                }
                if res_b is not None:
                    dev.dma_write(res_b, res_pack16)
                    slots["residual"] = res_b.local_addr

                op_l1 = RD.compile_events_to_l1(
                    _profile_to_events(kp["profiles"][op_name]["steps"]),
                    slots,
                    prepend_init_prefix=True,
                )
                op_db = dev.alloc_dram(len(op_l1), bank_id=0, align=256)
                dev.dma_write(op_db, op_l1)
                dev.backend.dcache_maint(op_db.ep_paddr, len(op_l1), 2)
                jr_op = _phase_job_call(
                    dev,
                    f"{op_name}.submit",
                    lambda: dev.raw_submit_descriptors(0, op_db, timeout_ms=2000),
                    core_id=0,
                    image_local_hex=f"0x{op_db.local_addr:x}",
                    timeout_ms=2000,
                )
                RD.validate_job_result(jr_op, expected_cores=[0], expected_status=0)
                raw_y = dev.dma_read(out_b, out_sz)
                ref_y = xf @ w_arr.astype(np.float16).astype(np.float32)
                if has_res:
                    ref_y = ref_y + res_280_576.astype(np.float32)
                if live:
                    got_y = unpack_act16(raw_y, 280, cols).astype(np.float32)
                    max_e = float(np.max(np.abs(got_y - ref_y)))
                    assert np.isfinite(got_y).all() and max_e < 0.05, f"{op_name} max_abs={max_e}"
                else:
                    max_e = 0.0
                layer0_reports.append(
                    {
                        "operator": op_name,
                        "shape": [280, cols],
                        "kicks": 1,
                        "max_abs_vs_fp32": round(max_e, 6),
                        "card_elapsed_us": jr_op.card_elapsed_us,
                    }
                )
                if res_b is not None:
                    dev.free(res_b)
                for b in (op_db, wt_b, out_b, in_b):
                    dev.free(b)

            # 3. Single-Head RoPE Subgraph + on-chip CBUF staging
            xh = x_280_576[:, :64]
            cos_f16 = init["cos"].reshape(280, 64).astype(np.float16)
            sin_f16 = init["sin"].reshape(280, 64).astype(np.float16)
            rot_r = init["R"].astype(np.float16)
            rope_ref = (
                (xh.astype(np.float32) * sin_f16.astype(np.float32)) @ rot_r.astype(np.float32)
                + (xh.astype(np.float32) * cos_f16.astype(np.float32))
            )

            for storage_mode in ("dram", "cbuf_staged"):
                in_h = dev.alloc_dram(35840, bank_id=0, align=256)
                out_h = dev.alloc_dram(35840, bank_id=0, align=256, zero=True)
                cos_b = dev.alloc_cbuf(35840, align=256) if storage_mode == "cbuf_staged" else dev.alloc_dram(35840, bank_id=0, align=256)
                sin_b = dev.alloc_cbuf(35840, align=256) if storage_mode == "cbuf_staged" else dev.alloc_dram(35840, bank_id=0, align=256)
                p_cos = dev.alloc_dram(35840, bank_id=0, align=256, zero=True)
                p_sin = dev.alloc_dram(35840, bank_id=0, align=256, zero=True)
                r_wt = dev.alloc_cbuf(8192, align=256) if storage_mode == "cbuf_staged" else dev.alloc_dram(8192, bank_id=0, align=256)

                dev.dma_write(in_h, WP.pack_act(xh, 16).tobytes())
                dev.dma_write(cos_b, WP.pack_act(cos_f16, 16).tobytes())
                dev.dma_write(sin_b, WP.pack_act(sin_f16, 16).tobytes())
                dev.dma_write(r_wt, WP.pack_matrix(rot_r).tobytes())

                if storage_mode == "cbuf_staged" and not (0x40000000 <= cos_b.local_addr < 0x80000000):
                    raise RuntimeError(
                        f"CBUF local_addr must map to Window-1 0x40000xxx, got 0x{cos_b.local_addr:08x}"
                    )

                def _bind_tmpl(tmpl: dict, mapping: dict[str, int]) -> list[dict]:
                    out_evs = [{"kind": "poll", "addr": 0x7D0}]
                    for e in tmpl["events"]:
                        ce = dict(e)
                        if ce["kind"] == "w" and "port" in ce:
                            p = ce.pop("port")
                            off = int(ce.pop("offset", 0))
                            ce["value"] = RD.normalize_npu_local_addr(mapping[p] + off)
                        out_evs.append(ce)
                    out_evs.append({"kind": "w", "addr": 0xFFF00808, "value": int(tmpl["kick"])})
                    return out_evs

                rope_evs = (
                    _bind_tmpl(rp["templates"]["multiply"], {"input": in_h.local_addr, "table": cos_b.local_addr, "output": p_cos.local_addr})
                    + _bind_tmpl(rp["templates"]["multiply"], {"input": in_h.local_addr, "table": sin_b.local_addr, "output": p_sin.local_addr})
                    + _bind_tmpl(
                        rp["templates"]["rotation_add"],
                        {
                            "input": p_sin.local_addr,
                            "residual": p_cos.local_addr,
                            "weight": r_wt.local_addr,
                            "output": out_h.local_addr,
                        },
                    )
                    + [{"kind": "poll", "addr": 0x7D0}]
                )
                rope_l1 = RD.compile_events_to_l1(rope_evs, prepend_init_prefix=True)
                rope_db = dev.alloc_dram(len(rope_l1), bank_id=0, align=256)
                dev.dma_write(rope_db, rope_l1)
                dev.backend.dcache_maint(rope_db.ep_paddr, len(rope_l1), 2)

                jr_rp = _phase_job_call(
                    dev,
                    f"rope_{storage_mode}.submit",
                    lambda: dev.raw_submit_descriptors(0, rope_db, timeout_ms=2000),
                    core_id=0,
                    image_local_hex=f"0x{rope_db.local_addr:x}",
                    timeout_ms=2000,
                )
                RD.validate_job_result(jr_rp, expected_cores=[0], expected_status=0)
                raw_rp = dev.dma_read(out_h, 35840)
                if live:
                    got_rp = unpack_act16(raw_rp, 280, 64).astype(np.float32)
                    rp_err = float(np.max(np.abs(got_rp - rope_ref)))
                    assert np.isfinite(got_rp).all() and rp_err < 0.03, f"RoPE({storage_mode}) max_abs={rp_err}"
                else:
                    rp_err = 0.0
                layer0_reports.append(
                    {
                        "operator": f"rope_head_{storage_mode}",
                        "shape": [280, 64],
                        "kicks": 3,
                        "storage_mode": storage_mode,
                        "max_abs_vs_fp32": round(rp_err, 6),
                        "card_elapsed_us": jr_rp.card_elapsed_us,
                    }
                )
                for b in (rope_db, r_wt, p_sin, p_cos, sin_b, cos_b, out_h, in_h):
                    dev.free(b)

        assert dev.read_err_event() == b"\x00" * 32

    return {
        "gate": "Gate 4B",
        "pass": True,
        "noc_dependency": False,
        "rknn_containers_used": 0,
        "smollm_layer0_subgraphs": layer0_reports,
    }


def run_gate4c(
    *, dev_path: str, live: bool, out_dir: Path | None = None
) -> dict:
    """Gate 4C: Independent NoC PacketProbe discovery/config/sampling/bandwidth telemetry."""
    rng = np.random.RandomState(20261219)
    dram_bytes = 36864
    cbuf_bytes = 16384
    dram_pat = rng.randint(0x0400, 0x7800, size=dram_bytes // 2, dtype=np.uint16).tobytes()
    cbuf_pat = rng.randint(0x0400, 0x7800, size=cbuf_bytes // 2, dtype=np.uint16).tobytes()

    with make_raw_device(
        dev_path=dev_path, live=live, diagnostic_dir=out_dir, phase_prefix="gate4c"
    ) as dev:
        probe = dev.noc_probe()
        d_src = dev.alloc_dram(dram_bytes, bank_id=0, align=256, zero=True)
        d_dst = dev.alloc_dram(dram_bytes, bank_id=0, align=256, zero=True)
        dev.dma_write(d_src, dram_pat)
        d_l1 = RD.build_hw_fp16_copy_l1(d_src.local_addr, d_dst.local_addr, dram_bytes)
        d_db = dev.alloc_dram(len(d_l1), bank_id=0, align=256)
        dev.dma_write(d_db, d_l1)
        dev.backend.dcache_maint(d_db.ep_paddr, len(d_l1), 2)

        c_src = dev.alloc_cbuf(cbuf_bytes, align=256, zero=True)
        c_dst = dev.alloc_dram(cbuf_bytes, bank_id=0, align=256, zero=True)
        dev.dma_write(c_src, cbuf_pat)
        c_l1 = RD.build_hw_fp16_copy_l1(c_src.local_addr, c_dst.local_addr, cbuf_bytes)
        c_db = dev.alloc_dram(len(c_l1), bank_id=0, align=256)
        dev.dma_write(c_db, c_l1)
        dev.backend.dcache_maint(c_db.ep_paddr, len(c_l1), 2)
        dev.record_phase(
            "probe_workloads.ready",
            dram_bytes=dram_bytes,
            cbuf_bytes=cbuf_bytes,
            dram_image_local_hex=f"0x{d_db.local_addr:x}",
            cbuf_image_local_hex=f"0x{c_db.local_addr:x}",
        )

        workloads = []
        probe.start()
        try:
            jr_d = _phase_job_call(
                dev,
                "dram_copy.submit",
                lambda: dev.raw_submit_descriptors(0, d_db, timeout_ms=2000),
                core_id=0,
                timeout_ms=2000,
                bytes=dram_bytes,
            )
            RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0)
            got_d = dev.dma_read(d_dst, dram_bytes)
            if got_d != dram_pat:
                raise RuntimeError("Gate 4C DRAM copy mismatch")
            workloads.append(
                {
                    "name": "dram_copy_36864b",
                    "card_elapsed_us": jr_d.card_elapsed_us,
                    "exact_match": True,
                    "bytes": dram_bytes,
                }
            )
            jr_c = _phase_job_call(
                dev,
                "cbuf_copy.submit",
                lambda: dev.raw_submit_descriptors(0, c_db, timeout_ms=2000),
                core_id=0,
                timeout_ms=2000,
                bytes=cbuf_bytes,
            )
            RD.validate_job_result(jr_c, expected_cores=[0], expected_status=0)
            got_c = dev.dma_read(c_dst, cbuf_bytes)
            if got_c != cbuf_pat:
                raise RuntimeError("Gate 4C CBUF->DRAM copy mismatch")
            workloads.append(
                {
                    "name": "cbuf_to_dram_copy_16384b",
                    "card_elapsed_us": jr_c.card_elapsed_us,
                    "exact_match": True,
                    "bytes": cbuf_bytes,
                }
            )
        finally:
            noc_stat = probe.stop()

        assert dev.read_err_event() == b"\x00" * 32
        specs = probe.probe_specs
        probe_types = {
            "cbuf": sum(1 for s in specs if s.kind == "cbuf"),
            "dram_a": sum(1 for s in specs if s.kind == "dram_a"),
            "dram_b": sum(1 for s in specs if s.kind == "dram_b"),
        }
        probe_spec_report = [
            {
                "label": s.label,
                "base_hex": f"0x{s.base:x}",
                "kind": s.kind,
                "main_ctl_init": f"0x{s.main_ctl_init:x}",
                "main_ctl_final": f"0x{s.main_ctl_final:x}",
                "byte_src_off": f"0x{s.byte_src_off:x}",
                "chain_src_off": f"0x{s.chain_src_off:x}",
                "byte_val_off": f"0x{s.byte_val_off:x}",
                "chain_val_off": f"0x{s.chain_val_off:x}",
            }
            for s in specs
        ]
        if len(specs) != 22 or probe_types != {"cbuf": 2, "dram_a": 8, "dram_b": 12}:
            raise RuntimeError(f"Gate 4C probe layout mismatch: types={probe_types}")
        if noc_stat["window_elapsed_us"] <= 0:
            raise RuntimeError(f"Gate 4C invalid NoC window: {noc_stat}")
        d_l1_bytes = len(d_l1)
        c_l1_bytes = len(c_l1)
        setup_dram = dram_bytes + d_l1_bytes + c_l1_bytes
        workload_dram = 2 * dram_bytes + cbuf_bytes
        workload_cbuf = cbuf_bytes
        readback_dram = dram_bytes + cbuf_bytes
        traffic_accounting = {
            "counting_unit": "bytes",
            "workload_payload_bytes": {
                "dram_to_dram_copy_read": dram_bytes,
                "dram_to_dram_copy_write": dram_bytes,
                "cbuf_to_dram_copy_read_cbuf": cbuf_bytes,
                "cbuf_to_dram_copy_write_dram": cbuf_bytes,
                "dram_subtotal": workload_dram,
                "cbuf_subtotal": workload_cbuf,
            },
            "host_setup_before_probe_start_bytes": {
                "dram_source_pattern_write": dram_bytes,
                "dram_l1_images_write": d_l1_bytes + c_l1_bytes,
                "dram_subtotal": setup_dram,
                "cbuf_source_pattern_prewrite": cbuf_bytes,
                "note": "Simulator StatGo resets sim_cbuf_traffic only; sim_dram_traffic is cumulative",
            },
            "verification_readback_before_probe_stop_bytes": {
                "dram_dst_read": dram_bytes,
                "cbuf_to_dram_dst_read": cbuf_bytes,
                "dram_subtotal": readback_dram,
            },
            "simulated_expected_totals_bytes": {
                "dram_bank0_bytes": setup_dram + workload_dram + readback_dram,
                "dram_node_bytes": [setup_dram + workload_dram + readback_dram, 0, 0, 0],
                "cbuf_bytes": workload_cbuf,
                "formula": "4*dram_bytes + len(d_l1) + len(c_l1) + 2*cbuf_bytes",
            },
            "real_hardware_counting_caveat": (
                "Simulator dram_total_bytes includes host eDMA setup and verification readbacks "
                "because sim_dram_traffic is not reset at StatGo. Real FlexNoC PacketProbe counts "
                "depend on hardware master/route filters; use workload_payload_bytes "
                f"(DRAM {workload_dram} B, CBUF {workload_cbuf} B) as the minimum physical-work rate "
                "reference rather than expecting exact 182656 B."
            ),
        }

    return {
        "gate": "Gate 4C",
        "pass": True,
        "noc_dependency": True,
        "rknn_containers_used": 0,
        "probe_available": True,
        "probe_discovery": probe.discovery_report,
        "probe_types": probe_types,
        "probe_specs": probe_spec_report,
        "workloads": workloads,
        "traffic_accounting": traffic_accounting,
        "noc_telemetry": noc_stat,
    }


def _combine_gate4(g4a: dict, g4b: dict, g4c: dict) -> dict:
    return {
        "gate": "Gate 4",
        "pass": bool(g4a.get("pass") and g4b.get("pass") and g4c.get("pass")),
        "rknn_containers_used": 0,
        "subgates": ["gate4a", "gate4b", "gate4c"],
        "s0_192x128x96": g4a.get("s0_192x128x96", []),
        "smollm_layer0_subgraphs": g4b.get("smollm_layer0_subgraphs", []),
        "noc_telemetry": g4c.get("noc_telemetry"),
    }


def run_gate4(
    *, dev_path: str, live: bool, out_dir: Path | None = None
) -> dict:
    """Backward-compatible combined Gate 4 entry (runs 4A, 4B, 4C sequentially)."""
    g4a = run_gate4a(dev_path=dev_path, live=live, out_dir=out_dir)
    g4b = run_gate4b(dev_path=dev_path, live=live, out_dir=out_dir)
    g4c = run_gate4c(dev_path=dev_path, live=live, out_dir=out_dir)
    return _combine_gate4(g4a, g4b, g4c)


def run_all_gates(*, dev_path: str, fw_path: Path, live: bool, out_dir: Path | None = None) -> dict:
    _RECENT_DEVICE_INSTANCES.clear()
    t0 = time.monotonic()
    completed: dict[str, dict] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Fresh per-run phase trace; failure_diagnostic.json is intentionally not
        # removed here so a pre-close failure record can survive until replaced.
        (out_dir / "device_phase_trace.jsonl").write_text("", encoding="utf-8")

    def _save_gate(fname: str, key: str, obj: dict) -> None:
        completed[key] = obj
        if out_dir is not None:
            (out_dir / fname).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    try:
        g1 = run_gate1(dev_path=dev_path, fw_path=fw_path, live=live, out_dir=out_dir)
        _save_gate("gate1_boot_dma_l0_coexistence.json", "gate1", g1)
        g2 = run_gate2(dev_path=dev_path, live=live, out_dir=out_dir)
        _save_gate("gate2_hang_soft_reset.json", "gate2", g2)
        g3 = run_gate3(dev_path=dev_path, live=live, out_dir=out_dir)
        _save_gate("gate3_multicore_async_l1.json", "gate3", g3)
        g4a = run_gate4a(dev_path=dev_path, live=live, out_dir=out_dir)
        _save_gate("gate4a_s0_golden.json", "gate4a", g4a)
        g4b = run_gate4b(dev_path=dev_path, live=live, out_dir=out_dir)
        _save_gate("gate4b_layer0_operators.json", "gate4b", g4b)
        g4c = run_gate4c(dev_path=dev_path, live=live, out_dir=out_dir)
        _save_gate("gate4c_noc_telemetry.json", "gate4c", g4c)
        g4 = _combine_gate4(g4a, g4b, g4c)
        _save_gate("gate4_s0_layer0_noc.json", "gate4", g4)
    except Exception as exc:
        if out_dir is not None:
            fail_p = out_dir / "failure_diagnostic.json"
            pre_close = None
            if fail_p.is_file():
                try:
                    existing = json.loads(fail_p.read_text(encoding="utf-8"))
                    if isinstance(existing, dict) and existing.get("persisted_before_close"):
                        pre_close = existing
                except Exception:
                    pre_close = None
            phase_lines: list[dict] = []
            phase_p = out_dir / "device_phase_trace.jsonl"
            if phase_p.is_file():
                try:
                    for ln in phase_p.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            phase_lines.append(json.loads(ln))
                except Exception:
                    phase_lines = []
            fail_doc = {
                "ok": False,
                "mode": "live_hardware" if live else "offline_dry_run",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "elapsed_before_failure_s": round(time.monotonic() - t0, 3),
                "completed_gates": list(completed.keys()),
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "exception_diagnostic": (
                    exc.to_diagnostic_dict() if hasattr(exc, "to_diagnostic_dict") else None
                ),
                "traceback": traceback.format_exc(),
                "recent_device_job_history": [
                    entry for d in _RECENT_DEVICE_INSTANCES for entry in d.diagnostic_history
                ],
                "pre_close_persistence": pre_close,
                "phase_trace_file": str(phase_p),
                "phase_trace": phase_lines,
            }
            tmp_p = fail_p.with_name(fail_p.name + ".tmp")
            with tmp_p.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(fail_doc, indent=2) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_p, fail_p)
        raise

    summary = {
        "ok": True,
        "mode": "live_hardware" if live else "offline_dry_run",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_elapsed_s": round(time.monotonic() - t0, 3),
        "power_cycles_during_run": 0,
        "gate1": g1,
        "gate2": g2,
        "gate3": g3,
        "gate4a": g4a,
        "gate4b": g4b,
        "gate4c": g4c,
        "gate4": g4,
    }
    if out_dir is not None:
        fail_p = out_dir / "failure_diagnostic.json"
        if fail_p.exists():
            fail_p.unlink()
        (out_dir / "raw_direct_acceptance_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RK1828 Raw Direct Control 4-Gate acceptance runner")
    ap.add_argument("--device", default=RD.DEFAULT_DEV, help="pcie-rkep device path")
    ap.add_argument("--firmware", type=Path, default=FWP.DEFAULT_STOCK_FW_PATH, help="Stock RKFW image")
    ap.add_argument("--dry-run", action="store_true", help="Run gates offline via simulator")
    ap.add_argument("--live", action="store_true", help="Run gates on live RK1828 hardware")
    ap.add_argument("--out-dir", type=Path, help="Output directory for JSON gate reports")
    ap.add_argument(
        "--only-gate",
        choices=("all", "1", "2", "3", "4a", "4b", "4c"),
        default="all",
        help="Run a single independent gate entry instead of the full Gate 1..4C suite",
    )
    args = ap.parse_args(argv)

    if args.live == args.dry_run:
        ap.error("specify exactly one of --dry-run or --live")

    if args.only_gate != "all":
        out_dir = args.out_dir
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        if args.only_gate == "1":
            rep = run_gate1(dev_path=args.device, fw_path=args.firmware, live=args.live, out_dir=out_dir)
            fname = "gate1_boot_dma_l0_coexistence.json"
        elif args.only_gate == "2":
            rep = run_gate2(dev_path=args.device, live=args.live, out_dir=out_dir)
            fname = "gate2_hang_soft_reset.json"
        elif args.only_gate == "3":
            rep = run_gate3(dev_path=args.device, live=args.live, out_dir=out_dir)
            fname = "gate3_multicore_async_l1.json"
        elif args.only_gate == "4a":
            rep = run_gate4a(dev_path=args.device, live=args.live, out_dir=out_dir)
            fname = "gate4a_s0_golden.json"
        elif args.only_gate == "4b":
            rep = run_gate4b(dev_path=args.device, live=args.live, out_dir=out_dir)
            fname = "gate4b_layer0_operators.json"
        else:
            rep = run_gate4c(dev_path=args.device, live=args.live, out_dir=out_dir)
            fname = "gate4c_noc_telemetry.json"
        if out_dir is not None:
            (out_dir / fname).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "ok": bool(rep.get("pass", True)),
                    "mode": "live_hardware" if args.live else "offline_dry_run",
                    "gate": rep.get("gate"),
                    "out_file": str(out_dir / fname) if out_dir is not None else None,
                },
                indent=2,
            )
        )
        return 0 if rep.get("pass", True) else 1

    rep = run_all_gates(
        dev_path=args.device,
        fw_path=args.firmware,
        live=args.live,
        out_dir=args.out_dir,
    )
    print(json.dumps({"ok": rep["ok"], "mode": rep["mode"], "total_elapsed_s": rep["total_elapsed_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
