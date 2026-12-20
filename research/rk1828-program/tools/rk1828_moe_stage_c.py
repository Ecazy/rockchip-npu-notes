#!/usr/bin/env python3
"""Stage C of the RK1828 MoE EP plan: four real experts on four cores.

Offline `prepare` builds a self-contained Stage-C archive:
  * pinned real checkpoint expert slices 0, 64, 128, 192 (plus expert 1 for
    the one-core weight swap), FP16/packed weights and independent FP32 refs;
  * four distinct inputs, one per core.

Live `run` executes one placement scenario under the device lock (via the host
wrapper in the archive scripts/): single-core baseline, four-core serial, dual
core async, four-core async, or a one-core weight swap.  It verifies outputs
against the independent references and records raw timing samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

A_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-A"
B_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-B"
C_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-c"
DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
M = 8

URL_BASE = f"https://hf-mirror.com/{MR.MODEL_ID}/resolve/{MR.MODEL_REVISION}/"
SHARD_GATE = "model-00011-of-00033.safetensors"
SHARD_DOWN = "model-00012-of-00033.safetensors"
SHARD_GATE_DATA_START = 2544
SHARD_DOWN_DATA_START = 704
TENSOR_GATE_OFF = 16384
TENSOR_DOWN_OFF = 0
EXPERT_GATE_BYTES = 4194304
EXPERT_DOWN_BYTES = 2097152

STAGE_C_CORES = [0, 1, 2, 3]
DEFAULT_ASSIGNMENTS = {
    0: {"expert": 0, "input": "sample_T8", "slice_start": 0, "source": "A/inputs/sample_T8.npy"},
    1: {"expert": 64, "input": "validation_T16_rows0_8", "slice_start": 0,
        "source": "A/inputs/validation_T16.npy"},
    2: {"expert": 128, "input": "validation_T16_rows8_16", "slice_start": 8,
        "source": "A/inputs/validation_T16.npy"},
    3: {"expert": 192, "input": "calibration_T32_rows0_8", "slice_start": 0,
        "source": "A/inputs/calibration_T32.npy"},
}


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _http_range(url: str, start: int, end: int) -> tuple[bytes, dict]:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8.5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        status = int(getattr(resp, "status", 0))
        headers = {k.lower(): v for k, v in resp.headers.items()}
        data = resp.read()
    if len(data) != (end - start + 1):
        raise RuntimeError(f"short Range response {len(data)} != {end - start + 1} for {url}")
    if status not in (200, 206):
        raise RuntimeError(f"unexpected HTTP status {status} for {url}")
    return data, headers


def _copy_or_fetch_expert(expert: int, root: Path, a_root: Path, b_root: Path) -> dict:
    exp_dir = root / "experts" / f"expert{expert}"
    raw_dir = exp_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    gate_path = raw_dir / f"layer0_expert{expert}_gate_up_proj.bf16.bin"
    down_path = raw_dir / f"layer0_expert{expert}_down_proj.bf16.bin"
    meta = {
        "expert": int(expert),
        "model": MR.MODEL_ID,
        "revision": MR.MODEL_REVISION,
        "layer": 0,
        "raw": {},
    }
    # Experts 0 and 1 already have pinned raw slices in the frozen A/B archives.
    local_gate = None
    local_down = None
    if expert == 0:
        local_gate = a_root / "raw/layer0_expert0_gate_up_proj.bf16.bin"
        local_down = a_root / "raw/layer0_expert0_down_proj.bf16.bin"
        meta["raw"]["source"] = "copied from frozen Stage-A expert0 raw slices"
    elif expert == 1:
        d = b_root / "swap_weight/expert1/raw"
        local_gate = d / "layer0_expert1_gate_up_proj.bf16.bin"
        local_down = d / "layer0_expert1_down_proj.bf16.bin"
        meta["raw"]["source"] = "copied from frozen Stage-B expert1 swap raw slices"
    if local_gate is not None and local_gate.exists() and local_down.exists():
        if not gate_path.exists():
            shutil.copyfile(local_gate, gate_path)
        if not down_path.exists():
            shutil.copyfile(local_down, down_path)
    else:
        gate_off = TENSOR_GATE_OFF + int(expert) * EXPERT_GATE_BYTES
        gate_start = SHARD_GATE_DATA_START + gate_off
        gate_end = gate_start + EXPERT_GATE_BYTES - 1
        down_off = TENSOR_DOWN_OFF + int(expert) * EXPERT_DOWN_BYTES
        down_start = SHARD_DOWN_DATA_START + down_off
        down_end = down_start + EXPERT_DOWN_BYTES - 1
        if not gate_path.exists():
            url = URL_BASE + SHARD_GATE
            data, hdrs = _http_range(url, gate_start, gate_end)
            gate_path.write_bytes(data)
            (raw_dir / f"expert{expert}_gate_up_http_headers.json").write_text(
                json.dumps({"url": url, "range": f"bytes={gate_start}-{gate_end}",
                            "headers": hdrs}, indent=2) + "\n", encoding="utf-8")
        if not down_path.exists():
            url = URL_BASE + SHARD_DOWN
            data, hdrs = _http_range(url, down_start, down_end)
            down_path.write_bytes(data)
            (raw_dir / f"expert{expert}_down_http_headers.json").write_text(
                json.dumps({"url": url, "range": f"bytes={down_start}-{down_end}",
                            "headers": hdrs}, indent=2) + "\n", encoding="utf-8")
        meta["raw"]["source"] = "HTTP Range from hf-mirror pinned revision"
        meta["raw"]["gate_range"] = [gate_start, gate_end]
        meta["raw"]["down_range"] = [down_start, down_end]
    meta["raw"]["gate_up"] = {
        "path": str(gate_path.relative_to(root)), "bytes": gate_path.stat().st_size,
        "sha256": _sha_file(gate_path), "shape": [1024, 2048], "dtype": "BF16",
    }
    meta["raw"]["down"] = {
        "path": str(down_path.relative_to(root)), "bytes": down_path.stat().st_size,
        "sha256": _sha_file(down_path), "shape": [2048, 512], "dtype": "BF16",
    }
    return meta


def _prepare_expert_weights(expert: int, root: Path, meta: dict) -> None:
    exp_dir = root / "experts" / f"expert{expert}"
    raw_gu = np.fromfile(exp_dir / f"raw/layer0_expert{expert}_gate_up_proj.bf16.bin", dtype="<u2").reshape(1024, 2048)
    raw_dn = np.fromfile(exp_dir / f"raw/layer0_expert{expert}_down_proj.bf16.bin", dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(raw_gu, raw_dn)
    weights = {}
    for name, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)), ("Wd", wd, (512, 2048))):
        assert arr.shape == shape and arr.dtype == np.float16 and np.isfinite(arr.astype(np.float32)).all()
        fp16_path = exp_dir / "weights" / f"{name}.fp16.bin"
        fp16_path.parent.mkdir(parents=True, exist_ok=True)
        fp16_path.write_bytes(np.ascontiguousarray(arr, dtype="<f2").tobytes())
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        packed_path = exp_dir / "weights/packed" / f"{name}.packed.bin"
        packed_path.parent.mkdir(parents=True, exist_ok=True)
        packed_path.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        assert np.array_equal(back.view("<u2"), arr.view("<u2"))
        weights[name] = {
            "shape": list(shape),
            "fp16_path": str(fp16_path.relative_to(root)),
            "fp16_sha256": _sha_file(fp16_path),
            "packed_path": str(packed_path.relative_to(root)),
            "packed_sha256": _sha_file(packed_path),
            "packed_bytes": packed.nbytes,
            "pack_unpack_bitwise_identical": True,
        }
    meta["weights"] = weights
    meta["conversion"] = {
        "method": "BF16 bits -> FP32 -> nearest-even FP16; row-vector Wg/Wu/Wd split",
        "finite": True,
    }


def _load_prepared_weights(root: Path, expert: int) -> dict[str, np.ndarray]:
    exp_dir = root / "experts" / f"expert{expert}"
    out = {}
    for name, shape in (("Wg", (2048, 512)), ("Wu", (2048, 512)), ("Wd", (512, 2048))):
        arr = np.fromfile(exp_dir / "weights" / f"{name}.fp16.bin", dtype="<f2").reshape(shape)
        out[name] = arr
    return out


def prepare(root: Path, a_root: Path, b_root: Path) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "rk1828-moe-stage-c-prepare-v1",
        "model": MR.MODEL_ID,
        "revision": MR.MODEL_REVISION,
        "layer": 0,
        "cores": {},
        "experts": {},
    }
    experts = sorted({a["expert"] for a in DEFAULT_ASSIGNMENTS.values()} | {1})
    for e in experts:
        em = _copy_or_fetch_expert(e, root, a_root, b_root)
        _prepare_expert_weights(e, root, em)
        meta["experts"][str(e)] = em

    inputs_dir = root / "inputs"
    refs_dir = root / "references"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)
    # Per-core inputs (distinct arrays, 8 rows each) and references.
    for core, spec in sorted(DEFAULT_ASSIGNMENTS.items()):
        e = int(spec["expert"])
        if spec["input"] == "sample_T8":
            x = np.load(a_root / "inputs/sample_T8.npy")
        elif spec["input"].startswith("validation_T16"):
            x = np.load(a_root / "inputs/validation_T16.npy")[int(spec["slice_start"]): int(spec["slice_start"]) + M]
        elif spec["input"].startswith("calibration_T32"):
            x = np.load(a_root / "inputs/calibration_T32.npy")[int(spec["slice_start"]): int(spec["slice_start"]) + M]
        else:
            raise ValueError(spec["input"])
        x = np.ascontiguousarray(x.astype(np.float16))
        assert x.shape == (M, 2048)
        inp_path = inputs_dir / f"core{core}.npy"
        np.save(inp_path, x)
        w = _load_prepared_weights(root, e)
        out = MR.routed_expert_forward(
            x.astype(np.float32),
            w["Wg"].astype(np.float32), w["Wu"].astype(np.float32), w["Wd"].astype(np.float32),
        )
        ref_files = {}
        for st in ("G", "U", "Z", "F"):
            p = refs_dir / f"core{core}_expert{e}_{st}.npy"
            np.save(p, np.ascontiguousarray(out[st], dtype=np.float32))
            ref_files[st] = {"path": str(p.relative_to(root)), "sha256": _sha_file(p),
                             "shape": list(out[st].shape), "max_abs": float(np.max(np.abs(out[st])))}
        meta["cores"][str(core)] = {
            "core": core,
            "expert": e,
            "input_name": spec["input"],
            "input_source": spec["source"],
            "input_slice_start": int(spec["slice_start"]),
            "input_path": str(inp_path.relative_to(root)),
            "input_sha256": _sha_file(inp_path),
            "valid_rows": M,
            "padding_rows": 0,
            "reference_fp16_converted_weights": ref_files,
        }
    # Reference for the one-core swap: core 1 -> expert 1 with core1 input.
    x1_path = inputs_dir / "core1.npy"
    x1 = np.load(x1_path)
    w1 = _load_prepared_weights(root, 1)
    out1 = MR.routed_expert_forward(
        x1.astype(np.float32),
        w1["Wg"].astype(np.float32), w1["Wu"].astype(np.float32), w1["Wd"].astype(np.float32),
    )
    swap_refs = {}
    for st in ("G", "U", "Z", "F"):
        p = refs_dir / f"swap_core1_expert1_{st}.npy"
        np.save(p, np.ascontiguousarray(out1[st], dtype=np.float32))
        swap_refs[st] = {"path": str(p.relative_to(root)), "sha256": _sha_file(p),
                         "shape": list(out1[st].shape), "max_abs": float(np.max(np.abs(out1[st])))}
    meta["swap_core1_expert1"] = {"core": 1, "expert": 1, "reference_fp16_converted_weights": swap_refs}
    _write_json(root / "prepare_manifest.json", meta)
    return meta


def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True)
    rep = dict(rep)
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _load_ref(root: Path, core: int, expert: int, swap_expert: int | None) -> dict[str, np.ndarray]:
    out = {}
    for st in ("G", "U", "Z", "F"):
        if swap_expert is not None and core == 1:
            p = root / "references" / f"swap_core1_expert{swap_expert}_{st}.npy"
        else:
            p = root / "references" / f"core{core}_expert{expert}_{st}.npy"
        out[st] = np.load(p)
    return out


def _compare(actual: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> dict:
    return MR.compare_tensors(actual.astype(np.float32), ref.astype(np.float32), atol, rtol)


def _weight_dir(root: Path, expert: int, swap_expert: int | None, core: int) -> Path:
    if swap_expert is not None and core == 1:
        return root / "experts" / f"expert{swap_expert}" / "weights"
    return root / "experts" / f"expert{expert}" / "weights"


def run_scenario(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev_path = args.device
    purpose = args.purpose
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    if not Path(dev_path).exists():
        print(json.dumps({"ok": False, "failure": "device_missing"}))
        return 5
    mode = args.mode
    if mode == "single":
        cores = [int(args.cores)]
    elif mode == "serial":
        cores = [int(x) for x in args.cores.split(",")] if args.cores else [0, 1, 2, 3]
    elif mode == "dual":
        cores = [int(x) for x in args.cores.split(",")] if args.cores else [0, 1]
    elif mode == "quad":
        cores = [0, 1, 2, 3]
    else:
        raise ValueError(mode)
    if len(cores) not in (1, 2, 4) or len(set(cores)) != len(cores):
        raise ValueError(f"bad cores {cores}")
    swap_core = 1 if args.swap_core == 1 else None
    swap_expert = int(args.swap_expert) if args.swap_expert is not None else None
    if swap_expert is not None and swap_core is None:
        raise ValueError("--swap-expert requires --swap-core 1")

    result: dict = {
        "schema": "rk1828-moe-stage-c-run-v1",
        "mode": mode,
        "cores": cores,
        "swap": {"core": swap_core, "expert": swap_expert} if swap_expert is not None else None,
        "warmup": int(args.warmup),
        "samples": int(args.samples),
        "out_dir": str(out),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False,
    }
    raw = None
    allocations: dict[int, dict[str, object]] = {}
    safe_to_free = True
    health_before = None
    health_after = None
    try:
        health_before = _health(dev_path, out, "before")
        result["health_before"] = health_before
        if not health_before.get("exact_match") or health_before.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"
            return 4
        manifest = json.loads((root / "prepare_manifest.json").read_text(encoding="utf-8"))
        raw = RD.RawNpuDevice(dev_path=dev_path, diagnostic_dir=out, phase_prefix=f"stage_c_{mode}_{args.tag or 'run'}")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW service magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["used_bytes_bank_before"] = used0
        # Allocate identical per-core full-plan buffers on each selected bank.
        t_alloc0 = time.monotonic()
        for c in cores:
            sizes = ME.required_buffer_sizes("full")
            base: dict[str, int] = {}
            bufs: dict[str, RD.RawBuffer] = {}
            intervals = []
            for name, size in sizes.items():
                alloc_size = ((int(size) + 255) // 256) * 256
                buf = raw.alloc_dram(alloc_size, bank_id=c, align=256, zero=(name in ("S", "Z", "F")), track=False)
                if buf.bank_id != c:
                    raise RuntimeError(f"core {c} allocation {name} landed in bank {buf.bank_id}")
                if buf.local_addr < 0 or buf.local_addr + alloc_size > ME.CORE0_LOCAL_LIMIT:
                    raise RuntimeError(f"core {c} {name} outside local window")
                for other, lo, hi in intervals:
                    if not (buf.local_addr + alloc_size <= lo or hi <= buf.local_addr):
                        raise RuntimeError(f"core {c} {name} overlaps {other}")
                intervals.append((name, buf.local_addr, buf.local_addr + alloc_size))
                base[name] = int(buf.local_addr)
                bufs[name] = buf
            # Load prepared weights and the distinct per-core input.
            expert = int(DEFAULT_ASSIGNMENTS[c]["expert"])
            wdir = _weight_dir(root, expert, swap_expert, c)
            for name in ("Wg", "Wu", "Wd"):
                blob = (wdir / "packed" / f"{name}.packed.bin").read_bytes()
                if len(blob) != 2097152:
                    raise RuntimeError(f"bad packed weight size {name} {len(blob)}")
                raw.dma_write(bufs[name].ep_paddr, blob)
            inp = np.load(root / "inputs" / f"core{c}.npy").astype("<f2").tobytes(order="C")
            raw.dma_write(bufs["x_row"].ep_paddr, inp)
            events, outputs = ME.plan_buffers_and_events("full", base, M=M)
            img = ME.compile_plan(events)
            desc_size = ((len(img) + 255) // 256) * 256
            desc_hdr = RD.parse_l1_descriptor_header(img[:0x60])
            if desc_hdr.get("op_count") != 1094:
                raise RuntimeError(f"unexpected full op_count {desc_hdr.get('op_count')}")
            # Verify no control transfer at vulnerable 512B-line-end offset.
            import struct
            code_len = struct.unpack_from("<4I", img, 0x60)[1]
            for off in range(0x100, 0x100 + code_len, 4):
                word = struct.unpack_from("<I", img, off)[0]
                if (word & 0x7F) in (0x63, 0x67, 0x6F) and off % 512 in (0xFC, 0x1FC):
                    raise RuntimeError(f"core {c} vulnerable branch offset {hex(off)}")
            desc_buf = raw.alloc_dram(desc_size, bank_id=c, align=256, zero=True, track=False)
            if desc_buf.local_addr < 0 or desc_buf.local_addr + desc_size > ME.CORE0_LOCAL_LIMIT:
                raise RuntimeError(f"core {c} descriptor outside local window")
            for name, lo, hi in intervals:
                if not (desc_buf.local_addr + desc_size <= lo or hi <= desc_buf.local_addr):
                    raise RuntimeError(f"core {c} descriptor overlaps {name}")
            base["descriptor"] = int(desc_buf.local_addr)
            raw.dma_write(desc_buf.ep_paddr, img)
            raw.backend.dcache_maint(desc_buf.ep_paddr, len(img), 2)
            allocations[c] = {
                "base": base, "bufs": bufs, "desc_buf": desc_buf,
                "descriptor": img, "outputs": outputs,
                "expert": expert,
                "weight_dir": str(wdir.relative_to(root)),
                "input_sha256": _sha_file(root / "inputs" / f"core{c}.npy"),
                "descriptor_sha256": _sha_bytes(img),
            }
        result["load_wall_ms"] = round((time.monotonic() - t_alloc0) * 1000.0, 3)
        result["placement"] = {
            str(c): {
                "expert": allocations[c]["expert"],
                "weight_dir": allocations[c]["weight_dir"],
                "input_sha256": allocations[c]["input_sha256"],
                "descriptor_sha256": allocations[c]["descriptor_sha256"],
                "descriptor_local_addr": hex(allocations[c]["base"]["descriptor"]),
                "buffer_local_addresses": {k: hex(v) for k, v in allocations[c]["base"].items()},
            } for c in cores
        }
        # Load references and prepare output arrays.
        expected_refs = {}
        for c in cores:
            e = int(DEFAULT_ASSIGNMENTS[c]["expert"])
            expected_refs[c] = _load_ref(root, c, e, swap_expert)
        budget = json.loads((A_ROOT_DEFAULT / "budget/frozen_budget.json").read_text(encoding="utf-8"))["stages"]
        atol_F, rtol_F = budget["F"]["atol"], budget["F"]["rtol"]
        atol_Z, rtol_Z = budget["Z"]["atol"], budget["Z"]["rtol"]
        atol_G, rtol_G = budget["G"]["atol"], budget["G"]["rtol"]

        def verify_outputs(c: int, sample_idx: int) -> dict:
            item = allocations[c]
            bufs = item["bufs"]
            outs = {}
            for label, (rows, cols) in item["outputs"].items():
                raw_bytes = raw.dma_read(bufs[label].ep_paddr, rows * cols * 2)
                arr = ME.unpack_compact16(raw_bytes, rows, cols)
                # activation S uses Z-stage tolerance; G/U unavailable in full plan; F/Z budgets.
                if label == "S":
                    act_ref = MR.silu_fp32(expected_refs[c]["G"].astype(np.float32))
                    rep = _compare(arr, act_ref, atol_Z, rtol_Z)
                else:
                    rep = _compare(arr, expected_refs[c][label], atol_F if label == "F" else atol_Z,
                                   rtol_F if label == "F" else rtol_Z)
                outs[label] = {
                    "ok": bool(rep["ok"]),
                    "max_abs_error": rep.get("max_abs_error"),
                    "max_tolerance_ratio": rep.get("max_tolerance_ratio"),
                    "exceeds_count": rep.get("exceeds_count"),
                    "finite": rep.get("finite"),
                }
                if sample_idx == 0 and args.save_arrays:
                    np.save(out / f"core{c}_sample0_{label}.npy", arr)
            return outs

        def read_header(c: int) -> dict:
            return RD.parse_l1_descriptor_header(raw.inline_read(allocations[c]["desc_buf"], 0x60))

        jobs_log: list[dict] = []
        core_last_arrays: dict[int, dict[str, np.ndarray]] = {}

        def submit_and_wait(active_cores: list[int], sample_index: int, pass_index: int, phase: str) -> dict:
            nonlocal safe_to_free
            t_sub0 = time.monotonic()
            safe_to_free = False
            jr_sub = raw.raw_submit_descriptors_multi(
                [(c, allocations[c]["desc_buf"]) for c in active_cores],
                sync=False, timeout_ms=args.timeout_ms,
            )
            RD.validate_job_result(jr_sub, expected_cores=active_cores, allow_running=True)
            t_wait0 = time.monotonic()
            jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=args.timeout_ms)
            t_wait1 = time.monotonic()
            RD.validate_job_result(jr_done, expected_cores=active_cores, expected_status=0)
            safe_to_free = True
            rec = {
                "phase": phase,
                "pass": pass_index,
                "sample": sample_index,
                "cores": active_cores,
                "job_id": jr_sub.job_id,
                "card_elapsed_us": jr_done.card_elapsed_us,
                "submit_rdtime": jr_done.submit_rdtime,
                "done_rdtime": jr_done.done_rdtime,
                "host_submit_ms": round((t_wait0 - t_sub0) * 1000.0, 4),
                "host_wait_ms": round((t_wait1 - t_wait0) * 1000.0, 4),
                "host_total_ms": round((t_wait1 - t_sub0) * 1000.0, 4),
                "headers": {},
                "outputs": {},
            }
            for c in active_cores:
                hdr = read_header(c)
                rec["headers"][str(c)] = hdr
                if not ME._descriptor_completion_ok(hdr):
                    raise RuntimeError(f"core {c} descriptor incomplete: {hdr}")
                if args.verify_each or sample_index == int(args.warmup) + int(args.samples) - 1:
                    rec["outputs"][str(c)] = verify_outputs(c, sample_index)
                    if not all(v["ok"] for v in rec["outputs"][str(c)].values()):
                        raise RuntimeError(f"core {c} output verification failed: {rec['outputs'][str(c)]}")
            # Save final arrays for cross-scenario comparisons.
            if sample_index in (args.warmup, args.warmup + args.samples - 1):
                for c in active_cores:
                    bufs = allocations[c]["bufs"]
                    arrs = {}
                    for label, (rows, cols) in allocations[c]["outputs"].items():
                        arr = ME.unpack_compact16(raw.dma_read(bufs[label].ep_paddr, rows * cols * 2), rows, cols)
                        arrs[label] = arr.copy()
                        if sample_index == args.warmup + args.samples - 1:
                            np.save(out / f"core{c}_final_{label}.npy", arr)
                    core_last_arrays[c] = arrs
            rec["err_event_hex"] = raw.read_err_event().hex()
            if rec["err_event_hex"] != "00" * 32:
                raise RuntimeError(f"err_event after job non-zero: {rec['err_event_hex']}")
            return rec

        total = int(args.warmup) + int(args.samples)
        if mode in ("single", "dual", "quad"):
            for i in range(total):
                rec = submit_and_wait(cores, i, i, mode)
                jobs_log.append(rec)
        elif mode == "serial":
            for i in range(total):
                pass_recs = []
                for c in cores:
                    rec = submit_and_wait([c], i, i, f"serial_core{c}")
                    jobs_log.append(rec)
                    pass_recs.append(rec)
                jobs_log.append({
                    "phase": "serial_pass_summary",
                    "pass": i,
                    "sample": i,
                    "cores": cores,
                    "card_elapsed_sum_us": round(sum(r["card_elapsed_us"] for r in pass_recs), 3),
                    "host_total_sum_ms": round(sum(r["host_total_ms"] for r in pass_recs), 4),
                    "per_core_card_elapsed_us": {str(r["cores"][0]): r["card_elapsed_us"] for r in pass_recs},
                })
        # Free explicit allocations only after all jobs confirmed complete.
        for c in list(allocations):
            item = allocations[c]
            raw.free(item["desc_buf"].ep_paddr)
            for buf in reversed(list(item["bufs"].values())):
                raw.free(buf.ep_paddr)
        allocations.clear()
        # Final leak check after frees.
        ping_after_free = raw.ping()
        result["used_bytes_bank_after_free"] = {c: int(ping_after_free["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {
            str(c): result["used_bytes_bank_after_free"][c] - used0[c] for c in range(4)
        }
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        if not result["leak_ok"]:
            raise RuntimeError(f"DRAM leak: {result['leak_bytes_banks']}")
        result["jobs"] = jobs_log
        # Summaries for measured (non-warmup) samples.
        measured = [r for r in jobs_log if r.get("phase") != "serial_pass_summary" and r.get("sample", -1) >= args.warmup]
        summaries = {}
        if mode in ("single", "dual", "quad"):
            vals = [r["card_elapsed_us"] for r in measured]
            host_vals = [r["host_total_ms"] for r in measured]
            arr = np.asarray(vals, dtype=np.float64)
            summaries["card_elapsed_us"] = {
                "n": len(vals), "min": float(arr.min()), "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "mean": float(arr.mean()),
            }
            harr = np.asarray(host_vals, dtype=np.float64)
            summaries["host_total_ms"] = {
                "n": len(vals), "min": float(harr.min()), "p50": float(np.percentile(harr, 50)),
                "p95": float(np.percentile(harr, 95)), "max": float(harr.max()), "mean": float(harr.mean()),
            }
            summaries["cores"] = cores
        elif mode == "serial":
            pass_sums = [r["card_elapsed_sum_us"] for r in jobs_log
                         if r.get("phase") == "serial_pass_summary" and r["sample"] >= args.warmup]
            host_sums = [r["host_total_sum_ms"] for r in jobs_log
                         if r.get("phase") == "serial_pass_summary" and r["sample"] >= args.warmup]
            arr = np.asarray(pass_sums, dtype=np.float64)
            summaries["serial_pass_card_sum_us"] = {
                "n": len(pass_sums), "min": float(arr.min()), "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "mean": float(arr.mean()),
            }
            harr = np.asarray(host_sums, dtype=np.float64)
            summaries["serial_pass_host_sum_ms"] = {
                "n": len(host_sums), "min": float(harr.min()), "p50": float(np.percentile(harr, 50)),
                "p95": float(np.percentile(harr, 95)), "max": float(harr.max()), "mean": float(harr.mean()),
            }
        result["summary"] = summaries
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
        # Do not free/reuse resources if a submitted job was not confirmed complete.
        if raw is not None and allocations and safe_to_free:
            try:
                for c in list(allocations):
                    item = allocations[c]
                    try:
                        raw.free(item["desc_buf"].ep_paddr)
                    except Exception:
                        pass
                    for buf in reversed(list(item["bufs"].values())):
                        try:
                            raw.free(buf.ep_paddr)
                        except Exception:
                            pass
                allocations.clear()
            except Exception:
                pass
    finally:
        if raw is not None:
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = f"{type(exc).__name__}: {exc}"
        try:
            health_after = _health(dev_path, out, "after")
            result["health_after"] = health_after
            if not health_after.get("exact_match") or health_after.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = f"{type(exc).__name__}: {exc}"
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            hb = result["health_before"]; ha = result["health_after"]
            pre = hb.get("wall_monotonic_ms") or hb.get("elapsed_ms") or 0.0
            post = ha.get("wall_monotonic_ms") or ha.get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": (post / pre) if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "mode": mode, "cores": cores,
                      "ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "summary": result.get("summary")}, indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else (4 if result.get("failure_class") in ("health_before", "health_after", "health_degradation") else 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=C_ROOT_DEFAULT)
    pp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    pp.add_argument("--b-root", type=Path, default=B_ROOT_DEFAULT)
    rp = sub.add_parser("run")
    rp.add_argument("--root", type=Path, default=C_ROOT_DEFAULT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--mode", required=True, choices=["single", "serial", "dual", "quad"])
    rp.add_argument("--cores", default="")
    rp.add_argument("--swap-core", type=int, default=None)
    rp.add_argument("--swap-expert", type=int, default=None)
    rp.add_argument("--warmup", type=int, default=5)
    rp.add_argument("--samples", type=int, default=20)
    rp.add_argument("--timeout-ms", type=int, default=2000)
    rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--purpose", required=True)
    rp.add_argument("--tag", default="")
    rp.add_argument("--save-arrays", action="store_true")
    rp.add_argument("--verify-each", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        rep = prepare(args.root, args.a_root, args.b_root)
        print(json.dumps({"ok": True, "experts": list(rep["experts"]),
                          "cores": {k: {"expert": v["expert"], "input": v["input_name"]}
                                    for k, v in rep["cores"].items()}}, indent=2))
        return 0
    return run_scenario(args)


if __name__ == "__main__":
    raise SystemExit(main())
