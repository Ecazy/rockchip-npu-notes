#!/usr/bin/env python3
"""MoE baseline Batch 1: full-residency stability with per-submission completion
evidence and per-request online CPU Router driving four-core execution."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_chain as CH  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
A_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-A"
E_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-e"
R_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-router"
B_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-baseline1"
M = 8
HIDDEN = 2048
TOP_K = 8
ALL_EXPERTS = list(range(256))
FULL_RESIDENT_BY_CORE = {c: list(range(64 * c, 64 * (c + 1))) for c in range(4)}
LOCAL_WINDOW_LIMIT = 0x40000000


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


def _append_jsonl(fh, obj) -> None:
    fh.write(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    fh.flush()


def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def verify_all_weights_hashes(root: Path, prep_manifest: dict) -> dict:
    """Verify 256 raw BF16 files (512 files) and 768 packed files against Stage-E manifest."""
    bad = []
    raw_checked = packed_checked = 0
    layer = int(prep_manifest.get("layer", 0))
    for e in ALL_EXPERTS:
        em = prep_manifest["experts"][str(e)]
        raw_dir = root / "experts" / f"expert{e}/raw"
        packed_dir = root / "experts" / f"expert{e}/weights/packed"
        gu = raw_dir / f"layer{layer}_expert{e}_gate_up_proj.bf16.bin"
        dn = raw_dir / f"layer{layer}_expert{e}_down_proj.bf16.bin"
        for path, key, want_sha, want_bytes in (
            (gu, "raw_gate_up", em["raw_gate_up_sha256"], em["gate_up_bytes"]),
            (dn, "raw_down", em["raw_down_sha256"], em["down_bytes"]),
        ):
            raw_checked += 1
            if not path.exists() or path.stat().st_size != int(want_bytes) or _sha_file(path) != want_sha:
                bad.append({"expert": e, "kind": key, "path": str(path)})
        for wn in ("Wg", "Wu", "Wd"):
            p = packed_dir / f"{wn}.packed.bin"
            packed_checked += 1
            want = em["weights"][wn]
            if not p.exists() or p.stat().st_size != 2097152 or _sha_file(p) != want["sha256"]:
                bad.append({"expert": e, "kind": f"packed_{wn}", "path": str(p)})
    return {
        "ok": not bad,
        "raw_files_checked": raw_checked,
        "packed_files_checked": packed_checked,
        "expert_count": len(ALL_EXPERTS),
        "mismatches": bad[:32],
        "mismatch_count": len(bad),
    }


# ---------------------------------------------------------------------------
# Offline prepare: routes, references, online request list, frozen budget
# ---------------------------------------------------------------------------
def _copy_route(e_root: Path, src_name: str, root: Path, dst_name: str, description: str) -> dict:
    src = e_root / "routes" / src_name
    dst = root / "routes" / dst_name
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "reference").mkdir(parents=True, exist_ok=True)
    for fn in ("X.npy", "ids.npy", "alpha.npy"):
        shutil.copyfile(src / fn, dst / fn)
    ref = src / "reference"
    files = {}
    for p in sorted(ref.iterdir()):
        if p.is_file() and p.name in ("slot_F.npy", "fused_fp32.npy", "fused_fp64.npy"):
            shutil.copyfile(p, dst / "reference" / p.name)
    for p in sorted(dst.rglob("*")):
        if p.is_file():
            files[str(p.relative_to(dst))] = {"bytes": p.stat().st_size, "sha256": _sha_file(p)}
    meta = {
        "name": dst_name, "description": description,
        "source_route": f"results/2026-12-19-moe-stage-e/routes/{src_name}",
        "T": int(np.load(dst / "X.npy").shape[0]),
        "files": files,
    }
    _write_json(dst / "route_meta.json", meta)
    return meta


def _make_online_routes(root: Path, a_root: Path, router_root: Path, router_budget: dict) -> tuple[dict, list[dict], dict]:
    # Copy real router weight/metadata into this archive for self-contained provenance.
    rdir = root / "router"
    rdir.mkdir(parents=True, exist_ok=True)
    src_w = router_root / "router/layer0_router_gate_weight.bf16.bin"
    dst_w = rdir / "layer0_router_gate_weight.bf16.bin"
    if not dst_w.exists():
        shutil.copyfile(src_w, dst_w)
    meta = json.loads((router_root / "router/router_weight_metadata.json").read_text())
    meta["path"] = str(dst_w.relative_to(root))
    meta["copied_from"] = "results/2026-12-19-moe-router/router"
    _write_json(rdir / "router_weight_metadata.json", meta)
    bits = np.frombuffer(dst_w.read_bytes(), dtype="<u2").reshape(ROUTER_SHAPE(meta))
    W32 = (bits.astype(np.uint32) << 16).view(np.float32)
    sample_t1 = np.load(a_root / "inputs/sample_T1.npy")
    sample_t8 = np.load(a_root / "inputs/sample_T8.npy")
    validation_t16 = np.load(a_root / "inputs/validation_T16.npy")
    calibration_t32 = np.load(a_root / "inputs/calibration_T32.npy")
    rng = np.random.default_rng(2026121920)
    t8_alt = rng.standard_normal((8, HIDDEN)).astype(np.float16)
    t16_alt = rng.standard_normal((16, HIDDEN)).astype(np.float16)
    t32_alt = rng.standard_normal((32, HIDDEN)).astype(np.float16)
    rng2 = np.random.default_rng(2026121910)
    t128_base = rng2.standard_normal((128, HIDDEN)).astype(np.float16)
    rng3 = np.random.default_rng(2026121923)
    t128_alt = rng3.standard_normal((128, HIDDEN)).astype(np.float16)
    specs = OrderedDict([
        ("R_T1_sample", (sample_t1, "T=1 sample_T1 through online real layer-0 router")),
        ("R_T8_sample", (sample_t8, "T=8 sample_T8 through online real layer-0 router")),
        ("R_T16_validation", (validation_t16, "T=16 validation_T16 through online real layer-0 router")),
        ("R_T32_calibration", (calibration_t32, "T=32 calibration_T32 through online real layer-0 router (natural expert max load 10 -> crosses M=8 blocks)")),
        ("R_T128_seed2026121910", (t128_base, "T=128 deterministic seed 2026121910 through online real layer-0 router")),
        ("R_T8_alt", (t8_alt, "T=8 same-shape different input seed 2026121920")),
        ("R_T16_alt", (t16_alt, "T=16 same-shape different input seed 2026121921")),
        ("R_T32_alt", (t32_alt, "T=32 same-shape different input seed 2026121922")),
        ("R_T128_alt", (t128_alt, "T=128 same-shape different input seed 2026121923")),
    ])
    ref_routes = {}
    route_metas = {}
    compare = {}
    for name, (X, desc) in specs.items():
        X = np.ascontiguousarray(X, dtype=np.float16)
        ind = RT.independent_router_fp32(X, W32)
        torch_fp32 = RT.torch_router_reference(X, W32, bf16=False)
        torch_bf16 = RT.torch_router_reference(X, W32, bf16=True)
        cmp = RT.compare_router_routes(ind, torch_fp32, torch_bf16, router_budget, X, W32)
        if not cmp["fp32_upstream_reference"]["ids_exact"] or cmp["fp32_upstream_reference"]["ids_slot_mismatches"] != 0:
            raise RuntimeError(f"online route {name} FP32 router IDs mismatch torch reference")
        for key in ("logits", "probs", "top8_weights"):
            if not cmp["fp32_upstream_reference"][key]["ok"]:
                raise RuntimeError(f"online route {name} FP32 router budget failed: {key} {cmp['fp32_upstream_reference'][key]}")
        compare[name] = cmp
        rdir = root / "routes" / name
        rdir.mkdir(parents=True, exist_ok=True)
        np.save(rdir / "X.npy", X)
        np.save(rdir / "ids.npy", np.ascontiguousarray(ind["ids"], dtype=np.int32))
        np.save(rdir / "alpha.npy", np.ascontiguousarray(ind["alpha"], dtype=np.float32))
        np.save(rdir / "logits.npy", np.ascontiguousarray(ind["logits"], dtype=np.float32))
        np.save(rdir / "router_probs.npy", np.ascontiguousarray(ind["probs"], dtype=np.float32))
        # Frozen independent upstream FP32 torch reference used at device runtime alignment.
        np.save(rdir / "torch_logits.npy", np.ascontiguousarray(torch_fp32["logits"], dtype=np.float32))
        np.save(rdir / "torch_probs.npy", np.ascontiguousarray(torch_fp32["probs"], dtype=np.float32))
        np.save(rdir / "torch_ids.npy", np.ascontiguousarray(torch_fp32["ids"], dtype=np.int32))
        np.save(rdir / "torch_alpha.npy", np.ascontiguousarray(torch_fp32["alpha"], dtype=np.float32))
        counts = np.bincount(ind["ids"].reshape(-1), minlength=256)
        meta_route = {
            "name": name, "description": desc, "T": int(X.shape[0]),
            "X_sha256": _sha_bytes(X.tobytes()),
            "ids_sha256": _sha_bytes(np.ascontiguousarray(ind["ids"], dtype="<i4").tobytes()),
            "alpha_sha256": _sha_bytes(np.ascontiguousarray(ind["alpha"], dtype="<f4").tobytes()),
            "torch_logits_sha256": _sha_file(rdir / "torch_logits.npy"),
            "torch_ids_sha256": _sha_file(rdir / "torch_ids.npy"),
            "torch_alpha_sha256": _sha_file(rdir / "torch_alpha.npy"),
            "router_weight_sha256": meta["sha256"],
            "load": {
                "used_experts": int(np.count_nonzero(counts)),
                "min_count": int(counts.min()), "max_count": int(counts.max()),
                "mean_count": float(counts.mean()), "std_count": float(counts.std()),
                "max_expert_count_gt_M": int(counts.max()) > M,
                "top12": [{"expert": int(e), "count": int(counts[e])}
                          for e in np.argsort(-counts)[:12]],
            },
            "upstream_alignment": cmp["fp32_upstream_reference"],
            "bf16_dtype_check": {
                "set_mismatch_tokens": cmp["bf16_upstream_dtype_check"]["set_mismatch_tokens"],
                "order_only_mismatch_tokens": cmp["bf16_upstream_dtype_check"]["order_only_mismatch_tokens"],
                "set_exact_tokens": cmp["bf16_upstream_dtype_check"]["set_exact_tokens"],
                "tokens_total": cmp["bf16_upstream_dtype_check"]["tokens_total"],
            },
            "near_tie": {
                "min_margin_prob_rank8_rank9": cmp["independent_fp32_detail"]["min_margin_prob_rank8_rank9"],
                "lt_1e-5": cmp["independent_fp32_detail"]["near_tie_tokens_lt_1e-5"],
                "lt_1e-4": cmp["independent_fp32_detail"]["near_tie_tokens_lt_1e-4"],
            },
            "device_reference": True,
        }
        route_metas[name] = meta_route
        _write_json(rdir / "route_meta.json", meta_route)
        ref_routes[name] = {"X": X, "ids": ind["ids"], "alpha": ind["alpha"]}
    t_ref0 = time.time()
    MF._build_all_references(root, ref_routes)
    ref_ms = (time.time() - t_ref0) * 1000.0
    for name in ref_routes:
        rd = root / "routes" / name / "reference"
        route_metas[name]["reference_files"] = {
            p.name: _sha_file(p) for p in sorted(rd.iterdir()) if p.is_file()}
        _write_json(root / "routes" / name / "route_meta.json", route_metas[name])
    online_requests = [
        {"request_id": "online_01", "route": "R_T1_sample", "kind": "online_router"},
        {"request_id": "online_02", "route": "R_T8_sample", "kind": "online_router"},
        {"request_id": "online_03", "route": "R_T16_validation", "kind": "online_router"},
        {"request_id": "online_04", "route": "R_T32_calibration", "kind": "online_router"},
        {"request_id": "online_05", "route": "R_T128_seed2026121910", "kind": "online_router"},
        {"request_id": "online_06", "route": "R_T8_alt", "kind": "online_router"},
        {"request_id": "online_07", "route": "R_T16_alt", "kind": "online_router"},
        {"request_id": "online_08", "route": "R_T32_alt", "kind": "online_router"},
        {"request_id": "online_09", "route": "R_T128_alt", "kind": "online_router"},
        {"request_id": "online_10", "route": "R_T8_sample", "kind": "online_router"},
        {"request_id": "online_11", "route": "R_T32_calibration", "kind": "online_router"},
        {"request_id": "online_12", "route": "R_T8_sample", "kind": "online_router"},
    ]
    _write_json(root / "requests/online_requests.json", online_requests)
    _write_json(root / "requests/constructed_requests.json", [
        {"request_id": "constructed_boundary_T1", "route": "boundary_T1"},
        {"request_id": "constructed_skew_T4_all_core0", "route": "skew_T4_all_core0"},
        {"request_id": "constructed_skew_T32_hot_core0", "route": "skew_T32_hot_core0"},
    ])
    _write_json(root / "router_compare.json", compare)
    return route_metas, online_requests, ref_ms


def ROUTER_SHAPE(meta: dict) -> tuple[int, int]:
    s = meta["shape"]
    return int(s[0]), int(s[1])


def prepare(root: Path, a_root: Path, e_root: Path, router_root: Path) -> dict:
    root = root.resolve(); a_root = a_root.resolve(); e_root = e_root.resolve(); router_root = router_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    (root / "budget").mkdir(exist_ok=True)
    (root / "routes").mkdir(exist_ok=True)
    (root / "requests").mkdir(exist_ok=True)
    experts_link = root / "experts"
    if not experts_link.exists():
        experts_link.symlink_to(Path("../2026-12-19-moe-stage-e/experts"), target_is_directory=True)
    # Copy pinned Stage-E budget and router budget unchanged for provenance.
    shutil.copyfile(e_root / "budget/frozen_budget.json", root / "budget/stage_e_frozen_budget.json")
    shutil.copyfile(router_root / "budget/router_budget.json", root / "budget/router_budget.json")
    router_budget = json.loads((root / "budget/router_budget.json").read_text())
    stage_budget = json.loads((root / "budget/stage_e_frozen_budget.json").read_text())
    completion_budget = {
        "schema": "rk1828-moe-baseline1-frozen-budget-v1",
        "frozen_before_device_run": True,
        "expert_F": stage_budget["expert_F"],
        "fusion": stage_budget["fusion"],
        "router": router_budget,
        "completion": {
            "header_magic_hex": "0x4c314453",
            "require_status": 4,
            "require_completed_ops_equal_op_count": True,
            "require_core_id_seen_equal_submitted_core": True,
            "require_polls_done_equal_descriptor_poll_count": True,
            "require_fresh_zero_header_before_each_submission": True,
            "require_err_event_zero_per_round": True,
            "digest_source": "rk1828 L1DS descriptor header layout and Stage-B/C/D/E frozen completion envelope",
        },
        "stability": {
            "sessions": 3,
            "groups_per_session": 30,
            "group_sequence": ["A_T32_coverage", "B_T128_coverage", "C_hot8_balanced", "A_T32_coverage"],
            "require_exact_repeat_output_hash": True,
            "require_all_256_experts_each_coverage_request": True,
        },
    }
    _write_json(root / "budget/frozen_budget.json", completion_budget)
    prep_manifest = json.loads((e_root / "prepare_manifest.json").read_text())
    shutil.copyfile(e_root / "prepare_manifest.json", root / "stage_e_prepare_manifest.json")
    hash_check = verify_all_weights_hashes(root, prep_manifest)
    if not hash_check["ok"]:
        raise RuntimeError(f"weight hash check failed: {hash_check['mismatch_count']}")
    _write_json(root / "setup_checks.json", {
        "schema": "rk1828-moe-baseline1-setup-checks-v1",
        "raw_packed_hash_check": hash_check,
        "stage_e_prepare_manifest_sha256": _sha_file(e_root / "prepare_manifest.json"),
        "stage_e_budget_sha256": _sha_file(e_root / "budget/frozen_budget.json"),
        "router_budget_sha256": _sha_file(root / "budget/router_budget.json"),
    })
    routes = {}
    copy_specs = [
        ("E_T32_coverage", "A_T32_coverage", "A: T=32 full coverage, each expert one row, 256 tasks/64 rounds"),
        ("E_T128_coverage", "B_T128_coverage", "B: T=128 full coverage, each expert four rows, 256 tasks/64 rounds"),
        ("hot8_balanced", "C_hot8_balanced", "C: hot T=32, 8 hot experts each 32 rows = 4 blocks per expert, 32 tasks/8 rounds"),
        ("boundary_T1", "boundary_T1", "constructed boundary IDs 63/64, 127/128, 191/192, 254/255 with changing active core set"),
        ("skew_T4_all_core0", "skew_T4_all_core0", "constructed all tokens only core0 experts (3 empty cores)"),
        ("skew_T32_hot_core0", "skew_T32_hot_core0", "constructed T=32 all tokens only core0 experts multiple blocks (empty cores)"),
    ]
    for src_name, dst_name, desc in copy_specs:
        routes[dst_name] = _copy_route(e_root, src_name, root, dst_name, desc)
    # Changed-input special route A_alt_input: same shape/ids/alpha as A, new deterministic input.
    a_dir = root / "routes/A_T32_coverage"
    ids_a = np.load(a_dir / "ids.npy"); alpha_a = np.load(a_dir / "alpha.npy")
    rng = np.random.default_rng(2026121930)
    X_alt = np.ascontiguousarray(rng.standard_normal((32, HIDDEN)).astype(np.float16))
    alt_dir = root / "routes/A_alt_input"
    alt_dir.mkdir(parents=True, exist_ok=True)
    np.save(alt_dir / "X.npy", X_alt); np.save(alt_dir / "ids.npy", ids_a); np.save(alt_dir / "alpha.npy", alpha_a)
    t_alt0 = time.time()
    MF._build_all_references(root, {"A_alt_input": {"X": X_alt, "ids": ids_a, "alpha": alpha_a}})
    alt_ref_ms = (time.time() - t_alt0) * 1000.0
    routes["A_alt_input"] = {
        "name": "A_alt_input", "T": 32,
        "description": "A coverage IDs/alpha with different FP16 input seed 2026121930 (old input must not leak)",
        "X_sha256": _sha_bytes(X_alt.tobytes()),
        "reference_files": {p.name: _sha_file(p) for p in sorted((alt_dir / "reference").iterdir()) if p.is_file()},
    }
    _write_json(alt_dir / "route_meta.json", routes["A_alt_input"])
    online_metas, online_requests, online_ref_ms = _make_online_routes(root, a_root, router_root, router_budget)
    routes.update(online_metas)
    manifest = {
        "schema": "rk1828-moe-baseline1-prepare-v1",
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION, "layer": 0,
        "purpose": "Batch 1: full-residency stability evidence + per-request online real Router",
        "budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "weights_source": "symlink to frozen Stage-E real 256 experts",
        "raw_packed_hash_check": hash_check,
        "stability_group_sequence": ["A_T32_coverage", "B_T128_coverage", "C_hot8_balanced", "A_T32_coverage"],
        "stability_special_routes": ["A_alt_input", "boundary_T1", "skew_T4_all_core0", "skew_T32_hot_core0"],
        "online_requests": online_requests,
        "constructed_requests": json.loads((root / "requests/constructed_requests.json").read_text()),
        "routes": routes,
        "timings_ms": {"A_alt_reference": round(alt_ref_ms, 3), "online_references": round(online_ref_ms, 3)},
    }
    _write_json(root / "prepare_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Full-resident session setup with hash, address, readback and cleanup checks
# ---------------------------------------------------------------------------
def _alloc_record(raw, core: int, name: str, size: int, *, zero: bool, kind: str,
                  allocs: dict, interval_list: dict) -> tuple:
    buf = raw.alloc_dram(size, bank_id=core, align=256, zero=zero, track=False)
    if buf.bank_id != core:
        raise RuntimeError(f"allocation {name} on core {core} returned bank {buf.bank_id}")
    allocs.setdefault(core, []).append(buf)
    interval_list.setdefault(core, []).append({
        "name": name, "kind": kind, "local_addr": int(buf.local_addr),
        "local_end": int(buf.local_addr) + int(buf.size), "size": int(buf.size),
        "ep_paddr": hex(int(buf.ep_paddr)), "pool_free_after": int(buf.pool_free_after),
    })
    return buf


def _check_core_intervals(intervals_by_core: dict) -> dict:
    report = {}
    for core in range(4):
        ivs = sorted(intervals_by_core[core], key=lambda x: x["local_addr"])
        overlaps = []
        prev_end = -1; prev_name = None
        min_gap = None
        for iv in ivs:
            if prev_end > iv["local_addr"]:
                overlaps.append({"prev": prev_name, "cur": iv["name"],
                                 "prev_end": prev_end, "cur_start": iv["local_addr"]})
            gap = iv["local_addr"] - prev_end if prev_name is not None else None
            if gap is not None and gap >= 0:
                min_gap = gap if min_gap is None else min(min_gap, gap)
            prev_end = iv["local_end"]; prev_name = iv["name"]
        max_end = max((iv["local_end"] for iv in ivs), default=0)
        report[str(core)] = {
            "buffer_count": len(ivs),
            "overlap_count": len(overlaps),
            "overlaps": overlaps[:8],
            "interval_integrity_ok": not overlaps and all(
                iv["local_end"] <= LOCAL_WINDOW_LIMIT for iv in ivs),
            "min_gap_bytes": min_gap,
            "max_local_end": hex(max_end),
            "headroom_to_local_limit": LOCAL_WINDOW_LIMIT - max_end,
            "pool_free_after_min": min((iv["pool_free_after"] for iv in ivs), default=None),
            "pool_free_after_last": ivs[-1]["pool_free_after"] if ivs else None,
            "allocated_bytes": sum(iv["size"] for iv in ivs),
        }
    return report


def _m4_branch_audit_ok(img: bytes, base_local: int) -> bool:
    code_len = struct.unpack_from("<4I", img, 0x60)[1]
    for off in range(0x100, 0x100 + code_len, 4):
        w = struct.unpack_from("<I", img, off)[0]
        if (w & 0x7F) in (0x63, 0x67, 0x6F):
            if off % 512 in (0xFC, 0x1FC):
                return False
            if (int(base_local) + off) % 512 in (0xFC, 0x1FC):
                return False
    return True


def setup_resident_session(raw, root: Path, prep_manifest: dict, *,
                           do_weight_readback: bool,
                           shared_weights: dict | None = None,
                           m4_bucket: bool = False,
                           chain_setup: bool = False,
                           allocs_ext: dict | None = None) -> tuple[dict, dict, dict]:
    t0 = time.monotonic()
    ping0 = raw.ping(); used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
    allocs: dict[int, list] = allocs_ext if allocs_ext is not None else {c: [] for c in range(4)}
    intervals: dict[int, list] = {c: [] for c in range(4)}
    core_items: dict[int, dict] = {}
    scratch_sizes = (("x_row", 32768), ("xnative", 32768), ("S", 8192), ("Z", 8192), ("F", 32768))
    total_weight_bytes = 0
    m4_total_bytes = 0
    m4_compile_ms = 0.0
    for core in range(4):
        scratch = {}; bufs = OrderedDict()
        for name, size in scratch_sizes:
            b = _alloc_record(raw, core, f"scratch_{name}", size, zero=True, kind="scratch",
                              allocs=allocs, interval_list=intervals)
            bufs[name] = b; scratch[name] = int(b.local_addr)
        m4_buf = None
        if m4_bucket:
            m4_buf = _alloc_record(raw, core, "scratch_m4_x_row", 32768, zero=True, kind="scratch",
                                   allocs=allocs, interval_list=intervals)
        weights = {}
        for e in FULL_RESIDENT_BY_CORE[core]:
            block = _alloc_record(raw, core, f"weights_e{e}", 6 * 1024 * 1024,
                                  zero=False, kind="weights", allocs=allocs, interval_list=intervals)
            wdir = root / "experts" / f"expert{e}/weights/packed"
            waddrs = {}; hashes = {}
            for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                data = (wdir / f"{wn}.packed.bin").read_bytes()
                if len(data) != 2097152:
                    raise RuntimeError(f"bad packed size e{e} {wn}: {len(data)}")
                h = _sha_bytes(data)
                want = prep_manifest["experts"][str(e)]["weights"][wn]["sha256"]
                if h != want:
                    raise RuntimeError(f"packed hash mismatch e{e} {wn}: {h} != {want}")
                raw.dma_write(block.ep_paddr, data, offset=idx * 2097152)
                waddrs[wn] = int(block.local_addr) + idx * 2097152
                hashes[wn] = h
            weights[e] = {"block": block, "base": int(block.local_addr), "addrs": waddrs,
                          "packed_sha256": hashes}
            total_weight_bytes += 6 * 1024 * 1024
        bases = [weights[e]["base"] for e in FULL_RESIDENT_BY_CORE[core]]
        if len(bases) != 64 or len(set(bases)) != 64:
            raise RuntimeError(f"core {core} weight bases not 64 distinct")
        shared_item = None
        if core == 0 and shared_weights is not None:
            sblock = _alloc_record(raw, core, "shared_weights", 6 * 1024 * 1024,
                                   zero=False, kind="shared_weights", allocs=allocs,
                                   interval_list=intervals)
            saddrs = {}; shashes = {}
            for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                data = shared_weights["packed"][wn]
                h = _sha_bytes(data)
                if h != shared_weights["packed_sha256"][wn]:
                    raise RuntimeError(f"shared packed hash mismatch {wn}")
                raw.dma_write(sblock.ep_paddr, data, offset=idx * 2097152)
                saddrs[wn] = int(sblock.local_addr) + idx * 2097152
                shashes[wn] = h
            shared_item = {"block": sblock, "base": int(sblock.local_addr),
                           "addrs": saddrs, "packed_sha256": shashes}
            total_weight_bytes += 6 * 1024 * 1024
        descriptor_bufs = {}; descriptors = {}; descriptor_meta = {}
        for e in FULL_RESIDENT_BY_CORE[core]:
            img = MF._compile_one_descriptor(scratch, weights[e]["addrs"])
            meta = MC.descriptor_meta_from_image(img)
            dsize = ((len(img) + 255) // 256) * 256
            db = _alloc_record(raw, core, f"desc_e{e}", dsize, zero=True, kind="descriptor",
                               allocs=allocs, interval_list=intervals)
            if not _m4_branch_audit_ok(img, int(db.local_addr)):
                raise RuntimeError(f"M8 descriptor branch audit fail core {core} e {e}")
            raw.dma_write(db.ep_paddr, img)
            raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
            descriptor_bufs[e] = db; descriptors[e] = _sha_bytes(img); descriptor_meta[e] = meta
        m4_descs = {}; m4_descriptors = {}; m4_descriptor_meta = {}
        if m4_bucket:
            t_m4_0 = time.monotonic()
            base_m4 = dict(scratch); base_m4["x_row"] = int(m4_buf.local_addr)
            for e in FULL_RESIDENT_BY_CORE[core]:
                b = dict(base_m4)
                b["Wg"] = int(weights[e]["addrs"]["Wg"]); b["Wu"] = int(weights[e]["addrs"]["Wu"])
                b["Wd"] = int(weights[e]["addrs"]["Wd"])
                events_m4, _ = ME.plan_buffers_and_events("full", b, M=4)
                img_m4 = ME.compile_plan(events_m4)
                meta_m4 = MC.descriptor_meta_from_image(img_m4)
                if meta_m4["op_count"] != 1094:
                    raise RuntimeError(f"M4 descriptor op_count unexpected core {core} e {e}")
                dsize_m4 = ((len(img_m4) + 255) // 256) * 256
                db_m4 = _alloc_record(raw, core, f"m4_desc_e{e}", dsize_m4, zero=True, kind="m4_descriptor",
                                      allocs=allocs, interval_list=intervals)
                if not _m4_branch_audit_ok(img_m4, int(db_m4.local_addr)):
                    raise RuntimeError(f"M4 descriptor branch audit fail core {core} e {e}")
                raw.dma_write(db_m4.ep_paddr, img_m4)
                raw.backend.dcache_maint(db_m4.ep_paddr, len(img_m4), 2)
                m4_descs[e] = db_m4; m4_descriptors[e] = _sha_bytes(img_m4); m4_descriptor_meta[e] = meta_m4
                m4_total_bytes += len(img_m4)
            m4_compile_ms += (time.monotonic() - t_m4_0) * 1000.0
        if shared_item is not None:
            simg = MF._compile_one_descriptor(scratch, shared_item["addrs"])
            smeta = MC.descriptor_meta_from_image(simg)
            ssize = ((len(simg) + 255) // 256) * 256
            sdb = _alloc_record(raw, core, "desc_shared", ssize, zero=True, kind="shared_descriptor",
                                allocs=allocs, interval_list=intervals)
            raw.dma_write(sdb.ep_paddr, simg)
            raw.backend.dcache_maint(sdb.ep_paddr, len(simg), 2)
            shared_item["desc_buf"] = sdb
            shared_item["descriptor_sha256"] = _sha_bytes(simg)
            shared_item["descriptor_meta"] = smeta
        core_items[core] = {
            "scratch": scratch, "bufs": bufs, "weights": weights,
            "desc_bufs": descriptor_bufs, "descriptors": descriptors,
            "descriptor_meta": descriptor_meta, "upload_sig": None, "tainted_rows": 0,
        }
        if m4_bucket:
            core_items[core]["m4"] = {
                "buf": m4_buf, "descs": m4_descs, "metas": m4_descriptor_meta,
                "descriptors": m4_descriptors, "upload_sig": None, "tainted_rows": 0,
            }
        if shared_item is not None:
            core_items[core]["shared"] = shared_item
    chain_report = None
    if chain_setup:
        def _chain_alloc(core: int, name: str, size: int, kind: str):
            return _alloc_record(raw, core, name, size, zero=True, kind=kind,
                                 allocs=allocs, interval_list=intervals)
        chain_report = CH.setup_chain_session(raw, core_items, alloc_fn=_chain_alloc)
    setup_alloc_ms = (time.monotonic() - t0) * 1000.0
    ping_alloc = raw.ping()
    used_alloc = {c: int(ping_alloc["dram_banks"][c]["used_bytes"]) for c in range(4)}
    interval_report = _check_core_intervals(intervals)
    if not all(v["interval_integrity_ok"] for v in interval_report.values()):
        raise RuntimeError(f"core interval overlap/bounds failure: {interval_report}")
    readback = None
    if do_weight_readback:
        t_rb0 = time.monotonic()
        experts_ok = 0; mats_ok = 0; bad = []
        for e in ALL_EXPERTS:
            core = e // 64
            w = core_items[core]["weights"][e]
            data = raw.dma_read(w["block"].ep_paddr, 6 * 1024 * 1024)
            if len(data) != 6 * 1024 * 1024:
                raise RuntimeError(f"short weight readback e{e}: {len(data)}")
            e_ok = True
            for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                chunk = data[idx * 2097152:(idx + 1) * 2097152]
                if _sha_bytes(chunk) == w["packed_sha256"][wn]:
                    mats_ok += 1
                else:
                    e_ok = False; bad.append({"expert": e, "matrix": wn})
            if e_ok:
                experts_ok += 1
        readback = {
            "ok": experts_ok == 256 and mats_ok == 768 and not bad,
            "experts_checked": 256, "experts_match": experts_ok,
            "matrices_checked": 768, "matrices_match": mats_ok,
            "bytes_read": 256 * 6 * 1024 * 1024,
            "chunk_bytes": 2 * 1024 * 1024,
            "mismatches": bad[:16],
            "readback_ms": round((time.monotonic() - t_rb0) * 1000.0, 3),
        }
        if not readback["ok"]:
            raise RuntimeError(f"post-load weight readback mismatch: {readback['mismatches']}")
    setup_report = {
        "setup_ms": round((time.monotonic() - t0) * 1000.0, 3),
        "alloc_ms": round(setup_alloc_ms, 3),
        "readback": readback,
        "used_bytes_bank_before": used0,
        "used_bytes_bank_after_alloc": used_alloc,
        "used_delta_bytes_bank": {str(c): used_alloc[c] - used0[c] for c in range(4)},
        "allocated_bytes_per_core": {str(c): interval_report[str(c)]["allocated_bytes"] for c in range(4)},
        "resident_weight_bytes_per_core": 64 * 6 * 1024 * 1024,
        "resident_weight_bytes_total": total_weight_bytes,
        "intervals": interval_report,
        "descriptor_count": 257 if shared_weights is not None else 256,
        "m4_bucket_enabled": bool(m4_bucket),
        "m4_descriptor_count": 256 if m4_bucket else 0,
        "m4_descriptor_compile_ms": round(m4_compile_ms, 3),
        "m4_descriptor_bytes": m4_total_bytes,
        "m4_scratch_local": ({str(c): hex(core_items[c]["m4"]["buf"].local_addr) for c in range(4)}
                             if m4_bucket else {}),
        "m4_descriptor_local": ({
            str(c): {str(e): hex(b.local_addr) for e, b in core_items[c]["m4"]["descs"].items()}
            for c in range(4)} if m4_bucket else {}),
        "m4_descriptor_sha256": ({
            str(c): dict(core_items[c]["m4"]["descriptors"]) for c in range(4)} if m4_bucket else {}),
        "m4_descriptor_meta": ({
            str(c): {str(e): core_items[c]["m4"]["metas"][e] for e in FULL_RESIDENT_BY_CORE[c]}
            for c in range(4)} if m4_bucket else {}),
        "chain": chain_report,
        "descriptor_local": {
            str(c): {str(e): hex(b.local_addr) for e, b in core_items[c]["desc_bufs"].items()}
            for c in range(4)},
        "descriptor_sha256": {
            str(c): dict(core_items[c]["descriptors"]) for c in range(4)},
        "descriptor_meta": {
            str(c): {str(e): core_items[c]["descriptor_meta"][e] for e in FULL_RESIDENT_BY_CORE[c]}
            for c in range(4)},
        "weight_bases": {
            str(c): {str(e): hex(core_items[c]["weights"][e]["base"]) for e in FULL_RESIDENT_BY_CORE[c]}
            for c in range(4)},
        "packed_sha256": {
            str(c): {str(e): core_items[c]["weights"][e]["packed_sha256"] for e in FULL_RESIDENT_BY_CORE[c]}
            for c in range(4)},
        "shared_device": ({
            "core": 0,
            "weight_base": hex(core_items[0]["shared"]["base"]),
            "weight_addrs": {k: hex(v) for k, v in core_items[0]["shared"]["addrs"].items()},
            "packed_sha256": core_items[0]["shared"]["packed_sha256"],
            "descriptor_local": hex(core_items[0]["shared"]["desc_buf"].local_addr),
            "descriptor_ep": hex(core_items[0]["shared"]["desc_buf"].ep_paddr),
            "descriptor_sha256": core_items[0]["shared"]["descriptor_sha256"],
            "descriptor_meta": core_items[0]["shared"]["descriptor_meta"],
        } if shared_weights is not None else None),
    }
    return core_items, allocs, setup_report


def free_resident_session(raw, allocs: dict, used0: dict) -> dict:
    for core in range(4):
        for b in reversed(allocs.get(core, [])):
            raw.free(b.ep_paddr)
        allocs[core] = []
    ping_after = raw.ping()
    used_after = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
    leak = {str(c): used_after[c] - used0[c] for c in range(4)}
    return {
        "used_bytes_bank_after_free": used_after,
        "leak_bytes_banks": leak,
        "leak_ok": all(v == 0 for v in leak.values()),
        "err_event_hex_after": raw.read_err_event().hex(),
    }


def _write_failure_scene(out: Path, ctx: dict, extra: dict) -> None:
    name = f"failure_scene_{ctx.get('request_id', 'unknown')}.json"
    _write_json(out / name, {"context": ctx, **extra})


def execute_plan_request(raw, core_items: dict, plan: dict, X: np.ndarray, alpha: np.ndarray,
                         ref_slot_F: np.ndarray, ref_fused: np.ndarray, budget: dict,
                         ctx: dict, completion_fh, out: Path, *, timeout_ms: int = 4000,
                         pipeline_start_monotonic: float | None = None,
                         session_state: dict | None = None) -> dict:
    """Run one full-resident request with per-submission completion evidence."""
    session_id = ctx.get("session_id"); request_id = ctx["request_id"]; route = ctx["route"]
    atol_F = float(budget["expert_F"]["atol"]); rtol_F = float(budget["expert_F"]["rtol"])
    fp64_atol = float(budget["fusion"]["fp32_vs_fp64_device_outputs_atol"])
    fp64_rtol = float(budget["fusion"]["fp32_vs_fp64_device_outputs_rtol"])
    t_req0 = time.monotonic()
    t_disp0 = time.monotonic()
    # plan is already built by caller; dispatch timing excluded here
    x_sha = _sha_bytes(np.ascontiguousarray(X, dtype="<f2").tobytes(order="C"))
    for c in range(4):
        core_items[c]["upload_sig"] = None
    h2d_ms = 0.0; d2h_ms = 0.0; compute_wall_ms = 0.0; compute_card_us = 0.0
    completion_reset_ms = 0.0; completion_postcheck_ms = 0.0
    h2d_bytes = 0; baseline_h2d_bytes = 0; reuse_skips = 0; zero_tail_bytes = 0
    task_outputs = {}; req_records = []; round_records = []
    zeros_row = np.zeros((1, HIDDEN), dtype=np.float16).tobytes(order="C")
    for r in plan["rounds"]:
        active = [int(c) for c in r["active_cores"]]
        if not active or len(set(active)) != len(active):
            raise RuntimeError(f"invalid active cores {active}")
        t_h0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            tokens = tuple(int(rec["token"]) for rec in task["rows"])
            k = int(task["valid_rows"])
            baseline_h2d_bytes += 32768
            sig = (x_sha, tokens)
            st = core_items[core]
            if st["upload_sig"] == sig:
                reuse_skips += 1
            else:
                rows_bytes = np.ascontiguousarray(X[list(tokens)], dtype="<f2").tobytes(order="C")
                raw.dma_write(st["bufs"]["x_row"].ep_paddr, rows_bytes)
                h2d_bytes += len(rows_bytes)
                if st["tainted_rows"] > k:
                    n = int(st["tainted_rows"]) - k
                    raw.dma_write(st["bufs"]["x_row"].ep_paddr,
                                  zeros_row * n, offset=k * HIDDEN * 2)
                    zero_tail_bytes += n * HIDDEN * 2
                    h2d_bytes += n * HIDDEN * 2
                st["tainted_rows"] = k
                st["upload_sig"] = sig
        h2d_ms += (time.monotonic() - t_h0) * 1000.0
        t_rst0 = time.monotonic()
        reset_records = {}
        try:
            for tid in r["tasks"]:
                task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
                db = core_items[core]["desc_bufs"][e]
                meta = core_items[core]["descriptor_meta"][e]
                reset_records[tid] = MC.reset_descriptor_telemetry(raw, db, meta, verify=True)
        except BaseException as exc:
            _write_failure_scene(out, ctx, {"stage": "pre_submit_reset", "round": int(r["round"]),
                                            "error": str(exc), "traceback": traceback.format_exc()})
            raise
        completion_reset_ms += (time.monotonic() - t_rst0) * 1000.0
        pairs = [(int(plan["tasks"][tid]["core"]),
                  core_items[int(plan["tasks"][tid]["core"])]["desc_bufs"][int(plan["tasks"][tid]["expert"])])
                 for tid in r["tasks"]]
        t_c0 = time.monotonic()
        if session_state is not None:
            session_state["safe_to_free"] = False
        jr_sub = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_sub, expected_cores=active, allow_running=True)
        jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=timeout_ms)
        RD.validate_job_result(jr_done, expected_cores=active, expected_status=0)
        if session_state is not None:
            session_state["safe_to_free"] = True
        cwall = (time.monotonic() - t_c0) * 1000.0
        compute_wall_ms += cwall; compute_card_us += float(jr_done.card_elapsed_us)
        t_pc0 = time.monotonic()
        err_hex = raw.read_err_event().hex()
        headers_round = {}; submissions_round = []
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
            db = core_items[core]["desc_bufs"][e]; meta = core_items[core]["descriptor_meta"][e]
            hdr, blob = MC.read_descriptor_header(raw, db)
            v = MC.validate_completion_header(hdr, expected_core=core, meta=meta)
            headers_round[str(core)] = hdr
            rec = {
                "session_id": session_id, "request_id": request_id, "route": route,
                "group_index": ctx.get("group_index"), "phase": ctx.get("phase"),
                "round": int(r["round"]), "job_id": int(jr_sub.job_id),
                "core": core, "expert": e, "block_index": int(task["block_index"]),
                "task_id": tid, "valid_rows": int(task["valid_rows"]),
                "tokens": [int(x["token"]) for x in task["rows"]],
                "slots": [int(x["slot"]) for x in task["rows"]],
                "output_local": hex(core_items[core]["scratch"]["F"]),
                "output_ep": hex(core_items[core]["bufs"]["F"].ep_paddr),
                "job": {"submit_status": int(jr_sub.status), "wait_status": int(jr_done.status),
                        "job_id": int(jr_sub.job_id), "card_elapsed_us": float(jr_done.card_elapsed_us)},
                "fresh_reset_verified": bool(reset_records[tid]["reset_verified"]),
                "fresh_header_sha256": reset_records[tid]["fresh_header_sha256"],
                "pre_submit_header": reset_records[tid]["pre_submit_header"],
                "post_submit_header": hdr,
                "completion_validation": v,
                "err_event_hex": err_hex,
            }
            _append_jsonl(completion_fh, rec)
            submissions_round.append(rec); req_records.append(rec)
            if not v["ok"] or err_hex != "00" * 32:
                _write_failure_scene(out, ctx, {
                    "stage": "post_submit_completion", "round": int(r["round"]),
                    "record": rec, "raw_header_blob_hex": blob.hex(),
                    "job_submit": jr_sub.to_diagnostic_dict(),
                    "job_wait": jr_done.to_diagnostic_dict(),
                })
                raise RuntimeError(f"per-submission completion failure request={request_id} "
                                   f"round={r['round']} task={tid} core={core} expert={e} "
                                   f"reasons={v['reasons']} err_event={err_hex}")
        completion_postcheck_ms += (time.monotonic() - t_pc0) * 1000.0
        round_records.append({
            "round": int(r["round"]), "active_cores": active, "task_ids": list(r["tasks"]),
            "job_id": int(jr_sub.job_id), "job_submit_status": int(jr_sub.status),
            "job_wait_status": int(jr_done.status),
            "card_elapsed_us": float(jr_done.card_elapsed_us),
            "host_wall_ms": round(cwall, 4), "err_event_hex": err_hex,
            "submission_count": len(submissions_round),
        })
        # Read outputs immediately for this round before next round overwrites F.
        t_d0 = time.monotonic()
        for tid in r["tasks"]:
            task = plan["tasks"][tid]; core = int(task["core"])
            raw_bytes = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, M * HIDDEN * 2)
            arr = ME.unpack_compact16(raw_bytes, M, HIDDEN)
            task_outputs[tid] = np.ascontiguousarray(arr[:int(task["valid_rows"])])
        d2h_ms += (time.monotonic() - t_d0) * 1000.0
    t_re0 = time.monotonic()
    assembled = MD.assemble_slot_outputs(plan, task_outputs)
    slot_F = assembled["slot_F"]; reorder_ms = (time.monotonic() - t_re0) * 1000.0
    t_cmb0 = time.monotonic(); Y32 = MD.combine_fp32(slot_F, alpha)
    combine_ms = (time.monotonic() - t_cmb0) * 1000.0
    pipeline_end = time.monotonic()
    # Validate the complete ordered submission record set (duplicates/missing/failed preserved).
    t_cv0 = time.monotonic()
    comp_val = MC.validate_submission_records(req_records, plan, request_id=request_id,
                                              require_complete=True)
    completion_validate_ms = (time.monotonic() - t_cv0) * 1000.0
    if not comp_val["ok"]:
        _write_failure_scene(out, ctx, {"stage": "completion_record_validation",
                                        "validation": comp_val})
        raise RuntimeError(f"completion record validation failed request={request_id}: "
                           f"{comp_val['failures'][:4]}")
    t_ver0 = time.monotonic()
    uverify = MD.verify_unfused_outputs(slot_F, ref_slot_F, atol=atol_F, rtol=rtol_F)
    if not uverify["ok"]:
        _write_failure_scene(out, ctx, {"stage": "unfused_verify", "verify": uverify})
        raise ValueError(f"unfused numerical errors request={request_id}: {uverify['errors'][:4]}")
    fusion = MD.verify_fusion_with_ref_slots(
        Y32, slot_F, alpha, ref_fused, ref_slot_F,
        fp32_vs_fp64_atol=fp64_atol, fp32_vs_fp64_rtol=fp64_rtol,
        expert_F_atol=atol_F, expert_F_rtol=rtol_F)
    verify_ms = (time.monotonic() - t_ver0) * 1000.0
    if not fusion["ok"]:
        _write_failure_scene(out, ctx, {"stage": "fusion_verify", "fusion": fusion})
        raise RuntimeError(f"fusion verification failed request={request_id}: {fusion}")
    err_after = raw.read_err_event().hex()
    if err_after != "00" * 32:
        _write_failure_scene(out, ctx, {"stage": "final_err_event", "err_event_hex": err_after})
        raise RuntimeError(f"err_event non-zero after request={request_id}: {err_after}")
    per_core_tasks = {str(c): sum(1 for t in plan["tasks"].values() if int(t["core"]) == c)
                      for c in range(4)}
    per_core_valid_rows = {str(c): sum(int(t["valid_rows"]) for t in plan["tasks"].values()
                                       if int(t["core"]) == c) for c in range(4)}
    active_round_counts = {str(c): sum(1 for r in plan["rounds"] if c in [int(x) for x in r["active_cores"]])
                           for c in range(4)}
    t_end = time.monotonic()
    return {
        "ok": True, "request_id": request_id, "route": route,
        "T": int(X.shape[0]), "rows": int(X.shape[0] * TOP_K),
        "coverage_count": assembled["coverage_count"], "expected_count": assembled["expected_count"],
        "per_core_task_counts": per_core_tasks,
        "per_core_valid_rows": per_core_valid_rows,
        "active_core_round_counts": active_round_counts,
        "active_cores_per_round": [list(map(int, r["active_cores"])) for r in plan["rounds"]],
        "round_count": len(plan["rounds"]), "task_count": len(plan["tasks"]),
        "task_submission_count": len(req_records),
        "completion_validation": comp_val,
        "dispatch_ms": None,
        "h2d_ms": round(h2d_ms, 4), "h2d_bytes": h2d_bytes,
        "baseline_h2d_bytes": baseline_h2d_bytes,
        "h2d_reuse_skips": reuse_skips, "h2d_zero_tail_bytes": zero_tail_bytes,
        "compute_wall_ms": round(compute_wall_ms, 4),
        "compute_card_us_sum": round(compute_card_us, 3),
        "completion_reset_ms": round(completion_reset_ms, 4),
        "completion_postcheck_ms": round(completion_postcheck_ms, 4),
        "completion_validate_ms": round(completion_validate_ms, 4),
        "d2h_ms": round(d2h_ms, 4), "d2h_bytes": len(plan["tasks"]) * M * HIDDEN * 2,
        "reorder_ms": round(reorder_ms, 4), "combine_ms": round(combine_ms, 4),
        "verify_ms": round(verify_ms, 4),
        "pipeline_ms": round(((pipeline_end - (pipeline_start_monotonic or t_req0)) * 1000.0), 4),
        "request_total_ms": round(((t_end - t_req0) * 1000.0), 4),
        "unfused_max_abs": uverify["max_abs_error"],
        "unfused_max_ratio": uverify["max_tolerance_ratio"],
        "unfused_exceeds_count": uverify["exceeds_count"],
        "fusion": fusion,
        "slot_F_sha256": _sha_bytes(np.ascontiguousarray(slot_F, dtype="<f4").tobytes()),
        "Y_sha256": _sha_bytes(np.ascontiguousarray(Y32, dtype="<f4").tobytes()),
        "err_event_hex": err_after,
        "weight_dma_bytes_during_request": 0,
        "rounds": round_records,
        "_slot_F": slot_F, "_Y": Y32,
    }


# ---------------------------------------------------------------------------
# Stability command: 3 independent release/reload sessions x 30 A->B->C->A
# ---------------------------------------------------------------------------
def _load_route(root: Path, name: str) -> dict:
    d = root / "routes" / name
    return {
        "X": np.load(d / "X.npy"), "ids": np.load(d / "ids.npy"),
        "alpha": np.load(d / "alpha.npy"),
        "ref_slot": np.load(d / "reference/slot_F.npy"),
        "ref_fused": np.load(d / "reference/fused_fp32.npy"),
    }


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "min": float(arr.min()), "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)), "max": float(arr.max()), "mean": float(arr.mean())}


def run_stability(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    session_id = str(args.session_id)
    prep_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    group_seq = ["A_T32_coverage", "B_T128_coverage", "C_hot8_balanced", "A_T32_coverage"]
    result = {
        "schema": "rk1828-moe-baseline1-stability-run-v1",
        "session_id": session_id, "groups": int(args.groups),
        "group_sequence": group_seq,
        "warmup": 0, "out_dir": str(out),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
    }
    raw = None; allocs = {}; safe_state = {"safe_to_free": True}; completion_fh = None
    hb = ha = None; used0 = None; core_items = {}
    try:
        hb = _health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        t_hash0 = time.monotonic()
        hash_check = verify_all_weights_hashes(root, prep_manifest)
        result["raw_packed_hash_check"] = hash_check
        result["hash_check_ms"] = round((time.monotonic() - t_hash0) * 1000.0, 3)
        if not hash_check["ok"]:
            raise RuntimeError(f"raw/packed hash check failed: {hash_check['mismatch_count']}")
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out, phase_prefix=f"baseline_stability_{session_id}")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW service magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before session")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        t_setup0 = time.monotonic()
        core_items, allocs, setup_report = setup_resident_session(
            raw, root, prep_manifest, do_weight_readback=True)
        result["setup"] = setup_report
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        completion_path = out / "completion_records.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        route_cache = {}
        for name in set(group_seq + ["A_alt_input", "boundary_T1", "skew_T4_all_core0", "skew_T32_hot_core0"]):
            route_cache[name] = _load_route(root, name)
            MD.validate_route(route_cache[name]["X"], route_cache[name]["ids"],
                              route_cache[name]["alpha"], resident_experts=ALL_EXPERTS)
        requests = []; route_hashes: dict[str, set[str]] = {}
        route_slot_hashes: dict[str, set[str]] = {}
        expert_block_counts = {e: 0 for e in ALL_EXPERTS}
        expert_row_counts = {e: 0 for e in ALL_EXPERTS}
        t_loop0 = time.monotonic()
        last_A_Y = None
        total_valid_slots = 0
        for gi in range(int(args.groups)):
            for phase in group_seq:
                req_id = f"{session_id}_g{gi:02d}_{phase}"
                rd = route_cache[phase]
                t_reqstart = time.monotonic()
                plan = MD.dispatch_plan(rd["X"], rd["ids"], rd["alpha"],
                                        resident_by_core=FULL_RESIDENT_BY_CORE)
                dispatch_ms = (time.monotonic() - t_reqstart) * 1000.0
                ctx = {"session_id": session_id, "request_id": req_id, "route": phase,
                       "group_index": gi, "phase": phase}
                rec = execute_plan_request(
                    raw, core_items, plan, rd["X"], rd["alpha"], rd["ref_slot"], rd["ref_fused"],
                    budget, ctx, completion_fh, out, timeout_ms=args.timeout_ms,
                    pipeline_start_monotonic=t_reqstart, session_state=safe_state)
                rec["dispatch_ms"] = round(dispatch_ms, 4)
                rec["request_wall_ms"] = round((time.monotonic() - t_reqstart) * 1000.0, 4)
                rec["used_experts"] = len({int(t["expert"]) for t in plan["tasks"].values()})
                Y = rec.pop("_Y"); rec.pop("_slot_F")
                if phase == "A_T32_coverage":
                    last_A_Y = Y
                for tid, task in plan["tasks"].items():
                    e = int(task["expert"])
                    expert_block_counts[e] += 1
                    expert_row_counts[e] += int(task["valid_rows"])
                total_valid_slots += int(rec["coverage_count"])
                if rec["coverage_count"] != rec["expected_count"]:
                    raise RuntimeError(f"coverage mismatch {req_id}: {rec['coverage_count']} != {rec['expected_count']}")
                if phase in ("A_T32_coverage", "B_T128_coverage") and rec["used_experts"] != 256:
                    raise RuntimeError(f"{phase} used experts {rec['used_experts']} != 256")
                route_hashes.setdefault(phase, set()).add(rec["Y_sha256"])
                route_slot_hashes.setdefault(phase, set()).add(rec["slot_F_sha256"])
                requests.append(rec)
            if (gi + 1) % 5 == 0 or gi == 0:
                print(f"stability {session_id}: group {gi+1}/{args.groups} elapsed_ms={round((time.monotonic()-t_loop0)*1000,1)}",
                      file=sys.stderr, flush=True)
        loop_ms = (time.monotonic() - t_loop0) * 1000.0
        repeat_consistency = {
            phase: {"Y_hash_count": len(route_hashes[phase]), "slot_F_hash_count": len(route_slot_hashes[phase]),
                    "consistent": len(route_hashes[phase]) == 1 and len(route_slot_hashes[phase]) == 1,
                    "Y_sha256": sorted(route_hashes[phase]),
                    "slot_F_sha256": sorted(route_slot_hashes[phase])}
            for phase in ("A_T32_coverage", "B_T128_coverage", "C_hot8_balanced")
        }
        if not all(v["consistent"] for v in repeat_consistency.values()):
            raise RuntimeError(f"repeat output hash inconsistent: {repeat_consistency}")
        result["repeat_consistency"] = repeat_consistency
        # Special stale-data / boundary / empty-core checks after the 30 groups.
        specials = {}
        for name in ("A_alt_input", "boundary_T1", "skew_T4_all_core0", "skew_T32_hot_core0"):
            rd = route_cache[name]; req_id = f"{session_id}_special_{name}"
            t_reqstart = time.monotonic()
            plan = MD.dispatch_plan(rd["X"], rd["ids"], rd["alpha"],
                                    resident_by_core=FULL_RESIDENT_BY_CORE)
            dispatch_ms = (time.monotonic() - t_reqstart) * 1000.0
            ctx = {"session_id": session_id, "request_id": req_id, "route": name,
                   "group_index": None, "phase": "special"}
            rec = execute_plan_request(
                raw, core_items, plan, rd["X"], rd["alpha"], rd["ref_slot"], rd["ref_fused"],
                budget, ctx, completion_fh, out, timeout_ms=args.timeout_ms,
                pipeline_start_monotonic=t_reqstart, session_state=safe_state)
            rec["dispatch_ms"] = round(dispatch_ms, 4)
            rec["request_wall_ms"] = round((time.monotonic() - t_reqstart) * 1000.0, 4)
            Y = rec.pop("_Y"); rec.pop("_slot_F")
            expected_active = {
                "boundary_T1": [[0, 1, 2, 3], [1, 2, 3], [3]],
                "skew_T4_all_core0": [[0]] * len(plan["rounds"]),
                "skew_T32_hot_core0": [[0]] * len(plan["rounds"]),
            }.get(name)
            if expected_active is not None and rec["active_cores_per_round"] != expected_active:
                raise RuntimeError(f"{name} active cores mismatch: {rec['active_cores_per_round']} != {expected_active}")
            if name == "A_alt_input":
                if Y is None or last_A_Y is None:
                    raise RuntimeError("missing A reference output for changed-input comparison")
                maxdiff = float(np.max(np.abs(Y.astype(np.float32) - last_A_Y.astype(np.float32))))
                rec["maxdiff_vs_last_A_Y"] = maxdiff
                if maxdiff <= 1e-3:
                    raise RuntimeError(f"changed input did not change output enough: maxdiff={maxdiff}")
                if rec["Y_sha256"] == next(iter(route_hashes["A_T32_coverage"])):
                    raise RuntimeError("changed input output hash equals old A output")
            specials[name] = rec
            print(f"stability {session_id}: special {name} ok", file=sys.stderr, flush=True)
        result["special_checks"] = specials
        completion_fh.close(); completion_fh = None
        result["completion_records"] = {
            "path": completion_path.name, "bytes": completion_path.stat().st_size,
            "sha256": _sha_file(completion_path),
            "line_count": sum(1 for _ in open(completion_path, "rb")),
        }
        # Aggregate per-phase timing and coverage evidence.
        phase_summaries = {}
        for phase in ("A_T32_coverage", "B_T128_coverage", "C_hot8_balanced"):
            recs = [r for r in requests if r["route"] == phase]
            phase_summaries[phase] = {
                "request_count": len(recs),
                "task_submission_count": sum(int(r["task_submission_count"]) for r in recs),
                "valid_slot_count": sum(int(r["coverage_count"]) for r in recs),
                "pipeline_ms": _stats([r["pipeline_ms"] for r in recs]),
                "compute_wall_ms": _stats([r["compute_wall_ms"] for r in recs]),
                "d2h_ms": _stats([r["d2h_ms"] for r in recs]),
                "h2d_bytes": sorted({r["h2d_bytes"] for r in recs}),
                "d2h_bytes": sorted({r["d2h_bytes"] for r in recs}),
                "unfused_max_abs_max": max(float(r["unfused_max_abs"]) for r in recs),
                "unfused_max_ratio_max": max(float(r["unfused_max_ratio"]) for r in recs),
                "fusion_max_abs_max": max(float(r["fusion"]["max_abs_error"]) for r in recs),
                "all_ok": all(r["ok"] for r in recs),
            }
        result["phase_summaries"] = phase_summaries
        result["requests"] = requests
        result["request_count"] = len(requests)
        result["total_task_submissions"] = sum(int(r["task_submission_count"]) for r in requests) + \
            sum(int(r["task_submission_count"]) for r in specials.values())
        result["total_valid_slots"] = total_valid_slots
        result["expert_block_counts"] = {
            "min": min(expert_block_counts.values()), "max": max(expert_block_counts.values()),
            "experts_below_60": [e for e, v in expert_block_counts.items() if v < 60],
            "hot8_block_counts": {str(e): expert_block_counts[e] for e in MD.TOP8_BASE},
            "total": sum(expert_block_counts.values()),
        }
        result["expert_row_counts"] = {
            "min": min(expert_row_counts.values()), "max": max(expert_row_counts.values()),
            "hot8_row_counts": {str(e): expert_row_counts[e] for e in MD.TOP8_BASE},
            "total": sum(expert_row_counts.values()),
        }
        result["loop_ms"] = round(loop_ms, 3)
        result["session_ms_before_free"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        free_report = free_resident_session(raw, allocs, used0)
        result.update(free_report)
        if not result["leak_ok"] or result["err_event_hex_after"] != "00" * 32:
            raise RuntimeError(f"cleanup/leak/err failure: {result['leak_bytes_banks']} {result['err_event_hex_after']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and safe_state.get("safe_to_free", False) and used0 is not None:
            try:
                free_report = free_resident_session(raw, allocs, used0)
                result.update(free_report)
            except Exception as exc2:
                result["cleanup_exception"] = str(exc2)
    finally:
        if completion_fh is not None:
            try: completion_fh.close()
            except Exception: pass
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(args.device, out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or result["health_before"].get("elapsed_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or result["health_after"].get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "session_id": session_id,
                      "ok": result.get("ok"), "failure_class": result.get("failure_class"),
                      "request_count": result.get("request_count"),
                      "total_task_submissions": result.get("total_task_submissions"),
                      "phase_summaries": result.get("phase_summaries")},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2


# ---------------------------------------------------------------------------
# Online Router command: compute router per request inside same residency
# ---------------------------------------------------------------------------
def _load_router_weight(root: Path) -> tuple[np.ndarray, dict]:
    meta = json.loads((root / "router/router_weight_metadata.json").read_text())
    data = (root / meta["path"]).read_bytes()
    if _sha_bytes(data) != meta["sha256"]:
        raise RuntimeError("router weight sha256 mismatch")
    bits = np.frombuffer(data, dtype="<u2").reshape(int(meta["shape"][0]), int(meta["shape"][1]))
    return (bits.astype(np.uint32) << 16).view(np.float32), meta


def run_online(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    (out / "outputs").mkdir(exist_ok=True)
    prep_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    rb = budget["router"]
    result = {
        "schema": "rk1828-moe-baseline1-online-router-run-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
        "timer_contract": "online e2e starts immediately before per-request CPU Router logits computation from X and ends after weighted combine of device outputs; descriptor completion reset/postchecks are inside the round loop and included in pipeline_ms; CPU reference verification is outside pipeline_ms.",
    }
    raw = None; allocs = {}; safe_state = {"safe_to_free": True}; completion_fh = None
    hb = ha = None; used0 = None; core_items = {}
    try:
        hb = _health(args.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        t_hash0 = time.monotonic()
        hash_check = verify_all_weights_hashes(root, prep_manifest)
        result["raw_packed_hash_check"] = hash_check
        result["hash_check_ms"] = round((time.monotonic() - t_hash0) * 1000.0, 3)
        if not hash_check["ok"]:
            raise RuntimeError(f"raw/packed hash check failed: {hash_check['mismatch_count']}")
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out, phase_prefix="baseline_online_router")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW service magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before session")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        t_setup0 = time.monotonic()
        core_items, allocs, setup_report = setup_resident_session(
            raw, root, prep_manifest, do_weight_readback=False)
        result["setup"] = setup_report
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["descriptors_precompiled_at_setup"] = 256
        result["descriptor_generation_during_request"] = 0
        W32, wmeta = _load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"],
                                   "key": wmeta["key"], "dtype": wmeta["dtype"]}
        completion_path = out / "completion_records.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        online_requests = json.loads((root / "requests/online_requests.json").read_text())
        online_results = []
        for req in online_requests:
            req_id = req["request_id"]; route = req["route"]
            d = root / "routes" / route
            X = np.load(d / "X.npy")
            torch_logits = np.load(d / "torch_logits.npy")
            torch_probs = np.load(d / "torch_probs.npy")
            torch_ids = np.load(d / "torch_ids.npy")
            torch_alpha = np.load(d / "torch_alpha.npy")
            ref_slot = np.load(d / "reference/slot_F.npy")
            ref_fused = np.load(d / "reference/fused_fp32.npy")
            t_online0 = time.monotonic()
            ind = RT.independent_router_fp32(X, W32)
            router_ms = (time.monotonic() - t_online0) * 1000.0
            logits_rep = MR.compare_tensors(ind["logits"], torch_logits, rb["logits"]["atol"], rb["logits"]["rtol"])
            probs_rep = MR.compare_tensors(ind["probs"], torch_probs, rb["probs"]["atol"], rb["probs"]["rtol"])
            alpha_rep = MR.compare_tensors(ind["alpha"], torch_alpha, rb["top8_weights"]["atol"], rb["top8_weights"]["rtol"])
            ids_exact = bool(np.array_equal(ind["ids"], torch_ids))
            alignment = {
                "ids_exact": ids_exact,
                "ids_slot_mismatches": int(np.count_nonzero(ind["ids"] != torch_ids)),
                "logits": {"ok": logits_rep["ok"], "max_abs": logits_rep["max_abs_error"],
                           "max_ratio": logits_rep["max_tolerance_ratio"], "exceeds": logits_rep["exceeds_count"]},
                "probs": {"ok": probs_rep["ok"], "max_abs": probs_rep["max_abs_error"],
                          "max_ratio": probs_rep["max_tolerance_ratio"], "exceeds": probs_rep["exceeds_count"]},
                "top8_weights": {"ok": alpha_rep["ok"], "max_abs": alpha_rep["max_abs_error"],
                                 "max_ratio": alpha_rep["max_tolerance_ratio"], "exceeds": alpha_rep["exceeds_count"]},
                "alpha_row_sum_max_abs_err": float(np.max(np.abs(
                    ind["alpha"].astype(np.float64).sum(axis=1) - 1.0))),
            }
            if not (ids_exact and logits_rep["ok"] and probs_rep["ok"] and alpha_rep["ok"]):
                _write_json(out / f"failure_scene_{req_id}.json", {
                    "stage": "online_router_alignment", "route": route, "alignment": alignment})
                raise RuntimeError(f"online router alignment failed {req_id} {route}: {alignment}")
            t_disp0 = time.monotonic()
            plan = MD.dispatch_plan(X, ind["ids"], ind["alpha"], resident_by_core=FULL_RESIDENT_BY_CORE)
            dispatch_ms = (time.monotonic() - t_disp0) * 1000.0
            ctx = {"session_id": "online", "request_id": req_id, "route": route,
                   "group_index": None, "phase": "online_router"}
            rec = execute_plan_request(
                raw, core_items, plan, X, ind["alpha"], ref_slot, ref_fused, budget,
                ctx, completion_fh, out, timeout_ms=args.timeout_ms,
                pipeline_start_monotonic=t_online0, session_state=safe_state)
            rec["router_ms"] = round(router_ms, 4)
            rec["dispatch_ms"] = round(dispatch_ms, 4)
            rec["e2e_ms"] = rec["pipeline_ms"]
            rec["router_alignment"] = alignment
            rec["online_ids_sha256"] = _sha_bytes(np.ascontiguousarray(ind["ids"], dtype="<i4").tobytes())
            rec["online_alpha_sha256"] = _sha_bytes(np.ascontiguousarray(ind["alpha"], dtype="<f4").tobytes())
            rec["torch_ids_sha256"] = _sha_bytes(np.ascontiguousarray(torch_ids, dtype="<i4").tobytes())
            rec["online_logits_sha256"] = _sha_bytes(np.ascontiguousarray(ind["logits"], dtype="<f4").tobytes())
            rec["torch_logits_sha256"] = _sha_bytes(np.ascontiguousarray(torch_logits, dtype="<f4").tobytes())
            expected_core_tasks = {str(c): sum(1 for t in plan["tasks"].values() if int(t["core"]) == c)
                                   for c in range(4)}
            expected_core_rows = {str(c): sum(int(t["valid_rows"]) for t in plan["tasks"].values()
                                               if int(t["core"]) == c) for c in range(4)}
            rec["expected_core_task_counts"] = expected_core_tasks
            rec["expected_core_valid_rows"] = expected_core_rows
            rec["core_counts_match"] = (expected_core_tasks == rec["per_core_task_counts"] and
                                        expected_core_rows == rec["per_core_valid_rows"])
            counts = np.bincount(ind["ids"].reshape(-1), minlength=256)
            rec["router_load"] = {
                "used_experts": int(np.count_nonzero(counts)),
                "max_expert_count": int(counts.max()), "min_expert_count": int(counts.min()),
                "experts_with_multiple_blocks": int(sum(1 for x in counts if x > M)),
                "max_blocks_per_expert": int((counts.max() + M - 1) // M),
                "natural_crosses_block_M8": bool(counts.max() > M),
            }
            rec["active_core_switch"] = rec["active_cores_per_round"]
            rec["descriptor_generation_during_request"] = 0
            Y = rec.pop("_Y"); slot_F = rec.pop("_slot_F")
            np.save(out / "outputs" / f"{req_id}_Y.npy", Y)
            np.save(out / "outputs" / f"{req_id}_slot_F.npy", slot_F)
            np.save(out / "outputs" / f"{req_id}_online_ids.npy", ind["ids"])
            np.save(out / "outputs" / f"{req_id}_online_alpha.npy", ind["alpha"])
            np.save(out / "outputs" / f"{req_id}_online_logits.npy", ind["logits"])
            online_results.append(rec)
            print(f"online {req_id} {route} T={rec['T']} e2e_ms={rec['e2e_ms']} router_ms={rec['router_ms']} "
                  f"used={rec['router_load']['used_experts']} rounds={rec['round_count']} ok={rec['ok']}",
                  file=sys.stderr, flush=True)
        result["online_requests"] = online_results
        # Static replay control for R_T32_calibration (precomputed ids/alpha, no router compute).
        static_route = "R_T32_calibration"
        d = root / "routes" / static_route
        Xs = np.load(d / "X.npy"); ids_s = np.load(d / "ids.npy"); alpha_s = np.load(d / "alpha.npy")
        ref_slot = np.load(d / "reference/slot_F.npy"); ref_fused = np.load(d / "reference/fused_fp32.npy")
        expected_online = next(r for r in online_results if r["route"] == static_route)
        t_static0 = time.monotonic()
        plan_s = MD.dispatch_plan(Xs, ids_s, alpha_s, resident_by_core=FULL_RESIDENT_BY_CORE)
        dispatch_s_ms = (time.monotonic() - t_static0) * 1000.0
        ctx_s = {"session_id": "online", "request_id": "static_R_T32_calibration", "route": static_route,
                 "group_index": None, "phase": "static_replay_control"}
        rec_s = execute_plan_request(
            raw, core_items, plan_s, Xs, alpha_s, ref_slot, ref_fused, budget,
            ctx_s, completion_fh, out, timeout_ms=args.timeout_ms,
            pipeline_start_monotonic=t_static0, session_state=safe_state)
        rec_s["dispatch_ms"] = round(dispatch_s_ms, 4)
        rec_s["e2e_ms"] = rec_s["pipeline_ms"]
        rec_s["timer_contract"] = "static replay: timer starts after precomputed ids/alpha are loaded, before dispatch"
        Y_s = rec_s.pop("_Y"); slot_s = rec_s.pop("_slot_F")
        np.save(out / "outputs/static_R_T32_calibration_Y.npy", Y_s)
        rec_s["matches_online_request"] = {
            "request_id": expected_online["request_id"],
            "Y_sha256_equal": rec_s["Y_sha256"] == expected_online["Y_sha256"],
            "slot_F_sha256_equal": rec_s["slot_F_sha256"] == expected_online["slot_F_sha256"],
        }
        if not (rec_s["matches_online_request"]["Y_sha256_equal"] and
                rec_s["matches_online_request"]["slot_F_sha256_equal"]):
            raise RuntimeError("static replay control output differs from online router request")
        result["static_control"] = rec_s
        # Constructed routes: boundary / empty-core shapes not naturally covered by router routes.
        constructed = []
        for req in json.loads((root / "requests/constructed_requests.json").read_text()):
            req_id = req["request_id"]; route = req["route"]
            d = root / "routes" / route
            Xc = np.load(d / "X.npy"); ids_c = np.load(d / "ids.npy"); alpha_c = np.load(d / "alpha.npy")
            ref_slot = np.load(d / "reference/slot_F.npy"); ref_fused = np.load(d / "reference/fused_fp32.npy")
            t_c0 = time.monotonic()
            plan_c = MD.dispatch_plan(Xc, ids_c, alpha_c, resident_by_core=FULL_RESIDENT_BY_CORE)
            dispatch_c_ms = (time.monotonic() - t_c0) * 1000.0
            ctx_c = {"session_id": "online", "request_id": req_id, "route": route,
                     "group_index": None, "phase": "constructed"}
            rec_c = execute_plan_request(
                raw, core_items, plan_c, Xc, alpha_c, ref_slot, ref_fused, budget,
                ctx_c, completion_fh, out, timeout_ms=args.timeout_ms,
                pipeline_start_monotonic=t_c0, session_state=safe_state)
            rec_c["dispatch_ms"] = round(dispatch_c_ms, 4)
            rec_c["e2e_ms"] = rec_c["pipeline_ms"]
            expected_active = {
                "boundary_T1": [[0, 1, 2, 3], [1, 2, 3], [3]],
                "skew_T4_all_core0": [[0]] * len(plan_c["rounds"]),
                "skew_T32_hot_core0": [[0]] * len(plan_c["rounds"]),
            }[route]
            rec_c["expected_active_cores_per_round"] = expected_active
            rec_c["active_cores_match"] = rec_c["active_cores_per_round"] == expected_active
            if not rec_c["active_cores_match"]:
                raise RuntimeError(f"constructed route {route} active cores mismatch")
            rec_c["empty_cores_never_submitted"] = all(
                len(r["active_cores"]) < 4 or route == "boundary_T1" for r in rec_c["rounds"])
            Yc = rec_c.pop("_Y"); slot_c = rec_c.pop("_slot_F")
            np.save(out / "outputs" / f"{req_id}_Y.npy", Yc)
            np.save(out / "outputs" / f"{req_id}_slot_F.npy", slot_c)
            constructed.append(rec_c)
        result["constructed_routes"] = constructed
        completion_fh.close(); completion_fh = None
        result["completion_records"] = {
            "path": completion_path.name, "bytes": completion_path.stat().st_size,
            "sha256": _sha_file(completion_path),
            "line_count": sum(1 for _ in open(completion_path, "rb")),
        }
        all_recs = online_results + [rec_s] + constructed
        result["summary"] = {
            "online_request_count": len(online_results),
            "constructed_request_count": len(constructed),
            "total_task_submissions": sum(int(r["task_submission_count"]) for r in all_recs),
            "all_numeric_ok": all(r["ok"] and r["fusion"]["ok"] for r in all_recs),
            "online_router_ms": _stats([r["router_ms"] for r in online_results]),
            "online_dispatch_ms": _stats([r["dispatch_ms"] for r in online_results]),
            "online_e2e_ms": _stats([r["e2e_ms"] for r in online_results]),
            "online_compute_wall_ms": _stats([r["compute_wall_ms"] for r in online_results]),
            "online_d2h_ms": _stats([r["d2h_ms"] for r in online_results]),
            "static_control_e2e_ms": rec_s["e2e_ms"],
            "online_R_T32_calibration_e2e_ms": expected_online["e2e_ms"],
            "by_T": {
                str(T): {
                    "online_ids_exact": all(r["router_alignment"]["ids_exact"]
                                            for r in online_results if r["T"] == T),
                    "requests": len([r for r in online_results if r["T"] == T]),
                    "max_router_logits_abs": max(r["router_alignment"]["logits"]["max_abs"]
                                                 for r in online_results if r["T"] == T),
                    "max_router_alpha_abs": max(r["router_alignment"]["top8_weights"]["max_abs"]
                                               for r in online_results if r["T"] == T),
                }
                for T in sorted({r["T"] for r in online_results})
            },
        }
        free_report = free_resident_session(raw, allocs, used0)
        result.update(free_report)
        if not result["leak_ok"] or result["err_event_hex_after"] != "00" * 32:
            raise RuntimeError(f"cleanup/leak/err failure: {result['leak_bytes_banks']} {result['err_event_hex_after']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and safe_state.get("safe_to_free", False) and used0 is not None:
            try:
                free_report = free_resident_session(raw, allocs, used0)
                result.update(free_report)
            except Exception as exc2:
                result["cleanup_exception"] = str(exc2)
    finally:
        if completion_fh is not None:
            try: completion_fh.close()
            except Exception: pass
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(args.device, out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or result["health_before"].get("elapsed_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or result["health_after"].get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "summary": result.get("summary")}, indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=B_ROOT_DEFAULT)
    pp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    pp.add_argument("--e-root", type=Path, default=E_ROOT_DEFAULT)
    pp.add_argument("--router-root", type=Path, default=R_ROOT_DEFAULT)
    sp = sub.add_parser("stability")
    sp.add_argument("--root", type=Path, default=B_ROOT_DEFAULT)
    sp.add_argument("--out-dir", type=Path, required=True)
    sp.add_argument("--session-id", required=True)
    sp.add_argument("--groups", type=int, default=30)
    sp.add_argument("--timeout-ms", type=int, default=4000)
    sp.add_argument("--device", default=DEVICE_DEFAULT)
    sp.add_argument("--purpose", required=True)
    op = sub.add_parser("online")
    op.add_argument("--root", type=Path, default=B_ROOT_DEFAULT)
    op.add_argument("--out-dir", type=Path, required=True)
    op.add_argument("--timeout-ms", type=int, default=4000)
    op.add_argument("--device", default=DEVICE_DEFAULT)
    op.add_argument("--purpose", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        rep = prepare(args.root, args.a_root, args.e_root, args.router_root)
        print(json.dumps({"ok": True, "routes": list(rep["routes"]),
                          "online_requests": len(rep["online_requests"]),
                          "route_count": len(rep["routes"])}, indent=2))
        return 0
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={args.purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    if args.cmd == "stability":
        return run_stability(args)
    if args.cmd == "online":
        return run_online(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
