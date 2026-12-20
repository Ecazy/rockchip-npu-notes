#!/usr/bin/env python3
"""Stage E/F: 256-expert full residency, skewed/coverage routes and exchange reductions."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

A_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-ep-A"
D_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-d"
E_ROOT_DEFAULT = WORKSPACE / "results/2026-12-19-moe-stage-e"
DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
M = 8
HIDDEN = 2048
TOP_K = 8
FULL_RESIDENT_BY_CORE = {c: list(range(64 * c, 64 * (c + 1))) for c in range(4)}
ALL_EXPERTS = list(range(256))
KNOWN_PINNED = [0, 1, 64, 65, 128, 129, 192, 193]

MS_REV = "be841953a262e728c8cee0ce171d052a070ad512"
MS_URL_BASE = f"https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/{MS_REV}/"
SHARD_GATE = "model-00011-of-00033.safetensors"
SHARD_DOWN = "model-00012-of-00033.safetensors"
SHARD_GATE_DATA_START = 2544
SHARD_DOWN_DATA_START = 704
TENSOR_GATE_OFF = 16384
TENSOR_DOWN_OFF = 0
EXPERT_GATE_BYTES = 4194304
EXPERT_DOWN_BYTES = 2097152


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


def _http_range(url: str, start: int, end: int, *, attempts: int = 4) -> tuple[bytes, dict]:
    last = None
    for k in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "User-Agent": "curl/8.5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = int(getattr(resp, "status", 0))
                headers = {kk.lower(): vv for kk, vv in resp.headers.items()}
                data = resp.read()
            if len(data) != (end - start + 1):
                raise RuntimeError(f"short range {len(data)} != {end - start + 1}")
            if status not in (200, 206):
                raise RuntimeError(f"HTTP status {status}")
            return data, headers
        except BaseException as exc:
            last = exc
            time.sleep(1.0 + k)
    raise RuntimeError(f"range fetch failed {url} [{start},{end}]: {last}")


def _ranges_for_expert(e: int) -> tuple[tuple[int, int], tuple[int, int]]:
    gs = SHARD_GATE_DATA_START + TENSOR_GATE_OFF + e * EXPERT_GATE_BYTES
    ge = gs + EXPERT_GATE_BYTES - 1
    ds = SHARD_DOWN_DATA_START + TENSOR_DOWN_OFF + e * EXPERT_DOWN_BYTES
    de = ds + EXPERT_DOWN_BYTES - 1
    return (gs, ge), (ds, de)


def _prepare_one_expert(root: Path, d_root: Path, e: int) -> dict:
    exp_dir = root / "experts" / f"expert{e}"
    raw_dir = exp_dir / "raw"
    packed_dir = exp_dir / "weights/packed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)
    gate_path = raw_dir / f"layer0_expert{e}_gate_up_proj.bf16.bin"
    down_path = raw_dir / f"layer0_expert{e}_down_proj.bf16.bin"
    meta = {"expert": e, "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION,
            "source_mirror": "modelscope", "mirror_revision": MS_REV,
            "layer": 0, "raw": {}, "weights": {}}
    d_exp = d_root / "experts" / f"expert{e}"
    copied = False
    if e in KNOWN_PINNED and (d_exp / "raw").exists():
        for src, dst in ((d_exp / "raw" / gate_path.name, gate_path),
                         (d_exp / "raw" / down_path.name, down_path)):
            if not dst.exists():
                shutil.copyfile(src, dst)
        for wn in ("Wg", "Wu", "Wd"):
            src = d_exp / "weights/packed" / f"{wn}.packed.bin"
            dst = packed_dir / f"{wn}.packed.bin"
            if not dst.exists():
                shutil.copyfile(src, dst)
        copied = True
        meta["raw"]["source"] = "copied from frozen Stage-D pinned hf-mirror raw/packed weights"
    if not gate_path.exists():
        gr, dr = _ranges_for_expert(e)
        url = MS_URL_BASE + SHARD_GATE
        data, hdrs = _http_range(url, gr[0], gr[1])
        gate_path.write_bytes(data)
        (raw_dir / f"expert{e}_gate_up_http_headers.json").write_text(
            json.dumps({"url": url, "range": f"bytes={gr[0]}-{gr[1]}", "headers": hdrs},
                       indent=2) + "\n")
        meta["raw"]["gate_range"] = list(gr)
    if not down_path.exists():
        gr, dr = _ranges_for_expert(e)
        url = MS_URL_BASE + SHARD_DOWN
        data, hdrs = _http_range(url, dr[0], dr[1])
        down_path.write_bytes(data)
        (raw_dir / f"expert{e}_down_http_headers.json").write_text(
            json.dumps({"url": url, "range": f"bytes={dr[0]}-{dr[1]}", "headers": hdrs},
                       indent=2) + "\n")
        meta["raw"]["down_range"] = list(dr)
    meta["raw"].setdefault("source", "HTTP Range from pinned ModelScope mirror commit")
    meta["raw"]["gate_up"] = {"path": str(gate_path.relative_to(root)),
                              "bytes": gate_path.stat().st_size,
                              "sha256": _sha_file(gate_path),
                              "shape": [1024, 2048], "dtype": "BF16"}
    meta["raw"]["down"] = {"path": str(down_path.relative_to(root)),
                           "bytes": down_path.stat().st_size,
                           "sha256": _sha_file(down_path),
                           "shape": [2048, 512], "dtype": "BF16"}
    # Build packed weights if absent.
    packed_ok = all((packed_dir / f"{wn}.packed.bin").exists() for wn in ("Wg", "Wu", "Wd"))
    if not packed_ok:
        raw_gu = np.fromfile(gate_path, dtype="<u2").reshape(1024, 2048)
        raw_dn = np.fromfile(down_path, dtype="<u2").reshape(2048, 512)
        wg, wu, wd = MR.converted_weights_fp16(raw_gu, raw_dn)
        for wn, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)),
                               ("Wd", wd, (512, 2048))):
            packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
            p = packed_dir / f"{wn}.packed.bin"
            p.write_bytes(packed.tobytes())
            back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
            if not np.array_equal(back.view("<u2"), arr.view("<u2")):
                raise RuntimeError(f"pack/unpack mismatch expert {e} {wn}")
    for wn in ("Wg", "Wu", "Wd"):
        p = packed_dir / f"{wn}.packed.bin"
        if p.stat().st_size != 2097152:
            raise RuntimeError(f"bad packed size expert {e} {wn}")
        meta["weights"][wn] = {"path": str(p.relative_to(root)),
                               "bytes": p.stat().st_size,
                               "sha256": _sha_file(p),
                               "pack_unpack_bitwise_identical": True}
    meta["copied_from_stage_d"] = copied
    _write_json(exp_dir / "weights_metadata.json", meta)
    return meta


def _verify_mirror_known8(root: Path, d_root: Path) -> dict:
    """Download the 8 pinned experts' raw slices from the ModelScope commit and compare byte-for-byte."""
    def one(e):
        d_exp = d_root / "experts" / f"expert{e}/raw"
        out = {"expert": e, "gate_match": None, "down_match": None}
        for kind, fname, idx in (("gate_up", f"layer0_expert{e}_gate_up_proj.bf16.bin", 0),
                                 ("down", f"layer0_expert{e}_down_proj.bf16.bin", 1)):
            gr = _ranges_for_expert(e)[idx]
            data, hdrs = _http_range(MS_URL_BASE + (SHARD_GATE if idx == 0 else SHARD_DOWN), gr[0], gr[1])
            local = (d_exp / fname).read_bytes()
            out[f"{kind}_match"] = bool(data == local)
            out[f"{kind}_sha256"] = _sha_bytes(data)
            out[f"{kind}_local_sha256"] = _sha_bytes(local)
            if not out[f"{kind}_match"]:
                raise RuntimeError(f"ModelScope mirror mismatch for known expert {e} {kind}")
        return out
    res = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(one, e) for e in KNOWN_PINNED]):
            res.append(fut.result())
    res.sort(key=lambda x: x["expert"])
    return {"ok": True, "revision": MS_REV, "experts": res}


def _make_stage_e_routes(a_root: Path, d_root: Path, root: Path) -> dict:
    sample_t1 = np.load(a_root / "inputs/sample_T1.npy")
    sample_t8 = np.load(a_root / "inputs/sample_T8.npy")
    calibration = np.load(a_root / "inputs/calibration_T32.npy")
    rng = np.random.default_rng(2026121905)
    x128 = (rng.standard_normal((128, HIDDEN))).astype(np.float16)
    def alpha_36():
        a = np.array([[(s + 1) / 36.0 for s in range(8)]], dtype=np.float32)
        return np.repeat(a, 1, axis=0)
    def alpha_uniform(T):
        return np.full((T, 8), 0.125, dtype=np.float32)
    routes = {}
    # D route kept identical to Stage D T8_rotation.
    d_route = d_root / "routes/T8_rotation"
    routes["D_T8_rotation"] = {
        "X": np.load(d_route / "X.npy"),
        "ids": np.load(d_route / "ids.npy"),
        "alpha": np.load(d_route / "alpha.npy"),
        "desc": "same input/ids/alpha as Stage-D T8_rotation (unchanged D route with 256 experts resident)",
    }
    # Balanced full coverage T=32: every one of 256 experts executes exactly once.
    X = np.ascontiguousarray(calibration.astype(np.float16))
    ids = np.zeros((32, 8), dtype=np.int32)
    for t in range(32):
        k = 0
        for c in range(4):
            for j in range(2):
                ids[t, k] = 64 * c + 2 * t + j
                k += 1
    a = np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (32, 1))
    routes["E_T32_coverage"] = {"X": X, "ids": ids, "alpha": a,
        "desc": "T=32 balanced full coverage: ids=64*c+2*t+j, each of 256 experts once, alpha=(slot+1)/36"}
    # T=128 repeated table four times, different inputs.
    X = np.ascontiguousarray(x128)
    ids128 = np.zeros((128, 8), dtype=np.int32)
    for t in range(128):
        tt = t % 32
        k = 0
        for c in range(4):
            for j in range(2):
                ids128[t, k] = 64 * c + 2 * tt + j
                k += 1
    routes["E_T128_coverage"] = {"X": X, "ids": ids128, "alpha": alpha_uniform(128),
        "desc": "T=128 balanced full coverage repeated table x4, distinct rows, alpha=1/8"}
    # Sample 2: each token uses 8 experts on its own core.
    X = np.ascontiguousarray(sample_t8[:4].astype(np.float16))
    ids = np.array([[64 * t + s for s in range(8)] for t in range(4)], dtype=np.int32)
    routes["skew_T4_core_rows"] = {"X": X, "ids": ids,
        "alpha": np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (4, 1)),
        "desc": "T=4, token t routes to 8 consecutive experts on core t (cross-core token routing)"}
    # Extreme skew: all tokens only to Core 0 experts 0..7.
    ids = np.tile(np.array([s for s in range(8)], dtype=np.int32), (4, 1))
    routes["skew_T4_all_core0"] = {"X": X, "ids": ids, "alpha": alpha_uniform(4),
        "desc": "T=4, all tokens route only to Core0 experts 0..7 (cores1-3 empty)"}
    # Hot T=32 all tokens only to Core0 experts 0..7.
    X = np.ascontiguousarray(calibration.astype(np.float16))
    ids = np.tile(np.array([s for s in range(8)], dtype=np.int32), (32, 1))
    routes["skew_T32_hot_core0"] = {"X": X, "ids": ids,
        "alpha": np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (32, 1)),
        "desc": "T=32, all tokens route only to Core0 experts 0..7 (cores1-3 empty, 64 rows/expert)"}
    # Controlled placement comparison: same T=32, same 8 experts, same total rows/tasks.
    X = np.ascontiguousarray(calibration.astype(np.float16))
    ids = np.tile(np.array([0, 1, 64, 65, 128, 129, 192, 193], dtype=np.int32), (32, 1))
    routes["hot8_balanced"] = {"X": X, "ids": ids,
        "alpha": np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (32, 1)),
        "desc": "T=32, 8 hot experts evenly placed 2/core; each expert 32 rows -> 32 tasks / 8 per core"}
    ids = np.tile(np.array([0, 1, 2, 3, 64, 65, 66, 67], dtype=np.int32), (32, 1))
    routes["hot8_skew_2cores"] = {"X": X, "ids": ids,
        "alpha": np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (32, 1)),
        "desc": "T=32, 8 hot experts unevenly placed 4 on Core0 + 4 on Core1; tasks/core=[16,16,0,0]"}
    # Boundary-covering T=1 route.
    routes["boundary_T1"] = {
        "X": np.ascontiguousarray(sample_t1.astype(np.float16)),
        "ids": np.array([[63, 64, 127, 128, 191, 192, 254, 255]], dtype=np.int32),
        "alpha": np.array([[(s + 1) / 36.0 for s in range(8)]], dtype=np.float32),
        "desc": "T=1 across 63/64, 127/128, 191/192 and expert 255",
    }
    out = {}
    for name, spec in routes.items():
        X = np.ascontiguousarray(spec["X"], dtype=np.float16)
        ids = np.ascontiguousarray(spec["ids"], dtype=np.int32)
        alpha = np.ascontiguousarray(spec["alpha"], dtype=np.float32)
        MD.validate_route(X, ids, alpha, resident_experts=ALL_EXPERTS, top_k=8)
        rdir = root / "routes" / name
        rdir.mkdir(parents=True, exist_ok=True)
        np.save(rdir / "X.npy", X)
        np.save(rdir / "ids.npy", ids)
        np.save(rdir / "alpha.npy", alpha)
        meta = {
            "name": name, "T": int(X.shape[0]), "H": HIDDEN, "top_k": 8,
            "description": spec["desc"], "ids": ids.tolist(), "alpha": alpha.tolist(),
            "alpha_row_sums": alpha.astype(np.float64).sum(axis=1).tolist(),
            "files": {f: {"sha256": _sha_file(rdir / f), "bytes": (rdir / f).stat().st_size}
                      for f in ("X.npy", "ids.npy", "alpha.npy")},
        }
        _write_json(rdir / "route_meta.json", meta)
        out[name] = meta
    return out


def _load_expert_weight_fp16(root: Path, e: int, layer: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = root / "experts" / f"expert{e}/raw"
    raw_gu = np.fromfile(d / f"layer{int(layer)}_expert{e}_gate_up_proj.bf16.bin", dtype="<u2").reshape(1024, 2048)
    raw_dn = np.fromfile(d / f"layer{int(layer)}_expert{e}_down_proj.bf16.bin", dtype="<u2").reshape(2048, 512)
    return MR.converted_weights_fp16(raw_gu, raw_dn)


def _build_all_references(root: Path, routes: dict, layer: int = 0) -> None:
    route_data = {}
    for name in routes:
        rdir = root / "routes" / name
        X = np.load(rdir / "X.npy")
        ids = np.load(rdir / "ids.npy")
        alpha = np.load(rdir / "alpha.npy")
        slot_F = np.full((int(X.shape[0]), 8, HIDDEN), np.nan, dtype=np.float32)
        (rdir / "reference").mkdir(parents=True, exist_ok=True)
        route_data[name] = {"X": X, "ids": ids, "alpha": alpha, "slot_F": slot_F, "rdir": rdir}
    # One pass over the 256 real experts, computing each used expert on its token rows only.
    for e in range(256):
        usages = []
        for name, rd in route_data.items():
            pairs = [(t, s) for t in range(rd["ids"].shape[0]) for s in range(8)
                     if int(rd["ids"][t, s]) == e]
            if pairs:
                usages.append((name, pairs))
        if not usages:
            continue
        wg, wu, wd = _load_expert_weight_fp16(root, e, layer=layer)
        wg32, wu32, wd32 = wg.astype(np.float32), wu.astype(np.float32), wd.astype(np.float32)
        for name, pairs in usages:
            rd = route_data[name]
            tokens = [t for t, s in pairs]
            x = rd["X"][tokens].astype(np.float32)
            f = MR.routed_expert_forward(x, wg32, wu32, wd32)["F"].astype(np.float32)
            for i, (t, s) in enumerate(pairs):
                rd["slot_F"][t, s] = f[i]
            np.save(rd["rdir"] / "reference" / f"expert{e}_F.npy", np.ascontiguousarray(f))
    for name, rd in route_data.items():
        ids = rd["ids"]; alpha = rd["alpha"].astype(np.float64); slot_F = rd["slot_F"]
        if not np.isfinite(slot_F).all():
            raise RuntimeError(f"route {name} reference has unfilled slots")
        T = slot_F.shape[0]
        fused = np.zeros((T, HIDDEN), dtype=np.float32)
        for t in range(T):
            acc = np.zeros(HIDDEN, dtype=np.float32)
            for s in range(8):
                acc = (acc + np.float32(alpha[t, s]) * slot_F[t, s]).astype(np.float32)
            fused[t] = acc
        fused64 = np.sum(alpha[:, :, None] * slot_F.astype(np.float64), axis=1)
        ref_dir = rd["rdir"] / "reference"
        np.save(ref_dir / "slot_F.npy", slot_F)
        np.save(ref_dir / "fused_fp32.npy", fused)
        np.save(ref_dir / "fused_fp64.npy", fused64)


def _write_budget(root: Path) -> dict:
    budget = {
        "schema": "rk1828-moe-stage-e-frozen-budget-v1",
        "frozen_before_device_run": True,
        "expert_F": {"atol": 0.01, "rtol": 0.002,
                     "source": "Stage-A frozen F budget applied to same M=8,K=512,N=2048 FP16 FFN geometry"},
        "fusion": {"criterion": "finite and abs(Y32 - ref_fused) <= sum_s alpha_s*(expert_F_atol + expert_F_rtol*abs(ref_slot_s))",
                   "expert_F_atol": 0.01, "expert_F_rtol": 0.002,
                   "fp32_vs_fp64_device_outputs_atol": 1e-5,
                   "fp32_vs_fp64_device_outputs_rtol": 1e-5,
                   "source": "same conservative envelope as Stage D; frozen before E device runs"},
    }
    _write_json(root / "budget/frozen_budget.json", budget)
    return budget


def prepare(root: Path, a_root: Path, d_root: Path, *, workers: int = 8) -> dict:
    root = root.resolve(); a_root = a_root.resolve(); d_root = d_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "rk1828-moe-stage-e-prepare-v1",
        "model": MR.MODEL_ID, "revision": MR.MODEL_REVISION, "layer": 0,
        "source_mirror": {"name": "modelscope", "revision": MS_REV, "url_base": MS_URL_BASE,
                          "pinned_hf_revision": MR.MODEL_REVISION},
        "resident_by_core": {str(k): v for k, v in FULL_RESIDENT_BY_CORE.items()},
        "experts": {}, "routes": {},
    }
    t0 = time.time()
    manifest["mirror_known8_verification"] = _verify_mirror_known8(root, d_root)
    manifest["mirror_known8_ms"] = round((time.time() - t0) * 1000.0, 3)
    t1 = time.time()
    metas = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_prepare_one_expert, root, d_root, e): e for e in ALL_EXPERTS}
        done = 0
        for fut in as_completed(futs):
            e = futs[fut]
            metas[e] = fut.result()
            done += 1
            if done % 32 == 0:
                print(f"prepared {done}/256 experts", file=sys.stderr, flush=True)
    for e in ALL_EXPERTS:
        em = metas[e]
        manifest["experts"][str(e)] = {
            "raw_gate_up_sha256": em["raw"]["gate_up"]["sha256"],
            "raw_down_sha256": em["raw"]["down"]["sha256"],
            "gate_up_bytes": em["raw"]["gate_up"]["bytes"],
            "down_bytes": em["raw"]["down"]["bytes"],
            "weights": em["weights"],
            "copied_from_stage_d": em.get("copied_from_stage_d", False),
        }
    manifest["prepared_experts_ms"] = round((time.time() - t1) * 1000.0, 3)
    t2 = time.time()
    routes = _make_stage_e_routes(a_root, d_root, root)
    manifest["routes"] = routes
    manifest["routes_created_ms"] = round((time.time() - t2) * 1000.0, 3)
    t3 = time.time()
    _build_all_references(root, routes)
    manifest["references_ms"] = round((time.time() - t3) * 1000.0, 3)
    for name in routes:
        rdir = root / "routes" / name / "reference"
        manifest["routes"][name]["reference"] = {
            "files": {p.name: _sha_file(p) for p in sorted(rdir.iterdir()) if p.is_file()},
            "slot_F_shape": list(np.load(rdir / "slot_F.npy").shape),
            "fused_fp32_shape": list(np.load(rdir / "fused_fp32.npy").shape),
        }
    budget = _write_budget(root)
    manifest["budget"] = budget
    manifest["budget_sha256"] = _sha_file(root / "budget/frozen_budget.json")
    _write_json(root / "prepare_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Live execution with 256 experts resident
# ---------------------------------------------------------------------------
def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True)
    rep = dict(rep)
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _compile_one_descriptor(scratch_base: dict[str, int], waddrs: dict[str, int]) -> bytes:
    base = dict(scratch_base)
    base["Wg"] = int(waddrs["Wg"]); base["Wu"] = int(waddrs["Wu"]); base["Wd"] = int(waddrs["Wd"])
    events, _ = ME.plan_buffers_and_events("full", base, M=M)
    img = ME.compile_plan(events)
    hdr = RD.parse_l1_descriptor_header(img[:0x60])
    if hdr.get("op_count") != 1094:
        raise RuntimeError(f"unexpected op_count {hdr.get('op_count')}")
    code_len = struct.unpack_from("<4I", img, 0x60)[1]
    for off in range(0x100, 0x100 + code_len, 4):
        w = struct.unpack_from("<I", img, off)[0]
        if (w & 0x7F) in (0x63, 0x67, 0x6F) and off % 512 in (0xFC, 0x1FC):
            raise RuntimeError(f"vulnerable branch at {hex(off)}")
    return img


def run_scenario(args) -> int:
    root = Path(args.root).resolve(); out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev_path = args.device; purpose = args.purpose
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text})); return 75
    if not Path(dev_path).exists():
        print(json.dumps({"ok": False, "failure": "device_missing"})); return 5
    route_name = args.route
    rdir = root / "routes" / route_name
    X = np.load(rdir / "X.npy"); ids = np.load(rdir / "ids.npy"); alpha = np.load(rdir / "alpha.npy")
    ref_slot_F = np.load(rdir / "reference/slot_F.npy")
    ref_fused = np.load(rdir / "reference/fused_fp32.npy")
    placement_map = {int(c): [int(e) for e in es] for c, es in FULL_RESIDENT_BY_CORE.items()}
    placement_source = "default_contiguous_e64"
    if getattr(args, "resident_map_json", None):
        pj = json.loads(Path(args.resident_map_json).read_text())
        rb = pj.get("resident_by_core", pj)
        placement_map = {int(c): sorted(int(e) for e in rb[str(c)]) for c in range(4)}
        flat = [e for c in range(4) for e in placement_map[c]]
        if sorted(flat) != list(range(256)) or any(len(placement_map[c]) != 64 for c in range(4)):
            raise ValueError(f"resident map must assign each expert 0..255 once with 64/core, got counts "
                             f"{[len(placement_map[c]) for c in range(4)]}")
        placement_source = str(Path(args.resident_map_json))
    owner_of = {e: c for c in range(4) for e in placement_map[c]}
    placement_policy = str(getattr(args, "placement_policy", "contiguous_e64_default"))
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    atol_F = float(budget["expert_F"]["atol"]); rtol_F = float(budget["expert_F"]["rtol"])
    fusion_budget = budget.get("fusion", budget.get("routed_fusion"))
    if fusion_budget is None:
        raise RuntimeError("budget missing fusion/routed_fusion")
    fp64_atol = float(fusion_budget["fp32_vs_fp64_device_outputs_atol"])
    fp64_rtol = float(fusion_budget["fp32_vs_fp64_device_outputs_rtol"])
    used_experts = sorted({int(x) for x in ids.flatten().tolist()})
    x_sha = _sha_bytes(np.ascontiguousarray(X, dtype="<f2").tobytes(order="C"))
    result = {
        "schema": "rk1828-moe-stage-e-run-v1",
        "route": route_name, "scheduling": args.scheduling,
        "placement_policy": placement_policy, "placement_source": placement_source,
        "resident_by_core": {str(c): placement_map[c] for c in range(4)},
        "resident_mode": "256_full", "resident_experts": len(ALL_EXPERTS),
        "used_experts": used_experts, "used_expert_count": len(used_experts),
        "warmup": int(args.warmup), "samples": int(args.samples),
        "input_reuse": not args.no_input_reuse,
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ok": False,
    }
    raw = None; core_items = {}; allocs = {c: [] for c in range(4)}; safe_to_free = True
    health_before = health_after = None
    try:
        health_before = _health(dev_path, out, "before")
        result["health_before"] = health_before
        if not health_before.get("exact_match") or health_before.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=dev_path, diagnostic_dir=out,
                              phase_prefix=f"stage_e_{route_name}_{args.scheduling}")
        raw.open()
        ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError(f"unexpected RAW service magic {ping0.get('service_magic_hex')}")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before experiment")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["used_bytes_bank_before"] = used0
        t_setup0 = time.monotonic()
        scratch_sizes = (("x_row", 32768), ("xnative", 32768), ("S", 8192), ("Z", 8192), ("F", 32768))
        prep_manifest = json.loads((root / "prepare_manifest.json").read_text())
        for core in range(4):
            scratch_base: dict[str, int] = {}; bufs = OrderedDict()
            for name, size in scratch_sizes:
                alloc_size = ((size + 255) // 256) * 256
                buf = raw.alloc_dram(alloc_size, bank_id=core, align=256, zero=True, track=False)
                if buf.bank_id != core:
                    raise RuntimeError(f"core {core} {name} wrong bank")
                bufs[name] = buf; allocs[core].append(buf); scratch_base[name] = int(buf.local_addr)
            weights = {}
            weight_bases = []
            for e in placement_map[core]:
                block = raw.alloc_dram(6 * 1024 * 1024, bank_id=core, align=256, zero=False, track=False)
                if block.bank_id != core:
                    raise RuntimeError(f"core {core} expert {e} weight wrong bank")
                base = int(block.local_addr)
                weight_bases.append(base)
                wdir = root / "experts" / f"expert{e}/weights/packed"
                waddrs = {}; hashes = {}
                for idx, wn in enumerate(("Wg", "Wu", "Wd")):
                    data = (wdir / f"{wn}.packed.bin").read_bytes()
                    if len(data) != 2097152:
                        raise RuntimeError(f"bad weight size {e}/{wn}")
                    raw.dma_write(block.ep_paddr, data, offset=idx * 2097152)
                    addr = base + idx * 2097152
                    waddrs[wn] = addr
                    h = _sha_bytes(data)
                    hashes[wn] = h
                    want = prep_manifest["experts"][str(e)]["weights"][wn]["sha256"]
                    if h != want:
                        raise RuntimeError(f"weight hash mismatch expert {e} {wn}")
                weights[e] = {"block": block, "base": base, "addrs": waddrs, "packed_sha256": hashes}
                allocs[core].append(block)
            if len(set(weight_bases)) != 64 or len(weight_bases) != 64:
                raise RuntimeError(f"core {core} weight base addresses not 64 distinct")
            desc_bufs = {}; descriptors = {}; descriptor_meta = {}
            for e in used_experts:
                if owner_of[e] != core:
                    continue
                img = _compile_one_descriptor(scratch_base, weights[e]["addrs"])
                dsize = ((len(img) + 255) // 256) * 256
                db = raw.alloc_dram(dsize, bank_id=core, align=256, zero=True, track=False)
                if db.bank_id != core:
                    raise RuntimeError("descriptor wrong bank")
                raw.dma_write(db.ep_paddr, img)
                raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
                desc_bufs[e] = db; allocs[core].append(db)
                descriptors[e] = _sha_bytes(img)
                descriptor_meta[e] = MC.descriptor_meta_from_image(img)
            core_items[core] = {
                "scratch": scratch_base, "bufs": bufs, "weights": weights,
                "desc_bufs": desc_bufs, "descriptors": descriptors,
                "descriptor_meta": descriptor_meta,
                "upload_sig": None, "tainted_rows": 0,
            }
        result["setup_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        result["resident_weight_bytes_per_core"] = 64 * 6 * 1024 * 1024
        result["resident_weight_bytes_total"] = 256 * 6 * 1024 * 1024
        result["placement"] = {
            str(core): {
                "core": core,
                "expert_count": len(core_items[core]["weights"]),
                "experts": placement_map[core],
                "weight_bases": {str(e): hex(core_items[core]["weights"][e]["base"])
                                 for e in placement_map[core]},
                "weight_addrs": {str(e): {k: hex(v) for k, v in core_items[core]["weights"][e]["addrs"].items()}
                                 for e in placement_map[core]},
                "packed_sha256": {str(e): core_items[core]["weights"][e]["packed_sha256"]
                                  for e in placement_map[core]},
                "descriptor_local": {str(e): hex(b.local_addr) for e, b in core_items[core]["desc_bufs"].items()},
                "descriptor_sha256": dict(core_items[core]["descriptors"]),
                "scratch_local": {k: hex(v) for k, v in core_items[core]["scratch"].items()},
            } for core in range(4)
        }
        # Cache actual weight loading separately: all 256 already resident; no per-request weight DMA.
        def execute_request(sample_idx: int) -> dict:
            nonlocal safe_to_free
            t_req0 = time.monotonic()
            t0 = time.monotonic()
            plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=placement_map)
            dispatch_ms = (time.monotonic() - t0) * 1000.0
            if args.scheduling == "parallel":
                rounds = plan["rounds"]
            else:
                rounds = []
                for r in plan["rounds"]:
                    for tid in r["tasks"]:
                        rounds.append({"round": len(rounds),
                                       "active_cores": [int(plan["tasks"][tid]["core"])],
                                       "tasks": [tid]})
            # Reset per-request reuse marker, keep actual tainted row count for zeroing safety.
            for c in range(4):
                core_items[c]["upload_sig"] = None
            h2d_ms = 0.0; d2h_ms = 0.0; compute_wall_ms = 0.0; compute_card_us = 0.0
            completion_reset_ms = 0.0; completion_postcheck_ms = 0.0
            h2d_bytes = 0; baseline_h2d_bytes = 0; reuse_skips = 0; zero_tail_bytes = 0
            task_outputs = {}; round_records = []; submission_records = []
            zeros_row = np.zeros((1, HIDDEN), dtype=np.float16).tobytes(order="C")
            for r in rounds:
                if not r["active_cores"] or len(set(r["active_cores"])) != len(r["active_cores"]):
                    raise RuntimeError(f"invalid active cores {r['active_cores']}")
                t_h0 = time.monotonic()
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]
                    core = int(task["core"]); expert = int(task["expert"])
                    tokens = tuple(int(rec["token"]) for rec in task["rows"])
                    k = int(task["valid_rows"])
                    baseline_h2d_bytes += 32768
                    sig = (x_sha, tokens)
                    st = core_items[core]
                    if args.no_input_reuse:
                        xpad = np.zeros((M, HIDDEN), dtype=np.float16)
                        for rec in task["rows"]:
                            xpad[int(rec["group_row"])] = X[int(rec["token"])]
                        raw.dma_write(st["bufs"]["x_row"].ep_paddr, xpad.astype("<f2").tobytes(order="C"))
                        h2d_bytes += 32768
                        st["tainted_rows"] = max(st["tainted_rows"], k)
                    elif st["upload_sig"] == sig:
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
                pairs = [(int(plan["tasks"][tid]["core"]),
                          core_items[int(plan["tasks"][tid]["core"])]["desc_bufs"][int(plan["tasks"][tid]["expert"])])
                         for tid in r["tasks"]]
                t_rst0 = time.monotonic()
                reset_records = {}
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
                    db = core_items[core]["desc_bufs"][e]
                    meta = core_items[core]["descriptor_meta"][e]
                    reset_records[tid] = MC.reset_descriptor_telemetry(raw, db, meta, verify=True)
                completion_reset_ms += (time.monotonic() - t_rst0) * 1000.0
                t_c0 = time.monotonic(); safe_to_free = False
                jr_sub = raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_sub, expected_cores=r["active_cores"], allow_running=True)
                jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=args.timeout_ms)
                RD.validate_job_result(jr_done, expected_cores=r["active_cores"], expected_status=0)
                safe_to_free = True
                cwall = (time.monotonic() - t_c0) * 1000.0
                compute_wall_ms += cwall; compute_card_us += float(jr_done.card_elapsed_us)
                t_pc0 = time.monotonic()
                err_hex_round = raw.read_err_event().hex()
                headers_round = {}; submissions_round = []
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]; core = int(task["core"]); e = int(task["expert"])
                    db = core_items[core]["desc_bufs"][e]; meta = core_items[core]["descriptor_meta"][e]
                    hdr, _blob = MC.read_descriptor_header(raw, db)
                    v = MC.validate_completion_header(hdr, expected_core=core, meta=meta)
                    headers_round[str(core)] = hdr
                    rec = {
                        "request_id": f"sample_{sample_idx}", "round": int(r["round"]),
                        "job_id": jr_sub.job_id, "core": core, "expert": e,
                        "block_index": int(task["block_index"]), "task_id": tid,
                        "valid_rows": int(task["valid_rows"]),
                        "tokens": [int(x["token"]) for x in task["rows"]],
                        "slots": [int(x["slot"]) for x in task["rows"]],
                        "output_local": hex(core_items[core]["scratch"]["F"]),
                        "job": {"submit_status": int(jr_sub.status), "wait_status": int(jr_done.status),
                                "job_id": jr_sub.job_id, "card_elapsed_us": float(jr_done.card_elapsed_us)},
                        "fresh_reset_verified": bool(reset_records[tid]["reset_verified"]),
                        "pre_submit_header": reset_records[tid]["pre_submit_header"],
                        "post_submit_header": hdr,
                        "completion_validation": v,
                        "err_event_hex": err_hex_round,
                    }
                    submissions_round.append(rec)
                    submission_records.append(rec)
                    if not v["ok"] or err_hex_round != "00" * 32:
                        raise RuntimeError(f"per-submission completion failure round={r['round']} task={tid} "
                                           f"core={core} expert={e} header={hdr} reasons={v['reasons']} "
                                           f"err_event={err_hex_round}")
                completion_postcheck_ms += (time.monotonic() - t_pc0) * 1000.0
                round_records.append({"round": int(r["round"]), "active_cores": list(r["active_cores"]),
                                      "task_ids": list(r["tasks"]), "job_id": jr_sub.job_id,
                                      "card_elapsed_us": float(jr_done.card_elapsed_us),
                                      "host_wall_ms": round(cwall, 4),
                                      "err_event_hex": err_hex_round,
                                      "headers": headers_round,
                                      "submissions": [{k: rec[k] for k in (
                                          "task_id", "block_index", "core", "expert", "valid_rows",
                                          "fresh_reset_verified", "completion_validation", "post_submit_header")}
                                          for rec in submissions_round]})
                t_d0 = time.monotonic()
                for tid in r["tasks"]:
                    task = plan["tasks"][tid]; core = int(task["core"])
                    raw_bytes = raw.dma_read(core_items[core]["bufs"]["F"].ep_paddr, M * HIDDEN * 2)
                    arr = ME.unpack_compact16(raw_bytes, M, HIDDEN)
                    task_outputs[tid] = np.ascontiguousarray(arr[: int(task["valid_rows"])])
                d2h_ms += (time.monotonic() - t_d0) * 1000.0
            t_re0 = time.monotonic()
            assembled = MD.assemble_slot_outputs(plan, task_outputs)
            slot_F = assembled["slot_F"]; reorder_ms = (time.monotonic() - t_re0) * 1000.0
            t_cmb0 = time.monotonic(); Y32 = MD.combine_fp32(slot_F, alpha)
            combine_ms = (time.monotonic() - t_cmb0) * 1000.0
            end_to_end_ms = (time.monotonic() - t_req0) * 1000.0
            # Every submission was reset before submit and validated immediately after
            # its job wait inside the round loop; validate the ordered record set too.
            completion_check = MC.validate_submission_records(
                submission_records, plan, request_id=f"sample_{sample_idx}", require_complete=True)
            if not completion_check["ok"]:
                raise RuntimeError(f"submission record validation failed: {completion_check['failures'][:4]}")
            status_check_ms = completion_reset_ms + completion_postcheck_ms
            uverify = MD.verify_unfused_outputs(slot_F, ref_slot_F, atol=atol_F, rtol=rtol_F)
            if not uverify["ok"]:
                raise ValueError(f"unfused numerical errors: {uverify['errors'][:4]}")
            fusion = MD.verify_fusion_with_ref_slots(
                Y32, slot_F, alpha, ref_fused, ref_slot_F,
                fp32_vs_fp64_atol=fp64_atol, fp32_vs_fp64_rtol=fp64_rtol,
                expert_F_atol=atol_F, expert_F_rtol=rtol_F)
            err_hex = raw.read_err_event().hex()
            if err_hex != "00" * 32:
                raise RuntimeError(f"err_event non-zero after request: {err_hex}")
            if not fusion["ok"]:
                raise RuntimeError(f"fusion verification failed: {fusion}")
            per_core_tasks = {str(c): sum(1 for t in plan["tasks"].values() if int(t["core"]) == c)
                              for c in range(4)}
            per_core_valid_rows = {str(c): sum(int(t["valid_rows"]) for t in plan["tasks"].values()
                                               if int(t["core"]) == c) for c in range(4)}
            active_round_counts = {str(c): sum(1 for r in rounds if c in r["active_cores"]) for c in range(4)}
            return {
                "ok": True, "sample": sample_idx,
                "per_core_task_counts": per_core_tasks,
                "per_core_valid_rows": per_core_valid_rows,
                "active_core_round_counts": active_round_counts,
                "max_core_tasks": max(per_core_tasks.values()),
                "mean_core_tasks": sum(per_core_tasks.values()) / 4.0,
                "dispatch_ms": round(dispatch_ms, 4), "h2d_ms": round(h2d_ms, 4),
                "compute_wall_ms": round(compute_wall_ms, 4),
                "compute_card_us_sum": round(compute_card_us, 3),
                "d2h_ms": round(d2h_ms, 4), "reorder_ms": round(reorder_ms, 4),
                "combine_ms": round(combine_ms, 4), "end_to_end_ms": round(end_to_end_ms, 4),
                "status_check_ms": round(status_check_ms, 4),
                "completion_reset_ms": round(completion_reset_ms, 4),
                "completion_postcheck_ms": round(completion_postcheck_ms, 4),
                "completion_record_validation": completion_check,
                "round_count": len(rounds), "task_count": len(plan["tasks"]),
                "active_cores_per_round": [r["active_cores"] for r in rounds],
                "h2d_bytes": h2d_bytes, "baseline_h2d_bytes": baseline_h2d_bytes,
                "h2d_reuse_skips": reuse_skips, "h2d_zero_tail_bytes": zero_tail_bytes,
                "d2h_bytes": len(plan["tasks"]) * M * HIDDEN * 2,
                "weight_dma_bytes_during_request": 0,
                "coverage_count": assembled["coverage_count"], "expected_count": assembled["expected_count"],
                "unfused_max_abs": uverify["max_abs_error"],
                "unfused_max_ratio": uverify["max_tolerance_ratio"],
                "fusion": fusion, "rounds": round_records, "err_event_hex": err_hex,
                "_slot_F": slot_F, "_Y32": Y32,
            }
        samples = []
        total = int(args.warmup) + int(args.samples)
        for i in range(total):
            rec = execute_request(i)
            slot_final = rec.pop("_slot_F"); y_final = rec.pop("_Y32")
            rec["measured"] = i >= int(args.warmup)
            samples.append(rec)
            if args.save_arrays and i == total - 1:
                np.save(out / "slot_F_final.npy", slot_final)
                np.save(out / "Y_final.npy", y_final)
        result["samples"] = samples
        measured = [s for s in samples if s["measured"]]
        metrics = ("dispatch_ms", "h2d_ms", "compute_wall_ms", "d2h_ms", "reorder_ms",
                   "combine_ms", "end_to_end_ms", "status_check_ms",
                   "completion_reset_ms", "completion_postcheck_ms")
        summary = {}
        for key in metrics:
            vals = np.asarray([s[key] for s in measured], dtype=np.float64)
            summary[key] = {"n": int(vals.size), "min": float(vals.min()), "p50": float(np.percentile(vals, 50)),
                            "p95": float(np.percentile(vals, 95)), "max": float(vals.max()), "mean": float(vals.mean())}
        for key in ("compute_card_us_sum", "h2d_bytes", "baseline_h2d_bytes", "d2h_bytes"):
            vals = np.asarray([s[key] for s in measured], dtype=np.float64)
            summary[key] = {"n": int(vals.size), "min": float(vals.min()), "p50": float(np.percentile(vals, 50)),
                            "p95": float(np.percentile(vals, 95)), "max": float(vals.max()), "mean": float(vals.mean())}
        result["summary"] = summary
        # Free allocations explicitly.
        for core in range(4):
            for b in reversed(allocs[core]):
                raw.free(b.ep_paddr)
            allocs[core].clear()
        core_items.clear()
        ping_after = raw.ping()
        result["used_bytes_bank_after_free"] = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {str(c): result["used_bytes_bank_after_free"][c] - used0[c] for c in range(4)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        if not result["leak_ok"]:
            raise RuntimeError(f"DRAM leak: {result['leak_bytes_banks']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if raw is not None and safe_to_free:
            for core in range(4):
                for b in reversed(allocs.get(core, [])):
                    try: raw.free(b.ep_paddr)
                    except Exception: pass
                allocs[core] = []
            core_items.clear()
    finally:
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = f"{type(exc).__name__}: {exc}"
        try:
            health_after = _health(dev_path, out, "after"); result["health_after"] = health_after
            if not health_after.get("exact_match") or health_after.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = f"{type(exc).__name__}: {exc}"
            result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            hb, ha = result["health_before"], result["health_after"]
            pre = hb.get("wall_monotonic_ms") or hb.get("elapsed_ms") or 0.0
            post = ha.get("wall_monotonic_ms") or ha.get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": (post / pre) if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "route": route_name, "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"), "summary": result.get("summary")},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else (4 if result.get("failure_class") in ("health_before", "health_after", "health_degradation") else 2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("--root", type=Path, default=E_ROOT_DEFAULT)
    pp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    pp.add_argument("--d-root", type=Path, default=D_ROOT_DEFAULT)
    pp.add_argument("--workers", type=int, default=8)
    rp = sub.add_parser("run")
    rp.add_argument("--root", type=Path, default=E_ROOT_DEFAULT)
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--route", required=True)
    rp.add_argument("--scheduling", default="parallel", choices=["parallel", "serial"])
    rp.add_argument("--warmup", type=int, default=0)
    rp.add_argument("--samples", type=int, default=1)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--purpose", required=True)
    rp.add_argument("--no-input-reuse", action="store_true")
    rp.add_argument("--save-arrays", action="store_true")
    rp.add_argument("--resident-map-json", type=Path, default=None)
    rp.add_argument("--placement-policy", default="contiguous_e64_default")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        rep = prepare(args.root, args.a_root, args.d_root, workers=args.workers)
        print(json.dumps({"ok": True, "experts": len(rep["experts"]), "routes": list(rep["routes"]),
                          "mirror_known8_ok": rep["mirror_known8_verification"]["ok"]}, indent=2))
        return 0
    return run_scenario(args)


if __name__ == "__main__":
    raise SystemExit(main())
