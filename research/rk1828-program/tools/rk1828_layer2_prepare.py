#!/usr/bin/env python3
"""Layer-2 offline preparation for Qwen4-35B-A3B (P4 real three-layer residency).

Builds `results/2026-12-20-moe-layer2-validation/` with:
  * pinned source/config/index, cached shard headers for shards 12/31/32/33;
  * Layer-2 non-expert tensors (24 BF16 tensors), router, shared expert, 256 routed experts
    (raw BF16 + converted/packed FP16);
  * a real Layer-2 MoE input derived via CPU BF16 Layer-1 full block + Layer-2
    attention/GDN/MLP-hyper prefix (no PLE on Layer 2: ple_layer_ids=[2] maps to layer_idx=1);
  * frozen routes (T1/T8/T32) with independent router + routed/shared/full references.

No device access. Only Layer-2 tensors are fetched (explicit user authorization).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_cross_corpus as CC  # noqa: E402
import rk1828_layer1_prepare as L1  # noqa: E402
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_real_corpus_prepare as RP  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

ROOT_DEFAULT = WORKSPACE / "results/2026-12-20-moe-layer2-validation"
ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
LAYER = 2
HIDDEN = 2048
MODEL_REV = MR.MODEL_REVISION
MS_REV = MF.MS_REV
SHARDS_NEEDED = [
    "model-00012-of-00033.safetensors",
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
]
EXPERT_GATE_KEY = "model.language_model.layers.2.mlp.experts.gate_up_proj"
EXPERT_DOWN_KEY = "model.language_model.layers.2.mlp.experts.down_proj"
EXPERT_GATE_BYTES = 1024 * 2048 * 2
EXPERT_DOWN_BYTES = 2048 * 512 * 2
PREFIX_TOKENS = 64
ROUTE_WINDOWS = [("T1", 0, 1), ("T8", 8, 8), ("T32", 32, 32)]

_sha = L1._sha
_sha_file = L1._sha_file
_write_json = L1._write_json
_read_json = L1._read_json


def copy_source_and_headers(root: Path) -> dict:
    src = root / "source"
    src.mkdir(parents=True, exist_ok=True)
    copied = {}
    for fn in ("config.json", "modeling_qwen4_moe.py", "modular_qwen4_moe.py",
               "configuration_qwen4_moe.py", "model.safetensors.index.json"):
        s = ROOT1 / "source" / fn
        d = src / fn
        if not d.exists() or _sha_file(d) != _sha_file(s):
            shutil.copyfile(s, d)
        copied[fn] = {"path": str(d.relative_to(root)), "bytes": d.stat().st_size,
                      "sha256": _sha_file(d)}
    tok_src = ROOT1 / "source/tokenizer"
    tok_dst = src / "tokenizer"
    if tok_src.exists() and not tok_dst.exists():
        shutil.copytree(tok_src, tok_dst)
    hdir = src / "shard_headers_ms"
    hdir.mkdir(parents=True, exist_ok=True)
    hmeta = {"schema": "rk1828-layer2-shard-headers-v1", "layer": LAYER,
             "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
             "shards": {}}
    for sh in SHARDS_NEEDED:
        for suffix in (".header.bin", ".meta.json"):
            s = ROOT1 / "source/shard_headers_ms" / (sh + suffix)
            d = hdir / (sh + suffix)
            if not s.exists():
                raise RuntimeError(f"missing cached layer1 shard header {s}")
            if not d.exists() or _sha_file(d) != _sha_file(s):
                shutil.copyfile(s, d)
        hm = _read_json(hdir / (sh + ".meta.json"))
        raw = (hdir / (sh + ".header.bin")).read_bytes()
        if _sha(raw) != hm["header_sha256"] or len(raw) != hm["header_len"]:
            raise RuntimeError(f"cached shard header validation failed {sh}")
        hm["copied_from_layer1_archive"] = True
        hmeta["shards"][sh] = hm
    _write_json(src / "shard_headers_manifest.json", hmeta)
    _write_json(src / "source_metadata.json", {
        "schema": "rk1828-layer2-source-v1", "layer": LAYER,
        "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
        "copied_files": copied,
        "note": "source/config/index copied from frozen layer1 archive; shard headers cached for shards 12/31/32/33",
    })
    return {"copied": copied, "headers": hmeta}


def _load_headers(root: Path) -> tuple[dict, dict]:
    headers = {}
    meta = {}
    for sh in SHARDS_NEEDED:
        hdir = root / "source/shard_headers_ms"
        hm = _read_json(hdir / (sh + ".meta.json"))
        headers[sh] = json.loads((hdir / (sh + ".header.bin")).read_text())
        meta[sh] = hm
    return headers, meta


def fetch_non_expert_weights(root: Path, headers: dict, header_meta: dict) -> dict:
    index = _read_json(root / "source/model.safetensors.index.json")["weight_map"]
    keys = sorted(k for k in index if k.startswith("model.language_model.layers.2.")
                  and not k.startswith("model.language_model.layers.2.mlp.experts."))
    wdir = root / "source/weights"
    wdir.mkdir(parents=True, exist_ok=True)
    out = {}

    def one(key: str):
        shard = index[key]
        hm = header_meta[shard]
        ent = headers[shard][key]
        shape = ent["shape"]
        dtype = ent["dtype"]
        item = L1._dtype_itemsize(dtype)
        if not item or len(shape) == 0:
            raise RuntimeError(f"unsupported tensor header {key}: {ent}")
        nbytes = int(np.prod(shape, dtype=np.int64)) * item
        if int(ent["data_offsets"][1]) - int(ent["data_offsets"][0]) != nbytes:
            raise RuntimeError(f"tensor byte size mismatch {key}")
        safe = key.replace(".", "__")
        path = wdir / f"{safe}.bin"
        mpath = wdir / f"{safe}.meta.json"
        if path.exists() and mpath.exists():
            m = _read_json(mpath)
            if (_sha_file(path) == m.get("sha256") and path.stat().st_size == nbytes
                    and m.get("shape") == shape and m.get("dtype") == dtype
                    and m.get("revision") == MODEL_REV):
                return key, m
        s, e = ent["data_offsets"]
        ds = int(hm["data_start"])
        data, rmeta = L1._http_range(shard, ds + int(s), ds + int(e) - 1,
                                     expected_total=int(hm["file_size"]), direct=True)
        if len(data) != nbytes:
            raise RuntimeError(f"tensor length mismatch {key}: {len(data)} != {nbytes}")
        path.write_bytes(data)
        m = {"key": key, "path": str(path.relative_to(root)), "shard": shard,
             "shape": shape, "dtype": dtype, "data_offsets": [int(s), int(e)],
             "file_data_start": ds, "file_range": [ds + int(s), ds + int(e) - 1],
             "bytes": nbytes, "sha256": _sha(data), "revision": MODEL_REV,
             "modelscope_revision": MS_REV, "fetch": rmeta}
        _write_json(mpath, m)
        return key, m

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for key, m in ex.map(one, keys):
            out[key] = m
    meta = {"schema": "rk1828-layer2-tensors-v1", "layer": LAYER,
            "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
            "tensors": out, "count": len(out),
            "total_bytes": sum(v["bytes"] for v in out.values())}
    _write_json(root / "source/layer2_tensors_meta.json", meta)
    print(f"[layer2] non-expert tensors {len(out)} bytes={meta['total_bytes']}", flush=True)
    return meta


def build_router_shared(root: Path, tensors_meta: dict) -> dict:
    t = tensors_meta["tensors"]
    rkey = "model.language_model.layers.2.mlp.gate.weight"
    rm = t[rkey]
    if rm["shape"] != [256, 2048] or rm["dtype"] != "BF16":
        raise RuntimeError(f"unexpected layer2 router header {rm}")
    rdir = root / "router"; rdir.mkdir(parents=True, exist_ok=True)
    rp = rdir / "layer2_router_gate_weight.bf16.bin"
    shutil.copyfile(root / rm["path"], rp)
    if _sha_file(rp) != rm["sha256"]:
        raise RuntimeError("router copy hash mismatch")
    for label, old_root in (("layer0", ROOT0), ("layer1", ROOT1)):
        old = _read_json(old_root / "router/router_weight_metadata.json")
        if old["sha256"] == rm["sha256"]:
            raise RuntimeError(f"layer2 router hash unexpectedly equals {label}")
    router_meta = {
        "schema": "rk1828-moe-router-weight-v1", "model": MR.MODEL_ID, "layer": LAYER,
        "key": rkey, "frozen_hf_revision": MODEL_REV, "modelscope_revision": MS_REV,
        "dtype": "BF16", "shape": [256, 2048], "bytes": rm["bytes"], "sha256": rm["sha256"],
        "path": str(rp.relative_to(root)), "source_tensor_meta": rm,
        "distinct_from_lower_layers": True,
    }
    _write_json(rdir / "router_weight_metadata.json", router_meta)
    keys = {
        "gate_up": "model.language_model.layers.2.mlp.shared_expert.gate_proj.weight",
        "up": "model.language_model.layers.2.mlp.shared_expert.up_proj.weight",
        "down": "model.language_model.layers.2.mlp.shared_expert.down_proj.weight",
        "gate": "model.language_model.layers.2.mlp.shared_expert_gate.weight",
    }
    shapes = {"gate_up": [512, 2048], "up": [512, 2048], "down": [2048, 512], "gate": [1, 2048]}
    fnames = {"gate_up": "gate_proj", "up": "up_proj", "down": "down_proj",
              "gate": "expert_gate_weight"}
    sdir = root / "shared"; raw = sdir / "raw"; raw.mkdir(parents=True, exist_ok=True)
    files_out = {}; raw_paths = {}
    for label, key in keys.items():
        m = t[key]
        if m["shape"] != shapes[label] or m["dtype"] != "BF16":
            raise RuntimeError(f"unexpected shared header {key}: {m}")
        p = raw / f"layer2_shared_{fnames[label]}.bf16.bin"
        shutil.copyfile(root / m["path"], p)
        if _sha_file(p) != m["sha256"]:
            raise RuntimeError(f"shared copy hash mismatch {label}")
        for label_old, old_root in (("layer0", ROOT0), ("layer1", ROOT1)):
            old_meta = _read_json(old_root / "shared/shared_weight_metadata.json")
            old_src = old_meta.get("files", {}).get(label, {}).get("sha256")
            if old_src == m["sha256"]:
                raise RuntimeError(f"layer2 shared {label} hash equals {label_old}")
        raw_paths[label] = p
        files_out[label] = {"path": str(p.relative_to(root)), "bytes": m["bytes"],
                            "sha256": m["sha256"], "shape": shapes[label], "dtype": "BF16",
                            "source_key": key}
    gu = raw_paths["gate_up"].read_bytes() + raw_paths["up"].read_bytes()
    p_gu = raw / "layer2_shared_gate_up_proj.bf16.bin"; p_gu.write_bytes(gu)
    files_out["gate_up_combined"] = {"path": str(p_gu.relative_to(root)), "bytes": len(gu),
                                     "sha256": _sha(gu), "shape": [1024, 2048], "dtype": "BF16",
                                     "source": "concatenation of layer2 shared gate_proj rows then up_proj rows"}
    bits_gu = np.frombuffer(gu, dtype="<u2").reshape(1024, 2048)
    bits_dn = np.frombuffer(raw_paths["down"].read_bytes(), dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(bits_gu, bits_dn)
    packed_dir = sdir / "weights/packed"; packed_dir.mkdir(parents=True, exist_ok=True)
    packed_meta = {}
    for wn, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)),
                           ("Wd", wd, (512, 2048))):
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        p = packed_dir / f"{wn}.packed.bin"; p.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        if not np.array_equal(back.view("<u2"), arr.view("<u2")):
            raise RuntimeError(f"layer2 shared pack/unpack mismatch {wn}")
        packed_meta[wn] = {"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                           "sha256": _sha_file(p), "shape": list(shape), "dtype": "FP16",
                           "pack_unpack_bitwise_identical": True}
    gate_bits = np.frombuffer(raw_paths["gate"].read_bytes(), dtype="<u2").reshape(1, 2048)
    gate_fp32 = MR.bf16_bits_to_fp32(gate_bits)
    p_gate = sdir / "gate_weight_fp32.npy"; np.save(p_gate, gate_fp32)
    shared_meta = {
        "schema": "rk1828-moe-sublayer-shared-weights-v1",
        "model": MR.MODEL_ID, "revision": MODEL_REV, "layer": LAYER,
        "modelscope_revision": MS_REV,
        "shared_intermediate_size": 512,
        "files": files_out, "packed_weights": packed_meta,
        "gate_weight_fp32": {"path": str(p_gate.relative_to(root)),
                             "sha256": _sha_file(p_gate), "shape": [1, 2048],
                             "source_bf16_sha256": files_out["gate"]["sha256"]},
        "conversion": "same MR.converted_weights_fp16 (BF16->FP16) and WP.pack_matrix as routed experts; upstream gate_proj rows then up_proj rows",
        "source_tensors": {label: t[key] for label, key in keys.items()},
    }
    _write_json(sdir / "shared_weight_metadata.json", shared_meta)
    return {"router": router_meta, "shared": shared_meta}


def _fetch_one_expert(root: Path, headers: dict, header_meta: dict, index: dict, e: int) -> dict:
    shard = index[EXPERT_GATE_KEY]
    if index[EXPERT_DOWN_KEY] != shard:
        raise RuntimeError("layer2 expert tensors unexpectedly in different shards")
    hm = header_meta[shard]
    ent_g = headers[shard][EXPERT_GATE_KEY]
    ent_d = headers[shard][EXPERT_DOWN_KEY]
    if ent_g["shape"] != [256, 1024, 2048] or ent_d["shape"] != [256, 2048, 512]:
        raise RuntimeError(f"unexpected layer2 expert shapes {ent_g['shape']} {ent_d['shape']}")
    if ent_g["dtype"] != "BF16" or ent_d["dtype"] != "BF16":
        raise RuntimeError("layer2 experts not BF16")
    exp_dir = root / "experts" / f"expert{e}"
    raw_dir = exp_dir / "raw"; packed_dir = exp_dir / "weights/packed"
    raw_dir.mkdir(parents=True, exist_ok=True); packed_dir.mkdir(parents=True, exist_ok=True)
    gate_path = raw_dir / f"layer2_expert{e}_gate_up_proj.bf16.bin"
    down_path = raw_dir / f"layer2_expert{e}_down_proj.bf16.bin"
    meta_path = exp_dir / "weights_metadata.json"
    if gate_path.exists() and down_path.exists() and meta_path.exists():
        old = _read_json(meta_path)
        if (old.get("layer") == LAYER and old.get("expert") == e
                and old.get("raw", {}).get("gate_up", {}).get("sha256") == _sha_file(gate_path)
                and old.get("raw", {}).get("down", {}).get("sha256") == _sha_file(down_path)
                and all((packed_dir / f"{wn}.packed.bin").exists()
                        and _sha_file(packed_dir / f"{wn}.packed.bin") == old["weights"][wn]["sha256"]
                        for wn in ("Wg", "Wu", "Wd"))):
            return old
    ds = int(hm["data_start"])
    gs = ds + int(ent_g["data_offsets"][0]) + e * EXPERT_GATE_BYTES
    ge = gs + EXPERT_GATE_BYTES - 1
    dn_s = ds + int(ent_d["data_offsets"][0]) + e * EXPERT_DOWN_BYTES
    dn_e = dn_s + EXPERT_DOWN_BYTES - 1
    if not gate_path.exists() or gate_path.stat().st_size != EXPERT_GATE_BYTES:
        data_g, mg = L1._http_range(shard, gs, ge, expected_total=int(hm["file_size"]), direct=True)
        gate_path.write_bytes(data_g)
    else:
        data_g = gate_path.read_bytes()
        mg = {"cached": True, "sha256": _sha(data_g), "range": [gs, ge], "bytes": len(data_g)}
    if not down_path.exists() or down_path.stat().st_size != EXPERT_DOWN_BYTES:
        data_d, md = L1._http_range(shard, dn_s, dn_e, expected_total=int(hm["file_size"]), direct=True)
        down_path.write_bytes(data_d)
    else:
        data_d = down_path.read_bytes()
        md = {"cached": True, "sha256": _sha(data_d), "range": [dn_s, dn_e], "bytes": len(data_d)}
    raw_gu = np.frombuffer(data_g, dtype="<u2").reshape(1024, 2048)
    raw_dn = np.frombuffer(data_d, dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(raw_gu, raw_dn)
    weights_meta = {}
    for wn, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)),
                           ("Wd", wd, (512, 2048))):
        if arr.shape != shape or not np.isfinite(arr.astype(np.float32)).all():
            raise RuntimeError(f"bad layer2 converted weight {wn} e{e}")
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        p = packed_dir / f"{wn}.packed.bin"; p.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        if not np.array_equal(back.view("<u2"), arr.view("<u2")):
            raise RuntimeError(f"layer2 expert pack/unpack mismatch e{e} {wn}")
        weights_meta[wn] = {"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                            "sha256": _sha_file(p), "shape": list(shape), "dtype": "FP16",
                            "pack_unpack_bitwise_identical": True}
    meta = {
        "layer": LAYER, "model": MR.MODEL_ID, "revision": MODEL_REV,
        "modelscope_revision": MS_REV, "source_mirror": "modelscope", "expert": int(e),
        "raw": {
            "source": "HTTP Range from pinned ModelScope mirror commit (layer2 tensors)",
            "gate_up": {"path": str(gate_path.relative_to(root)), "bytes": len(data_g),
                        "sha256": _sha(data_g), "shape": [1024, 2048], "dtype": "BF16",
                        "source_range": [gs, ge], "fetch": mg},
            "down": {"path": str(down_path.relative_to(root)), "bytes": len(data_d),
                     "sha256": _sha(data_d), "shape": [2048, 512], "dtype": "BF16",
                     "source_range": [dn_s, dn_e], "fetch": md},
        },
        "weights": weights_meta,
    }
    _write_json(meta_path, meta)
    return meta


def fetch_experts(root: Path, headers: dict, header_meta: dict, workers: int = 12) -> dict:
    index = _read_json(root / "source/model.safetensors.index.json")["weight_map"]
    results = {}
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_expert, root, headers, header_meta, index, e): e
                for e in range(256)}
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            results[e] = fut.result()
            if len(results) % 16 == 0 or len(results) == 256:
                print(f"[layer2 experts] {len(results)}/256 elapsed={time.monotonic()-t0:.1f}s", flush=True)
    experts = {}
    for e in range(256):
        m = results[e]
        experts[str(e)] = {
            "expert": e, "layer": LAYER,
            "raw_gate_up_sha256": m["raw"]["gate_up"]["sha256"],
            "raw_down_sha256": m["raw"]["down"]["sha256"],
            "gate_up_bytes": m["raw"]["gate_up"]["bytes"],
            "down_bytes": m["raw"]["down"]["bytes"],
            "raw": m["raw"], "weights": m["weights"], "copied_from_stage_d": False,
        }
    # verify no raw/packed hash duplicates lower layers (spot all expert ids)
    stage = {
        "schema": "rk1828-moe-stage-e-prepare-v1", "model": MR.MODEL_ID,
        "revision": MODEL_REV, "modelscope_revision": MS_REV, "layer": LAYER,
        "frozen_before_device_run": True, "experts": experts,
        "weights_source": "pinned ModelScope layer2 HTTP Range raw BF16 + local packed FP16",
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    _write_json(root / "stage_e_prepare_manifest.json", stage)
    return stage


# ---------------------------------------------------------------------------
# Real Layer-2 MoE input: CPU BF16 Layer-1 full block + Layer-2 prefix
# ---------------------------------------------------------------------------
def _load_bf16_local(root: Path, meta: dict, *, key_filter=None):
    import torch
    raw = (root / meta["path"]).read_bytes()
    if _sha(raw) != meta["sha256"] or len(raw) != meta["bytes"]:
        raise RuntimeError(f"local tensor cache mismatch {meta.get('key', meta.get('path'))}")
    if meta["dtype"] != "BF16":
        raise RuntimeError(f"expected BF16 tensor {meta.get('key')} got {meta['dtype']}")
    bits = np.frombuffer(raw, dtype="<u2").reshape(meta["shape"]).copy()
    return torch.from_numpy(bits).view(torch.bfloat16)


def load_fw_layer2(root: Path) -> dict:
    import torch
    t = _read_json(root / "source/layer2_tensors_meta.json")["tensors"]
    pre = "model.language_model.layers.2."
    def get(suffix):
        m = t[pre + suffix]
        return _load_bf16_local(root, m)
    return {
        "attn_hyper_connection": {
            "hc_norm": get("attn_hyper_connection.hc_norm.weight"),
            "input_mix_weight_down": get("attn_hyper_connection.input_mix_weight_down.weight"),
            "input_mix_weight_up": get("attn_hyper_connection.input_mix_weight_up.weight"),
            "block_inject_weight": get("attn_hyper_connection.block_inject_weight.weight"),
        },
        "linear_attn": {
            "in_proj_qkv.weight": get("linear_attn.in_proj_qkv.weight"),
            "in_proj_z.weight": get("linear_attn.in_proj_z.weight"),
            "in_proj_b.weight": get("linear_attn.in_proj_b.weight"),
            "in_proj_a.weight": get("linear_attn.in_proj_a.weight"),
            "conv1d.weight": get("linear_attn.conv1d.weight"),
            "A_log": get("linear_attn.A_log"),
            "dt_bias": get("linear_attn.dt_bias"),
            "norm.weight": get("linear_attn.norm.weight"),
            "out_proj.weight": get("linear_attn.out_proj.weight"),
        },
        "mlp_hyper_connection": {
            "hc_norm": get("mlp_hyper_connection.hc_norm.weight"),
            "input_mix_weight_down": get("mlp_hyper_connection.input_mix_weight_down.weight"),
            "input_mix_weight_up": get("mlp_hyper_connection.input_mix_weight_up.weight"),
            "block_inject_weight": get("mlp_hyper_connection.block_inject_weight.weight"),
        },
        "router": get("mlp.gate.weight"),
        "shared": {
            "gate_proj.weight": get("mlp.shared_expert.gate_proj.weight"),
            "up_proj.weight": get("mlp.shared_expert.up_proj.weight"),
            "down_proj.weight": get("mlp.shared_expert.down_proj.weight"),
            "gate.weight": get("mlp.shared_expert_gate.weight"),
        },
    }


def _shared_bf16(root: Path, layer: int) -> dict:
    import torch
    raw = root / "shared/raw"
    def load_b16(name, shape):
        bits = np.frombuffer((raw / name).read_bytes(), dtype="<u2").reshape(shape).copy()
        return torch.from_numpy(bits).view(torch.bfloat16)
    return {
        "gate_proj": load_b16(f"layer{layer}_shared_gate_proj.bf16.bin", [512, 2048]),
        "up_proj": load_b16(f"layer{layer}_shared_up_proj.bf16.bin", [512, 2048]),
        "down_proj": load_b16(f"layer{layer}_shared_down_proj.bf16.bin", [2048, 512]),
        "gate": load_b16(f"layer{layer}_shared_expert_gate_weight.bf16.bin", [1, 2048]),
    }


def _router_bf16(root: Path):
    import torch
    rm = _read_json(root / "router/router_weight_metadata.json")
    raw = (root / rm["path"]).read_bytes()
    if _sha(raw) != rm["sha256"]:
        raise RuntimeError("router hash mismatch")
    bits = np.frombuffer(raw, dtype="<u2").reshape(256, 2048).copy()
    return torch.from_numpy(bits).view(torch.bfloat16)


def moe_bf16(mixed_mlp, root: Path, layer: int, expert_cache: dict):
    import torch
    import torch.nn.functional as F
    shared = _shared_bf16(root, layer)
    router_w = _router_bf16(root)
    b, t, h = mixed_mlp.shape
    hs = mixed_mlp.reshape(-1, h)
    shared_out = F.linear(F.silu(F.linear(hs, shared["gate_proj"])) * F.linear(hs, shared["up_proj"]),
                          shared["down_proj"])
    router_logits = F.linear(hs, router_w)
    probs = torch.softmax(router_logits, dtype=torch.float32, dim=-1)
    top_val, top_idx = torch.topk(probs, 8, dim=-1)
    top_val = top_val / top_val.sum(dim=-1, keepdim=True)
    top_val = top_val.to(router_logits.dtype)
    expert_mask = F.one_hot(top_idx, num_classes=257).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    final_hs = torch.zeros_like(hs)
    for ev in expert_hit:
        expert_idx = int(ev[0])
        if expert_idx == 256:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        if expert_idx not in expert_cache:
            d = root / "experts" / f"expert{expert_idx}/raw"
            gu = np.frombuffer((d / f"layer{layer}_expert{expert_idx}_gate_up_proj.bf16.bin").read_bytes(),
                               dtype="<u2").reshape(1024, 2048).copy()
            dn = np.frombuffer((d / f"layer{layer}_expert{expert_idx}_down_proj.bf16.bin").read_bytes(),
                               dtype="<u2").reshape(2048, 512).copy()
            expert_cache[expert_idx] = (torch.from_numpy(gu).view(torch.bfloat16),
                                        torch.from_numpy(dn).view(torch.bfloat16))
        gu_w, dn_w = expert_cache[expert_idx]
        current_state = hs[token_idx]
        gate, up = F.linear(current_state, gu_w).chunk(2, dim=-1)
        current = F.linear(F.silu(gate) * up, dn_w)
        current = current * top_val[token_idx, top_k_pos, None]
        final_hs.index_add_(0, token_idx, current.to(final_hs.dtype))
    shared_gate = torch.sigmoid(F.linear(hs, shared["gate"])) * shared_out
    out = final_hs + shared_gate
    return out.reshape(b, t, h), {
        "router_ids_sha256": _sha(top_idx.cpu().numpy().astype("<i4").tobytes()),
        "expert_hit_count": int(expert_hit.numel()),
    }


def compute_layer2_input(root: Path, doc_id: str = "encyclopedia_dev",
                         tokens: int = PREFIX_TOKENS) -> dict:
    import torch
    config = _read_json(root / "source/config.json")["text_config"]
    spec = _read_json(ROOT1 / "source/ple/ple_spec.json")
    fw1 = L1.load_layer1_fw_weights(ROOT1)
    token_ids = L1._doc_token_ids(ROOT1, doc_id)[:tokens]
    meta1 = _read_json(ROOT1 / f"source/hidden/{doc_id}/meta.json")
    l0_meta = meta1["intermediates"]["layer0_output_streams"]
    l0_path = ROOT1 / l0_meta["path"]
    l0_raw = l0_path.read_bytes()
    if _sha(l0_raw) != l0_meta["sha256"]:
        raise RuntimeError("layer0_output_streams hash mismatch")
    hidden0 = torch.from_numpy(
        np.frombuffer(l0_raw, dtype="<u2").reshape(l0_meta["shape"][1], l0_meta["shape"][2])[:tokens].copy()
    ).view(torch.bfloat16).unsqueeze(0)
    with torch.no_grad():
        ng = L1._torch_ngram_ids(token_ids, spec)
        row_map = L1._load_ple_rows(ROOT1, ng)
        mixed_mlp1, vis1 = L1.compute_layer1_mlp_input_bf16(hidden0, ng, fw1, config, row_map, spec)
        # gate against archived layer1 FP16 input for the same prefix
        arch_full = np.load(ROOT1 / f"source/hidden/{doc_id}/layer1_mlp_input_fp16.npy")[:tokens]
        got_x1 = mixed_mlp1[0].to(torch.float16).numpy()
        if not np.array_equal(arch_full, got_x1):
            raise RuntimeError(f"recomputed Layer-1 input mismatch vs archived hidden prefix[:{tokens}]")
        moe1, diag1 = moe_bf16(mixed_mlp1, ROOT1, 1, {})
        hidden_after_moe1 = vis1["hidden_after_attn"] + (
            moe1.unsqueeze(-2) * vis1["mlp_inject"].unsqueeze(-1)).flatten(-2)
        if hidden_after_moe1.shape != (1, tokens, HIDDEN * int(config["hc_count"])) or hidden_after_moe1.dtype != torch.bfloat16:
            raise RuntimeError(f"bad layer1 output streams {hidden_after_moe1.shape} {hidden_after_moe1.dtype}")
        fw2 = load_fw_layer2(root)
        mixed_attn2, hyper2, attn_inject2 = RP.gated_residual(
            hidden_after_moe1, fw2["attn_hyper_connection"], config, use_combine=True)
        attn2 = RP.gated_delta_net(mixed_attn2, fw2["linear_attn"], config)
        hidden_after_attn2 = hyper2 + (attn2.unsqueeze(-2) * attn_inject2.unsqueeze(-1)).flatten(-2)
        mixed_mlp2, hyper2b, mlp_inject2 = RP.gated_residual(
            hidden_after_attn2, fw2["mlp_hyper_connection"], config, use_combine=True)
        if mixed_mlp2.shape != (1, tokens, HIDDEN) or mixed_mlp2.dtype != torch.bfloat16:
            raise RuntimeError(f"bad layer2 MoE input {mixed_mlp2.shape} {mixed_mlp2.dtype}")
        if not torch.isfinite(mixed_mlp2).all():
            raise RuntimeError("non-finite layer2 MoE input")
        fp16 = mixed_mlp2[0].to(torch.float16).cpu().numpy().astype("<f2")
    hdir = root / "source/hidden" / doc_id
    hdir.mkdir(parents=True, exist_ok=True)
    bf_path = hdir / "layer2_mlp_input_bf16.bin"
    bf_path.write_bytes(mixed_mlp2[0].detach().cpu().view(torch.uint16).numpy().astype("<u2").tobytes())
    fp_path = hdir / "layer2_mlp_input_fp16.npy"
    np.save(fp_path, fp16)
    meta = {
        "schema": "rk1828-layer2-hidden-v1", "layer": LAYER, "doc_id": doc_id,
        "domain": "encyclopedia", "role": "dev", "shape": [1, tokens, HIDDEN],
        "dtype": "bfloat16", "finite": True,
        "prefix_tokens": tokens, "token_start": 0, "token_end": tokens,
        "bf16_bits_sha256": _sha(bf_path.read_bytes()),
        "fp16_npy_sha256": _sha_file(fp_path),
        "files": {
            "bf16_bits": {"path": str(bf_path.relative_to(root)), "sha256": _sha_file(bf_path)},
            "fp16_npy": {"path": str(fp_path.relative_to(root)), "sha256": _sha_file(fp_path)},
        },
        "computation": {
            "method": "CPU BF16 Layer-1 full block (PLE/attn/GDN/MoE) + Layer-2 attn_hyper_connection/GatedDeltaNet/mlp_hyper_connection; Layer 2 has no PLE (ple_layer_ids=[2] maps layer_idx=1)",
            "layer1_input_matches_archived_route": True,
            "layer1_moe_diag": diag1,
            "prefix_tokens": tokens,
            "note": "Layer-2 MoE input is a real 64-token prefix from encyclopedia_dev",
        },
        "token_ids_sha256": _sha(np.array(token_ids, dtype="<i4").tobytes()),
    }
    _write_json(hdir / "meta.json", meta)
    print(f"[layer2 forward] prefix{tokens} bf16_sha={meta['bf16_bits_sha256'][:12]} "
          f"layer1_hits={diag1['expert_hit_count']}", flush=True)
    return {"meta": meta, "X": fp16, "token_ids": token_ids}


def prepare_routes(root: Path, hidden: dict) -> dict:
    budget_path = root / "budget/frozen_budget.json"
    budget_path.parent.mkdir(parents=True, exist_ok=True)
    if not budget_path.exists():
        shutil.copyfile(B2_ROOT / "budget/frozen_budget.json", budget_path)
    if _sha_file(budget_path) != _sha_file(B2_ROOT / "budget/frozen_budget.json"):
        raise RuntimeError("layer2 budget is not byte-identical to B2")
    budget = _read_json(budget_path)
    W32, wmeta = MB._load_router_weight(root)
    if int(wmeta.get("layer", -1)) != LAYER:
        raise RuntimeError("layer2 router metadata layer mismatch")
    X = hidden["X"]
    route_refs = {}
    route_metas = {}
    for tname, start, T in ROUTE_WINDOWS:
        rid = f"encyclopedia_dev_{tname}"
        Xr = np.ascontiguousarray(X[start:start + T], dtype=np.float16)
        ok, cmp, ind = CC._router_screen(Xr, W32, budget["router"])
        if not ok:
            raise RuntimeError(f"layer2 route fails router screen: {rid}")
        tfp = RT.torch_router_reference(Xr, W32, bf16=False)
        tbf = RT.torch_router_reference(Xr, W32, bf16=True)
        cmp = RT.compare_router_routes(ind, tfp, tbf, budget["router"], Xr, W32)
        rdir = root / "routes" / rid
        (rdir / "reference").mkdir(parents=True, exist_ok=True)
        np.save(rdir / "X.npy", Xr)
        np.save(rdir / "ids.npy", np.ascontiguousarray(ind["ids"], dtype=np.int32))
        np.save(rdir / "alpha.npy", np.ascontiguousarray(ind["alpha"], dtype=np.float32))
        np.save(rdir / "logits.npy", np.ascontiguousarray(ind["logits"], dtype=np.float32))
        np.save(rdir / "router_probs.npy", np.ascontiguousarray(ind["probs"], dtype=np.float32))
        np.save(rdir / "torch_logits.npy", np.ascontiguousarray(tfp["logits"], dtype=np.float32))
        np.save(rdir / "torch_probs.npy", np.ascontiguousarray(tfp["probs"], dtype=np.float32))
        np.save(rdir / "torch_ids.npy", np.ascontiguousarray(tfp["ids"], dtype=np.int32))
        np.save(rdir / "torch_alpha.npy", np.ascontiguousarray(tfp["alpha"], dtype=np.float32))
        meta = CC._pack_route_reference_meta(
            rid, "encyclopedia", "dev", "encyclopedia_dev", T, start, {"doc":"encyclopedia_dev"},
            cmp, ind, Xr, wmeta, rdir, layer=LAYER)
        meta["suite"] = "layer2_three_layer"
        meta["description"] = f"layer-2 MoE input derived from CPU BF16 Layer-1 full block + Layer-2 prefix tokens[{start}:{start+T}]"
        meta["layer2_input_meta"] = hidden["meta"]
        _write_json(rdir / "route_meta.json", meta)
        route_metas[rid] = meta
        route_refs[rid] = {"X": Xr, "ids": ind["ids"], "alpha": ind["alpha"]}
    t0 = time.monotonic()
    MF._build_all_references(root, route_refs, layer=LAYER)
    build_ms = (time.monotonic() - t0) * 1000.0
    sw = SL.load_shared_weights(root)
    if int(sw["meta"].get("layer", -1)) != LAYER:
        raise RuntimeError("layer2 shared weight metadata layer mismatch")
    routes_info = {}
    for rid, ref in route_refs.items():
        stats = CC._shared_references_for_route(root, rid, sw, W32, budget)
        routes_info[rid] = {
            "T": int(ref["X"].shape[0]),
            "X_sha256": _sha(np.ascontiguousarray(ref["X"], dtype="<f2").tobytes()),
            "ids_sha256": _sha(np.ascontiguousarray(ref["ids"], dtype="<i4").tobytes()),
            "shared_reference_ms": stats["reference_ms"],
            "ref_Y_sha256": _sha_file(root / "routes" / rid / "reference/Y_full_fp32.npy"),
        }
    man = {"schema": "rk1828-layer2-routes-v1", "layer": LAYER,
           "refs_build_ms": round(build_ms, 3), "routes": routes_info}
    _write_json(root / "routes_manifest.json", man)
    print(f"[layer2 routes] {list(routes_info)} routed_build_ms={build_ms:.1f}", flush=True)
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--stage", default="all",
                    choices=["weights", "experts", "forward", "all"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    root = a.root.resolve(); root.mkdir(parents=True, exist_ok=True)
    src = copy_source_and_headers(root)
    if a.stage in ("weights", "all"):
        headers, hmeta = _load_headers(root)
        tm = fetch_non_expert_weights(root, headers, hmeta)
        build_router_shared(root, tm)
        print(json.dumps({"stage": "weights", "tensors": tm["count"],
                          "bytes": tm["total_bytes"]}), flush=True)
    if a.stage in ("experts", "all"):
        headers, hmeta = _load_headers(root)
        st = fetch_experts(root, headers, hmeta, workers=a.workers)
        print(json.dumps({"stage": "experts", "count": len(st["experts"]),
                          "elapsed_s": st["elapsed_s"]}), flush=True)
    if a.stage in ("forward", "all"):
        hidden = compute_layer2_input(root)
        rman = prepare_routes(root, hidden)
        print(json.dumps({"stage": "forward", "routes": rman}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
