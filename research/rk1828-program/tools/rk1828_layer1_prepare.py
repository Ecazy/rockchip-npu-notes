#!/usr/bin/env python3
"""Layer-1 offline preparation for Qwen4-35B-A3B (P1).

Builds a self-contained archive under
`results/2026-12-20-moe-layer1-validation/` with:
  * pinned source/config/tokenizer and safetensors headers;
  * layer-1 PLE metadata, checkpoint buffers and used-row Range cache;
  * layer-1 non-expert, router, shared-expert and 256 routed-expert weights;
  * layer-0 full BF16 forward -> layer-1 PLE/attention/hyper-connection -> MoE
    input hidden states and frozen routes/references (added in later helpers).

This module never reuses layer-0 expert/router/shared weights for layer 1.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_weight_pack as WP  # noqa: E402

ROOT_DEFAULT = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
LAYER0_ROOT = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
STAGE_A_SOURCE = WORKSPACE / "results/2026-12-19-moe-ep-A/source"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
MODEL_REV = MR.MODEL_REVISION
MS_REV = MF.MS_REV
MS_BASE = f"https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/{MS_REV}/"
HIDDEN = 2048
LAYER = 1
SHARD_COUNT = 33
SHARDS_NEEDED = [f"model-{i:05d}-of-00033.safetensors" for i in list(range(1, 13)) + [31, 32, 33]]
PLE_KEY_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
EXPERT_GATE_KEY = "model.language_model.layers.1.mlp.experts.gate_up_proj"
EXPERT_DOWN_KEY = "model.language_model.layers.1.mlp.experts.down_proj"
EXPERT_GATE_BYTES = 1024 * 2048 * 2
EXPERT_DOWN_BYTES = 2048 * 512 * 2
TOKEN_WINDOWS = [("T1", 0, 1), ("T8", 8, 8), ("T16", 16, 16), ("T32", 32, 32), ("T128", 384, 128)]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# HTTP Range with strict validation
# ---------------------------------------------------------------------------
_CR_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
_TLS = threading.local()
_CDN_LOCK = threading.Lock()
_CDN_CACHE: dict[str, tuple[str, float]] = {}


def _session():
    import requests
    s = getattr(_TLS, "session", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "curl/8.5.0"
        _TLS.session = s
    return s


def _parse_content_range(value: str) -> tuple[int, int, int]:
    m = _CR_RE.match(value or "")
    if not m:
        raise RuntimeError(f"bad Content-Range {value!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _check_range_response(resp, start: int, end: int, expected_total: int | None = None) -> bytes:
    status = int(getattr(resp, "status_code", 0))
    if status == 200:
        raise RuntimeError("server ignored Range (HTTP 200); refusing full-file read")
    if status != 206:
        raise RuntimeError(f"expected HTTP 206, got {status}")
    cr = resp.headers.get("Content-Range")
    rs, re_, total = _parse_content_range(cr)
    if rs != int(start) or re_ != int(end):
        raise RuntimeError(f"Content-Range {cr!r} != requested bytes {start}-{end}")
    if expected_total is not None and total != int(expected_total):
        raise RuntimeError(f"Content-Range total {total} != expected {expected_total}")
    data = resp.content
    want = int(end) - int(start) + 1
    if len(data) != want:
        raise RuntimeError(f"short/long Range body {len(data)} != {want}")
    return data


def _resolve_cdn(shard: str) -> str:
    """Resolve ModelScope redirect once per shard; cache the short-lived CDN URL."""
    now = time.time()
    with _CDN_LOCK:
        ent = _CDN_CACHE.get(shard)
        if ent and ent[1] > now + 60:
            return ent[0]
    url = MS_BASE + shard
    r = _session().get(url, headers={"Range": "bytes=0-7"}, allow_redirects=False, timeout=60)
    if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
        loc = r.headers["Location"]
    elif r.status_code == 206:
        loc = url
    else:
        raise RuntimeError(f"resolve CDN failed {shard}: HTTP {r.status_code}")
    with _CDN_LOCK:
        _CDN_CACHE[shard] = (loc, time.time() + 3000.0)
    return loc


def _http_range(shard: str, start: int, end: int, *, expected_total: int | None = None,
                direct: bool = True, attempts: int = 5) -> tuple[bytes, dict]:
    last = None
    for attempt in range(attempts):
        try:
            if direct:
                try:
                    url = _resolve_cdn(shard)
                except Exception:
                    url = MS_BASE + shard
            else:
                url = MS_BASE + shard
            r = _session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=180)
            if r.status_code in (401, 403) and direct:
                with _CDN_LOCK:
                    _CDN_CACHE.pop(shard, None)
                raise RuntimeError(f"CDN URL rejected HTTP {r.status_code}; refreshing")
            data = _check_range_response(r, start, end, expected_total)
            meta = {
                "shard": shard, "range": [int(start), int(end)], "status": int(r.status_code),
                "content_range": r.headers.get("Content-Range"),
                "content_length": r.headers.get("Content-Length"),
                "bytes": len(data), "sha256": _sha(data),
                "direct_cdn": bool(direct and url != MS_BASE + shard),
            }
            return data, meta
        except BaseException as exc:
            last = exc
            time.sleep(0.5 + attempt)
    raise RuntimeError(f"Range fetch failed {shard} [{start},{end}]: {last}")


def fetch_shard_header(root: Path, shard: str) -> tuple[dict, dict]:
    hdir = root / "source/shard_headers_ms"
    hdir.mkdir(parents=True, exist_ok=True)
    raw_path = hdir / (shard + ".header.bin")
    meta_path = hdir / (shard + ".meta.json")
    if raw_path.exists() and meta_path.exists():
        hm = _read_json(meta_path)
        raw = raw_path.read_bytes()
        if _sha(raw) == hm.get("header_sha256") and len(raw) == int(hm.get("header_len", -1)):
            return json.loads(raw), hm
    h8, m8 = _http_range(shard, 0, 7, direct=False)
    n = struct.unpack("<Q", h8)[0]
    if n <= 0 or n > 64 * 1024 * 1024:
        raise RuntimeError(f"unexpected header length {n} for {shard}")
    hb, mh = _http_range(shard, 8, 8 + n - 1, direct=False)
    total = _parse_content_range(mh["content_range"])[2]
    mu = _http_range(shard, 0, 7, direct=False)[0]
    if mu != h8:
        raise RuntimeError(f"unstable first 8 bytes for {shard}")
    raw_path.write_bytes(hb)
    hm = {
        "shard": shard, "url": MS_BASE + shard, "header_len": int(n),
        "data_start": int(8 + n), "file_size": int(total),
        "header_sha256": _sha(hb), "first8_sha256": _sha(h8),
        "first8_fetch": m8, "header_fetch": mh,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_json(meta_path, hm)
    return json.loads(hb), hm


def fetch_all_headers(root: Path) -> dict:
    headers = {}
    meta = {}
    for shard in SHARDS_NEEDED:
        h, hm = fetch_shard_header(root, shard)
        headers[shard] = h
        meta[shard] = hm
        # Cross-check against frozen layer-0 header caches where available.
        for old_dir in (LAYER0_ROOT / "source/shard_headers_ms",
                        STAGE_A_SOURCE / "shard_headers"):
            oldp = old_dir / (shard + ".header.bin")
            oldj = old_dir / (shard + ".header.json")
            if oldp.exists() and oldp.stat().st_size > 0:
                old = oldp.read_bytes()
                if old == (root / "source/shard_headers_ms" / (shard + ".header.bin")).read_bytes():
                    meta[shard].setdefault("matches_frozen_header_caches", []).append(str(oldp.relative_to(WORKSPACE)))
            elif oldj.exists():
                old = json.loads(oldj.read_text())
                if old and len(old) > 32 and json.dumps(old, sort_keys=True) == json.dumps(h, sort_keys=True):
                    meta[shard].setdefault("matches_frozen_header_caches", []).append(str(oldj.relative_to(WORKSPACE)))
    _write_json(root / "source/shard_headers_manifest.json",
                {"schema": "rk1828-layer1-shard-headers-v1", "layer": LAYER,
                 "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
                 "shards": meta})
    return {"headers": headers, "meta": meta}


def copy_pinned_source(root: Path) -> dict:
    src = root / "source"
    src.mkdir(parents=True, exist_ok=True)
    copied = {}
    for fn in ("config.json", "modeling_qwen4_moe.py", "modular_qwen4_moe.py",
               "configuration_qwen4_moe.py", "model.safetensors.index.json"):
        s = STAGE_A_SOURCE / fn
        if not s.exists():
            raise RuntimeError(f"missing frozen source file {s}")
        d = src / fn
        if not d.exists() or _sha_file(d) != _sha_file(s):
            shutil.copyfile(s, d)
        copied[fn] = {"path": str(d.relative_to(root)), "bytes": d.stat().st_size,
                      "sha256": _sha_file(d)}
    # tokenizer copied from frozen layer-0 archive; corpus provenance stays in layer-0 archive
    tok_src = LAYER0_ROOT / "source/tokenizer"
    tok_dst = src / "tokenizer"
    tok_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(tok_src.iterdir()):
        if p.is_file():
            d = tok_dst / p.name
            if not d.exists() or _sha_file(d) != _sha_file(p):
                shutil.copyfile(p, d)
    # source metadata / config text config
    config = _read_json(src / "config.json")["text_config"]
    if config["ple_layer_ids"] != [2] or config["num_hidden_layers"] != 40:
        raise RuntimeError(f"unexpected config ple/layers: {config['ple_layer_ids']}/{config['num_hidden_layers']}")
    if config["layer_types"][1] != "linear_attention":
        raise RuntimeError(f"layer 1 is not linear_attention: {config['layer_types'][1]}")
    meta = {
        "schema": "rk1828-layer1-source-v1", "layer": LAYER,
        "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
        "files": copied,
        "tokenizer_files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha_file(p)}
                            for p in sorted(tok_dst.iterdir()) if p.is_file()},
        "config_sha256": _sha_file(src / "config.json"),
        "upstream_contract": {
            "layer_type": config["layer_types"][1],
            "ple_layer_ids_one_indexed": config["ple_layer_ids"],
            "ple_layer_index_zero_based": config["ple_layer_ids"].index(LAYER + 1),
            "hc_count": config["hc_count"], "hidden_size": config["hidden_size"],
            "ngram_size": config["ngram_size"], "heads_per_ngram": config["heads_per_ngram"],
            "split_ngram_parts": config["split_ngram_parts"],
            "ple_embed_dim": config["ple_embed_dim"],
            "ple_conv_kernel_size": config["ple_conv_kernel_size"],
            "linear_conv_kernel_dim": config["linear_conv_kernel_dim"],
            "eos_token_id": config["eos_token_id"],
        },
    }
    _write_json(src / "source_metadata.json", meta)
    return meta


# ---------------------------------------------------------------------------
# Layer-1 non-expert tensors, router, shared weights
# ---------------------------------------------------------------------------
def _dtype_itemsize(dtype: str) -> int:
    return {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1,
            "BOOL": 1}.get(dtype, 0)


def layer1_non_expert_keys(headers: dict, index: dict) -> list[str]:
    keys = [k for k in index if k.startswith("model.language_model.layers.1.")
            and not k.startswith("model.language_model.layers.1.mlp.experts.")
            and ".ngram_embedding.shard_" not in k]
    return sorted(keys)


def fetch_non_expert_weights(root: Path, headers: dict, header_meta: dict) -> dict:
    index = _read_json(root / "source/model.safetensors.index.json")["weight_map"]
    keys = layer1_non_expert_keys(headers, index)
    wdir = root / "source/weights"
    wdir.mkdir(parents=True, exist_ok=True)
    out = {}

    def one(key: str) -> tuple[str, dict]:
        shard = index[key]
        hm = header_meta[shard]
        ent = headers[shard][key]
        shape = ent["shape"]
        dtype = ent["dtype"]
        item = _dtype_itemsize(dtype)
        if not item or len(shape) == 0:
            raise RuntimeError(f"unsupported tensor header {key}: {ent}")
        nbytes = int(np.prod(shape, dtype=np.int64)) * item
        if int(ent["data_offsets"][1]) - int(ent["data_offsets"][0]) != nbytes:
            raise RuntimeError(f"tensor byte size mismatch {key}: {ent}")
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
        data_start = int(hm["data_start"])
        abs_s, abs_e = data_start + int(s), data_start + int(e) - 1
        data, rmeta = _http_range(shard, abs_s, abs_e, expected_total=int(hm["file_size"]), direct=True)
        if len(data) != nbytes:
            raise RuntimeError(f"tensor length mismatch {key}: {len(data)} != {nbytes}")
        path.write_bytes(data)
        m = {
            "key": key, "path": str(path.relative_to(root)), "shard": shard,
            "shape": shape, "dtype": dtype, "data_offsets": [int(s), int(e)],
            "file_data_start": data_start, "file_range": [int(abs_s), int(abs_e)],
            "bytes": nbytes, "sha256": _sha(data), "revision": MODEL_REV,
            "modelscope_revision": MS_REV, "fetch": rmeta,
        }
        _write_json(mpath, m)
        return key, m

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for key, m in ex.map(one, keys):
            out[key] = m
    meta = {
        "schema": "rk1828-layer1-tensors-v1", "layer": LAYER,
        "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
        "tensors": out, "count": len(out),
        "total_bytes": sum(v["bytes"] for v in out.values()),
        "excluded_ngram_shards": 128,
    }
    _write_json(root / "source/layer1_tensors_meta.json", meta)
    return meta


def _load_u16_to_bf16(path: Path, shape: list[int]):
    import torch
    bits = np.frombuffer(path.read_bytes(), dtype="<u2").reshape(shape).copy()
    return torch.from_numpy(bits).view(torch.bfloat16)


def build_router_shared(root: Path, tensors_meta: dict) -> dict:
    import torch
    t = tensors_meta["tensors"]
    # router
    rkey = "model.language_model.layers.1.mlp.gate.weight"
    rm = t[rkey]
    if rm["shape"] != [256, 2048] or rm["dtype"] != "BF16":
        raise RuntimeError(f"unexpected layer1 router header {rm}")
    rdir = root / "router"
    rdir.mkdir(parents=True, exist_ok=True)
    rp = rdir / "layer1_router_gate_weight.bf16.bin"
    shutil.copyfile(root / rm["path"], rp)
    if _sha_file(rp) != rm["sha256"]:
        raise RuntimeError("router copy hash mismatch")
    router_meta = {
        "schema": "rk1828-moe-router-weight-v1", "model": MR.MODEL_ID, "layer": LAYER,
        "key": rkey, "frozen_hf_revision": MODEL_REV, "modelscope_revision": MS_REV,
        "dtype": "BF16", "shape": [256, 2048], "bytes": rm["bytes"], "sha256": rm["sha256"],
        "path": str(rp.relative_to(root)),
        "source_tensor_meta": rm,
        "distinct_from_layer0": True,
    }
    layer0_r = _read_json(LAYER0_ROOT / "router/router_weight_metadata.json")
    if router_meta["sha256"] == layer0_r["sha256"]:
        raise RuntimeError("layer1 router hash unexpectedly equals layer0")
    _write_json(rdir / "router_weight_metadata.json", router_meta)

    # shared expert raw files
    keys = {
        "gate_up": "model.language_model.layers.1.mlp.shared_expert.gate_proj.weight",
        "up": "model.language_model.layers.1.mlp.shared_expert.up_proj.weight",
        "down": "model.language_model.layers.1.mlp.shared_expert.down_proj.weight",
        "gate": "model.language_model.layers.1.mlp.shared_expert_gate.weight",
    }
    shapes = {"gate_up": [512, 2048], "up": [512, 2048], "down": [2048, 512], "gate": [1, 2048]}
    fnames = {"gate_up": "gate_proj", "up": "up_proj", "down": "down_proj",
              "gate": "expert_gate_weight"}
    sdir = root / "shared"
    raw = sdir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files_out = {}
    raw_paths = {}
    for label, key in keys.items():
        m = t[key]
        if m["shape"] != shapes[label] or m["dtype"] != "BF16":
            raise RuntimeError(f"unexpected shared header {key}: {m}")
        p = raw / f"layer1_shared_{fnames[label]}.bf16.bin"
        shutil.copyfile(root / m["path"], p)
        if _sha_file(p) != m["sha256"]:
            raise RuntimeError(f"shared copy hash mismatch {label}")
        raw_paths[label] = p
        files_out[label] = {"path": str(p.relative_to(root)), "bytes": m["bytes"],
                            "sha256": m["sha256"], "shape": shapes[label], "dtype": "BF16",
                            "source_key": key}
    gu = raw_paths["gate_up"].read_bytes() + raw_paths["up"].read_bytes()
    p_gu = raw / "layer1_shared_gate_up_proj.bf16.bin"
    p_gu.write_bytes(gu)
    files_out["gate_up_combined"] = {
        "path": str(p_gu.relative_to(root)), "bytes": len(gu), "sha256": _sha(gu),
        "shape": [1024, 2048], "dtype": "BF16",
        "source": "concatenation of layer1 shared gate_proj rows then up_proj rows",
    }
    bits_gu = np.frombuffer(gu, dtype="<u2").reshape(1024, 2048)
    bits_dn = np.frombuffer(raw_paths["down"].read_bytes(), dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(bits_gu, bits_dn)
    packed_dir = sdir / "weights/packed"
    packed_dir.mkdir(parents=True, exist_ok=True)
    packed_meta = {}
    for wn, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)), ("Wd", wd, (512, 2048))):
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        p = packed_dir / f"{wn}.packed.bin"
        p.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        if not np.array_equal(back.view("<u2"), arr.view("<u2")):
            raise RuntimeError(f"layer1 shared pack/unpack mismatch {wn}")
        packed_meta[wn] = {"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                           "sha256": _sha_file(p), "shape": list(shape), "dtype": "FP16",
                           "pack_unpack_bitwise_identical": True}
    gate_bits = np.frombuffer(raw_paths["gate"].read_bytes(), dtype="<u2").reshape(1, 2048)
    gate_fp32 = MR.bf16_bits_to_fp32(gate_bits)
    p_gate = sdir / "gate_weight_fp32.npy"
    np.save(p_gate, gate_fp32)
    shared_meta = {
        "schema": "rk1828-moe-sublayer-shared-weights-v1",
        "model": MR.MODEL_ID, "revision": MODEL_REV, "layer": LAYER,
        "modelscope_revision": MS_REV,
        "shared_intermediate_size": 512,
        "files": files_out,
        "packed_weights": packed_meta,
        "gate_weight_fp32": {"path": str(p_gate.relative_to(root)), "sha256": _sha_file(p_gate),
                             "shape": [1, 2048], "source_bf16_sha256": files_out["gate"]["sha256"]},
        "conversion": "same MR.converted_weights_fp16 (BF16->FP16) and WP.pack_matrix as routed experts; upstream gate_proj rows then up_proj rows",
        "source_tensors": {label: t[key] for label, key in keys.items()},
    }
    _write_json(sdir / "shared_weight_metadata.json", shared_meta)
    return {"router": router_meta, "shared": shared_meta}


# ---------------------------------------------------------------------------
# Layer-1 256 routed experts
# ---------------------------------------------------------------------------
def _fetch_one_layer1_expert(root: Path, headers: dict, header_meta: dict, index: dict, e: int) -> dict:
    shard = index[EXPERT_GATE_KEY]
    if index[EXPERT_DOWN_KEY] != shard:
        raise RuntimeError("layer1 expert tensors unexpectedly in different shards")
    hm = header_meta[shard]
    ent_g = headers[shard][EXPERT_GATE_KEY]
    ent_d = headers[shard][EXPERT_DOWN_KEY]
    if ent_g["shape"] != [256, 1024, 2048] or ent_d["shape"] != [256, 2048, 512]:
        raise RuntimeError(f"unexpected layer1 expert shapes {ent_g['shape']} {ent_d['shape']}")
    if ent_g["dtype"] != "BF16" or ent_d["dtype"] != "BF16":
        raise RuntimeError("layer1 experts not BF16")
    exp_dir = root / "experts" / f"expert{e}"
    raw_dir = exp_dir / "raw"
    packed_dir = exp_dir / "weights/packed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    packed_dir.mkdir(parents=True, exist_ok=True)
    gate_path = raw_dir / f"layer1_expert{e}_gate_up_proj.bf16.bin"
    down_path = raw_dir / f"layer1_expert{e}_down_proj.bf16.bin"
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
        data_g, mg = _http_range(shard, gs, ge, expected_total=int(hm["file_size"]), direct=True)
        gate_path.write_bytes(data_g)
    else:
        data_g = gate_path.read_bytes()
        mg = {"cached": True, "sha256": _sha(data_g), "range": [gs, ge], "bytes": len(data_g)}
    if not down_path.exists() or down_path.stat().st_size != EXPERT_DOWN_BYTES:
        data_d, md = _http_range(shard, dn_s, dn_e, expected_total=int(hm["file_size"]), direct=True)
        down_path.write_bytes(data_d)
    else:
        data_d = down_path.read_bytes()
        md = {"cached": True, "sha256": _sha(data_d), "range": [dn_s, dn_e], "bytes": len(data_d)}
    raw_gu = np.frombuffer(data_g, dtype="<u2").reshape(1024, 2048)
    raw_dn = np.frombuffer(data_d, dtype="<u2").reshape(2048, 512)
    wg, wu, wd = MR.converted_weights_fp16(raw_gu, raw_dn)
    weights_meta = {}
    for wn, arr, shape in (("Wg", wg, (2048, 512)), ("Wu", wu, (2048, 512)), ("Wd", wd, (512, 2048))):
        if arr.shape != shape or not np.isfinite(arr.astype(np.float32)).all():
            raise RuntimeError(f"bad layer1 converted weight {wn} e{e}")
        packed = np.ascontiguousarray(WP.pack_matrix(arr), dtype="<f2")
        p = packed_dir / f"{wn}.packed.bin"
        p.write_bytes(packed.tobytes())
        back = WP.unpack_matrix(np.frombuffer(packed.tobytes(), dtype="<f2"), shape[0], shape[1])
        if not np.array_equal(back.view("<u2"), arr.view("<u2")):
            raise RuntimeError(f"layer1 expert pack/unpack mismatch e{e} {wn}")
        weights_meta[wn] = {"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
                            "sha256": _sha_file(p), "shape": list(shape), "dtype": "FP16",
                            "pack_unpack_bitwise_identical": True}
    meta = {
        "layer": LAYER, "model": MR.MODEL_ID, "revision": MODEL_REV,
        "modelscope_revision": MS_REV, "source_mirror": "modelscope",
        "expert": int(e),
        "raw": {
            "source": "HTTP Range from pinned ModelScope mirror commit (layer1 tensors)",
            "gate_up": {"path": str(gate_path.relative_to(root)), "bytes": len(data_g),
                        "sha256": _sha(data_g), "shape": [1024, 2048], "dtype": "BF16",
                        "source_range": [gs, ge], "fetch": mg},
            "down": {"path": str(down_path.relative_to(root)), "bytes": len(data_d),
                     "sha256": _sha(data_d), "shape": [2048, 512], "dtype": "BF16",
                     "source_range": [dn_s, dn_e], "fetch": md},
        },
        "weights": weights_meta,
    }
    if meta["raw"]["gate_up"]["sha256"] == "":
        raise RuntimeError("empty hash")
    _write_json(meta_path, meta)
    return meta


def fetch_layer1_experts(root: Path, headers: dict, header_meta: dict, *, workers: int = 12) -> dict:
    index = _read_json(root / "source/model.safetensors.index.json")["weight_map"]
    results = {}
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_layer1_expert, root, headers, header_meta, index, e): e
                for e in range(256)}
        for fut in concurrent.futures.as_completed(futs):
            e = futs[fut]
            results[e] = fut.result()
            if len(results) % 16 == 0 or len(results) == 256:
                print(f"[layer1 experts] {len(results)}/256 elapsed={time.monotonic()-t0:.1f}s", flush=True)
    experts = {}
    for e in range(256):
        m = results[e]
        experts[str(e)] = {
            "expert": e, "layer": LAYER,
            "raw_gate_up_sha256": m["raw"]["gate_up"]["sha256"],
            "raw_down_sha256": m["raw"]["down"]["sha256"],
            "gate_up_bytes": m["raw"]["gate_up"]["bytes"],
            "down_bytes": m["raw"]["down"]["bytes"],
            "raw": m["raw"], "weights": m["weights"],
            "copied_from_stage_d": False,
        }
    stage = {
        "schema": "rk1828-moe-stage-e-prepare-v1", "model": MR.MODEL_ID,
        "revision": MODEL_REV, "modelscope_revision": MS_REV, "layer": LAYER,
        "frozen_before_device_run": True,
        "experts": experts,
        "weights_source": "pinned ModelScope layer1 HTTP Range raw BF16 + local packed FP16",
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    _write_json(root / "stage_e_prepare_manifest.json", stage)
    return stage


# ---------------------------------------------------------------------------
# PLE math / buffers / row cache
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + SPLITMIX_GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * SPLITMIX_M1) & MASK64
    value = ((value ^ (value >> 27)) * SPLITMIX_M2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for d in range(3, math.isqrt(value) + 1, 2):
        if value % d == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def build_ple_spec(config: dict) -> dict:
    ngram_size = int(config["ngram_size"])
    heads_per_ngram = int(config["heads_per_ngram"])
    ple_embed_dim = int(config["ple_embed_dim"])
    ple_layer_index = int(config["ple_layer_ids"].index(LAYER + 1))
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    if ple_embed_dim % ngram_heads:
        raise RuntimeError("ple_embed_dim not divisible by ngram_heads")
    head_dim = ple_embed_dim // ngram_heads
    unigram = int(config["vocab_size"])
    max_long = (1 << 63) - 1
    mult_max = max_long // max(unigram, 1)
    half = max(1, mult_max // 2)
    base_seed = int(config.get("seed", 1234)) + PRIME_1 * ple_layer_index
    multipliers = []
    for i in range(ngram_size):
        value = (base_seed + SPLITMIX_GAMMA * (i + 1)) & MASK64
        multipliers.append(2 * (_splitmix64(value) % half) + 1)
    vocab_sizes = []
    offsets = []
    total = 0
    for h in range(ngram_heads):
        gh = ple_layer_index * ngram_heads + h
        sz = _find_nth_prime_after(int(config["ngram_vocab_size_base"]) - 1, gh + 1)
        vocab_sizes.append(sz)
        offsets.append(total)
        total += sz
    div = int(config["make_ngram_vocab_size_divisible_by"])
    padded = int(math.ceil(total / div) * div)
    parts = int(config["split_ngram_parts"])
    if padded % parts:
        raise RuntimeError(f"padded vocab {padded} not divisible by split parts {parts}")
    return {
        "layer": LAYER, "ple_layer_index": ple_layer_index,
        "ngram_size": ngram_size, "heads_per_ngram": heads_per_ngram,
        "ngram_heads": ngram_heads, "ple_embed_dim": ple_embed_dim, "head_dim": head_dim,
        "unigram_vocab_size": unigram, "eos_token_id": int(config["eos_token_id"]),
        "layer_multipliers_formula": multipliers,
        "head_vocab_sizes_formula": vocab_sizes,
        "head_offsets_formula": offsets,
        "total_vocab_size": total, "padded_vocab_size": padded,
        "split_ngram_parts": parts, "rows_per_shard": padded // parts,
        "padded_tail_rows": padded - total,
        "row_bytes": head_dim * 2,
        "range_fetch_policy": "shard_i covers concatenated runtime embedding rows [i*rows_per_shard, (i+1)*rows_per_shard); physical tensor data_offsets in the pinned shard header locate each row; adjacent requested rows merged; every response validated HTTP 206 + exact Content-Range + length + dtype/shape + SHA256",
    }


def load_checkpoint_buffer(path: Path, meta: dict, expected: list[int], name: str):
    p = Path(path)
    raw = p.read_bytes()
    if _sha(raw) != meta["sha256"] or len(raw) != meta["bytes"]:
        raise RuntimeError(f"bad PLE buffer file {name}")
    dt = meta["dtype"]
    if dt in ("I64", "INT64"):
        arr = np.frombuffer(raw, dtype="<i8").astype(np.int64)
    elif dt == "I32":
        arr = np.frombuffer(raw, dtype="<i4").astype(np.int64)
    elif dt == "F32":
        arr = np.frombuffer(raw, dtype="<f4").astype(np.int64)
    else:
        raise RuntimeError(f"unsupported PLE buffer dtype {name} {dt}")
    if list(arr.shape) != [len(expected)]:
        raise RuntimeError(f"PLE buffer shape mismatch {name}: {arr.shape} vs {len(expected)}")
    if arr.tolist() != expected:
        raise RuntimeError(f"PLE buffer value mismatch {name}: {arr.tolist()} != {expected}")
    return {"path": str(p), "bytes": len(raw), "sha256": _sha(raw), "dtype": dt,
            "shape": list(arr.shape), "value": arr.tolist(), "matches_formula": True}


def init_ple_spec_and_cache(root: Path, headers: dict, header_meta: dict, tensors_meta: dict) -> dict:
    config = _read_json(root / "source/config.json")["text_config"]
    spec = build_ple_spec(config)
    t = tensors_meta["tensors"]
    pref = "model.language_model.layers.1.ple.ple_embedding."
    b_off = t[pref + "ngram_heads_offsets"]
    b_sz = t[pref + "ngram_heads_vocab_sizes"]
    b_mul = t[pref + "layer_multipliers"]
    spec["checkpoint_buffers"] = {
        "ngram_heads_offsets": load_checkpoint_buffer(root / b_off["path"], b_off,
                                                       spec["head_offsets_formula"], "ngram_heads_offsets"),
        "ngram_heads_vocab_sizes": load_checkpoint_buffer(root / b_sz["path"], b_sz,
                                                           spec["head_vocab_sizes_formula"], "ngram_heads_vocab_sizes"),
        "layer_multipliers": load_checkpoint_buffer(root / b_mul["path"], b_mul,
                                                    spec["layer_multipliers_formula"], "layer_multipliers"),
    }
    # PLE shard headers
    index = _read_json(root / "source/model.safetensors.index.json")["weight_map"]
    shards = []
    for sid in range(128):
        key = f"{PLE_KEY_PREFIX}shard_{sid}.weight"
        if key not in index:
            raise RuntimeError(f"missing PLE shard key {key}")
        shard_file = index[key]
        ent = headers[shard_file][key]
        if ent["dtype"] != "BF16" or ent["shape"] != [spec["rows_per_shard"], spec["head_dim"]]:
            raise RuntimeError(f"unexpected PLE shard header {key}: {ent}")
        s, e = ent["data_offsets"]
        if int(e) - int(s) != spec["rows_per_shard"] * spec["row_bytes"]:
            raise RuntimeError(f"PLE shard byte size mismatch {key}")
        hm = header_meta[shard_file]
        shards.append({
            "shard_id": sid, "key": key, "file": shard_file,
            "file_data_start": int(hm["data_start"]), "file_size": int(hm["file_size"]),
            "data_offsets": [int(s), int(e)],
            "row_file_start": int(hm["data_start"]) + int(s),
            "rows": spec["rows_per_shard"], "cols": spec["head_dim"],
            "dtype": "BF16", "row_bytes": spec["row_bytes"],
        })
    # Validate that all 128 shard tensors are unique and non-overlapping within physical files.
    by_file = defaultdict(list)
    for s in shards:
        by_file[s["file"]].append(s)
    for fn, items in by_file.items():
        ivs = sorted((x["data_offsets"][0], x["data_offsets"][1], x["shard_id"]) for x in items)
        for a, b in zip(ivs, ivs[1:]):
            if b[0] < a[1]:
                raise RuntimeError(f"PLE shard tensor overlap in {fn}: {a} vs {b}")
        if ivs[-1][1] > header_meta[fn]["file_size"]:
            raise RuntimeError(f"PLE tensor exceeds file size in {fn}")
    spec["shards"] = shards
    spec["physical_files"] = sorted(by_file)
    spec["physical_file_count"] = len(by_file)
    if len(by_file) != 11:
        raise RuntimeError(f"expected 11 physical PLE files, got {len(by_file)}")
    pdir = root / "source/ple"
    pdir.mkdir(parents=True, exist_ok=True)
    db_path = pdir / "ple_row_cache.sqlite"
    con = sqlite3.connect(str(db_path))
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS rows (ngram_id INTEGER PRIMARY KEY, shard_id INTEGER, "
                "row_in_shard INTEGER, sha256 TEXT, data BLOB)")
    want = {"layer": str(LAYER), "revision": MODEL_REV, "modelscope_revision": MS_REV,
            "padded_vocab_size": str(spec["padded_vocab_size"]),
            "rows_per_shard": str(spec["rows_per_shard"]), "shard_files_sha256": _sha(json.dumps(
                [[s["shard_id"], s["key"], s["file"], s["data_offsets"], s["row_file_start"]]
                 for s in shards], sort_keys=True).encode())}
    for k, v in want.items():
        con.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, v))
    con.commit()
    con.close()
    spec["row_cache_path"] = str(db_path.relative_to(root))
    spec["row_cache_key_fields"] = want
    _write_json(pdir / "ple_spec.json", spec)
    return spec


def _torch_ngram_ids(token_ids: list[int], spec: dict):
    import torch
    eos = int(spec["eos_token_id"])
    ngram_size = int(spec["ngram_size"])
    heads = int(spec["heads_per_ngram"])
    m = torch.tensor(spec["layer_multipliers_formula"], dtype=torch.long)
    sizes = torch.tensor(spec["head_vocab_sizes_formula"], dtype=torch.long)
    offsets = torch.tensor(spec["head_offsets_formula"], dtype=torch.long)
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    T = input_ids.shape[1]
    ctx = max(ngram_size - 1, 0)
    previous = input_ids.new_full((1, ctx), eos)
    history = torch.cat([previous, input_ids], dim=-1)

    def shift_right_ignore_eos(toks, shift):
        if shift == 0:
            return toks
        bs, seq_len = toks.shape
        positions = torch.arange(seq_len, dtype=torch.long)
        eos_positions = torch.where(toks == eos, positions, torch.full_like(positions, -1))
        prev_inc = torch.cummax(eos_positions, dim=1).values
        prev = torch.cat([eos_positions.new_full((bs, 1), -1), prev_inc[:, :-1]], dim=1)
        seg_start = prev + 1
        pos_in_seg = positions.unsqueeze(0) - seg_start
        src = positions - shift
        gather = src.clamp_min(0).unsqueeze(0).expand(bs, -1)
        shifted = toks.gather(dim=1, index=gather)
        valid = (pos_in_seg >= shift) & (src.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, toks.new_full((), eos))

    shifted = [shift_right_ignore_eos(history, s) for s in range(ngram_size)]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start = (ngram - 2) * heads
        end = start + heads
        mixed = shifted[0] * m[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * m[pos])
        hv = sizes[start:end]
        ho = offsets[start:end]
        nids = torch.remainder(mixed.unsqueeze(-1), hv.view(1, 1, -1)) + ho.view(1, 1, -1)
        blocks.append(nids)
    out = torch.cat(blocks, dim=-1)[:, -T:]
    return out[0].numpy().astype(np.int64)


def ngram_ids_independent(token_ids: list[int], spec: dict) -> np.ndarray:
    """Independent pure-Python signed-int64 implementation for cross-checking."""
    eos = int(spec["eos_token_id"])
    n = int(spec["ngram_size"])
    heads = int(spec["heads_per_ngram"])
    mult = [int(x) for x in spec["layer_multipliers_formula"]]
    sizes = [int(x) for x in spec["head_vocab_sizes_formula"]]
    offsets = [int(x) for x in spec["head_offsets_formula"]]
    history = [eos] * (n - 1) + [int(x) for x in token_ids]
    T = len(token_ids)
    L = len(history)

    def wrap_signed(v: int) -> int:
        v &= MASK64
        return v - (1 << 64) if v >= (1 << 63) else v

    def shift_seq(shift: int) -> list[int]:
        pos = list(range(L))
        eos_pos = [p if t == eos else -1 for p, t in zip(pos, history)]
        prev_inc = []
        cur = -1
        for x in eos_pos:
            cur = max(cur, x)
            prev_inc.append(cur)
        prev = [-1] + prev_inc[:-1]
        seg = [x + 1 for x in prev]
        out = []
        for p in pos:
            src = p - shift
            valid = (p - seg[p] >= shift) and (src >= 0)
            out.append(history[max(src, 0)] if (shift == 0 or valid) else eos)
        # shift == 0 returns input unchanged
        if shift == 0:
            return list(history)
        return out

    shifted = [shift_seq(s) for s in range(n)]
    blocks = []
    for ngram in range(2, n + 1):
        start = (ngram - 2) * heads
        end = start + heads
        for t in range(L):
            mixed = wrap_signed(shifted[0][t] * mult[0])
            for pos in range(1, ngram):
                mixed = wrap_signed(shifted[pos][t] * mult[pos]) ^ mixed
            # signed xor result is still signed int64
            mixed = wrap_signed(mixed)
            row = []
            for h in range(start, end):
                row.append(mixed % sizes[h] + offsets[h])
            blocks.append(row)
    # blocks are ordered per ngram with L positions each; torch concatenates heads then keeps last T positions
    rows = []
    for t in range(L - T, L):
        row = []
        for ngram_idx in range(n - 1):
            row.extend(blocks[ngram_idx * L + t])
        rows.append(row)
    return np.asarray(rows, dtype=np.int64)


def _doc_token_ids(root: Path, doc_id: str) -> list[int]:
    prep = _read_json(LAYER0_ROOT / "prepare_manifest.json")
    if not any(d["doc_id"] == doc_id for d in prep["docs"]):
        raise RuntimeError(f"missing doc {doc_id}")
    for d in prep["docs"]:
        if d["doc_id"] == doc_id:
            p = LAYER0_ROOT / d["files"]["token_ids"]["path"]
            if _sha_file(p) != d["files"]["token_ids"]["sha256"]:
                raise RuntimeError(f"token ids hash mismatch for {doc_id}")
            obj = _read_json(p)
            ids = obj["token_ids"]
            if len(ids) != 512:
                raise RuntimeError(f"unexpected token count {doc_id}: {len(ids)}")
            if _sha(struct.pack(f"<{len(ids)}I", *ids)) != d["token_ids_sha256"]:
                raise RuntimeError(f"token ids pack hash mismatch {doc_id}")
            return ids
    raise RuntimeError(doc_id)


def fetch_ple_rows_for_docs(root: Path, spec: dict, *, workers: int = 64,
                            limit_docs: list[str] | None = None) -> dict:
    prep0 = _read_json(LAYER0_ROOT / "prepare_manifest.json")
    docs = [d for d in prep0["docs"] if limit_docs is None or d["doc_id"] in limit_docs]
    pdir = root / "source/ple"
    ids_dir = pdir / "ngram_ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    doc_ng = {}
    for d in docs:
        did = d["doc_id"]
        tok = _doc_token_ids(root, did)
        t_ids = _torch_ngram_ids(tok, spec)
        ind = ngram_ids_independent(tok, spec)
        if not np.array_equal(t_ids, ind):
            raise RuntimeError(f"torch vs independent PLE ngram id mismatch {did}")
        p = ids_dir / f"{did}.npy"
        np.save(p, t_ids)
        doc_ng[did] = {
            "doc_id": did, "shape": list(t_ids.shape), "dtype": "int64",
            "path": str(p.relative_to(root)), "sha256": _sha_file(p),
            "min": int(t_ids.min()), "max": int(t_ids.max()),
            "unique_ids": int(np.unique(t_ids).size), "total_ids": int(t_ids.size),
            "independent_python_equal": True,
        }
    unique_ids = sorted({int(x) for arr in doc_ng.values() for x in np.load(root / arr["path"]).ravel()})
    # boundary rows are always fetched/verified, even if not used by these docs:
    # global first/last valid rows, tensor-shard boundaries, and physical-file transitions
    rows_per = int(spec["rows_per_shard"])
    total_vocab = int(spec["total_vocab_size"])
    boundary_set = {0, rows_per - 1, rows_per, total_vocab - 1}
    by_file = defaultdict(list)
    for sh in spec["shards"]:
        by_file[sh["file"]].append(int(sh["shard_id"]))
    file_order = sorted(by_file, key=lambda fn: min(by_file[fn]))
    for fn in file_order:
        sids = sorted(by_file[fn])
        boundary_set.add(sids[0] * rows_per)
        boundary_set.add((sids[-1] + 1) * rows_per - 1)
    boundary_ids = sorted(g for g in boundary_set if 0 <= g < total_vocab)
    wanted = sorted(set(unique_ids) | set(boundary_ids))
    db_path = root / spec["row_cache_path"]
    con = sqlite3.connect(str(db_path))
    existing = {int(r[0]) for r in con.execute("SELECT ngram_id FROM rows")}
    missing = [g for g in wanted if g not in existing]
    shard_map = {int(s["shard_id"]): s for s in spec["shards"]}
    by_shard = defaultdict(list)
    for g in missing:
        sid, row = divmod(int(g), rows_per)
        if sid >= len(spec["shards"]):
            raise RuntimeError(f"PLE id {g} maps to invalid shard {sid}")
        by_shard[sid].append(row)
    ranges_by_shard = {}
    total_ranges = 0
    merged_pairs = 0
    for sid, rows in sorted(by_shard.items()):
        rows = sorted(rows)
        ranges = []
        start = prev = rows[0]
        for r in rows[1:]:
            if r == prev + 1:
                prev = r
            else:
                ranges.append((start, prev))
                start = prev = r
        ranges.append((start, prev))
        ranges_by_shard[sid] = ranges
        total_ranges += len(ranges)
        merged_pairs += len(rows) - len(ranges)
    print(f"[ple] wanted={len(wanted)} existing={len(existing & set(wanted))} "
          f"missing={len(missing)} ranges={total_ranges} merged_pairs={merged_pairs}", flush=True)
    spec_lookup = {int(s["shard_id"]): s for s in spec["shards"]}
    # Resolve CDN URLs in parallel before row waves.
    shard_ids = sorted(ranges_by_shard)
    if shard_ids:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(shard_ids))) as ex:
            list(ex.map(_resolve_cdn, [spec_lookup[s]["file"] for s in shard_ids]))
    stats = {"requests": 0, "rows_fetched": 0, "bytes_received": 0, "ranges": 0,
             "retries": 0, "status_206": 0, "content_range_checked": 0,
             "length_checked": 0, "sha256_checked": 0}
    stats_lock = threading.Lock()
    t0 = time.monotonic()

    def fetch_shard(sid: int):
        s = spec_lookup[sid]
        rows_ranges = ranges_by_shard[sid]
        row_bytes = int(spec["row_bytes"])
        file = s["file"]
        base = int(s["row_file_start"])
        total_size = int(s["file_size"])
        local_stats = {"requests": 0, "rows": 0, "bytes": 0, "ranges": len(rows_ranges)}
        out = []
        for r0, r1 in rows_ranges:
            start = base + r0 * row_bytes
            end = base + (r1 + 1) * row_bytes - 1
            want_len = (r1 - r0 + 1) * row_bytes
            data, rmeta = _http_range(file, start, end, expected_total=total_size, direct=True)
            # _http_range already checks status 206/content-range/len; record row hashes
            local_stats["requests"] += 1
            local_stats["rows"] += (r1 - r0 + 1)
            local_stats["bytes"] += len(data)
            for rr in range(r0, r1 + 1):
                gid = sid * rows_per + rr
                blob = data[(rr - r0) * row_bytes:(rr - r0 + 1) * row_bytes]
                out.append((gid, sid, rr, _sha(blob), blob))
        return sid, out, local_stats

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, max(1, len(shard_ids)))) as ex:
        futs = {ex.submit(fetch_shard, sid): sid for sid in shard_ids}
        for fut in concurrent.futures.as_completed(futs):
            sid, rows_out, ls = fut.result()
            con.executemany("INSERT OR REPLACE INTO rows(ngram_id,shard_id,row_in_shard,sha256,data) "
                            "VALUES(?,?,?,?,?)", rows_out)
            con.commit()
            stats["requests"] += ls["requests"]; stats["rows_fetched"] += ls["rows"]
            stats["bytes_received"] += ls["bytes"]; stats["ranges"] += ls["ranges"]
            stats["status_206"] += ls["requests"]
            stats["content_range_checked"] += ls["requests"]
            stats["length_checked"] += ls["requests"]
            stats["sha256_checked"] += ls["rows"]
            print(f"[ple] shard {sid:3d} done rows={ls['rows']:4d} requests={ls['requests']:4d} "
                  f"total_rows={stats['rows_fetched']} elapsed={time.monotonic()-t0:.1f}s", flush=True)
    # boundary validation records
    boundary = []
    for gid in boundary_ids:
        row = con.execute("SELECT shard_id,row_in_shard,sha256,length(data) FROM rows WHERE ngram_id=?", (int(gid),)).fetchone()
        if row is None:
            raise RuntimeError(f"missing boundary PLE row {gid}")
        sid, rr, sha, nbytes = row
        s = spec_lookup[int(sid)]
        boundary.append({
            "ngram_id": int(gid), "shard_id": int(sid), "row_in_shard": int(rr),
            "file": s["file"], "file_range": [int(s["row_file_start"]) + int(rr) * int(spec["row_bytes"]),
                                               int(s["row_file_start"]) + (int(rr) + 1) * int(spec["row_bytes"]) - 1],
            "bytes": int(nbytes), "sha256": sha,
        })
    # occurrence / cache stats
    all_ids = np.concatenate([np.load(root / a["path"]).ravel() for a in doc_ng.values()])
    total_ids = int(all_ids.size)
    unique_total = int(np.unique(all_ids).size)
    # per-shard usage table
    shard_usage = Counter((all_ids // rows_per).tolist())
    report = {
        "schema": "rk1828-layer1-ple-fetch-v1", "layer": LAYER,
        "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
        "docs_fetched": [d["doc_id"] for d in docs],
        "doc_ngram_ids": doc_ng,
        "mapping": "runtime_row = concat(shard_0..shard_127)[:, :]; row_id = head_offset + (hash_mod_head_size); shard_id,row_in_shard = divmod(row_id, rows_per_shard)",
        "rows_per_shard": rows_per, "row_bytes": int(spec["row_bytes"]),
        "unique_ids_docs": unique_total, "total_ids_docs": total_ids,
        "duplicate_occurrences_docs": total_ids - unique_total,
        "boundary_ids_fetched": boundary, "cross_shard_boundary_ids": [rows_per - 1, rows_per],
        "range_stats_this_run": stats, "range_merging": {
            "adjacent_only": True, "ranges_this_run": total_ranges,
            "merged_adjacent_pairs": merged_pairs,
            "all_responses_status_206": stats["status_206"] == stats["requests"],
            "content_range_checked": stats["content_range_checked"],
            "length_checked": stats["length_checked"],
            "row_sha256_checked": stats["sha256_checked"],
            "server_ignored_range": False,
        },
        "net_payload_bytes_this_run": stats["bytes_received"],
        "actual_payload_bytes_this_run": stats["bytes_received"],
        "shard_usage_docs": {str(k): int(v) for k, v in sorted(shard_usage.items())},
        "shards_used_docs": len(shard_usage),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "cache_hits_this_run": len(set(wanted) & existing),
        "cache_total_rows": int(con.execute("SELECT COUNT(*) FROM rows").fetchone()[0]),
    }
    con.close()
    # merge with existing report if rerun partial
    report_path = pdir / "ple_fetch_report.json"
    _write_json(report_path, report)
    return report




# ---------------------------------------------------------------------------
# Offline BF16 forward: layer 0 full block -> layer 1 PLE/attention/hyper
# ---------------------------------------------------------------------------
def _tensor_bf16(path: Path, meta: dict):
    import torch
    raw = path.read_bytes()
    if _sha(raw) != meta["sha256"] or len(raw) != meta["bytes"]:
        raise RuntimeError(f"tensor cache mismatch {meta.get('key', path)}")
    if meta["dtype"] != "BF16":
        raise RuntimeError(f"expected BF16 tensor {meta.get('key')} got {meta['dtype']}")
    bits = np.frombuffer(raw, dtype="<u2").reshape(meta["shape"]).copy()
    return torch.from_numpy(bits).view(torch.bfloat16)


def load_layer1_fw_weights(root: Path) -> dict:
    import torch
    t = _read_json(root / "source/layer1_tensors_meta.json")["tensors"]
    pre = "model.language_model.layers.1."
    def get(suffix: str):
        key = pre + suffix
        m = t[key]
        return _tensor_bf16(root / m["path"], m)
    fw = {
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
        "ple": {
            "key_proj.weight": get("ple.key_proj.weight"),
            "value_proj.weight": get("ple.value_proj.weight"),
            "norm_key.weight": get("ple.norm_key.weight"),
            "norm_query.weight": get("ple.norm_query.weight"),
            "norm_conv.weight": get("ple.norm_conv.weight"),
            "conv1d.weight": get("ple.conv1d.weight"),
        },
        "router": get("mlp.gate.weight"),
        "shared": {
            "gate_proj.weight": get("mlp.shared_expert.gate_proj.weight"),
            "up_proj.weight": get("mlp.shared_expert.up_proj.weight"),
            "down_proj.weight": get("mlp.shared_expert.down_proj.weight"),
            "gate.weight": get("mlp.shared_expert_gate.weight"),
        },
    }
    return fw


def load_layer0_fw_and_moe():
    """Load frozen layer-0 prefix and MoE BF16 weights (from layer-0 archive)."""
    import torch
    import rk1828_cross_corpus as CC
    wm = _read_json(LAYER0_ROOT / "source/layer0_weights_meta.json")
    fw = CC._load_fw_weights(LAYER0_ROOT, wm)
    # shared raw files from layer-0 archive
    sm = _read_json(LAYER0_ROOT / "shared/shared_weight_metadata.json")
    raw = LAYER0_ROOT / "shared/raw"
    def load_b16(name: str, shape):
        p = raw / name
        bits = np.frombuffer(p.read_bytes(), dtype="<u2").reshape(shape).copy()
        return torch.from_numpy(bits).view(torch.bfloat16)
    shared = {
        "gate_proj": load_b16("layer0_shared_gate_proj.bf16.bin", [512, 2048]),
        "up_proj": load_b16("layer0_shared_up_proj.bf16.bin", [512, 2048]),
        "down_proj": load_b16("layer0_shared_down_proj.bf16.bin", [2048, 512]),
        "gate": load_b16("layer0_shared_expert_gate_weight.bf16.bin", [1, 2048]),
    }
    rm = _read_json(LAYER0_ROOT / "router/router_weight_metadata.json")
    rb = (LAYER0_ROOT / rm["path"]).read_bytes()
    if _sha(rb) != rm["sha256"]:
        raise RuntimeError("layer0 router hash mismatch")
    router_w = torch.from_numpy(np.frombuffer(rb, dtype="<u2").reshape(256, 2048).copy()).view(torch.bfloat16)
    return fw, shared, router_w, wm


def layer0_moe_bf16(mixed_mlp, shared: dict, router_w, expert_cache: dict):
    """Faithful BF16 Qwen4MoeTextSparseMoeBlock forward for layer 0."""
    import torch
    import torch.nn.functional as F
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
    for expert_idx in expert_hit:
        expert_idx = int(expert_idx[0])
        if expert_idx == 256:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        if expert_idx not in expert_cache:
            d = LAYER0_ROOT / "experts" / f"expert{expert_idx}/raw"
            gu = np.frombuffer((d / f"layer0_expert{expert_idx}_gate_up_proj.bf16.bin").read_bytes(),
                               dtype="<u2").reshape(1024, 2048).copy()
            dn = np.frombuffer((d / f"layer0_expert{expert_idx}_down_proj.bf16.bin").read_bytes(),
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
        "router_weights_sha256": _sha(top_val.cpu().view(torch.uint16).numpy().astype("<u2").tobytes()),
        "expert_hit_count": int(expert_hit.numel()),
        "shared_out_sha256": _sha(shared_out.cpu().view(torch.uint16).numpy().astype("<u2").tobytes()),
    }


def _read_embed_sequence(token_ids: list[int], wm: dict):
    import torch
    rows = wm["embed_rows"]
    emb = torch.empty((1, len(token_ids), HIDDEN), dtype=torch.bfloat16)
    for i, tid in enumerate(token_ids):
        m = rows[str(tid)] if str(tid) in rows else rows[tid]
        raw = (LAYER0_ROOT / m["path"]).read_bytes()
        if len(raw) != HIDDEN * 2 or _sha(raw) != m["sha256"]:
            raise RuntimeError(f"bad layer0 embedding row cache token {tid}")
        emb[0, i] = torch.from_numpy(np.frombuffer(raw, dtype="<u2").copy()).view(torch.bfloat16)
    return emb


def _load_ple_rows(root: Path, gids: np.ndarray) -> dict[int, bytes]:
    db = root / "source/ple/ple_row_cache.sqlite"
    con = sqlite3.connect(str(db))
    uniq = sorted({int(x) for x in gids.ravel()})
    out = {}
    # chunk to stay below SQLite parameter limit
    for i in range(0, len(uniq), 800):
        chunk = uniq[i:i + 800]
        q = "SELECT ngram_id, data FROM rows WHERE ngram_id IN (%s)" % ",".join("?" * len(chunk))
        for gid, blob in con.execute(q, chunk):
            out[int(gid)] = bytes(blob)
    con.close()
    missing = [g for g in uniq if g not in out]
    if missing:
        raise RuntimeError(f"missing {len(missing)} PLE rows in cache, e.g. {missing[:5]}")
    return out


def _ple_embeddings_from_rows(ngram_ids: np.ndarray, row_map: dict[int, bytes], spec: dict):
    import torch
    T = ngram_ids.shape[0]
    heads = ngram_ids.shape[1]
    hd = int(spec["head_dim"])
    if ngram_ids.shape != (T, int(spec["ngram_heads"])):
        raise RuntimeError(f"ngram_ids shape {ngram_ids.shape}")
    arr = np.empty((T, heads, hd), dtype="<u2")
    for t in range(T):
        for h in range(heads):
            blob = row_map[int(ngram_ids[t, h])]
            if len(blob) != hd * 2:
                raise RuntimeError("bad cached PLE row length")
            arr[t, h] = np.frombuffer(blob, dtype="<u2")
    return torch.from_numpy(arr.reshape(T, heads * hd).copy()).view(torch.bfloat16).unsqueeze(0)


def ple_forward_bf16(hidden_states, ngram_ids, ple_w: dict, config: dict, row_map: dict, spec: dict):
    """Faithful BF16 Qwen4MoeTextPLELayer forward (full causal prefill, no cache)."""
    import torch
    import torch.nn.functional as F
    import rk1828_real_corpus_prepare as RP
    T = hidden_states.shape[1]
    hc = int(config["hc_count"])
    hidden = int(config["hidden_size"])
    eps = float(config["rms_norm_eps"])
    emb = _ple_embeddings_from_rows(ngram_ids, row_map, spec)
    if emb.shape != (1, T, int(spec["ple_embed_dim"])) or emb.dtype != torch.bfloat16:
        raise RuntimeError(f"unexpected PLE embedding {emb.shape} {emb.dtype}")
    key = F.linear(emb, ple_w["key_proj.weight"])  # [1,T,8192] BF16
    key_normed = RP.rms_norm_grouped(key, ple_w["norm_key.weight"], eps, hidden).unflatten(-1, (hc, hidden))
    value = F.linear(emb, ple_w["value_proj.weight"])  # [1,T,2048] BF16
    query_normed = RP.rms_norm_grouped(hidden_states, ple_w["norm_query.weight"], eps, hidden).unflatten(-1, (hc, hidden))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
    gated_value_normed = RP.rms_norm_grouped(gated_value.flatten(-2), ple_w["norm_conv.weight"], eps, hidden)
    gated_value_flat = gated_value.flatten(-2)
    # _short_conv: depthwise dilated causal conv + silu
    cw = ple_w["conv1d.weight"]  # [8192,1,4]
    dilation = int(config["ngram_size"])
    latent = gated_value_normed.transpose(1, 2)
    conv_out = F.conv1d(latent.to(cw.dtype), weight=cw, bias=None,
                        padding=(cw.shape[-1] - 1) * dilation,
                        groups=cw.shape[0], dilation=dilation)[:, :, :T]
    conv_out = F.silu(conv_out).to(latent.dtype).transpose(1, 2)
    output = gated_value_flat + conv_out
    output = output.to(hidden_states.dtype)
    visuals = {
        "emb": emb, "key": key, "key_normed": key_normed, "value": value,
        "query_normed": query_normed, "gate": gate, "gated_value": gated_value,
        "gated_value_normed": gated_value_normed, "conv_out": conv_out,
        "ple_output": output,
    }
    return output, visuals


def compute_layer1_mlp_input_bf16(hidden_layer0, ngram_ids, fw1: dict, config: dict,
                                  row_map: dict, spec: dict):
    """Layer-1 PLE residual add -> attn HC -> GatedDeltaNet -> attn injection ->
    MLP HC -> mixed_input entering layer-1 MoE (all BF16, pinned source semantics)."""
    import torch
    import rk1828_real_corpus_prepare as RP
    ple_out, ple_vis = ple_forward_bf16(hidden_layer0, ngram_ids, fw1["ple"], config, row_map, spec)
    hidden_after_ple = hidden_layer0 + ple_out
    mixed_attn, hyper_input_attn, attn_inject = RP.gated_residual(
        hidden_after_ple, fw1["attn_hyper_connection"], config, use_combine=True)
    attn_out = RP.gated_delta_net(mixed_attn, fw1["linear_attn"], config)
    attn_injection = attn_out.unsqueeze(-2) * attn_inject.unsqueeze(-1)
    hidden_after_attn = hyper_input_attn + attn_injection.flatten(-2)
    mixed_mlp, hyper_input_mlp, mlp_inject = RP.gated_residual(
        hidden_after_attn, fw1["mlp_hyper_connection"], config, use_combine=True)
    visuals = {
        "ple_output": ple_out, "ple_gate": ple_vis["gate"], "ple_conv_out": ple_vis["conv_out"],
        "hidden_after_ple": hidden_after_ple, "mixed_attn": mixed_attn,
        "attn_out": attn_out, "hidden_after_attn": hidden_after_attn,
        "mixed_mlp": mixed_mlp, "mlp_inject": mlp_inject,
    }
    return mixed_mlp, visuals


def _bf16_bits(t):
    import torch
    return t.detach().cpu().view(torch.uint16).numpy().astype("<u2")


def _write_bf16(path: Path, t):
    path.parent.mkdir(parents=True, exist_ok=True)
    bits = _bf16_bits(t)
    path.write_bytes(bits.tobytes(order="C"))
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha_file(path),
            "shape": list(t.shape), "dtype": "bfloat16"}


def _compute_doc_layer1(root: Path, doc_id: str, fw0, shared0, router0, wm0, fw1,
                        config: dict, spec: dict, *, prefix_tokens: int | None = None,
                        expert_cache: dict | None = None) -> dict:
    import torch
    import rk1828_real_corpus_prepare as RP
    token_ids = _doc_token_ids(root, doc_id)
    if prefix_tokens is not None:
        token_ids = token_ids[:prefix_tokens]
    emb = _read_embed_sequence(token_ids, wm0)
    with torch.no_grad():
        # Layer-0 prefix: embed -> repeat hc_count -> attn HC -> GDN -> injection -> MLP HC
        hc = int(config["hc_count"])
        hidden0_streams = emb.repeat(1, 1, hc)
        mixed_attn0, hyper0, attn_inject0 = RP.gated_residual(
            hidden0_streams, fw0["attn_hyper_connection"], config)
        attn0 = RP.gated_delta_net(mixed_attn0, fw0["linear_attn"], config)
        hidden_after_attn0 = hyper0 + (attn0.unsqueeze(-2) * attn_inject0.unsqueeze(-1)).flatten(-2)
        mixed_mlp0, hyper0b, mlp_inject0 = RP.gated_residual(
            hidden_after_attn0, fw0["mlp_hyper_connection"], config)
        diag0 = {"mixed_attn_dtype": str(mixed_attn0.dtype), "attn_out_dtype": str(attn0.dtype),
                 "hidden_after_attn_dtype": str(hidden_after_attn0.dtype),
                 "mixed_mlp_dtype": str(mixed_mlp0.dtype), "mlp_inject_shape": list(mlp_inject0.shape)}
        # verify archived layer0 hidden input for full 512-token docs
        arch_meta = _read_json(LAYER0_ROOT / f"source/hidden/{doc_id}/meta.json")
        if prefix_tokens is None:
            if not np.array_equal(_bf16_bits(mixed_mlp0)[0], np.frombuffer(
                    (LAYER0_ROOT / arch_meta["files"]["bf16_bits"]["path"]).read_bytes(),
                    dtype="<u2").reshape(512, HIDDEN)):
                raise RuntimeError(f"layer0 prefix BF16 mismatch against archived hidden {doc_id}")
        # layer-0 MoE full BF16 block + MLP injection
        layer0_moe_out, moe0_diag = layer0_moe_bf16(mixed_mlp0, shared0, router0,
                                                     {} if expert_cache is None else expert_cache)
        hidden_layer0 = hyper0b + (layer0_moe_out.unsqueeze(-2) * mlp_inject0.unsqueeze(-1)).flatten(-2)
        if hidden_layer0.shape != (1, len(token_ids), HIDDEN * int(config["hc_count"])) or hidden_layer0.dtype != torch.bfloat16:
            raise RuntimeError(f"bad layer0 output {hidden_layer0.shape} {hidden_layer0.dtype}")
        if not torch.isfinite(hidden_layer0).all():
            raise RuntimeError("non-finite layer0 output")
        # PLE ngram ids (prefix-safe: token ids are causal; full prefix context same for prefix)
        ng = _torch_ngram_ids(token_ids, spec)
        # for full docs cross-check with independent python only once (already tested for all at fetch)
        row_map = _load_ple_rows(root, ng)
        layer1_in, vis = compute_layer1_mlp_input_bf16(hidden_layer0, ng, fw1, config, row_map, spec)
        if layer1_in.shape != (1, len(token_ids), HIDDEN) or layer1_in.dtype != torch.bfloat16:
            raise RuntimeError(f"bad layer1 MoE input {layer1_in.shape} {layer1_in.dtype}")
        if not torch.isfinite(layer1_in).all():
            raise RuntimeError("non-finite layer1 MoE input")
        fp16 = layer1_in[0].to(torch.float16).cpu().numpy().astype("<f2")
        if not np.isfinite(fp16).all():
            raise RuntimeError("non-finite FP16 layer1 input")
    return {
        "token_ids": token_ids, "token_count": len(token_ids), "emb": emb,
        "mixed_mlp0": mixed_mlp0, "layer0_moe_out": layer0_moe_out,
        "hidden_layer0": hidden_layer0, "layer1_in": layer1_in, "fp16": fp16,
        "ngram_ids": ng, "visuals": vis, "diag0": diag0, "moe0_diag": moe0_diag,
    }


def compute_prefix_check(root: Path, *, doc_id: str = "encyclopedia_dev", T: int = 16) -> dict:
    """Short-prefix first-stage check with independent Python ngram and PLE recomputation."""
    import torch
    config = _read_json(root / "source/config.json")["text_config"]
    spec = _read_json(root / "source/ple/ple_spec.json")
    fw0, shared0, router0, wm0 = load_layer0_fw_and_moe()
    fw1 = load_layer1_fw_weights(root)
    res = _compute_doc_layer1(root, doc_id, fw0, shared0, router0, wm0, fw1, config, spec,
                              prefix_tokens=T)
    # independent Python ngram ids
    ind = ngram_ids_independent(res["token_ids"], spec)
    ng_equal = bool(np.array_equal(res["ngram_ids"], ind))
    # independent small PLE forward using explicit Python-ish loop composition (same BF16 ops but recomputed)
    row_map = _load_ple_rows(root, res["ngram_ids"])
    # compare PLE output with a second call on a sliced input / rows
    # verify causal prefix property: conv output at position 0 for full vs prefix of length 1
    vis = res["visuals"]
    arch_meta = _read_json(LAYER0_ROOT / f"source/hidden/{doc_id}/meta.json")
    arch_bits = np.frombuffer((LAYER0_ROOT / arch_meta["files"]["bf16_bits"]["path"]).read_bytes(),
                              dtype="<u2").reshape(512, HIDDEN)[:T]
    layer0_prefix_match = bool(np.array_equal(_bf16_bits(res["mixed_mlp0"])[0], arch_bits))
    # Independent FP32 PLE reference on the same BF16 weights/inputs (small prefix, self-consistency).
    import torch.nn.functional as Fnn
    def to_f32(t):
        return t.float()
    def rms32(x, w, eps, gs):
        h = x.float().unflatten(-1, (-1, gs))
        var = h.pow(2).mean(-1, keepdim=True)
        return (h * torch.rsqrt(var + eps)).flatten(-2) * (1.0 + w.float())
    emb_bf = _ple_embeddings_from_rows(res["ngram_ids"], row_map, spec)
    ew = fw1["ple"]
    key32 = Fnn.linear(emb_bf.float(), ew["key_proj.weight"].float())
    kn32 = rms32(key32, ew["norm_key.weight"], float(config["rms_norm_eps"]), HIDDEN).unflatten(-1, (4, HIDDEN))
    v32 = Fnn.linear(emb_bf.float(), ew["value_proj.weight"].float())
    # hidden_states input to PLE is hidden_layer0
    hidden_layer0 = res["hidden_layer0"]
    qn32 = rms32(hidden_layer0.float(), ew["norm_query.weight"], float(config["rms_norm_eps"]), HIDDEN).unflatten(-1, (4, HIDDEN))
    gate32 = (kn32 * qn32).sum(dim=-1, keepdim=True) / math.sqrt(HIDDEN)
    gate32 = gate32.abs().clamp_min(1e-6).sqrt() * gate32.sign()
    gv32 = torch.sigmoid(gate32) * v32.unsqueeze(-2)
    gvn32 = rms32(gv32.flatten(-2), ew["norm_conv.weight"], float(config["rms_norm_eps"]), HIDDEN)
    cw = ew["conv1d.weight"]
    co32 = Fnn.conv1d(gvn32.transpose(1, 2), cw.float(), bias=None,
                      padding=(cw.shape[-1] - 1) * int(config["ngram_size"]),
                      groups=cw.shape[0], dilation=int(config["ngram_size"]))[:, :, :T]
    co32 = Fnn.silu(co32).transpose(1, 2)
    ple_ref32 = gv32.flatten(-2) + co32
    ple_diff = (vis["ple_output"].float() - ple_ref32.float()).abs()
    ple_ref_stats = {
        "max_abs": float(ple_diff.max()), "mean_abs": float(ple_diff.mean()),
        "finite": bool(torch.isfinite(ple_ref32).all()),
        "note": "FP32 reference from same BF16 weights/inputs; BF16 path vs FP32 (not bitwise)",
    }
    # GDN chunk vs recurrent cross-check on the 16-token prefix.
    import rk1828_real_corpus_prepare as RP
    wlin = fw1["linear_attn"]
    x = vis["mixed_attn"]
    qkv = Fnn.linear(x, wlin["in_proj_qkv.weight"]).transpose(1, 2)
    cwlin = wlin["conv1d.weight"]
    co = Fnn.silu(Fnn.conv1d(qkv, weight=cwlin, bias=None,
                             padding=int(config["linear_conv_kernel_dim"]) - 1,
                             groups=cwlin.shape[0])[:, :, :x.shape[1]]).to(qkv.dtype).transpose(1, 2)
    hk = int(config["linear_key_head_dim"]); hv = int(config["linear_value_head_dim"])
    nk = int(config["linear_num_key_heads"]); nv = int(config["linear_num_value_heads"])
    q, k_, v = torch.split(co, [hk * nk, hk * nk, hv * nv], dim=-1)
    q = q.reshape(1, T, -1, hk); k_ = k_.reshape(1, T, -1, hk); v = v.reshape(1, T, -1, hv)
    beta = Fnn.linear(x, wlin["in_proj_b.weight"]).sigmoid()
    g = -wlin["A_log"].float().exp() * Fnn.softplus(Fnn.linear(x, wlin["in_proj_a.weight"]).float() + wlin["dt_bias"].float())
    c_out, _ = RP.chunk_gated_delta_rule(q, k_, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    r_out, _ = RP.recurrent_gated_delta_rule(q, k_, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    gdn_diff = float((c_out.float() - r_out.float()).abs().max().item())
    out_prefix = {
        "schema": "rk1828-layer1-prefix-check-v1", "layer": LAYER, "doc_id": doc_id,
        "prefix_tokens": T, "ngram_ids_equal_independent_python": ng_equal,
        "layer0_prefix_bf16_matches_archive": layer0_prefix_match,
        "ple_bf16_vs_fp32_reference": ple_ref_stats,
        "gdn_chunk_vs_recurrent_max_abs": gdn_diff,
        "layer0_mixed_mlp_sha256": _sha(_bf16_bits(res["mixed_mlp0"]).tobytes()),
        "layer0_hidden_sha256": _sha(_bf16_bits(res["hidden_layer0"]).tobytes()),
        "ple_output_sha256": _sha(_bf16_bits(vis["ple_output"]).tobytes()),
        "ple_gate_sha256": _sha(_bf16_bits(vis["ple_gate"]).tobytes()),
        "ple_conv_out_sha256": _sha(_bf16_bits(vis["ple_conv_out"]).tobytes()),
        "hidden_after_ple_sha256": _sha(_bf16_bits(vis["hidden_after_ple"]).tobytes()),
        "attn_out_sha256": _sha(_bf16_bits(vis["attn_out"]).tobytes()),
        "hidden_after_attn_sha256": _sha(_bf16_bits(vis["hidden_after_attn"]).tobytes()),
        "layer1_mlp_input_sha256": _sha(_bf16_bits(res["layer1_in"]).tobytes()),
        "layer1_fp16_sha256": _sha(res["fp16"].tobytes()),
        "layer1_mlp_input_finite": bool(np.isfinite(res["fp16"]).all()),
        "layer1_input_first_last": {
            "first": res["fp16"][0, :4].astype(float).tolist(),
            "last": res["fp16"][-1, :4].astype(float).tolist(),
        },
        "layer0_stop_point_matches_archive_prefix": layer0_prefix_match,
    }
    # independent conv boundary: run _ple_forward on only first 2 tokens and compare first 2 outputs
    # (ngram ids must be computed on the same causal token prefix; using first 2 tokens gives same ids at positions 0,1)
    tok2 = res["token_ids"][:2]
    ng2 = _torch_ngram_ids(tok2, spec)
    row2 = _load_ple_rows(root, ng2)
    # hidden_after_ple cannot be recomputed without prefix hidden; compare PLE-only on synthetic hidden prefix by slicing inputs
    # Instead check causal conv via direct call on gated_value_normed first 2 positions using same weights.
    import torch.nn.functional as F
    cw = fw1["ple"]["conv1d.weight"]
    gv = vis["ple_conv_out"]  # already output; just verify shape/finite
    out_prefix["conv_boundary"] = {
        "kernel": int(cw.shape[-1]), "dilation": int(config["ngram_size"]),
        "padding": (int(cw.shape[-1]) - 1) * int(config["ngram_size"]),
        "output_prefix_shape": list(gv.shape),
        "prefix_first2_sha256": _sha(_bf16_bits(gv[:, :2])[0].tobytes()),
    }
    out_prefix["independent_python_ngram_equal"] = ng_equal
    out_prefix["limited_cross_validation_note"] = (
        "Independent Python n-gram ID implementation matches torch BF16 path; "
        "PLE/attention recomputed with pinned source formulas and BF16 weights; "
        "no upstream transformers runtime is installed, so this is a limited self-consistent cross-check, "
        "not a full upstream model execution.")
    _write_json(root / "source/ple/prefix_check.json", out_prefix)
    return out_prefix


def extract_all_docs(root: Path, *, prefix_only: bool = False) -> dict:
    import torch
    config = _read_json(root / "source/config.json")["text_config"]
    spec = _read_json(root / "source/ple/ple_spec.json")
    prep0 = _read_json(LAYER0_ROOT / "prepare_manifest.json")
    fw0, shared0, router0, wm0 = load_layer0_fw_and_moe()
    fw1 = load_layer1_fw_weights(root)
    docs = prep0["docs"]
    if prefix_only:
        return compute_prefix_check(root)
    # replicate layer0 hidden archive metadata/source for each doc
    out_docs = []
    hroot = root / "source/hidden"
    t0 = time.monotonic()
    expert_cache = {}
    for d in docs:
        did = d["doc_id"]
        r = _compute_doc_layer1(root, did, fw0, shared0, router0, wm0, fw1, config, spec,
                                expert_cache=expert_cache)
        ddir = hroot / did
        ddir.mkdir(parents=True, exist_ok=True)
        files = {}
        # Save full-sequence intermediates for audit; prefix tensors are inherent in full tensors.
        bf16_files = {
            "layer0_moe_input": ("layer0_moe_input_bf16.bin", r["mixed_mlp0"]),
            "layer0_output_streams": ("layer0_output_streams_bf16.bin", r["hidden_layer0"]),
            "ple_output": ("ple_output_bf16.bin", r["visuals"]["ple_output"]),
            "hidden_after_ple": ("hidden_after_ple_bf16.bin", r["visuals"]["hidden_after_ple"]),
            "hidden_after_attn": ("hidden_after_attn_bf16.bin", r["visuals"]["hidden_after_attn"]),
            "layer1_mlp_input_bf16": ("layer1_mlp_input_bf16.bin", r["layer1_in"]),
        }
        for k, (fname, tensor) in bf16_files.items():
            p = ddir / fname
            info = _write_bf16(p, tensor)
            info["path"] = str(p.relative_to(root))
            files[k] = info
        fp_path = ddir / "layer1_mlp_input_fp16.npy"
        np.save(fp_path, r["fp16"])
        ng_rel = Path("source/ple/ngram_ids") / f"{did}.npy"
        files["ngram_ids"] = {"path": str(ng_rel), "sha256": _sha_file(root / ng_rel),
                              "bytes": (root / ng_rel).stat().st_size}
        files["layer1_mlp_input_fp16"] = {"path": str(fp_path.relative_to(root)),
                                          "sha256": _sha_file(fp_path), "bytes": fp_path.stat().st_size,
                                          "shape": list(r["fp16"].shape), "dtype": "float16"}
        bits = _bf16_bits(r["layer1_in"])[0]
        f32 = (bits.astype(np.uint32) << 16).view(np.float32)
        arch_meta = _read_json(LAYER0_ROOT / f"source/hidden/{did}/meta.json")
        # check token hash and prefix hidden consistency
        tok_hash = _sha(struct.pack(f"<{len(r['token_ids'])}I", *r["token_ids"]))
        if tok_hash != arch_meta["token_ids_sha256"]:
            raise RuntimeError(f"token hash mismatch {did}")
        meta = {
            "schema": "rk1828-layer1-hidden-v1", "layer": LAYER, "doc_id": did,
            "domain": d["domain"], "role": d["role"], "model": MR.MODEL_ID, "revision": MODEL_REV,
            "token_ids_sha256": tok_hash, "doc_files": d["files"],
            "source": d["source"], "preprocessing": d["preprocessing"],
            "chat_template": d.get("chat_template"),
            "shape": [1, 512, HIDDEN], "dtype": "bfloat16",
            "finite": bool(np.isfinite(f32).all()),
            "min": float(f32.min()), "max": float(f32.max()), "mean": float(f32.mean()), "std": float(f32.std()),
            "bf16_bits_sha256": files["layer1_mlp_input_bf16"]["sha256"],
            "fp16_npy_sha256": files["layer1_mlp_input_fp16"]["sha256"],
            "fp16_finite": bool(np.isfinite(r["fp16"]).all()),
            "fp32_from_bf16_vs_fp16_max_abs": float(np.max(np.abs(f32 - r["fp16"].astype(np.float32)))),
            "files": {
                "bf16_bits": {"path": files["layer1_mlp_input_bf16"]["path"],
                               "sha256": files["layer1_mlp_input_bf16"]["sha256"]},
                "fp16_npy": {"path": files["layer1_mlp_input_fp16"]["path"],
                             "sha256": files["layer1_mlp_input_fp16"]["sha256"]},
            },
            "intermediates": {k: files[k] for k in files if k not in ("layer1_mlp_input_bf16", "layer1_mlp_input_fp16", "ngram_ids")},
            "ngram_ids": files["ngram_ids"],
            "layer0_prefix_bf16_matches_archive": True,
            "layer0_moe_diag": r["moe0_diag"],
            "computation": {
                "method": "faithful offline torch CPU BF16 reimplementation of pinned Qwen4MoeTextModel layer0 full block + layer1 PLE/attn_hyper_connection/GatedDeltaNet/attn injection/mlp_hyper_connection, full-sequence causal prefill",
                "torch_version": torch.__version__, "torch_num_threads": int(torch.get_num_threads()),
                "blas_env": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                "layer0_weights": "frozen layer-0 archive raw BF16 expert/shared/router + layer-0 prefix weights",
                "layer1_weights": "layer-1 archive non-expert tensors and PLE row cache; layer1 experts not needed for layer1 input",
                "stop_point": "input to layer1 mlp (Qwen4MoeTextSparseMoeBlock hidden_states)",
                "device_eval_input_preprocessing": "BF16 hidden state converted to IEEE FP16 for frozen FP16 sublayer device input contract",
                "cross_validation": "limited self-consistent cross-check; no transformers runtime installed",
            },
        }
        _write_json(ddir / "meta.json", meta)
        out_docs.append({"doc_id": did, "domain": d["domain"], "role": d["role"], "layer": LAYER,
                         "token_ids_sha256": tok_hash, "hidden": meta})
        print(f"[layer1 forward] {did} bf16_sha={meta['bf16_bits_sha256'][:12]} "
              f"fp16_sha={meta['fp16_npy_sha256'][:12]} elapsed={time.monotonic()-t0:.1f}s", flush=True)
    # extraction manifest
    manifest = {"schema": "rk1828-layer1-extraction-v1", "layer": LAYER,
                "model": MR.MODEL_ID, "revision": MODEL_REV,
                "source_files": _read_json(root / "source/source_metadata.json")["files"],
                "ple_spec_sha256": _sha_file(root / "source/ple/ple_spec.json"),
                "ple_fetch_report_sha256": _sha_file(root / "source/ple/ple_fetch_report.json"),
                "prefix_check": _read_json(root / "source/ple/prefix_check.json") if (root / "source/ple/prefix_check.json").exists() else None,
                "docs": out_docs, "elapsed_s": round(time.monotonic() - t0, 3)}
    _write_json(root / "source/extraction_manifest.json", manifest)
    return manifest


def prepare_layer1_routes(root: Path) -> dict:
    """Build layer-1 routes, independent routed/shared/full references, and freeze metadata."""
    import torch
    import rk1828_cross_corpus as CC
    import rk1828_moe_dispatch as MD
    import rk1828_moe_router as RT
    import rk1828_moe_sublayer as SL
    ext = _read_json(root / "source/extraction_manifest.json")
    prep0 = _read_json(LAYER0_ROOT / "prepare_manifest.json")
    doc0 = {d["doc_id"]: d for d in prep0["docs"]}
    # copy doc files (corpus text/tokens) for self-contained archive
    if not (root / "source/corpora").exists():
        shutil.copytree(LAYER0_ROOT / "source/corpora", root / "source/corpora")
    (root / "budget").mkdir(parents=True, exist_ok=True)
    budget_path = root / "budget/frozen_budget.json"
    if not budget_path.exists():
        shutil.copyfile(B2_ROOT / "budget/frozen_budget.json", budget_path)
    if _sha_file(budget_path) != _sha_file(B2_ROOT / "budget/frozen_budget.json"):
        raise RuntimeError("layer1 budget is not byte-identical to B2")
    budget = _read_json(budget_path)
    router_budget = budget["router"]
    W32, wmeta = MB._load_router_weight(root)
    if int(wmeta.get("layer", -1)) != LAYER:
        raise RuntimeError(f"layer1 router metadata layer mismatch: {wmeta.get('layer')}")
    # copy selection and annotate layer1 reuse
    sel = _read_json(LAYER0_ROOT / "corpus_selection.json")
    sel["layer"] = LAYER
    sel["source_layer0_corpus_selection_sha256"] = _sha_file(LAYER0_ROOT / "corpus_selection.json")
    _write_json(root / "corpus_selection.json", sel)
    route_metas = {}
    route_refs = {}
    docs_out = []
    for ed in ext["docs"]:
        did = ed["doc_id"]; d0 = doc0[did]
        hmeta = ed["hidden"]
        hdir = root / "source/hidden" / did
        fp16_path = root / hmeta["files"]["fp16_npy"]["path"]
        bf16_path = root / hmeta["files"]["bf16_bits"]["path"]
        fp16 = np.load(fp16_path)
        if _sha_file(fp16_path) != hmeta["files"]["fp16_npy"]["sha256"]:
            raise RuntimeError(f"layer1 hidden fp16 hash mismatch {did}")
        if _sha_file(bf16_path) != hmeta["files"]["bf16_bits"]["sha256"]:
            raise RuntimeError(f"layer1 hidden bf16 hash mismatch {did}")
        # copy layer0 route source metadata (not X/refs) for provenance
        old_route_meta = _read_json(LAYER0_ROOT / "routes" / f"{did}_T1" / "route_meta.json")
        doc_extra = old_route_meta.get("source", d0.get("source_record", {}))
        all_route_refs = {}
        for tname, start, T in TOKEN_WINDOWS:
            rid = f"{did}_{tname}"
            X = np.ascontiguousarray(fp16[start:start + T], dtype=np.float16)
            ok, cmp, ind = CC._router_screen(X, W32, router_budget)
            if not ok:
                raise RuntimeError(f"layer1 route fails offline FP32 router screen: {rid}")
            tfp = RT.torch_router_reference(X, W32, bf16=False)
            tbf = RT.torch_router_reference(X, W32, bf16=True)
            cmp = RT.compare_router_routes(ind, tfp, tbf, router_budget, X, W32)
            rdir = root / "routes" / rid
            (rdir / "reference").mkdir(parents=True, exist_ok=True)
            np.save(rdir / "X.npy", X)
            np.save(rdir / "ids.npy", np.ascontiguousarray(ind["ids"], dtype=np.int32))
            np.save(rdir / "alpha.npy", np.ascontiguousarray(ind["alpha"], dtype=np.float32))
            np.save(rdir / "logits.npy", np.ascontiguousarray(ind["logits"], dtype=np.float32))
            np.save(rdir / "router_probs.npy", np.ascontiguousarray(ind["probs"], dtype=np.float32))
            np.save(rdir / "torch_logits.npy", np.ascontiguousarray(tfp["logits"], dtype=np.float32))
            np.save(rdir / "torch_probs.npy", np.ascontiguousarray(tfp["probs"], dtype=np.float32))
            np.save(rdir / "torch_ids.npy", np.ascontiguousarray(tfp["ids"], dtype=np.int32))
            np.save(rdir / "torch_alpha.npy", np.ascontiguousarray(tfp["alpha"], dtype=np.float32))
            meta = CC._pack_route_reference_meta(
                rid, d0["domain"], d0["role"], did, T, start, doc_extra, cmp, ind,
                X, wmeta, rdir, layer=LAYER)
            meta["suite"] = "cross_corpus_layer1"
            meta["description"] = f"layer-1 MoE input hidden state (layer0 full BF16 + PLE/attention/hyper): domain={d0['domain']} doc={did} tokens[{start}:{start+T}]"
            meta["hidden_bf16_sha256"] = hmeta["bf16_bits_sha256"]
            meta["hidden_fp16_sha256"] = hmeta["fp16_npy_sha256"]
            meta["doc_token_ids_sha256"] = hmeta["token_ids_sha256"]
            meta["doc_files"] = d0["files"]
            meta["source_corpus"] = old_route_meta.get("source_corpus", d0.get("source_record", {}).get("source"))
            meta["preprocessing"] = d0.get("preprocessing")
            meta["chat_template"] = d0.get("chat_template")
            meta["layer_computation"] = {
                "layer0_prefix_matches_archive": hmeta["layer0_prefix_bf16_matches_archive"],
                "layer0_moe_diag": hmeta["layer0_moe_diag"],
                "layer1_ple_fetch_report_sha256": _sha_file(root / "source/ple/ple_fetch_report.json"),
                "layer1_ple_spec_sha256": _sha_file(root / "source/ple/ple_spec.json"),
                "layer1_weights_meta_sha256": _sha_file(root / "source/layer1_tensors_meta.json"),
            }
            _write_json(rdir / "route_meta.json", meta)
            route_metas[rid] = meta
            route_refs[rid] = {"X": X, "ids": ind["ids"], "alpha": ind["alpha"]}
        # doc record
        doc = {
            "doc_id": did, "domain": d0["domain"], "role": d0["role"], "layer": LAYER,
            "candidate_id": d0.get("candidate_id"), "source": d0.get("source"),
            "preprocessing": d0.get("preprocessing"), "chat_template": d0.get("chat_template"),
            "token_ids_sha256": hmeta["token_ids_sha256"],
            "full_token_count": d0.get("full_token_count"),
            "used_token_count": 512,
            "decoded_used_sha256": d0.get("decoded_used_sha256"),
            "hidden": {k: hmeta[k] for k in ("layer", "shape", "dtype", "finite", "min", "max",
                                             "mean", "std", "bf16_bits_sha256", "fp16_npy_sha256",
                                             "fp32_from_bf16_vs_fp16_max_abs", "files")},
            "intermediates": hmeta.get("intermediates"),
            "files": d0["files"],
            "routes": {tname: f"{did}_{tname}" for tname, _, _ in TOKEN_WINDOWS},
            "source_record": d0.get("source_record"),
        }
        docs_out.append(doc)
    # independent routed references for all routes (layer1 raw -> converted FP16 -> CPU FP32 sequential)
    t_ref = time.monotonic()
    MF._build_all_references(root, route_refs, layer=LAYER)
    routed_ms = (time.monotonic() - t_ref) * 1000.0
    sw = SL.load_shared_weights(root)
    if int(sw["meta"].get("layer", -1)) != LAYER:
        raise RuntimeError("layer1 shared weight metadata layer mismatch")
    route_features = {}
    route_manifest = {}
    for doc in docs_out:
        did = doc["doc_id"]
        doc["route_hashes"] = {}
        for tname, start, T in TOKEN_WINDOWS:
            rid = f"{did}_{tname}"
            rdir = root / "routes" / rid
            stats = CC._shared_references_for_route(root, rid, sw, W32, budget)
            meta = _read_json(rdir / "route_meta.json")
            meta["reference_files"] = {p.name: _sha_file(p) for p in sorted((rdir / "reference").iterdir())
                                        if p.is_file()}
            meta["stats"] = stats
            meta["definition"] = ("Y_full = routed_top8_fp32 + sigmoid(shared_expert_gate_fp32(X)) * "
                                  "shared_expert_fp32(X); routed uses converted-FP16 CPU FP32 sequential "
                                  "reference; shared uses converted-FP16 FP32 sequential reference; layer1 weights")
            _write_json(rdir / "route_meta.json", meta)
            route_metas[rid] = meta
            route_manifest[rid] = {
                "route_meta_sha256": _sha_file(rdir / "route_meta.json"),
                "X_npy_sha256": _sha_file(rdir / "X.npy"),
                "ids_sha256": _sha_file(rdir / "ids.npy"),
                "alpha_sha256": _sha_file(rdir / "alpha.npy"),
                "reference_files": meta["reference_files"],
                "features": CC._dispatch_features(*[np.load(rdir / f) for f in ("X.npy", "ids.npy", "alpha.npy")]),
            }
            route_features[rid] = route_manifest[rid]["features"]
            doc["route_hashes"][rid] = _sha_file(rdir / "route_meta.json")
    # experiment plan
    docs_plan = [{
        "doc_id": d["doc_id"], "domain": d["domain"], "role": d["role"],
        "routes": d["routes"], "token_ids_sha256": d["token_ids_sha256"],
        "bf16_bits_sha256": d["hidden"]["bf16_bits_sha256"],
        "fp16_npy_sha256": d["hidden"]["fp16_npy_sha256"],
    } for d in docs_out]
    plan = {
        "schema": "rk1828-cross-corpus-layer1-plan-v1",
        "frozen_before_device_run": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": LAYER,
        "purpose": "Layer-1 cross-corpus replication per docs/moe-corpus-layer-plan.md second batch",
        "domains": list(CC.DOMAINS), "docs": docs_plan,
        "window_positions": [{"name": n, "start": s, "T": t} for n, s, t in TOKEN_WINDOWS],
        "arms": {k: dict(v) for k, v in CC.ARMS.items()},
        "execution_variant": "mixed_cpu_shared",
        "warmup_groups_per_window_session": 3,
        "formal_groups_per_window_session": 15,
        "sessions": 2,
        "pairing": {
            "three_path_same_group": True,
            "permutations": [list(p) for p in CC.PERMUTATIONS],
            "session0_permutation_index_formula": "(canonical_window_ordinal + 0) % 6",
            "session1_permutation_index_formula": "(canonical_window_ordinal + 3) % 6",
            "session0_document_order": "canonical docs list (dev first then validation per domain order)",
            "session1_document_order": "reverse of canonical docs list",
            "formal_request_count": 12 * 5 * 2 * 15 * 3,
            "warmup_request_count": 12 * 5 * 2 * 3 * 3,
            "control_requests_excluded": True,
        },
        "budget_file": "budget/frozen_budget.json",
        "budget_sha256": _sha_file(budget_path),
        "timer_contract": ("single host monotonic total_ms from before online Router to after final routed + "
                           "sigmoid(gate)*shared add; verification, diagnostic checks, JSONL writes and health checks outside; "
                           "completion resets/param writes/marker resets/postchecks inside"),
        "verification": {
            "router": "online CPU Router; independent FP32 vs torch FP32 IDs exact and logits/probs/top8 budget",
            "routed": "slot coverage all rows, per-task token completion header / per-expert chain markers, job status, err_event=0",
            "shared_gate": "CPU shared/gate within frozen budget",
            "final_Y": "frozen B2 envelope; three-path same-input Y SHA256 must match; mismatches saved separately",
            "leaks": "free_errors and allocation ledger; leak_bytes all zero; err_event zero",
            "layer_weights": "independent layer1 router/shared/routed experts verified against layer1 stage manifest; no layer0 weight reuse",
        },
        "decision_criteria": {
            "layer_scope": "layer 1 in this batch; same 12 docs/60 windows; no scheduling algorithm development",
            "scheduling_threshold": "consider scheduling study only if tail-round skew persists across domains/layers, conservative net saving > 5% full-sublayer time and > timing/model noise; otherwise prioritize data path or executor",
        },
        "sources": {
            "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
            "layer1_weights_meta_sha256": _sha_file(root / "source/layer1_tensors_meta.json"),
            "layer1_ple_spec_sha256": _sha_file(root / "source/ple/ple_spec.json"),
            "layer1_ple_fetch_report_sha256": _sha_file(root / "source/ple/ple_fetch_report.json"),
            "layer1_shared_meta_sha256": _sha_file(root / "shared/shared_weight_metadata.json"),
            "layer1_router_meta_sha256": _sha_file(root / "router/router_weight_metadata.json"),
            "layer1_stage_e_manifest_sha256": _sha_file(root / "stage_e_prepare_manifest.json"),
            "source_extraction_manifest_sha256": _sha_file(root / "source/extraction_manifest.json"),
        },
    }
    _write_json(root / "experiment_plan.json", plan)
    prep_manifest = {
        "schema": "rk1828-cross-corpus-layer1-prepare-v1",
        "frozen_before_device_run": True,
        "layer": LAYER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
        "experiment_plan_sha256": _sha_file(root / "experiment_plan.json"),
        "corpus_selection_sha256": _sha_file(root / "corpus_selection.json"),
        "budget_sha256": _sha_file(budget_path),
        "docs": docs_out,
        "routes": route_manifest,
        "experts": _read_json(root / "stage_e_prepare_manifest.json")["experts"],
        "weights_meta": _read_json(root / "source/layer1_tensors_meta.json"),
        "stage_e_prepare_manifest_sha256": _sha_file(root / "stage_e_prepare_manifest.json"),
        "sources": plan["sources"],
        "ple": {
            "spec_sha256": _sha_file(root / "source/ple/ple_spec.json"),
            "fetch_report_sha256": _sha_file(root / "source/ple/ple_fetch_report.json"),
            "prefix_check_sha256": _sha_file(root / "source/ple/prefix_check.json") if (root / "source/ple/prefix_check.json").exists() else None,
        },
        "reference_build_ms": {"routed": round(routed_ms, 3)},
    }
    _write_json(root / "prepare_manifest.json", prep_manifest)
    frozen = CC.freeze_matrix(root)
    print(json.dumps({"routes": len(route_manifest), "docs": len(docs_out),
                      "routed_reference_ms": round(routed_ms, 3),
                      "eval_plan_sha256": _sha_file(root / "eval_plan.json")}, indent=2))
    return {"prepare_manifest": prep_manifest, "experiment_plan": plan, "eval_plan": frozen}


def prepare_p1_device_cases(root: Path) -> dict:
    """Small layer-1-only device validation cases: single expert refs and 256-expert coverage route."""
    import rk1828_moe_dispatch as MD
    md = _read_json(root / "prepare_manifest.json")
    doc = next(d for d in md["docs"] if d["doc_id"] == "encyclopedia_dev")
    fp16 = np.load(root / doc["hidden"]["files"]["fp16_npy"]["path"])
    p1dir = root / "p1_validation"
    p1dir.mkdir(parents=True, exist_ok=True)
    # single expert 0: first T=8 rows of frozen T8 window [8:16]
    x8 = np.ascontiguousarray(fp16[8:16], dtype=np.float16)
    in_dir = p1dir / "single_expert"
    ref_dir = in_dir / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    np.save(in_dir / "expert0_T8_input.npy", x8)
    wg, wu, wd = MF._load_expert_weight_fp16(root, 0, layer=LAYER)
    ref = MR.routed_expert_forward(x8.astype(np.float32), wg.astype(np.float32),
                                   wu.astype(np.float32), wd.astype(np.float32))
    for k in ("G", "Z", "F"):
        np.save(ref_dir / f"expert0_T8_{k}.npy", ref[k].astype(np.float32))
    # copy stage-A frozen per-stage budget (same geometry as layer0 expert validation)
    sa_budget = WORKSPACE / "results/2026-12-19-moe-ep-A/budget/frozen_budget.json"
    shutil.copyfile(sa_budget, in_dir / "frozen_budget_stage_a.json")
    single_meta = {
        "schema": "rk1828-layer1-single-expert-case-v1", "layer": LAYER,
        "expert": 0, "doc_id": doc["doc_id"], "token_window": [8, 16], "T": 8,
        "input_path": str((in_dir / "expert0_T8_input.npy").relative_to(root)),
        "input_sha256": _sha_file(in_dir / "expert0_T8_input.npy"),
        "weights_dir": str((root / "experts/expert0/weights").relative_to(root)),
        "ref_prefix": "expert0_T8",
        "ref_dir": str(ref_dir.relative_to(root)),
        "reference_files": {f"expert0_T8_{k}.npy": _sha_file(ref_dir / f"expert0_T8_{k}.npy") for k in ("G", "Z", "F")},
        "budget_path": str((in_dir / "frozen_budget_stage_a.json").relative_to(root)),
        "budget_sha256": _sha_file(in_dir / "frozen_budget_stage_a.json"),
        "weights_sha256": {wn: _sha_file(root / f"experts/expert0/weights/packed/{wn}.packed.bin")
                           for wn in ("Wg", "Wu", "Wd")},
    }
    _write_json(in_dir / "case.json", single_meta)
    # all-experts coverage T=32 route with explicit ids covering 0..255 exactly once
    T = 32
    X = np.ascontiguousarray(fp16[32:64], dtype=np.float16)
    ids = np.zeros((T, 8), dtype=np.int32)
    for t in range(T):
        k = 0
        for c in range(4):
            for j in range(2):
                ids[t, k] = 64 * c + 2 * t + j
                k += 1
    alpha = np.tile(np.array([(s + 1) / 36.0 for s in range(8)], dtype=np.float32), (T, 1))
    MD.validate_route(X, ids, alpha, resident_experts=list(range(256)), top_k=8)
    used = sorted({int(x) for x in ids.ravel().tolist()})
    if used != list(range(256)):
        raise RuntimeError(f"coverage route does not cover 256 experts: {len(used)}")
    rdir = p1dir / "coverage_T32"
    (rdir / "reference").mkdir(parents=True, exist_ok=True)
    np.save(rdir / "X.npy", X)
    np.save(rdir / "ids.npy", ids)
    np.save(rdir / "alpha.npy", alpha)
    slot_F = np.full((T, 8, HIDDEN), np.nan, dtype=np.float32)
    t0 = time.monotonic()
    for e in range(256):
        locs = [(t, s) for t in range(T) for s in range(8) if int(ids[t, s]) == e]
        if len(locs) != 1:
            raise RuntimeError(f"expected one coverage slot for expert {e}, got {locs}")
        wg, wu, wd = MF._load_expert_weight_fp16(root, e, layer=LAYER)
        for t, s in locs:
            x = X[t:t + 1].astype(np.float32)
            f = MR.routed_expert_forward(x, wg.astype(np.float32), wu.astype(np.float32),
                                         wd.astype(np.float32))["F"]
            slot_F[t, s] = f[0]
        if (e + 1) % 32 == 0:
            print(f"[p1 coverage refs] {e+1}/256 elapsed={time.monotonic()-t0:.1f}s", flush=True)
    fused = np.zeros((T, HIDDEN), dtype=np.float32)
    for t in range(T):
        acc = np.zeros(HIDDEN, dtype=np.float32)
        for s in range(8):
            acc = (acc + np.float32(alpha[t, s]) * slot_F[t, s]).astype(np.float32)
        fused[t] = acc
    fused64 = np.sum(alpha[:, :, None] * slot_F.astype(np.float64), axis=1)
    np.save(rdir / "reference/slot_F.npy", slot_F)
    np.save(rdir / "reference/fused_fp32.npy", fused)
    np.save(rdir / "reference/fused_fp64.npy", fused64)
    cov_meta = {
        "schema": "rk1828-layer1-coverage-route-v1", "layer": LAYER,
        "name": "layer1_coverage_T32", "T": T, "H": HIDDEN, "top_k": 8,
        "description": "layer-1 real hidden slice + explicit balanced 256-expert coverage, each expert once",
        "doc_id": doc["doc_id"], "token_window": [32, 64],
        "ids_sha256": _sha_file(rdir / "ids.npy"), "alpha_sha256": _sha_file(rdir / "alpha.npy"),
        "X_sha256": _sha_file(rdir / "X.npy"),
        "reference_files": {f: _sha_file(rdir / "reference" / f)
                            for f in ("slot_F.npy", "fused_fp32.npy", "fused_fp64.npy")},
        "ids": ids.tolist(), "alpha": alpha.tolist(), "used_experts": used,
        "built_ms": round((time.monotonic() - t0) * 1000.0, 3),
    }
    _write_json(rdir / "route_meta.json", cov_meta)
    # compatibility copy at routes/<name> for rk1828_moe_full runner; extra dir outside 60-route manifest
    compat = root / "routes" / "layer1_coverage_T32"
    if not compat.exists():
        shutil.copytree(rdir, compat)
    out = {"single_expert": single_meta, "coverage": cov_meta}
    _write_json(p1dir / "manifest.json", out)
    print(json.dumps({"p1_cases": ["single_expert", "coverage_T32"],
                      "coverage_ref_ms": cov_meta["built_ms"]}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    ap.add_argument("--stage", default="infra",
                    choices=["weights", "infra", "ple", "ple-prefix", "forward-prefix", "forward", "routes", "p1-extra", "all"])
    ap.add_argument("--ple-workers", type=int, default=64)
    ap.add_argument("--expert-workers", type=int, default=12)
    ap.add_argument("--limit-docs", default="")
    args = ap.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    copy_pinned_source(root)
    if args.stage in ("weights", "infra", "all", "ple"):
        hdr = fetch_all_headers(root)
        tensors = fetch_non_expert_weights(root, hdr["headers"], hdr["meta"])
        rs = build_router_shared(root, tensors)
        spec = init_ple_spec_and_cache(root, hdr["headers"], hdr["meta"], tensors)
        if args.stage in ("infra", "all"):
            fetch_layer1_experts(root, hdr["headers"], hdr["meta"], workers=args.expert_workers)
        if args.stage in ("ple", "all"):
            limit_docs = [x for x in args.limit_docs.split(",") if x] or None
            fetch_ple_rows_for_docs(root, spec, workers=args.ple_workers, limit_docs=limit_docs)
        print(json.dumps({"stage": args.stage, "root": str(root), "layer": LAYER,
                          "tensors": tensors["count"], "tensor_bytes": tensors["total_bytes"],
                          "ple_shards": len(spec["shards"]),
                          "ple_physical_files": spec["physical_file_count"]}, indent=2))
    elif args.stage == "ple-prefix":
        spec = _read_json(root / "source/ple/ple_spec.json")
        limit_docs = [x for x in args.limit_docs.split(",") if x] or ["encyclopedia_dev"]
        rep = fetch_ple_rows_for_docs(root, spec, workers=args.ple_workers, limit_docs=limit_docs)
        print(json.dumps({"stage": "ple-prefix", "unique": rep["unique_ids_docs"],
                          "total": rep["total_ids_docs"], "ranges": rep["range_merging"]["ranges_this_run"]}, indent=2))
    elif args.stage == "forward-prefix":
        res = compute_prefix_check(root, doc_id=args.limit_docs.split(",")[0] if args.limit_docs else "encyclopedia_dev")
        print(json.dumps(res, indent=2)[:4000])
    elif args.stage == "forward":
        # Always run the short-prefix gate first, then all docs.
        pfx = compute_prefix_check(root, doc_id=args.limit_docs.split(",")[0] if args.limit_docs else "encyclopedia_dev")
        if not pfx["ngram_ids_equal_independent_python"] or not pfx["layer1_mlp_input_finite"]:
            raise RuntimeError("layer1 prefix check failed")
        man = extract_all_docs(root, prefix_only=False)
        print(json.dumps({"stage": "forward", "docs": len(man["docs"]),
                          "elapsed_s": man["elapsed_s"]}, indent=2))
    elif args.stage == "routes":
        prepare_layer1_routes(root)
    elif args.stage == "p1-extra":
        prepare_p1_device_cases(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
