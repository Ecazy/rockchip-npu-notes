#!/usr/bin/env python3
"""Prepare real-corpus hidden states for pinned Qwen4-35B-A3B layer-0 MoE block.

Fetches pinned tokenizer/corpus files and the layer-0 pre-MLP weights needed for
embedding + attn_hyper_connection + GatedDeltaNet + mlp_hyper_connection, computes
the BF16 hidden state entering layer-0 self_attn/mlp (the MoE block), converts it
to the FP16 device input contract, builds real-corpus routes, and freezes
independent routed/shared/gate/full references plus the shared B2 budget before
any device run.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path

# Match the device runtime BLAS/OpenMP threading contract for router references.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402

ARCH_ROOT = WORKSPACE / "results/2026-12-20-moe-real-corpus"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
E_ROOT = WORKSPACE / "results/2026-12-19-moe-stage-e"
MODEL_REV = MR.MODEL_REVISION  # c93e56b8...
MS_REV = MF.MS_REV             # be841953...
DS_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
HF_BASE = f"https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/{MODEL_REV}/"
MS_BASE = f"https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/{MS_REV}/"
DS_BASE = f"https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/{DS_REV}/"
HIDDEN = 2048
SEQ_TOKENS = 512
ROUTE_SPECS = [
    ("RC_T1", 0, 1),
    ("RC_T8", 8, 8),
    ("RC_T16", 16, 16),
    ("RC_T32", 32, 32),
    ("RC_T128", 384, 128),
]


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


def _http_bytes(url: str, start: int | None = None, end: int | None = None, timeout: int = 180,
                retries: int = 3) -> tuple[bytes, dict]:
    last = None
    for attempt in range(retries):
        try:
            headers = {"User-Agent": "curl/8.5.0"}
            if start is not None:
                headers["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=headers)
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                meta = {
                    "url": url, "status": int(r.status),
                    "content_range": r.headers.get("Content-Range"),
                    "content_length": r.headers.get("Content-Length"),
                    "content_type": r.headers.get("Content-Type"),
                    "etag": r.headers.get("ETag"),
                    "last_modified": r.headers.get("Last-Modified"),
                    "bytes": len(data), "sha256": _sha(data),
                    "wall_ms": round((time.time() - t0) * 1000.0, 3),
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                return data, meta
        except Exception as exc:
            last = exc
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"HTTP fetch failed {url} range={start}-{end}: {last}")


def _fetch_cached(url: str, path: Path, *, start: int | None = None, end: int | None = None,
                  meta_path: Path | None = None) -> dict:
    if path.exists():
        if meta_path is not None and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("sha256") == _sha_file(path) and meta.get("bytes") == path.stat().st_size:
                return meta
        else:
            return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha_file(path),
                    "cached": True}
    data, meta = _http_bytes(url, start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    meta["range_start"] = start
    meta["range_end"] = end
    if meta_path is not None:
        _write_json(meta_path, meta)
    return meta


# ---------------------------------------------------------------------------
# Layer-0 forward (faithful reimplementation of pinned modeling_qwen4_moe.py)
# ---------------------------------------------------------------------------
def rms_norm_grouped(x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int) -> torch.Tensor:
    input_dtype = x.dtype
    h = x.to(torch.float32).unflatten(-1, (-1, group_size))
    var = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(var + eps)
    h = h.flatten(-2) * (1.0 + weight.float())
    return h.to(input_dtype)


def rms_norm_gated(hidden_states: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
                   eps: float, activation: str = "sigmoid") -> torch.Tensor:
    input_dtype = hidden_states.dtype
    h = hidden_states.to(torch.float32)
    var = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(var + eps)
    h = weight * h.to(input_dtype)
    if activation != "sigmoid":
        raise ValueError(f"unexpected RMSNormGated activation {activation!r}")
    h = h * torch.sigmoid(gate.to(torch.float32))
    return h.to(input_dtype)


def gated_residual(hyper_input: torch.Tensor, w: dict, config: dict, *,
                   use_combine: bool = True) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    hc = int(config["hc_count"])
    eps = float(config["rms_norm_eps"])
    normed = rms_norm_grouped(hyper_input, w["hc_norm"], eps, HIDDEN)
    mix = F.silu(F.linear(normed, w["input_mix_weight_down"]) / hc)
    mix = torch.sigmoid(F.linear(mix, w["input_mix_weight_up"]))
    mix = mix.unflatten(-1, (hc, HIDDEN))
    mixed = (mix * normed.unflatten(-1, (hc, HIDDEN))).mean(dim=-2)
    if not use_combine:
        return mixed, None, None
    injection_weights = 2 * torch.sigmoid(F.linear(normed, w["block_inject_weight"]) / hc)
    return mixed, hyper_input, injection_weights


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def chunk_gated_delta_rule(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                           g: torch.Tensor, beta: torch.Tensor, chunk_size: int = 64,
                           initial_state: torch.Tensor | None = None,
                           output_final_state: bool = False,
                           use_qk_l2norm_in_kernel: bool = False):
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    scaling = query.shape[-1] ** -0.5
    query = query * scaling
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype)
    else:
        last_recurrent_state = initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + \
            key[:, :, i].transpose(-1, -2) @ v_new
    last_recurrent_state = last_recurrent_state if output_final_state else None
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return core_attn_out, last_recurrent_state


def recurrent_gated_delta_rule(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                               g: torch.Tensor, beta: torch.Tensor,
                               initial_state: torch.Tensor | None = None,
                               output_final_state: bool = False,
                               use_qk_l2norm_in_kernel: bool = False):
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query / (query.shape[-1] ** 0.5)
    if initial_state is None:
        last_recurrent_state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=value.dtype)
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
    last_recurrent_state = last_recurrent_state if output_final_state else None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def gated_delta_net(x: torch.Tensor, w: dict, config: dict) -> torch.Tensor:
    # x: [1, T, 2048] BF16
    batch_size, seq_len, _ = x.shape
    head_k_dim = int(config["linear_key_head_dim"])
    head_v_dim = int(config["linear_value_head_dim"])
    num_k_heads = int(config["linear_num_key_heads"])
    num_v_heads = int(config["linear_num_value_heads"])
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    conv_kernel = int(config["linear_conv_kernel_dim"])
    eps = float(config["rms_norm_eps"])
    activation = config.get("output_gate_type") or config["hidden_act"]
    mixed_qkv = F.linear(x, w["in_proj_qkv.weight"]).transpose(1, 2)
    z = F.linear(x, w["in_proj_z.weight"]).reshape(batch_size, seq_len, -1, head_v_dim)
    b = F.linear(x, w["in_proj_b.weight"])
    a = F.linear(x, w["in_proj_a.weight"])
    cw = w["conv1d.weight"]  # [conv_dim,1,k]
    conv_out = F.conv1d(mixed_qkv.to(cw.dtype), weight=cw,
                        bias=None, padding=conv_kernel - 1, groups=cw.shape[0])[:, :, :seq_len]
    conv_out = F.silu(conv_out).to(mixed_qkv.dtype)
    mixed_qkv = conv_out.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, head_v_dim)
    beta = b.sigmoid()
    g = -w["A_log"].float().exp() * F.softplus(a.float() + w["dt_bias"].float())
    core_attn_out, _ = chunk_gated_delta_rule(
        query, key, value, g=g, beta=beta, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=True)
    core_attn_out = core_attn_out.reshape(-1, head_v_dim)
    z = z.reshape(-1, head_v_dim)
    core_attn_out = rms_norm_gated(core_attn_out, z, w["norm.weight"], eps, activation=activation)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
    return F.linear(core_attn_out, w["out_proj.weight"])


def compute_layer0_mlp_input(embed_sequence: torch.Tensor, weights: dict, config: dict) -> tuple[torch.Tensor, dict]:
    hc = int(config["hc_count"])
    hidden = embed_sequence.repeat(1, 1, hc)  # [1, T, 4*2048]
    # layer 0 has no PLE (ple_layer_ids == [2])
    mixed_attn, hyper_input, attn_inject = gated_residual(
        hidden, weights["attn_hyper_connection"], config, use_combine=True)
    attn_out = gated_delta_net(mixed_attn, weights["linear_attn"], config)
    injection = attn_out.unsqueeze(-2) * attn_inject.unsqueeze(-1)
    hidden = hyper_input + injection.flatten(-2)
    mixed_mlp, hyper_input2, mlp_inject = gated_residual(
        hidden, weights["mlp_hyper_connection"], config, use_combine=True)
    diag = {
        "mixed_attn_dtype": str(mixed_attn.dtype), "attn_out_dtype": str(attn_out.dtype),
        "hidden_after_attn_dtype": str(hidden.dtype), "mixed_mlp_dtype": str(mixed_mlp.dtype),
        "mlp_inject_shape": list(mlp_inject.shape),
    }
    return mixed_mlp, diag


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------
def fetch_sources(root: Path) -> dict:
    tok_dir = root / "source/tokenizer"
    corpus_dir = root / "source/corpus"
    shard_dir = root / "source/shard_headers"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for fn in ("tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py",
               "encoding_qwen4.py", "README-tokenizer.md", "config.json"):
        path = tok_dir / fn
        meta[fn] = _fetch_cached(HF_BASE + fn, path, meta_path=path.with_suffix(path.suffix + ".fetch.json"))
    corpus_path = corpus_dir / "wikitext-2-raw-validation.parquet"
    meta["wikitext_validation_parquet"] = _fetch_cached(
        DS_BASE + "wikitext-2-raw-v1/validation-00000-of-00001.parquet", corpus_path,
        meta_path=corpus_path.with_suffix(corpus_path.suffix + ".fetch.json"))
    ds_api = corpus_dir / "wikitext_dataset_api.json"
    meta["wikitext_dataset_api"] = _fetch_cached(
        "https://hf-mirror.com/api/datasets/Salesforce/wikitext", ds_api,
        meta_path=ds_api.with_suffix(ds_api.suffix + ".fetch.json"))
    return meta


def fetch_layer0_weights(root: Path, token_ids: list[int]) -> tuple[dict, dict]:
    wdir = root / "source/weights"
    hdir = root / "source/shard_headers_ms"
    hdir.mkdir(parents=True, exist_ok=True)
    wdir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((WORKSPACE / "results/2026-12-19-moe-ep-A/source/model.safetensors.index.json").read_text())["weight_map"]
    needed = [k for k in idx if k.startswith("model.language_model.layers.0.") and
              ".mlp.experts." not in k and ".mlp.gate." not in k and ".mlp.shared_expert" not in k]
    embed_key = "model.language_model.embed_tokens.weight"
    shards = sorted({idx[k] for k in needed} | {idx[embed_key]})
    headers = {}
    shard_meta = {}
    for shard in shards:
        cache_meta = hdir / (shard + ".meta.json")
        raw_header_path = hdir / (shard + ".header.bin")
        if raw_header_path.exists() and cache_meta.exists():
            hm = json.loads(cache_meta.read_text())
            raw = raw_header_path.read_bytes()
            if _sha(raw) != hm.get("header_sha256"):
                raw_header_path.unlink()
        if not raw_header_path.exists():
            url = MS_BASE + shard
            h8, m8 = _http_bytes(url, 0, 7)
            n = struct.unpack("<Q", h8)[0]
            hb, mh = _http_bytes(url, 8, 8 + n - 1)
            raw_header_path.write_bytes(hb)
            hm = {"shard": shard, "url": url, "header_len": int(n), "data_start": int(8 + n),
                  "header_sha256": _sha(hb), "header_fetch": mh, "first8_sha256": _sha(h8),
                  "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            _write_json(cache_meta, hm)
        else:
            hm = json.loads(cache_meta.read_text())
        header = json.loads(raw_header_path.read_bytes())
        headers[shard] = header
        shard_meta[shard] = hm
    # Compare shard header tensors against cached HF-mirror header JSON when available.
    hf_header_dir = WORKSPACE / "results/2026-12-19-moe-ep-A/source/shard_headers"
    for shard in shards:
        p = hf_header_dir / (shard + ".header.json")
        if p.exists():
            old = json.loads(p.read_text())
            if isinstance(old, dict) and len(old) > 32:
                if json.dumps(old, sort_keys=True) != json.dumps(headers[shard], sort_keys=True):
                    raise RuntimeError(f"modelscope vs hf shard header mismatch for {shard}")
                shard_meta[shard]["matches_cached_hf_header"] = True
    tensor_meta = {}

    def fetch_tensor(key: str) -> tuple[str, dict]:
        shard = idx[key]
        ent = headers[shard][key]
        if ent["dtype"] != "BF16":
            raise RuntimeError(f"expected BF16 tensor {key}, got {ent}")
        s, e = ent["data_offsets"]
        nbytes = int(e - s)
        safe = key.replace(".", "__")
        path = wdir / f"{safe}.bin"
        mpath = wdir / f"{safe}.meta.json"
        if path.exists() and mpath.exists():
            m = json.loads(mpath.read_text())
            if m.get("sha256") == _sha_file(path) and m.get("bytes") == path.stat().st_size:
                return key, m
        data_start = int(shard_meta[shard]["data_start"])
        abs_s, abs_e = data_start + int(s), data_start + int(e) - 1
        data, fetch_meta = _http_bytes(MS_BASE + shard, abs_s, abs_e, timeout=300)
        if len(data) != nbytes:
            raise RuntimeError(f"short tensor fetch {key}: {len(data)} != {nbytes}")
        path.write_bytes(data)
        m = {
            "key": key, "path": str(path.relative_to(root)), "shard": shard,
            "shape": ent["shape"], "dtype": ent["dtype"], "data_offsets": [int(s), int(e)],
            "file_range": [abs_s, abs_e], "bytes": nbytes, "sha256": _sha(data),
            "fetch": fetch_meta,
        }
        _write_json(mpath, m)
        return key, m

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for key, m in pool.map(fetch_tensor, needed):
            tensor_meta[key] = m
    # Embedding rows for unique token ids appear in the real-corpus sequence.
    embed_ent = headers[idx[embed_key]][embed_key]
    if embed_ent["dtype"] != "BF16" or embed_ent["shape"] != [248320, HIDDEN]:
        raise RuntimeError(f"unexpected embed_tokens header {embed_ent}")
    row_bytes = HIDDEN * 2
    es, ee = embed_ent["data_offsets"]
    edata_start = int(shard_meta[idx[embed_key]]["data_start"])
    row_dir = wdir / "embed_rows"
    row_dir.mkdir(parents=True, exist_ok=True)
    unique_ids = sorted(set(int(t) for t in token_ids))

    def fetch_row(tid: int) -> tuple[int, dict]:
        path = row_dir / f"tok_{tid:06d}.bin"
        mpath = row_dir / f"tok_{tid:06d}.meta.json"
        if path.exists() and mpath.exists():
            m = json.loads(mpath.read_text())
            if m.get("sha256") == _sha_file(path) and m.get("bytes") == row_bytes:
                return tid, m
        abs_s = edata_start + int(es) + tid * row_bytes
        abs_e = abs_s + row_bytes - 1
        data, fetch_meta = _http_bytes(MS_BASE + idx[embed_key], abs_s, abs_e, timeout=120)
        if len(data) != row_bytes:
            raise RuntimeError(f"short embedding row {tid}: {len(data)} != {row_bytes}")
        path.write_bytes(data)
        m = {"token_id": int(tid), "path": str(path.relative_to(root)), "shard": idx[embed_key],
             "shape": [HIDDEN], "dtype": "BF16", "file_range": [abs_s, abs_e],
             "bytes": row_bytes, "sha256": _sha(data), "fetch": fetch_meta}
        _write_json(mpath, m)
        return tid, m

    rows_meta = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for tid, m in pool.map(fetch_row, unique_ids):
            rows_meta[tid] = m
    return {
        "shards": shard_meta, "tensors": tensor_meta,
        "embed_key": embed_key, "embed_header": embed_ent,
        "embed_rows": rows_meta, "unique_token_count": len(unique_ids),
        "source_mirror": {"modelscope_revision": MS_REV, "hf_pinned_revision": MODEL_REV,
                          "modelscope_base": MS_BASE},
    }, headers


def tokenize_corpus(root: Path) -> dict:
    from tiktoken.load import load_tiktoken_bpe
    import tiktoken
    tok_dir = root / "source/tokenizer"
    cfg = json.loads((tok_dir / "tokenizer_config.json").read_text())
    ranks = load_tiktoken_bpe(str(tok_dir / "tiktoken.model"))
    special = {}
    for tid, obj in cfg["added_tokens_decoder"].items():
        special[obj["content"] if isinstance(obj, dict) else str(obj)] = int(tid)
    used = set(special.values()) | set(ranks.values())
    for tid in range(248044, 248320):
        if tid not in used:
            special[f"<|reserved_token_{tid}|>"] = tid
    pat_str = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    enc = tiktoken.Encoding(name="qwen4", pat_str=pat_str, mergeable_ranks=ranks,
                            special_tokens=special)
    if enc.n_vocab != 248320:
        raise RuntimeError(f"unexpected vocab size {enc.n_vocab}")
    table = pq.read_table(root / "source/corpus/wikitext-2-raw-validation.parquet")
    rows = table.to_pylist()
    # First article in validation split: rows starting at 1 until next top-level article heading.
    article_rows = []
    for i in range(1, len(rows)):
        s = rows[i]["text"]
        if s.startswith(" = ") and not s.startswith(" = = ") and article_rows:
            break
        article_rows.append((i, s))
    article_text = "".join(s for _, s in article_rows)
    ids_all = enc.encode(article_text, disallowed_special=())
    ids = ids_all[:SEQ_TOKENS]
    decoded = enc.decode(ids)
    corpus_dir = root / "source/corpus"
    (corpus_dir / "article_0_text.txt").write_text(article_text, encoding="utf-8")
    (corpus_dir / "corpus_512_tokens.txt").write_text(decoded, encoding="utf-8")
    meta = {
        "dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "validation",
        "dataset_revision": DS_REV, "source_file": "source/corpus/wikitext-2-raw-validation.parquet",
        "source_parquet_sha256": _sha_file(corpus_dir / "wikitext-2-raw-validation.parquet"),
        "article_row_indices": [i for i, _ in article_rows],
        "article_char_count": len(article_text),
        "article_text_sha256": _sha(article_text.encode("utf-8")),
        "article_token_count_full": len(ids_all),
        "used_token_count": len(ids),
        "used_token_ids": [int(x) for x in ids],
        "used_token_ids_sha256": _sha(struct.pack(f"<{len(ids)}I", *ids)),
        "decoded_used_text_sha256": _sha(decoded.encode("utf-8")),
        "tokenizer": {
            "class": "Qwen4Tokenizer", "model_revision": MODEL_REV,
            "tiktoken_model_sha256": _sha_file(tok_dir / "tiktoken.model"),
            "tokenizer_config_sha256": _sha_file(tok_dir / "tokenizer_config.json"),
            "tokenization_qwen4_py_sha256": _sha_file(tok_dir / "tokenization_qwen4.py"),
            "pat_str": pat_str, "vocab_size": int(enc.n_vocab),
            "encoding_method": "tiktoken.Encoding with Qwen4Tokenizer pat_str + all special/reserved slots; encode(disallowed_special=())",
        },
        "preprocessing": "first 512 token ids of first WikiText-2 validation article (rows 1..46, article title 'Homarus gammarus'); no chat template or special prefix tokens added",
    }
    _write_json(corpus_dir / "corpus_tokens_512.json", meta)
    return meta


def extract_hidden_states(root: Path, token_meta: dict, weights_meta: dict) -> dict:
    tok_dir = root / "source/tokenizer"
    cfg_full = json.loads((tok_dir / "config.json").read_text())
    config = cfg_full["text_config"]
    if config["hc_count"] != 4 or config["hidden_size"] != HIDDEN or config["ple_layer_ids"] != [2]:
        raise RuntimeError(f"unexpected config for layer0 extraction: {config}")
    labels = {
        "attn_hyper_connection": "model.language_model.layers.0.attn_hyper_connection",
        "linear_attn": "model.language_model.layers.0.linear_attn",
        "mlp_hyper_connection": "model.language_model.layers.0.mlp_hyper_connection",
    }
    weights = {group: {} for group in labels}
    for key, m in weights_meta["tensors"].items():
        for group, prefix in labels.items():
            if key.startswith(prefix + "."):
                short = key[len(prefix) + 1:]
                if short.endswith(".weight") and any(short.startswith(f"{n}.") for n in
                                                      ("in_proj", "out_proj", "conv1d", "norm",
                                                       "input_mix", "block_inject")):
                    name = short
                else:
                    name = short
                raw = (root / m["path"]).read_bytes()
                bits = np.frombuffer(raw, dtype="<u2").reshape(m["shape"]).copy()
                weights[group][name] = torch.from_numpy(bits).view(torch.bfloat16)
                break
    # Explicit aliases matching the lookup keys used by the forward functions.
    # Keys already retain their suffix (e.g., 'hc_norm.weight', 'in_proj_qkv.weight').
    for g, req in {
        "attn_hyper_connection": ["hc_norm.weight", "input_mix_weight_down.weight",
                                  "input_mix_weight_up.weight", "block_inject_weight.weight"],
        "linear_attn": ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight",
                        "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"],
        "mlp_hyper_connection": ["hc_norm.weight", "input_mix_weight_down.weight",
                                 "input_mix_weight_up.weight", "block_inject_weight.weight"],
    }.items():
        missing = [x for x in req if x not in weights[g]]
        if missing:
            raise RuntimeError(f"missing weights for {g}: {missing}; got {sorted(weights[g])}")
    # Build forward weight dicts with the exact names used by gated_residual/gated_delta_net.
    fw = {
        "attn_hyper_connection": {
            "hc_norm": weights["attn_hyper_connection"]["hc_norm.weight"],
            "input_mix_weight_down": weights["attn_hyper_connection"]["input_mix_weight_down.weight"],
            "input_mix_weight_up": weights["attn_hyper_connection"]["input_mix_weight_up.weight"],
            "block_inject_weight": weights["attn_hyper_connection"]["block_inject_weight.weight"],
        },
        "linear_attn": {
            "in_proj_qkv.weight": weights["linear_attn"]["in_proj_qkv.weight"],
            "in_proj_z.weight": weights["linear_attn"]["in_proj_z.weight"],
            "in_proj_b.weight": weights["linear_attn"]["in_proj_b.weight"],
            "in_proj_a.weight": weights["linear_attn"]["in_proj_a.weight"],
            "conv1d.weight": weights["linear_attn"]["conv1d.weight"],
            "A_log": weights["linear_attn"]["A_log"],
            "dt_bias": weights["linear_attn"]["dt_bias"],
            "norm.weight": weights["linear_attn"]["norm.weight"],
            "out_proj.weight": weights["linear_attn"]["out_proj.weight"],
        },
        "mlp_hyper_connection": {
            "hc_norm": weights["mlp_hyper_connection"]["hc_norm.weight"],
            "input_mix_weight_down": weights["mlp_hyper_connection"]["input_mix_weight_down.weight"],
            "input_mix_weight_up": weights["mlp_hyper_connection"]["input_mix_weight_up.weight"],
            "block_inject_weight": weights["mlp_hyper_connection"]["block_inject_weight.weight"],
        },
    }
    # Build embedding sequence from fetched rows for the 512-token corpus.
    ids = token_meta["used_token_ids"]
    row_bytes = HIDDEN * 2
    emb = torch.empty((1, len(ids), HIDDEN), dtype=torch.bfloat16)
    for i, tid in enumerate(ids):
        m = weights_meta["embed_rows"][str(tid)] if str(tid) in weights_meta["embed_rows"] else weights_meta["embed_rows"][tid]
        raw = (root / m["path"]).read_bytes()
        if len(raw) != row_bytes:
            raise RuntimeError(f"short embedding row {tid}")
        bits = np.frombuffer(raw, dtype="<u2").copy()
        emb[0, i] = torch.from_numpy(bits).view(torch.bfloat16)
    t0 = time.monotonic()
    with torch.no_grad():
        hidden, diag = compute_layer0_mlp_input(emb, fw, config)
    fwd_ms = (time.monotonic() - t0) * 1000.0
    if hidden.shape != (1, SEQ_TOKENS, HIDDEN) or hidden.dtype != torch.bfloat16:
        raise RuntimeError(f"unexpected hidden output {hidden.shape} {hidden.dtype}")
    if not torch.isfinite(hidden).all():
        raise RuntimeError("layer0 hidden states contain non-finite values")
    # Cross-check chunked delta rule against recurrent implementation on a short slice.
    x_small = emb[:, :16, :].repeat(1, 1, int(config["hc_count"]))
    mixed_small, _, _ = gated_residual(x_small, fw["attn_hyper_connection"], config)
    # Temporarily monkey-check chunk vs recurrent on the GDN projections of 16 tokens.
    with torch.no_grad():
        w = fw["linear_attn"]
        x = mixed_small
        hk = int(config["linear_key_head_dim"]); hv = int(config["linear_value_head_dim"])
        nk = int(config["linear_num_key_heads"]); nv = int(config["linear_num_value_heads"])
        qkv = F.linear(x, w["in_proj_qkv.weight"]).transpose(1, 2)
        cw = w["conv1d.weight"]
        co = F.silu(F.conv1d(qkv, weight=cw, bias=None, padding=int(config["linear_conv_kernel_dim"]) - 1,
                             groups=cw.shape[0])[:, :, :x.shape[1]]).to(qkv.dtype).transpose(1, 2)
        q, k, v = torch.split(co, [hk * nk, hk * nk, hv * nv], dim=-1)
        q = q.reshape(1, 16, -1, hk); k = k.reshape(1, 16, -1, hk); v = v.reshape(1, 16, -1, hv)
        beta = F.linear(x, w["in_proj_b.weight"]).sigmoid()
        g = -w["A_log"].float().exp() * F.softplus(F.linear(x, w["in_proj_a.weight"]).float() + w["dt_bias"].float())
        c_out, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        r_out, _ = recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        cross = float((c_out.float() - r_out.float()).abs().max().item())
    if cross > 0.05:
        raise RuntimeError(f"chunk vs recurrent delta rule mismatch: {cross}")
    out_dir = root / "source/hidden"
    out_dir.mkdir(parents=True, exist_ok=True)
    bits_np = hidden[0].view(torch.uint16).cpu().numpy().astype("<u2")
    bf16_path = out_dir / "layer0_mlp_input_bf16.bin"
    bf16_path.write_bytes(bits_np.tobytes(order="C"))
    fp16 = hidden[0].to(torch.float16).cpu().numpy().astype("<f2")
    fp16_path = out_dir / "layer0_mlp_input_fp16.npy"
    np.save(fp16_path, fp16)
    hf = hidden[0].float().cpu().numpy()
    stats = {
        "shape": list(hidden.shape), "dtype": "bfloat16",
        "finite": bool(np.isfinite(hf).all()),
        "min": float(hf.min()), "max": float(hf.max()), "mean": float(hf.mean()), "std": float(hf.std()),
        "bf16_bits_sha256": _sha(bf16_path.read_bytes()),
        "fp16_npy_sha256": _sha_file(fp16_path),
        "fp16_finite": bool(np.isfinite(fp16).all()),
        "fp32_from_bf16_vs_fp16_max_abs": float(np.max(np.abs(hf - fp16.astype(np.float32)))),
        "chunk_vs_recurrent_16tok_max_abs": cross,
        "forward_ms": round(fwd_ms, 3),
    }
    meta = {
        "schema": "rk1828-real-corpus-hidden-v1",
        "model": MR.MODEL_ID, "revision": MODEL_REV,
        "source_file": "results/2026-12-19-moe-ep-A/source/modeling_qwen4_moe.py",
        "source_file_sha256": _sha_file(WORKSPACE / "results/2026-12-19-moe-ep-A/source/modeling_qwen4_moe.py"),
        "config_sha256": _sha_file(tok_dir / "config.json"),
        "token_meta": {"used_token_ids_sha256": token_meta["used_token_ids_sha256"],
                       "decoded_used_text_sha256": token_meta["decoded_used_text_sha256"]},
        "computation": {
            "method": "faithful offline torch CPU BF16 reimplementation of pinned Qwen4MoeTextModel layer 0 prefix (embed_tokens -> repeat hc_count=4 -> attn_hyper_connection -> GatedDeltaNet linear_attention -> attn injection -> mlp_hyper_connection mixed_input), no PLE (layer 0 not in ple_layer_ids=[2]), no attention mask/cache (full-sequence causal prefill)",
            "torch_version": torch.__version__, "torch_dtype": "bfloat16",
            "torch_num_threads": int(torch.get_num_threads()),
            "blas_env": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "stop_point": "input to layer 0 mlp (Qwen4MoeTextSparseMoeBlock hidden_states)",
            "device_eval_input_preprocessing": "BF16 hidden state converted to IEEE FP16 (round-to-nearest) for frozen FP16 sublayer device input contract",
        },
        "weights": {k: {"path": v["path"], "sha256": v["sha256"], "shape": v["shape"],
                        "source_shard": v["shard"], "file_range": v["file_range"]}
                    for k, v in weights_meta["tensors"].items()},
        "forward_diag": diag,
        "stats": stats,
        "files": {"bf16_bits": {"path": str(bf16_path.relative_to(root)), "sha256": stats["bf16_bits_sha256"]},
                  "fp16_npy": {"path": str(fp16_path.relative_to(root)), "sha256": stats["fp16_npy_sha256"]}},
    }
    _write_json(out_dir / "layer0_mlp_input_meta.json", meta)
    return meta


def build_routes(root: Path) -> dict:
    # root needs experts symlink and router/shared symlinks for MF/SL helpers.
    experts_link = root / "experts"
    if not experts_link.exists():
        experts_link.symlink_to(Path("../2026-12-19-moe-stage-e/experts"), target_is_directory=True)
    if not (root / "router").exists():
        shutil.copytree(B2_ROOT / "router", root / "router")
    if not (root / "shared").exists():
        shutil.copytree(B2_ROOT / "shared", root / "shared")
    budget_dir = root / "budget"
    budget_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(B2_ROOT / "budget/frozen_budget.json", budget_dir / "frozen_budget.json")
    budget = json.loads((budget_dir / "frozen_budget.json").read_text())
    router_budget = budget["router"]
    X_fp16 = np.load(root / "source/hidden/layer0_mlp_input_fp16.npy")
    W32, wmeta = MB._load_router_weight(root)
    sw = SL.load_shared_weights(root)
    route_metas = {}
    ref_routes = {}
    for name, start, T in ROUTE_SPECS:
        X = np.ascontiguousarray(X_fp16[start:start + T], dtype=np.float16)
        if X.shape != (T, HIDDEN) or not np.isfinite(X).all():
            raise RuntimeError(f"bad real route input {name} {X.shape}")
        ind = RT.independent_router_fp32(X, W32)
        torch_fp32 = RT.torch_router_reference(X, W32, bf16=False)
        torch_bf16 = RT.torch_router_reference(X, W32, bf16=True)
        cmp = RT.compare_router_routes(ind, torch_fp32, torch_bf16, router_budget, X, W32)
        if not cmp["fp32_upstream_reference"]["ids_exact"] or cmp["fp32_upstream_reference"]["ids_slot_mismatches"] != 0:
            raise RuntimeError(f"real route {name} FP32 router IDs mismatch torch reference")
        for key in ("logits", "probs", "top8_weights"):
            if not cmp["fp32_upstream_reference"][key]["ok"]:
                raise RuntimeError(f"real route {name} router budget failed {key}")
        rdir = root / "routes" / name
        (rdir / "reference").mkdir(parents=True, exist_ok=True)
        np.save(rdir / "X.npy", X)
        np.save(rdir / "ids.npy", np.ascontiguousarray(ind["ids"], dtype=np.int32))
        np.save(rdir / "alpha.npy", np.ascontiguousarray(ind["alpha"], dtype=np.float32))
        np.save(rdir / "logits.npy", np.ascontiguousarray(ind["logits"], dtype=np.float32))
        np.save(rdir / "router_probs.npy", np.ascontiguousarray(ind["probs"], dtype=np.float32))
        np.save(rdir / "torch_logits.npy", np.ascontiguousarray(torch_fp32["logits"], dtype=np.float32))
        np.save(rdir / "torch_probs.npy", np.ascontiguousarray(torch_fp32["probs"], dtype=np.float32))
        np.save(rdir / "torch_ids.npy", np.ascontiguousarray(torch_fp32["ids"], dtype=np.int32))
        np.save(rdir / "torch_alpha.npy", np.ascontiguousarray(torch_fp32["alpha"], dtype=np.float32))
        counts = np.bincount(ind["ids"].reshape(-1), minlength=256)
        meta_route = {
            "name": name, "T": int(T),
            "description": f"real-corpus WikiText-2 validation article 0 (Homarus gammarus) hidden states entering layer0 MoE block, tokens[{start}:{start + T}] converted BF16->FP16 (token windows fixed before device; each route passes frozen FP32 router reference alignment under single-thread BLAS matching device runtime)",
            "token_start": int(start), "token_end": int(start + T),
            "X_sha256": _sha(X.tobytes()),
            "ids_sha256": _sha_file(rdir / "ids.npy"),
            "alpha_sha256": _sha_file(rdir / "alpha.npy"),
            "torch_logits_sha256": _sha_file(rdir / "torch_logits.npy"),
            "torch_ids_sha256": _sha_file(rdir / "torch_ids.npy"),
            "torch_alpha_sha256": _sha_file(rdir / "torch_alpha.npy"),
            "router_weight_sha256": wmeta["sha256"],
            "source_input": "real-corpus hidden state (not synthetic)",
            "load": {
                "used_experts": int(np.count_nonzero(counts)),
                "min_count": int(counts.min()), "max_count": int(counts.max()),
                "mean_count": float(counts.mean()), "std_count": float(counts.std()),
                "max_expert_count_gt_M": int(counts.max()) > 8,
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
        _write_json(rdir / "route_meta.json", meta_route)
        route_metas[name] = meta_route
        ref_routes[name] = {"X": X, "ids": ind["ids"], "alpha": ind["alpha"]}
    # Routed expert references (converted FP16 weights, independent sequential FP32).
    t_ref0 = time.time()
    MF._build_all_references(root, ref_routes)
    routed_ref_ms = (time.time() - t_ref0) * 1000.0
    # Shared/gate/full references matching B2 definition.
    route_metas_out = {}
    for name, start, T in ROUTE_SPECS:
        rdir = root / "routes" / name
        X = np.load(rdir / "X.npy")
        x32 = X.astype(np.float32)
        routed_Y = np.load(rdir / "reference/fused_fp32.npy")
        t0 = time.time()
        shared_F = MR.routed_expert_forward(x32, sw["wg_fp32"], sw["wu_fp32"], sw["wd_fp32"])["F"].astype(np.float32)
        shared_F_raw = MR.routed_expert_forward(x32, sw["wg_bf32"], sw["wu_bf32"], sw["wd_bf32"])["F"].astype(np.float32)
        gate_logit = MR.sequential_fp32_matmul(x32, np.ascontiguousarray(sw["gate_w32"].T)).astype(np.float32)
        gate_sig = MR.sigmoid_fp32(gate_logit).astype(np.float32)
        gated = (gate_sig * shared_F).astype(np.float32)
        Y_full = (routed_Y + gated).astype(np.float32)
        gated_raw = (gate_sig * shared_F_raw).astype(np.float32)
        Y_full_raw = (routed_Y + gated_raw).astype(np.float32)
        ref_ms = (time.time() - t0) * 1000.0
        cpu_rt = SL.shared_forward_runtime_cpu(X, sw)
        Y_cpu_rt = (routed_Y + cpu_rt["gated_shared"]).astype(np.float32)
        # torch FP32 crosscheck
        xt = torch.from_numpy(x32)
        wgt = torch.from_numpy(np.ascontiguousarray(sw["wg_fp32"].T))
        wut = torch.from_numpy(np.ascontiguousarray(sw["wu_fp32"].T))
        wdt = torch.from_numpy(np.ascontiguousarray(sw["wd_fp32"].T))
        gt = F.linear(xt, wgt); ut = F.linear(xt, wut)
        zt = F.silu(gt) * ut
        Ft = F.linear(zt, wdt).numpy().astype(np.float32)
        gate_lt = F.linear(xt, torch.from_numpy(np.ascontiguousarray(sw["gate_w32"]))).numpy().astype(np.float32)
        gate_st = torch.sigmoid(torch.from_numpy(gate_lt)).numpy().astype(np.float32)
        Y_torch = (routed_Y + gate_st * Ft).astype(np.float32)
        np.save(rdir / "reference/shared_F_fp32.npy", shared_F)
        np.save(rdir / "reference/shared_F_raw_bf16_fp32.npy", shared_F_raw)
        np.save(rdir / "reference/gate_logit_fp32.npy", gate_logit)
        np.save(rdir / "reference/gate_sigmoid_fp32.npy", gate_sig)
        np.save(rdir / "reference/gated_shared_fp32.npy", gated)
        np.save(rdir / "reference/Y_full_fp32.npy", Y_full)
        np.save(rdir / "reference/Y_full_raw_bf16_shared_fp32.npy", Y_full_raw)
        stats = {
            "shared_F_max_abs_cpu_rt_vs_seq": float(np.max(np.abs(cpu_rt["shared_F"] - shared_F))),
            "shared_F_max_ratio_cpu_rt": float(np.max(np.abs(cpu_rt["shared_F"] - shared_F) /
                                                       np.maximum(2e-3 + 2e-4 * np.abs(shared_F), 1e-30))),
            "gate_sig_max_abs_cpu_rt_vs_seq": float(np.max(np.abs(cpu_rt["gate_sigmoid"] - gate_sig))),
            "Y_full_max_abs_cpu_rt_vs_seq": float(np.max(np.abs(Y_cpu_rt - Y_full))),
            "shared_F_max_abs_torch_vs_seq": float(np.max(np.abs(Ft - shared_F))),
            "gate_sig_max_abs_torch_vs_seq": float(np.max(np.abs(gate_st - gate_sig))),
            "Y_full_max_abs_torch_vs_seq": float(np.max(np.abs(Y_torch - Y_full))),
            "shared_F_max_abs_raw_bf16_vs_fp16": float(np.max(np.abs(shared_F_raw - shared_F))),
            "shared_F_max_ratio_raw_bf16_vs_fp16": float(np.max(np.abs(shared_F_raw - shared_F) /
                                                                  np.maximum(0.01 + 0.002 * np.abs(shared_F), 1e-30))),
            "Y_full_max_abs_raw_bf16_shared_vs_fp16_ref": float(np.max(np.abs(Y_full_raw - Y_full))),
            "reference_ms": round(ref_ms, 3),
        }
        meta = dict(route_metas[name])
        meta["reference_files"] = {p.name: _sha_file(p) for p in sorted((rdir / "reference").iterdir()) if p.is_file()}
        meta["stats"] = stats
        meta["definition"] = "Y_full = routed_top8_fp32 + sigmoid(shared_expert_gate_fp32(X)) * shared_expert_fp32(X); routed uses converted-FP16 CPU FP32 sequential reference; shared uses converted-FP16 FP32 sequential reference"
        _write_json(rdir / "route_meta.json", meta)
        route_metas_out[name] = meta
    return {
        "routes": route_metas_out,
        "budget_sha256": _sha_file(budget_dir / "frozen_budget.json"),
        "routed_reference_ms": round(routed_ref_ms, 3),
        "router_weight": {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]},
    }


def prepare(root: Path) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fetch_meta = fetch_sources(root)
    # Enforce pinned source hashes (pinned revision raw files / parquet).
    expected = {
        "source/tokenizer/tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        "source/tokenizer/tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
        "source/tokenizer/config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
        "source/corpus/wikitext-2-raw-validation.parquet": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    }
    for rel, want in expected.items():
        got = _sha_file(root / rel)
        if got != want:
            raise RuntimeError(f"pinned source hash mismatch {rel}: {got} != {want}")
    token_meta = tokenize_corpus(root)
    weights_meta, _headers = fetch_layer0_weights(root, token_meta["used_token_ids"])
    _write_json(root / "source/layer0_weights_meta.json", weights_meta)
    hidden_meta = extract_hidden_states(root, token_meta, weights_meta)
    routes_meta = build_routes(root)
    manifest = {
        "schema": "rk1828-real-corpus-prepare-v1",
        "frozen_before_device_run": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": MR.MODEL_ID, "revision": MODEL_REV,
        "source_fetch": fetch_meta,
        "corpus_tokenization": token_meta,
        "layer0_weights": weights_meta,
        "hidden_states": hidden_meta,
        "routes": routes_meta["routes"],
        "budget_sha256": routes_meta["budget_sha256"],
        "router_weight": routes_meta["router_weight"],
        "timings_ms": {"routed_reference": routes_meta["routed_reference_ms"]},
        "distinction": {
            "real_corpus_hidden_states": True,
            "source_text": "WikiText-2 raw validation, dataset revision b08601e04326c79dfdd32d625aee71d232d685c3, first article rows 1..46",
            "model_weights": "pinned Qwen4-35B-A3B, config hash matches HF pinned revision c93e56b8...; tensor slices fetched from ModelScope mirror revision be841953... (same revision used by frozen Stage-E expert weights)",
            "preprocess": "first 512 Qwen4 token ids of article text, BF16 layer-0 prefix (no PLE for layer 0), hidden state entering mlp block saved BF16 and converted to FP16 for existing device input contract",
        },
    }
    _write_json(root / "prepare_manifest.json", manifest)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ARCH_ROOT)
    ap.add_argument("--suite", default="single", choices=["single", "cross-corpus-layer0"],
                    help="single preserves the C-1953 workflow; cross-corpus-layer0 prepares the 12-document layer-0 matrix")
    a = ap.parse_args()
    if a.suite == "cross-corpus-layer0":
        import rk1828_cross_corpus as CC
        m = CC.prepare_matrix(a.root)
        print(json.dumps({
            "ok": True, "schema": m["schema"], "layer": m["layer"],
            "docs": [(d["doc_id"], d["domain"], d["role"]) for d in m["docs"]],
            "route_count": len(m["routes"]),
            "control_routes": list(m["control_routes"]),
            "budget_sha256": m["budget_sha256"],
            "timings_ms": m["timings_ms"],
        }, indent=2))
        return 0
    m = prepare(a.root)
    print(json.dumps({
        "ok": True, "schema": m["schema"],
        "hidden_stats": m["hidden_states"]["stats"],
        "routes": {k: {"T": v["T"], "load": v["load"]} for k, v in m["routes"].items()},
        "budget_sha256": m["budget_sha256"],
    }, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
