#!/usr/bin/env python3
"""Layer-0 cross-corpus matrix preparation and evaluation helpers.

Extends the single-document real-corpus workflow to the frozen 12-document
encyclopedia/code/dialogue matrix from docs/moe-corpus-layer-plan.md while
preserving the original real-corpus archive and commands.  This module only
prepares/evaluates layer 0; it does not download layer 1 weights.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import struct
import sys
import time
import traceback
import urllib.request
from collections import Counter, OrderedDict
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from jinja2 import Template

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
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_real_corpus_prepare as RP  # noqa: E402

ARCH_ROOT = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
OLD_REAL_ROOT = WORKSPACE / "results/2026-12-20-moe-real-corpus"
B2_ROOT = WORKSPACE / "results/2026-12-19-moe-baseline2"
E_ROOT = WORKSPACE / "results/2026-12-19-moe-stage-e"
MODEL_REV = MR.MODEL_REVISION
MS_REV = MF.MS_REV
DS_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
HH_REV = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
HF_BASE = f"https://hf-mirror.com/Qwen/Qwen4-35B-A3B/resolve/{MODEL_REV}/"
MS_BASE = f"https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/{MS_REV}/"
DS_BASE = f"https://hf-mirror.com/datasets/Salesforce/wikitext/resolve/{DS_REV}/"
HH_BASE = f"https://hf-mirror.com/datasets/Anthropic/hh-rlhf/resolve/{HH_REV}/"
HIDDEN = 2048
SEQ_TOKENS = 512
LAYER_INDEX = 0
DEVICE = "/dev/pcie-rkep-0000:02:00.0"
TOKEN_WINDOWS = [("T1", 0, 1), ("T8", 8, 8), ("T16", 16, 16),
                 ("T32", 32, 32), ("T128", 384, 128)]
DOMAINS = ("encyclopedia", "code", "dialogue")
SEEDS = {"encyclopedia": 2026122001, "code": 2026122002, "dialogue": 2026122003}
CODE_SPECS = [
    {"project": "click", "repo": "pallets/click", "commit": "874ca2bc1c30d93a4ac6e36a15ed685eafe89097",
     "tag": "8.1.7", "path": "src/click/exceptions.py", "license_path": "LICENSE.rst",
     "license_spdx": "BSD-3-Clause"},
    {"project": "requests", "repo": "psf/requests", "commit": "0e322af87745eff34caffe4df68456ebc20d9068",
     "tag": "v2.32.3", "path": "src/requests/utils.py", "license_path": "LICENSE",
     "license_spdx": "Apache-2.0"},
    {"project": "jinja", "repo": "pallets/jinja", "commit": "15206881c006c79667fe5154fe80c01c65410679",
     "tag": "3.1.6", "path": "src/jinja2/utils.py", "license_path": "LICENSE.txt",
     "license_spdx": "BSD-3-Clause"},
    {"project": "urllib3", "repo": "urllib3/urllib3", "commit": "aaab4eccc10c965897540b21e15f11859d0b62e7",
     "tag": "2.5.0", "path": "src/urllib3/util/url.py", "license_path": "LICENSE.txt",
     "license_spdx": "MIT"},
]
ARMS = OrderedDict([
    ("A", {"name": "baseline_m8", "m4_bucket": False, "chain_mode": False}),
    ("B", {"name": "m4_bucket", "m4_bucket": True, "chain_mode": False}),
    ("C", {"name": "m4_bucket_chain2", "m4_bucket": True, "chain_mode": True}),
])
PERMUTATIONS = [("A", "B", "C"), ("A", "C", "B"), ("B", "A", "C"),
                ("B", "C", "A"), ("C", "A", "B"), ("C", "B", "A")]
CONTROL_ROUTE_IDS = ["RC_T1", "RC_T8", "RC_T16", "RC_T32", "RC_T128"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(p: Path) -> str:
    return RP._sha_file(p)


def _write_json(p: Path, o) -> None:
    RP._write_json(p, o)


def _fetch_retry(url: str, *, timeout: int = 90, retries: int = 4) -> tuple[bytes, dict]:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                meta = {
                    "url": url, "status": int(r.status),
                    "content_length": r.headers.get("Content-Length"),
                    "content_type": r.headers.get("Content-Type"),
                    "etag": r.headers.get("ETag"),
                    "last_modified": r.headers.get("Last-Modified"),
                    "bytes": len(data), "sha256": _sha(data),
                    "wall_ms": round((time.time() - t0) * 1000.0, 3),
                    "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "attempt": attempt,
                }
                return data, meta
        except Exception as exc:
            last = exc
            time.sleep(2.0 + attempt)
    raise RuntimeError(f"HTTP fetch failed {url}: {last}")


def _fetch_file(url: str, path: Path, *, timeout: int = 90, retries: int = 4) -> dict:
    path = path.resolve()
    mpath = path.with_suffix(path.suffix + ".fetch.json")
    if path.exists() and mpath.exists():
        m = json.loads(mpath.read_text())
        if m.get("sha256") == _sha_file(path) and m.get("bytes") == path.stat().st_size:
            return m
    if path.exists() and not mpath.exists():
        m = {"url": url, "status": None, "bytes": path.stat().st_size,
             "sha256": _sha_file(path), "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "adopted_prefetched_bytes": True}
        _write_json(mpath, m)
        return m
    data, m = _fetch_retry(url, timeout=timeout, retries=retries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    _write_json(mpath, m)
    return m


def _copy_file_checked(src: Path, dst: Path, expected_sha: str | None = None) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if expected_sha is not None and _sha_file(src) != expected_sha:
        raise RuntimeError(f"source hash mismatch {src}: {_sha_file(src)} != {expected_sha}")
    if not dst.exists() or _sha_file(dst) != _sha_file(src):
        shutil.copyfile(src, dst)
    return {"source": str(src), "path": str(dst), "bytes": dst.stat().st_size,
            "sha256": _sha_file(dst)}


# ---------------------------------------------------------------------------
# Tokenizer and layer-0 weights
# ---------------------------------------------------------------------------
def build_encoder(root: Path):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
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
    pat = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    enc = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks,
                            special_tokens=special)
    if enc.n_vocab != 248320:
        raise RuntimeError(f"unexpected vocab {enc.n_vocab}")
    return enc


def _load_weights_meta(root: Path) -> dict:
    return json.loads((root / "source/layer0_weights_meta.json").read_text())


def _ensure_embed_rows(root: Path, token_ids: list[int], weights_meta: dict) -> dict:
    """Ensure all unique token-id embedding rows are cached with verifiable metadata."""
    old_root = OLD_REAL_ROOT
    row_dir = root / "source/weights/embed_rows"
    row_dir.mkdir(parents=True, exist_ok=True)
    embed_shard = weights_meta["embed_key"] and "model-00032-of-00033.safetensors"
    ent = weights_meta["embed_header"]
    es, ee = ent["data_offsets"]
    row_bytes = HIDDEN * 2
    data_start = int(weights_meta["shards"][embed_shard]["data_start"])
    rows = weights_meta.setdefault("embed_rows", {})
    unique = sorted({int(t) for t in token_ids})

    def one(tid: int):
        m = rows.get(str(tid)) or rows.get(tid)
        path_new = row_dir / f"tok_{tid:06d}.bin"
        meta_new = row_dir / f"tok_{tid:06d}.meta.json"
        if m is not None and path_new.exists() and _sha_file(path_new) == m["sha256"] and \
                path_new.stat().st_size == m["bytes"]:
            return str(tid), m, "hit_new"
        path_old = old_root / f"source/weights/embed_rows/tok_{tid:06d}.bin"
        meta_old = old_root / f"source/weights/embed_rows/tok_{tid:06d}.meta.json"
        if m is None and path_old.exists() and meta_old.exists():
            om = json.loads(meta_old.read_text())
            if _sha_file(path_old) == om["sha256"] and path_old.stat().st_size == om["bytes"]:
                m = dict(om)
                m["path"] = str(path_new.relative_to(root))
                m["copied_from"] = str(path_old)
        if m is not None and path_old.exists() and _sha_file(path_old) == m["sha256"]:
            if not path_new.exists() or _sha_file(path_new) != m["sha256"]:
                shutil.copyfile(path_old, path_new)
                _write_json(meta_new, m)
            return str(tid), m, "copied_old"
        # Fetch from pinned ModelScope revision with exact byte range.
        abs_s = data_start + int(es) + tid * row_bytes
        abs_e = abs_s + row_bytes - 1
        data, fetch_meta = RP._http_bytes(MS_BASE + embed_shard, abs_s, abs_e, timeout=120)
        if len(data) != row_bytes:
            raise RuntimeError(f"short embedding row {tid}: {len(data)} != {row_bytes}")
        path_new.write_bytes(data)
        m = {"token_id": int(tid), "path": str(path_new.relative_to(root)), "shard": embed_shard,
             "shape": [HIDDEN], "dtype": "BF16", "file_range": [abs_s, abs_e],
             "bytes": row_bytes, "sha256": _sha(data), "fetch": fetch_meta}
        _write_json(meta_new, m)
        return str(tid), m, "fetched"

    updated = {}
    status_counts = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for tid, m, status in pool.map(one, unique):
            updated[tid] = m
            status_counts[status] += 1
    rows.update(updated)
    weights_meta["embed_rows"] = rows
    return {"requested_unique": len(unique), "cache_rows_total": len(rows),
            "status_counts": dict(status_counts)}


def _load_fw_weights(root: Path, weights_meta: dict) -> dict:
    weights = {g: {} for g in ("attn_hyper_connection", "linear_attn", "mlp_hyper_connection")}
    for key, m in weights_meta["tensors"].items():
        for group, prefix in {
            "attn_hyper_connection": "model.language_model.layers.0.attn_hyper_connection.",
            "linear_attn": "model.language_model.layers.0.linear_attn.",
            "mlp_hyper_connection": "model.language_model.layers.0.mlp_hyper_connection.",
        }.items():
            if key.startswith(prefix):
                short = key[len(prefix):]
                raw = (root / m["path"]).read_bytes()
                bits = np.frombuffer(raw, dtype="<u2").reshape(m["shape"]).copy()
                weights[group][short] = torch.from_numpy(bits).view(torch.bfloat16)
                break
    return {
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


def _compute_hidden(root: Path, token_ids: list[int], weights_meta: dict, fw: dict, config: dict):
    if len(token_ids) != SEQ_TOKENS:
        raise RuntimeError(f"expected {SEQ_TOKENS} tokens, got {len(token_ids)}")
    _ensure_embed_rows(root, token_ids, weights_meta)
    rows = weights_meta["embed_rows"]
    emb = torch.empty((1, SEQ_TOKENS, HIDDEN), dtype=torch.bfloat16)
    for i, tid in enumerate(token_ids):
        m = rows[str(tid)] if str(tid) in rows else rows[tid]
        raw = (root / m["path"]).read_bytes()
        if len(raw) != HIDDEN * 2 or _sha(raw) != m["sha256"]:
            raise RuntimeError(f"stale/invalid embedding row cache for token {tid}")
        bits = np.frombuffer(raw, dtype="<u2").copy()
        emb[0, i] = torch.from_numpy(bits).view(torch.bfloat16)
    with torch.no_grad():
        hidden, diag = RP.compute_layer0_mlp_input(emb, fw, config)
    if hidden.shape != (1, SEQ_TOKENS, HIDDEN) or hidden.dtype != torch.bfloat16 or not torch.isfinite(hidden).all():
        raise RuntimeError(f"invalid hidden output {hidden.shape} {hidden.dtype}")
    bits = hidden[0].view(torch.uint16).cpu().numpy().astype("<u2")
    fp16 = hidden[0].to(torch.float16).cpu().numpy().astype("<f2")
    if not np.isfinite(fp16).all():
        raise RuntimeError("non-finite FP16 hidden state")
    return hidden, bits, fp16, diag


# ---------------------------------------------------------------------------
# Corpus candidate extraction
# ---------------------------------------------------------------------------
def _render_dialogue(tpl: Template, messages: list[dict]) -> str:
    return tpl.render(messages=messages, tools=[], add_generation_prompt=False,
                      enable_thinking=False, preserve_thinking=True)


def _parse_hh_chosen(chosen: str) -> list[dict] | None:
    parts = re.split(r"\n\n(Human|Assistant): ", chosen)
    if not parts or parts[0] != "":
        return None
    msgs = []
    for j in range(1, len(parts), 2):
        if j + 1 >= len(parts):
            return None
        role = "user" if parts[j] == "Human" else "assistant"
        content = parts[j + 1]
        msgs.append({"role": role, "content": content})
    if not msgs or msgs[0]["role"] != "user" or any(m["content"].strip() == "" for m in msgs):
        return None
    return msgs


def _prepare_source_tree(root: Path) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    old_tok = OLD_REAL_ROOT / "source/tokenizer"
    new_tok = root / "source/tokenizer"
    new_tok.mkdir(parents=True, exist_ok=True)
    tokenizer_meta = {}
    for fn in ("tiktoken.model", "tokenizer_config.json", "config.json", "tokenization_qwen4.py",
               "encoding_qwen4.py", "README-tokenizer.md"):
        src = old_tok / fn
        if not src.exists():
            src = OLD_REAL_ROOT / "source/tokenizer" / fn
        # Old files live directly under source/tokenizer in the current archive.
        if not src.exists():
            src = old_tok / fn
        if not src.exists():
            # old archive fetch metadata files are .fetch.json; source filename already there
            raise RuntimeError(f"missing old tokenizer file {src}")
        dst = new_tok / fn
        if not dst.exists():
            shutil.copyfile(src, dst)
        old_meta = old_tok / (fn + ".fetch.json")
        if old_meta.exists() and not (new_tok / (fn + ".fetch.json")).exists():
            shutil.copyfile(old_meta, new_tok / (fn + ".fetch.json"))
        tokenizer_meta[fn] = {"path": str(dst.relative_to(root)), "sha256": _sha_file(dst),
                              "bytes": dst.stat().st_size}
    # chat template from pinned model revision
    ct_path = new_tok / "chat_template.jinja"
    ct_meta = _fetch_file(HF_BASE + "tokenizer-compat/chat_template.jinja", ct_path)
    tokenizer_meta["chat_template.jinja"] = {"path": str(ct_path.relative_to(root)),
                                              "sha256": _sha_file(ct_path), "bytes": ct_path.stat().st_size}
    # shared weights/tensor assets copied from frozen old real-corpus archive
    old_weights = OLD_REAL_ROOT / "source/weights"
    new_weights = root / "source/weights"
    if not new_weights.exists():
        shutil.copytree(old_weights, new_weights)
    old_wmeta = json.loads((OLD_REAL_ROOT / "source/layer0_weights_meta.json").read_text())
    # verify copied tensors match old metadata
    for key, m in old_wmeta["tensors"].items():
        p = root / m["path"]
        if not p.exists() or _sha_file(p) != m["sha256"]:
            shutil.copyfile(OLD_REAL_ROOT / m["path"], p)
        if _sha_file(p) != m["sha256"]:
            raise RuntimeError(f"copied weight hash mismatch {key}")
    # copy tokenizer/corpus/assets and old real archive metadata
    old_corpus = OLD_REAL_ROOT / "source/corpus"
    new_corpus = root / "source/corpus"
    new_corpus.mkdir(parents=True, exist_ok=True)
    parquet_src = old_corpus / "wikitext-2-raw-validation.parquet"
    parquet_dst = new_corpus / "wikitext-2-raw-validation.parquet"
    if not parquet_dst.exists():
        shutil.copyfile(parquet_src, parquet_dst)
    for suffix in (".fetch.json",):
        if (old_corpus / ("wikitext-2-raw-validation.parquet" + suffix)).exists() and \
                not (new_corpus / ("wikitext-2-raw-validation.parquet" + suffix)).exists():
            shutil.copyfile(old_corpus / ("wikitext-2-raw-validation.parquet" + suffix),
                            new_corpus / ("wikitext-2-raw-validation.parquet" + suffix))
    api_dst = new_corpus / "wikitext_dataset_api.json"
    if not api_dst.exists() and (old_corpus / "wikitext_dataset_api.json").exists():
        shutil.copyfile(old_corpus / "wikitext_dataset_api.json", api_dst)
    # evaluator support symlinks/copies
    if not (root / "experts").exists():
        (root / "experts").symlink_to(Path("../2026-12-19-moe-stage-e/experts"), target_is_directory=True)
    if not (root / "shared").exists():
        shutil.copytree(B2_ROOT / "shared", root / "shared")
    if not (root / "router").exists():
        shutil.copytree(B2_ROOT / "router", root / "router")
    if not (root / "stage_e_prepare_manifest.json").exists():
        shutil.copyfile(B2_ROOT / "stage_e_prepare_manifest.json", root / "stage_e_prepare_manifest.json")
    (root / "budget").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(B2_ROOT / "budget/frozen_budget.json", root / "budget/frozen_budget.json")
    # regression control routes copied unchanged from C-1953 archive
    old_routes = OLD_REAL_ROOT / "routes"
    new_routes = root / "routes"
    new_routes.mkdir(parents=True, exist_ok=True)
    control_meta = {}
    for rn in CONTROL_ROUTE_IDS:
        dst = new_routes / rn
        if not dst.exists():
            shutil.copytree(old_routes / rn, dst)
        files = {str(p.relative_to(dst)): _sha_file(p) for p in sorted(dst.rglob("*")) if p.is_file()}
        if p_chk := (old_routes / rn / "route_meta.json"):
            old_files = {k: v for k, v in json.loads(p_chk.read_text()).get("reference_files", {}).items()}
        control_meta[rn] = {"source_archive": str(old_routes / rn), "files": files}
    # write base weights meta (rows updated as docs are accepted)
    _write_json(root / "source/layer0_weights_meta.json", old_wmeta)
    # metadata fetches
    fetch_meta = {}
    for fn in ("tiktoken.model", "tokenizer_config.json", "config.json"):
        mp = new_tok / (fn + ".fetch.json")
        if mp.exists():
            fetch_meta[f"tokenizer/{fn}"] = json.loads(mp.read_text())
    fetch_meta["tokenizer/chat_template.jinja"] = ct_meta
    return {"tokenizer": tokenizer_meta, "weights_meta": old_wmeta, "fetch_meta": fetch_meta,
            "control_routes": control_meta}


def _build_candidates(root: Path, enc, tpl: Template) -> tuple[dict, dict]:
    corpus_dir = root / "source/corpus"
    out = {}
    exclusions = {"encyclopedia": [], "code": [], "dialogue": []}
    # --- encyclopedia (WikiText-2 validation, excluding original Homarus control) ---
    rows = pq.read_table(corpus_dir / "wikitext-2-raw-validation.parquet").to_pylist()
    articles = []
    cur = None
    for i, r in enumerate(rows):
        s = r["text"]
        if s.startswith(" = ") and not s.startswith(" = = "):
            if cur is not None:
                articles.append(cur)
            cur = {"start": i, "title": s.strip(" =\n"), "rows": [], "row_indices": [i]}
        elif cur is not None:
            cur["rows"].append(s); cur["row_indices"].append(i)
    if cur is not None:
        articles.append(cur)
    seen_titles = set(); seen_hashes = set()
    ency_cands = []
    ency_ordered = []
    for ai, a in enumerate(articles):
        title = a["title"]
        text = "".join(a["rows"])
        h = _sha(text.encode("utf-8"))
        rec = {
            "candidate_id": f"ency_article_{ai}", "domain": "encyclopedia",
            "title": title, "row_start": int(a["start"]), "row_indices": [int(x) for x in a["row_indices"]],
            "article_text_sha256": h, "char_count": len(text), "text": text,
            "source": {"dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
                       "split": "validation", "revision": DS_REV,
                       "parquet_sha256": _sha_file(corpus_dir / "wikitext-2-raw-validation.parquet"),
                       "license": "cc-by-sa-3.0 (dataset card; WikiText-2 raw validation)"},
        }
        if title.strip() == "Homarus gammarus" and a["start"] == 1:
            rec["exclusion"] = "C-1953 original regression control article"
            exclusions["encyclopedia"].append({"candidate_id": rec["candidate_id"], "title": title,
                                               "reason": rec["exclusion"]})
            ency_ordered.append(rec); continue
        key = title.strip().lower()
        if key in seen_titles or h in seen_hashes:
            rec["exclusion"] = "duplicate title or text"
            exclusions["encyclopedia"].append({"candidate_id": rec["candidate_id"], "title": title,
                                               "reason": rec["exclusion"]})
            ency_ordered.append(rec); continue
        ids = enc.encode(text, disallowed_special=())
        if len(ids) < SEQ_TOKENS:
            rec["exclusion"] = f"short: {len(ids)} tokens < {SEQ_TOKENS}"
            exclusions["encyclopedia"].append({"candidate_id": rec["candidate_id"], "title": title,
                                               "reason": rec["exclusion"]})
            ency_ordered.append(rec); continue
        seen_titles.add(key); seen_hashes.add(h)
        rec["full_token_count"] = len(ids)
        rec["token_ids"] = [int(x) for x in ids[:SEQ_TOKENS]]
        rec["decoded_used_sha256"] = _sha(enc.decode(ids[:SEQ_TOKENS]).encode("utf-8"))
        rec["preprocessing"] = "WikiText-2 raw validation article text as stored (heading/blank lines preserved); first 512 Qwen4 tokens"
        ency_cands.append(rec)
    rng = random.Random(SEEDS["encyclopedia"])
    rng.shuffle(ency_cands)
    out["encyclopedia"] = ency_cands
    # --- code: four pinned different open-source projects ---
    code_cands = []
    code_dir = corpus_dir / "code"
    for spec in CODE_SPECS:
        repo_dir = code_dir / spec["project"]
        repo_dir.mkdir(parents=True, exist_ok=True)
        src_url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/{spec['path']}"
        lic_url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/{spec['license_path']}"
        src_path = repo_dir / Path(spec["path"]).name
        lic_path = repo_dir / ("LICENSE" + Path(spec["license_path"]).suffix)
        src_meta = _fetch_file(src_url, src_path, timeout=120, retries=5)
        lic_meta = _fetch_file(lic_url, lic_path, timeout=60, retries=5)
        raw = src_path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"code source not utf-8 {src_path}: {exc}")
        ids = enc.encode(text, disallowed_special=())
        rec = {
            "candidate_id": f"code_{spec['project']}", "domain": "code",
            "project": spec["project"], "repo": spec["repo"], "tag": spec["tag"],
            "commit": spec["commit"], "source_path": spec["path"],
            "license_path": spec["license_path"], "license_spdx": spec["license_spdx"],
            "source_file": str(src_path.relative_to(root)), "license_file": str(lic_path.relative_to(root)),
            "source_sha256": _sha_file(src_path), "license_sha256": _sha_file(lic_path),
            "source_url": src_url, "license_url": lic_url,
            "source_fetch": src_meta, "license_fetch": lic_meta,
            "char_count": len(text), "full_token_count": len(ids), "text": text,
            "text_sha256": _sha(raw),
            "source": {"url": src_url, "license_url": lic_url, "license": spec["license_spdx"],
                       "repo": spec["repo"], "commit": spec["commit"], "tag": spec["tag"]},
        }
        if len(ids) < SEQ_TOKENS:
            rec["exclusion"] = f"short: {len(ids)} tokens < {SEQ_TOKENS}"
            exclusions["code"].append({"candidate_id": rec["candidate_id"], "reason": rec["exclusion"]})
            continue
        rec["token_ids"] = [int(x) for x in ids[:SEQ_TOKENS]]
        rec["decoded_used_sha256"] = _sha(enc.decode(ids[:SEQ_TOKENS]).encode("utf-8"))
        rec["preprocessing"] = "UTF-8 source file text preserved (indentation preserved); first 512 Qwen4 tokens; no chat template"
        code_cands.append(rec)
    rng = random.Random(SEEDS["code"]); rng.shuffle(code_cands)
    out["code"] = code_cands
    # --- dialogue: HH-RLHF helpful-base/test conversations + Qwen4 Jinja template ---
    hh_path = corpus_dir / "dialogue/helpful-base-test.jsonl.gz"
    hh_meta = _fetch_file(HH_BASE + "helpful-base/test.jsonl.gz", hh_path, timeout=120, retries=4)
    tpl_raw = (root / "source/tokenizer/chat_template.jinja").read_text()
    tpl_render_src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_raw)
    dlg_cands = []
    lines = gzip.decompress(hh_path.read_bytes()).decode("utf-8").splitlines()
    invalid_counts = Counter()
    for ridx, line in enumerate(lines):
        try:
            chosen = json.loads(line)["chosen"]
        except Exception:
            invalid_counts["json_or_missing"] += 1; continue
        msgs = _parse_hh_chosen(chosen)
        if msgs is None:
            invalid_counts["malformed_turns"] += 1; continue
        if any(("<|im_start|>" in m["content"] or "<|im_end|>" in m["content"] or
                "<|endoftext|>" in m["content"] or "</think>" in m["content"]) for m in msgs):
            invalid_counts["special_marker_in_text"] += 1; continue
        rendered = _render_dialogue(tpl, msgs)
        ids = enc.encode(rendered, allowed_special="all")
        if len(ids) < SEQ_TOKENS:
            invalid_counts["short"] += 1; continue
        used = [int(x) for x in ids[:SEQ_TOKENS]]
        special_ids = sorted({int(x) for x in used if x >= 248044})
        rec = {
            "candidate_id": f"hh_row_{ridx:05d}", "domain": "dialogue", "row_index": int(ridx),
            "messages": msgs, "rendered_text": rendered,
            "rendered_sha256": _sha(rendered.encode("utf-8")),
            "raw_chosen_sha256": _sha(chosen.encode("utf-8")),
            "human_token_count": int(sum(1 for x in ids if x == 248045)),
            "full_token_count": len(ids), "token_ids": used,
            "decoded_used_sha256": _sha(enc.decode(used).encode("utf-8")),
            "special_token_ids_in_used": special_ids,
            "chat_template": {
                "source_path": "source/tokenizer/chat_template.jinja",
                "source_sha256": _sha_file(root / "source/tokenizer/chat_template.jinja"),
                "rendering": "pinned tokenizer-compat/chat_template.jinja rendered with Jinja2 after removing generation/endgeneration tags; variables tools=[], add_generation_prompt=False, enable_thinking=False, preserve_thinking=True; tokenized with tiktoken allowed_special='all' (message text checked to contain no special markers)",
                "special_tokens": {"im_start": 248045, "im_end": 248046, "reasoning_open": 248068, "reasoning_close": 248069},
            },
            "preprocessing": "HH-RLHF helpful-base/test chosen conversation parsed to alternating user/assistant messages; rendered with pinned Qwen4 chat template; first 512 Qwen4 tokens",
            "source": {"dataset": "Anthropic/hh-rlhf", "config": "helpful-base", "split": "test",
                       "revision": HH_REV, "file": str(hh_path.relative_to(root)),
                       "file_sha256": _sha_file(hh_path), "license": "MIT"},
            "source_fetch": hh_meta,
        }
        dlg_cands.append(rec)
    rng = random.Random(SEEDS["dialogue"]); rng.shuffle(dlg_cands)
    out["dialogue"] = dlg_cands
    selection_meta = {
        "encyclopedia": {"seed": SEEDS["encyclopedia"], "candidate_order": [c["candidate_id"] for c in ency_ordered],
                         "eligible_ordered": [c["candidate_id"] for c in ency_cands],
                         "exclusions": exclusions["encyclopedia"]},
        "code": {"seed": SEEDS["code"], "eligible_ordered": [c["candidate_id"] for c in code_cands],
                 "exclusions": exclusions["code"], "projects": [s["project"] for s in CODE_SPECS]},
        "dialogue": {"seed": SEEDS["dialogue"], "eligible_ordered": [c["candidate_id"] for c in dlg_cands],
                     "eligible_count": len(dlg_cands), "invalid_counts": dict(invalid_counts),
                     "total_rows": len(lines), "exclusions": exclusions["dialogue"]},
    }
    return out, selection_meta


def _router_screen(X_fp16: np.ndarray, W32: np.ndarray, router_budget: dict) -> tuple[bool, dict, dict]:
    ind = RT.independent_router_fp32(X_fp16, W32)
    tfp = RT.torch_router_reference(X_fp16, W32, bf16=False)
    tbf = RT.torch_router_reference(X_fp16, W32, bf16=True)
    cmp = RT.compare_router_routes(ind, tfp, tbf, router_budget, X_fp16, W32)
    fr = cmp["fp32_upstream_reference"]
    ok = bool(fr["ids_exact"] and fr["ids_slot_mismatches"] == 0 and
              all(fr[k]["ok"] for k in ("logits", "probs", "top8_weights")))
    return ok, cmp, ind


def _pack_route_reference_meta(name, domain, role, doc_id, T, start, doc_extra, cmp, ind,
                               X, wmeta, route_dir, layer=LAYER_INDEX):
    return {
        "name": name, "suite": "cross_corpus_layer0", "layer": int(layer),
        "doc_id": doc_id, "domain": domain, "role": role,
        "T": int(T), "token_start": int(start), "token_end": int(start + T),
        "description": f"real-corpus layer-0 MoE input hidden state: domain={domain} doc={doc_id} tokens[{start}:{start+T}]",
        "X_sha256": _sha(X.tobytes()), "ids_sha256": _sha_file(route_dir / "ids.npy"),
        "alpha_sha256": _sha_file(route_dir / "alpha.npy"),
        "torch_logits_sha256": _sha_file(route_dir / "torch_logits.npy"),
        "torch_ids_sha256": _sha_file(route_dir / "torch_ids.npy"),
        "torch_alpha_sha256": _sha_file(route_dir / "torch_alpha.npy"),
        "router_weight_sha256": wmeta["sha256"],
        "source_input": "real-corpus hidden state (not synthetic)",
        "source": doc_extra,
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
        "load": {
            "used_experts": int(np.count_nonzero(np.bincount(ind["ids"].reshape(-1), minlength=256))),
            "min_count": int(np.bincount(ind["ids"].reshape(-1), minlength=256).min()),
            "max_count": int(np.bincount(ind["ids"].reshape(-1), minlength=256).max()),
            "mean_count": float(np.bincount(ind["ids"].reshape(-1), minlength=256).mean()),
            "std_count": float(np.bincount(ind["ids"].reshape(-1), minlength=256).std()),
        },
    }


# ---------------------------------------------------------------------------
# Matrix preparation
# ---------------------------------------------------------------------------
def _doc_source_extra(cand: dict, domain: str) -> dict:
    if domain == "encyclopedia":
        return {"dataset": cand["source"]["dataset"], "revision": cand["source"]["revision"],
                "split": cand["source"]["split"], "article_title": cand["title"],
                "row_start": cand["row_start"], "article_text_sha256": cand["article_text_sha256"]}
    if domain == "code":
        return {"repo": cand["repo"], "commit": cand["commit"], "tag": cand["tag"],
                "project": cand["project"], "source_path": cand["source_path"],
                "license_spdx": cand["license_spdx"],
                "source_sha256": cand["source_sha256"], "license_sha256": cand["license_sha256"]}
    return {"dataset": cand["source"]["dataset"], "revision": cand["source"]["revision"],
            "split": cand["source"]["split"], "file_sha256": cand["source"]["file_sha256"],
            "row_index": cand["row_index"], "raw_chosen_sha256": cand["raw_chosen_sha256"],
            "rendered_sha256": cand["rendered_sha256"], "chat_template_sha256": cand["chat_template"]["source_sha256"],
            "license": cand["source"]["license"]}


def _save_selected_doc(root: Path, domain: str, doc_id: str, role: str, cand: dict,
                       bits: np.ndarray, fp16: np.ndarray, diag: dict, enc, router_budget: dict,
                       W32: np.ndarray, wmeta: dict, layer: int = LAYER_INDEX) -> tuple[dict, dict]:
    if int(layer) != 0:
        raise RuntimeError(f"layer-0 batch refuses layer={layer}")
    ddir = root / "source/corpora" / domain / doc_id
    ddir.mkdir(parents=True, exist_ok=True)
    files = {}
    source_extra = _doc_source_extra(cand, domain)
    if domain == "encyclopedia":
        p = ddir / "article_text.txt"
        p.write_text(cand["text"], encoding="utf-8")
        files["article_text"] = {"path": str(p.relative_to(root)), "sha256": _sha_file(p)}
    elif domain == "code":
        # Keep canonical copy in document directory too for self-contained per-doc provenance.
        src = root / cand["source_file"]
        lic = root / cand["license_file"]
        p = ddir / "source.txt"; shutil.copyfile(src, p)
        pl = ddir / "LICENSE"; shutil.copyfile(lic, pl)
        files["source"] = {"path": str(p.relative_to(root)), "sha256": _sha_file(p)}
        files["license"] = {"path": str(pl.relative_to(root)), "sha256": _sha_file(pl)}
    else:
        p = ddir / "rendered_chat.txt"; p.write_text(cand["rendered_text"], encoding="utf-8")
        pm = ddir / "messages.json"
        _write_json(pm, {"messages": cand["messages"], "chat_template": cand["chat_template"],
                         "source": cand["source"], "row_index": cand["row_index"]})
        files["rendered_chat"] = {"path": str(p.relative_to(root)), "sha256": _sha_file(p)}
        files["messages"] = {"path": str(pm.relative_to(root)), "sha256": _sha_file(pm)}
    # token ids and decoded text
    ids_p = ddir / "token_ids_512.json"
    _write_json(ids_p, {"token_ids": cand["token_ids"], "count": len(cand["token_ids"]),
                        "sha256": _sha(struct.pack(f"<{len(cand['token_ids'])}I", *cand["token_ids"])),
                        "full_token_count": cand.get("full_token_count")})
    dec_txt = enc.decode(cand["token_ids"])
    dec_p = ddir / "decoded_512.txt"; dec_p.write_text(dec_txt, encoding="utf-8")
    files["token_ids"] = {"path": str(ids_p.relative_to(root)), "sha256": _sha_file(ids_p)}
    files["decoded_512"] = {"path": str(dec_p.relative_to(root)), "sha256": _sha_file(dec_p)}
    # hidden states
    hdir = root / "source/hidden" / doc_id
    hdir.mkdir(parents=True, exist_ok=True)
    bf_p = hdir / "layer0_mlp_input_bf16.bin"
    bf_p.write_bytes(bits.astype("<u2").tobytes(order="C"))
    fp_p = hdir / "layer0_mlp_input_fp16.npy"
    np.save(fp_p, fp16)
    f32 = (bits.astype(np.uint32) << 16).view(np.float32)
    hidden_meta = {
        "schema": "rk1828-cross-corpus-hidden-v1", "layer": int(layer), "doc_id": doc_id,
        "domain": domain, "role": role, "model": MR.MODEL_ID, "revision": MODEL_REV,
        "token_ids_sha256": _sha(struct.pack(f"<{len(cand['token_ids'])}I", *cand["token_ids"])),
        "shape": [1, SEQ_TOKENS, HIDDEN], "dtype": "bfloat16", "finite": bool(np.isfinite(f32).all()),
        "min": float(f32.min()), "max": float(f32.max()), "mean": float(f32.mean()), "std": float(f32.std()),
        "bf16_bits_sha256": _sha_file(bf_p), "fp16_npy_sha256": _sha_file(fp_p),
        "fp16_finite": bool(np.isfinite(fp16).all()),
        "fp32_from_bf16_vs_fp16_max_abs": float(np.max(np.abs(f32 - fp16.astype(np.float32)))),
        "forward_diag": diag,
        "computation": {
            "method": "faithful offline torch CPU BF16 reimplementation of pinned Qwen4MoeTextModel layer 0 prefix (embed_tokens -> repeat hc_count=4 -> attn_hyper_connection -> GatedDeltaNet -> attn injection -> mlp_hyper_connection mixed_input), full-sequence causal prefill",
            "torch_version": torch.__version__, "torch_num_threads": int(torch.get_num_threads()),
            "blas_env": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "stop_point": "input to layer 0 mlp (Qwen4MoeTextSparseMoeBlock hidden_states)",
            "device_eval_input_preprocessing": "BF16 hidden state converted to IEEE FP16 for frozen FP16 sublayer device input contract",
        },
        "files": {"bf16_bits": {"path": str(bf_p.relative_to(root)), "sha256": _sha_file(bf_p)},
                  "fp16_npy": {"path": str(fp_p.relative_to(root)), "sha256": _sha_file(fp_p)}},
        "doc_files": files,
    }
    _write_json(hdir / "meta.json", hidden_meta)
    # routes
    route_metas = {}
    all_route_refs = {}
    for tname, start, T in TOKEN_WINDOWS:
        route_id = f"{doc_id}_{tname}"
        X = np.ascontiguousarray(fp16[start:start + T], dtype=np.float16)
        ok, cmp, ind = _router_screen(X, W32, router_budget)
        if not ok:
            raise RuntimeError(f"accepted doc route unexpectedly fails router screen: {route_id}")
        tfp = RT.torch_router_reference(X, W32, bf16=False)
        tbf = RT.torch_router_reference(X, W32, bf16=True)
        cmp = RT.compare_router_routes(ind, tfp, tbf, router_budget, X, W32)
        rdir = root / "routes" / route_id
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
        meta = _pack_route_reference_meta(route_id, domain, role, doc_id, T, start,
                                          source_extra, cmp, ind, X, wmeta, rdir, layer=layer)
        meta["hidden_bf16_sha256"] = hidden_meta["bf16_bits_sha256"]
        meta["hidden_fp16_sha256"] = hidden_meta["fp16_npy_sha256"]
        meta["doc_token_ids_sha256"] = hidden_meta["token_ids_sha256"]
        meta["doc_files"] = files
        meta["source_corpus"] = cand["source"]
        meta["preprocessing"] = cand["preprocessing"]
        meta["chat_template"] = cand.get("chat_template")
        _write_json(rdir / "route_meta.json", meta)
        route_metas[route_id] = meta
        all_route_refs[route_id] = {"X": X, "ids": ind["ids"], "alpha": ind["alpha"]}
    doc = {
        "doc_id": doc_id, "domain": domain, "role": role, "layer": int(layer),
        "candidate_id": cand["candidate_id"], "source": cand["source"],
        "preprocessing": cand["preprocessing"],
        "chat_template": cand.get("chat_template"),
        "token_ids_sha256": hidden_meta["token_ids_sha256"],
        "full_token_count": cand.get("full_token_count"),
        "used_token_count": len(cand["token_ids"]),
        "decoded_used_sha256": _sha(dec_txt.encode("utf-8")),
        "hidden": {k: hidden_meta[k] for k in ("layer", "shape", "dtype", "finite", "min", "max",
                                               "mean", "std", "bf16_bits_sha256", "fp16_npy_sha256",
                                               "fp32_from_bf16_vs_fp16_max_abs", "files")},
        "files": files,
        "routes": {tname: f"{doc_id}_{tname}" for tname, _, _ in TOKEN_WINDOWS},
        "route_hashes": {rid: _sha_file(root / "routes" / rid / "route_meta.json") for rid in route_metas},
        "source_record": {k: v for k, v in cand.items() if k not in ("text", "messages", "rendered_text", "token_ids", "source_fetch")},
    }
    return doc, all_route_refs


def _shared_references_for_route(root: Path, rid: str, sw: dict, W32: np.ndarray, budget: dict) -> dict:
    rdir = root / "routes" / rid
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
    return stats


def _dispatch_features(X: np.ndarray, ids: np.ndarray, alpha: np.ndarray) -> dict:
    plan = MD.dispatch_plan(X, ids, alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)
    tasks = list(plan["tasks"].values())
    per_core = Counter(int(t["core"]) for t in tasks)
    vr = Counter(int(t["valid_rows"]) for t in tasks)
    active_hist = Counter(len(r["active_cores"]) for r in plan["rounds"])
    m4 = sum(1 for t in tasks if int(t["valid_rows"]) <= 4)
    m8 = len(tasks) - m4
    queues = {c: [] for c in range(4)}
    for r in plan["rounds"]:
        for tid in r["tasks"]:
            queues[int(plan["tasks"][tid]["core"])].append(tid)
    chain_groups = max(((len(q) + 1) // 2 for q in queues.values()), default=0)
    chain_pairs = sum(len(q) // 2 for q in queues.values())
    chain_singles = sum(len(q) % 2 for q in queues.values())
    # ideal integer round lower bound and non-chain tail-round savings ratio
    min_rounds = max(1, -(-len(tasks) // 4))
    rounds = len(plan["rounds"])
    return {
        "tasks": len(tasks), "rounds": rounds,
        "per_core_tasks": {str(c): int(per_core.get(c, 0)) for c in range(4)},
        "per_core_tasks_list": [int(per_core.get(c, 0)) for c in range(4)],
        "max_core_tasks": int(max(per_core.values())) if per_core else 0,
        "mean_core_tasks": float(len(tasks) / 4.0),
        "valid_rows_hist": {str(k): int(v) for k, v in sorted(vr.items())},
        "m4_tasks": int(m4), "m8_tasks": int(m8),
        "active_cores_hist": {str(k): int(v) for k, v in sorted(active_hist.items())},
        "ideal_min_rounds": int(min_rounds),
        "round_reduction_ratio_if_ideal": (1.0 - min_rounds / rounds) if rounds else 0.0,
        "load_imbalance_over_mean": ((max(per_core.values()) / (len(tasks) / 4.0) - 1.0)
                                      if tasks and per_core else 0.0),
        "chain2_groups_est": int(chain_groups), "chain2_pairs_est": int(chain_pairs),
        "chain2_singles_est": int(chain_singles),
        "N_task_formula_matches": len(tasks) == int(sum(-(-int(c) // 8)
                                                        for c in np.bincount(ids.reshape(-1), minlength=256))),
    }


def prepare_matrix(root: Path) -> dict:
    root = Path(root).resolve()
    t0 = time.monotonic()
    source = _prepare_source_tree(root)
    weights_meta = source["weights_meta"]
    enc = build_encoder(root)
    tpl_raw = (root / "source/tokenizer/chat_template.jinja").read_text()
    tpl = Template(re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_raw))
    cands, selection_meta = _build_candidates(root, enc, tpl)
    config = json.loads((root / "source/tokenizer/config.json").read_text())["text_config"]
    fw = _load_fw_weights(root, weights_meta)
    W32, wmeta = MB._load_router_weight(root)
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    router_budget = budget["router"]
    selected = {}
    screen_exclusions = {"encyclopedia": [], "code": [], "dialogue": []}
    route_refs = {}
    all_docs = []
    for domain in DOMAINS:
        accepted = []
        for cand in cands[domain]:
            if len(accepted) >= 4:
                break
            token_ids = cand["token_ids"]
            hidden, bits, fp16, diag = _compute_hidden(root, token_ids, weights_meta, fw, config)
            screen = {}
            ok_all = True
            fail_info = None
            for tname, start, T in TOKEN_WINDOWS:
                X = np.ascontiguousarray(fp16[start:start + T])
                ok, cmp, _ind = _router_screen(X, W32, router_budget)
                fr = cmp["fp32_upstream_reference"]
                di = cmp["independent_fp32_detail"]
                screen[tname] = {
                    "ok": bool(ok), "ids_exact": bool(fr["ids_exact"]),
                    "ids_slot_mismatches": int(fr["ids_slot_mismatches"]),
                    "logits_ok": bool(fr["logits"]["ok"]), "probs_ok": bool(fr["probs"]["ok"]),
                    "top8_weights_ok": bool(fr["top8_weights"]["ok"]),
                    "min_margin_prob_rank8_rank9": di["min_margin_prob_rank8_rank9"],
                    "near_tie_tokens_lt_1e-4": di["near_tie_tokens_lt_1e-4"],
                    "bf16_dtype_check": {
                        "set_mismatch_tokens": cmp["bf16_upstream_dtype_check"]["set_mismatch_tokens"],
                        "order_only_mismatch_tokens": cmp["bf16_upstream_dtype_check"]["order_only_mismatch_tokens"],
                        "set_exact_tokens": cmp["bf16_upstream_dtype_check"]["set_exact_tokens"],
                        "tokens_total": cmp["bf16_upstream_dtype_check"]["tokens_total"],
                    },
                }
                if not ok and ok_all:
                    ok_all = False
                    fail_info = {"route_T": tname, **screen[tname]}
            if not ok_all:
                rec = {"candidate_id": cand["candidate_id"], "domain": domain,
                       "reason": "offline FP32 router reference alignment/budget failure at fixed window",
                       "failed_window": fail_info,
                       "source_summary": {k: cand.get(k) for k in
                                          ("title", "row_start", "article_text_sha256", "project",
                                           "repo", "commit", "row_index", "raw_chosen_sha256") if k in cand},
                       "screen": screen}
                screen_exclusions[domain].append(rec)
                continue
            n_acc = len(accepted)
            role = "dev" if n_acc == 0 else "validation"
            doc_id = f"{domain}_dev" if n_acc == 0 else f"{domain}_val{n_acc}"
            doc, refs = _save_selected_doc(root, domain, doc_id, role, cand, bits, fp16, diag,
                                           enc, router_budget, W32, wmeta)
            doc["router_screen"] = screen
            accepted.append(doc)
            all_docs.append(doc)
            route_refs.update(refs)
        if len(accepted) != 4:
            raise RuntimeError(f"domain {domain}: only {len(accepted)} accepted docs after screening")
        selected[domain] = accepted
    # persist weights_meta with all fetched rows
    _write_json(root / "source/layer0_weights_meta.json", weights_meta)
    # references: routed experts then shared/gate/full per route
    t_ref0 = time.time()
    MF._build_all_references(root, route_refs)
    routed_ref_ms = (time.time() - t_ref0) * 1000.0
    sw = SL.load_shared_weights(root)
    route_features = {}
    route_metas_final = {}
    for d in all_docs:
        for tname, start, T in TOKEN_WINDOWS:
            rid = d["routes"][tname]
            rdir = root / "routes" / rid
            stats = _shared_references_for_route(root, rid, sw, W32, budget)
            meta = json.loads((rdir / "route_meta.json").read_text())
            meta["reference_files"] = {p.name: _sha_file(p) for p in sorted((rdir / "reference").iterdir()) if p.is_file()}
            meta["stats"] = stats
            meta["definition"] = ("Y_full = routed_top8_fp32 + sigmoid(shared_expert_gate_fp32(X)) * "
                                  "shared_expert_fp32(X); routed uses converted-FP16 CPU FP32 sequential "
                                  "reference; shared uses converted-FP16 FP32 sequential reference")
            _write_json(rdir / "route_meta.json", meta)
            route_metas_final[rid] = meta
            X = np.load(rdir / "X.npy"); ids = np.load(rdir / "ids.npy"); alpha = np.load(rdir / "alpha.npy")
            route_features[rid] = _dispatch_features(X, ids, alpha)
            d["route_hashes"][rid] = _sha_file(rdir / "route_meta.json")
    # control route features and hashes
    control_features = {}
    control_meta = {}
    for rn in CONTROL_ROUTE_IDS:
        rdir = root / "routes" / rn
        meta = json.loads((rdir / "route_meta.json").read_text())
        control_meta[rn] = {
            "route_meta_sha256": _sha_file(rdir / "route_meta.json"),
            "X_sha256": _sha_file(rdir / "X.npy"),
            "reference_files": {p.name: _sha_file(p) for p in sorted((rdir / "reference").iterdir()) if p.is_file()},
        }
        X = np.load(rdir / "X.npy"); ids = np.load(rdir / "ids.npy"); alpha = np.load(rdir / "alpha.npy")
        control_features[rn] = _dispatch_features(X, ids, alpha)
    selection_manifest = {
        "schema": "rk1828-cross-corpus-selection-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frozen_before_device_run": True,
        "seeds": SEEDS, "domains": list(DOMAINS),
        "quota_per_domain": {"dev": 1, "validation": 3},
        "window_positions": [{"name": n, "start": s, "T": t} for n, s, t in TOKEN_WINDOWS],
        "selection_rule": ("dedupe, minimum 512 tokens, fixed seed shuffle, offline FP32 router reference "
                           "alignment screen at the five fixed windows; first 4 accepted are dev + 3 validation; "
                           "no device performance used for selection"),
        "domain_metadata": selection_meta,
        "router_screen_exclusions": screen_exclusions,
        "selected": [{"doc_id": d["doc_id"], "domain": d["domain"], "role": d["role"],
                      "candidate_id": d["candidate_id"], "token_ids_sha256": d["token_ids_sha256"],
                      "bf16_bits_sha256": d["hidden"]["bf16_bits_sha256"],
                      "fp16_npy_sha256": d["hidden"]["fp16_npy_sha256"],
                      "routes": d["routes"]} for d in all_docs],
    }
    _write_json(root / "corpus_selection.json", selection_manifest)
    # frozen experiment plan
    # Canonical order: all dev-set docs first, then all held-out validation docs.
    ordered_docs = ([d for domain in DOMAINS for d in selected[domain] if d["role"] == "dev"] +
                    [d for domain in DOMAINS for d in selected[domain] if d["role"] == "validation"])
    docs_plan = []
    for d in ordered_docs:
        docs_plan.append({
            "doc_id": d["doc_id"], "domain": d["domain"], "role": d["role"],
            "routes": d["routes"], "token_ids_sha256": d["token_ids_sha256"],
            "bf16_bits_sha256": d["hidden"]["bf16_bits_sha256"],
            "fp16_npy_sha256": d["hidden"]["fp16_npy_sha256"],
        })
    plan = {
        "schema": "rk1828-cross-corpus-layer0-plan-v1",
        "frozen_before_device_run": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": 0,
        "purpose": "Layer-0 cross-corpus generalization check per docs/moe-corpus-layer-plan.md first batch",
        "domains": list(DOMAINS), "docs": docs_plan,
        "window_positions": [{"name": n, "start": s, "T": t} for n, s, t in TOKEN_WINDOWS],
        "arms": {k: dict(v) for k, v in ARMS.items()},
        "execution_variant": "mixed_cpu_shared",
        "warmup_groups_per_window_session": 3,
        "formal_groups_per_window_session": 15,
        "sessions": 2,
        "pairing": {
            "three_path_same_group": True,
            "permutations": [list(p) for p in PERMUTATIONS],
            "session0_permutation_index_formula": "(canonical_window_ordinal + 0) % 6",
            "session1_permutation_index_formula": "(canonical_window_ordinal + 3) % 6",
            "session0_document_order": "canonical docs list (dev first then validation per domain order)",
            "session1_document_order": "reverse of canonical docs list",
            "formal_request_count": 12 * 5 * 2 * 15 * 3,
            "warmup_request_count": 12 * 5 * 2 * 3 * 3,
            "control_requests_excluded": True,
        },
        "control_regression": {
            "source_archive": "results/2026-12-20-moe-real-corpus/",
            "route_ids": CONTROL_ROUTE_IDS,
            "doc_id": "ctrl_wikitext_homarus",
            "description": "C-1953 original WikiText-2 Homarus gammarus windows, kept separate from 12-document matrix",
        },
        "budget_file": "budget/frozen_budget.json",
        "budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "timer_contract": ("single host monotonic total_ms from before online Router to after final routed + "
                           "sigmoid(gate)*shared add; verification, diagnostic checks, JSONL writes and health checks outside; "
                           "completion resets/param writes/marker resets/postchecks inside"),
        "verification": {
            "router": "online CPU Router; independent FP32 vs torch FP32 IDs exact and logits/probs/top8 budget",
            "routed": "slot coverage all rows, per-task token completion header / per-expert chain markers, job status, err_event=0",
            "shared_gate": "CPU shared/gate within frozen budget",
            "final_Y": "frozen B2 envelope; three-path same-input Y SHA256 must match; mismatches saved separately",
            "leaks": "free_errors and allocation ledger; leak_bytes all zero; err_event zero",
        },
        "decision_criteria": {
            "layer_scope": "layer 0 only in this batch; layer 1 decided after results",
            "scheduling_threshold": "consider scheduling study only if tail-round skew persists across domains/layers, conservative net saving > 5% full-sublayer time and > timing/model noise; otherwise prioritize data path or executor",
            "tail_round_ideal_bound": "for non-chain path, rounds_ideal=ceil(N_task/4); current C-1953 T128 217 tasks/62 rounds gives at most 7/62=11.29% round reduction; does not directly equal full-sublayer gain",
        },
        "sources": {
            "model": MR.MODEL_ID, "revision": MODEL_REV, "modelscope_revision": MS_REV,
            "tokenizer_config_sha256": tokenizer_meta_sha(root, "tokenizer_config.json"),
            "tiktoken_model_sha256": tokenizer_meta_sha(root, "tiktoken.model"),
            "chat_template_sha256": _sha_file(root / "source/tokenizer/chat_template.jinja"),
        },
    }
    _write_json(root / "experiment_plan.json", plan)
    route_files = {}
    for d in all_docs:
        for rid in d["routes"].values():
            rdir = root / "routes" / rid
            route_files[rid] = {
                "route_meta_sha256": _sha_file(rdir / "route_meta.json"),
                "X_npy_sha256": _sha_file(rdir / "X.npy"),
                "ids_sha256": _sha_file(rdir / "ids.npy"),
                "alpha_sha256": _sha_file(rdir / "alpha.npy"),
                "reference_files": {p.name: _sha_file(p) for p in sorted((rdir / "reference").iterdir()) if p.is_file()},
                "features": route_features[rid],
            }
    manifest = {
        "schema": "rk1828-cross-corpus-layer0-prepare-v1",
        "frozen_before_device_run": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": 0,
        "model": MR.MODEL_ID, "revision": MODEL_REV,
        "source_fetch_meta": {k: v for k, v in source["fetch_meta"].items()},
        "tokenizer": source["tokenizer"],
        "weights_meta": weights_meta,
        "corpus_selection": selection_manifest,
        "docs": ordered_docs,
        "routes": route_files,
        "control_routes": control_meta,
        "control_features": control_features,
        "budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "experiment_plan_sha256": _sha_file(root / "experiment_plan.json"),
        "corpus_selection_sha256": _sha_file(root / "corpus_selection.json"),
        "router_weight": {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]},
        "timings_ms": {"prepare_wall": round((time.monotonic() - t0) * 1000.0, 3),
                       "routed_reference": round(routed_ref_ms, 3)},
    }
    _write_json(root / "prepare_manifest.json", manifest)
    return manifest


def tokenizer_meta_sha(root: Path, fn: str) -> str:
    return _sha_file(root / "source/tokenizer" / fn)


# ---------------------------------------------------------------------------
# Offline validation and negative controls
# ---------------------------------------------------------------------------
def _layer0_route_expectation(doc: dict, tname: str, window: dict) -> tuple[np.ndarray, dict]:
    hidden_path = doc["hidden"]["files"]["fp16_npy"]["path"]
    return np.load(hidden_path), {
        "doc_id": doc["doc_id"], "domain": doc["domain"], "role": doc["role"],
        "layer": int(doc["layer"]), "T": int(window["T"]),
        "token_start": int(window["start"]), "token_end": int(window["start"] + window["T"]),
        "route_id": doc["routes"][tname],
    }


def validate_route_binding(route_id: str, X: np.ndarray, route_meta: dict, doc: dict,
                           hidden_fp16: np.ndarray, window: dict,
                           expected_layer: int | None = None) -> None:
    """Reject wrong layer, wrong document, truncated/wrong window or hash mismatch."""
    errors = []
    doc_layer = int(doc.get("layer", -1))
    if expected_layer is None:
        if doc_layer not in (0, 1):
            errors.append(f"doc layer {doc_layer} invalid")
    elif doc_layer != int(expected_layer):
        errors.append(f"doc layer {doc.get('layer')} != {expected_layer}")
    if int(route_meta.get("layer", -1)) != doc_layer:
        errors.append(f"route layer {route_meta.get('layer')} != doc layer {doc_layer}")
    if route_meta.get("doc_id") != doc.get("doc_id"):
        errors.append(f"route doc_id {route_meta.get('doc_id')} != doc {doc.get('doc_id')}")
    if route_meta.get("name") != route_id:
        errors.append(f"route_meta name {route_meta.get('name')} != {route_id}")
    T = int(window["T"]); start = int(window["start"])
    if X.shape != (T, HIDDEN) or X.dtype != np.float16 or not np.isfinite(X).all():
        errors.append(f"route X invalid shape/dtype/finite {X.shape} {X.dtype}")
    elif hidden_fp16.shape != (SEQ_TOKENS, HIDDEN):
        errors.append(f"hidden fp16 shape {hidden_fp16.shape} != {(SEQ_TOKENS, HIDDEN)}")
    elif not np.array_equal(X, hidden_fp16[start:start + T]):
        errors.append("route X is not the exact document/window slice of hidden state")
    if _sha(X.tobytes()) != route_meta.get("X_sha256"):
        errors.append("route X raw sha256 mismatch")
    if route_meta.get("doc_token_ids_sha256") != doc.get("token_ids_sha256"):
        errors.append("route token_ids binding mismatch")
    if route_meta.get("hidden_fp16_sha256") != doc["hidden"]["fp16_npy_sha256"]:
        errors.append("route hidden fp16 hash binding mismatch")
    if errors:
        raise RuntimeError(f"route/document/layer validation failed {route_id}: {'; '.join(errors)}")


def validate_embed_row_cache(root: Path, tid: int, weights_meta: dict) -> dict:
    """Validate a cached embedding row against metadata and pinned revision."""
    if weights_meta.get("source_mirror", {}).get("modelscope_revision") != MS_REV:
        raise RuntimeError("embed cache revision mismatch")
    rows = weights_meta.get("embed_rows", {})
    m = rows.get(str(tid)) or rows.get(tid)
    if m is None:
        raise RuntimeError(f"missing embedding row metadata {tid}")
    p = Path(root) / m["path"]
    if not p.exists():
        raise RuntimeError(f"missing embedding row cache file {tid}: {p}")
    if p.stat().st_size != m.get("bytes") or _sha_file(p) != m.get("sha256"):
        raise RuntimeError(f"stale/corrupt embedding row cache {tid}")
    if m.get("dtype") != "BF16" or m.get("shape") != [HIDDEN]:
        raise RuntimeError(f"bad embedding row metadata {tid}")
    return m


def validate_matrix_archive(root: Path, *, verify_hashes: bool = True, verify_references: bool = False) -> dict:
    root = Path(root).resolve()
    prep = json.loads((root / "prepare_manifest.json").read_text())
    plan = json.loads((root / "experiment_plan.json").read_text())
    sel = json.loads((root / "corpus_selection.json").read_text())
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    errors = []
    layer = int(plan.get("layer", -1))
    if layer not in (0, 1):
        errors.append(f"experiment plan layer {plan.get('layer')} invalid")
    if int(prep.get("layer", layer)) != layer:
        errors.append(f"prepare manifest layer {prep.get('layer')} != {layer}")
    if not prep.get("frozen_before_device_run") or not plan.get("frozen_before_device_run"):
        errors.append("archive not frozen before device")
    if _sha_file(root / "experiment_plan.json") != prep.get("experiment_plan_sha256"):
        errors.append("experiment plan sha mismatch")
    if _sha_file(root / "corpus_selection.json") != prep.get("corpus_selection_sha256"):
        errors.append("corpus selection sha mismatch")
    if _sha_file(root / "budget/frozen_budget.json") != prep.get("budget_sha256"):
        errors.append("budget sha mismatch")
    if _sha_file(root / "budget/frozen_budget.json") != _sha_file(B2_ROOT / "budget/frozen_budget.json"):
        errors.append("budget not byte-identical to frozen B2 budget")
    docs = prep.get("docs", [])
    if len(docs) != 12:
        errors.append(f"expected 12 docs, got {len(docs)}")
    by_domain = Counter(d.get("domain") for d in docs)
    if set(by_domain) != set(DOMAINS) or any(by_domain[d] != 4 for d in DOMAINS):
        errors.append(f"domain quotas invalid {dict(by_domain)}")
    for d in docs:
        if int(d.get("layer", -1)) != layer:
            errors.append(f"doc layer invalid {d.get('doc_id')}")
        if sum(1 for x in docs if x.get("domain") == d.get("domain") and x.get("role") == "dev") != 1:
            errors.append(f"dev quota invalid {d.get('domain')}")
    if len({d["doc_id"] for d in docs}) != len(docs):
        errors.append("duplicate doc_id")
    all_route_ids = []
    for d in docs:
        if not verify_hashes and not verify_references:
            # still check route meta layer/doc id quickly
            pass
        hpath = root / d["hidden"]["files"]["fp16_npy"]["path"]
        bpath = root / d["hidden"]["files"]["bf16_bits"]["path"]
        if not hpath.exists() or not bpath.exists():
            errors.append(f"missing hidden files {d['doc_id']}"); continue
        if _sha_file(hpath) != d["hidden"]["fp16_npy_sha256"]:
            errors.append(f"hidden fp16 hash mismatch {d['doc_id']}")
        if _sha_file(bpath) != d["hidden"]["bf16_bits_sha256"]:
            errors.append(f"hidden bf16 hash mismatch {d['doc_id']}")
        fp16 = np.load(hpath)
        for tname, start, T in TOKEN_WINDOWS:
            if tname not in d.get("routes", {}):
                errors.append(f"missing route {d['doc_id']} {tname}"); continue
            rid = d["routes"][tname]
            all_route_ids.append(rid)
            rdir = root / "routes" / rid
            try:
                meta = json.loads((rdir / "route_meta.json").read_text())
                X = np.load(rdir / "X.npy")
                validate_route_binding(rid, X, meta, d, fp16,
                                       {"start": start, "T": T}, expected_layer=layer)
            except Exception as exc:
                errors.append(f"route binding fail {rid}: {exc}")
                continue
            if verify_hashes:
                rf = prep.get("routes", {}).get(rid)
                if rf is None:
                    errors.append(f"route missing manifest entry {rid}"); continue
                if _sha_file(rdir / "route_meta.json") != rf["route_meta_sha256"]:
                    errors.append(f"route meta hash mismatch {rid}")
                if _sha_file(rdir / "X.npy") != rf["X_npy_sha256"]:
                    errors.append(f"route X file hash mismatch {rid}")
                if _sha_file(rdir / "ids.npy") != rf["ids_sha256"]:
                    errors.append(f"route ids hash mismatch {rid}")
                if _sha_file(rdir / "alpha.npy") != rf["alpha_sha256"]:
                    errors.append(f"route alpha hash mismatch {rid}")
                if verify_references:
                    for fn, sha in rf["reference_files"].items():
                        if _sha_file(rdir / "reference" / fn) != sha:
                            errors.append(f"reference hash mismatch {rid}/{fn}")
    if len(set(all_route_ids)) != len(all_route_ids) or len(all_route_ids) != 60:
        errors.append(f"route set invalid count={len(all_route_ids)} unique={len(set(all_route_ids))}")
    control_required = bool(layer == 0 or prep.get("control_routes") or plan.get("control_regression"))
    for rn in CONTROL_ROUTE_IDS:
        rdir = root / "routes" / rn
        if not rdir.exists():
            if control_required:
                errors.append(f"missing control route {rn}")
        else:
            cm = prep.get("control_routes", {}).get(rn)
            if cm is None:
                if control_required:
                    errors.append(f"control route missing manifest {rn}")
            elif verify_hashes and _sha_file(rdir / "X.npy") != cm["X_sha256"]:
                errors.append(f"control route X hash mismatch {rn}")
    if verify_hashes:
        for key, m in prep.get("weights_meta", {}).get("tensors", {}).items():
            if _sha_file(root / m["path"]) != m["sha256"]:
                errors.append(f"weight hash mismatch {key}")
    if errors:
        raise RuntimeError("cross-corpus archive validation failed: " + "; ".join(errors[:12]))
    return {"ok": True, "docs": len(docs), "routes": len(all_route_ids), "budget": budget.get("schema")}


def freeze_matrix(root: Path) -> dict:
    root = Path(root).resolve()
    prep = json.loads((root / "prepare_manifest.json").read_text())
    plan = json.loads((root / "experiment_plan.json").read_text())
    validate_matrix_archive(root, verify_hashes=True, verify_references=False)
    layer = int(plan.get("layer", LAYER_INDEX))
    frozen = {
        "schema": f"rk1828-cross-corpus-layer{layer}-eval-plan-v1",
        "frozen_before_device_run": True,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "prepare_manifest_sha256": _sha_file(root / "prepare_manifest.json"),
        "experiment_plan_sha256": _sha_file(root / "experiment_plan.json"),
        "corpus_selection_sha256": _sha_file(root / "corpus_selection.json"),
        "budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "layer": layer,
        "domains": list(DOMAINS), "docs": plan["docs"],
        "window_positions": plan["window_positions"],
        "arms": plan["arms"], "pairing": plan["pairing"],
        "decision_criteria": plan["decision_criteria"],
    }
    if "control_regression" in plan:
        frozen["control_regression"] = plan["control_regression"]
    _write_json(root / "eval_plan.json", frozen)
    return frozen


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------
def _stats(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()), "mean": float(a.mean())}


def _health(out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _free_checked(raw, allocs: dict, used0: dict) -> dict:
    ledger = []
    free_errors = []
    for core in range(4):
        bufs = list(reversed(allocs.get(core, [])))
        for i, b in enumerate(bufs):
            ep = int(b.ep_paddr)
            try:
                raw.free(ep)
                ledger.append({"core": core, "index": i, "ep": hex(ep), "freed": True})
            except BaseException as exc:
                ledger.append({"core": core, "index": i, "ep": hex(ep), "freed": False,
                               "error": f"{type(exc).__name__}: {exc}"})
                free_errors.append({"core": core, "ep": hex(ep), "error": str(exc)})
        allocs[core] = []
    ping_after = raw.ping()
    used_after = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
    leak = {str(c): used_after[c] - used0[c] for c in range(4)}
    return {
        "allocation_count": len(ledger),
        "allocation_freed_count": sum(1 for x in ledger if x["freed"]),
        "free_errors": free_errors,
        "allocation_ledger_sha256": _sha(json.dumps(ledger, sort_keys=True).encode()),
        "used_bytes_bank_after_free": used_after,
        "leak_bytes_banks": leak,
        "leak_ok": bool(all(v == 0 for v in leak.values()) and not free_errors),
        "err_event_hex_after": raw.read_err_event().hex(),
    }


def _readback_arm_config(arm_id: str, rec: dict, plan: dict) -> dict:
    routed = rec.get("routed") or {}
    hist = routed.get("descriptor_m_histogram") or {}
    n_pair = int(routed.get("chain2_pair_count") or 0)
    marker = routed.get("marker_validation_all_ok")
    cfg = plan["arms"][arm_id]
    reasons = []
    if arm_id == "A":
        if cfg["m4_bucket"] or cfg["chain_mode"]:
            reasons.append("plan A config mismatch")
        if hist.get("M4", 0) or hist.get("M4_chain2", 0) or hist.get("M8_chain2", 0):
            reasons.append(f"A histogram has M4/chain: {hist}")
        if n_pair != 0:
            reasons.append("A has chain pairs")
    elif arm_id == "B":
        if not cfg["m4_bucket"] or cfg["chain_mode"]:
            reasons.append("plan B config mismatch")
        if hist.get("M4_chain2", 0) or hist.get("M8_chain2", 0) or n_pair != 0:
            reasons.append(f"B has chain execution: {hist} pairs={n_pair}")
        if int(hist.get("M4", 0)) + int(hist.get("M8", 0)) <= 0:
            reasons.append(f"B missing bucket histogram: {hist}")
    elif arm_id == "C":
        if not cfg["m4_bucket"] or not cfg["chain_mode"]:
            reasons.append("plan C config mismatch")
        if marker is not True:
            reasons.append(f"C marker_validation_all_ok={marker}")
        if n_pair <= 0:
            reasons.append(f"C no chain2 pairs: {n_pair}")
        if not hist:
            reasons.append("C missing descriptor histogram")
    else:
        reasons.append(f"unknown arm {arm_id}")
    return {"ok": not reasons, "reasons": reasons, "arm_id": arm_id,
            "configured_m4_bucket": bool(cfg["m4_bucket"]),
            "configured_chain_mode": bool(cfg["chain_mode"]),
            "observed_histogram": hist, "observed_chain2_pair_count": n_pair,
            "observed_marker_validation_all_ok": marker}


def _execute_matrix_arm(raw, core_items, sw, W32, rd, arm_id, plan, budget, ctx, out,
                        token_source, timeout_ms):
    cfg = plan["arms"][arm_id]
    rctx = dict(ctx); rctx["arm_id"] = arm_id; rctx["arm"] = cfg["name"]
    rec = SL.execute_sublayer_request(
        raw, core_items, sw, W32, rd, "mixed_cpu_shared", budget, rctx, out,
        timeout_ms=timeout_ms, completion_mode="token", token_source=token_source,
        save_arrays_dir=None, m4_bucket=bool(cfg["m4_bucket"]),
        chain_mode=bool(cfg["chain_mode"]))
    if not rec.get("ok") or not rec.get("verification", {}).get("ok") or \
            not rec.get("router_alignment", {}).get("router_ok"):
        raise RuntimeError(f"matrix arm verification failed {arm_id} {ctx.get('request_id')}")
    rb = _readback_arm_config(arm_id, rec, plan)
    if not rb["ok"]:
        _write_json(out / f"failure_readback_{ctx['request_id']}_{arm_id}.json",
                    {"context": ctx, "readback": rb, "rec": SL._strip_records(rec)})
        raise RuntimeError(f"arm config readback failed {arm_id}: {rb['reasons']}")
    clean = SL._strip_records(rec)
    clean["arm_id"] = arm_id; clean["arm_name"] = cfg["name"]
    clean["config_readback"] = rb
    return clean, rec["records"], np.asarray(rec.get("Y_actual"))


def _docs_for_subset(plan: dict, subset: str) -> list[dict]:
    if subset == "control":
        layer = int(plan.get("layer", 0))
        return [{"doc_id": "ctrl_wikitext_homarus", "domain": "control", "role": "control",
                 "routes": {t: rid for t, rid in zip([n for n, _, _ in TOKEN_WINDOWS],
                                                       CONTROL_ROUTE_IDS)},
                 "layer": layer}]
    docs = plan["docs"]
    if subset == "dev":
        docs = [d for d in docs if d["role"] == "dev"]
    return docs


def run_matrix(args) -> int:
    root = Path(args.root).resolve()
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prep = json.loads((root / "prepare_manifest.json").read_text())
    plan = json.loads((root / "experiment_plan.json").read_text())
    layer = int(plan.get("layer", LAYER_INDEX))
    budget = json.loads((root / "budget/frozen_budget.json").read_text())
    if _sha_file(root / "budget/frozen_budget.json") != plan["budget_sha256"] or \
            _sha_file(root / "budget/frozen_budget.json") != prep["budget_sha256"]:
        raise RuntimeError("frozen budget hash mismatch")
    if _sha_file(root / "prepare_manifest.json") != json.loads((root / "eval_plan.json").read_text())["prepare_manifest_sha256"]:
        raise RuntimeError("prepare manifest changed after eval plan freeze")
    if _sha_file(root / "experiment_plan.json") != json.loads((root / "eval_plan.json").read_text())["experiment_plan_sha256"]:
        raise RuntimeError("experiment plan changed after eval plan freeze")
    validate_matrix_archive(root, verify_hashes=True, verify_references=False)
    subset = args.subset
    docs_canon = _docs_for_subset(plan, subset)
    session_index = int(args.session_index)
    if session_index not in (0, 1):
        raise ValueError(f"session_index must be 0 or 1, got {session_index}")
    # canonical window ordinal map from full 12-doc matrix (or control 5 windows)
    canonical_full = _docs_for_subset(plan, "control" if subset == "control" else "all")
    canonical_ordinal = {}
    for di, d in enumerate(canonical_full):
        for ti, (tname, _s, _t) in enumerate(TOKEN_WINDOWS):
            canonical_ordinal[(d["doc_id"], tname)] = di * len(TOKEN_WINDOWS) + ti
    if subset == "control":
        docs_canon = list(docs_canon)
    elif session_index == 1:
        docs_canon = list(reversed(docs_canon))
    all_rids = []
    for d in docs_canon:
        for tname, _, _ in TOKEN_WINDOWS:
            all_rids.append(d["routes"][tname])
    stage_manifest = json.loads((root / "stage_e_prepare_manifest.json").read_text())
    result = {
        "schema": f"rk1828-cross-corpus-layer{layer}-run-v1",
        "session_id": str(args.session_id), "session_index": session_index, "subset": subset,
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "layer": layer, "budget_sha256": _sha_file(root / "budget/frozen_budget.json"),
        "plan_sha256": _sha_file(root / "experiment_plan.json"),
        "prepare_manifest_sha256": _sha_file(root / "prepare_manifest.json"),
        "warmup": int(args.warmup), "pairs": int(args.pairs),
        "docs_run": [d["doc_id"] for d in docs_canon],
        "arms": plan["arms"], "pairing": plan["pairing"],
        "timer_contract": plan["timer_contract"],
        "verification_contract": plan["verification"],
        "ok": False,
    }
    raw = None; allocs = {}; used0 = None; core_items = {}
    completion_fh = pair_fh = warmup_fh = None
    safe_state = {"safe_to_free": True}
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != RVG.EXPECTED_MOBILENET_FNV1A64:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out,
                              phase_prefix=f"moe_cross_corpus_{args.session_id}")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before run")
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        hc = MB.verify_all_weights_hashes(root, stage_manifest)
        result["routed_weights_hash_check"] = hc
        if not hc["ok"]:
            raise RuntimeError(f"routed weight hash check failed {hc['mismatch_count']}")
        sw = SL.load_shared_weights(root)
        W32, wmeta = MB._load_router_weight(root)
        result["router_weight"] = {"sha256": wmeta["sha256"], "shape": wmeta["shape"], "key": wmeta["key"]}
        route_data = {rid: SL._load_sublayer_route(root, rid) for rid in all_rids}
        t_setup0 = time.monotonic()
        core_items, allocs, setup = MB.setup_resident_session(
            raw, root, stage_manifest, do_weight_readback=False, shared_weights=None,
            m4_bucket=True, chain_setup=True)
        result["setup_outer_ms"] = round((time.monotonic() - t_setup0) * 1000.0, 3)
        setup_summary = {k: v for k, v in setup.items()
                         if k not in ("descriptor_local", "descriptor_sha256", "descriptor_meta",
                                      "m4_descriptor_local", "m4_descriptor_sha256", "m4_descriptor_meta",
                                      "weight_bases", "packed_sha256")}
        setup_summary["compact_hashes"] = {
            "descriptor_count": setup.get("descriptor_count"),
            "descriptor_sha256_aggregate": _sha(json.dumps(setup.get("descriptor_sha256", {}), sort_keys=True).encode()),
            "m4_descriptor_sha256_aggregate": _sha(json.dumps(setup.get("m4_descriptor_sha256", {}), sort_keys=True).encode()),
            "weight_bases_aggregate": _sha(json.dumps(setup.get("weight_bases", {}), sort_keys=True).encode()),
            "packed_sha256_aggregate": _sha(json.dumps(setup.get("packed_sha256", {}), sort_keys=True).encode()),
        }
        result["setup"] = setup_summary; result["chain_setup"] = setup.get("chain")
        completion_path = out / "completion_records.jsonl"
        pair_path = out / "pair_records.jsonl"
        warmup_path = out / "warmup_records.jsonl"
        completion_fh = open(completion_path, "w", encoding="utf-8")
        pair_fh = open(pair_path, "w", encoding="utf-8")
        warmup_fh = open(warmup_path, "w", encoding="utf-8")
        token_source = MC.SubmissionTokenSource()
        windows_out = {}
        hash_mismatches = []
        # Store formal records by window for summaries.
        formal_by_window = {rid: [] for rid in all_rids}
        for d in docs_canon:
            doc_id = d["doc_id"]
            for tname, start, T in TOKEN_WINDOWS:
                rid = d["routes"][tname]
                rd = route_data[rid]
                ordinal = canonical_ordinal.get((doc_id, tname), 0)
                perm_idx = (ordinal + 3 * session_index) % 6
                order = PERMUTATIONS[perm_idx]
                for phase, n_groups in (("warmup", int(args.warmup)), ("formal", int(args.pairs))):
                    for gi in range(n_groups):
                        t_group0 = time.monotonic()
                        arm_recs = {}; arm_ys = {}; arm_records = {}
                        hashes = {}
                        for arm_id in order:
                            ctx = {"session_id": str(args.session_id), "request_id":
                                   f"s{session_index}_{doc_id}_{tname}_{phase}{gi}_{arm_id}",
                                   "route": rid, "doc_id": doc_id, "domain": d["domain"],
                                   "role": d["role"], "T": tname, "arm_id": arm_id,
                                   "group": f"{phase}_{gi}"}
                            rec, recs, Y = _execute_matrix_arm(
                                raw, core_items, sw, W32, rd, arm_id, plan, budget, ctx, out,
                                token_source, args.timeout_ms)
                            arm_recs[arm_id] = rec; arm_ys[arm_id] = Y
                            arm_records[arm_id] = recs
                            hashes[arm_id] = rec["Y_sha256"]
                            for rr in recs:
                                row = dict(rr)
                                row["session_id"] = str(args.session_id)
                                row["suite"] = f"cross_corpus_layer{layer}"
                                row["doc_id"] = doc_id; row["domain"] = d["domain"]
                                row["role"] = d["role"]; row["T"] = tname
                                row["route_id"] = rid; row["arm_id"] = arm_id
                                row["arm_name"] = plan["arms"][arm_id]["name"]
                                row["phase"] = phase; row["group"] = f"{phase}_{gi}"
                                MB._append_jsonl(completion_fh, row)
                        hash_equal = bool(hashes["A"] == hashes["B"] == hashes["C"])
                        if not hash_equal:
                            mm_dir = out / "hash_mismatches"; mm_dir.mkdir(parents=True, exist_ok=True)
                            tag = f"s{session_index}_{doc_id}_{tname}_{phase}{gi}"
                            files = {}
                            for arm_id in order:
                                p = mm_dir / f"{tag}_{arm_id}_Y.npy"
                                np.save(p, arm_ys[arm_id])
                                files[arm_id] = {"path": str(p.relative_to(out)), "sha256": _sha_file(p)}
                            hash_mismatches.append({"session_index": session_index, "doc_id": doc_id,
                                                    "domain": d["domain"], "T": tname, "phase": phase,
                                                    "group": gi, "hashes": hashes, "Y_files": files})
                        diffs = {
                            "A_minus_B": round(arm_recs["A"]["total_ms"] - arm_recs["B"]["total_ms"], 4),
                            "B_minus_C": round(arm_recs["B"]["total_ms"] - arm_recs["C"]["total_ms"], 4),
                            "A_minus_C": round(arm_recs["A"]["total_ms"] - arm_recs["C"]["total_ms"], 4),
                        }
                        row = {
                            "session_index": session_index, "session_id": str(args.session_id),
                            "doc_id": doc_id, "domain": d["domain"], "role": d["role"],
                            "T": tname, "route_id": rid, "phase": phase, "group": gi,
                            "permutation_index": perm_idx, "order": list(order),
                            "arms": arm_recs, "diffs_ms": diffs,
                            "Y_hash_identical": hash_equal, "Y_sha256": hashes,
                            "readback_all_ok": all(arm_recs[a]["config_readback"]["ok"] for a in ("A", "B", "C")),
                        }
                        if phase == "formal":
                            formal_by_window[rid].append(row)
                            MB._append_jsonl(pair_fh, row)
                        else:
                            MB._append_jsonl(warmup_fh, row)
        # Summaries
        comps = ("A_minus_B", "B_minus_C", "A_minus_C")
        for rid, rows in formal_by_window.items():
            if not rows:
                continue
            meta = json.loads((root / "routes" / rid / "route_meta.json").read_text())
            route_doc = next((d for d in docs_canon if rid in d.get("routes", {}).values()), {})
            doc_id = meta.get("doc_id") or route_doc.get("doc_id") or "unknown"
            domain = meta.get("domain") or route_doc.get("domain") or "unknown"
            role = meta.get("role") or route_doc.get("role") or "unknown"
            layer = int(meta.get("layer", route_doc.get("layer", layer)))
            feature = prep.get("routes", {}).get(rid, {}).get("features")
            arm_summ = {}
            for aid in ("A", "B", "C"):
                ss = [r["arms"][aid] for r in rows]
                routed_keys = ("duration_ms", "h2d_ms", "h2d_bytes", "baseline_h2d_bytes",
                               "compute_wall_ms", "compute_card_us_sum", "completion_reset_ms",
                               "param_write_ms", "marker_reset_ms", "completion_postcheck_ms",
                               "completion_validate_ms", "d2h_ms", "d2h_bytes", "reorder_ms",
                               "combine_ms", "round_count", "job_count", "task_count",
                               "task_submission_count", "descriptor_submission_count",
                               "chain2_pair_count", "single_count")
                out_a = {
                    "arm_id": aid, "arm_name": plan["arms"][aid]["name"],
                    "total_ms": _stats([x["total_ms"] for x in ss]),
                    "timing_breakdown_ms": {k: _stats([x["timing_breakdown_ms"][k] for x in ss])
                                            for k in ("router_cpu", "dispatch_cpu", "routed_device",
                                                      "shared_branch", "final_gate_mul_add_cpu")},
                    "effective_tokens_per_s": _stats([x["effective_tokens_per_s"] for x in ss]),
                    "verification_all_ok": all(x["verification"]["ok"] for x in ss),
                    "router_all_ok": all(x["router_alignment"]["router_ok"] for x in ss),
                    "completion_all_ok": all(x["completion"]["routed_validation_ok"] for x in ss),
                    "config_readback_all_ok": all(x["config_readback"]["ok"] for x in ss),
                    "max_final_Y_ratio": max(x["verification"]["final_Y"]["max_tolerance_ratio"] for x in ss),
                    "Y_sha256_set": sorted({x["Y_sha256"] for x in ss}),
                    "routed": {},
                }
                for k in routed_keys:
                    vals = [x["routed"].get(k) for x in ss]
                    if all(v is None for v in vals):
                        continue
                    if isinstance(vals[0], (int, float)):
                        out_a["routed"][k] = _stats([float(v) for v in vals if v is not None])
                    else:
                        out_a["routed"][k] = sorted({v for v in vals if v is not None})
                if aid == "C":
                    out_a["marker_validation_all_ok"] = all(
                        bool(x["routed"].get("marker_validation_all_ok")) for x in ss)
                arm_summ[aid] = out_a
            diff_summ = {}
            for comp in comps:
                vals = [r["diffs_ms"][comp] for r in rows]
                diff_summ[comp] = _stats(vals)
            windows_out[rid] = {
                "route_id": rid, "doc_id": doc_id, "domain": domain,
                "role": role, "T": int(meta["T"]), "layer": layer,
                "route_features": feature,
                "formal_groups": len(rows),
                "permutation_indices": sorted({r["permutation_index"] for r in rows}),
                "orders_seen": sorted({tuple(r["order"]) for r in rows}),
                "arms": arm_summ,
                "paired_diffs_ms": diff_summ,
                "faster_pairs": {c: int(sum(1 for r in rows if r["diffs_ms"][c] > 0)) for c in comps},
                "Y_hash_identical_pairs": int(sum(1 for r in rows if r["Y_hash_identical"])),
                "all_checks_ok": bool(all(arm_summ[a]["verification_all_ok"] and
                                          arm_summ[a]["router_all_ok"] and
                                          arm_summ[a]["completion_all_ok"] and
                                          arm_summ[a]["config_readback_all_ok"] for a in ("A", "B", "C"))),
                "hash_identical": bool(all(r["Y_hash_identical"] for r in rows)),
            }
        # Equal-document-weight summaries per domain/T/session
        by_domain = {}
        for domain in sorted({d["domain"] for d in docs_canon}):
            by_domain[domain] = {}
            for tname, _, _ in TOKEN_WINDOWS:
                by_domain[domain][tname] = {}
                doc_rids = [d["routes"][tname] for d in docs_canon
                            if d["domain"] == domain and d["routes"][tname] in windows_out]
                if not doc_rids:
                    continue
                for comp in comps:
                    doc_medians = {rid: float(windows_out[rid]["paired_diffs_ms"][comp]["p50"]) for rid in doc_rids}
                    by_domain[domain][tname][comp] = {
                        "doc_medians_ms": doc_medians,
                        "doc_equal_weight_mean_ms": float(np.mean(list(doc_medians.values()))),
                        "doc_equal_weight_median_ms": float(np.median(list(doc_medians.values()))),
                        "docs_positive": int(sum(1 for v in doc_medians.values() if v > 0)),
                        "docs_total": len(doc_medians),
                    }
        result["windows"] = windows_out
        result["by_domain"] = by_domain
        result["hash_mismatches"] = hash_mismatches
        result["hash_mismatch_count"] = len(hash_mismatches)
        result["formal_request_count"] = sum(len(v) for v in formal_by_window.values()) * 3
        completion_fh.close(); completion_fh = None
        pair_fh.close(); pair_fh = None
        warmup_fh.close(); warmup_fh = None
        result["pair_records"] = {"path": pair_path.name, "bytes": pair_path.stat().st_size,
                                  "sha256": _sha_file(pair_path),
                                  "line_count": sum(1 for _ in open(pair_path, "rb"))}
        warmup_lines = sum(1 for _ in open(warmup_path, "rb"))
        result["warmup_records"] = {"path": warmup_path.name, "bytes": warmup_path.stat().st_size,
                                    "sha256": _sha_file(warmup_path), "line_count": warmup_lines}
        result["warmup_request_count"] = warmup_lines * 3
        result["completion_records"] = {"path": completion_path.name,
                                        "bytes": completion_path.stat().st_size,
                                        "sha256": _sha_file(completion_path),
                                        "line_count": sum(1 for _ in open(completion_path, "rb"))}
        # accounting check
        if args.subset in ("all", "control"):
            expected_formal = (5 if args.subset == "control" else 12 * 5) * int(args.pairs) * 3
            expected_warmup = (5 if args.subset == "control" else 12 * 5) * int(args.warmup) * 3
            result["expected_formal_requests"] = expected_formal
            result["expected_warmup_requests"] = expected_warmup
            if result["formal_request_count"] != expected_formal or \
                    result["pair_records"]["line_count"] != (5 if args.subset == "control" else 60) * int(args.pairs):
                raise RuntimeError("request/group accounting mismatch")
            # warmup line count check
            wl = sum(1 for _ in open(warmup_path, "rb"))
            if wl != (5 if args.subset == "control" else 60) * int(args.warmup):
                raise RuntimeError("warmup group accounting mismatch")
        free = _free_checked(raw, allocs, used0)
        result.update(free)
        if not result.get("leak_ok") or result.get("err_event_hex_after") != "00" * 32:
            raise RuntimeError(f"cleanup/leak/free error: {result.get('leak_bytes_banks')} "
                               f"{result.get('free_errors')} {result.get('err_event_hex_after')}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
        if raw is not None and allocs and used0 is not None and safe_state.get("safe_to_free", True):
            try:
                result.update(_free_checked(raw, allocs, used0))
            except Exception as exc2:
                result["cleanup_exception"] = str(exc2)
    finally:
        for fh in (completion_fh, pair_fh, warmup_fh):
            if fh is not None:
                try: fh.close()
                except Exception: pass
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != RVG.EXPECTED_MOBILENET_FNV1A64:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"]["wall_monotonic_ms"]; post = result["health_after"]["wall_monotonic_ms"]
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "session_id": result.get("session_id"),
                      "subset": result.get("subset"), "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "formal_requests": result.get("formal_request_count"),
                      "hash_mismatches": result.get("hash_mismatch_count"),
                      "exception": (result.get("exception") or {}).get("message")}, indent=2)[:2000])
    return 0 if result.get("ok") else 2
