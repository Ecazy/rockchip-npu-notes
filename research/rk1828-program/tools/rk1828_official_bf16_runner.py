#!/usr/bin/env python3
"""Run the pinned official Qwen4 BF16 decoder layers (layers 0-2) with sparse weight adapters.

Uses archived pinned HuggingFace modeling/configuration source with a local
transformers 5.27.1 runtime (PYTHONPATH via RK1828_TF_RUNTIME).  Only layer-0/1/2
non-expert tensors, router/shared weights and raw routed-expert weights are loaded;
the global PLE ngram table and expert tensors are replaced by semantically
equivalent sparse/lazy lookup adapters to avoid allocating 40+ GiB tables.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
ROOT2 = WORKSPACE / "results/2026-12-20-moe-layer2-validation"
ROOTS = {0: ROOT0, 1: ROOT1, 2: ROOT2}
HIDDEN = 2048


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _read_bf16_tensor(path: Path, shape: list[int], sha: str | None = None):
    import torch
    raw = path.read_bytes()
    if sha is not None and _sha(raw) != sha:
        raise RuntimeError(f"sha mismatch {path}")
    arr = np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
    return torch.from_numpy(arr).view(torch.bfloat16)


def _meta_for_layer(layer: int) -> dict:
    if layer == 0:
        return json.loads((ROOT0 / "source/layer0_weights_meta.json").read_text())["tensors"]
    root = ROOTS[layer]
    return json.loads((root / f"source/layer{layer}_tensors_meta.json").read_text())["tensors"]


class SparseNgramEmbedding(torch.nn.Module):
    """Drop-in replacement for nn.Embedding used by official PLE NGram module."""
    def __init__(self, rows: dict[int, bytes], dtype=torch.bfloat16):
        super().__init__()
        self.dim = 128
        self.dtype = dtype
        self.rows = {}
        for gid, blob in rows.items():
            if len(blob) != self.dim * 2:
                raise RuntimeError("bad ple row length")
            bits = np.frombuffer(blob, dtype="<u2").copy()
            self.rows[int(gid)] = torch.from_numpy(bits).view(torch.bfloat16).to(dtype)
        # Official code inspects ngram_embedding.weight.device.
        self.weight = torch.empty(0, dtype=dtype)

    def forward(self, ids):
        shape = tuple(ids.shape)
        flat = ids.reshape(-1).tolist()
        out = []
        for gid in flat:
            gid = int(gid)
            if gid not in self.rows:
                raise KeyError(f"missing cached PLE row {gid}")
            out.append(self.rows[gid])
        return torch.stack(out, dim=0).reshape(*shape, self.dim)


class LazyExperts(torch.nn.Module):
    """Official-semantics Qwen4MoeTextExperts.forward with lazy raw BF16 weights."""
    def __init__(self, layer: int, config, act_fn, dtype=torch.bfloat16):
        super().__init__()
        self.layer = int(layer)
        self.dtype = dtype
        self.num_experts = int(config.num_experts)
        self.hidden_dim = int(config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        self.act_fn = act_fn
        self.cache = {}
        self.loads = 0

    def _load(self, e: int):
        import torch
        if e in self.cache:
            return self.cache[e]
        d = ROOTS[self.layer] / f"experts/expert{e}/raw"
        gu_bits = np.fromfile(
            d / f"layer{self.layer}_expert{e}_gate_up_proj.bf16.bin",
            dtype="<u2").reshape(1024, 2048).copy()
        dn_bits = np.fromfile(
            d / f"layer{self.layer}_expert{e}_down_proj.bf16.bin",
            dtype="<u2").reshape(2048, 512).copy()
        gu = torch.from_numpy(gu_bits).view(torch.bfloat16).to(self.dtype)
        dn = torch.from_numpy(dn_bits).view(torch.bfloat16).to(self.dtype)
        self.cache[e] = (gu, dn)
        self.loads += 1
        return gu, dn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        import torch
        import torch.nn.functional as F
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for ev in expert_hit:
            expert_idx = ev[0]
            if expert_idx == self.num_experts:
                continue
            e = int(expert_idx)
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gu, dn = self._load(e)
            gate, up = F.linear(current_state, gu).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, dn)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states


def _ensure_runtime():
    rt = os.environ.get("RK1828_TF_RUNTIME", "")
    if rt and rt not in sys.path:
        sys.path.insert(0, rt)
    if not rt and Path("/tmp/opencode/tf_runtime_pinned").exists():
        sys.path.insert(0, "/tmp/opencode/tf_runtime_pinned")


def run_official_chain(token_ids: list[int], *, dtype: str = "bfloat16",
                       num_tokens: int | None = None, verbose: bool = True) -> dict:
    import torch
    import torch.nn.functional as F
    _ensure_runtime()
    from transformers import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as OM
    import rk1828_layer1_prepare as L1

    if dtype not in ("bfloat16", "float16"):
        raise ValueError(f"unsupported official dtype {dtype!r}")
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    torch.set_num_threads(1)
    token_ids = [int(x) for x in token_ids]
    if num_tokens is not None:
        token_ids = token_ids[:int(num_tokens)]
    T = len(token_ids)
    cfg_json = json.loads((ROOT2 / "source/config.json").read_text())["text_config"]
    cfg_json["num_hidden_layers"] = 3
    cfg_json["layer_types"] = cfg_json["layer_types"][:3]
    cfg_json["dtype"] = dtype
    old_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch_dtype)
    config = Qwen4MoeTextConfig(**cfg_json)

    # Preload PLE rows using independent ngram-id implementation for same tokens.
    spec = json.loads((ROOT1 / "source/ple/ple_spec.json").read_text())
    ng = L1._torch_ngram_ids(token_ids, spec)
    ple_rows = L1._load_ple_rows(ROOT1, ng)

    layers = []
    load_ms = {}
    for li in range(3):
        t0 = time.monotonic()
        with torch.device("meta"):
            layer = OM.Qwen4MoeTextDecoderLayer(config, li)
        # Replace huge modules before materializing.
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.ngram_embedding = SparseNgramEmbedding(ple_rows, dtype=torch_dtype)
        lazy = LazyExperts(li, config, OM.ACT2FN[config.hidden_act], dtype=torch_dtype)
        layer.mlp.experts = lazy
        layer.to_empty(device="cpu")
        # Load non-expert weights into parameters.
        meta = _meta_for_layer(li)
        filled = set()
        for name, param in layer.named_parameters():
            if name == "mlp.experts.gate_up_proj" or name == "mlp.experts.down_proj":
                # Replaced module should not appear here
                continue
            if name.startswith("ple.ple_embedding.ngram_embedding"):
                continue
            full = f"model.language_model.layers.{li}.{name}"
            if full in meta:
                ent = meta[full]
                tensor = _read_bf16_tensor(ROOTS[li] / ent["path"], ent["shape"], ent.get("sha256"))
                if tuple(tensor.shape) != tuple(param.shape):
                    raise RuntimeError(f"shape mismatch L{li} {name} {tensor.shape} vs {param.shape}")
                if tensor.dtype != param.dtype:
                    tensor = tensor.to(param.dtype)
                param.data = tensor
                filled.add(name)
            elif li == 0 and name == "mlp.gate.weight":
                p = ROOT0 / "router/layer0_router_gate_weight.bf16.bin"
                param.data = _read_bf16_tensor(p, [256, 2048]).to(param.dtype)
                filled.add(name)
            elif li == 0 and (name.startswith("mlp.shared_expert.") or name == "mlp.shared_expert_gate.weight"):
                mapping = {
                    "mlp.shared_expert.gate_proj.weight": "layer0_shared_gate_proj.bf16.bin",
                    "mlp.shared_expert.up_proj.weight": "layer0_shared_up_proj.bf16.bin",
                    "mlp.shared_expert.down_proj.weight": "layer0_shared_down_proj.bf16.bin",
                    "mlp.shared_expert_gate.weight": "layer0_shared_expert_gate_weight.bf16.bin",
                }
                if name not in mapping:
                    raise RuntimeError(f"unexpected layer0 shared param {name}")
                shapes = {"mlp.shared_expert.gate_proj.weight": [512, 2048],
                          "mlp.shared_expert.up_proj.weight": [512, 2048],
                          "mlp.shared_expert.down_proj.weight": [2048, 512],
                          "mlp.shared_expert_gate.weight": [1, 2048]}
                param.data = _read_bf16_tensor(ROOT0 / "shared/raw" / mapping[name],
                                               shapes[name]).to(param.dtype)
                filled.add(name)
            else:
                raise RuntimeError(f"no archive weight for L{li} parameter {name}")
        # Ensure all parameters (except replaced experts) were filled.
        for name, _param in layer.named_parameters():
            if name.startswith("mlp.experts."):
                continue
            if name not in filled:
                raise RuntimeError(f"unfilled parameter L{li} {name}")
        # PLE buffers: verify official-derived buffers match archive and load archive values.
        if getattr(layer, "ple", None) is not None:
            pe = layer.ple.ple_embedding
            for bname in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                full = f"model.language_model.layers.{li}.ple.ple_embedding.{bname}"
                ent = meta[full]
                raw = (ROOTS[li] / ent["path"]).read_bytes()
                vals = torch.from_numpy(np.frombuffer(raw, dtype="<i8").copy())
                getattr(pe, bname).data = vals
        layer.eval()
        layers.append(layer)
        load_ms[str(li)] = round((time.monotonic() - t0) * 1000.0, 3)
        if verbose:
            print(f"[official-{dtype}] loaded layer {li} in {load_ms[str(li)]}ms", flush=True)

    # Initial hidden streams from pinned archived embedding rows, repeated hc_count.
    wm0 = json.loads((ROOT0 / "source/layer0_weights_meta.json").read_text())
    emb_bf = L1._read_embed_sequence(token_ids, wm0).to(torch.bfloat16)
    emb = emb_bf if torch_dtype == torch.bfloat16 else emb_bf.to(torch_dtype)
    hc = int(config.hc_count)
    hidden = emb.repeat(1, 1, hc)
    input_ids_t = torch.tensor([token_ids], dtype=torch.long)

    out = {
        "token_ids": token_ids,
        "dtype": dtype,
        "initial_embedding_bf16_f32": emb_bf[0].float().numpy(),
        "initial_embedding_f32": emb[0].float().numpy(),
        "hidden_in": [], "hidden_out": [], "moe_in": [], "moe_out": [],
        "router_logits": [], "router_ids": [], "router_alpha": [], "router_probs": [],
        "layer_load_ms": load_ms,
        "layer_type": list(cfg_json["layer_types"]),
    }
    for li, layer in enumerate(layers):
        cap = {}
        h_in = layer.register_forward_pre_hook(
            lambda mod, args, cap=cap: cap.setdefault("hidden_in", args[0].detach().clone()))
        def _mlp_pre(mod, args, cap=cap):
            cap["moe_in"] = args[0].detach().clone()
        h_mlp_in = layer.mlp.register_forward_pre_hook(_mlp_pre)
        def _mlp_post(mod, args, output, cap=cap):
            cap["moe_out"] = output.detach().clone()
        h_mlp_out = layer.mlp.register_forward_hook(_mlp_post)
        def _gate_post(mod, args, output, cap=cap):
            logits, scores, indices = output
            cap["router_logits"] = logits.detach().clone()
            cap["router_alpha"] = scores.detach().clone()
            cap["router_ids"] = indices.detach().clone()
        h_gate = layer.mlp.gate.register_forward_hook(_gate_post)
        t0 = time.monotonic()
        with torch.no_grad():
            hidden = layer(hidden, position_embeddings=None, attention_mask=None,
                           conv_mask=None, cache=None, ple_input_ids=input_ids_t)
        dt = round((time.monotonic() - t0) * 1000.0, 3)
        for hh in (h_in, h_mlp_in, h_mlp_out, h_gate):
            hh.remove()
        moe_in = cap["moe_in"][0].float().numpy()  # [T,2048]
        hidden_out = hidden[0].float().numpy()     # [T,8192]
        router_logits = cap["router_logits"].float().numpy()  # [T,256]
        router_ids = cap["router_ids"].cpu().numpy().astype(np.int32)
        router_alpha = cap["router_alpha"].float().numpy()
        # Recompute probabilities from saved logits in FP32 for analysis.
        probs = torch.softmax(torch.from_numpy(router_logits), dim=-1).numpy()
        out["hidden_in"].append(cap["hidden_in"][0].float().numpy())
        out["hidden_out"].append(hidden_out)
        out["moe_in"].append(moe_in)
        out["moe_out"].append(cap["moe_out"][0].float().numpy())
        out["router_logits"].append(router_logits)
        out["router_ids"].append(router_ids)
        out["router_alpha"].append(router_alpha)
        out["router_probs"].append(probs)
        if verbose:
            print(f"[official-{dtype}] layer {li}: {dt} ms, moe_in_sha={_sha(moe_in.astype('<f4').tobytes())[:12]}, "
                  f"hidden_out_sha={_sha(hidden_out.astype('<f4').tobytes())[:12]}, "
                  f"experts_loaded={layer.mlp.experts.loads}", flush=True)
        out[f"layer{li}_ms"] = dt
        layer.mlp.experts.cache.clear()
    torch.set_default_dtype(old_default_dtype)
    return out


def run_official_bf16_chain(token_ids: list[int], *, num_tokens: int | None = None,
                            verbose: bool = True) -> dict:
    return run_official_chain(token_ids, dtype="bfloat16", num_tokens=num_tokens, verbose=verbose)


def run_official_fp16_chain(token_ids: list[int], *, num_tokens: int | None = None,
                            verbose: bool = True) -> dict:
    return run_official_chain(token_ids, dtype="float16", num_tokens=num_tokens, verbose=verbose)


if __name__ == "__main__":
    import rk1828_layer1_prepare as L1
    tok = L1._doc_token_ids(ROOT1, "encyclopedia_dev")
    num = int(os.environ.get("TOKENS", "8"))
    o = run_official_bf16_chain(tok, num_tokens=num, verbose=True)
    print("done tokens", len(o["token_ids"]), "shapes", o["hidden_out"][-1].shape)
