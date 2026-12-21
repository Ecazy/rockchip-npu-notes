#!/usr/bin/env python3
"""Independent CPU FP16 full 3-layer Qwen4 MoE implementation (from token IDs).

Implements the same pinned equations as the official model using repository-side
independent functions on torch.float16 tensors/weights converted from archived
BF16 checkpoints.  Routed experts/shared/router run on CPU (lazy expert loading);
non-MoE glue functions are shared with the RK1828 C/D full-chain device probe so
B vs C/D isolate device execution and W4 quantization effects.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_layer1_prepare as L1  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_real_corpus_prepare as RP  # noqa: E402
import rk1828_w4a16_sublayer_core as SC  # noqa: E402
import rk1828_official_bf16_runner as OAR  # noqa: E402

ROOT0 = OAR.ROOT0
ROOT1 = OAR.ROOT1
ROOT2 = OAR.ROOT2
ROOTS = OAR.ROOTS
HIDDEN = 2048


def _read_bf16_to_fp16(path: Path, shape: list[int], sha: str | None = None) -> torch.Tensor:
    raw = path.read_bytes()
    if sha is not None:
        if hashlib.sha256(raw).hexdigest() != sha:
            raise RuntimeError(f"sha mismatch {path}")
    bits = np.frombuffer(raw, dtype="<u2").reshape(shape).copy()
    return torch.from_numpy(bits).view(torch.bfloat16).to(torch.float16)


def _meta_for_layer(layer: int) -> dict:
    return OAR._meta_for_layer(layer)


def load_layer_weights_fp16(layer: int) -> dict:
    meta = _meta_for_layer(layer)
    root = ROOTS[layer]
    prefix = f"model.language_model.layers.{layer}."
    out = {
        "attn_hyper_connection": {}, "mlp_hyper_connection": {},
        "linear_attn": {}, "ple": {},
        "mlp": {}, "ple_embedding_buffers": {},
    }
    for full, ent in meta.items():
        if not full.startswith(prefix):
            continue
        suffix = full[len(prefix):]
        if suffix.startswith("ple.ple_embedding."):
            k = suffix[len("ple.ple_embedding."):]
            if k == "ngram_embedding.weight":
                continue
            raw = (root / ent["path"]).read_bytes()
            vals = torch.from_numpy(np.frombuffer(raw, dtype="<i8").copy())
            out["ple_embedding_buffers"][k] = vals
            continue
        t = _read_bf16_to_fp16(root / ent["path"], ent["shape"], ent.get("sha256"))
        if suffix.startswith("attn_hyper_connection."):
            k = suffix[len("attn_hyper_connection."):]
            if k.endswith(".weight"):
                k = k[:-len(".weight")]
            out["attn_hyper_connection"][k] = t
        elif suffix.startswith("mlp_hyper_connection."):
            k = suffix[len("mlp_hyper_connection."):]
            if k.endswith(".weight"):
                k = k[:-len(".weight")]
            out["mlp_hyper_connection"][k] = t
        elif suffix.startswith("linear_attn."):
            k = suffix[len("linear_attn."):]
            out["linear_attn"][k] = t
        elif suffix.startswith("ple."):
            k = suffix[len("ple."):]
            out["ple"][k] = t
        elif suffix.startswith("mlp."):
            k = suffix[len("mlp."):]
            if k.startswith("experts."):
                continue
            out["mlp"][k] = t
        else:
            raise RuntimeError(f"unhandled layer {layer} tensor {suffix}")
    if layer == 0:
        out["mlp"]["gate.weight"] = _read_bf16_to_fp16(
            ROOT0 / "router/layer0_router_gate_weight.bf16.bin", [256, 2048])
        out["mlp"]["shared_expert.gate_proj.weight"] = _read_bf16_to_fp16(
            ROOT0 / "shared/raw/layer0_shared_gate_proj.bf16.bin", [512, 2048])
        out["mlp"]["shared_expert.up_proj.weight"] = _read_bf16_to_fp16(
            ROOT0 / "shared/raw/layer0_shared_up_proj.bf16.bin", [512, 2048])
        out["mlp"]["shared_expert.down_proj.weight"] = _read_bf16_to_fp16(
            ROOT0 / "shared/raw/layer0_shared_down_proj.bf16.bin", [2048, 512])
        out["mlp"]["shared_expert_gate.weight"] = _read_bf16_to_fp16(
            ROOT0 / "shared/raw/layer0_shared_expert_gate_weight.bf16.bin", [1, 2048])
    # Sanity required keys
    for k in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
        if k not in out["attn_hyper_connection"] or k not in out["mlp_hyper_connection"]:
            raise RuntimeError(f"missing hyper key {k} L{layer}")
    for k in ("gate.weight", "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight",
              "shared_expert.down_proj.weight", "shared_expert_gate.weight"):
        if k not in out["mlp"]:
            raise RuntimeError(f"missing mlp key {k} L{layer}: {list(out['mlp'])}")
    return out


def load_embed_fp16(token_ids: list[int]) -> torch.Tensor:
    wm = json.loads((ROOT0 / "source/layer0_weights_meta.json").read_text())
    rows = wm["embed_rows"]
    vals = []
    for tid in token_ids:
        m = rows[str(tid)] if str(tid) in rows else rows[tid]
        p = ROOT0 / m["path"]
        raw = p.read_bytes()
        if len(raw) != HIDDEN * 2 or hashlib.sha256(raw).hexdigest() != m["sha256"]:
            raise RuntimeError(f"bad embed row {tid}")
        bits = np.frombuffer(raw, dtype="<u2").copy()
        vals.append(torch.from_numpy(bits).view(torch.bfloat16).to(torch.float16))
    return torch.stack(vals, dim=0).unsqueeze(0)


def load_ple_emb_fp16(token_ids: list[int]) -> torch.Tensor:
    spec = json.loads((ROOT1 / "source/ple/ple_spec.json").read_text())
    ng = L1._torch_ngram_ids(token_ids, spec)
    rows = L1._load_ple_rows(ROOT1, ng)
    T = len(token_ids)
    heads = int(spec["ngram_heads"])
    hd = int(spec["head_dim"])
    if ng.shape != (T, heads):
        raise RuntimeError(f"bad ngram ids {ng.shape}")
    arr = torch.empty((T, heads, hd), dtype=torch.float16)
    for t in range(T):
        for h in range(heads):
            blob = rows[int(ng[t, h])]
            bits = np.frombuffer(blob, dtype="<u2").copy()
            arr[t, h] = torch.from_numpy(bits).view(torch.bfloat16).to(torch.float16)
    return arr.reshape(1, T, heads * hd)


def ple_forward_fp16(hidden_states: torch.Tensor, ple_emb: torch.Tensor, ple_w: dict,
                     config: dict) -> torch.Tensor:
    T = hidden_states.shape[1]
    hc = int(config["hc_count"])
    hidden = int(config["hidden_size"])
    eps = float(config["rms_norm_eps"])
    emb = ple_emb.to(dtype=hidden_states.dtype)
    key = F.linear(emb, ple_w["key_proj.weight"])
    key_normed = RP.rms_norm_grouped(key, ple_w["norm_key.weight"], eps, hidden).unflatten(-1, (hc, hidden))
    value = F.linear(emb, ple_w["value_proj.weight"])
    query_normed = RP.rms_norm_grouped(hidden_states, ple_w["norm_query.weight"], eps, hidden).unflatten(-1, (hc, hidden))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    with torch.no_grad():
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = RP.rms_norm_grouped(gated_value.flatten(-2), ple_w["norm_conv.weight"], eps, hidden)
        gated_value_flat = gated_value.flatten(-2)
        cw = ple_w["conv1d.weight"]
        dilation = int(config["ngram_size"])
        latent = gated_value_normed.transpose(1, 2)
        conv_out = F.conv1d(latent.to(cw.dtype), weight=cw, bias=None,
                            padding=(cw.shape[-1] - 1) * dilation,
                            groups=cw.shape[0], dilation=dilation)[:, :, :T]
        conv_out = F.silu(conv_out).to(latent.dtype).transpose(1, 2)
        output = gated_value_flat + conv_out
    return output.to(hidden_states.dtype)


def non_moe_step_fp16(hidden: torch.Tensor, layer_idx: int, lw: dict, config: dict,
                      ple_emb: torch.Tensor | None, capture: dict | None = None,
                      timings: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Run PLE/attention/GDN/hyper through MLP hyper input; return (hidden_after_attn, moe_in)."""
    t_phase = time.perf_counter()
    if layer_idx == 1 and ple_emb is not None:
        ple_out = ple_forward_fp16(hidden, ple_emb, lw["ple"], config)
        hidden = (hidden + ple_out).to(torch.float16)
    if timings is not None:
        timings["cpu_ple_forward"] = (time.perf_counter() - t_phase) * 1000.0
    t_phase = time.perf_counter()
    mixed_attn, hyper_attn, inject_attn = RP.gated_residual(
        hidden, lw["attn_hyper_connection"], config, use_combine=True)
    if timings is not None:
        timings["cpu_hyper_attn_mix"] = (time.perf_counter() - t_phase) * 1000.0
    t_phase = time.perf_counter()
    attn_out = RP.gated_delta_net(mixed_attn, lw["linear_attn"], config)
    if timings is not None:
        timings["cpu_gdn_linear_attention"] = (time.perf_counter() - t_phase) * 1000.0
    t_phase = time.perf_counter()
    hidden_after_attn = (hyper_attn + (attn_out.unsqueeze(-2) * inject_attn.unsqueeze(-1)).flatten(-2)).to(torch.float16)
    if timings is not None:
        timings["cpu_attn_inject_residual"] = (time.perf_counter() - t_phase) * 1000.0
    t_phase = time.perf_counter()
    moe_in_3d, hyper_mlp, inject_mlp = RP.gated_residual(
        hidden_after_attn, lw["mlp_hyper_connection"], config, use_combine=True)
    if timings is not None:
        timings["cpu_hyper_mlp_mix"] = (time.perf_counter() - t_phase) * 1000.0
    if capture is not None:
        capture["mixed_attn"] = mixed_attn.detach().clone()
        capture["attn_out"] = attn_out.detach().clone()
        capture["hidden_after_attn"] = hidden_after_attn.detach().clone()
        capture["hyper_mlp"] = hyper_mlp.detach().clone()
        capture["inject_mlp"] = inject_mlp.detach().clone()
    return hyper_mlp, inject_mlp, moe_in_3d


def apply_moe_residual_fp16(hidden_after_attn_or_hyper: torch.Tensor, inject_mlp: torch.Tensor,
                            moe_out: torch.Tensor) -> torch.Tensor:
    # In our independent layer flow, hyper_mlp is passed in the first arg here.
    moe_out = moe_out.to(hidden_after_attn_or_hyper.dtype)
    return (hidden_after_attn_or_hyper + (moe_out.unsqueeze(-2) * inject_mlp.unsqueeze(-1)).flatten(-2)).to(torch.float16)


def cpu_router_fp16(moe_in: torch.Tensor, router_w_fp16: torch.Tensor) -> dict:
    X_np = np.ascontiguousarray(moe_in[0].to(torch.float16).numpy())
    W32 = router_w_fp16.float().numpy()
    return RT.independent_router_fp32(X_np, W32)


def cpu_shared_gate_moe_fp16(moe_in: torch.Tensor, shared_w: dict, gate_w_fp16: torch.Tensor,
                             router_w_fp16: torch.Tensor, *, routed_slot_F: np.ndarray | None = None,
                             routed_combine: np.ndarray | None = None,
                             precomputed_router: dict | None = None,
                             timings: dict | None = None) -> dict:
    """Compute router/shared/gate in FP32 from FP16 weights and X (FP16 storage).

    If routed_slot_F is None, computes CPU routed experts too (path B); otherwise uses
    supplied device routed slot outputs/combined output (path C/D).
    """
    X = moe_in[0]
    T = int(X.shape[0])
    t_phase = time.perf_counter()
    x32 = np.ascontiguousarray(X.float().numpy())
    if precomputed_router is None:
        llm = cpu_router_fp16(moe_in, router_w_fp16)
    else:
        llm = precomputed_router
    ids = np.ascontiguousarray(llm["ids"], dtype=np.int32)
    alpha = np.ascontiguousarray(llm["alpha"], dtype=np.float32)
    t_comb = time.perf_counter()
    if routed_combine is None:
        if routed_slot_F is None:
            raise ValueError("need routed_slot_F or routed_combine")
        routed_combine = MD.combine_fp32(routed_slot_F, alpha)
    if timings is not None:
        timings["cpu_routed_combine"] = (time.perf_counter() - t_comb) * 1000.0 + (
            (t_comb - t_phase) * 1000.0 if precomputed_router is None else 0.0)
    # Shared expert FP32 math on exact FP16-converted weights (or provided dequant W4 weights).
    t_phase = time.perf_counter()
    wg = np.ascontiguousarray(shared_w["wg_fp32"], dtype=np.float32)
    wu = np.ascontiguousarray(shared_w["wu_fp32"], dtype=np.float32)
    wd = np.ascontiguousarray(shared_w["wd_fp32"], dtype=np.float32)
    g = (x32 @ wg).astype(np.float32)
    u = (x32 @ wu).astype(np.float32)
    z = (RP_silu(g) * u).astype(np.float32)
    shared_F = (z @ wd).astype(np.float32)
    if timings is not None:
        timings["cpu_shared_ffn"] = (time.perf_counter() - t_phase) * 1000.0
    t_phase = time.perf_counter()
    gate_w = np.ascontiguousarray(gate_w_fp16.float().numpy(), dtype=np.float32)
    gate_logit = (x32 @ gate_w.T).astype(np.float32)
    gate_sig = (1.0 / (1.0 + np.exp(-np.clip(gate_logit, -80, 80)))).astype(np.float32)
    if timings is not None:
        timings["cpu_shared_gate"] = (time.perf_counter() - t_phase) * 1000.0
    t_phase = time.perf_counter()
    gated = (gate_sig * shared_F).astype(np.float32)
    moe_out_f32 = (routed_combine + gated).astype(np.float32)
    moe_out = torch.from_numpy(moe_out_f32).to(torch.float16).reshape(1, T, HIDDEN)
    if timings is not None:
        timings["cpu_moe_gate_add"] = (time.perf_counter() - t_phase) * 1000.0
    return {
        "ids": ids, "alpha": alpha, "logits": llm["logits"], "probs": llm["probs"],
        "routed_Y": routed_combine.astype(np.float32), "shared_F": shared_F,
        "gate_logit": gate_logit, "gate_sig": gate_sig, "gated": gated,
        "moe_out_f32": moe_out_f32,
        "moe_out": moe_out,
    }


def RP_silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    sig = np.where(x >= 0, 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80))),
                   np.exp(np.clip(x, -80, 80)) / (1.0 + np.exp(np.clip(x, -80, 80))))
    return (x * sig).astype(np.float32)


def cpu_routed_slots_fp16(layer: int, X_fp16_np: np.ndarray, ids: np.ndarray,
                          cache: dict) -> np.ndarray:
    T = int(X_fp16_np.shape[0])
    x32 = np.asarray(X_fp16_np, dtype=np.float32)
    slot = np.zeros((T, 8, HIDDEN), dtype=np.float32)
    by_e: dict[int, list[tuple[int, int]]] = {}
    for t in range(T):
        for s in range(8):
            by_e.setdefault(int(ids[t, s]), []).append((t, s))
    for e, occ in sorted(by_e.items()):
        if e not in cache:
            d = ROOTS[layer] / f"experts/expert{e}/raw"
            gu = np.fromfile(d / f"layer{layer}_expert{e}_gate_up_proj.bf16.bin", dtype="<u2").reshape(1024, 2048)
            dn = np.fromfile(d / f"layer{layer}_expert{e}_down_proj.bf16.bin", dtype="<u2").reshape(2048, 512)
            # BF16 -> FP16 -> exact FP32 values
            gu16 = torch.from_numpy(gu.copy()).view(torch.bfloat16).to(torch.float16).float().numpy()
            dn16 = torch.from_numpy(dn.copy()).view(torch.bfloat16).to(torch.float16).float().numpy()
            cache[e] = (gu16[:512].copy(), gu16[512:].copy(), dn16.copy())
        gate, up, down = cache[e]
        tokens = [t for t, _s in occ]
        x = x32[tokens]
        g = x @ gate.T
        u = x @ up.T
        z = RP_silu(g) * u
        f = z @ down.T
        for i, (t, s) in enumerate(occ):
            slot[t, s] = f[i]
    return slot


def run_independent_fp16_chain(token_ids: list[int], *, num_tokens: int | None = None,
                               verbose: bool = True) -> dict:
    torch.set_num_threads(1)
    token_ids = [int(x) for x in token_ids]
    if num_tokens is not None:
        token_ids = token_ids[:int(num_tokens)]
    T = len(token_ids)
    config = json.loads((ROOT2 / "source/config.json").read_text())["text_config"]
    spec = json.loads((ROOT1 / "source/ple/ple_spec.json").read_text())
    # Precompute PLE embedding for these tokens (FP16 values from BF16 rows)
    ple_emb = load_ple_emb_fp16(token_ids)
    wm0 = json.loads((ROOT0 / "source/layer0_weights_meta.json").read_text())
    emb = load_embed_fp16(token_ids)
    hc = int(config["hc_count"])
    hidden = emb.repeat(1, 1, hc)
    out = {"token_ids": token_ids,
           "initial_embedding_fp16_f32": emb[0].float().numpy(),
           "hidden_in": [], "hidden_out": [], "moe_in": [], "moe_out": [],
           "router_logits": [], "router_ids": [], "router_alpha": [], "router_probs": [],
           "layer_ms": []}
    for layer in range(3):
        t0 = time.monotonic()
        lw = load_layer_weights_fp16(layer)
        # Derive FP16 shared weights in the same contract as shared_payloads_for_variant("fp16")
        sw_eff = {
            "wg_fp32": lw["mlp"]["shared_expert.gate_proj.weight"].float().numpy().T.copy(),
            "wu_fp32": lw["mlp"]["shared_expert.up_proj.weight"].float().numpy().T.copy(),
            "wd_fp32": lw["mlp"]["shared_expert.down_proj.weight"].float().numpy().T.copy(),
        }
        # Check orientation: official Linear weight [out,in], shared_payloads uses wg_fp32 [in,out] (since x@wg). Transpose.
        # Actually RP/MR shared weights shapes in load_shared_weights are [2048,512]; checkpoint gate_proj [512,2048] -> transpose.
        cap = {}
        hidden_in = hidden
        hyper_mlp, inject_mlp, moe_in = non_moe_step_fp16(hidden_in, layer, lw, config, ple_emb, cap)
        router_w = lw["mlp"]["gate.weight"]
        gate_w = lw["mlp"]["shared_expert_gate.weight"]
        # CPU independent routed experts (FP32 accumulation from FP16 values).
        llm = cpu_router_fp16(moe_in, router_w)
        ecache = {}
        slot_F = cpu_routed_slots_fp16(layer, moe_in[0].numpy(), llm["ids"], ecache)
        moe = cpu_shared_gate_moe_fp16(moe_in, sw_eff, gate_w, router_w,
                                        routed_slot_F=slot_F)
        # moe dict router inputs recomputed; use exact llm ids/alpha already in moe? cpu_shared recomputes same deterministic.
        hidden_out = apply_moe_residual_fp16(hyper_mlp, inject_mlp, moe["moe_out"])
        hidden = hidden_out
        out["hidden_in"].append(hidden_in[0].float().numpy())
        out["hidden_out"].append(hidden_out[0].float().numpy())
        out["moe_in"].append(moe_in[0].float().numpy())
        out["moe_out"].append(moe["moe_out"][0].float().numpy())
        out["router_logits"].append(moe["logits"].astype(np.float32))
        out["router_ids"].append(moe["ids"].astype(np.int32))
        out["router_alpha"].append(moe["alpha"].astype(np.float32))
        out["router_probs"].append(moe["probs"].astype(np.float32))
        dt = round((time.monotonic() - t0) * 1000.0, 3)
        out["layer_ms"].append(dt)
        if verbose:
            print(f"[indep-B] layer {layer}: {dt} ms, moe_in_sha="
                  f"{hashlib.sha256(moe_in[0].float().numpy().astype('<f4').tobytes()).hexdigest()[:12]}, "
                  f"hidden_out_sha={hashlib.sha256(hidden_out[0].float().numpy().astype('<f4').tobytes()).hexdigest()[:12]}",
                  flush=True)
    return out


if __name__ == "__main__":
    import os
    tok = L1._doc_token_ids(ROOT1, "encyclopedia_dev")
    num = int(os.environ.get("TOKENS", "8"))
    o = run_independent_fp16_chain(tok, num_tokens=num, verbose=True)
    print("done tokens", len(o["token_ids"]), "shapes", o["hidden_out"][-1].shape)
