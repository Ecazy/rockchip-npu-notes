#!/usr/bin/env python3
"""CPU BF16 non-MoE glue for continuous device Layer0->Layer1->Layer2 MoE chain.

The three MoE sublayers execute on the RK1828; embedding/attention/GDN/PLE/HC
glue stays on CPU in pinned BF16 semantics, matching the frozen archive tooling.
For the full 64-token encyclopedia_dev prefix all window tokens are replaced by
device MoE outputs at each layer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
ROOT2 = WORKSPACE / "results/2026-12-20-moe-layer2-validation"
HIDDEN = 2048
TOKENS = 64


class ThreeLayerChainContext:
    def __init__(self, *, tokens: int = TOKENS):
        import torch
        torch.set_num_threads(1)
        import rk1828_layer1_prepare as L1
        import rk1828_layer2_prepare as L2P
        import rk1828_real_corpus_prepare as RP
        self.torch = torch
        self.L1 = L1
        self.L2P = L2P
        self.RP = RP
        self.tokens = int(tokens)
        self.config = json.loads((ROOT1 / "source/config.json").read_text())["text_config"]
        self.spec = json.loads((ROOT1 / "source/ple/ple_spec.json").read_text())
        self.fw0, self.sw0, self.router0, self.wm0 = L1.load_layer0_fw_and_moe()
        self.fw1 = L1.load_layer1_fw_weights(ROOT1)
        self.fw2 = L2P.load_fw_layer2(ROOT2)
        self.token_ids = L1._doc_token_ids(ROOT1, "encyclopedia_dev")
        self.ng_full = np.load(ROOT1 / "source/ple/ngram_ids/encyclopedia_dev.npy")
        # Archived full layer-0 MoE input bits for baseline cross-checks.
        meta1 = json.loads((ROOT1 / "source/hidden/encyclopedia_dev/meta.json").read_text())
        info = meta1["intermediates"]["layer0_moe_input"]
        raw_path = ROOT1 / info["path"]
        self.layer0_moe_input_bits = np.frombuffer(
            raw_path.read_bytes(), dtype="<u2").reshape(info["shape"]).copy()
        self._ctx_cache = {}

    def prefix_context(self, end: int) -> dict:
        if int(end) in self._ctx_cache:
            return self._ctx_cache[int(end)]
        torch = self.torch
        L1 = self.L1
        RP = self.RP
        end = int(end)
        if end < 1 or end > len(self.token_ids):
            raise ValueError(f"bad end {end}")
        emb = L1._read_embed_sequence(self.token_ids[:end], self.wm0)
        with torch.no_grad():
            hc = int(self.config["hc_count"])
            hidden0 = emb.repeat(1, 1, hc)
            mixed_attn0, hyper0, attn_inject0 = RP.gated_residual(
                hidden0, self.fw0["attn_hyper_connection"], self.config)
            attn0 = RP.gated_delta_net(mixed_attn0, self.fw0["linear_attn"], self.config)
            hidden_after_attn0 = hyper0 + (
                attn0.unsqueeze(-2) * attn_inject0.unsqueeze(-1)).flatten(-2)
            mixed_mlp0, hyper0b, mlp_inject0 = RP.gated_residual(
                hidden_after_attn0, self.fw0["mlp_hyper_connection"], self.config)
        X0 = np.ascontiguousarray(mixed_mlp0[0].to(torch.float16).cpu().numpy())
        arch = torch.from_numpy(self.layer0_moe_input_bits[0, :end].copy()).view(
            torch.bfloat16).to(torch.float16).numpy()
        if not np.array_equal(X0, arch):
            raise RuntimeError(f"reconstructed layer0 MoE input mismatch at end={end}")
        ng = self.ng_full[:end]
        row_map = L1._load_ple_rows(ROOT1, ng)
        ctx = {"end": end, "hyper0b": hyper0b, "mlp_inject0": mlp_inject0,
               "mixed_mlp0": mixed_mlp0, "ng": ng, "row_map": row_map, "X0": X0}
        self._ctx_cache[end] = ctx
        return ctx

    def derive_x1(self, ctx: dict, Y0: np.ndarray) -> tuple[np.ndarray, dict]:
        torch = self.torch
        end = int(ctx["end"])
        Y0 = np.asarray(Y0, dtype=np.float32)
        if Y0.shape != (end, HIDDEN) or not np.isfinite(Y0).all():
            raise RuntimeError(f"bad device Y0 {Y0.shape}")
        moe_bf = torch.from_numpy(Y0).to(torch.bfloat16).unsqueeze(0)
        with torch.no_grad():
            hidden_win = ctx["hyper0b"] + (
                moe_bf.unsqueeze(-2) * ctx["mlp_inject0"].unsqueeze(-1)).flatten(-2)
            mixed1, vis1 = self.L1.compute_layer1_mlp_input_bf16(
                hidden_win, ctx["ng"], self.fw1, self.config, ctx["row_map"], self.spec)
        X1 = np.ascontiguousarray(mixed1[0].to(torch.float16).cpu().numpy())
        if X1.shape != (end, HIDDEN) or not np.isfinite(X1).all():
            raise RuntimeError(f"bad derived X1 {X1.shape}")
        return X1, vis1

    def derive_x2(self, vis1: dict, Y1: np.ndarray) -> np.ndarray:
        torch = self.torch
        RP = self.RP
        end = int(vis1["hidden_after_attn"].shape[1])
        Y1 = np.asarray(Y1, dtype=np.float32)
        if Y1.shape != (end, HIDDEN) or not np.isfinite(Y1).all():
            raise RuntimeError(f"bad device Y1 {Y1.shape}")
        moe1_bf = torch.from_numpy(Y1).to(torch.bfloat16).unsqueeze(0)
        with torch.no_grad():
            hidden_after_moe1 = vis1["hidden_after_attn"] + (
                moe1_bf.unsqueeze(-2) * vis1["mlp_inject"].unsqueeze(-1)).flatten(-2)
            mixed_attn2, hyper2, attn_inject2 = RP.gated_residual(
                hidden_after_moe1, self.fw2["attn_hyper_connection"], self.config,
                use_combine=True)
            attn2 = RP.gated_delta_net(mixed_attn2, self.fw2["linear_attn"], self.config)
            hidden_after_attn2 = hyper2 + (
                attn2.unsqueeze(-2) * attn_inject2.unsqueeze(-1)).flatten(-2)
            mixed_mlp2, hyper2b, mlp_inject2 = RP.gated_residual(
                hidden_after_attn2, self.fw2["mlp_hyper_connection"], self.config,
                use_combine=True)
        X2 = np.ascontiguousarray(mixed_mlp2[0].to(torch.float16).cpu().numpy())
        if X2.shape != (end, HIDDEN) or not np.isfinite(X2).all():
            raise RuntimeError(f"bad derived X2 {X2.shape}")
        return X2

    def baseline_full64_check(self) -> dict:
        """Verify baseline CPU BF16 Layer1->Layer2 glue against archived Layer2 input."""
        torch = self.torch
        ctx = self.prefix_context(self.tokens)
        # Baseline Layer1 input comes from archived layer0 output streams (bidir context
        # not needed for token 0..63 prefix; use archived layer1 input directly).
        X1_arch = np.load(ROOT1 / "source/hidden/encyclopedia_dev/layer1_mlp_input_fp16.npy")
        bits1 = np.frombuffer(
            (ROOT1 / "source/hidden/encyclopedia_dev/layer1_mlp_input_bf16.bin").read_bytes(),
            dtype="<u2").reshape(1, len(X1_arch), HIDDEN).copy()
        hidden0_bits = np.frombuffer(
            (ROOT1 / "source/hidden/encyclopedia_dev/layer0_output_streams_bf16.bin").read_bytes(),
            dtype="<u2")
        hidden0 = torch.from_numpy(hidden0_bits.reshape(1, -1, 8192)[:, :self.tokens].copy()).view(
            torch.bfloat16)
        mixed1, vis1 = self.L1.compute_layer1_mlp_input_bf16(
            hidden0, ctx["ng"], self.fw1, self.config, ctx["row_map"], self.spec)
        x1 = mixed1[0].to(torch.float16).cpu().numpy()
        exp_x1 = torch.from_numpy(bits1[0, :self.tokens]).view(torch.bfloat16).to(torch.float16).numpy()
        if not np.array_equal(x1, exp_x1):
            raise RuntimeError("baseline layer1 input glue mismatch")
        moe1, diag1 = self.L2P.moe_bf16(mixed1, ROOT1, 1, {})
        X2 = self.derive_x2(vis1, moe1[0].float().cpu().numpy())
        arch2 = np.load(ROOT2 / "source/hidden/encyclopedia_dev/layer2_mlp_input_fp16.npy")[:self.tokens]
        diff = np.abs(X2.astype(np.float32) - arch2.astype(np.float32))
        return {
            "layer1_input_exact": True,
            "layer2_input_exact": bool(np.array_equal(X2, arch2)),
            "layer2_max_abs": float(diff.max()),
            "layer2_mean_abs": float(diff.mean()),
            "layer2_changed_elements": int(np.count_nonzero(diff)),
            "moe1_diag": diag1,
        }


if __name__ == "__main__":
    ctx = ThreeLayerChainContext()
    print(json.dumps(ctx.baseline_full64_check(), indent=2))
