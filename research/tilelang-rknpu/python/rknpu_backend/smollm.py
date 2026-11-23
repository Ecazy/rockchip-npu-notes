# SPDX-License-Identifier: GPL-3.0-or-later
"""SmolLM2-135M-Instruct execution over compiled TileLang->RKPlan artifacts.

The runner is deliberately a Host state machine around a frozen set of RKPlans:

* token embedding, RMSNorm, RoPE, GQA layout/merge, stable causal softmax,
  in-place KV append, logits concatenation and greedy selection are named
  registered Host actions;
* every Q/K/V/O projection, gate/up/down projection, attention QK/PV and
  lm_head shard is an immutable RKPlan lowered from a real TileLang PrimFunc;
* prefill uses a fixed 256-token bucket and decode uses M=1 plans;
* the persistent KV cache lives across token steps and is zeroed on reset.

No model matrix operation is recomputed on the Host.  A failed RKPlan raises the
existing runtime error and the runner does not continue to a later submission.
"""
from __future__ import annotations

import hashlib
import json
import math
import ctypes
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import (RK_E_INVALID, RK_E_NUMERIC_CONTRACT, RK_E_SCHEMA,
                     RK_E_SHAPE, RK_E_UNSUPPORTED, reject)
from .hybrid import HOST_ACTIONS, rope_table_cache_info, _rope_tables
from .models import PlanCall, RunStats
from .plan import Plan
from .runtime.ffi import LibRKPlan


PACKAGE_SCHEMA_VERSION = 1
PACKAGE_KIND = "smollm2-rkplan-package"
DECODE = "decode"
PREFILL = "prefill"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _f16(a: Any) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float16)


@dataclass(frozen=True)
class SmolLM2Config:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    eos_token_id: int
    bos_token_id: int
    pad_token_id: int
    tie_word_embeddings: bool
    hidden_act: str
    max_position_embeddings: int

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "SmolLM2Config":
        required = {
            "hidden_size", "intermediate_size", "vocab_size",
            "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "rms_norm_eps",
            "rope_theta", "eos_token_id", "bos_token_id", "pad_token_id",
            "tie_word_embeddings", "hidden_act", "max_position_embeddings",
        }
        missing, unknown = sorted(required - obj.keys()), sorted(
            obj.keys() - required)
        if missing or unknown:
            reject(RK_E_SCHEMA, "SmolLM2 config fields missing or unknown",
                   stage="smollm", actual={"missing": missing,
                                           "unknown": unknown})
        model = cls(**{k: obj[k] for k in required})
        if model.hidden_size % model.num_attention_heads:
            reject(RK_E_SHAPE, "hidden_size must divide attention heads",
                   stage="smollm")
        if model.head_dim != model.hidden_size // model.num_attention_heads:
            reject(RK_E_SHAPE,
                   "declared head_dim disagrees with hidden_size/num_heads",
                   stage="smollm")
        if model.num_attention_heads % model.num_key_value_heads:
            reject(RK_E_SHAPE, "GQA q/kv head counts must divide",
                   stage="smollm")
        if not model.tie_word_embeddings:
            reject(RK_E_UNSUPPORTED,
                   "this package requires the verified tied word embedding",
                   stage="smollm")
        return model

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "vocab_size": self.vocab_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "eos_token_id": self.eos_token_id,
            "bos_token_id": self.bos_token_id,
            "pad_token_id": self.pad_token_id,
            "tie_word_embeddings": self.tie_word_embeddings,
            "hidden_act": self.hidden_act,
            "max_position_embeddings": self.max_position_embeddings,
        }


_STAGE_STAT_FIELDS = (
    "upload_calls", "upload_bytes", "download_calls", "download_bytes",
    "task_count", "submit_count", "plan_call_us", "plan_workspace_us",
    "plan_pack_us", "plan_submit_wait_us", "plan_output_sync_us",
    "plan_download_us", "plan_guard_us", "plan_publish_us",
    "host_action_us", "host_action_bytes",
    "kv_state_init_calls", "kv_state_init_bytes", "kv_state_init_us",
    "kv_state_append_calls", "kv_state_append_bytes", "kv_state_append_us",
    "kv_state_clear_calls", "kv_state_clear_bytes", "kv_state_clear_us",
)


@dataclass
class GenerationResult:
    prompt_ids: list[int]
    generated_ids: list[int]
    stopped_by_eos: bool
    stop_reason: str
    prefill_us: float
    decode_us: float
    steps: list[dict[str, Any]] = field(default_factory=list)
    reset_us: float = 0.0
    sampling_us: float = 0.0
    first_sample_us: float = 0.0
    ttft_us: float = 0.0
    generate_wall_us: float = 0.0
    decode_forwards: int = 0
    output_tokens: int = 0
    stages: dict[str, Any] = field(default_factory=dict)
    profile: dict[str, Any] = field(default_factory=dict)
    profile_prefill: dict[str, Any] | None = None
    events: dict[str, Any] = field(default_factory=dict)
    eos_policy: dict[str, Any] = field(default_factory=dict)

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.generated_ids


class SmolLM2Runner:
    """Load a frozen SmolLM2 package and run stateful batch=1 generation."""

    def __init__(self, lib: LibRKPlan, package_dir: str | Path, *, fd: int,
                 stats: RunStats | None = None,
                 layer_indices: tuple[int, ...] | None = None,
                 share_constants: bool = True,
                 persistent_kv: bool = True,
                 profile: bool = False,
                 cache_host_weights: bool = True,
                 plan_overrides: dict[str, dict[str, Any]] | None = None,
                 gemm_backend: str = "tilelang",
                 attention_backend: str = "tilelang",
                 prefill_buckets: tuple[int, ...] | None = None,
                 profile_scope: str = "full"):
        if not isinstance(fd, int):
            reject(RK_E_INVALID, "SmolLM2Runner requires an integer fd",
                   stage="smollm")
        if fd < 0 and attention_backend == "tilelang":
            reject(RK_E_INVALID, "SmolLM2Runner requires a caller-owned fd>=0",
                   stage="smollm")
        if not isinstance(share_constants, bool) or not isinstance(
                persistent_kv, bool) or not isinstance(profile, bool) or                 not isinstance(cache_host_weights, bool):
            reject(RK_E_INVALID,
                   "share_constants, persistent_kv, profile and "
                   "cache_host_weights must be boolean and plan_overrides "
                   "must be a mapping", stage="smollm")
        if gemm_backend not in ("tilelang", "source_mm", "official_matmul"):
            reject(RK_E_INVALID,
                   "gemm_backend must be tilelang, source_mm or official_matmul",
                   stage="smollm", actual=gemm_backend)
        self.gemm_backend = gemm_backend
        try:
            self.npu_core_mask = int(os.environ.get("RKNPU_CORE_MASK", "1"))
        except ValueError:
            reject(RK_E_INVALID, "RKNPU_CORE_MASK must be an integer",
                   stage="smollm")
        if attention_backend not in ("tilelang", "source_mm", "stable_native"):
            reject(RK_E_INVALID,
                   "attention_backend must be tilelang, source_mm or stable_native",
                   stage="smollm", actual=attention_backend)
        if attention_backend != "tilelang" and gemm_backend != "source_mm":
            reject(RK_E_UNSUPPORTED,
                   f"{attention_backend} attention requires the source_mm GEMM "
                   "backend (same adapter library for both arms)",
                   stage="smollm")
        self.attention_backend = attention_backend
        self.external_gemm_keys: list[str] = []
        self.tilelang_plan_keys: list[str] = []
        self.attention_gemm_keys: list[str] = []
        self._attn_gemm: dict[str, Any] = {}
        self._attn_runtime: Any = None
        self.share_constants = share_constants
        # The streamed-B attention path never writes a device-resident KV
        # image, so the persistent-KV RKPlan state is unused there.
        self.persistent_kv = bool(persistent_kv) and \
            attention_backend == "tilelang"
        self.profile = bool(profile)
        if profile_scope not in ("full", "split"):
            reject(RK_E_INVALID, "profile_scope must be full or split",
                   stage="smollm", actual=profile_scope)
        self.profile_scope = profile_scope
        self.cache_host_weights = bool(cache_host_weights)
        self.plan_overrides = dict(plan_overrides or {})
        self.loaded_plan_override_hashes: dict[str, str] = {}
        self._profile_us: dict[str, float] = {}
        self._profile_count: dict[str, int] = {}
        # Production hot-path switches, each independent so their cost can be
        # attributed separately.  None of them changes the numeric path.
        self.finite_check = os.environ.get("SMOLLM_FINITE_CHECK", "1") == "1"
        self.stage_stats = os.environ.get("SMOLLM_STATS", "1") == "1"
        self.reuse_outputs = os.environ.get("SMOLLM_REUSE_OUTPUTS", "0") == "1"
        # Decode-only variant: only the four dense per-layer GEMM outputs, only
        # while decoding; lm_head logits, KV caches and prefill are untouched.
        # Per-call hot-path switch: cache the static parts of `_run_plan`
        # (plan object, output shape, role, decode-buffer decision) so the
        # decode loop stops recomputing them 132x per token.  Numerically inert.
        # Adopted 2026-11-12 on batch prefill-model-opt1 (60 windows, uint16
        # identical): decode paired median 0.9382/0.9451/0.8940 of the
        # pre-optimisation baseline; set to 0 to get the old per-call path.
        self.run_plan_fast = os.environ.get('SMOLLM_RUN_PLAN_FAST', '1') == '1'
        self._plan_meta: dict[str, tuple] = {}
        self.reuse_outputs_decode = os.environ.get(
            "SMOLLM_REUSE_OUTPUTS_DECODE", "0") == "1"
        self._output_cache: dict[str, np.ndarray] = {}
        # Native host-op switch: same formula, C implementation instead of NumPy.
        # auto: use the native kernel where it is measurably faster (rows >= 4 on
        # this CPU) and keep NumPy for the single-row decode where the ctypes
        # call overhead dominates.
        self.swiglu_mode = os.environ.get("SMOLLM_SWIGLU", "auto")
        if self.swiglu_mode not in ("numpy", "native", "auto"):
            reject(RK_E_INVALID, "SMOLLM_SWIGLU must be numpy, native or auto",
                   stage="smollm", actual=self.swiglu_mode)
        self.native_swiglu = None
        self.native_swiglu_min_rows = 4
        self.swiglu_threads = int(os.environ.get("SMOLLM_SWIGLU_THREADS", "4"))
        self.swiglu_native_calls = 0
        self.swiglu_numpy_calls = 0
        # Native residual-add + RMSNorm chain (attention residual -> post norm).
        # numpy | native | auto: auto fuses only the single-row decode call,
        # where the native kernel wins; the multi-row prefill calls stay NumPy
        # because the vectorised reduction is faster there (measured).
        self.mm_layout_mode = os.environ.get("SMOLLM_MM_LAYOUT", "off")
        if self.mm_layout_mode not in ("off", "auto"):
            reject(RK_E_INVALID, "SMOLLM_MM_LAYOUT must be off or auto",
                   stage="smollm", actual=self.mm_layout_mode)
        self.add_rmsnorm_mode = os.environ.get("SMOLLM_FUSED_ADDRMSNORM", "auto")
        if self.add_rmsnorm_mode not in ("numpy", "native", "auto"):
            reject(RK_E_INVALID,
                   "SMOLLM_FUSED_ADDRMSNORM must be numpy, native or auto",
                   stage="smollm", actual=self.add_rmsnorm_mode)
        self.fused_add_rmsnorm = self.add_rmsnorm_mode != "numpy"
        self.fused_add_rmsnorm_max_rows = 2
        self.native_add_rmsnorm = None
        self.fused_add_rmsnorm_calls = 0
        self._layout_applied: dict[str, int] = {}
        # Per-call trace (formal requests only; empty during warm-up runs).
        self.call_trace: list[dict] | None = (
            [] if os.environ.get("SMOLLM_CALL_TRACE", "0") == "1" else None)
        # Minimal diagnostics: per-call (alloc / run_into / post / C-internal) and
        # per-step wall, with explicit step index.  Two perf_counter pairs per
        # call, one per step; nothing else.
        self.min_trace: list[tuple] | None = (
            [] if os.environ.get("SMOLLM_MIN_TRACE", "0") == "1" else None)
        self._min_step = -1
        self.o_check_planned = None
        # Grouped cumulative timers (decode only).  Plain float accumulation in a
        # flat dict: no per-call dicts, no formatting, no per-call list growth.
        # Library stage profile per role (run_packed_b path), decode only.
        self.mm_profile_on = os.environ.get('SMOLLM_MM_PROFILE', '0') == '1'
        self.mm_profile = None
        self.mm_stage: dict[str, float] | None = (
            {} if self.mm_profile_on else None)
        self.group_trace: dict[str, float] | None = (
            {} if os.environ.get("SMOLLM_GROUP_TRACE", "0") == "1" else None)
        self._in_decode = False
        self.o_ntile = int(os.environ.get('SMOLLM_O_NTILE', '0'))
        # decode-only down-projection tiling candidate (prefill keeps n_tile=0)
        self.down_ntile = int(os.environ.get('SMOLLM_DOWN_NTILE', '0'))
        # Frozen decode GEMM recipe: per-role n_tile plus an explicit core mask.
        # Scope is the decode phase only (prefill plans keep their own settings);
        # mask 0 / empty recipe keeps the previous behaviour exactly.
        self.decode_recipe_mask = int(
            os.environ.get('SMOLLM_DECODE_MASK', '0') or 0)
        self.decode_recipe_ntile: dict[str, int] = {}
        for _part in (os.environ.get('SMOLLM_DECODE_RECIPE', '') or '').split(','):
            _part = _part.strip()
            if ':' in _part:
                _k, _v = _part.split(':', 1)
                self.decode_recipe_ntile[_k.strip()] = int(_v)
        self.decode_recipe_applied: dict[str, dict] = {}
        # Prefill down-projection candidate (default 0 = never applied).
        # Scope: EVERY prefill length of layer.*.down.prefill -- there is no
        # row gate here (the plan is compiled at the capacity bucket, so the
        # real row count is only known at dispatch).  The library decides the
        # executed core count per call; the dispatch audit records what was
        # actually used, and strict mode rejects a silent degradation.
        self.prefill_down_mask = int(
            os.environ.get('SMOLLM_PREFILL_DOWN_MASK', '0') or 0)
        self.prefill_down_ntile = int(
            os.environ.get('SMOLLM_PREFILL_DOWN_NTILE', '0') or 0)
        self.prefill_down_applied: dict[str, dict] = {}
        # --- prefill multi-core recipe (default OFF, opt-in) -------------
        # `SMOLLM_PREFILL_MASK` (1/3/7) + `SMOLLM_PREFILL_RECIPE`
        # (role:n_tile,...) for qkv/o/gate_up/down.  The mask is only accepted
        # together with an explicit n_tile per role: the vendored library
        # collapses `actual` back to 1 when the plan yields too few tasks and
        # still reports set_core_mask_rc = 0, so a mask alone degrades silently.
        self.prefill_recipe_mask, self.prefill_recipe_ntile, \
            self.prefill_legacy_down, self.prefill_legacy_ignored = \
            self._resolve_prefill_recipe(
                int(os.environ.get('SMOLLM_PREFILL_MASK', '0') or 0),
                os.environ.get('SMOLLM_PREFILL_RECIPE', '') or '',
                int(os.environ.get('SMOLLM_PREFILL_DOWN_MASK', '0') or 0),
                int(os.environ.get('SMOLLM_PREFILL_DOWN_NTILE', '0') or 0))

        # --- A: no silent core-mask degradation -------------------------
        # Every *_MASK must come with an explicit task split (n_tile / split_k).
        # Requesting a mask alone is refused: the vendored library collapses
        # actual = mask back to 1 when the plan yields too few tasks and still
        # reports set_core_mask_rc = 0, so a mask-only setting looks enabled
        # while running single-core.
        self.dispatch_audit_enabled, self.dispatch_strict = \
            self._resolve_audit_switch(
                os.environ.get('SMOLLM_DISPATCH_AUDIT', '1'),
                os.environ.get('SMOLLM_DISPATCH_STRICT', '1'))
        self.dispatch_audit: dict[str, dict] = {}
        self._audited_pairs: set[tuple[str, int]] = set()
        self._audit_keys: set[str] = set()
        _legacy_only = bool(self.prefill_legacy_down) and not self.prefill_legacy_ignored
        self._validate_mask_pairing(self.decode_recipe_mask,
                                   self.decode_recipe_ntile,
                                   self.prefill_recipe_mask,
                                   self.prefill_recipe_ntile,
                                   tuple(self.prefill_legacy_down) if _legacy_only
                                   else None)

        # decode QKV layout candidate: 0 = A/C normal, 3 = C-native (A normal).
        self.qkv_layout = int(os.environ.get('SMOLLM_QKV_LAYOUT', '0'))
        # generic single-role layout check (reuses the fail-closed ledger)
        self.check_role = os.environ.get('SMOLLM_CHECK_ROLE', '')
        self.check_layout = int(os.environ.get('SMOLLM_CHECK_LAYOUT', '0'))
        # Recommended default inside the verified support domain; SMOLLM_BRIDGE=0
        # forces the legacy path.  Support is decided at load time (symbol,
        # backend, geometry); unsupported configurations keep using legacy.
        self.bridge_setting = os.environ.get('SMOLLM_BRIDGE', 'auto')
        self.bridge_mode = self.bridge_setting == '1'
        self.bridge_disable_reason = None
        self.w8a8_any = os.environ.get('SMOLLM_W8A8', '0') == '1'
        self.bridge_check = os.environ.get('SMOLLM_BRIDGE_CHECK', '0') == '1'
        self._bridge_fn = None
        self.rope_native = os.environ.get('SMOLLM_ROPE_NATIVE', '0') == '1'
        self.prefill_bridge = os.environ.get('SMOLLM_PREFILL_BRIDGE', '0') == '1'
        self.prefill_norm_native = os.environ.get('SMOLLM_PREFILL_NORM_NATIVE', '0') == '1'
        self.final_norm_trim = os.environ.get('SMOLLM_FINAL_NORM_TRIM', '0') == '1'
        # Decode RMSNorm: `auto` (default) adopts the native kernel **only** on
        # the verified configuration (source_mm backend + width 576 + adapter
        # exposing `smollm_prefill_rmsnorm_f16`); `1` forces it (and fails closed
        # when the symbol is absent), `0` forces the NumPy path.
        self.decode_norm_mode = os.environ.get('SMOLLM_DECODE_NORM_NATIVE',
                                               'auto')
        if self.decode_norm_mode not in ('auto', '0', '1'):
            reject(RK_E_INVALID,
                   'SMOLLM_DECODE_NORM_NATIVE must be auto, 0 or 1',
                   stage='smollm')
        self._decode_norm_probe = None
        self.decode_rmsnorm_calls = 0
        self.fuse_decode_ffn_norm = os.environ.get(
            'SMOLLM_FUSE_FFN_NORM', '0') == '1'
        self.fuse_decode_ffn_norm_calls = 0
        # prefill analogue: fold layer L's FFN residual add into layer L+1's
        # input RMSNorm with a single native call (multi-token only).
        self.fuse_prefill_ffn_norm = os.environ.get(
            'SMOLLM_PREFILL_FUSE_FFN_NORM', '0') == '1'
        self.fuse_prefill_ffn_norm_calls = 0
        self.swiglu_lut_native = os.environ.get(
            'SMOLLM_SWIGLU_LUT_NATIVE', '0') == '1'
        self._swiglu_lut_fn = None
        self.swiglu_lut_native_calls = 0
        self._prefill_norm_fn = None
        self._prefill_rmsnorm_fn = None
        self.prefill_norm_calls = 0
        self.prefill_rmsnorm_calls = 0
        self.prefill_add_rmsnorm_calls = 0
        self.row_parallel = os.environ.get('SMOLLM_ROW_PARALLEL', '0') == '1'
        self.row_parallel_threads = int(os.environ.get('SMOLLM_ROW_PARALLEL_THREADS', '4'))
        self.row_parallel_min_rows = int(os.environ.get('SMOLLM_ROW_PARALLEL_MIN_ROWS', '16'))
        self.row_parallel_block = int(os.environ.get('SMOLLM_ROW_PARALLEL_BLOCK', '8'))
        self._row_executor = None
        self._prefill_fn = None
        self.prefill_bridge_calls = 0
        self.swiglu_lut = os.environ.get('SMOLLM_SWIGLU_LUT', '0') == '1'
        self.attn_timing = os.environ.get('SMOLLM_ATTN_TIMING', '0') == '1'
        self._attn_fields = None
        self._attn_fields_buf = None
        self._attn_fields_cap = 16           # pre-A2 adapters report 16 slots
        if self.attn_timing:
            import ctypes as _ct
            self._attn_fields_buf = (_ct.c_double * self._attn_fields_cap)(
                *[0.0] * self._attn_fields_cap)
            self._attn_fields = self._attn_fields_buf
        self.attn_ledger = {}
        for _k in ('calls', 'reserve_us', 'kv_update_us', 'mask_update_us',
                   'query_pack_us', 'submit_us', 'hardware_us', 'output_sync_us',
                   'finish_us', 'total_us', 'compute_length_sum',
                   'valid_length_sum', 'tasks_sum', 'outer_us',
                   'qk_submit_us', 'score_read_us', 'softmax_us',
                   'score_write_us', 'pv_submit_us',
                   # A2: bridge-internal boundaries (adapter fields 16..19)
                   'bridge_rope_us', 'bridge_step_us', 'bridge_writeback_us',
                   'bridge_total_us'):
            self.attn_ledger[_k] = 0.0
        self._swiglu_lut = None
        self.swiglu_lut_calls = 0
        self._rope_native_fn = None
        self.host_rope_native_calls = 0
        self.prefill_qkv_rope = os.environ.get(
            'SMOLLM_PREFILL_QKV_ROPE', '0') == '1'
        self._prefill_qkv_rope_fn = None
        self._prefill_qkv_rope_ok = None
        self.prefill_qkv_rope_calls = 0
        # prefill attention writeback: typed strided copy straight into the
        # final token-major buffer instead of an FP16 intermediate + re-copy.
        self.attn_strict = os.environ.get('SMOLLM_ATTN_STRICT', '1') != '0'
        self.attn_exec_info: dict | None = None
        self.attn_out_copy = os.environ.get(
            'SMOLLM_PREFILL_ATTN_OUT_COPY', '0') == '1'
        self.attn_out_copy_calls = 0
        self._bridge_rt = None
        self.bridge_kv_at = {int(v) for v in
                             os.environ.get('SMOLLM_BRIDGE_KV_AT',
                                            '32,64,128,224,256').split(',')
                             if v.strip() != ''}
        self.act_timer = os.environ.get('SMOLLM_ACTION_TIMER', '0') == '1'
        self.act_us = 0.0
        self.act_calls = 0
        self.bridge_steps = 0
        self.bridge_expected = 0
        self.bridge_cmp = 0
        self.bridge_mismatch = 0
        self.bridge_errors = []
        self.bridge_failed = False
        self.o_check_modes = [int(v) for v in
                              os.environ.get('SMOLLM_O_NTILE_CHECK', '').split(',')
                              if v.strip() != '']
        self._o_alt = {}
        self.o_check_steps = 0
        self.o_check_mismatch = 0
        self.o_check_maxdiff = 0.0
        self.o_check_expected = 0
        self.o_check_generations = 0
        self.o_check_done = 0
        self.o_check_errors = []
        self.code_sha = None
        self.o_applied = {}
        # decode-only dual-input RoPE (q and k in one host action); default off.
        self.rope_qk_mode = os.environ.get('SMOLLM_ROPE_QK', '0') == '1'
        self.dump_qk_dir = os.environ.get('SMOLLM_DUMP_QK')
        self._qk_dumped = 0
        # lm_head shard batching: one typed batch submit instead of 12 calls.
        self.lm_head_batch_mode = os.environ.get("SMOLLM_LM_HEAD_BATCH", "0")
        if self.lm_head_batch_mode not in ("0", "1"):
            reject(RK_E_INVALID, "SMOLLM_LM_HEAD_BATCH must be 0 or 1",
                   stage="smollm", actual=self.lm_head_batch_mode)
        self.lm_head_batch_verify = (
            os.environ.get("SMOLLM_LM_HEAD_BATCH_VERIFY", "0") == "1")
        self._lm_head_batch = None
        self.batch_logits_calls = 0
        self.batch_verify_steps = 0
        self.batch_verify_max_abs = 0.0
        self.batch_verify_mismatches = 0
        self._cached_embed: np.ndarray | None = None
        self._cached_norm_gamma: dict[str, np.ndarray] = {}
        self.lib = lib
        self.package_dir = Path(package_dir).resolve()
        self.fd = fd
        self.stats = stats or RunStats()
        try:
            import hashlib as _hl
            self.code_sha = _hl.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        except OSError:
            self.code_sha = None
        load_t0 = time.perf_counter()
        self._load_plan_call_us = 0.0
        self._closed = False
        manifest_path = self.package_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            reject(RK_E_SCHEMA, f"cannot read SmolLM2 package manifest: {exc}",
                   stage="smollm")
        if manifest.get("schema_version") != PACKAGE_SCHEMA_VERSION or \
                manifest.get("kind") != PACKAGE_KIND:
            reject(RK_E_SCHEMA, "unsupported SmolLM2 package manifest",
                   stage="smollm")
        self.manifest = manifest
        self.config = SmolLM2Config.from_dict(manifest["config"])
        self.capacity = int(manifest["capacity"])
        self.package_bucket = int(manifest["prefill_bucket"])
        if self.package_bucket != self.capacity:
            reject(RK_E_UNSUPPORTED,
                   "this package expects prefill_bucket == capacity",
                   stage="smollm", actual=[self.package_bucket, self.capacity])
        # Request-length buckets: the dense prefill work follows the selected M
        # instead of always paying the 256-row capacity bucket.  The weights,
        # the numeric policy and `capacity` itself are unchanged.
        self.prefill_buckets: tuple[int, ...] = ()
        if prefill_buckets is not None:
            if gemm_backend != "source_mm":
                reject(RK_E_UNSUPPORTED,
                       "request-length prefill buckets need the source_mm GEMM "
                       "backend (row workspaces share packed B)",
                       stage="smollm")
            values = sorted({int(v) for v in prefill_buckets})
            if not values or any(v < 1 or v > self.capacity for v in values):
                reject(RK_E_INVALID, "prefill buckets must be in 1..capacity",
                       stage="smollm", actual=values)
            self.prefill_buckets = tuple(values)
        self.prefill_bucket = (int(prefill_buckets[-1])
                               if self.prefill_buckets else self.package_bucket)
        self.active_bucket = self.prefill_bucket
        if self.capacity < 1 or self.capacity > 4096:
            reject(RK_E_SHAPE, "capacity must be in 1..4096", stage="smollm")
        if layer_indices is None:
            self.layer_indices = tuple(range(self.config.num_hidden_layers))
        else:
            self.layer_indices = tuple(layer_indices)
            if not self.layer_indices or any(
                    i < 0 or i >= self.config.num_hidden_layers
                    for i in self.layer_indices):
                reject(RK_E_INVALID, "layer_indices are outside the model",
                       stage="smollm")
        weights_path = self.package_dir / manifest["weights"]["path"]
        if _sha256_file(weights_path) != \
                manifest["weights"]["file_sha256"]:
            reject(RK_E_SCHEMA, "SmolLM2 weight package hash mismatch",
                   stage="smollm")
        self.weights = np.load(weights_path, allow_pickle=False)
        # The weights are immutable after the package-hash validation above.
        # The legacy access path indexed a compressed NPZ member and narrowed
        # it on every decode step; the candidate caches the identical FP16
        # arrays for the runner lifetime.  Identity/values are unchanged.
        if self.cache_host_weights:
            self._cached_embed = _f16(np.asarray(self.weights["embed"]))
        self._arrays: dict[str, np.ndarray] = {}
        self._plans: dict[str, Plan] = {}
        self._calls: dict[str, PlanCall] = {}
        self._persistent_action_ids: dict[tuple[str, int, int], int] = {}
        self._attn_b_inputs: dict[str, np.ndarray] = {}
        self._kv_state_ready: dict[tuple[int, int], bool] = {}
        self._load_plans(manifest["plans"])
        self.k_cache = np.zeros(
            (self.config.num_hidden_layers, self.config.num_key_value_heads,
             self.capacity, self.config.head_dim), dtype=np.float16)
        self.v_cache = np.zeros_like(self.k_cache)
        self.valid_len = 0
        self.reset_count = 0
        # Optional diagnostic capture.  The production path leaves this None,
        # so no extra arrays are retained during generation.
        self.capture_layers: set[int] | None = None
        self.captured: dict[str, np.ndarray] = {}
        self.load_us = (time.perf_counter() - load_t0) * 1e6
        self.stats.load_us += float(self.load_us)
        self.stats.load_plan_call_us += float(self._load_plan_call_us)
        for call in self._calls.values():
            self.stats.load_shared_constant_actions += int(
                call.shared_constant_actions)
            self.stats.load_shared_constant_created += int(
                call.shared_constant_created)
            self.stats.load_shared_constant_reused += int(
                call.shared_constant_reused)
            self.stats.load_shared_constant_bytes += int(
                call.shared_constant_bytes)

    # ------------------------------------------------------------------
    # Package and plan validation
    # ------------------------------------------------------------------
    def _uses_external_gemm(self, key: str) -> bool:
        """Route projection/lm_head GEMMs through the selected backend.

        Attention QK/PV plans intentionally remain on the TileLang RKPlan path
        in this revision.  The coverage list is reported by the runner so a
        mixed model can never be described as fully source-backed.
        """
        if self.gemm_backend == "tilelang":
            return False
        parts = key.split(".")
        if len(parts) >= 4 and parts[0] == "layer":
            return parts[2] in ("qkv", "o", "gate_up", "down") and \
                parts[3] in (DECODE, PREFILL)
        if len(parts) >= 3 and parts[0] == "lm_head":
            return parts[1] in (DECODE, PREFILL)
        return False

    def gemm_backend_summary(self) -> dict[str, Any]:
        infos = [call.info for call in self._calls.values()
                 if hasattr(call, "info")]
        if not infos:
            return {"backend": self.gemm_backend, "handles": 0}
        return {
            "backend": self.gemm_backend,
            "handles": len(infos),
            "requested_npu_core_mask": sorted({i["requested_npu_core_mask"] for i in infos}),
            "set_core_mask_rc": sorted({i["set_core_mask_rc"] for i in infos}),
            "actual_npu_core_mask_known": all(i["actual_npu_core_mask_known"] for i in infos),
            "actual_npu_core_mask": sorted({i["actual_npu_core_mask"] for i in infos
                                            if i["actual_npu_core_mask"] is not None}),
            "split_count": sorted({i["split_count"] for i in infos}),
            "part_k": sorted({i["part_k"] for i in infos}),
            "ac_layout": sorted({i["ac_layout"] for i in infos}),
            "task_count_submit_count_note": (
                "adapter task_count/submit_count are placeholders; they are not "
                "reported as bottom-layer submit counts"),
        }

    def execution_inventory(self) -> dict[str, Any]:
        """Report which execution objects the model actually holds."""
        by_kind: dict[str, list[str]] = {}
        for key, call in self._calls.items():
            by_kind.setdefault(type(call).__name__, []).append(key)
        return {
            "attention_backend": self.attention_backend,
            "gemm_backend": self.gemm_backend,
            "rkplan_call_count": len(by_kind.get("PlanCall", [])),
            "rkplan_keys": sorted(by_kind.get("PlanCall", [])),
            "source_gemm_call_count": len(by_kind.get("SourceGemmCall", [])),
            "attention_gemm_count": len(self._attn_gemm),
            "attention_gemm_keys": sorted(self._attn_gemm),
            "attention_gemm_info": {
                key: dict(call.info) for key, call in self._attn_gemm.items()},
            "stable_attention": (self._attn_runtime.inventory()
                                 if self._attn_runtime is not None else None),
            "hot_path_switches": {
                "finite_check": bool(self.finite_check),
                "stage_stats": bool(self.stage_stats),
                "reuse_outputs": bool(self.reuse_outputs),
                "reuse_outputs_decode": bool(self.reuse_outputs_decode),
                "rope_table_cache": rope_table_cache_info(),
                "swiglu": self.swiglu_mode,
                "mm_layout": self.mm_layout_mode,
                "mm_layout_roles": ({"qkv": 3, "o": 2, "gate_up": 2,
                                     "down": 0, "lm_head": 0}
                                    if self.mm_layout_mode == "auto" else {}),
                "mm_layout_applied": dict(sorted(
                    (k, v) for k, v in self._layout_applied.items()
                    if v != 0)) if self.mm_layout_mode == "auto" else {},
                "lm_head_batch": {
                    "mode": self.lm_head_batch_mode,
                    "rows": 1 if self._lm_head_batch is not None else 0,
                    "weight_bytes": int(getattr(self, "lm_head_batch_bytes", 0)),
                    "verify": bool(self.lm_head_batch_verify),
                },
                "rope_qk": bool(self.rope_qk_mode),
                "o_ntile": int(self.o_ntile),
                "down_ntile": int(self.down_ntile),
                "o_ntile_check": list(self.o_check_modes),
                "qkv_layout": int(self.qkv_layout),
                "action_timer": bool(self.act_timer),
                "fp16_released": getattr(self, 'fp16_released', 0),
                "bridge_setting": self.bridge_setting,
                "bridge_disable_reason": self.bridge_disable_reason,
                "bridge": {"mode": bool(self.bridge_mode),
                           "kv_at": sorted(self.bridge_kv_at),
                           "check": bool(self.bridge_check)},
                "check_role": self.check_role,
                "check_layout": int(self.check_layout),
                "code_sha": self.code_sha,
                "o_handles": dict(sorted(self.o_applied.items())),
                "fused_add_rmsnorm": self.add_rmsnorm_mode,
                "fused_add_rmsnorm_calls": int(self.fused_add_rmsnorm_calls),
                "swiglu_threads": int(self.swiglu_threads),
                "swiglu_native_calls": int(self.swiglu_native_calls),
                "swiglu_numpy_calls": int(self.swiglu_numpy_calls),
            },
            "prefill_buckets": list(self.prefill_buckets),
            "prefill_bucket_last": int(self.active_bucket),
            "host_action_ids": sorted({row["name"]
                                       for row in self.stats.host_actions}),
        }

    def _weight_for_plan(self, key: str) -> np.ndarray:
        c = self.config
        parts = key.split(".")
        if key.startswith("layer.") and len(parts) >= 4:
            layer = int(parts[1])
            role = parts[2]
            w = self.weights[f"layer.{layer}.{role}"]
            expected = {
                "qkv": (c.num_attention_heads * c.head_dim +
                        2 * c.num_key_value_heads * c.head_dim, c.hidden_size),
                "o": (c.hidden_size, c.hidden_size),
                "gate_up": (2 * c.intermediate_size, c.hidden_size),
                "down": (c.hidden_size, c.intermediate_size),
            }[role]
            if tuple(w.shape) != expected:
                reject(RK_E_SHAPE, f"weight {key} has wrong shape",
                       stage="smollm", actual=list(w.shape),
                       required=list(expected))
            cache_key = f"w.{layer}.{role}"
            if cache_key not in self._arrays:
                # RKPlan B is [K,N] row-major; HF stores Linear as [N,K].
                self._arrays[cache_key] = _f16(np.asarray(w).T)
            return self._arrays[cache_key]
        if key.startswith("lm_head."):
            shard = int(parts[-1])
            shards = int(self.manifest["lm_head_shards"])
            if shard < 0 or shard >= shards:
                reject(RK_E_SHAPE, "lm_head shard index out of range",
                       stage="smollm")
            if "embedding_transposed" not in self._arrays:
                self._arrays["embedding_transposed"] = _f16(
                    np.asarray(self.weights["embed"]).T)
            base = self._arrays["embedding_transposed"]
            width = (c.vocab_size + shards - 1) // shards
            start, stop = shard * width, min(c.vocab_size, (shard + 1) * width)
            cache_key = f"lm_head_shard.{shard}"
            if cache_key not in self._arrays:
                # Decode and prefill profiles consume the same immutable shard.
                # Keep one Host copy instead of duplicating it per plan name.
                self._arrays[cache_key] = _f16(base[:, start:stop])
            return self._arrays[cache_key]
        reject(RK_E_SCHEMA, f"no constant mapping for plan {key!r}",
               stage="smollm")

    def _load_plans(self, entries: dict[str, Any]) -> None:
        needed: list[str] = []
        for layer in self.layer_indices:
            for role in ("qkv", "o", "gate_up", "down"):
                for profile in (DECODE, PREFILL):
                    needed.append(f"layer.{layer}.{role}.{profile}")
        for profile in (DECODE, PREFILL):
            for shard in range(int(self.manifest["lm_head_shards"])):
                needed.append(f"lm_head.{profile}.{shard:02d}")
        if self.attention_backend == "tilelang":
            needed.extend(("attn.qk.decode", "attn.pv.decode",
                           "attn.qk.prefill", "attn.pv.prefill"))
        unknown_overrides = sorted(set(self.plan_overrides) - set(needed))
        if unknown_overrides:
            reject(RK_E_UNSUPPORTED,
                   "schedule policy names unknown SmolLM2 plan keys",
                   stage="smollm", actual=unknown_overrides)
        for key in needed:
            if key not in entries:
                reject(RK_E_SCHEMA, f"package manifest lacks plan {key!r}",
                       stage="smollm")
            info = entries[key]
            override = self.plan_overrides.get(key)
            if override is not None:
                if not isinstance(override, dict) or "plan" not in override:
                    reject(RK_E_INVALID,
                           f"schedule override for {key!r} must contain a plan",
                           stage="smollm")
                if override.get("replacement_kind") !=                         "single_matmul_schedule_v1":
                    reject(RK_E_UNSUPPORTED,
                           "schedule override must declare the supported "
                           "single-matmul replacement kind", stage="smollm",
                           actual=override.get("replacement_kind"))
                plan = Plan.from_dict(override["plan"])
                expected_hash = override.get("plan_hash")
                if expected_hash is not None and plan.plan_hash != expected_hash:
                    reject(RK_E_SCHEMA,
                           f"schedule override plan hash mismatch for {key!r}",
                           stage="smollm")
                expected_task_count = override.get("task_count")
                if expected_task_count is not None and int(
                        plan.accounting.task_count) != int(expected_task_count):
                    reject(RK_E_SCHEMA,
                           f"schedule override task count mismatch for {key!r}",
                           stage="smollm")
                base_path = self.package_dir / info["path"]
                base = Plan.from_dict(json.loads(base_path.read_text()))
                if base.plan_hash != info["plan_hash"]:
                    reject(RK_E_SCHEMA,
                           f"package plan hash mismatch for override base {key!r}",
                           stage="smollm")
                if override.get("base_plan_hash") != base.plan_hash:
                    reject(RK_E_SCHEMA,
                           f"override base plan hash mismatch for {key!r}",
                           stage="smollm")
                def bind_sig(value):
                    return tuple(sorted(
                        (b.name, b.role, b.dtype, tuple(b.shape))
                        for b in value.bindings))
                def const_sig(value):
                    return tuple(sorted(
                        (c.name, c.dtype, tuple(c.shape), c.pack_key)
                        for c in value.constants))
                if bind_sig(base) != bind_sig(plan) or                         const_sig(base) != const_sig(plan):
                    reject(RK_E_SCHEMA,
                           f"override for {key!r} changes binding/constant "
                           "roles or shapes", stage="smollm")
                if base.profile_hash != plan.profile_hash:
                    reject(RK_E_SCHEMA,
                           f"override for {key!r} changes target profile",
                           stage="smollm")
                if any(a.kind == "npu_task" and a.template_id not in
                       {"co.mm.f16.v1", "co.mm_acc.f16.v1"}
                       for a in plan.actions):
                    reject(RK_E_UNSUPPORTED,
                           f"override for {key!r} is not a single-matmul "
                           "schedule replacement", stage="smollm")
                self.loaded_plan_override_hashes[key] = plan.plan_hash
            else:
                path = self.package_dir / info["path"]
                plan = Plan.from_dict(json.loads(path.read_text()))
                if plan.plan_hash != info["plan_hash"]:
                    reject(RK_E_SCHEMA, f"plan hash mismatch for {key!r}",
                           stage="smollm")
                if plan.accounting.task_count != int(info["task_count"]):
                    reject(RK_E_SCHEMA, f"task count mismatch for {key!r}",
                           stage="smollm")
            if plan.profile_hash != self.manifest["compiler"]["profile_hash"]:
                reject(RK_E_SCHEMA, f"plan profile mismatch for {key!r}",
                       stage="smollm")
            templates = [a.template_id for a in plan.actions
                         if a.kind == "npu_task"]
            if not templates or any(not t.startswith("co.mm") for t in templates):
                reject(RK_E_UNSUPPORTED,
                       f"plan {key!r} does not contain only matrix NPU tasks",
                       stage="smollm", actual=templates)
            constants: dict[str, np.ndarray] = {}
            if plan.constants:
                if [c.name for c in plan.constants] != ["B"]:
                    reject(RK_E_SCHEMA,
                           f"unexpected constant set for plan {key!r}",
                           stage="smollm",
                           actual=[c.name for c in plan.constants])
                constants["B"] = self._weight_for_plan(key)
            self._plans[key] = plan
            try:
                t_call = time.perf_counter()
                if self._uses_external_gemm(key):
                    from .source_gemm import SourceGemmCall
                    if "B" not in constants:
                        reject(RK_E_SCHEMA,
                               f"external GEMM plan {key!r} has no B constant",
                               stage="smollm")
                    _role = key.split('.')[2] if key.startswith('layer.') else ''
                    _ntile = 0
                    if key.endswith('decode'):
                        if _role == 'o':
                            _ntile = self.o_ntile
                        elif _role == 'down':
                            _ntile = self.down_ntile
                    # decode-only frozen recipe (prefill keys never match)
                    _recipe_role = None
                    if key.endswith('.decode') and key.startswith('layer.'):
                        _recipe_role = _role
                    elif key.startswith('lm_head.decode.'):
                        _recipe_role = 'lm_head'
                    _mask = self.npu_core_mask
                    if _recipe_role is not None and self.decode_recipe_mask:
                        _mask = self.decode_recipe_mask
                        _ntile = self.decode_recipe_ntile.get(_recipe_role, _ntile)
                    # prefill down candidate.  The plan is compiled at the
                    # capacity bucket (M=256), so the row gate cannot be applied
                    # here; the library itself shrinks the executed handle's core
                    # mask when the real M yields too few tasks.  Only
                    # M=224 was measured to gain (2x, bit-identical); at M=32/44
                    # the executed handle reports actual=1 and the time is
                    # unchanged, so enabling this keeps those lengths on the old
                    # effective path.  The executed M/mask are recorded below.
                    _pfd_role = None
                    if (self.prefill_recipe_mask and key.startswith('layer.')
                            and key.endswith('.prefill')):
                        _cand = key.split('.')[2]
                        if _cand in self.prefill_recipe_ntile:
                            _pfd_role = _cand
                    _pfd = _pfd_role is not None
                    if _pfd:
                        _mask = self.prefill_recipe_mask
                        _ntile = int(self.prefill_recipe_ntile[_pfd_role])
                        self._audit_keys.add(key)
                    self._calls[key] = SourceGemmCall(
                        self.gemm_backend, plan, constants["B"],
                        core_mask=_mask, n_tile=_ntile,
                        ac_layout=self._layout_for(key))
                    if _pfd:
                        _c = self._calls[key]
                        _i = dict(getattr(_c, 'info', {}) or {})
                        try:
                            _h = _c._handle_for(int(_i.get('M', _c.rows)))
                            import ctypes as _ct
                            _sp = _ct.c_int(); _pk = _ct.c_int()
                            _rq = _ct.c_uint(); _rc = _ct.c_int()
                            _kn = _ct.c_int(); _ac = _ct.c_uint()
                            _ab = _ct.c_uint64(); _cb = _ct.c_uint64()
                            _ly = _ct.c_int()
                            _c.lib.cdll.smollm_gemm_info(
                                _h, _ct.byref(_sp), _ct.byref(_pk),
                                _ct.byref(_rq), _ct.byref(_rc), _ct.byref(_kn),
                                _ct.byref(_ac), _ct.byref(_ab), _ct.byref(_cb),
                                _ct.byref(_ly))
                            _exec = {'requested_npu_core_mask': int(_rq.value),
                                     'actual_npu_core_mask': (int(_ac.value)
                                                              if _kn.value else None),
                                     'set_core_mask_rc': int(_rc.value),
                                     'split_count': int(_sp.value),
                                     'part_k': int(_pk.value)}
                        except Exception:                       # noqa: BLE001
                            _exec = {}
                        self.prefill_down_applied[key] = {
                            'role': 'down',
                            'M': int(_i.get('M', _c.rows)),
                            'N': int(_i.get('N', _c.N)),
                            'K': int(_i.get('K', _c.K)),
                            'n_tile': int(_i.get('n_tile', _ntile)),
                            'base_handle_info': _exec}
                    if _recipe_role is not None and self.decode_recipe_mask:
                        self._audit_keys.add(key)
                        _c = self._calls[key]
                        _i = dict(getattr(_c, 'info', {}) or {})
                        self.decode_recipe_applied[key] = {
                            'role': _recipe_role,
                            'requested_npu_core_mask': _i.get(
                                'requested_npu_core_mask'),
                            'actual_npu_core_mask': _i.get('actual_npu_core_mask'),
                            'n_tile': int(_i.get('n_tile', _ntile)),
                            'split_count': _i.get('split_count'),
                            'part_k': _i.get('part_k'),
                            'M': int(_i.get('M', _c.rows)),
                            'N': int(_i.get('N', _c.N)),
                            'K': int(_i.get('K', _c.K))}
                    if _ntile or key.startswith('layer.0.o.') or (
                            _role == 'down' and key.endswith('decode')) or (
                            _role == 'qkv' and key.endswith('decode')
                            and key.startswith('layer.0.')):
                        _c = self._calls[key]
                        _inf = dict(getattr(_c, 'info', {}) or {})
                        self.o_applied[key] = {
                            'M': int(_inf.get('M', _c.rows)),
                            'N': int(_inf.get('N', _c.N)),
                            'K': int(_inf.get('K', _c.K)),
                            'n_tile': int(_inf.get('n_tile', _c.n_tile)),
                            'split_count': _inf.get('split_count'),
                            'part_k': _inf.get('part_k'),
                            'requested_core_mask': _inf.get('requested_npu_core_mask'),
                            'actual_core_mask': _inf.get('actual_npu_core_mask'),
                        }
                    self.external_gemm_keys.append(key)
                else:
                    self._calls[key] = PlanCall(
                        self.lib, plan, constants, fd=self.fd,
                        entry="attributed", reuse_bindings=True,
                        share_constants=self.share_constants,
                        profile=self.profile)
                    self.tilelang_plan_keys.append(key)
                self._load_plan_call_us += (
                    time.perf_counter() - t_call) * 1e6
            except BaseException as exc:
                self.close(ignore_errors=True)
                raise exc
        # Decode attention needs one persistent native-layout workspace per
        # layer and KV head.  Sharing one PlanCall across layers/heads made it
        # impossible to skip the KV upload safely.  The prefill QK/PV plans stay
        # shared; they run once and use ordinary full uploads.
        try:
            if self.persistent_kv:
                for layer in self.layer_indices:
                    for g in range(self.config.num_key_value_heads):
                        for kind in ("qk", "pv"):
                            template_key = f"attn.{kind}.decode"
                            template_plan = self._plans[template_key]
                            call_key = f"attn.{kind}.decode.{layer}.{g}"
                            call = PlanCall(
                                self.lib, template_plan, {}, fd=self.fd,
                                entry="attributed", reuse_bindings=True,
                                share_constants=False,
                                profile=self.profile)
                            b_binding = next(
                                b for b in template_plan.bindings
                                if b.name == "B")
                            if kind not in self._attn_b_inputs:
                                self._attn_b_inputs[kind] = np.zeros(
                                    tuple(b_binding.shape), dtype=np.float16)
                            uploads = [
                                a for a in template_plan.actions
                                if a.kind == "upload" and
                                int(a.attrs.get("source_binding", -1)) ==
                                b_binding.id]
                            if len(uploads) != 1:
                                call.close()
                                reject(RK_E_SCHEMA,
                                       f"{template_key} must have exactly one "
                                       "B upload action", stage="smollm",
                                       actual=len(uploads))
                            try:
                                call.set_persistent_upload(uploads[0].id)
                            except BaseException:
                                call.close()
                                raise
                            self._calls[call_key] = call
                            self._persistent_action_ids[(kind, layer, g)] = \
                                int(uploads[0].id)
                            self._kv_state_ready[(layer, g)] = False
                # The template decode calls are no longer on the execution path.
                for key in ("attn.qk.decode", "attn.pv.decode"):
                    template_call = self._calls.pop(key, None)
                    if template_call is not None:
                        template_call.close()
        except BaseException as exc:
            self.close(ignore_errors=True)
            raise exc
        if self.mm_profile_on:
            from .source_gemm import MmStageProfile
            self.mm_profile = MmStageProfile()
            self.mm_profile.enable(bool(self.mm_stage is not None))
        self._prepare_row_buckets()
        if self.swiglu_mode != "numpy":
            from .source_gemm import NativeSwiGLU
            self.native_swiglu = NativeSwiGLU(threads=self.swiglu_threads)
        if self.fused_add_rmsnorm:
            from .source_gemm import NativeAddRMSNorm
            self.native_add_rmsnorm = NativeAddRMSNorm()
        if self.lm_head_batch_mode == "1":
            self._create_lm_head_batch()
        if self.o_check_modes or self.check_role:
            from .source_gemm import SourceGemmCall
            modes = list(self.o_check_modes) or [self.check_layout]
            role = self.check_role or 'o'
            for j in range(int(self.config.num_hidden_layers)):
                key = 'layer.%d.%s.decode' % (j, role)
                call = self._calls.get(key)
                if call is None:
                    reject(RK_E_UNSUPPORTED,
                           'check role has no decode plan', stage='smollm',
                           actual=key)
                for mode in modes:
                    self._o_alt[(j, mode)] = SourceGemmCall(
                        self.gemm_backend, call.plan, call.B,
                        core_mask=self.npu_core_mask, n_tile=0, ac_layout=mode)
        if self.attention_backend == "source_mm":
            self._create_attention_gemms()
        elif self.attention_backend == "stable_native":
            self._create_stable_attention()
        if self.bridge_setting == '1' and not self.bridge_mode:
            reject(RK_E_INVALID, 'SMOLLM_BRIDGE must be auto, 0 or 1',
                   stage='smollm', actual=self.bridge_setting)
        if self.bridge_setting == 'auto':
            c0 = self.config
            geometry_ok = ((int(c0.num_attention_heads),
                            int(c0.num_key_value_heads), int(c0.head_dim))
                           == (9, 3, 64))
            backend_ok = self.attention_backend == 'stable_native'
            lib = None
            if self._attn_runtime is not None:
                lib = getattr(self._attn_runtime, 'lib', None) or self.lib
            symbol_ok = lib is not None and getattr(
                lib.cdll, 'smollm_attn_bridge_decode', None) is not None
            if geometry_ok and backend_ok and symbol_ok:
                self.bridge_mode = True
                self.bridge_disable_reason = None
            else:
                self.bridge_mode = False
                self.bridge_disable_reason = {
                    'geometry': bool(geometry_ok), 'backend': bool(backend_ok),
                    'symbol': bool(symbol_ok)}
        if self.w8a8_any:
            released = 0
            for call in self._calls.values():
                rel = getattr(call, 'release_fp16_reference', None)
                if rel is not None:
                    rel()
                    released += 1
            self.fp16_released = released
        if self.bridge_check:
            from .stable_attn import StableAttention
            c0 = self.config
            self._bridge_rt = StableAttention(
                c0.num_attention_heads, c0.num_key_value_heads, c0.head_dim,
                self.capacity, len(self.layer_indices))
        self.plan_keys = tuple(needed) + tuple(
            k for k in self._calls if k.startswith("attn."))

    # ------------------------------------------------------------------
    # Metered Host action and RKPlan boundaries
    # ------------------------------------------------------------------
    def _act(self, action_id: str, inputs: dict[str, np.ndarray],
             attrs: dict[str, Any], *, nbytes: int | None = None
             ) -> dict[str, np.ndarray]:
        action = HOST_ACTIONS.get(action_id)
        if action is None:
            reject(RK_E_UNSUPPORTED, f"unregistered Host action {action_id!r}",
                   stage="smollm")
        if set(inputs) != set(action.input_names):
            reject(RK_E_SCHEMA,
                   f"Host action {action_id!r} input names mismatch",
                   stage="smollm", actual=sorted(inputs),
                   required=sorted(action.input_names))
        t0 = time.perf_counter()
        outputs = action.func(inputs, attrs)
        elapsed = (time.perf_counter() - t0) * 1e6
        if set(outputs) != set(action.output_names):
            reject(RK_E_SCHEMA,
                   f"Host action {action_id!r} output names mismatch",
                   stage="smollm", actual=sorted(outputs),
                   required=sorted(action.output_names))
        if self.stage_stats:
            self.stats.add_host_action(
                action_id, "execution", elapsed,
                tuple(inputs.values()), tuple(outputs.values()), nbytes=nbytes)
        self._profile_add("host_action.us", elapsed)
        self._profile_add("host_action", 0.0)
        return outputs

    def _profile_add(self, name: str, elapsed_us: float,
                     *, count: int = 1) -> None:
        if not self.profile:
            return
        self._profile_us[name] = self._profile_us.get(name, 0.0) + float(
            elapsed_us)
        # Mirror into the phase-tagged group trace so prefill and decode host /
        # attention costs can be separated (SMOLLM_GROUP_TRACE=1 + profile on).
        if self.group_trace is not None:
            key = ('decode.' if self._in_decode else 'prefill.') + name
            self.group_trace[key] = self.group_trace.get(key, 0.0) + float(elapsed_us)
            ck = key + '.calls'
            self.group_trace[ck] = self.group_trace.get(ck, 0.0) + float(count)
        self._profile_count[name] = self._profile_count.get(name, 0) +             int(count)

    def _profile_reset(self) -> None:
        self._profile_us = {}
        self._profile_count = {}

    def _profile_report(self, *, decode_wall_us: float,
                        decode_forwards: int,
                        scope: str = "decode") -> dict[str, Any]:
        """Return a layered decode profile with explicit non-overlap rules.

        ``top_level`` sums to the runner's decode wall minus a residual.
        ``layer_ops`` is a subdivision of ``top_level.layer_total_us``.
        ``plan_node`` is a cross-cut over all PlanCall nodes and is not added
        to the top level.  ``c_runtime`` is a child of ``plan_node.call_us``.
        """
        if not getattr(self, "profile", False):
            return {}
        us = dict(getattr(self, "_profile_us", {}))
        counts = dict(getattr(self, "_profile_count", {}))
        top_names = ("embed", "layer_total", "final_norm", "lm_head_total",
                     "concat")
        top = {name: float(us.get("top." + name, 0.0))
               for name in top_names}
        top_sum = sum(top.values())
        layer_ops = {
            name: float(us.get("layer." + name, 0.0))
            for name in ("norm_input", "qkv_plan", "qkv_split", "rope",
                         "kv_append", "attention_total", "o_plan",
                         "residual_attn", "norm_post", "gate_up_plan",
                         "swiglu", "down_plan", "residual_ffn")
        }
        layer_ops_sum = sum(layer_ops.values())
        attention_ops = {
            name: float(us.get("attn." + name, 0.0))
            for name in ("qk_layout", "qk_plan", "softmax", "pv_plan",
                         "merge")
        }
        attention_ops_sum = sum(attention_ops.values())
        plan_node = {
            name: float(us.get("plan." + name, 0.0))
            for name in ("alloc", "call", "finite", "stats", "residual")
        }
        plan_call = {
            name: float(us.get("plan_call." + name, 0.0))
            for name in ("lock_wait", "input_prepare", "output_prepare",
                         "binding", "c_runtime", "inner_unattributed",
                         "wrapper_unattributed")
        }
        c_runtime = {
            name: float(us.get("c_runtime." + name, 0.0))
            for name in ("validate", "pack", "emit", "command",
                         "submit_alloc", "submit_wait", "output_sync",
                         "download", "guard", "publish", "alloc")
        }
        c_runtime_total = float(us.get("c_runtime.total", 0.0))
        c_runtime_children_sum = sum(c_runtime.values())
        counters = {
            "decode_forwards": int(decode_forwards),
            "plan_nodes": int(counts.get("plan.node", 0)),
            "host_actions": int(counts.get("host_action", 0)),
        }
        return {
            "enabled": True,
            "scope": scope,
            "wall_us": float(decode_wall_us),
            "decode_wall_us": float(decode_wall_us),
            "decode_forwards": int(decode_forwards),
            "top_level": top,
            "top_level_sum_us": top_sum,
            "top_level_residual_us": max(
                0.0, float(decode_wall_us) - top_sum),
            "top_level_residual_fraction": (
                max(0.0, float(decode_wall_us) - top_sum) /
                float(decode_wall_us) if decode_wall_us else 0.0),
            "layer_total_us": top["layer_total"],
            "layer_ops": layer_ops,
            "layer_ops_sum_us": layer_ops_sum,
            "layer_residual_us": max(
                0.0, top["layer_total"] - layer_ops_sum),
            "attention_total_us": float(
                us.get("layer.attention_total", 0.0)),
            "attention_ops": attention_ops,
            "attention_ops_sum_us": attention_ops_sum,
            "attention_residual_us": max(
                0.0, float(us.get("layer.attention_total", 0.0)) -
                attention_ops_sum),
            "plan_node_subdivision": plan_node,
            "plan_node_sum_us": sum(plan_node.values()),
            "plan_node_residual_us": max(
                0.0, plan_node["call"] - sum(plan_call.values())),
            "plan_call_subdivision": plan_call,
            "plan_call_sum_us": sum(plan_call.values()),
            "c_runtime_total_us": c_runtime_total,
            "c_runtime_subdivision": c_runtime,
            "c_runtime_children_sum_us": c_runtime_children_sum,
            "c_runtime_residual_us": max(
                0.0, c_runtime_total - c_runtime_children_sum),
            "counters": counters,
            "host_action_us": float(us.get("host_action.us", 0.0)),
            "measurement_note": (
                "top_level=runner decode wall components; layer_ops is a "
                "subdivision of layer_total; plan_node is a cross-cut over "
                "all plans; c_runtime is a subdivision of plan_node.call; "
                "residuals are measured, not reassigned."),
        }

    def _rope_qk(self, q: np.ndarray, k: np.ndarray,
                 pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One host action for both tensors, sharing the existing FP32 tables."""
        cos, sin = _rope_tables(float(self.config.rope_theta), int(q.shape[-1]), pos)
        out = self._act('smollm.rope_qk.v1',
                        {'x': _f16(q), 'k': _f16(k), 'cos': cos, 'sin': sin}, {})
        return out['y'], out['k']

    def _write_bridge_ledger(self, final: bool) -> None:
        """Persist the bridge ledger even when the check aborts mid-run."""
        path = os.environ.get('SMOLLM_BRIDGE_LEDGER')
        if not path:
            return
        payload = {'complete': bool(final and self.bridge_mismatch == 0
                                    and self.bridge_cmp == self.bridge_expected),
                   'steps': int(self.bridge_steps),
                   'expected': int(self.bridge_expected),
                   'completed': int(self.bridge_cmp),
                   'mismatch': int(self.bridge_mismatch),
                   'errors': list(self.bridge_errors),
                   'mirror': self._bridge_rt is not None}
        try:
            with open(path, 'w') as fh:
                json.dump(payload, fh, indent=1)
        except OSError:
            pass

    def _run_plan_fast(self, key, call, inputs):
        """Numerically inert shortcut for the untimed decode/prefill path.

        Skips work that depends only on (plan, rows): the `output_shape`
        method call, the `key.split()` role parse and the decode-buffer
        decision.  Values, buffers and dtype are exactly the ones the general
        path produces; anything unusual (no static shape, row change, tracing
        switched on mid-run) falls back to the general path.
        """
        t_alloc = time.perf_counter() if self.group_trace is not None else 0.0
        rows = inputs[0].shape[0] if inputs and hasattr(inputs[0], 'shape') else None
        meta = self._plan_meta.get(key)
        if meta is None or meta[1] != rows:
            shape = (call.output_shape(inputs) if hasattr(call, 'output_shape')
                     else tuple(call.outputs[0].shape))
            _parts = key.split('.')
            role = _parts[2] if key.startswith('layer.') else _parts[0]
            reuse = (self.reuse_outputs_decode and self._in_decode
                     and key.startswith('layer.')
                     and role in ('qkv', 'o', 'gate_up', 'down'))
            meta = (shape, rows, role, reuse)
            self._plan_meta[key] = meta
        shape, _rows, _role, _reuse = meta
        if self.reuse_outputs or _reuse:
            buffer = self._output_cache.get(key)
            if buffer is None or buffer.shape != shape:
                buffer = np.empty(shape, dtype=np.float16)
                self._output_cache[key] = buffer
            outputs = [buffer]
        else:
            outputs = [np.empty(shape, dtype=np.float16)]
        # Mutually exclusive boundaries (same split as the general path):
        #   alloc = entry..buffer ready (metadata + buffer fetch/allocation)
        #   outer = run_into
        #   post  = audit + finite check + trace bookkeeping
        t_alloc_end = time.perf_counter() if self.group_trace is not None else 0.0
        report, _elapsed = call.run_into(inputs, outputs)
        t_after = time.perf_counter() if self.group_trace is not None else 0.0
        if self.dispatch_audit is not None and self._should_audit(key, _rows):
            self._audit_dispatch(key, call, _rows)
        if self.finite_check and not all(np.isfinite(o).all() for o in outputs):
            reject(RK_E_NUMERIC_CONTRACT,
                   f"RKPlan {key!r} produced non-finite output",
                   stage="smollm")
        if self.group_trace is not None:
            # Same keys the general path emits, so the ledger is comparable.
            g = self.group_trace
            outer_us = (t_after - t_alloc_end) * 1e6
            inner = float(getattr(report, 'total_us', 0.0) or 0.0)
            post_us = (time.perf_counter() - t_after) * 1e6
            ph = 'decode' if self._in_decode else 'prefill'
            g['gemm.outer'] = g.get('gemm.outer', 0.0) + outer_us
            g['gemm.c'] = g.get('gemm.c', 0.0) + inner
            g['gemm.calls'] = g.get('gemm.calls', 0.0) + 1.0
            alloc_us = (t_alloc_end - t_alloc) * 1e6
            g['gemm.alloc'] = g.get('gemm.alloc', 0.0) + alloc_us
            g['gemm.post'] = g.get('gemm.post', 0.0) + post_us
            for tag, val in (('outer', outer_us), ('c', inner)):
                n = '%s.%s.%s' % (ph, _role, tag)
                g[n] = g.get(n, 0.0) + val
            for name, val in (('gemm.alloc', alloc_us), ('gemm.post', post_us),
                              ('gemm.outer', outer_us)):
                n = ph + '.' + name
                g[n] = g.get(n, 0.0) + val
            g[ph + '.gemm.calls'] = g.get(ph + '.gemm.calls', 0.0) + 1.0
        return outputs

    def _bridge_decode(self, layer: int, qkv: np.ndarray, cos: np.ndarray,
                       sin: np.ndarray, position: int, rt,
                       want_rope: bool = False):
        # Wrapper timing: `prep` / `native` / `post` are mutually exclusive and
        # together cover this function (see the emissions below).  Taking the
        # entry stamp first means the geometry checks and `rt.length()` are in
        # `prep`, not silently dropped.
        _trace = self.group_trace is not None
        _t_entry = time.perf_counter() if _trace else 0.0
        c = self.config
        qh, kvh, dim = (int(c.num_attention_heads), int(c.num_key_value_heads),
                        int(c.head_dim))
        if (qh, kvh, dim) != (rt.query_heads, rt.kv_heads, rt.head_dim):
            reject(RK_E_SHAPE, 'bridge geometry does not match the runtime',
                   stage='smollm', actual=[qh, kvh, dim],
                   required=[rt.query_heads, rt.kv_heads, rt.head_dim])
        before = rt.length(layer)
        if before != position:
            reject(RK_E_INVALID, 'bridge cache length != position',
                   stage='smollm', actual=[before, position])
        if self._bridge_fn is None:
            # the runner's own handle may be None; the attention runtime always
            # holds the loaded adapter library, so bind through it
            lib = getattr(rt, 'lib', None) or self.lib
            if lib is None:
                reject(RK_E_UNSUPPORTED, 'no loaded adapter library for bridge',
                       stage='smollm')
            fn = getattr(lib.cdll, 'smollm_attn_bridge_decode', None)
            if fn is None:
                reject(RK_E_UNSUPPORTED,
                       'adapter lacks smollm_attn_bridge_decode', stage='smollm')
            U16P = ctypes.POINTER(ctypes.c_uint16)
            F32P = ctypes.POINTER(ctypes.c_float)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, U16P,
                           ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           F32P, F32P, U16P, U16P, U16P,
                           ctypes.POINTER(ctypes.c_double),
                           ctypes.POINTER(ctypes.c_double)]
            fn.restype = ctypes.c_int
            self._bridge_fn = fn
            cap_fn = getattr(lib.cdll, 'smollm_attn_fields_capacity', None)
            if cap_fn is not None:
                cap_fn.restype = ctypes.c_int
                cap = int(cap_fn())
                if cap < 16:
                    reject(RK_E_UNSUPPORTED,
                           'adapter reports %d timing fields (need >= 16)' % cap,
                           stage='smollm')
                if self.attn_timing and cap > self._attn_fields_cap:
                    import ctypes as _ct
                    self._attn_fields_cap = cap
                    self._attn_fields_buf = (_ct.c_double * cap)(*[0.0] * cap)
                    self._attn_fields = self._attn_fields_buf
        row = np.ascontiguousarray(qkv, dtype=np.float16).reshape(-1)
        if row.size != (qh + 2 * kvh) * dim:
            reject(RK_E_SHAPE, 'bridge needs a packed q|k|v row',
                   stage='smollm', actual=int(row.size))
        U16P = ctypes.POINTER(ctypes.c_uint16)
        ctx = np.empty(qh * dim, dtype=np.float16)
        q_rope = np.empty(qh * dim, dtype=np.float16) if want_rope else None
        k_rope = np.empty(kvh * dim, dtype=np.float16) if want_rope else None
        inner = ctypes.c_double()
        if _trace:
            _t_native0 = time.perf_counter()
            self._gt("attn.bridge.prep", (_t_native0 - _t_entry) * 1e6)
        rc = self._bridge_fn(
            rt.handle, rt.caches[layer].handle,
            row.ctypes.data_as(U16P), qh, kvh, dim,
            cos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctx.ctypes.data_as(U16P),
            None if q_rope is None else q_rope.ctypes.data_as(U16P),
            None if k_rope is None else k_rope.ctypes.data_as(U16P),
            ctypes.byref(inner),
            None if self._attn_fields_buf is None else self._attn_fields_buf)
        if _trace:
            _t_native1 = time.perf_counter()
            self._gt("attn.bridge.native", (_t_native1 - _t_native0) * 1e6)
        if rc != 0:
            # The native KV cache may already have been appended, so this request
            # must terminate; the legacy path is NOT retried on the same cache.
            self.bridge_failed = True
            reject(RK_E_UNSUPPORTED,
                   'bridge decode failed (request terminated, cache may be '
                   'appended; reset required before reuse): ' + lib.last_error(),
                   stage='smollm')
        if self._attn_fields_buf is not None:
            f = list(self._attn_fields_buf)
            acc = self.attn_ledger
            acc['calls'] += 1
            for name, idx in (('reserve_us', 0), ('kv_update_us', 1),
                              ('mask_update_us', 2), ('query_pack_us', 3),
                              ('submit_us', 4), ('hardware_us', 5),
                              ('output_sync_us', 6), ('finish_us', 7),
                              ('total_us', 8)):
                acc[name] += f[idx]
            acc['compute_length_sum'] += f[9]
            acc['valid_length_sum'] += position + 1
            acc['tasks_sum'] += f[10]
            if len(f) > 19:
                for name, idx in (('bridge_rope_us', 16), ('bridge_step_us', 17),
                                  ('bridge_writeback_us', 18),
                                  ('bridge_total_us', 19)):
                    acc[name] += f[idx]
            for name, idx in (('qk_submit_us', 11), ('score_read_us', 12),
                              ('softmax_us', 13), ('score_write_us', 14),
                              ('pv_submit_us', 15)):
                acc[name] += f[idx]
        after = rt.length(layer)
        if after != position + 1:
            reject(RK_E_INVALID, 'bridge must append exactly one KV entry',
                   stage='smollm', actual=[before, after],
                   required=position + 1)
        if _trace:
            # Stop the clock before emitting: everything after this point is
            # timer/bookkeeping overhead, i.e. the wrapper's uncovered margin.
            _t_post = time.perf_counter() - _t_native1
            self._gt("attn.bridge.post", _t_post * 1e6)
        return ctx.reshape(1, -1), q_rope, k_rope

    def _alt_check(self, role: str, layer: int, out: np.ndarray) -> None:
        """Fail-closed bit comparison of one role's output against an alt handle."""
        if not (self.o_check_modes or self.check_role):
            return
        if role != (self.check_role or 'o'):
            return
        modes = list(self.o_check_modes) or [self.check_layout]
        for mode in modes:
            alt = self._o_alt.get((layer, mode))
            if alt is None:
                self.o_check_errors.append(
                    'missing alt handle layer=%d mode=%d' % (layer, mode))
                reject(RK_E_UNSUPPORTED,
                       'alt handle missing for this layer/mode',
                       stage='smollm', actual=[layer, mode])
            buf = np.empty_like(out)
            alt.run_into([self._last_alt_input], [buf])
            self.o_check_expected += 1
            if not np.array_equal(out.view(np.uint16), buf.view(np.uint16)):
                d = float(np.abs(out.astype(np.float32) -
                                buf.astype(np.float32)).max())
                self.o_check_mismatch += 1
                self.o_check_maxdiff = max(self.o_check_maxdiff, d)
                reject(RK_E_NUMERIC_CONTRACT,
                       'alt layout check found a bit difference',
                       stage='smollm',
                       actual=[layer, self._min_step, mode, d])
            self.o_check_done += 1

    def _gt(self, name: str, us: float) -> None:
        g = self.group_trace
        if g is not None:
            # Phase-tagged so prefill and decode costs never mix in one bucket.
            key = ('decode.' if self._in_decode else 'prefill.') + name
            g[key] = g.get(key, 0.0) + us

    @staticmethod
    def _resolve_audit_switch(audit_env, strict_env):
        """Resolve the executed-handle readback switch.

        Strict mode *requires* the readback, so `audit=0 + strict=1` is a
        configuration error rather than a silent bypass.  A diagnostic arm must
        opt into non-strict mode explicitly.
        """
        enabled = str(audit_env) != '0'
        strict = str(strict_env) != '0'
        if not enabled and strict:
            reject(RK_E_INVALID,
                   'SMOLLM_DISPATCH_AUDIT=0 cannot be combined with strict mode: '
                   'strict requires the executed-handle readback (set '
                   'SMOLLM_DISPATCH_STRICT=0 for a diagnostic arm)',
                   stage='smollm')
        return enabled, strict

    _PREFILL_ROLES = ('qkv', 'o', 'gate_up', 'down')

    @classmethod
    def _resolve_prefill_recipe(cls, new_mask: int, new_recipe: str,
                                legacy_mask: int, legacy_ntile: int):
        """Resolve env config into (mask, recipe, legacy_down, legacy_ignored).

        Two flavours are supported and they are **not** mixed:

        * new four-role recipe: ``SMOLLM_PREFILL_MASK`` +
          ``SMOLLM_PREFILL_RECIPE=role:n_tile,...`` -- every prefill projection
          must be listed (validated separately);
        * legacy down-only: ``SMOLLM_PREFILL_DOWN_MASK`` +
          ``SMOLLM_PREFILL_DOWN_NTILE`` -- covers only ``down``.

        If both are set the new recipe wins and the legacy knob is reported as
        ignored instead of silently merging the two configurations.
        """
        recipe: dict[str, int] = {}
        for part in (new_recipe or '').split(','):
            if ':' in part:
                k, v = part.split(':', 1)
                recipe[k.strip()] = int(v)
        legacy: dict[str, int] = {}
        if legacy_mask and legacy_ntile > 0:
            legacy = {'down': int(legacy_ntile)}

        # The explicit request decides the path; a missing companion value is a
        # configuration error, never a reason to silently turn the feature off
        # or to fall back to the other flavour.
        if new_mask:
            if not recipe:
                reject(RK_E_INVALID,
                       'SMOLLM_PREFILL_MASK is set but SMOLLM_PREFILL_RECIPE is '
                       'missing (silent fallback is refused)', stage='smollm')
            return int(new_mask), recipe, legacy, bool(legacy)
        if legacy_mask:
            if legacy_ntile <= 0:
                reject(RK_E_INVALID,
                       'SMOLLM_PREFILL_DOWN_MASK is set but '
                       'SMOLLM_PREFILL_DOWN_NTILE is missing or not positive '
                       '(silent fallback is refused)', stage='smollm')
            return int(legacy_mask), dict(legacy), legacy, False
        return 0, recipe, legacy, False

    _DECODE_ROLES = ('qkv', 'gate_up', 'down', 'o', 'lm_head')

    @classmethod
    def _validate_mask_pairing(cls, decode_mask: int, decode_ntile: dict,
                               pfd_mask: int, pfd_ntile: dict,
                               pfd_roles: tuple | None = None) -> None:
        """A core mask is only accepted together with an explicit task split.

        The vendored library collapses `actual = mask` back to 1 (or 3) when the
        plan yields too few tasks while still returning set_core_mask_rc = 0, so
        a mask-only setting is refused here instead of degrading silently.
        Every role that the mask will cover must carry a positive n_tile, and
        unknown role names are rejected (a typo must not silently skip a role).
        """
        if decode_mask:
            if not decode_ntile:
                reject(RK_E_INVALID,
                       'SMOLLM_DECODE_MASK requires SMOLLM_DECODE_RECIPE with a '
                       'per-role n_tile (mask alone degrades silently)',
                       stage='smollm')
            unknown = sorted(set(decode_ntile) - set(cls._DECODE_ROLES))
            if unknown:
                reject(RK_E_INVALID,
                       'SMOLLM_DECODE_RECIPE has unknown role names',
                       stage='smollm', actual=unknown)
            missing = [r for r in cls._DECODE_ROLES if r not in decode_ntile]
            if missing:
                reject(RK_E_INVALID,
                       'SMOLLM_DECODE_MASK covers every decode role, so the '
                       'recipe must list all of them', stage='smollm',
                       actual=missing)
            nonpos = [r for r, v in decode_ntile.items() if int(v) <= 0]
            if nonpos:
                reject(RK_E_INVALID,
                       'SMOLLM_DECODE_RECIPE n_tile must be > 0 for every role',
                       stage='smollm', actual=nonpos)
        if pfd_mask:
            # `pfd_roles` lets the legacy down-only flavour be validated on its
            # own single role instead of the full four-role recipe.
            roles = tuple(pfd_roles) if pfd_roles else cls._PREFILL_ROLES
            if not isinstance(pfd_ntile, dict):
                reject(RK_E_INVALID,
                       'prefill recipe must be a per-role mapping of n_tile',
                       stage='smollm')
            if not pfd_ntile:
                reject(RK_E_INVALID,
                       'SMOLLM_PREFILL_MASK requires SMOLLM_PREFILL_RECIPE with a '
                       'per-role n_tile (mask alone degrades silently)',
                       stage='smollm')
            unknown = sorted(set(pfd_ntile) - set(roles))
            if unknown:
                reject(RK_E_INVALID, 'SMOLLM_PREFILL_RECIPE has unknown role names',
                       stage='smollm', actual=unknown)
            missing = [r for r in roles if r not in pfd_ntile]
            if missing:
                reject(RK_E_INVALID,
                       'SMOLLM_PREFILL_MASK covers every prefill projection, so the '
                       'recipe must list all of them', stage='smollm',
                       actual=missing)
            bad = [r for r, v in pfd_ntile.items()
                   if int(v) < 32 or int(v) % 32 != 0]
            if bad:
                reject(RK_E_INVALID,
                       'prefill n_tile must be a positive multiple of 32',
                       stage='smollm', actual=bad)

    def _should_audit(self, key: str, rows: int | None = None) -> bool:
        """True only when the readback is enabled, wired and still needed.

        The executed-handle config is fixed per (plan key, row count): handles
        are created at load time and `_handle_for(rows)` only picks/creates the
        M-specific child.  Re-querying it on **every** dispatch costs ~10-15% of
        decode time (measured: batch decode-overhead-b1), so each (key, rows)
        pair is verified **once** and the result is reused.
        """
        if not (getattr(self, 'dispatch_audit_enabled', True)
                and getattr(self, 'dispatch_audit', None) is not None
                and key in self._needs_audit):
            return False
        if rows is None:
            return True
        done = getattr(self, '_audited_pairs', None)
        return done is None or (key, int(rows)) not in done

    @property
    def _needs_audit(self) -> frozenset:
        """Frozen view of `_audit_keys`, cached.

        `_audit_keys` is filled while the plans are created and never mutated
        afterwards, but the previous form rebuilt a `set` from it on **every**
        dispatch (132 calls per decode token).  The cache is invalidated when
        the key count changes, so late wiring still takes effect.
        """
        keys = getattr(self, '_audit_keys', ())
        if not getattr(self, 'run_plan_fast', False):
            return {k for k in list(keys)}        # unswitched: original path
        cached = getattr(self, '_needs_audit_cache', None)
        if cached is not None and cached[0] == len(keys):
            return cached[1]
        frozen = frozenset(keys)
        self._needs_audit_cache = (len(keys), frozen)
        return frozen

    def _audit_dispatch(self, key: str, call, rows: int) -> None:
        """Read back the handle that actually executed `rows` (not the base one).

        Runs after the GEMM returns, so it never touches the timed region.
        `actual != requested` is recorded and, in strict mode (default),
        rejected: a silent fallback to fewer cores must not pass as success.
        """
        import ctypes as _ct
        try:
            handle = call._handle_for(int(rows))
            _sp = _ct.c_int(); _pk = _ct.c_int(); _rq = _ct.c_uint()
            _rc = _ct.c_int(); _kn = _ct.c_int(); _ac = _ct.c_uint()
            _ab = _ct.c_uint64(); _cb = _ct.c_uint64(); _ly = _ct.c_int()
            rc = call.lib.cdll.smollm_gemm_info(
                handle, _ct.byref(_sp), _ct.byref(_pk), _ct.byref(_rq),
                _ct.byref(_rc), _ct.byref(_kn), _ct.byref(_ac),
                _ct.byref(_ab), _ct.byref(_cb), _ct.byref(_ly))
            if rc != 0:
                raise RuntimeError('smollm_gemm_info rc=%d' % rc)
            rec = {'M': int(rows),
                   'requested_npu_core_mask': int(_rq.value),
                   'actual_npu_core_mask': int(_ac.value) if _kn.value else None,
                   'set_core_mask_rc': int(_rc.value),
                   'split_count': int(_sp.value),
                   'part_k': int(_pk.value),
                   'ac_layout': int(_ly.value)}
        except Exception as exc:                             # noqa: BLE001
            rec = {'M': int(rows), 'error': '%s: %s' % (type(exc).__name__, exc)}
        self.dispatch_audit.setdefault(key, {})
        self.dispatch_audit[key][int(rows)] = rec
        # Only a fully verified readback may be reused later; a failed check
        # must be re-attempted (and therefore re-fail) on the next dispatch.
        verified = ('error' not in rec
                    and rec.get('actual_npu_core_mask') is not None
                    and rec.get('set_core_mask_rc') in (0, None)
                    and rec.get('actual_npu_core_mask')
                    == rec.get('requested_npu_core_mask'))
        pairs = getattr(self, '_audited_pairs', None)
        if verified and pairs is not None:
            pairs.add((key, int(rows)))
        if not self.dispatch_strict:
            return
        # Strict mode: a failed or inconclusive readback is treated as a
        # degradation, never as a silent success.
        if 'error' in rec:
            reject(RK_E_UNSUPPORTED,
                   'core-mask audit failed on the executed handle: %s'
                   % rec['error'], stage='smollm', actual=[key, rec['M']])
        actual = rec.get('actual_npu_core_mask')
        if actual is None:
            reject(RK_E_UNSUPPORTED,
                   'core-mask audit could not determine the executed mask '
                   '(actual_known=false)', stage='smollm',
                   actual=[key, rec['M']])
        if rec.get('set_core_mask_rc') not in (0, None):
            reject(RK_E_UNSUPPORTED,
                   'core-mask set on the handle failed (set_core_mask_rc=%s)'
                   % rec.get('set_core_mask_rc'), stage='smollm',
                   actual=[key, rec['M']])
        if actual != rec.get('requested_npu_core_mask'):
            reject(RK_E_UNSUPPORTED,
                   'core-mask silently degraded: requested %s but the executed '
                   'handle runs mask %s (add n_tile/split_k tasks)'
                   % (rec.get('requested_npu_core_mask'), actual),
                   stage='smollm', actual=[key, rec['M']])

    def _run_plan(self, key: str, inputs: list[np.ndarray],
                  *, phase: str = "execution") -> list[np.ndarray]:
        call = self._calls.get(key)
        if call is None:
            reject(RK_E_SCHEMA, f"runner has no compiled plan {key!r}",
                   stage="smollm")
        _timed = (self.profile or self.min_trace is not None
                  or self.group_trace is not None)
        # `group_trace` alone no longer disables the fast path: it is the
        # cheapest instrumentation and must be measurable *on* the production
        # scheduling path (otherwise trace-vs-plain mixes two changes).
        if self.run_plan_fast and not self.profile and self.min_trace is None \
                and self.call_trace is None and self.mm_stage is None \
                and not self.stage_stats:
            out = self._run_plan_fast(key, call, inputs)
            if out is not None:
                return out
        t_node = time.perf_counter() if _timed else 0.0
        t_alloc = t_node
        shape = (call.output_shape(inputs) if hasattr(call, "output_shape")
                 else tuple(call.outputs[0].shape))
        _decode_reuse = (self.reuse_outputs_decode and self._in_decode
                         and key.startswith('layer.')
                         and key.rsplit('.', 2)[-2] in
                         ('qkv', 'o', 'gate_up', 'down'))
        if self.reuse_outputs or _decode_reuse:
            buffer = self._output_cache.get(key)
            if buffer is None or buffer.shape != shape:
                buffer = np.empty(shape, dtype=np.float16)
                self._output_cache[key] = buffer
            outputs = [buffer]
        else:
            outputs = [np.empty(shape, dtype=np.float16)]
        t_call = time.perf_counter() if _timed else 0.0
        report, elapsed = call.run_into(inputs, outputs)
        t_after = time.perf_counter() if _timed else 0.0
        _rows_audit = int(np.asarray(inputs[0]).shape[0])
        if self._should_audit(key, _rows_audit):
            self._audit_dispatch(key, call, _rows_audit)
        if self.mm_stage is not None and self._in_decode:
            d = self.mm_profile.delta()
            _p = key.split('.')
            _role = _p[2] if key.startswith('layer.') else _p[0]
            _g = self.mm_stage
            for _k in ('pack_a_us', 'pack_b_us', 'sync_in_us', 'bind_us',
                       'submit_us', 'sync_out_us', 'unpack_us', 'total_us'):
                _n = _role + '.' + _k
                _g[_n] = _g.get(_n, 0.0) + d[_k]
            _g[_role + '.calls'] = _g.get(_role + '.calls', 0.0) + 1.0
            _g[_role + '.attempted'] = d['attempted']
            _g[_role + '.ok'] = d['ok']
            _g[_role + '.failed'] = d['failed']
        if self.group_trace is not None:   # phase tag distinguishes prefill/decode
            g = self.group_trace
            g["gemm.outer"] = g.get("gemm.outer", 0.0) + (t_after - t_call) * 1e6
            g["gemm.c"] = g.get("gemm.c", 0.0) + float(
                getattr(report, "total_us", 0.0) or 0.0)
            g["gemm.calls"] = g.get("gemm.calls", 0.0) + 1.0
            _rp = key.split('.')
            _rrole = _rp[2] if key.startswith('layer.') else _rp[0]
            _phase = 'decode' if self._in_decode else 'prefill'
            for _tag, _val in (('outer', (t_after - t_call) * 1e6),
                               ('c', float(getattr(report, 'total_us', 0.0) or 0.0))):
                _n = '%s.%s.%s' % (_phase, _rrole, _tag)
                g[_n] = g.get(_n, 0.0) + _val
            g["gemm.alloc"] = g.get("gemm.alloc", 0.0) + (t_call - t_node) * 1e6
            g["gemm.post"] = g.get("gemm.post", 0.0) + (
                time.perf_counter() - t_after) * 1e6
            # Phase-scoped copies: the unprefixed keys above accumulate over the
            # whole request (group_trace is cleared at prefill start), so they
            # cannot be attributed to decode alone.
            _ph = 'decode' if self._in_decode else 'prefill'
            for _name, _val in (('gemm.alloc', (t_call - t_node) * 1e6),
                                ('gemm.post', (time.perf_counter() - t_after) * 1e6),
                                ('gemm.outer', (t_after - t_call) * 1e6)):
                _k = _ph + '.' + _name
                g[_k] = g.get(_k, 0.0) + _val
            _kc = _ph + '.gemm.calls'
            g[_kc] = g.get(_kc, 0.0) + 1.0
        if self.min_trace is not None:
            _p = key.split('.')
            _role = _p[2] if key.startswith('layer.') else _p[0]
            self.min_trace.append(
                ("gemm", self._min_step,
                 'decode' if self._min_step >= 0 else 'prefill', _role,
                 round((t_call - t_alloc) * 1e6, 3),      # alloc / buffer fetch
                 round((t_after - t_call) * 1e6, 3),      # run_into outer (contains C)
                 round(float(getattr(report, "total_us", 0.0) or 0.0), 3),  # C-internal
                 round((time.perf_counter() - t_after) * 1e6, 3)))  # post (stats/checks)
        if self.call_trace is not None:
            self.call_trace.append({
                "key": key,
                "outer_us": float(elapsed),          # adapter call + ctypes + numpy
                "inner_us": float(getattr(report, "total_us", 0.0) or 0.0),
                "submit_count": int(getattr(report, "submit_count", 0) or 0),
                "task_count": int(getattr(report, "task_count", 0) or 0),
            })
        t_finite = time.perf_counter() if self.profile else 0.0
        workspace_us = float(getattr(report, "total_us", 0.0)) or None
        if self.stage_stats:
            self.stats.add_report(key, report, elapsed, phase=phase,
                                  workspace_us=workspace_us)
        t_stats = time.perf_counter() if self.profile else 0.0
        if self.finite_check and not all(np.isfinite(o).all() for o in outputs):
            reject(RK_E_NUMERIC_CONTRACT,
                   f"RKPlan {key!r} produced non-finite output",
                   stage="smollm")
        if self.profile:
            done = time.perf_counter()
            known = ((t_call - t_alloc) + (t_finite - t_call) +
                     (t_stats - t_finite) + (done - t_stats))
            self._profile_add("plan.node", (done - t_node) * 1e6)
            self._profile_add("plan.alloc", (t_call - t_alloc) * 1e6)
            self._profile_add("plan.call", (t_finite - t_call) * 1e6)
            # t_finite -> t_stats is stats.add_report(); t_stats -> done is
            # np.isfinite() output validation.  Keep the labels aligned with
            # the intervals they actually measure.
            self._profile_add("plan.stats", (t_stats - t_finite) * 1e6)
            self._profile_add("plan.finite", (done - t_stats) * 1e6)
            self._profile_add(
                "plan.residual",
                max(0.0, (done - t_node) * 1e6 - known * 1e6))
            if call.last_profile:
                for sub, value in call.last_profile.items():
                    self._profile_add(
                        "plan_call." + sub.removesuffix("_us"), value)
                if hasattr(report, "total_us"):
                    self._profile_add(
                        "c_runtime.total", float(report.total_us))
                for field in ("validate_us", "pack_us", "emit_us",
                              "command_us", "submit_alloc_us",
                              "submit_wait_us", "output_sync_us",
                              "download_us", "guard_us", "publish_us",
                              "alloc_us"):
                    if hasattr(report, field):
                        self._profile_add(
                            "c_runtime." + field.removesuffix("_us"),
                            float(getattr(report, field)))
        return outputs

    def _decode_norm_native_ready(self) -> bool:
        """Whether the *effective* decode RMSNorm is the native kernel.

        `auto` is deliberately narrow: only the backend/geometry/adapter that
        was actually validated gets the native kernel, so other supported
        backends (e.g. the TileLang plan path, whose library has no
        `smollm_prefill_rmsnorm_f16` symbol) keep the NumPy path instead of
        failing during decode.
        """
        if self.decode_norm_mode == '0':
            return False
        if self.decode_norm_mode == '1':
            return True
        if self._decode_norm_probe is None:
            ok = False
            if str(getattr(self, 'gemm_backend', '')) == 'source_mm':
                rt = getattr(self, '_attn_runtime', None)
                lib = getattr(rt, 'lib', None) or getattr(self, 'lib', None)
                cdll = getattr(lib, 'cdll', None)
                ok = cdll is not None and getattr(
                    cdll, 'smollm_prefill_rmsnorm_f16', None) is not None
            self._decode_norm_probe = ok
        return bool(self._decode_norm_probe)

    def _decode_rmsnorm_native(self, x: np.ndarray, gamma_key: str) -> np.ndarray:
        """Decode input RMSNorm: single row, width 576, shared validated kernel."""
        out = self._prefill_rmsnorm_native(x, gamma_key)
        self.decode_rmsnorm_calls += 1
        return out

    def _prefill_rmsnorm_native(self, x: np.ndarray, gamma_key: str) -> np.ndarray:
        """Prefill-only RMSNorm (no residual) for width 576, one native call."""
        import ctypes as _ct
        rt = self._attn_runtime
        lib = getattr(rt, 'lib', None) or self.lib
        if lib is None:
            reject(RK_E_UNSUPPORTED, 'no adapter library for prefill norm',
                   stage='smollm')
        if self._prefill_rmsnorm_fn is None:
            fn = getattr(lib.cdll, 'smollm_prefill_rmsnorm_f16', None)
            if fn is None:
                reject(RK_E_UNSUPPORTED, 'adapter lacks prefill rmsnorm',
                       stage='smollm')
            U16P = _ct.POINTER(_ct.c_uint16)
            fn.argtypes = [U16P, U16P, _ct.c_int, _ct.c_int, _ct.c_float, U16P]
            fn.restype = _ct.c_int
            self._prefill_rmsnorm_fn = fn
        xx = np.ascontiguousarray(x, dtype=np.float16)
        rows, n = int(xx.shape[0]), int(xx.shape[1])
        if n != 576:
            reject(RK_E_SHAPE, 'prefill native rmsnorm only covers width 576',
                   stage='smollm', actual=n)
        gamma = self._cached_norm_gamma.get(gamma_key)
        if gamma is None:
            gamma = _f16(np.asarray(self.weights[gamma_key]))
            self._cached_norm_gamma[gamma_key] = gamma
        out = np.empty_like(xx)
        U16P = _ct.POINTER(_ct.c_uint16)
        eps = float(self.config.rms_norm_eps)

        def _one(src, dst, nrows):
            rc = self._prefill_rmsnorm_fn(
                src.ctypes.data_as(U16P), gamma.ctypes.data_as(U16P), nrows, n,
                eps, dst.ctypes.data_as(U16P))
            if rc != 0:
                reject(RK_E_UNSUPPORTED, 'prefill rmsnorm failed', stage='smollm')

        chunks = self._row_chunks(rows)
        if chunks is None:
            _one(xx, out, rows)
        else:
            # Each row's reduction is inside the row, so per-block calls produce
            # the same bytes as one call over all rows.
            self._run_chunks(
                lambda s, e: _one(xx[s:e], out[s:e], e - s), chunks)
        self.prefill_rmsnorm_calls += 1
        return out

    def _prefill_add_rmsnorm_native(self, a: np.ndarray, b: np.ndarray,
                                    gamma_key: str):
        """Prefill-only residual-add + RMSNorm (width 576) in one native call."""
        import ctypes as _ct
        rt = self._attn_runtime
        lib = getattr(rt, 'lib', None) or self.lib
        if lib is None:
            reject(RK_E_UNSUPPORTED, 'no adapter library for prefill norm',
                   stage='smollm')
        if self._prefill_norm_fn is None:
            fn = getattr(lib.cdll, 'smollm_prefill_add_rmsnorm_f16', None)
            if fn is None:
                reject(RK_E_UNSUPPORTED, 'adapter lacks prefill add_rmsnorm',
                       stage='smollm')
            U16P = _ct.POINTER(_ct.c_uint16)
            fn.argtypes = [U16P, U16P, U16P, _ct.c_int, _ct.c_int, _ct.c_float,
                           U16P, U16P]
            fn.restype = _ct.c_int
            self._prefill_norm_fn = fn
        aa = np.ascontiguousarray(a, dtype=np.float16)
        bb = np.ascontiguousarray(b, dtype=np.float16)
        rows, n = int(aa.shape[0]), int(aa.shape[1])
        if n != 576:
            reject(RK_E_SHAPE, 'prefill native norm only covers width 576',
                   stage='smollm', actual=n)
        gamma = self._cached_norm_gamma.get(gamma_key)
        if gamma is None:
            gamma = _f16(np.asarray(self.weights[gamma_key]))
            self._cached_norm_gamma[gamma_key] = gamma
        resid = np.empty_like(aa)
        norm = np.empty_like(aa)
        U16P = _ct.POINTER(_ct.c_uint16)
        eps = float(self.config.rms_norm_eps)

        def _one(xa, xb, dres, dnorm, nrows):
            rc = self._prefill_norm_fn(
                xa.ctypes.data_as(U16P), xb.ctypes.data_as(U16P),
                gamma.ctypes.data_as(U16P), nrows, n, eps,
                dres.ctypes.data_as(U16P), dnorm.ctypes.data_as(U16P))
            if rc != 0:
                reject(RK_E_UNSUPPORTED, 'prefill add_rmsnorm failed',
                       stage='smollm')

        chunks = self._row_chunks(rows)
        if chunks is None:
            _one(aa, bb, resid, norm, rows)
        else:
            self._run_chunks(
                lambda s, e: _one(aa[s:e], bb[s:e], resid[s:e], norm[s:e], e - s),
                chunks)
        self.prefill_add_rmsnorm_calls += 1
        return resid, norm

    def _add_then_norm(self, a: np.ndarray, b: np.ndarray,
                       gamma_key: str) -> tuple[np.ndarray, np.ndarray]:
        """Residual add followed by RMSNorm, returning both outputs.

        The FFN residual still needs the (narrowed) sum, so the fused path
        returns it as well.  Rounding points are exactly those of
        ``tensor.add`` + ``rmsnorm.last_axis``: FP32 add -> FP16 sum -> FP32
        RMSNorm of that narrowed sum -> FP16 output.
        """
        use_native = self.native_add_rmsnorm is not None and (
            self.add_rmsnorm_mode == "native" or
            int(np.shape(a)[0]) <= self.fused_add_rmsnorm_max_rows)
        if use_native:
            if self.cache_host_weights:
                gamma = self._cached_norm_gamma.get(gamma_key)
                if gamma is None:
                    gamma = _f16(np.asarray(self.weights[gamma_key]))
                    self._cached_norm_gamma[gamma_key] = gamma
            else:
                gamma = _f16(self.weights[gamma_key])
            t0 = time.perf_counter()
            h, y = self.native_add_rmsnorm.run(
                _f16(a), _f16(b), gamma, float(self.config.rms_norm_eps))
            elapsed = (time.perf_counter() - t0) * 1e6
            self.fused_add_rmsnorm_calls += 1
            if self.stage_stats:
                self.stats.add_host_action(
                    "tensor.add_rmsnorm.last_axis.native.v1", "execution",
                    elapsed, (np.asarray(a), np.asarray(b)), (h, y), nbytes=None)
            self._profile_add("host_action.us", elapsed)
            self._profile_add("host_action", 0.0)
            return h, y
        h = self._row_parallel(self._add_rows, a, b) if self.row_parallel else self._add(a, b)
        return h, self._row_parallel(
            lambda t: self._norm(t, gamma_key), h)

    def _row_chunks(self, rows: int):
        """Row blocks for parallel work, or ``None`` when not worth splitting.

        RMSNorm / residual-add reduce along the *last* axis, so every row is
        independent: chunking rows cannot change any row's rounding.  NumPy and
        the native kernels release the GIL, so threads give real parallelism
        while the arithmetic (and therefore the bits) stays identical.
        """
        if not self.row_parallel or rows < self.row_parallel_min_rows:
            return None
        block = max(1, int(self.row_parallel_block))
        parts = min(int(self.row_parallel_threads), max(1, int(rows) // block))
        if parts <= 1:
            return None
        bounds = [(i * rows) // parts for i in range(parts + 1)]
        return list(zip(bounds[:-1], bounds[1:]))

    def _row_parallel(self, fn, *arrays):
        """Apply ``fn`` to row blocks of every array in parallel."""
        if not arrays:
            raise TypeError('_row_parallel needs at least one array')
        x = arrays[0]
        chunks = self._row_chunks(int(x.shape[0])) if x.ndim == 2 else None
        if chunks is None:
            return fn(*arrays)
        outs = [None] * len(chunks)
        pool = self._row_pool()          # long-lived: never used as a context
        futs = [pool.submit(fn, *(a[s:e] for a in arrays))
                for s, e in chunks]
        for i, f in enumerate(futs):
            outs[i] = f.result()
        return np.concatenate(outs, axis=0)

    def _run_chunks(self, fn, chunks):
        """Run ``fn(start, stop)`` for every block; results are unused.

        Used by the in-place native kernels, which write into a pre-allocated
        destination and therefore have nothing to concatenate.
        """
        pool = self._row_pool()          # long-lived: never used as a context
        futs = [pool.submit(fn, s, e) for s, e in chunks]
        for f in futs:
            f.result()

    def _row_pool(self):
        from concurrent.futures import ThreadPoolExecutor
        if self._row_executor is None:
            self._row_executor = ThreadPoolExecutor(
                max_workers=self.row_parallel_threads)
        return self._row_executor

    def _shutdown_row_pool(self) -> None:
        """Wait for the row-parallel workers and drop the pool."""
        pool, self._row_executor = self._row_executor, None
        if pool is not None:
            pool.shutdown(wait=True)

    def _norm(self, x: np.ndarray, gamma_key: str) -> np.ndarray:
        if self.cache_host_weights:
            gamma = self._cached_norm_gamma.get(gamma_key)
            if gamma is None:
                gamma = _f16(np.asarray(self.weights[gamma_key]))
                self._cached_norm_gamma[gamma_key] = gamma
        else:
            gamma = _f16(self.weights[gamma_key])
        return self._act("rmsnorm.last_axis.v1",
                         {"x": _f16(x), "gamma": gamma},
                         {"eps": float(self.config.rms_norm_eps)})["y"]

    def _add_rows(self, a: np.ndarray, *rest) -> np.ndarray:
        return self._add(a, rest[0])

    def _add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self._act("tensor.add.v1", {"a": _f16(a), "b": _f16(b)}, {})["y"]

    def _embed(self, ids: np.ndarray, *, bucket: int) -> np.ndarray:
        table = self._cached_embed if self.cache_host_weights else _f16(
            self.weights["embed"])
        return self._act(
            "smollm.embed_padded.v1",
            {"token_ids": np.ascontiguousarray(ids, dtype=np.int32),
             "table": table},
            {"bucket": int(bucket),
             "hidden": int(self.config.hidden_size)})["x"]

    def _prefill_bridge_attention(self, layer: int, qkv: np.ndarray,
                                  tokens: int, positions: np.ndarray) -> np.ndarray:
        """One native call: QKV split + RoPE + cache load + chunked attention."""
        import ctypes as _ct
        rt = self._attn_runtime
        c = self.config
        if rt is None:
            reject(RK_E_SCHEMA, 'stable attention runtime is not loaded',
                   stage='smollm')
        qh, kvh, dim = (int(c.num_attention_heads), int(c.num_key_value_heads),
                        int(c.head_dim))
        if (qh, kvh, dim) != (rt.query_heads, rt.kv_heads, rt.head_dim):
            reject(RK_E_SHAPE, 'prefill bridge geometry mismatch', stage='smollm',
                   actual=[qh, kvh, dim],
                   required=[rt.query_heads, rt.kv_heads, rt.head_dim])
        if int(rt.length(layer)) != 0:
            reject(RK_E_INVALID, 'prefill bridge needs an empty cache',
                   stage='smollm', actual=int(rt.length(layer)))
        if tokens > int(rt.capacity):
            reject(RK_E_INVALID, 'prefill exceeds cache capacity', stage='smollm',
                   actual=[tokens, int(rt.capacity)])
        if self._prefill_fn is None:
            lib = getattr(rt, 'lib', None) or self.lib
            fn = getattr(lib.cdll, 'smollm_prefill_bridge_f16', None) if lib else None
            if fn is None:
                reject(RK_E_UNSUPPORTED, 'adapter lacks smollm_prefill_bridge_f16',
                       stage='smollm')
            U16P = _ct.POINTER(_ct.c_uint16)
            F32P = _ct.POINTER(_ct.c_float)
            fn.argtypes = [_ct.c_void_p, _ct.c_void_p, _ct.c_int, _ct.c_int,
                           _ct.c_int, _ct.c_int, U16P, F32P, F32P, U16P, _ct.c_int]
            fn.restype = _ct.c_int
            self._prefill_fn = fn
        cos, sin = _rope_tables(float(c.rope_theta), dim, positions)
        bucket = int(self.active_bucket)
        out = np.zeros((bucket, qh * dim), dtype=np.float16)
        row = np.ascontiguousarray(qkv, dtype=np.float16).reshape(tokens, -1)
        U16P = _ct.POINTER(_ct.c_uint16)
        rc = self._prefill_fn(
            rt.handle, rt.caches[layer].handle, int(tokens), qh, kvh, dim,
            row.ctypes.data_as(U16P),
            np.ascontiguousarray(cos, dtype=np.float32).ctypes.data_as(
                _ct.POINTER(_ct.c_float)),
            np.ascontiguousarray(sin, dtype=np.float32).ctypes.data_as(
                _ct.POINTER(_ct.c_float)),
            out.ctypes.data_as(U16P), bucket)
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   'prefill bridge failed (request terminated, cache may be '
                   'modified; reset required): ' + self.lib.last_error()
                   if self.lib is not None else 'prefill bridge failed',
                   stage='smollm')
        if int(rt.length(layer)) != int(tokens):
            reject(RK_E_INVALID, 'prefill bridge cache length != token count',
                   stage='smollm', actual=int(rt.length(layer)), required=int(tokens))
        self.prefill_bridge_calls += 1
        return out

    def _rope_qk_native(self, q: np.ndarray, k: np.ndarray,
                        cos: np.ndarray, sin: np.ndarray):
        """Native C RoPE for q and k in one pass (bit-identical semantics)."""
        import ctypes as _ct
        c = self.config
        if self._rope_native_fn is None:
            lib = getattr(self._attn_runtime, 'lib', None) or self.lib
            fn = getattr(lib.cdll, 'smollm_rope_qk_f16', None) if lib else None
            if fn is None:
                reject(RK_E_UNSUPPORTED, 'adapter lacks smollm_rope_qk_f16',
                       stage='smollm')
            U16P = _ct.POINTER(_ct.c_uint16)
            F32P = _ct.POINTER(_ct.c_float)
            fn.argtypes = [U16P, U16P, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                           F32P, F32P, U16P, U16P]
            fn.restype = _ct.c_int
            self._rope_native_fn = fn
        rows = int(q.shape[0])
        qh, kvh, dim = int(c.num_attention_heads), int(c.num_key_value_heads), int(c.head_dim)
        qc = np.ascontiguousarray(q, dtype=np.float16)
        kc = np.ascontiguousarray(k, dtype=np.float16)
        qo = np.empty_like(qc)
        ko = np.empty_like(kc)
        u16 = _ct.POINTER(_ct.c_uint16)
        rc = self._rope_native_fn(
            qc.ctypes.data_as(u16), kc.ctypes.data_as(u16), rows, qh, kvh, dim,
            np.ascontiguousarray(cos, dtype=np.float32).ctypes.data_as(
                _ct.POINTER(_ct.c_float)),
            np.ascontiguousarray(sin, dtype=np.float32).ctypes.data_as(
                _ct.POINTER(_ct.c_float)),
            qo.ctypes.data_as(u16), ko.ctypes.data_as(u16))
        if rc != 0:
            reject(RK_E_UNSUPPORTED, 'native rope failed', stage='smollm')
        self.host_rope_native_calls += 1
        return qo, ko

    def _prefill_qkv_rope_dispatch(self, qkv: np.ndarray) -> bool:
        """Every guard for the fused prefill preprocessing, in one place.

        Returns False (fall back to split + RoPE) whenever a prerequisite is
        unmet, so the switch stays safe under unsupported geometry, a missing
        adapter symbol, capture mode or another attention backend.
        """
        if not self.prefill_qkv_rope:
            return False
        if not self.rope_native:
            return False
        if self.attention_backend != 'stable_native':
            return False
        if self.prefill_bridge:
            return False
        if self.capture_layers is not None:
            # Diagnostic capture keeps the original route.
            return False
        return self._prefill_qkv_rope_eligible(qkv)

    def _prefill_qkv_rope_eligible(self, qkv: np.ndarray) -> bool:
        """True only when the fused preprocessing can actually be executed.

        Eligibility is a *fallback* decision, never an error path: an adapter
        without the symbol, or any geometry other than the implemented
        dim64/9Q/3KV packing, silently keeps the split + RoPE route so the
        switch stays safe to leave set.  The symbol lookup is cached, so the
        check costs one dict lookup per layer after the first call.
        """
        if self._prefill_qkv_rope_ok is None:
            self._prefill_qkv_rope_ok = self._probe_prefill_qkv_rope()
        if not self._prefill_qkv_rope_ok:
            return False
        c = self.config
        dim = int(c.head_dim)
        qh, kvh = int(c.num_attention_heads), int(c.num_key_value_heads)
        if dim != 64 or qh != 9 or kvh != 3:
            return False
        shape = np.shape(qkv)
        return len(shape) == 2 and int(shape[1]) == (qh + 2 * kvh) * dim

    def _probe_prefill_qkv_rope(self) -> bool:
        """One-time capability probe for the fused preprocessing symbol."""
        lib = getattr(self._attn_runtime, 'lib', None) or self.lib
        fn = getattr(lib.cdll, 'smollm_prefill_qkv_rope_f16', None) \
            if lib is not None else None
        if fn is None:
            return False
        import ctypes as _ct
        U16P = _ct.POINTER(_ct.c_uint16)
        F32P = _ct.POINTER(_ct.c_float)
        fn.argtypes = [U16P, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                       F32P, F32P, U16P, U16P, U16P]
        fn.restype = _ct.c_int
        self._prefill_qkv_rope_fn = fn
        return True

    def _prefill_qkv_rope_native(self, qkv: np.ndarray, cos: np.ndarray,
                                 sin: np.ndarray):
        """Prefill-only: packed QKV -> rotated token-major q/k plus V copy.

        Replaces ``_split_qkv`` + ``_rope_qk_native`` with a single native pass
        so the unrotated q/k intermediates are never written.  Arithmetic,
        FP16 rounding points and layout are those of the two-step path.
        """
        import ctypes as _ct
        c = self.config
        if self._prefill_qkv_rope_fn is None:
            lib = getattr(self._attn_runtime, 'lib', None) or self.lib
            fn = (getattr(lib.cdll, 'smollm_prefill_qkv_rope_f16', None)
                  if lib else None)
            if fn is None:
                reject(RK_E_UNSUPPORTED,
                       'adapter lacks smollm_prefill_qkv_rope_f16',
                       stage='smollm')
            U16P = _ct.POINTER(_ct.c_uint16)
            F32P = _ct.POINTER(_ct.c_float)
            fn.argtypes = [U16P, _ct.c_int, _ct.c_int, _ct.c_int, _ct.c_int,
                           F32P, F32P, U16P, U16P, U16P]
            fn.restype = _ct.c_int
            self._prefill_qkv_rope_fn = fn
        qh = int(c.num_attention_heads)
        kvh = int(c.num_key_value_heads)
        dim = int(c.head_dim)
        qkv_c = np.ascontiguousarray(qkv, dtype=np.float16)
        rows, width = int(qkv_c.shape[0]), int(qkv_c.shape[1])
        if (width != (qh + 2 * kvh) * dim or dim != 64 or qh != 9
                or kvh != 3):
            reject(RK_E_SHAPE,
                   'prefill qkv rope only covers packed dim64/9Q/3KV',
                   stage='smollm', actual=[rows, width])
        qo = np.empty((rows, qh, dim), dtype=np.float16)
        ko = np.empty((rows, kvh, dim), dtype=np.float16)
        vo = np.empty((rows, kvh, dim), dtype=np.float16)
        cos_c = np.ascontiguousarray(cos, dtype=np.float32)
        sin_c = np.ascontiguousarray(sin, dtype=np.float32)
        U16P = _ct.POINTER(_ct.c_uint16)
        F32P = _ct.POINTER(_ct.c_float)
        rc = self._prefill_qkv_rope_fn(
            qkv_c.ctypes.data_as(U16P), rows, qh, kvh, dim,
            cos_c.ctypes.data_as(F32P), sin_c.ctypes.data_as(F32P),
            qo.ctypes.data_as(U16P), ko.ctypes.data_as(U16P),
            vo.ctypes.data_as(U16P))
        if rc != 0:
            reject(RK_E_UNSUPPORTED, 'prefill qkv rope failed',
                   stage='smollm')
        self.prefill_qkv_rope_calls += 1
        return qo, ko, vo

    def _rope(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        return self._act(
            "smollm.rope_half.v1",
            {"x": _f16(x), "positions": np.ascontiguousarray(
                positions, dtype=np.int32)},
            {"theta": float(self.config.rope_theta),
             "interleaved": False})["y"]

    def _split_qkv(self, qkv: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                    np.ndarray]:
        out = self._act(
            "smollm.qkv_split_gqa.v1", {"qkv": _f16(qkv)},
            {"q_heads": self.config.num_attention_heads,
             "kv_heads": self.config.num_key_value_heads,
             "head_dim": self.config.head_dim})
        return out["q"], out["k"], out["v"]

    def _append_kv(self, layer: int, k: np.ndarray, v: np.ndarray,
                   start: int) -> None:
        ck = self.k_cache[layer]
        cv = self.v_cache[layer]
        nbytes = 3 * (int(k.nbytes) + int(v.nbytes))
        self._act(
            "smollm.kv_append_inplace.v1",
            {"cache_k": ck, "cache_v": cv,
             "k": np.ascontiguousarray(k, dtype=np.float16),
             "v": np.ascontiguousarray(v, dtype=np.float16),
             "start": np.asarray([start], dtype=np.int32)},
            {"capacity": int(self.capacity)}, nbytes=nbytes)
        if self.attention_backend == "tilelang":
            self._append_native_kv(layer, start, k, v)

    def _causal_softmax(self, scores: np.ndarray,
                        valid_lengths: np.ndarray) -> np.ndarray:
        return self._act(
            "smollm.causal_softmax.v1",
            {"scores": _f16(scores),
             "valid_lengths": np.ascontiguousarray(
                 valid_lengths, dtype=np.int32)},
            {"scale": 1.0 / math.sqrt(float(self.config.head_dim))})["probs"]

    def _qk_layout(self, q: np.ndarray) -> np.ndarray:
        return self._act(
            "smollm.qk_layout_gqa.v1", {"q": _f16(q)},
            {"q_heads": self.config.num_attention_heads,
             "kv_heads": self.config.num_key_value_heads,
             "head_dim": self.config.head_dim})["a"]

    def _merge_heads(self, contexts: np.ndarray, tokens: int) -> np.ndarray:
        return self._act(
            "smollm.merge_gqa_heads.v1",
            {"contexts": _f16(contexts)},
            {"tokens": int(tokens),
             "q_heads": self.config.num_attention_heads,
             "kv_heads": self.config.num_key_value_heads,
             "head_dim": self.config.head_dim})["merged"]

    def _swiglu(self, gate_up: np.ndarray) -> np.ndarray:
        if (self.swiglu_lut_native and int(np.shape(gate_up)[0]) == 1):
            import ctypes as _ct
            rt = self._attn_runtime
            lib = getattr(rt, 'lib', None) or self.lib
            if lib is not None:
                if self._swiglu_lut_fn is None:
                    fn = getattr(lib.cdll, 'smollm_swiglu_lut_f16', None)
                    if fn is not None:
                        U16P = _ct.POINTER(_ct.c_uint16)
                        fn.argtypes = [U16P, _ct.c_int, _ct.c_int, U16P]
                        fn.restype = _ct.c_int
                    self._swiglu_lut_fn = fn if fn is not None else False
                fn = self._swiglu_lut_fn
                if fn:
                    gu = np.ascontiguousarray(gate_up, dtype=np.float16)
                    inter = int(gu.shape[1]) // 2
                    out = np.empty((1, inter), dtype=np.float16)
                    U16P = _ct.POINTER(_ct.c_uint16)
                    if fn(gu.ctypes.data_as(U16P), 1, inter,
                          out.ctypes.data_as(U16P)) == 0:
                        self.swiglu_lut_native_calls += 1
                        return out
        use_native = self.native_swiglu is not None and (
            self.swiglu_mode == "native" or
            int(np.shape(gate_up)[0]) >= self.native_swiglu_min_rows)
        if use_native:
            self.swiglu_native_calls += 1
            t0 = time.perf_counter()
            act = self.native_swiglu.run(_f16(gate_up))
            elapsed = (time.perf_counter() - t0) * 1e6
            if self.stage_stats:
                self.stats.add_host_action(
                    "swiglu.packed_gate_up_act.native.v1", "execution", elapsed,
                    (np.asarray(gate_up),), (act,), nbytes=None)
            self._profile_add("host_action.us", elapsed)
            self._profile_add("host_action", 0.0)
            return act
        if self.swiglu_lut:
            # FP16 bit-cast LUT: every 16-bit pattern -> float32 silu(x), built
            # once per process.  Identical arithmetic to the host action (silu is
            # evaluated in float32), so the result is bit-identical.
            if self._swiglu_lut is None:
                bits = np.arange(65536, dtype=np.uint16)
                vals = bits.view(np.float16).astype(np.float32)
                with np.errstate(invalid="ignore", over="ignore"):
                    lut = vals / (np.float32(1.0) + np.exp(-vals))
                self._swiglu_lut = lut.astype(np.float32)
            gu = np.ascontiguousarray(gate_up, dtype=np.float16)
            half = gu.shape[1] // 2
            s = self._swiglu_lut[gu[:, :half].view(np.uint16)]
            out = (s * gu[:, half:].astype(np.float32)).astype(np.float16)
            self.swiglu_lut_calls += 1
            return np.ascontiguousarray(out)
        self.swiglu_numpy_calls += 1
        return self._act("swiglu.packed_gate_up_act.v1",
                         {"gate_up": _f16(gate_up)}, {})["act"]

    def _concat_logits(self, shards: list[np.ndarray],
                       *, rows: int) -> np.ndarray:
        count = int(self.manifest["lm_head_shards"])
        if len(shards) != count:
            reject(RK_E_SHAPE, "lm_head shard count mismatch", stage="smollm",
                   actual=len(shards), required=count)
        inputs = {f"shard{i}": shard for i, shard in enumerate(shards)}
        return self._act(
            "smollm.concat_logits.v1", inputs,
            {"rows": int(rows), "vocab_size": self.config.vocab_size,
             "shards": count})["logits"]

    # ------------------------------------------------------------------
    # Persistent KV native-layout state
    # ------------------------------------------------------------------
    def _kv_state(self, kind: str, layer: int, group: int) -> PlanCall:
        key = f"attn.{kind}.decode.{layer}.{group}"
        call = self._calls.get(key)
        if call is None:
            reject(RK_E_SCHEMA, f"runner has no persistent {kind} state {key!r}",
                   stage="smollm")
        return call

    def _state_update(self, call: PlanCall, action_id: int,
                      array: np.ndarray, *, src_row: int, src_col: int,
                      dst_row: int, dst_col: int, rows: int, cols: int,
                      transpose_source: bool, init: bool) -> None:
        t0 = time.perf_counter()
        call.update_upload_region(
            action_id, array, src_row=src_row, src_col=src_col,
            dst_row=dst_row, dst_col=dst_col, rows=rows, cols=cols,
            transpose_source=transpose_source)
        elapsed = (time.perf_counter() - t0) * 1e6
        nbytes = int(rows) * int(cols) * 2
        if init:
            self.stats.kv_state_init_calls += 1
            self.stats.kv_state_init_bytes += nbytes
            self.stats.kv_state_init_us += elapsed
        else:
            self.stats.kv_state_append_calls += 1
            self.stats.kv_state_append_bytes += nbytes
            self.stats.kv_state_append_us += elapsed

    def _ensure_native_kv(self, layer: int, group: int) -> None:
        """Initialize one layer/head's persistent packed QK/PV B destinations.

        The first decode after reset (or after a prefill) writes the complete
        capacity once from the Host cache.  All later decode steps only write
        the newly appended token stripe.  Different layers and heads own
        different PlanCall workspaces and can never overwrite each other.
        """
        key = (layer, group)
        if self._kv_state_ready.get(key, False):
            return
        c = self.config
        qk_id = self._persistent_action_ids[("qk", layer, group)]
        pv_id = self._persistent_action_ids[("pv", layer, group)]
        # QK B destination is logically [capacity, head_dim]; the Host K cache
        # is already [capacity, head_dim] row-major, so no transpose is needed.
        self._state_update(
            self._kv_state("qk", layer, group), qk_id,
            self.k_cache[layer, group], src_row=0, src_col=0,
            dst_row=0, dst_col=0, rows=self.capacity,
            cols=c.head_dim, transpose_source=False, init=True)
        # PV B destination is logically [head_dim, capacity]: each destination
        # row is one output channel and each column is a KV position.
        self._state_update(
            self._kv_state("pv", layer, group), pv_id,
            self.v_cache[layer, group], src_row=0, src_col=0,
            dst_row=0, dst_col=0, rows=c.head_dim,
            cols=self.capacity, transpose_source=True, init=True)
        self._kv_state_ready[key] = True

    def _append_native_kv(self, layer: int, start: int,
                          k: np.ndarray, v: np.ndarray) -> None:
        """Append only new token stripes to already-initialized persistent KV."""
        if not self.persistent_kv:
            return
        c = self.config
        k = np.asarray(k)
        v = np.asarray(v)
        for t in range(k.shape[0]):
            position = int(start) + t
            for g in range(c.num_key_value_heads):
                if not self._kv_state_ready.get((layer, g), False):
                    # The first decode path performs a full initialization
                    # that already includes this token.
                    continue
                kt = np.ascontiguousarray(k[t, g, :], dtype=np.float16)
                vt = np.ascontiguousarray(v[t, g, :], dtype=np.float16)
                self._state_update(
                    self._kv_state("qk", layer, g),
                    self._persistent_action_ids[("qk", layer, g)], kt,
                    src_row=0, src_col=0, dst_row=position, dst_col=0,
                    rows=1, cols=c.head_dim, transpose_source=False,
                    init=False)
                self._state_update(
                    self._kv_state("pv", layer, g),
                    self._persistent_action_ids[("pv", layer, g)], vt,
                    src_row=0, src_col=0, dst_row=0, dst_col=position,
                    rows=c.head_dim, cols=1, transpose_source=True,
                    init=False)

    # ------------------------------------------------------------------
    # Stable-softmax attention (rk_npu_attention_f16, native per-layer KV)
    # ------------------------------------------------------------------
    def _create_stable_attention(self) -> None:
        """Create one native KV cache per layer and one shared workspace.

        Creation is part of load time; reset, prefix load, append, cache sync
        and any graph/geometry update at a 32-token boundary all happen inside
        the request and are therefore counted in the request time.
        """
        from .stable_attn import StableAttention

        c = self.config
        self._attn_runtime = StableAttention(
            c.num_attention_heads, c.num_key_value_heads, c.head_dim,
            self.capacity, c.num_hidden_layers, kv_tile=256)
        self.attention_gemm_keys = []

    def _bucket_for(self, tokens: int) -> int:
        """Smallest declared bucket that holds the real prompt."""
        if not self.prefill_buckets:
            return self.package_bucket
        for value in self.prefill_buckets:
            if value >= tokens:
                return value
        return self.capacity

    def _create_lm_head_batch(self) -> None:
        """Build the 12-shard batch plan once, from the loaded decode weights."""
        from .source_gemm import LmHeadBatch
        shards = int(self.manifest["lm_head_shards"])
        tensors = []
        for j in range(shards):
            call = self._calls.get(f"lm_head.decode.{j:02d}")
            if call is None or getattr(call, "B", None) is None:
                reject(RK_E_UNSUPPORTED,
                       "lm_head batch needs the decode shard weights",
                       stage="smollm", actual=j)
            tensors.append(np.asarray(call.B))
        B = np.stack([np.ascontiguousarray(t, dtype=np.float16) for t in tensors])
        self.lm_head_batch_bytes = int(B.nbytes)
        self._lm_head_batch = LmHeadBatch(
            B, 1, core_mask=self.npu_core_mask, n_tile=0, ac_layout=0)
        del B, tensors   # the C entry copied B; do not pin the host copy

    def _lm_head_logits_batched(self, hidden: np.ndarray) -> np.ndarray:
        """One batch submit for all shards; shape/order identical to the 12-call path."""
        t0 = time.perf_counter()
        logits = self._lm_head_batch.run(hidden)
        elapsed = (time.perf_counter() - t0) * 1e6
        self.batch_logits_calls += 1
        inner = self._lm_head_batch.last_inner_us
        if self.stage_stats:
            self.stats.add_host_action(
                "lm_head.batch.run.v1", "execution", elapsed,
                (np.asarray(hidden),), (logits,), nbytes=None)
        self._profile_add("plan_node.call", elapsed)
        self._profile_add("plan_node.c_runtime", inner)
        self._profile_add("plan_node.stats", 0.0)
        self._profile_add("plan_node.finite", 0.0)
        self._profile_add("plan_node.alloc", 0.0)
        return logits

    def _layout_for(self, key: str) -> int:
        """Per-role FP16 MM layout recipe.

        0 = both normal, 1 = both native, 2 = A native only, 3 = C native only.
        The chosen recipes come from a same-round shape sweep on this board in
        which every recipe produced bit-identical outputs; roles whose measured
        native recipes were slower (down, lm_head) stay normal.
        """
        if self.mm_layout_mode == "off":
            return int(os.environ.get("SMOLLM_GEMM_AC_LAYOUT", "0"))
        parts = key.split(".")
        # layer.<idx>.<role>.<phase>  |  lm_head.<phase>.<shard>
        role = parts[2] if key.startswith("layer.") and len(parts) > 2 else parts[0]
        if role == 'qkv' and key.endswith('decode') and self.qkv_layout:
            self._layout_applied[key] = self.qkv_layout
            return self.qkv_layout
        layout = {"qkv": 3, "o": 2, "gate_up": 2}.get(role, 0)
        self._layout_applied[key] = layout
        return layout

    def _prepare_row_buckets(self) -> None:
        """Create the per-bucket GEMM workspaces at load time."""
        if not self.prefill_buckets:
            return
        for key in self._prefill_keys():
            call = self._calls.get(key)
            if call is None or not hasattr(call, "prepare_rows"):
                continue
            for bucket in self.prefill_buckets:
                call.prepare_rows(bucket)

    def _prefill_keys(self) -> list[str]:
        keys = []
        for layer in self.layer_indices:
            for role in ("qkv", "o", "gate_up", "down"):
                keys.append(f"layer.{layer}.{role}.{PREFILL}")
        if self.prefill_buckets:
            for shard in range(int(self.manifest["lm_head_shards"])):
                keys.append(f"lm_head.{PREFILL}.{shard:02d}")
        return keys

    def _attn_strict_check(self) -> None:
        """Read back the attention execution evidence and (strictly) enforce it.

        The readback always runs and is always recorded; `SMOLLM_ATTN_STRICT`
        only decides whether a mismatch / missing evidence is fatal.  Calling
        this from the shared layer paths means bridge and non-bridge requests
        are audited identically.
        """
        rt = self._attn_runtime
        if rt is None or not hasattr(rt, 'exec_info'):
            self.attn_exec_info = {'available': False,
                                   'reason': 'runtime has no exec_info'}
            if self.attn_strict:
                reject(RK_E_UNSUPPORTED,
                       'attention core readback unavailable', stage='smollm')
            return
        info = rt.exec_info()
        self.attn_exec_info = info
        problems = []
        if not info.get('available'):
            problems.append(info.get('reason', 'unavailable'))
        else:
            if info.get('rc') != 0 or info.get('state') != 0:
                problems.append('state=%s rc=%s' % (info.get('state'),
                                                    info.get('rc')))
            if int(info.get('tasks', -1)) < 1:
                problems.append('no task evidence (tasks=%s)' % info.get('tasks'))
            if not info.get('matched'):
                problems.append('requested %s vs executing %s'
                                % (info.get('requested_npu_core_mask'),
                                   info.get('actual_npu_core_mask')))
        want_phase = 'decode' if self._in_decode else 'prefill'
        if info.get('available') and info.get('phase') not in (want_phase, None):
            problems.append('stale evidence: phase=%s while running %s'
                            % (info.get('phase'), want_phase))
        self.attn_exec_problems = problems
        if problems and self.attn_strict:
            reject(RK_E_UNSUPPORTED,
                   'attention execution audit failed: %s' % '; '.join(problems),
                   stage='smollm')

    def _stable_prefill_attention(self, layer: int, q: np.ndarray,
                                  k: np.ndarray, v: np.ndarray,
                                  tokens: int) -> np.ndarray:
        """Chunked prefill: at most 32 *real* query rows per call.

        The prompt length is used as the KV length (capacity stays 256); the
        trailing chunk is sized to the remaining real tokens, so an undefined
        padding query is never submitted.  `start` is the absolute position.
        """
        rt = self._attn_runtime
        c = self.config
        if rt is None:
            reject(RK_E_SCHEMA, "stable attention runtime is not loaded",
                   stage="smollm")
        # Sub-item timers for the prefill attention parent (`attn_total`).
        # They are only taken when the group trace is on, and each covers one
        # mutually exclusive piece of work, so the parent's unnamed remainder
        # shrinks to the Python loop/`length()` bookkeeping itself.
        _gtk = self.group_trace is not None
        _t = time.perf_counter() if _gtk else 0.0
        kt = np.ascontiguousarray(k[:tokens].transpose(1, 0, 2), dtype=np.float16)
        vt = np.ascontiguousarray(v[:tokens].transpose(1, 0, 2), dtype=np.float16)
        if _gtk:
            self._gt("attn.prefill.kvpack", (time.perf_counter() - _t) * 1e6)
        t0 = time.perf_counter()
        rt.load_prefix(layer, kt, vt, tokens)
        if self.profile:
            self._profile_add("attn.stable_load", (time.perf_counter() - t0) * 1e6)
        self._gt("attn.prefill.load", (time.perf_counter() - t0) * 1e6)
        _t = time.perf_counter() if _gtk else 0.0
        out = np.zeros((self.active_bucket,
                        c.num_attention_heads * c.head_dim), dtype=np.float16)
        if _gtk:
            self._gt("attn.prefill.outbuf", (time.perf_counter() - _t) * 1e6)
        t_attn = time.perf_counter() if self.profile else 0.0
        for start in range(0, tokens, 32):
            rows = min(32, tokens - start)
            _t = time.perf_counter() if _gtk else 0.0
            chunk = np.ascontiguousarray(q[start:start + rows].transpose(1, 0, 2),
                                         dtype=np.float16)
            if _gtk:
                self._gt("attn.prefill.qpack", (time.perf_counter() - _t) * 1e6)
            t0 = time.perf_counter()
            out32 = rt.run(layer, chunk, rows, start)
            if self.profile:
                self._profile_add("attn.stable_run", (time.perf_counter() - t0) * 1e6)
            self._gt("attn.prefill.run", (time.perf_counter() - t0) * 1e6)
            # FP32 attention output -> FP16 here, because o_proj consumes FP16.
            _t = time.perf_counter() if _gtk else 0.0
            if self.attn_out_copy:
                # Head-major destination view of the final buffer: the FP16
                # narrowing happens inside a typed copy, so no separate
                # FP16 intermediate plus re-copy is materialised.  The target
                # slice keeps `out`'s memory; only the queried rows are
                # written, padding rows are never touched.
                dst = out[start:start + rows].reshape(
                    rows, c.num_attention_heads, c.head_dim)
                np.copyto(dst.transpose(1, 0, 2), out32, casting='unsafe')
                self.attn_out_copy_calls += 1
            else:
                out[start:start + rows] = out32.astype(np.float16).transpose(
                    1, 0, 2).reshape(rows, -1)
            if _gtk:
                self._gt("attn.prefill.ctx", (time.perf_counter() - _t) * 1e6)
        if self.profile:
            self._profile_add(
                "layer.attention_total", (time.perf_counter() - t_attn) * 1e6)
        if rt.length(layer) != tokens:
            reject(RK_E_INVALID, "native KV length after prefill != prompt length",
                   stage="smollm", actual=rt.length(layer), required=tokens)
        if self._bridge_rt is not None:
            bt = self._bridge_rt
            bt.load_prefix(layer, kt, vt, tokens)
            for start in range(0, tokens, 32):
                rows = min(32, tokens - start)
                bt.run(layer, np.ascontiguousarray(
                    q[start:start + rows].transpose(1, 0, 2), dtype=np.float16),
                    rows, start)
            if bt.length(layer) != tokens:
                reject(RK_E_INVALID, "mirror KV length after prefill mismatch",
                       stage="smollm", actual=bt.length(layer))
        return out

    def _stable_decode_attention(self, layer: int, q: np.ndarray,
                                 k: np.ndarray, v: np.ndarray,
                                 position: int) -> np.ndarray:
        """Append the single new K/V and query it at absolute `position`."""
        rt = self._attn_runtime
        c = self.config
        if rt is None:
            reject(RK_E_SCHEMA, "stable attention runtime is not loaded",
                   stage="smollm")
        # Single decode row: q/k/v are [heads, dim] -> [heads, 1, dim].
        qc = np.ascontiguousarray(q[0][:, None, :], dtype=np.float16)
        kc = np.ascontiguousarray(k[0][:, None, :], dtype=np.float16)
        vc = np.ascontiguousarray(v[0][:, None, :], dtype=np.float16)
        t0 = time.perf_counter() if self.profile else 0.0
        if self.attn_timing:
            out32 = rt.decode(layer, qc, kc, vc, timed=self._attn_fields)
            f = self._attn_fields
            acc = self.attn_ledger
            acc['calls'] += 1
            for name, idx in (('reserve_us', 0), ('kv_update_us', 1),
                              ('mask_update_us', 2), ('query_pack_us', 3),
                              ('submit_us', 4), ('hardware_us', 5),
                              ('output_sync_us', 6), ('finish_us', 7),
                              ('total_us', 8)):
                acc[name] += f[idx]
            acc['compute_length_sum'] += f[9]
            acc['tasks_sum'] += f[10]
            acc['outer_us'] += (time.perf_counter() - t0) * 1e6
        else:
            out32 = rt.decode(layer, qc, kc, vc)
        if self.profile:
            self._profile_add("layer.attention_total",
                              (time.perf_counter() - t0) * 1e6)
        length = rt.length(layer)
        if length != position + 1:
            reject(RK_E_INVALID,
                   "native KV append position does not match the RoPE position",
                   stage="smollm", actual=length, required=position + 1)
        # FP32 attention output -> FP16 here, because o_proj consumes FP16.
        return np.ascontiguousarray(
            out32.astype(np.float16).transpose(1, 0, 2).reshape(1, -1))

    # ------------------------------------------------------------------
    # Streamed-B attention (rknpu2_matmul_open rk_npu_mm QK/PV)
    # ------------------------------------------------------------------
    def _create_attention_gemms(self) -> None:
        """Create the four generic-matmul plans used by attention.

        QK: A[per*tokens, d] x B[capacity, d]^T -> scores[per*tokens, capacity]
        PV: A[per*tokens, capacity] x B[capacity, d] -> context[per*tokens, d]
        B is the Host KV cache row block, refreshed on every call, so one plan
        per (profile, kind) serves all layers and KV heads.
        """
        from .source_gemm import DynamicGemm

        c = self.config
        per = c.num_attention_heads // c.num_key_value_heads
        shapes = {
            (DECODE, "qk"): (per, self.capacity, c.head_dim, 1),
            (DECODE, "pv"): (per, c.head_dim, self.capacity, 0),
            (PREFILL, "qk"): (per * self.prefill_bucket, self.capacity,
                              c.head_dim, 1),
            (PREFILL, "pv"): (per * self.prefill_bucket, c.head_dim,
                              self.capacity, 0),
        }
        for (profile, kind), (M, N, K, trans_b) in shapes.items():
            key = f"attn.{kind}.{profile}.streamed_b"
            self._attn_gemm[key] = DynamicGemm(
                M, N, K, core_mask=self.npu_core_mask, trans_b=trans_b)
            self.attention_gemm_keys.append(key)

    def _run_streamed_gemm(self, key: str, A: np.ndarray,
                           B: np.ndarray) -> np.ndarray:
        call = self._attn_gemm.get(key)
        if call is None:
            reject(RK_E_SCHEMA, f"runner has no attention GEMM {key!r}",
                   stage="smollm")
        t0 = time.perf_counter()
        out, elapsed_us, report = call.run(A, B)
        elapsed = (time.perf_counter() - t0) * 1e6
        self.stats.add_report(key, report, elapsed, workspace_us=elapsed_us)
        if not np.isfinite(out).all():
            reject(RK_E_NUMERIC_CONTRACT,
                   f"attention GEMM {key!r} produced non-finite output",
                   stage="smollm")
        return out

    def _attention_streamed_b(self, layer: int, q: np.ndarray,
                              k: np.ndarray, v: np.ndarray, *,
                              tokens: int, profile: str,
                              valid_lengths: np.ndarray) -> np.ndarray:
        """Replacement for the TileLang QK/PV plans on the pure-source path.

        Everything except the two generic NPU matmuls is Host work: GQA layout,
        stable FP32 causal softmax, head merge.  No CPU GEMM fallback is used.
        """
        c = self.config
        kh = c.num_key_value_heads
        t_attn = time.perf_counter() if self.profile else 0.0
        t0 = time.perf_counter() if self.profile else 0.0
        a = self._qk_layout(q)
        if self.profile:
            self._profile_add(
                "attn.qk_layout", (time.perf_counter() - t0) * 1e6)
        qk_key = f"attn.qk.{profile}.streamed_b"
        pv_key = f"attn.pv.{profile}.streamed_b"
        contexts = []
        for g in range(kh):
            # B is passed as [N,K] with trans_b=1 for QK (K cache is already
            # [capacity, d]); PV consumes V directly as [K,N].
            t0 = time.perf_counter() if self.profile else 0.0
            scores = self._run_streamed_gemm(
                qk_key, a[g], self.k_cache[layer, g])
            if self.profile:
                self._profile_add(
                    "attn.qk_plan", (time.perf_counter() - t0) * 1e6)
            t0 = time.perf_counter() if self.profile else 0.0
            probs = self._causal_softmax(scores, valid_lengths)
            if self.profile:
                self._profile_add(
                    "attn.softmax", (time.perf_counter() - t0) * 1e6)
            t0 = time.perf_counter() if self.profile else 0.0
            contexts.append(self._run_streamed_gemm(
                pv_key, probs, self.v_cache[layer, g]))
            if self.profile:
                self._profile_add(
                    "attn.pv_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if self.profile else 0.0
        merged = self._merge_heads(np.stack(contexts, axis=0), tokens)
        if self.profile:
            self._profile_add(
                "attn.merge", (time.perf_counter() - t0) * 1e6)
            self._profile_add(
                "layer.attention_total", (time.perf_counter() - t_attn) * 1e6)
        return merged

    # ------------------------------------------------------------------
    # Layer computation
    # ------------------------------------------------------------------
    def _attention(self, layer: int, q: np.ndarray, k: np.ndarray,
                   v: np.ndarray, *, tokens: int, profile: str,
                   start: int, valid_lengths: np.ndarray) -> np.ndarray:
        c = self.config
        kh = c.num_key_value_heads
        if self.attention_backend == "source_mm":
            return self._attention_streamed_b(
                layer, q, k, v, tokens=tokens, profile=profile,
                valid_lengths=valid_lengths)
        if profile == DECODE:
            t_attn = time.perf_counter() if self.profile else 0.0
            t0 = t_attn
            a = self._qk_layout(q)
            if self.profile:
                self._profile_add(
                    "attn.qk_layout", (time.perf_counter() - t0) * 1e6)
            contexts = []
            for g in range(kh):
                if self.persistent_kv:
                    self._ensure_native_kv(layer, g)
                    qk_key = f"attn.qk.decode.{layer}.{g}"
                    pv_key = f"attn.pv.decode.{layer}.{g}"
                    qk_b = self._attn_b_inputs["qk"]
                    pv_b = self._attn_b_inputs["pv"]
                else:
                    qk_key = "attn.qk.decode"
                    pv_key = "attn.pv.decode"
                    # Historical A/B control: materialise the transposed K
                    # cache and upload both dynamic operands every step.
                    qk_b = _f16(self.k_cache[layer, g].T)
                    pv_b = self.v_cache[layer, g]
                t0 = time.perf_counter() if self.profile else 0.0
                scores = self._run_plan(qk_key, [a[g], qk_b])[0]
                if self.profile:
                    self._profile_add(
                        "attn.qk_plan", (time.perf_counter() - t0) * 1e6)
                # Every query head in each KV group has the same causal
                # prefix length during decode, so the same per-row vector is
                # valid for each of the three independent group plans.
                t0 = time.perf_counter() if self.profile else 0.0
                probs = self._causal_softmax(scores, valid_lengths)
                if self.profile:
                    self._profile_add(
                        "attn.softmax", (time.perf_counter() - t0) * 1e6)
                t0 = time.perf_counter() if self.profile else 0.0
                contexts.append(self._run_plan(
                    pv_key, [probs, pv_b])[0])
                if self.profile:
                    self._profile_add(
                        "attn.pv_plan", (time.perf_counter() - t0) * 1e6)
            t0 = time.perf_counter() if self.profile else 0.0
            merged = self._merge_heads(np.stack(contexts, axis=0), tokens)
            if self.profile:
                self._profile_add(
                    "attn.merge", (time.perf_counter() - t0) * 1e6)
                self._profile_add(
                    "layer.attention_total", (time.perf_counter() - t_attn) * 1e6)
            return merged
        if profile != PREFILL:
            reject(RK_E_INVALID, f"unknown attention profile {profile!r}",
                   stage="smollm")
        a = self._qk_layout(q)
        contexts = []
        for g in range(kh):
            kt = _f16(self.k_cache[layer, g].T)
            scores = self._run_plan(
                "attn.qk.prefill", [a[g], kt])[0]
            probs = self._causal_softmax(scores, valid_lengths)
            contexts.append(self._run_plan(
                "attn.pv.prefill", [probs, self.v_cache[layer, g]])[0])
        return self._merge_heads(np.stack(contexts, axis=0), tokens)

    def _layer_prefill(self, layer: int, x: np.ndarray, tokens: int, *,
                       input_norm: np.ndarray | None = None,
                       next_layer: int | None = None):
        """One prefill layer; returns ``(residual_out, next_input_norm)``.

        ``next_input_norm`` is only ever non-None when the caller can consume
        it (cross-layer FFN-residual/norm fusion taken by the previous layer),
        so an unconsumed tensor is never materialised.
        """
        c = self.config
        bucket = self.active_bucket
        capture = self.capture_layers is not None and layer in self.capture_layers
        t0 = time.perf_counter() if self.profile else 0.0
        if input_norm is not None:
            h = input_norm
        elif self.prefill_norm_native and np.shape(x)[1] == 576:
            h = self._prefill_rmsnorm_native(x, f"layer.{layer}.input_norm")
        else:
            h = self._norm(x, f"layer.{layer}.input_norm")
        if self.profile:
            self._profile_add("layer.norm_input", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if self.profile else 0.0
        qkv = self._run_plan(
            f"layer.{layer}.qkv.{PREFILL}", [h])[0]
        if self.profile:
            self._profile_add("layer.qkv_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if self.profile else 0.0
        fuse_qkv_rope = self._prefill_qkv_rope_dispatch(qkv)
        positions = np.arange(bucket, dtype=np.int32)
        if fuse_qkv_rope:
            # One native pass reads the packed QKV row and writes the
            # token-major rotated q/k plus the V copy; the unrotated q/k
            # intermediates are never materialised.
            _cos, _sin = _rope_tables(float(c.rope_theta), int(c.head_dim),
                                      positions)
            q, k, v = self._prefill_qkv_rope_native(qkv, _cos, _sin)
        else:
            q, k, v = self._split_qkv(qkv)
        if self.profile:
            self._profile_add("layer.qkv_split", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        if fuse_qkv_rope:
            pass
        elif self.rope_native and self.attention_backend == 'stable_native':
            _cos, _sin = _rope_tables(float(c.rope_theta), int(c.head_dim), positions)
            q, k = self._rope_qk_native(q, k, _cos, _sin)
        else:
            q, k = self._rope(q, positions), self._rope(k, positions)
        if self.profile:
            self._profile_add("layer.rope", (time.perf_counter() - t0) * 1e6)
        self._gt("host.rope", (time.perf_counter() - t0) * 1e6)
        if self.attention_backend == "stable_native":
            _t_pa = time.perf_counter()
            if self.prefill_bridge:
                attn = self._prefill_bridge_attention(layer, qkv, tokens, positions)
            else:
                attn = self._stable_prefill_attention(layer, q, k, v, tokens)
            self._gt("prefill.attn_total", (time.perf_counter() - _t_pa) * 1e6)
            if layer == self.layer_indices[0]:
                self._attn_strict_check()   # stable_native-only branch
        else:
            self._append_kv(layer, k[:tokens], v[:tokens], 0)
            per = c.num_attention_heads // c.num_key_value_heads
            # qk_layout orders each group as [q_local * bucket + token].
            valid_lengths = np.zeros(per * bucket, dtype=np.int32)
            valid_lengths.reshape(per, bucket)[:, :tokens] = \
                np.arange(1, tokens + 1, dtype=np.int32)[None, :]
            attn = self._attention(layer, q, k, v, tokens=bucket,
                                   profile=PREFILL, start=0,
                                   valid_lengths=valid_lengths)
        t0 = time.perf_counter() if self.profile else 0.0
        o = self._run_plan(f"layer.{layer}.o.{PREFILL}", [attn])[0]
        if self.profile:
            self._profile_add("layer.o_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        if self.prefill_norm_native and np.shape(x)[1] == 576:
            x_attn, h2 = self._prefill_add_rmsnorm_native(
                x, o, f"layer.{layer}.post_norm")
        else:
            x_attn, h2 = self._add_then_norm(x, o, f"layer.{layer}.post_norm")
        if self.profile:
            self._profile_add("layer.norm_post", (time.perf_counter() - t0) * 1e6)
        self._gt("host.fused_resid_norm", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if self.profile else 0.0
        gate_up = self._run_plan(
            f"layer.{layer}.gate_up.{PREFILL}", [h2])[0]
        if self.profile:
            self._profile_add("layer.gate_up_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        act = self._swiglu(gate_up)
        if self.profile:
            self._profile_add("layer.swiglu", (time.perf_counter() - t0) * 1e6)
        self._gt("host.swiglu", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if self.profile else 0.0
        down = self._run_plan(f"layer.{layer}.down.{PREFILL}", [act])[0]
        if self.profile:
            self._profile_add("layer.down_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        next_norm = None
        fused = (self.fuse_prefill_ffn_norm and self.prefill_norm_native
                 and self.capture_layers is None and next_layer is not None
                 and np.shape(x_attn)[1] == 576
                 and np.shape(down) == np.shape(x_attn))
        if fused:
            # FP32 add -> FP16 residual -> pairwise-sum RMSNorm, exactly the
            # rounding points of _add() + _norm(); the residual is returned so
            # the next layer keeps the same numerics.
            x, next_norm = self._prefill_add_rmsnorm_native(
                x_attn, down, f"layer.{next_layer}.input_norm")
            self.fuse_prefill_ffn_norm_calls += 1
        else:
            x = self._add(x_attn, down)
        if self.profile:
            self._profile_add("layer.residual_ffn", (time.perf_counter() - t0) * 1e6)
        self._gt("host.residual", (time.perf_counter() - t0) * 1e6)
        if capture:
            prefix = f"layer.{layer}."
            self.captured.update({
                prefix + "input_norm": h[:tokens].copy(),
                prefix + "qkv": qkv[:tokens].copy(),
                prefix + "q_rope": q[:tokens].copy(),
                prefix + "k_rope": k[:tokens].copy(),
                prefix + "v": v[:tokens].copy(),
                prefix + "attn_context": attn[:tokens].copy(),
                prefix + "o_proj": o[:tokens].copy(),
                prefix + "resid_attn": x_attn[:tokens].copy(),
                prefix + "post_norm": h2[:tokens].copy(),
                prefix + "gate_up": gate_up[:tokens].copy(),
                prefix + "swiglu": act[:tokens].copy(),
                prefix + "down_proj": down[:tokens].copy(),
                prefix + "resid_ffn": x[:tokens].copy(),
            })
        return x, next_norm

    def _layer_decode(self, layer: int, x: np.ndarray,
                      position: int, *, input_norm: np.ndarray | None = None,
                      next_layer: int | None = None,
                      ) -> tuple[np.ndarray, np.ndarray | None]:
        c = self.config
        _gt = self.group_trace is not None
        t0 = time.perf_counter() if (self.profile or _gt) else 0.0
        if input_norm is not None:
            h = input_norm
        elif self._decode_norm_native_ready() and np.shape(x)[1] == 576:
            h = self._decode_rmsnorm_native(x, f"layer.{layer}.input_norm")
        else:
            h = self._norm(x, f"layer.{layer}.input_norm")
        if _gt:
            self._gt("host.rmsnorm", (time.perf_counter() - t0) * 1e6)
            self._gt("host.rmsnorm.calls", 1.0)
        if self.profile:
            self._profile_add(
                "layer.norm_input", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if self.profile else 0.0
        qkv = self._run_plan(f"layer.{layer}.qkv.{DECODE}", [h])[0]
        if (self.check_role or self.o_check_modes) and (
                (self.check_role or 'o') == 'qkv'):
            self._last_alt_input = h
            self._alt_check('qkv', layer, qkv)
        if self.profile:
            self._profile_add(
                "layer.qkv_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if (self.profile or _gt) else 0.0
        pos = np.asarray([position], dtype=np.int32)
        if self.bridge_mode:
            # Native bridge: raw QKV row -> split + RoPE + KV append + attention
            # + FP16 context, in one call.  The legacy split/RoPE below is NOT
            # executed on this path.
            _t_act = time.perf_counter() if self.act_timer else 0.0
            cos, sin = _rope_tables(float(c.rope_theta), int(c.head_dim), pos)
            # The bridge call does split + RoPE + KV append + attention + FP16
            # context in one native call; without this timer the whole attention
            # block is invisible in the group trace (the legacy path reports
            # `attn.total` instead).
            _t_bridge = time.perf_counter() if _gt else 0.0
            attn, q_rope, k_rope = self._bridge_decode(
                layer, qkv, cos, sin, position, self._attn_runtime,
                want_rope=self.bridge_check)
            if _gt:
                self._gt("attn.bridge", (time.perf_counter() - _t_bridge) * 1e6)
                self._gt("attn.bridge.calls", 1.0)
            self.bridge_steps += 1
            if self.act_timer:
                self.act_us += (time.perf_counter() - _t_act) * 1e6
                self.act_calls += 1
            if self.bridge_check and self._bridge_rt is not None:
                # Reference path: independent split from the SAME raw QKV,
                # RoPE applied exactly once, on an independent cache.
                rt2 = self._bridge_rt
                if rt2.length(layer) != position:
                    reject(RK_E_INVALID, 'mirror cache length != position',
                           stage='smollm', actual=[rt2.length(layer), position])
                ref_q_raw, ref_k_raw, ref_v = self._split_qkv(qkv)
                ref_q = self._rope(ref_q_raw, pos)
                ref_k = self._rope(ref_k_raw, pos)
                out32 = rt2.decode(
                    layer,
                    np.ascontiguousarray(ref_q[0][:, None, :], dtype=np.float16),
                    np.ascontiguousarray(ref_k[0][:, None, :], dtype=np.float16),
                    np.ascontiguousarray(ref_v[0][:, None, :], dtype=np.float16))
                ref_ctx = np.ascontiguousarray(
                    out32.astype(np.float16).transpose(1, 0, 2).reshape(1, -1))
                for name, want, got in (('q_rope', ref_q.reshape(-1), q_rope),
                                        ('k_rope', ref_k.reshape(-1), k_rope),
                                        ('ctx', ref_ctx.reshape(-1),
                                         attn.reshape(-1))):
                    self.bridge_expected += 1
                    wb = want.view(np.uint16)
                    gb = got.view(np.uint16)
                    if not np.array_equal(wb, gb):
                        bad = int(np.nonzero(wb != gb)[0][0])
                        self.bridge_mismatch += 1
                        ev = {'tensor': name, 'layer': int(layer),
                              'position': int(position), 'index': bad,
                              'expected_hex': '0x%04x' % int(wb[bad]),
                              'actual_hex': '0x%04x' % int(gb[bad]),
                              'n_diff': int((wb != gb).sum()),
                              'qkv_sha16': __import__('hashlib').sha256(
                                  np.ascontiguousarray(qkv).tobytes()).hexdigest()[:16],
                              'cos_sha16': __import__('hashlib').sha256(
                                  cos.tobytes()).hexdigest()[:16],
                              'sin_sha16': __import__('hashlib').sha256(
                                  sin.tobytes()).hexdigest()[:16]}
                        self.bridge_errors.append(ev)
                        self._write_bridge_ledger(final=False)
                        reject(RK_E_NUMERIC_CONTRACT,
                               'bridge bit mismatch: ' + name,
                               stage='smollm',
                               actual=[layer, position, bad,
                                       ev['expected_hex'], ev['actual_hex']])
                    self.bridge_cmp += 1
                if rt2.length(layer) != position + 1:
                    reject(RK_E_INVALID, 'mirror cache did not grow by one',
                           stage='smollm', actual=rt2.length(layer))
                # Debug-only read-only dump: compare valid KV content, not just length.
                if (position + 1) in self.bridge_kv_at:
                    ka, va = self._attn_runtime.caches[layer].dump(0, position + 1)
                    kb, vb = rt2.caches[layer].dump(0, position + 1)
                else:
                    ka = va = kb = vb = None
                for name, actual_kv, reference_kv in (
                        () if ka is None else (('kv_k', ka, kb), ('kv_v', va, vb))):
                    self.bridge_expected += 1
                    actual_bits = actual_kv.view(np.uint16)
                    reference_bits = reference_kv.view(np.uint16)
                    if not np.array_equal(actual_bits, reference_bits):
                        bad = int(np.nonzero(actual_bits.reshape(-1) !=
                                             reference_bits.reshape(-1))[0][0])
                        self.bridge_mismatch += 1
                        self.bridge_errors.append(
                            {'tensor': name, 'layer': int(layer),
                             'position': int(position), 'index': bad,
                             'expected_hex': '0x%04x' % int(
                                 actual_bits.reshape(-1)[bad]),
                             'actual_hex': '0x%04x' % int(
                                 reference_bits.reshape(-1)[bad])})
                        self._write_bridge_ledger(final=False)
                        reject(RK_E_NUMERIC_CONTRACT,
                               'bridge ' + name + ' content mismatch',
                               stage='smollm', actual=[layer, position, bad])
                    self.bridge_cmp += 1
                # the appended entry must be exactly the rotated K and the raw V
                want_k = np.ascontiguousarray(ref_k[0][:, None, :],
                                              dtype=np.float16).reshape(-1)
                want_v = np.ascontiguousarray(ref_v[0][:, None, :],
                                              dtype=np.float16).reshape(-1)
                for name, want, got in (
                        () if ka is None else
                        (('new_k', want_k, ka[:, -1, :].reshape(-1)),
                         ('new_v', want_v, va[:, -1, :].reshape(-1)))):
                    self.bridge_expected += 1
                    if not np.array_equal(want.view(np.uint16), got.view(np.uint16)):
                        self.bridge_mismatch += 1
                        self.bridge_errors.append({'tensor': name, 'layer': int(layer),
                                                   'position': int(position)})
                        self._write_bridge_ledger(final=False)
                        reject(RK_E_NUMERIC_CONTRACT,
                               'bridge appended K/V differs from the expected input',
                               stage='smollm', actual=[layer, position, name])
                    self.bridge_cmp += 1
                if (self._attn_runtime.length(layer) != position + 1
                        or rt2.length(layer) != position + 1):
                    reject(RK_E_INVALID, 'dump changed the cache length',
                           stage='smollm')
        else:
            t0 = time.perf_counter() if (self.profile or _gt) else 0.0
            _t_act = time.perf_counter() if self.act_timer else 0.0
            q, k, v = self._split_qkv(qkv)
            if self.profile:
                self._profile_add(
                    "layer.qkv_split", (time.perf_counter() - t0) * 1e6)
            if _gt:
                self._gt("host.split", (time.perf_counter() - t0) * 1e6)
                self._gt("host.split.calls", 1.0)
            t0 = time.perf_counter() if (self.profile or _gt) else 0.0
            if self.dump_qk_dir and layer == 0 and self._qk_dumped < 8 and self._in_decode:
                self._qk_dumped += 1
                np.save(self.dump_qk_dir + '/q-' + str(int(position)) + '.npy', q)
                np.save(self.dump_qk_dir + '/k-' + str(int(position)) + '.npy', k)
                with open(self.dump_qk_dir + '/positions.txt', 'a') as fh:
                    fh.write(str(int(position)) + chr(10))
            if self.rope_qk_mode:
                q, k = self._rope_qk(q, k, pos)
            else:
                q, k = self._rope(q, pos), self._rope(k, pos)
            if self.profile:
                self._profile_add(
                    "layer.rope", (time.perf_counter() - t0) * 1e6)
            if _gt:
                self._gt("host.rope", (time.perf_counter() - t0) * 1e6)
                self._gt("host.rope.calls", 2.0)
            if _gt:
                _t_attn0 = time.perf_counter()
            if self.attention_backend == "stable_native":
                # decode_step appends this token's K/V into the native cache, so the
                # Host KV image of the old path is neither built nor uploaded here.
                attn = self._stable_decode_attention(layer, q, k, v, position)
                if self.act_timer:
                    self.act_us += (time.perf_counter() - _t_act) * 1e6
                    self.act_calls += 1
            else:
                t0 = time.perf_counter() if self.profile else 0.0
                self._append_kv(layer, k, v, position)
                if self.profile:
                    self._profile_add(
                        "layer.kv_append", (time.perf_counter() - t0) * 1e6)
                per = c.num_attention_heads // c.num_key_value_heads
                # Decode calls one QK/PV plan per KV group.  The plan has three rows
                # (the query heads sharing that KV head); softmax sees one valid
                # length per row.
                valid_lengths = np.full(per, position + 1, dtype=np.int32)
                attn = self._attention(layer, q, k, v, tokens=1,
                                       profile=DECODE, start=position,
                                       valid_lengths=valid_lengths)
            if _gt:
                self._gt("attn.total", (time.perf_counter() - _t_attn0) * 1e6)
                self._gt("attn.calls", 1.0)
            t0 = time.perf_counter() if self.profile else 0.0
        if (layer == self.layer_indices[0]
                and self.attention_backend == 'stable_native'):
            self._attn_strict_check()
        o = self._run_plan(f"layer.{layer}.o.{DECODE}", [attn])[0]
        if self.o_check_modes:
            # Fail closed: every planned (layer, mode) comparison must exist and
            # must be bit-identical; no silent skipping.
            for mode in self.o_check_modes:
                alt = self._o_alt.get((layer, mode))
                if alt is None:
                    self.o_check_errors.append(
                        'missing alt handle layer=%d mode=%d' % (layer, mode))
                    reject(RK_E_UNSUPPORTED,
                           'O n_tile check has no handle for this layer/mode',
                           stage='smollm', actual=[layer, mode])
                buf = np.empty((1, int(alt.N)), dtype=np.float16)
                alt.run_into([attn], [buf])
                self.o_check_expected += 1
                if not np.array_equal(o.view(np.uint16), buf.view(np.uint16)):
                    d = float(np.abs(o.astype(np.float32) -
                                    buf.astype(np.float32)).max())
                    self.o_check_mismatch += 1
                    self.o_check_maxdiff = max(self.o_check_maxdiff, d)
                    reject(RK_E_NUMERIC_CONTRACT,
                           'O n_tile check found a bit difference',
                           stage='smollm',
                           actual=[layer, self._min_step, mode, d])
                self.o_check_done += 1
            self.o_check_steps += 1
        if self.profile:
            self._profile_add(
                "layer.o_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if (self.profile or _gt) else 0.0
        x, h2 = self._add_then_norm(x, o, f"layer.{layer}.post_norm")
        if self.profile:
            self._profile_add(
                "layer.norm_post", (time.perf_counter() - t0) * 1e6)
        if _gt:
            # Fused residual+post-norm on the decode path (addnorm auto <= 2 rows)
            self._gt("host.resid_norm_fused", (time.perf_counter() - t0) * 1e6)
            self._gt("host.resid_norm_fused.calls", 1.0)
        t0 = time.perf_counter() if self.profile else 0.0
        gate_up = self._run_plan(
            f"layer.{layer}.gate_up.{DECODE}", [h2])[0]
        if self.profile:
            self._profile_add(
                "layer.gate_up_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if (self.profile or _gt) else 0.0
        act = self._swiglu(gate_up)
        if self.profile:
            self._profile_add(
                "layer.swiglu", (time.perf_counter() - t0) * 1e6)
        if _gt:
            self._gt("host.swiglu", (time.perf_counter() - t0) * 1e6)
            self._gt("host.swiglu.calls", 1.0)
        t0 = time.perf_counter() if self.profile else 0.0
        down = self._run_plan(f"layer.{layer}.down.{DECODE}", [act])[0]
        if self.profile:
            self._profile_add(
                "layer.down_plan", (time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter() if (self.profile or _gt) else 0.0
        next_norm = None
        if (self._in_decode and self.fuse_decode_ffn_norm
                and np.shape(x) == (1, 576) and next_layer is not None):
            result, h_next = self._prefill_add_rmsnorm_native(
                x, down, f"layer.{next_layer}.input_norm")
            next_norm = h_next
            self.fuse_decode_ffn_norm_calls += 1
        else:
            result = self._add(x, down)
        if self.profile:
            self._profile_add(
                "layer.residual_ffn", (time.perf_counter() - t0) * 1e6)
        if _gt:
            self._gt("host.residual", (time.perf_counter() - t0) * 1e6)
            self._gt("host.residual.calls", 1.0)
        return result, next_norm

    # ------------------------------------------------------------------
    # Public request API
    # ------------------------------------------------------------------
    def reset(self) -> None:
        # Clear host state and every initialized native persistent destination.
        # The next decode would also overwrite the complete configured capacity,
        # but an explicit clear makes reset semantics independent of that
        # initialization shortcut and prevents stale bytes from a prior request
        # from being observable if capacity/layout paths diverge later.
        for (layer, group), ready in list(self._kv_state_ready.items()):
            if not ready:
                continue
            for kind in ("qk", "pv"):
                call = self._kv_state(kind, layer, group)
                action_id = self._persistent_action_ids[(kind, layer, group)]
                t0 = time.perf_counter()
                call.clear_upload_destination(action_id)
                elapsed = (time.perf_counter() - t0) * 1e6
                self.stats.kv_state_clear_calls += 1
                self.stats.kv_state_clear_bytes += int(
                    call.plan.views[next(
                        a for a in call.plan.actions
                        if a.id == action_id).outputs[0]].tensor.bytes)
                self.stats.kv_state_clear_us += elapsed
            self._kv_state_ready[(layer, group)] = False
        if self._attn_runtime is not None:
            t0 = time.perf_counter()
            self._attn_runtime.reset()
            elapsed = (time.perf_counter() - t0) * 1e6
            self.stats.kv_state_clear_calls += len(self._attn_runtime.caches)
            self.stats.kv_state_clear_us += elapsed
        self.k_cache.fill(0)
        self.v_cache.fill(0)
        self.valid_len = 0
        self.reset_count += 1

    def _ensure_capacity(self, needed: int) -> None:
        if needed < 0 or needed > self.capacity:
            reject(RK_E_SHAPE,
                   "request exceeds persistent KV cache capacity",
                   stage="smollm", actual=needed, required=f"<= {self.capacity}")

    def prefill(self, token_ids: list[int] | np.ndarray, *,
                return_all_logits: bool = False) -> dict[str, Any]:
        if self.valid_len != 0:
            reject(RK_E_INVALID,
                   "prefill requires a reset request; call reset() first",
                   stage="smollm", actual=self.valid_len)
        ids = np.ascontiguousarray(token_ids, dtype=np.int32)
        if ids.ndim != 1 or ids.size < 1:
            reject(RK_E_SHAPE, "prefill token_ids must be a non-empty vector",
                   stage="smollm")
        self._ensure_capacity(int(ids.size))
        self.active_bucket = self._bucket_for(int(ids.size))
        if self.min_trace is not None:
            self._min_step = -1
        # Grouped cumulative timers (decode only).  Plain float accumulation in a
        # flat dict: no per-call dicts, no formatting, no per-call list growth.
        self.group_trace: dict[str, float] | None = (
            {} if os.environ.get("SMOLLM_GROUP_TRACE", "0") == "1" else None)
        self._in_decode = False
        t0 = time.perf_counter()
        if ids.size == 1:
            x = self._embed(ids, bucket=1)
            for layer in self.layer_indices:
                x, _ = self._layer_decode(layer, x, position=0)
            self.valid_len = 1
            normed = self._norm(x, "norm")
            shards = [self._run_plan(
                f"lm_head.decode.{j:02d}", [normed])[0]
                for j in range(int(self.manifest["lm_head_shards"]))]
            logits = self._concat_logits(shards, rows=1)
            all_logits = logits if return_all_logits else None
        else:
            t_top = time.perf_counter() if self.profile else 0.0
            x = self._embed(ids, bucket=self.active_bucket)
            if self.profile:
                self._profile_add("top.embed", (time.perf_counter() - t_top) * 1e6)
            input_norm = None
            for layer_offset, layer in enumerate(self.layer_indices):
                t_layer = time.perf_counter() if self.profile else 0.0
                next_layer = (self.layer_indices[layer_offset + 1]
                              if layer_offset + 1 < len(self.layer_indices)
                              else None)
                x, input_norm = self._layer_prefill(
                    layer, x, int(ids.size),
                    input_norm=input_norm, next_layer=next_layer)
                if self.profile:
                    self._profile_add(
                        "top.layer_total", (time.perf_counter() - t_layer) * 1e6)
            self.valid_len = int(ids.size)
            t_top = time.perf_counter() if self.profile else 0.0
            # Generation only needs the last real token's logits: norm just that
            # row instead of the whole bucket.  `x[tokens-1:tokens]` (not x[-1:])
            # because trailing rows are bucket padding.  Full-logits and capture
            # modes keep the original whole-matrix path.
            trim_final_norm = (self.final_norm_trim and not return_all_logits
                               and self.capture_layers is None)
            if trim_final_norm:
                normed = self._norm(x[ids.size - 1:ids.size], "norm")
            else:
                normed = self._norm(x, "norm")
            if self.profile:
                self._profile_add("top.final_norm", (time.perf_counter() - t_top) * 1e6)
            if self.capture_layers is not None:
                self.captured["final_norm"] = normed[:ids.size].copy()
            if return_all_logits:
                t_lm = time.perf_counter() if self.profile else 0.0
                shards = [self._run_plan(
                    f"lm_head.prefill.{j:02d}", [normed])[0]
                    for j in range(int(self.manifest["lm_head_shards"]))]
                if self.profile:
                    self._profile_add(
                        "top.lm_head_total", (time.perf_counter() - t_lm) * 1e6)
                t_top = time.perf_counter() if self.profile else 0.0
                all_logits = self._concat_logits(
                    shards, rows=self.active_bucket)
                if self.profile:
                    self._profile_add(
                        "top.concat", (time.perf_counter() - t_top) * 1e6)
                logits = all_logits[ids.size - 1:ids.size]
            else:
                t_lm = time.perf_counter() if self.profile else 0.0
                # normed already holds exactly one row when trimmed
                last = (normed if trim_final_norm else
                        np.ascontiguousarray(normed[ids.size - 1:ids.size]))
                if self._lm_head_batch is not None:
                    # Same one-row logits, one typed batch submit instead of 12
                    # shard calls.  `return_all_logits` above keeps the sharded
                    # reference path untouched.
                    logits = self._lm_head_logits_batched(last)
                    if self.lm_head_batch_verify:
                        single = self._concat_logits(
                            [self._run_plan(f"lm_head.decode.{j:02d}", [last])[0]
                             for j in range(int(self.manifest["lm_head_shards"]))],
                            rows=1)
                        diff = float(np.abs(single.astype(np.float32) -
                                            logits.astype(np.float32)).max())
                        self.batch_verify_steps += 1
                        self.batch_verify_max_abs = max(
                            self.batch_verify_max_abs, diff)
                        if not np.array_equal(single, logits):
                            self.batch_verify_mismatches += 1
                else:
                    shards = [self._run_plan(
                        f"lm_head.decode.{j:02d}", [last])[0]
                        for j in range(int(self.manifest["lm_head_shards"]))]
                    logits = self._concat_logits(shards, rows=1)
                if self.profile:
                    self._profile_add(
                        "top.lm_head_total", (time.perf_counter() - t_lm) * 1e6)
                t_top = time.perf_counter() if self.profile else 0.0
                if self.profile:
                    self._profile_add(
                        "top.concat", (time.perf_counter() - t_top) * 1e6)
                all_logits = None
        elapsed_us = (time.perf_counter() - t0) * 1e6
        return {"logits": logits, "all_logits": all_logits,
                "valid_len": self.valid_len, "elapsed_us": elapsed_us}

    def decode_one(self, token_id: int) -> dict[str, Any]:
        if not 0 <= int(token_id) < self.config.vocab_size:
            reject(RK_E_SHAPE, "decode token id is outside vocabulary",
                   stage="smollm", actual=int(token_id))
        self._ensure_capacity(self.valid_len + 1)
        if self.valid_len >= self.capacity:
            reject(RK_E_SHAPE, "decode would exceed persistent KV cache capacity",
                   stage="smollm", actual=self.valid_len + 1,
                   required=f"<= {self.capacity}")
        t0 = time.perf_counter()
        self._in_decode = True
        if self.mm_stage is not None:
            self.mm_profile.delta()   # advance the baseline past prefill
        if self.min_trace is not None:
            self._min_step += 1
        t_embed = time.perf_counter() if self.profile else 0.0
        x = self._embed(np.asarray([int(token_id)], dtype=np.int32), bucket=1)
        if self.profile:
            self._profile_add(
                "top.embed", (time.perf_counter() - t_embed) * 1e6)
        input_norm = None
        for layer_offset, layer in enumerate(self.layer_indices):
            t_layer = time.perf_counter() if self.profile else 0.0
            next_layer = (self.layer_indices[layer_offset + 1]
                          if layer_offset + 1 < len(self.layer_indices) else None)
            x, input_norm = self._layer_decode(
                layer, x, position=self.valid_len,
                input_norm=input_norm, next_layer=next_layer)
            if self.profile:
                self._profile_add(
                    "top.layer_total", (time.perf_counter() - t_layer) * 1e6)
        self.valid_len += 1
        t_norm = time.perf_counter() if self.profile else 0.0
        normed = self._norm(x, "norm")
        if self.profile:
            self._profile_add(
                "top.final_norm", (time.perf_counter() - t_norm) * 1e6)
        t_lm = time.perf_counter() if self.profile else 0.0
        if self._lm_head_batch is not None:
            logits = self._lm_head_logits_batched(normed)
            if self.lm_head_batch_verify:
                single = self._concat_logits(
                    [self._run_plan(f"lm_head.decode.{j:02d}", [normed])[0]
                     for j in range(int(self.manifest["lm_head_shards"]))], rows=1)
                diff = float(np.abs(single.astype(np.float32) -
                                    logits.astype(np.float32)).max())
                self.batch_verify_steps += 1
                self.batch_verify_max_abs = max(self.batch_verify_max_abs, diff)
                if not np.array_equal(single, logits):
                    self.batch_verify_mismatches += 1
            concat_done = True
        else:
            shards = [self._run_plan(f"lm_head.decode.{j:02d}", [normed])[0]
                      for j in range(int(self.manifest["lm_head_shards"]))]
            concat_done = False
        if self.profile:
            self._profile_add(
                "top.lm_head_total", (time.perf_counter() - t_lm) * 1e6)
        t_concat = time.perf_counter() if self.profile else 0.0
        if not concat_done:
            logits = self._concat_logits(shards, rows=1)
        if self.profile:
            self._profile_add(
                "top.concat", (time.perf_counter() - t_concat) * 1e6)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        self._in_decode = False
        if self.group_trace is not None:
            g = self.group_trace
            g["step.us"] = g.get("step.us", 0.0) + elapsed_us
            g["step.count"] = g.get("step.count", 0.0) + 1.0
        if self.min_trace is not None:
            self.min_trace.append(("step", self._min_step, "decode", "step",
                                   round(elapsed_us, 3)))
        return {"logits": logits, "valid_len": self.valid_len,
                "elapsed_us": elapsed_us}

    def capture_prefill(self, token_ids: list[int] | np.ndarray, *,
                        layers: tuple[int, ...],
                        return_all_logits: bool = True) -> dict[str, Any]:
        """Diagnostic prefill that retains selected intermediate tensors.

        The captured values are FP16 exactly as consumed/produced at the Host
        boundary.  This path is never used by the production generation loop.
        """
        self.reset()
        self.captured = {}
        self.capture_layers = set(int(v) for v in layers)
        try:
            result = self.prefill(token_ids,
                                  return_all_logits=return_all_logits)
        finally:
            self.capture_layers = None
        result["captured"] = {
            name: np.ascontiguousarray(value)
            for name, value in sorted(self.captured.items())}
        return result

    def teacher_forcing_logits(self, token_ids: list[int] | np.ndarray
                               ) -> dict[str, Any]:
        """Run one fresh request and return logits for every supplied position."""
        self.reset()
        result = self.prefill(token_ids, return_all_logits=True)
        if result["all_logits"] is None:
            reject(RK_E_INVALID, "teacher forcing requires a multi-token prefix",
                   stage="smollm")
        n = len(token_ids)
        return {"logits": result["all_logits"][:n],
                "valid_len": self.valid_len,
                "elapsed_us": result["elapsed_us"]}

    def _stats_snapshot(self) -> dict[str, float | int]:
        return {name: getattr(self.stats, name) for name in _STAGE_STAT_FIELDS}

    @staticmethod
    def _stats_delta(before: dict[str, float | int],
                     after: dict[str, float | int]) -> dict[str, float | int]:
        return {name: after[name] - before[name] for name in _STAGE_STAT_FIELDS}

    @staticmethod
    def _stats_sum(rows: list[dict[str, float | int]]
                   ) -> dict[str, float | int]:
        out: dict[str, float | int] = {}
        for name in _STAGE_STAT_FIELDS:
            values = [row[name] for row in rows]
            out[name] = sum(values) if values else 0
        return out

    def _reset_o_check_ledger(self) -> None:
        self.o_check_expected = 0
        self.o_check_done = 0
        self.o_check_steps = 0
        self.o_check_mismatch = 0
        self.o_check_maxdiff = 0.0
        self.o_check_errors = []
        self.o_check_generations += 1

    def generate(self, token_ids: list[int] | np.ndarray, *,
                 max_new_tokens: int, return_all_logits: bool = False,
                 stop_on_eos: bool = True,
                 suppress_eos_logits: bool = False,
                 record_token_events: bool = False) -> GenerationResult:
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            reject(RK_E_INVALID, "max_new_tokens must be >= 1", stage="smollm")
        ids = [int(v) for v in np.asarray(token_ids).reshape(-1)]
        self._ensure_capacity(len(ids) + max_new_tokens)
        self._profile_reset()
        wall_t0 = time.perf_counter()
        token_available_us: list[float] = []
        stop_check_done_us: float | None = None
        events: dict[str, Any] = {
            "clock": "time.perf_counter",
            "request_start_us": 0.0,
            "token_available_us": token_available_us,
            "decode_forward_event_count": 0,
        } if record_token_events else {}
        eos_policy = {
            "eos_token_id": int(self.config.eos_token_id),
            "suppress_eos_logits": bool(suppress_eos_logits),
            "stop_on_eos": bool(stop_on_eos),
            "suppression": ("force_eos_logit_to_neg_inf_before_greedy"
                            if suppress_eos_logits else "none"),
        }

        reset_before = self._stats_snapshot()
        reset_t0 = time.perf_counter()
        self.reset()
        reset_us = (time.perf_counter() - reset_t0) * 1e6
        reset_stats = self._stats_delta(reset_before, self._stats_snapshot())
        if record_token_events:
            events["reset_done_us"] = (time.perf_counter() - wall_t0) * 1e6

        prefill_before = self._stats_snapshot()
        prompt = self.prefill(ids, return_all_logits=return_all_logits)
        prefill_stats = self._stats_delta(prefill_before,
                                          self._stats_snapshot())
        prefill_profile = None
        if self.profile and self.profile_scope == "split":
            # Reset + prefill are one phase (they are what TTFT contains); the
            # decode loop is profiled separately so the two never mix.
            prefill_profile = self._profile_report(
                decode_wall_us=(time.perf_counter() - wall_t0) * 1e6,
                decode_forwards=0, scope="prefill")
            self._profile_reset()
        if record_token_events:
            events["prefill_done_us"] = (time.perf_counter() - wall_t0) * 1e6

        generated: list[int] = []
        steps: list[dict[str, Any]] = []
        decode_rows: list[dict[str, float | int]] = []
        sample_rows: list[dict[str, float | int]] = []
        t_decode = 0.0
        sampling_us = 0.0
        first_sample_us = 0.0
        current_logits = prompt["logits"]
        stopped_by_eos = False
        stop_reason = "max_new_tokens"
        for step_index in range(max_new_tokens):
            sample_before = self._stats_snapshot()
            sample_t0 = time.perf_counter()
            sample_logits = current_logits
            if suppress_eos_logits:
                sample_logits = np.array(current_logits, copy=True)
                sample_logits[:, int(self.config.eos_token_id)] = -np.inf
            token = int(self._act(
                "smollm.greedy_sample.v1", {"logits": sample_logits},
                {"vocab_size": self.config.vocab_size})["token_ids"][0])
            sample_us = (time.perf_counter() - sample_t0) * 1e6
            if record_token_events:
                token_available_us.append((time.perf_counter() - wall_t0) * 1e6)
            sampling_us += sample_us
            if step_index == 0:
                first_sample_us = sample_us
            sample_rows.append(self._stats_delta(
                sample_before, self._stats_snapshot()))
            generated.append(token)
            if stop_on_eos and token == self.config.eos_token_id:
                stopped_by_eos = True
                stop_reason = "eos"
                if record_token_events:
                    stop_check_done_us = (time.perf_counter() - wall_t0) * 1e6
                break
            if len(ids) + len(generated) >= self.capacity:
                stop_reason = "capacity"
                if record_token_events:
                    stop_check_done_us = (time.perf_counter() - wall_t0) * 1e6
                break
            # The final sampled token has no consumer.  Do not execute an
            # extra decode forward merely to produce an unused logits row.
            if step_index + 1 >= max_new_tokens:
                stop_reason = "max_new_tokens"
                if record_token_events:
                    stop_check_done_us = (time.perf_counter() - wall_t0) * 1e6
                break
            decode_before = self._stats_snapshot()
            decode_t0 = time.perf_counter()
            step = self.decode_one(token)
            step_us = (time.perf_counter() - decode_t0) * 1e6
            decode_rows.append(self._stats_delta(
                decode_before, self._stats_snapshot()))
            t_decode += step_us
            steps.append({"token_id": token,
                          "step_index": step_index,
                          "valid_len": step["valid_len"],
                          "wall_us": float(step_us),
                          "elapsed_us": float(step_us),
                          "stats_delta": decode_rows[-1]})
            current_logits = step["logits"]
        output_tokens = len(generated)
        decode_forwards = len(decode_rows)
        if decode_forwards != max(0, output_tokens - 1):
            reject(RK_E_INVALID,
                   "generation forward count does not match output tokens",
                   stage="smollm",
                   actual={"output_tokens": output_tokens,
                           "decode_forwards": decode_forwards})
        wall_us = (time.perf_counter() - wall_t0) * 1e6
        if record_token_events:
            if stop_check_done_us is None:
                stop_check_done_us = (time.perf_counter() - wall_t0) * 1e6
            intervals = [token_available_us[i + 1] - token_available_us[i]
                         for i in range(len(token_available_us) - 1)]
            tail_us = wall_us - token_available_us[-1] if token_available_us else None
            events.update({
                "stop_check_done_us": stop_check_done_us,
                "run_return_us": wall_us,
                "decode_interval_us": intervals,
                "decode_forward_event_count": len(intervals),
                "decode_event_sum_us": sum(intervals),
                "tail_after_last_token_us": tail_us,
                "closure_residual_us": (
                    wall_us - (token_available_us[0] + sum(intervals) + tail_us)
                    if token_available_us else None),
                "expected_output_tokens": int(max_new_tokens),
                "output_tokens": int(len(generated)),
                "expected_decode_forwards": int(max(0, max_new_tokens - 1)),
                "decode_forwards": int(len(decode_rows)),
            })
        decode_stats = self._stats_sum(decode_rows)
        sampling_stats = self._stats_sum(sample_rows)
        accounted = reset_us + float(prompt["elapsed_us"]) + sampling_us + \
            t_decode
        stages = {
            "reset": {"wall_us": reset_us, "stats_delta": reset_stats},
            "prefill": {"wall_us": float(prompt["elapsed_us"]),
                        "stats_delta": prefill_stats},
            "sampling": {"wall_us": sampling_us,
                         "calls": len(sample_rows),
                         "stats_delta": sampling_stats},
            "decode": {"wall_us": t_decode,
                       "forward_count": decode_forwards,
                       "stats_delta": decode_stats},
            "generate_overhead_us": max(0.0, wall_us - accounted),
            "generate_wall_us": wall_us,
        }
        return GenerationResult(
            prompt_ids=ids, generated_ids=generated,
            stopped_by_eos=stopped_by_eos, stop_reason=stop_reason,
            prefill_us=float(prompt["elapsed_us"]), decode_us=t_decode,
            steps=steps, reset_us=reset_us, sampling_us=sampling_us,
            first_sample_us=first_sample_us,
            ttft_us=reset_us + float(prompt["elapsed_us"]) + first_sample_us,
            generate_wall_us=wall_us,
            decode_forwards=decode_forwards, output_tokens=output_tokens,
            stages=stages,
            events=events,
            eos_policy=eos_policy,
            profile_prefill=prefill_profile,
            profile=self._profile_report(
                decode_wall_us=t_decode, decode_forwards=decode_forwards))

    def close(self, *, ignore_errors: bool = False) -> None:
        if self._closed:
            return
        errors: list[BaseException] = []
        try:
            self._shutdown_row_pool()
        except BaseException as exc:
            errors.append(exc)
        if self._attn_runtime is not None:
            try:
                self._attn_runtime.free()
            except BaseException as exc:
                errors.append(exc)
            self._attn_runtime = None
        for key, call in reversed(list(self._calls.items())):
            try:
                call.close()
            except BaseException as exc:
                errors.append(exc)
        self._calls.clear()
        if errors and not ignore_errors:
            raise errors[0]
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self.close(ignore_errors=exc is not None)
        except BaseException as cleanup:
            if exc is not None:
                exc.add_note("SmolLM2Runner cleanup also failed: " +
                             repr(cleanup))
                return False
            raise
        return False
