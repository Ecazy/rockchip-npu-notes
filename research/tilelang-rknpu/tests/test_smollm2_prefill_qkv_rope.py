"""Fallback contract for the fused prefill QKV/RoPE preprocessing.

The switch must never turn an unmet prerequisite into an error: unsupported
geometry, a missing adapter symbol, capture mode, another attention backend or
a disabled prerequisite all keep the original split + RoPE route and leave the
call counter untouched.
"""
from __future__ import annotations

import ctypes
from types import SimpleNamespace
import unittest

import numpy as np

from rknpu_backend.smollm import SmolLM2Runner


class _FakeSymbol:
    """Stand-in for a ctypes function pointer; records calls."""

    def __init__(self, rc=0):
        self.argtypes = None
        self.restype = None
        self.rc = rc
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        return self.rc


def _runner(*, symbol=True, dim=64, qh=9, kvh=3, **overrides):
    sym = _FakeSymbol() if symbol else None
    cdll = SimpleNamespace()
    if sym is not None:
        cdll.smollm_prefill_qkv_rope_f16 = sym
    state = dict(
        prefill_qkv_rope=True, rope_native=True,
        attention_backend="stable_native", prefill_bridge=False,
        capture_layers=None,
        prefill_qkv_rope_calls=0, _prefill_qkv_rope_fn=sym,
        _prefill_qkv_rope_ok=None,
        config=SimpleNamespace(head_dim=dim, num_attention_heads=qh,
                               num_key_value_heads=kvh),
        _attn_runtime=SimpleNamespace(lib=SimpleNamespace(cdll=cdll)),
        lib=None)
    state.update(overrides)
    runner = SimpleNamespace(**state)
    for name in ("_prefill_qkv_rope_dispatch", "_prefill_qkv_rope_eligible",
                 "_probe_prefill_qkv_rope", "_prefill_qkv_rope_native"):
        setattr(runner, name, getattr(SmolLM2Runner, name).__get__(runner))
    runner.symbol = sym
    return runner


def _qkv(rows=4, width=960):
    return np.zeros((rows, width), dtype=np.float16)


class PrefillQkvRopeFallbackTests(unittest.TestCase):
    def test_missing_symbol_falls_back_without_counting(self):
        runner = _runner(symbol=False)
        self.assertFalse(runner._prefill_qkv_rope_dispatch(_qkv()))
        self.assertIs(runner._prefill_qkv_rope_ok, False)   # cached probe
        self.assertEqual(runner.prefill_qkv_rope_calls, 0)

    def test_probe_is_cached_and_not_retried(self):
        runner = _runner(symbol=False)
        runner._prefill_qkv_rope_dispatch(_qkv())
        # Cache hit must not depend on the library still being inspectable.
        runner._attn_runtime = None
        self.assertFalse(runner._prefill_qkv_rope_dispatch(_qkv()))

    def test_non_target_geometry_falls_back(self):
        for dim, qh, kvh in ((128, 9, 3), (64, 12, 4), (64, 9, 1)):
            runner = _runner(dim=dim, qh=qh, kvh=kvh)
            width = (qh + 2 * kvh) * dim
            self.assertFalse(
                runner._prefill_qkv_rope_dispatch(_qkv(width=width)),
                (dim, qh, kvh))
            self.assertEqual(runner.prefill_qkv_rope_calls, 0)

    def test_mismatched_packed_width_falls_back(self):
        runner = _runner()
        for width in (576, 961, 480):
            self.assertFalse(runner._prefill_qkv_rope_dispatch(_qkv(width=width)))
        self.assertFalse(runner._prefill_qkv_rope_dispatch(
            np.zeros((2, 2, 960), dtype=np.float16)))
        self.assertEqual(runner.prefill_qkv_rope_calls, 0)

    def test_capture_mode_and_other_guards_fall_back(self):
        cases = (
            dict(prefill_qkv_rope=False),
            dict(rope_native=False),
            dict(attention_backend="source_mm"),
            dict(attention_backend="tilelang"),
            dict(prefill_bridge=True),
            dict(capture_layers={0, 15, 29}),
        )
        for overrides in cases:
            runner = _runner(**overrides)
            self.assertFalse(runner._prefill_qkv_rope_dispatch(_qkv()), overrides)
            self.assertEqual(runner.prefill_qkv_rope_calls, 0, overrides)
            self.assertEqual(runner.symbol.calls, 0, overrides)

    def test_supported_path_dispatches_and_counts(self):
        runner = _runner()
        self.assertTrue(runner._prefill_qkv_rope_dispatch(_qkv()))
        out = runner._prefill_qkv_rope_native(
            _qkv(), np.zeros((4, 1, 64), dtype=np.float32),
            np.zeros((4, 1, 64), dtype=np.float32))
        self.assertEqual(runner.prefill_qkv_rope_calls, 1)
        self.assertEqual(runner.symbol.calls, 1)
        self.assertEqual([int(o.shape[1]) for o in out], [9, 3, 3])
        self.assertEqual(int(out[0].shape[0]), 4)

    def test_native_failure_after_call_still_rejects(self):
        runner = _runner()
        runner.symbol.rc = -1
        with self.assertRaises(Exception):
            runner._prefill_qkv_rope_native(
                _qkv(), np.zeros((4, 1, 64), dtype=np.float32),
                np.zeros((4, 1, 64), dtype=np.float32))
        self.assertEqual(runner.prefill_qkv_rope_calls, 0)


if __name__ == "__main__":
    unittest.main()
