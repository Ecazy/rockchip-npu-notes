"""Hot-path equivalence for `_run_plan_fast` and the audit-key cache.

`SMOLLM_RUN_PLAN_FAST=1` skips work that depends only on (plan, rows): the
`output_shape` method call, the `key.split()` role parse and the decode-buffer
decision.  These tests pin that the shortcut is *numerically inert* (same bytes,
same call sequence), that it falls back whenever tracing is switched on, and
that the cached `_needs_audit` view cannot go stale.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from rknpu_backend.smollm import SmolLM2Runner


class _Report:
    total_us = 10.0
    submit_count = 1
    task_count = 1


class _Call:
    """Stand-in for a compiled plan: deterministic output, records call sizes."""

    def __init__(self, shape):
        self.shape = shape
        self.calls = []

    def output_shape(self, inputs):
        return self.shape

    def run_into(self, inputs, outputs):
        outputs[0][...] = np.float16(inputs[0].sum())
        self.calls.append(tuple(outputs[0].shape))
        return _Report(), 1.0


def _runner(fast):
    runner = SimpleNamespace(
        profile=False, min_trace=None, call_trace=None, group_trace=None,
        reuse_outputs=False, reuse_outputs_decode=False, _in_decode=True,
        dispatch_strict=False, dispatch_audit={}, dispatch_audit_enabled=True,
        _needs_audit=frozenset(), _audited_pairs=set(), _output_cache={},
        mm_stage=None, _min_step=0, stats=None, stage_stats=False,
        finite_check=False, run_plan_fast=fast, _plan_meta={})
    for name in ('_run_plan', '_run_plan_fast', '_audit_dispatch',
                 '_should_audit', '_profile_add', '_gt'):
        member = getattr(SmolLM2Runner, name)
        setattr(runner, name, member.__get__(runner))
    runner._calls = {'layer.0.qkv.decode': _Call((1, 12))}
    return runner


class RunPlanFastTests(unittest.TestCase):
    def test_fast_path_matches_general_path(self):
        x = np.arange(8, dtype=np.float16).reshape(1, 8)
        gen = _runner(fast=False)
        fast = _runner(fast=True)
        a = SmolLM2Runner._run_plan(gen, 'layer.0.qkv.decode', [x])[0]
        b = SmolLM2Runner._run_plan(fast, 'layer.0.qkv.decode', [x])[0]
        self.assertEqual(a.dtype, np.float16)
        self.assertEqual(b.dtype, np.float16)
        self.assertTrue(np.array_equal(a.view(np.uint16), b.view(np.uint16)))
        self.assertEqual(gen._calls['layer.0.qkv.decode'].calls,
                         fast._calls['layer.0.qkv.decode'].calls)

    def test_fast_path_reruns_shape_when_rows_change(self):
        runner = _runner(fast=True)
        SmolLM2Runner._run_plan(runner, 'layer.0.qkv.decode',
                                [np.zeros((1, 8), dtype=np.float16)])
        self.assertEqual(runner._plan_meta['layer.0.qkv.decode'][1], 1)
        SmolLM2Runner._run_plan(runner, 'layer.0.qkv.decode',
                                [np.zeros((3, 8), dtype=np.float16)])
        self.assertEqual(runner._plan_meta['layer.0.qkv.decode'][1], 3)

    def test_group_trace_stays_on_the_fast_path(self):
        """`GROUP_TRACE` alone must not switch the scheduling path.

        A trace arm that silently used the *general* `_run_plan` would make
        trace-vs-plain premiums (and its alloc/post ledger) measure two changes
        at once, so the fast path owns the trace keys itself.
        """
        runner = _runner(fast=True)
        runner.group_trace = {}
        SmolLM2Runner._run_plan(runner, 'layer.0.qkv.decode',
                                [np.zeros((1, 8), dtype=np.float16)])
        self.assertIn('layer.0.qkv.decode', runner._plan_meta)   # fast path
        for key in ('gemm.outer', 'gemm.calls', 'gemm.post', 'gemm.alloc',
                    'decode.qkv.outer', 'decode.gemm.outer',
                    'decode.gemm.calls', 'decode.gemm.post'):
            self.assertIn(key, runner.group_trace)
        self.assertEqual(runner.group_trace['decode.gemm.calls'], 1.0)
        self.assertEqual(runner.group_trace['gemm.calls'], 1.0)

    def test_profile_falls_back_to_the_general_path(self):
        runner = _runner(fast=True)
        runner.profile = True
        runner._profile_us = {}
        runner._profile_count = {}
        runner._calls['layer.0.qkv.decode'].last_profile = None
        SmolLM2Runner._run_plan(runner, 'layer.0.qkv.decode',
                                [np.zeros((1, 8), dtype=np.float16)])
        self.assertEqual(runner._plan_meta, {})

    def test_needs_audit_cache_is_off_without_the_switch(self):
        runner = SimpleNamespace(_audit_keys={'a', 'b'}, run_plan_fast=False)
        first = SmolLM2Runner._needs_audit.fget(runner)
        self.assertEqual(first, {'a', 'b'})
        self.assertIsInstance(first, set)
        self.assertFalse(hasattr(runner, '_needs_audit_cache'))

    def test_needs_audit_cache_invalidates_on_growth(self):
        runner = SimpleNamespace(_audit_keys={'a', 'b'}, run_plan_fast=True)
        first = SmolLM2Runner._needs_audit.fget(runner)
        self.assertEqual(first, frozenset({'a', 'b'}))
        self.assertIs(SmolLM2Runner._needs_audit.fget(runner), first)
        runner._audit_keys = {'a', 'b', 'c'}
        second = SmolLM2Runner._needs_audit.fget(runner)
        self.assertEqual(second, frozenset({'a', 'b', 'c'}))
        self.assertIsNot(second, first)


if __name__ == '__main__':
    unittest.main()

class DecodeNormAutoScopeTests(unittest.TestCase):
    """`auto` must stay inside the verified backend/geometry/adapter scope."""

    def _runner(self, mode, backend='source_mm', has_symbol=True):
        cdll = SimpleNamespace(**({'smollm_prefill_rmsnorm_f16': object()}
                                  if has_symbol else {}))
        runner = SimpleNamespace(
            decode_norm_mode=mode, gemm_backend=backend,
            _decode_norm_probe=None,
            _attn_runtime=SimpleNamespace(lib=SimpleNamespace(cdll=cdll)),
            lib=None)
        return runner

    def test_auto_enables_only_with_symbol_and_verified_backend(self):
        ready = SmolLM2Runner._decode_norm_native_ready
        self.assertTrue(ready(self._runner('auto')))
        self.assertFalse(ready(self._runner('auto', has_symbol=False)))
        self.assertFalse(ready(self._runner('auto', backend='tilelang')))
        self.assertFalse(ready(self._runner('0')))
        self.assertTrue(ready(self._runner('1', has_symbol=False, backend='tilelang')))

    def test_auto_probe_is_cached(self):
        runner = self._runner('auto')
        ready = SmolLM2Runner._decode_norm_native_ready
        self.assertTrue(ready(runner))
        runner._attn_runtime = SimpleNamespace(lib=SimpleNamespace(
            cdll=SimpleNamespace()))
        self.assertTrue(ready(runner))       # cached: no re-probe per call

class FastPathBoundaryTests(unittest.TestCase):
    """alloc / outer / post must own disjoint, measured intervals."""

    def test_boundaries_are_measured_not_zeroed(self):
        import rknpu_backend.smollm as m
        clock = {'t': 0.0}

        class _Call:
            last_profile = None
            outputs = [SimpleNamespace(shape=(1, 4))]

            def output_shape(self, inputs):
                clock['t'] += 0.002             # buffer/metadata work: 2 ms
                return (1, 4)

            def run_into(self, inputs, outputs):
                clock['t'] += 0.005             # the call itself: 5 ms
                outputs[0][...] = 0
                return _Report(), 5.0

        runner = SimpleNamespace(
            group_trace={}, profile=False, min_trace=None, call_trace=None,
            reuse_outputs=False, reuse_outputs_decode=False, _in_decode=False,
            dispatch_strict=False, dispatch_audit=None, dispatch_audit_enabled=False,
            _needs_audit=frozenset(), _audited_pairs=set(), _output_cache={},
            mm_stage=None, _min_step=0, stats=None, stage_stats=False,
            finite_check=False, run_plan_fast=True, _plan_meta={},
            _calls={'layer.0.qkv.prefill': _Call()})
        for name in ('_run_plan', '_run_plan_fast', '_audit_dispatch',
                     '_should_audit', '_profile_add', '_gt'):
            setattr(runner, name, getattr(SmolLM2Runner, name).__get__(runner))
        old = m.time.perf_counter
        m.time.perf_counter = lambda: clock['t']
        try:
            SmolLM2Runner._run_plan(runner, 'layer.0.qkv.prefill',
                                    [np.zeros((1, 8), dtype=np.float16)])
        finally:
            m.time.perf_counter = old
        g = runner.group_trace
        self.assertAlmostEqual(g['prefill.gemm.alloc'], 2000.0, places=3)
        self.assertAlmostEqual(g['prefill.gemm.outer'], 5000.0, places=3)
        self.assertAlmostEqual(g['prefill.qkv.outer'], 5000.0, places=3)
        self.assertEqual(g['prefill.gemm.calls'], 1.0)
        # nothing is hidden in post when there is no work after the call
        self.assertAlmostEqual(g['prefill.gemm.post'], 0.0, places=3)

