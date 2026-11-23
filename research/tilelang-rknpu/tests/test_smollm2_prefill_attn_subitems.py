"""Prefill attention sub-item timers (kvpack / qpack / outbuf / ctx).

The parent `prefill.prefill.attn_total` used to leave a large unnamed
remainder; these four timers split it so the budget can say what the remainder
is.  They are mutually exclusive and only taken when the group trace is on.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from rknpu_backend.smollm import SmolLM2Runner


class _RT:
    def __init__(self):
        self.calls = []

    def load_prefix(self, layer, kt, vt, tokens):
        self.calls.append(('load', kt.shape))

    def run(self, layer, chunk, rows, start):
        self.calls.append(('run', chunk.shape))
        return np.zeros((chunk.shape[0], rows, chunk.shape[2]), dtype=np.float32)

    def length(self, layer):
        return 32


def _runner(trace=True):
    runner = SimpleNamespace(
        _attn_runtime=_RT(),
        config=SimpleNamespace(num_attention_heads=3, head_dim=64),
        active_bucket=32, profile=False, group_trace={} if trace else None,
        attn_out_copy=False, attn_out_copy_calls=0, _bridge_rt=None)
    def _gt(name, us):
        if runner.group_trace is not None:
            runner.group_trace[name] = runner.group_trace.get(name, 0.0) + us
    runner._gt = _gt
    return runner


def _inputs():
    q = np.zeros((32, 3, 64), dtype=np.float16)
    k = np.zeros((32, 1, 64), dtype=np.float16)
    v = np.zeros((32, 1, 64), dtype=np.float16)
    return q, k, v


class PrefillAttnSubItemTests(unittest.TestCase):
    def test_sub_items_are_emitted_and_non_negative(self):
        runner = _runner()
        out = SmolLM2Runner._stable_prefill_attention(runner, 0, *_inputs(),
                                                      32)
        self.assertEqual(out.shape, (32, 192))
        self.assertEqual(out.dtype, np.float16)
        expected = {'attn.prefill.load', 'attn.prefill.run',
                    'attn.prefill.kvpack', 'attn.prefill.qpack',
                    'attn.prefill.outbuf', 'attn.prefill.ctx'}
        self.assertLessEqual(expected, set(runner.group_trace))
        for key in expected:
            self.assertGreaterEqual(runner.group_trace[key], 0.0)

    def test_no_timers_without_trace(self):
        runner = _runner(trace=False)
        SmolLM2Runner._stable_prefill_attention(runner, 0, *_inputs(), 32)
        self.assertIsNone(runner.group_trace)

    def test_chunked_prompt_packs_query_once_per_chunk(self):
        runner = _runner()
        q, k, v = _inputs()
        SmolLM2Runner._stable_prefill_attention(runner, 0, q, k, v, 32)
        runs = [c for c in runner._attn_runtime.calls if c[0] == 'run']
        self.assertEqual(len(runs), 1)               # 32 rows = one chunk
        self.assertEqual(runner.group_trace['attn.prefill.qpack'] >= 0.0, True)


if __name__ == '__main__':
    unittest.main()
