"""Row-parallel native norm kernels and the generic multi-array helper.

`SMOLLM_ROW_PARALLEL=1` must actually take effect on the verified prefill
configuration (native RMSNorm / add+RMSNorm over width 576).  Splitting the row
axis is bit-identical because every row's reduction lives inside its own row.
"""
from __future__ import annotations

import ctypes
import unittest
from types import SimpleNamespace

import numpy as np

from rknpu_backend.smollm import SmolLM2Runner


def _runner(rows=32, parallel=True, threads=4, block=8, min_rows=16):
    """A real runner object with only the row-parallel state populated."""
    runner = SmolLM2Runner.__new__(SmolLM2Runner)
    runner.__dict__.update({
        'row_parallel': parallel, 'row_parallel_threads': threads,
        'row_parallel_block': block, 'row_parallel_min_rows': min_rows,
        '_row_executor': None})
    return runner


class RowChunkTests(unittest.TestCase):
    def test_chunks_follow_threshold_and_block_size(self):
        f = SmolLM2Runner._row_chunks
        self.assertIsNone(f(_runner(rows=8), 8))          # below min_rows
        self.assertIsNone(f(_runner(parallel=False), 32))
        chunks = f(_runner(rows=32), 32)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], 32)
        self.assertEqual(sum(e - s for s, e in chunks), 32)

    def test_row_parallel_passes_every_array(self):
        seen = []

        def fn(a, b):
            seen.append(a.shape[0])
            return (a + b).astype(np.float16)

        runner = _runner(rows=32)
        a = np.ones((32, 4), dtype=np.float16)
        b = np.ones((32, 4), dtype=np.float16)
        out = SmolLM2Runner._row_parallel(runner, fn, a, b)
        self.assertEqual(out.shape, (32, 4))
        self.assertEqual(len(seen), 4)                    # 4 blocks, no TypeError
        self.assertTrue(np.all(out == 2))

    def test_row_parallel_falls_back_without_split(self):
        runner = _runner(rows=4)
        seen = []
        out = SmolLM2Runner._row_parallel(
            runner, lambda x: (seen.append(x.shape[0]) or x),
            np.zeros((4, 4), dtype=np.float16))
        self.assertEqual(seen, [4])                       # single call
        self.assertEqual(out.shape, (4, 4))


class NativeNormChunkTests(unittest.TestCase):
    """The native kernels must be driven per block and stay bit-identical."""

    def _fake_fn(self, calls, rows_expected):
        def fn(src, gamma, rows, n, eps, dst):
            calls.append(int(rows))
            np.copyto(np.ctypeslib.as_array(dst, shape=(rows * n,)).reshape(rows, n),
                      np.ctypeslib.as_array(src, shape=(rows * n,)).reshape(rows, n))
            return 0
        return fn

    def _base_runner(self, rows):
        r = SmolLM2Runner.__new__(SmolLM2Runner)
        r.__dict__.update({
            'row_parallel': True, 'row_parallel_threads': 4,
            'row_parallel_block': 8, 'row_parallel_min_rows': 16,
            '_row_executor': None, 'config': SimpleNamespace(rms_norm_eps=1e-6),
            '_attn_runtime': SimpleNamespace(lib=SimpleNamespace(cdll=SimpleNamespace(
                smollm_prefill_rmsnorm_f16=lambda *a: 0,
                smollm_prefill_add_rmsnorm_f16=lambda *a: 0))),
            'lib': None,
            '_prefill_rmsnorm_fn': None, '_prefill_norm_fn': None,
            '_cached_norm_gamma': {}, 'weights': {}, 'profile': False,
            'stage_stats': False, 'prefill_rmsnorm_calls': 0,
            'prefill_add_rmsnorm_calls': 0, 'stats': None})
        return r

    def test_rmsnorm_native_uses_blocks_and_matches_single_call(self):
        calls = []
        r = self._base_runner(32)
        r.weights['g'] = np.ones(576, dtype=np.float16)
        r._prefill_rmsnorm_fn = self._fake_fn(calls, 32)
        x = np.arange(32 * 576, dtype=np.float16).reshape(32, 576) % 97
        out_par = SmolLM2Runner._prefill_rmsnorm_native(r, x, 'g')
        self.assertEqual(sum(calls), 32)
        self.assertEqual(len(calls), 4)                    # four blocks
        r.row_parallel = False
        r._prefill_rmsnorm_fn = self._fake_fn([], 32)
        out_seq = SmolLM2Runner._prefill_rmsnorm_native(r, x, 'g')
        self.assertTrue(np.array_equal(out_par.view(np.uint16),
                                       out_seq.view(np.uint16)))

    def test_add_rmsnorm_native_uses_blocks(self):
        calls = []
        r = self._base_runner(32)
        r.weights['g'] = np.ones(576, dtype=np.float16)

        def fn(sa, sb, gamma, rows, n, eps, dres, dnorm):
            calls.append(int(rows))
            for dst, src in ((dres, sa), (dnorm, sb)):
                np.copyto(np.ctypeslib.as_array(dst, shape=(rows * n,)).reshape(rows, n),
                          np.ctypeslib.as_array(src, shape=(rows * n,)).reshape(rows, n))
            return 0

        r._prefill_norm_fn = fn
        a = np.ones((32, 576), dtype=np.float16)
        b = np.full((32, 576), 2.0, dtype=np.float16)
        resid, norm = SmolLM2Runner._prefill_add_rmsnorm_native(r, a, b, 'g')
        self.assertEqual(len(calls), 4)
        self.assertEqual(sum(calls), 32)
        self.assertTrue(np.all(resid == 1) and np.all(norm == 2))


class RowPoolLifecycleTests(unittest.TestCase):
    """The cached pool must survive repeated calls and close with the runner."""

    def _runner(self, rows):
        from types import SimpleNamespace
        r = SmolLM2Runner.__new__(SmolLM2Runner)
        r.__dict__.update({
            'row_parallel': True, 'row_parallel_threads': 4,
            'row_parallel_block': 8, 'row_parallel_min_rows': 16,
            '_row_executor': None, 'config': SimpleNamespace(rms_norm_eps=1e-6),
            '_attn_runtime': SimpleNamespace(lib=SimpleNamespace(cdll=SimpleNamespace(
                smollm_prefill_rmsnorm_f16=lambda *a: 0,
                smollm_prefill_add_rmsnorm_f16=lambda *a: 0))),
            'lib': None, '_prefill_rmsnorm_fn': None, '_prefill_norm_fn': None,
            '_cached_norm_gamma': {}, 'weights': {'g': np.ones(576, dtype=np.float16)},
            'profile': False, 'stage_stats': False, 'stats': None,
            'prefill_rmsnorm_calls': 0, 'prefill_add_rmsnorm_calls': 0,
            '_closed': False, '_calls': {}, '_attn_runtime_raw': None})
        return r

    def _install(self, r, rows):
        def fn_rm(src, gamma, nrows, n, eps, dst):
            np.copyto(np.ctypeslib.as_array(dst, shape=(nrows * n,)).reshape(nrows, n),
                      np.ctypeslib.as_array(src, shape=(nrows * n,)).reshape(nrows, n))
            return 0

        def fn_add(a, b, gamma, nrows, n, eps, dres, dnorm):
            for dst, src in ((dres, a), (dnorm, b)):
                np.copyto(np.ctypeslib.as_array(dst, shape=(nrows * n,)).reshape(nrows, n),
                          np.ctypeslib.as_array(src, shape=(nrows * n,)).reshape(nrows, n))
            return 0
        r._prefill_rmsnorm_fn = fn_rm
        r._prefill_norm_fn = fn_add

    def test_repeated_calls_reuse_one_pool(self):
        r = self._runner(32)
        self._install(r, 32)
        x = np.arange(32 * 576, dtype=np.float16).reshape(32, 576) % 53
        b = np.full((32, 576), 3.0, dtype=np.float16)
        first = SmolLM2Runner._prefill_rmsnorm_native(r, x, 'g')
        pool = r._row_executor
        self.assertFalse(pool._shutdown)
        for _ in range(3):
            again = SmolLM2Runner._prefill_rmsnorm_native(r, x, 'g')
            self.assertTrue(np.array_equal(first.view(np.uint16),
                                           again.view(np.uint16)))
        for _ in range(2):
            resid, norm = SmolLM2Runner._prefill_add_rmsnorm_native(r, x, b, 'g')
            self.assertTrue(np.array_equal(norm.view(np.uint16),
                                           b.view(np.uint16)))
        self.assertIs(r._row_executor, pool)      # one pool for the whole runner
        self.assertFalse(pool._shutdown)

    def test_rows_44_and_generic_helper_survive_repeats(self):
        r = self._runner(44)
        self._install(r, 44)
        a = np.ones((44, 576), dtype=np.float16)
        b = np.full((44, 576), 2.0, dtype=np.float16)
        SmolLM2Runner._prefill_rmsnorm_native(r, a, 'g')
        SmolLM2Runner._prefill_add_rmsnorm_native(r, a, b, 'g')
        out1 = SmolLM2Runner._row_parallel(r, lambda x: x + 1, a)
        out2 = SmolLM2Runner._row_parallel(r, lambda x, y: x + y, a, b)
        self.assertTrue(np.all(out1 == 2) and np.all(out2 == 3))

    def test_pool_closes_and_can_be_recreated(self):
        r = self._runner(32)
        self._install(r, 32)
        x = np.ones((32, 576), dtype=np.float16)
        SmolLM2Runner._prefill_rmsnorm_native(r, x, 'g')
        pool = r._row_executor
        SmolLM2Runner._shutdown_row_pool(r)
        self.assertIsNone(r._row_executor)
        self.assertTrue(pool._shutdown)
        # a later call builds a fresh, working pool
        SmolLM2Runner._prefill_rmsnorm_native(r, x, 'g')
        self.assertIsNotNone(r._row_executor)
        self.assertFalse(r._row_executor._shutdown)


if __name__ == '__main__':
    unittest.main()
