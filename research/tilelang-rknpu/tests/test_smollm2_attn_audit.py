"""Attention execution-audit contract (strict/non-strict, phase freshness)."""
import unittest
from types import SimpleNamespace

from rknpu_backend.smollm import SmolLM2Runner
from rknpu_backend.errors import BackendError


def _runner(info, strict=True, in_decode=False):
    rt = SimpleNamespace(exec_info=lambda: dict(info))
    ns = SimpleNamespace(_attn_runtime=rt, attn_strict=strict,
                         attn_exec_info=None, attn_exec_problems=None,
                         _in_decode=in_decode)
    fn = SmolLM2Runner._attn_strict_check.__get__(ns)
    return ns, fn


OK_PF = {'available': True, 'rc': 0, 'state': 0, 'phase': 'prefill',
         'rows': 224, 'query_start': 192, 'kv_length': 224,
         'compute_length': 224, 'requested_npu_core_mask': 3,
         'actual_npu_core_mask': 3, 'cores': 2, 'heads_first': 2,
         'tasks': 6, 'matched': True}


class AttnAuditTests(unittest.TestCase):
    def test_clean_prefill_passes_and_is_recorded(self):
        ns, fn = _runner(OK_PF)
        fn()
        self.assertEqual(ns.attn_exec_problems, [])
        self.assertEqual(ns.attn_exec_info['actual_npu_core_mask'], 3)

    def test_mismatch_rejected_strictly(self):
        info = dict(OK_PF, matched=False, actual_npu_core_mask=1)
        ns, fn = _runner(info)
        with self.assertRaises(BackendError):
            fn()

    def test_mismatch_recorded_when_not_strict(self):
        info = dict(OK_PF, matched=False)
        ns, fn = _runner(info, strict=False)
        fn()
        self.assertTrue(ns.attn_exec_problems)

    def test_not_executed_state_is_rejected(self):
        info = dict(OK_PF, rc=-2, state=1, tasks=-1)
        ns, fn = _runner(info)
        with self.assertRaises(BackendError):
            fn()

    def test_unavailable_readback_is_rejected(self):
        ns, fn = _runner({'available': False, 'reason': 'no symbol'})
        with self.assertRaises(BackendError):
            fn()
        ns2, fn2 = _runner({'available': False, 'reason': 'no symbol'},
                           strict=False)
        fn2()
        self.assertTrue(ns2.attn_exec_problems)

    def test_stale_prefill_evidence_rejected_during_decode(self):
        ns, fn = _runner(OK_PF, in_decode=True)
        with self.assertRaises(BackendError):
            fn()
        self.assertTrue(any('stale' in p for p in ns.attn_exec_problems))

    def test_no_task_evidence_rejected(self):
        ns, fn = _runner(dict(OK_PF, tasks=0))
        with self.assertRaises(BackendError):
            fn()
