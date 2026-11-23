"""Mask/task pairing and dispatch-audit contract for the decode/prefill recipes.

A core mask is only meaningful when the plan produces more than one task; the
vendored library otherwise collapses `actual` back to 1 (or 3) while still
reporting `set_core_mask_rc = 0`.  These tests pin the fail-closed contract:
the loader rejects mask-only settings and the strict audit rejects a readback it
cannot confirm.
"""
from __future__ import annotations

import ctypes
import inspect
from types import SimpleNamespace
import unittest

import numpy as np

from rknpu_backend.smollm import SmolLM2Runner
from rknpu_backend.errors import BackendError


ROLES_OK = {'qkv': 480, 'gate_up': 1536, 'down': 288, 'o': 288, 'lm_head': 2048}
PREFILL_OK = {'qkv': 320, 'o': 192, 'down': 192, 'gate_up': 1024}


def _fake_info(requested=3, actual=3, known=1, rc=0, split=1, part_k=576,
               info_rc=0):
    """Return a stand-in for call.lib.cdll.smollm_gemm_info."""

    def fn(handle, p_split, p_part, p_req, p_rc, p_known, p_actual,
           p_ab, p_cb, p_ly):
        for ptr, val in ((p_split, split), (p_part, part_k),
                         (p_req, requested), (p_rc, rc), (p_known, known),
                         (p_actual, actual), (p_ab, 0), (p_cb, 0), (p_ly, 0)):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = val
        return info_rc

    return fn


def _runner(**over):
    call = SimpleNamespace(
        lib=SimpleNamespace(cdll=SimpleNamespace(smollm_gemm_info=_fake_info())),
        _handle_for=lambda rows: ctypes.c_void_p(1))
    state = dict(dispatch_strict=True, dispatch_audit={},
                 _audit_keys={'layer.0.down.decode'}, call=call)
    state.update(over)
    runner = SimpleNamespace(**state)
    for name in ('_audit_dispatch', '_needs_audit'):
        member = getattr(SmolLM2Runner, name)
        setattr(runner, name,
                member.__get__(runner) if isinstance(member, type(
                    member).__mro__[0]) or hasattr(member, '__get__') else member)
    return runner


class MaskPairingTests(unittest.TestCase):
    def test_mask_without_recipe_is_rejected(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(3, {}, 0, 0)

    def test_mask_with_partial_recipe_is_rejected(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(3, {'qkv': 480}, 0, 0)

    def test_mask_with_unknown_role_is_rejected(self):
        recipe = dict(ROLES_OK)
        recipe['gateup'] = 1536          # typo, not a real role
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(3, recipe, 0, 0)

    def test_mask_with_non_positive_tile_is_rejected(self):
        recipe = dict(ROLES_OK)
        recipe['o'] = 0
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(3, recipe, 0, 0)

    def test_complete_recipe_is_accepted(self):
        SmolLM2Runner._validate_mask_pairing(3, dict(ROLES_OK), 0, 0)

    def test_prefill_mask_needs_tile(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, {})
        SmolLM2Runner._validate_mask_pairing(0, {}, 7, dict(PREFILL_OK))

    def test_no_mask_needs_nothing(self):
        SmolLM2Runner._validate_mask_pairing(0, {}, 0, 0)


class PrefillRecipeResolutionTests(unittest.TestCase):
    """Legacy down-only vs new four-role recipe: both load, never mixed."""

    def _check(self, args):
        mask, rec, legacy, ignored = SmolLM2Runner._resolve_prefill_recipe(*args)
        roles = tuple(legacy) if (legacy and not ignored) else None
        SmolLM2Runner._validate_mask_pairing(0, {}, mask, rec, roles)
        return mask, rec, ignored

    def test_legacy_only_loads(self):
        mask, rec, ignored = self._check((0, '', 7, 192))
        self.assertEqual(mask, 7)
        self.assertEqual(rec, {'down': 192})
        self.assertFalse(ignored)

    def test_new_only_loads(self):
        mask, rec, ignored = self._check((7, 'qkv:320,o:192,down:192,gate_up:1024', 0, 0))
        self.assertEqual(set(rec), {'qkv', 'o', 'down', 'gate_up'})
        self.assertFalse(ignored)

    def test_both_set_new_wins_and_legacy_reported_ignored(self):
        mask, rec, ignored = self._check(
            (7, 'qkv:320,o:192,down:192,gate_up:1024', 3, 288))
        self.assertEqual(mask, 7)
        self.assertEqual(rec['down'], 192)      # new recipe wins
        self.assertTrue(ignored)

    def test_legacy_bad_n_tile_rejected(self):
        with self.assertRaises(BackendError):
            self._check((0, '', 7, 240))

    def test_nothing_set_is_off(self):
        mask, rec, ignored = self._check((0, '', 0, 0))
        self.assertEqual((mask, rec, ignored), (0, {}, False))


class PrefillSilentFallbackTests(unittest.TestCase):
    """An explicit mask request must never be dropped or swapped silently."""

    def _go(self, *args):
        mask, rec, legacy, ignored = SmolLM2Runner._resolve_prefill_recipe(*args)
        roles = tuple(legacy) if (legacy and not ignored) else None
        SmolLM2Runner._validate_mask_pairing(0, {}, mask, rec, roles)
        return mask, rec, ignored

    def test_new_mask_without_recipe_is_rejected(self):
        with self.assertRaises(BackendError):
            self._go(7, '', 0, 0)

    def test_new_mask_without_recipe_does_not_fall_back_to_legacy(self):
        with self.assertRaises(BackendError):
            self._go(7, '', 3, 192)

    def test_legacy_mask_without_n_tile_is_rejected(self):
        with self.assertRaises(BackendError):
            self._go(0, '', 7, 0)

    def test_legacy_mask_with_negative_n_tile_is_rejected(self):
        with self.assertRaises(BackendError):
            self._go(0, '', 7, -32)

    def test_both_valid_prefers_new_recipe(self):
        mask, rec, ignored = self._go(7, 'qkv:320,o:192,down:192,gate_up:1024',
                                      3, 192)
        self.assertEqual(mask, 7)
        self.assertEqual(rec['down'], 192)
        self.assertTrue(ignored)


class PrefillRecipeTests(unittest.TestCase):
    def test_full_recipe_accepted(self):
        SmolLM2Runner._validate_mask_pairing(0, {}, 7, dict(PREFILL_OK))

    def test_mask_without_recipe_rejected(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, {})

    def test_missing_role_rejected(self):
        recipe = {k: v for k, v in PREFILL_OK.items() if k != 'o'}
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, recipe)

    def test_unknown_role_rejected(self):
        recipe = dict(PREFILL_OK)
        recipe['oops'] = 96
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, recipe)

    def test_n_tile_must_be_multiple_of_32(self):
        recipe = dict(PREFILL_OK)
        recipe['o'] = 300
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, recipe)

    def test_no_prefill_mask_needs_nothing(self):
        SmolLM2Runner._validate_mask_pairing(0, {}, 0, {})


class AuditCacheTests(unittest.TestCase):
    """The readback is verified once per (key, rows) and then reused."""

    def _obj(self, enabled=True):
        o = SimpleNamespace(dispatch_audit_enabled=enabled, dispatch_audit={},
                            _audited_pairs=set())
        o._needs_audit = {'k'}
        return o

    def test_first_dispatch_is_audited(self):
        self.assertTrue(SmolLM2Runner._should_audit(self._obj(), 'k', 1))

    def test_same_key_and_rows_is_reused(self):
        o = self._obj()
        o._audited_pairs.add(('k', 1))
        self.assertFalse(SmolLM2Runner._should_audit(o, 'k', 1))

    def test_new_row_count_is_audited_again(self):
        o = self._obj()
        o._audited_pairs.add(('k', 1))
        self.assertTrue(SmolLM2Runner._should_audit(o, 'k', 32))

    def test_disabled_never_audits(self):
        self.assertFalse(SmolLM2Runner._should_audit(self._obj(False), 'k', 1))


class AuditInitTests(unittest.TestCase):
    """The per-runner audit dict must exist, and a missing dict must not crash."""

    def test_constructor_initialises_audit_dict(self):
        src = inspect.getsource(SmolLM2Runner.__init__)
        self.assertIn('self.dispatch_audit', src)
        self.assertIn('self.dispatch_audit: dict[str, dict] = {}', src)

    def test_should_audit_is_safe_without_dict(self):
        obj = SimpleNamespace(dispatch_audit_enabled=True, _audit_keys={'a'})
        obj._needs_audit = {'a'}
        self.assertFalse(SmolLM2Runner._should_audit(obj, 'a'))

    def test_should_audit_true_when_enabled_and_wired(self):
        obj = SimpleNamespace(dispatch_audit_enabled=True, dispatch_audit={})
        obj._needs_audit = {'a'}
        self.assertTrue(SmolLM2Runner._should_audit(obj, 'a'))

    def test_should_audit_false_when_disabled(self):
        obj = SimpleNamespace(dispatch_audit_enabled=False, dispatch_audit={})
        obj._needs_audit = {'a'}
        self.assertFalse(SmolLM2Runner._should_audit(obj, 'a'))


class AuditSwitchTests(unittest.TestCase):
    """The readback switch may not silently bypass strict mode."""

    def test_audit_off_with_strict_is_rejected(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._resolve_audit_switch('0', '1')

    def test_audit_off_with_non_strict_is_allowed(self):
        self.assertEqual(SmolLM2Runner._resolve_audit_switch('0', '0'),
                         (False, False))

    def test_default_is_audit_on_strict(self):
        self.assertEqual(SmolLM2Runner._resolve_audit_switch('1', '1'),
                         (True, True))


class DispatchAuditTests(unittest.TestCase):
    def _audit(self, **kwargs):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(**kwargs)
        return runner, runner._audit_dispatch('layer.0.down.decode',
                                              runner.call, 1)

    def test_matching_mask_passes(self):
        runner, _ = self._audit(requested=3, actual=3)
        self.assertEqual(runner.dispatch_audit['layer.0.down.decode']
                         [1]['actual_npu_core_mask'], 3)

    def test_mismatch_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=7,
                                                           actual=1)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_unknown_actual_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=3,
                                                           actual=3, known=0)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_failed_query_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(info_rc=-1)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_exception_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call._handle_for = lambda rows: (_ for _ in ()).throw(
            RuntimeError('boom'))
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_failed_set_core_mask_is_rejected(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=3,
                                                           actual=3, rc=-1)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_non_strict_records_without_raising(self):
        runner = _runner(dispatch_strict=False)
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=7,
                                                           actual=1)
        runner._audit_dispatch('layer.0.down.decode', runner.call, 1)
        self.assertEqual(runner.dispatch_audit['layer.0.down.decode']
                         [1]['actual_npu_core_mask'], 1)


class DispatchAuditExportTests(unittest.TestCase):
    """The export must never hide an unverified handle (production summariser)."""

    @staticmethod
    def _export(audit: dict, strict: bool = False) -> dict:
        import importlib.util
        from pathlib import Path
        path = (Path(__file__).resolve().parents[1] / 'tools' / 'run_smollm2.py')
        spec = importlib.util.spec_from_file_location('run_smollm2_mod', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.summarize_dispatch_audit(audit, strict)

    @staticmethod
    def _clean(rows: dict, mask=3) -> dict:
        return {r: {'requested_npu_core_mask': mask,
                    'actual_npu_core_mask': mask, 'set_core_mask_rc': 0}
                for r in rows}

    def test_error_outside_first_two_samples_is_still_exported(self):
        audit = {'a.decode': self._clean([1]),
                 'b.decode': self._clean([1]),
                 'c.decode': {1: {'error': 'RuntimeError: boom'}}}
        out = self._export(audit)
        self.assertEqual(out['handles'], 3)
        self.assertEqual(out['verified'], 2)
        self.assertEqual(out['failed_or_unverified'], 1)
        self.assertTrue(any(k.startswith('c.decode') for k in out['failures']))

    def test_unknown_actual_and_failed_set_are_counted(self):
        audit = {'a.decode': {1: {'requested_npu_core_mask': 3,
                                  'actual_npu_core_mask': None,
                                  'set_core_mask_rc': 0}},
                 'b.decode': {1: {'requested_npu_core_mask': 3,
                                  'actual_npu_core_mask': 3,
                                  'set_core_mask_rc': -1}},
                 'c.decode': {1: {'requested_npu_core_mask': 7,
                                  'actual_npu_core_mask': 1,
                                  'set_core_mask_rc': 0}}}
        out = self._export(audit)
        self.assertEqual(out['failed_or_unverified'], 3)
        self.assertEqual(out['degraded'], 1)
        self.assertEqual(out['verified'], 0)

    def test_rows_do_not_overwrite_each_other(self):
        # same key executed at 32 and 44 rows: both records must survive
        audit = {'layer.0.down.prefill': {32: {'requested_npu_core_mask': 7,
                                               'actual_npu_core_mask': 7,
                                               'set_core_mask_rc': 0},
                                          44: {'requested_npu_core_mask': 7,
                                               'actual_npu_core_mask': 7,
                                               'set_core_mask_rc': 0}}}
        out = self._export(audit)
        self.assertEqual(out['handles'], 2)
        self.assertIn('layer.0.down.prefill@32', out['failures'] or
                      out['sample'] if False else str(out['sample']))
        keys = list(out['sample'])
        self.assertTrue(any(k.endswith('@32') for k in keys))
        self.assertTrue(any(k.endswith('@44') for k in keys))

    def test_clean_audit_reports_no_failures(self):
        out = self._export({'a.decode': self._clean([1])})
        self.assertEqual((out['verified'], out['failed_or_unverified'],
                          out['degraded']), (1, 0, 0))


class AuditFailureNotCachedTests(unittest.TestCase):
    """A failed verification must be retried, never reused."""

    def _runner(self, info):
        call = SimpleNamespace(
            lib=SimpleNamespace(cdll=SimpleNamespace(
                smollm_gemm_info=_fake_info(**info))),
            _handle_for=lambda rows: ctypes.c_void_p(1))
        ns = SimpleNamespace(dispatch_strict=True, dispatch_audit={},
                            _audited_pairs=set(),
                            _audit_keys={'layer.0.down.decode'})
        ns._needs_audit = {'layer.0.down.decode'}
        return ns, call

    def test_failed_readback_is_not_cached(self):
        ns, call = self._runner({'requested': 7, 'actual': 1})
        with self.assertRaises(BackendError):
            SmolLM2Runner._audit_dispatch(ns, 'layer.0.down.decode', call, 1)
        self.assertEqual(ns._audited_pairs, set())
        # a second dispatch must still be audited (and fail again)
        self.assertTrue(SmolLM2Runner._should_audit(ns, 'layer.0.down.decode', 1))
        with self.assertRaises(BackendError):
            SmolLM2Runner._audit_dispatch(ns, 'layer.0.down.decode', call, 1)

    def test_successful_readback_is_cached_per_rows(self):
        ns, call = self._runner({'requested': 3, 'actual': 3})
        SmolLM2Runner._audit_dispatch(ns, 'layer.0.down.decode', call, 1)
        self.assertEqual(ns._audited_pairs, {('layer.0.down.decode', 1)})
        self.assertFalse(SmolLM2Runner._should_audit(ns, 'layer.0.down.decode', 1))
        self.assertTrue(SmolLM2Runner._should_audit(ns, 'layer.0.down.decode', 32))


class PrefillRecipeTests(unittest.TestCase):
    def test_full_recipe_accepted(self):
        SmolLM2Runner._validate_mask_pairing(0, {}, 7, dict(PREFILL_OK))

    def test_mask_without_recipe_rejected(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, {})

    def test_missing_role_rejected(self):
        recipe = {k: v for k, v in PREFILL_OK.items() if k != 'o'}
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, recipe)

    def test_unknown_role_rejected(self):
        recipe = dict(PREFILL_OK)
        recipe['oops'] = 96
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, recipe)

    def test_n_tile_must_be_multiple_of_32(self):
        recipe = dict(PREFILL_OK)
        recipe['o'] = 300
        with self.assertRaises(BackendError):
            SmolLM2Runner._validate_mask_pairing(0, {}, 7, recipe)

    def test_no_prefill_mask_needs_nothing(self):
        SmolLM2Runner._validate_mask_pairing(0, {}, 0, {})


class AuditCacheTests(unittest.TestCase):
    """The readback is verified once per (key, rows) and then reused."""

    def _obj(self, enabled=True):
        o = SimpleNamespace(dispatch_audit_enabled=enabled, dispatch_audit={},
                            _audited_pairs=set())
        o._needs_audit = {'k'}
        return o

    def test_first_dispatch_is_audited(self):
        self.assertTrue(SmolLM2Runner._should_audit(self._obj(), 'k', 1))

    def test_same_key_and_rows_is_reused(self):
        o = self._obj()
        o._audited_pairs.add(('k', 1))
        self.assertFalse(SmolLM2Runner._should_audit(o, 'k', 1))

    def test_new_row_count_is_audited_again(self):
        o = self._obj()
        o._audited_pairs.add(('k', 1))
        self.assertTrue(SmolLM2Runner._should_audit(o, 'k', 32))

    def test_disabled_never_audits(self):
        self.assertFalse(SmolLM2Runner._should_audit(self._obj(False), 'k', 1))


class AuditInitTests(unittest.TestCase):
    """The per-runner audit dict must exist, and a missing dict must not crash."""

    def test_constructor_initialises_audit_dict(self):
        src = inspect.getsource(SmolLM2Runner.__init__)
        self.assertIn('self.dispatch_audit', src)
        self.assertIn('self.dispatch_audit: dict[str, dict] = {}', src)

    def test_should_audit_is_safe_without_dict(self):
        obj = SimpleNamespace(dispatch_audit_enabled=True, _audit_keys={'a'})
        obj._needs_audit = {'a'}
        self.assertFalse(SmolLM2Runner._should_audit(obj, 'a'))

    def test_should_audit_true_when_enabled_and_wired(self):
        obj = SimpleNamespace(dispatch_audit_enabled=True, dispatch_audit={})
        obj._needs_audit = {'a'}
        self.assertTrue(SmolLM2Runner._should_audit(obj, 'a'))

    def test_should_audit_false_when_disabled(self):
        obj = SimpleNamespace(dispatch_audit_enabled=False, dispatch_audit={})
        obj._needs_audit = {'a'}
        self.assertFalse(SmolLM2Runner._should_audit(obj, 'a'))


class AuditSwitchTests(unittest.TestCase):
    """The readback switch may not silently bypass strict mode."""

    def test_audit_off_with_strict_is_rejected(self):
        with self.assertRaises(BackendError):
            SmolLM2Runner._resolve_audit_switch('0', '1')

    def test_audit_off_with_non_strict_is_allowed(self):
        self.assertEqual(SmolLM2Runner._resolve_audit_switch('0', '0'),
                         (False, False))

    def test_default_is_audit_on_strict(self):
        self.assertEqual(SmolLM2Runner._resolve_audit_switch('1', '1'),
                         (True, True))


class DispatchAuditTests(unittest.TestCase):
    def _audit(self, **kwargs):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(**kwargs)
        return runner, runner._audit_dispatch('layer.0.down.decode',
                                              runner.call, 1)

    def test_matching_mask_passes(self):
        runner, _ = self._audit(requested=3, actual=3)
        self.assertEqual(runner.dispatch_audit['layer.0.down.decode'][1]
                         ['actual_npu_core_mask'], 3)

    def test_mismatch_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=7,
                                                           actual=1)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_unknown_actual_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=3,
                                                           actual=3, known=0)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_failed_query_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(info_rc=-1)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_exception_is_rejected_in_strict_mode(self):
        runner = _runner()
        runner.call._handle_for = lambda rows: (_ for _ in ()).throw(
            RuntimeError('boom'))
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_failed_set_core_mask_is_rejected(self):
        runner = _runner()
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=3,
                                                           actual=3, rc=-1)
        with self.assertRaises(BackendError):
            runner._audit_dispatch('layer.0.down.decode', runner.call, 1)

    def test_non_strict_records_without_raising(self):
        runner = _runner(dispatch_strict=False)
        runner.call.lib.cdll.smollm_gemm_info = _fake_info(requested=7,
                                                           actual=1)
        runner._audit_dispatch('layer.0.down.decode', runner.call, 1)
        self.assertEqual(runner.dispatch_audit['layer.0.down.decode'][1]
                         ['actual_npu_core_mask'], 1)


class DispatchAuditExportTests(unittest.TestCase):
    """The export must never hide an unverified handle.

    These tests import the **production** summariser used by run_smollm2.py,
    so a regression that hides a failure breaks them.
    """

    @staticmethod
    def _export(audit: dict, strict: bool = False) -> dict:
        import importlib.util
        from pathlib import Path
        path = (Path(__file__).resolve().parents[1] / 'tools' /
                'run_smollm2.py')
        spec = importlib.util.spec_from_file_location('run_smollm2_mod', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.summarize_dispatch_audit(audit, strict)

    def test_error_outside_first_two_samples_is_still_exported(self):
        audit = {
            'a.decode': {'M': 1, 'requested_npu_core_mask': 3,
                         'actual_npu_core_mask': 3, 'set_core_mask_rc': 0},
            'b.decode': {'M': 1, 'requested_npu_core_mask': 3,
                         'actual_npu_core_mask': 3, 'set_core_mask_rc': 0},
            'c.decode': {'M': 1, 'error': 'RuntimeError: boom'},
        }
        out = self._export(audit)
        self.assertEqual(out['handles'], 3)
        self.assertEqual(out['verified'], 2)
        self.assertEqual(out['failed_or_unverified'], 1)
        self.assertIn('c.decode', out['failures'])
        self.assertNotIn('c.decode', out['sample'])

    def test_unknown_actual_and_failed_set_are_counted(self):
        audit = {
            'a.decode': {'M': 1, 'requested_npu_core_mask': 3,
                         'actual_npu_core_mask': None, 'set_core_mask_rc': 0},
            'b.decode': {'M': 1, 'requested_npu_core_mask': 3,
                         'actual_npu_core_mask': 3, 'set_core_mask_rc': -1},
            'c.decode': {'M': 1, 'requested_npu_core_mask': 7,
                         'actual_npu_core_mask': 1, 'set_core_mask_rc': 0},
        }
        out = self._export(audit)
        self.assertEqual(out['failed_or_unverified'], 3)
        self.assertEqual(out['degraded'], 1)
        self.assertEqual(out['verified'], 0)

    def test_clean_audit_reports_no_failures(self):
        audit = {'a.decode': {'M': 1, 'requested_npu_core_mask': 3,
                              'actual_npu_core_mask': 3, 'set_core_mask_rc': 0}}
        out = self._export(audit)
        self.assertEqual((out['verified'], out['failed_or_unverified'],
                          out['degraded']), (1, 0, 0))
        self.assertEqual(out['strict'], False)


class PhaseScopedGemmCountersTests(unittest.TestCase):
    """`gemm.alloc` / `gemm.post` are whole-request buckets; the phase-scoped
    copies must keep prefill and decode separate."""

    def _run(self, decode: bool) -> dict:
        import numpy as np
        from types import SimpleNamespace

        class _Report:
            total_us = 100.0
            submit_count = 1
            task_count = 1

        class _Call:
            outputs = [SimpleNamespace(shape=(1, 4))]

            def output_shape(self, inputs):
                return (1, 4)

            def run_into(self, inputs, outputs):
                outputs[0][...] = 0
                return _Report(), 90.0

        trace = {}
        runner = SimpleNamespace(
            group_trace=trace, profile=False, min_trace=None, call_trace=None,
            reuse_outputs=False, reuse_outputs_decode=False, _in_decode=decode,
            dispatch_strict=False, dispatch_audit={}, _audited_pairs=set(),
            _calls={'layer.0.qkv.decode': _Call()}, _output_cache={},
            mm_stage=None, _min_step=0, stats=None, stage_stats=False,
            attn_strict=False, finite_check=False, run_plan_fast=False,
            _plan_meta={})
        for name in ('_run_plan', '_audit_dispatch', '_needs_audit',
                     '_should_audit', '_profile_add', '_gt'):
            member = getattr(SmolLM2Runner, name)
            setattr(runner, name, member.__get__(runner))
        SmolLM2Runner._run_plan(runner, 'layer.0.qkv.decode',
                                [np.zeros((1, 8), dtype=np.float16)])
        return trace

    def test_prefill_and_decode_counters_are_separate(self):
        pre = self._run(decode=False)
        dec = self._run(decode=True)
        self.assertIn('prefill.gemm.alloc', pre)
        self.assertIn('prefill.gemm.post', pre)
        self.assertNotIn('decode.gemm.alloc', pre)
        self.assertIn('decode.gemm.alloc', dec)
        self.assertIn('decode.gemm.post', dec)
        self.assertNotIn('prefill.gemm.alloc', dec)
        self.assertEqual(pre['prefill.gemm.calls'], 1.0)
        self.assertEqual(dec['decode.gemm.calls'], 1.0)
        # the whole-request buckets stay unprefixed and contain both phases
        for key in ('gemm.alloc', 'gemm.post', 'gemm.outer', 'gemm.calls'):
            self.assertIn(key, pre)
            self.assertIn(key, dec)


if __name__ == '__main__':
    unittest.main()
