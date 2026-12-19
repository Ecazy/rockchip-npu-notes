import os, subprocess, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'tools', 'rknn3_internal_mem_runner.cpp')
BIN = os.environ.get('INTERNAL_MEM_RUNNER', '/tmp/rknn3_internal_mem_runner')
MODEL = os.path.join(ROOT, 'results/2026-12-01-official-layer/vendor/model_full.rknn')
WEIGHT = os.path.join(ROOT, 'results/2026-12-01-official-layer/vendor/model_full.weight')
INPUT = os.path.join(ROOT, 'results/2026-12-01-official-layer/x-f32.bin')


def _code_lines():
    with open(SRC, encoding='utf-8') as fh:
        src = fh.read()
    return '\n'.join(l for l in src.splitlines()
                      if not l.strip().startswith(('*', '/*', '//')))


class InternalMemRunnerTest(unittest.TestCase):
    def test_repeat_readback_plan_is_device_free_and_explicit(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        result = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                                 '--out-dir', '/tmp/im-read-repeat', '--core-mask', '0x1', '--user-internal',
                                 '--internal-read-repeats', '3', '--dry-run'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"internal_read_repeats": 3', result.stdout)

    def test_repeat_readback_requires_owned_synchronized_memory(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        for extra in ([], ['--user-internal', '--internal-read', 'none']):
            result = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                                     '--out-dir', '/tmp/im-read-repeat-invalid', '--core-mask', '0x1',
                                     '--internal-read-repeats', '2', *extra], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('require --user-internal and sync reads', result.stderr)

    def test_repeat_readback_refuses_unbounded_or_zero_counts(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        for count in ('0', '4'):
            result = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                                     '--out-dir', '/tmp/im-read-repeat-invalid', '--core-mask', '0x1',
                                     '--internal-read-repeats', count, '--dry-run'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('requires 1..3', result.stderr)

    def test_explicit_internal_seed_is_declared_in_device_free_plan(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        result = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                                 '--out-dir', '/tmp/im-seed-dry', '--core-mask', '0x1', '--user-internal',
                                 '--internal-fill', '0x3555', '--sync-internal-fill', '--dry-run'],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"internal_fill": "0x3555"', result.stdout)
        self.assertIn('"sync_internal_fill": true', result.stdout)

    def test_prefill_sync_requires_user_owned_memory_before_any_device_call(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        result = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                                 '--out-dir', '/tmp/im-seed-invalid', '--core-mask', '0x1', '--sync-internal-fill'],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 2)
        self.assertIn('require --user-internal', result.stderr)

    def test_source_uses_user_internal_contract(self):
        code = _code_lines()
        for token in ('rknn3_set_internal_mem(', 'user_mem_internal',
                      'RKNN3_QUERY_ALLOCATION_INFO', 'RKNN3_MEMORY_SYNC_FROM_DEVICE'):
            self.assertTrue(token in code, 'missing token: ' + token)
        self.assertIn('rknn3_run(', code)

    def test_dry_run_is_device_free_and_returns_zero(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT,
                              '--inputs', INPUT, '--out-dir', '/tmp/im-dry',
                              '--core-mask', '0x1', '--user-internal', '--dry-run'],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('"api": "rknn3_set_internal_mem"', out.stdout)
        self.assertIn('"user_internal": true', out.stdout)
        self.assertIn('no device access', out.stdout.replace('touches no device', 'no device access'))

    def test_help_returns_zero(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--help'], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0)
        self.assertIn('internal memory', out.stdout)

    def test_missing_required_args_rejected_before_device(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT,
                              '--core-mask', '0x1'], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 2)
        self.assertIn('required', out.stderr)

    def test_internal_size_requires_user_internal(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                              '--out-dir', '/tmp/im', '--core-mask', '0x1',
                              '--internal-size', '4096'], capture_output=True, text=True,
                             timeout=60)
        self.assertEqual(out.returncode, 2)
        self.assertIn('only applies with --user-internal', out.stderr)

    def test_control_arm_is_declared_in_the_plan(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT, '--inputs', INPUT,
                              '--out-dir', '/tmp/im-dry', '--core-mask', '0x1',
                              '--user-internal', '--no-run', '--dry-run'],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('"no_run": true', out.stdout)


if __name__ == '__main__':
    unittest.main()
