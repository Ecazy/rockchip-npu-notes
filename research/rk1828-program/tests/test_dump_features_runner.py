import os, subprocess, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, 'tools', 'rknn3_dump_features_runner.cpp')
BIN = os.environ.get('DUMP_FEATURES_RUNNER', '/tmp/rknn3_dump_features_runner')
MODEL = os.path.join(ROOT, 'results/2026-12-01-official-layer/vendor/model_full.rknn')
WEIGHT = os.path.join(ROOT, 'results/2026-12-01-official-layer/vendor/model_full.weight')


class DumpFeaturesRunnerTest(unittest.TestCase):
    def test_source_calls_dump_features_and_never_runs(self):
        src = open(SRC, encoding='utf-8').read()
        code = '\n'.join(l for l in src.splitlines()
                          if not l.strip().startswith(('*', '/*', '//')))
        self.assertIn('rknn3_dump_features(', code)
        self.assertNotIn('rknn3_run(', code)
        self.assertIn('layer-by-layer', src.lower())

    def test_dry_run_is_device_free_and_returns_zero(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT,
                              '--dump-dir', '/tmp/dumpfeat-test', '--core-mask', '0x1',
                              '--dry-run'], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('"api": "rknn3_dump_features"', out.stdout)
        self.assertIn('no device access in dry-run', out.stdout)

    def test_help_returns_zero(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--help'], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0)
        self.assertIn('rknn3_dump_features', out.stdout)

    def test_nonzero_shape_id_rejected_before_device(self):
        if not os.path.exists(BIN):
            self.skipTest('runner binary not built')
        out = subprocess.run([BIN, '--model', MODEL, '--weight', WEIGHT,
                              '--dump-dir', '/tmp/x', '--shape-id', '1'],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 2)
        self.assertIn('only static shape 0', out.stderr)


if __name__ == '__main__':
    unittest.main()