import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EMITTER = os.path.join(ROOT, 'tools', 'emit_own_program.py')
MODEL = os.path.join(ROOT, 'results/2026-12-07-layer0-rv32/cut-q/vendor/model_cutq.rknn')


class TraceEmitterTest(unittest.TestCase):
    """Offline: only the emitter runs; no rknn3 entry point is called."""

    def _build(self, mode, extra, tmp):
        out = os.path.join(tmp, 'T.rknn')
        meta = os.path.join(tmp, 'T.json')
        cmd = [sys.executable, EMITTER, '--model', MODEL, '--out', out, '--mode', mode,
               '--code-sub', '0xa100', '--place-at', '0xa060', '--exec-params', '0x60',
               '--force-overwrite', '--keep-entry', '--json', meta] + extra
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return res, out, meta

    def test_trace_i_builds_and_keeps_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, out, meta = self._build('trace-i', ['--trace-blocks', '6', '--trace-skip', '2'], tmp)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn('placing a code_sub=0xa100 program at sub 0xa060', res.stdout)
            self.assertIn('keeping boot entry 0x0', res.stdout)
            info = json.load(open(meta))
            self.assertEqual(info['mode'], 'trace-i')
            self.assertEqual(info['code_file_offset'], '0xaa40')
            self.assertEqual(info['program_bytes'], 88)
            blob = open(out, 'rb').read()
            self.assertEqual(len(blob), os.path.getsize(MODEL))

    def test_trace_i_emits_auipc_store_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, out, meta = self._build('trace-i', ['--trace-blocks', '6', '--trace-skip', '2'], tmp)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            hexprog = json.load(open(meta))['program_hex']
            prog = bytes.fromhex(hexprog)
            words = [int.from_bytes(prog[i:i + 4], 'little') for i in range(0, len(prog) - 3, 4)]
            # 'auipc t1, 0' == 0x00000317, one per traced block
            self.assertGreaterEqual(words.count(0x00000317), 6)
            # stores: opcode 0x23 (SW) -- one per traced block, >= blocks - 1 executed slots + prologue
            self.assertGreaterEqual(sum(1 for w in words if (w & 0x7F) == 0x23), 5)


if __name__ == '__main__':
    unittest.main()
