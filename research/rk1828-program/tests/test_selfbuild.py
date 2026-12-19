"""Guard: one command builds layer 0 from our own pieces (CLAIMS C-1653)."""
import os
import subprocess
import sys
import tempfile
import unittest
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools/rk1828_selfbuild.py")
ARCH = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output")
VENDOR = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")
ONNX = os.path.join(ROOT, "results/2026-12-01-official-layer/layer0.onnx")


@unittest.skipUnless(all(os.path.exists(p) for p in (VENDOR, ONNX)) and
                     os.path.exists(os.path.join(ARCH, "schedule-rules.json")),
                     "layer-0 archive not present")
class SelfBuild(unittest.TestCase):
    def test_typed_shell_keeps_the_generated_command_image(self):
        with tempfile.TemporaryDirectory() as directory:
            outputs = []
            for typed in (False, True):
                out = os.path.join(directory, 'typed.rknn' if typed else 'original.rknn')
                command = [sys.executable, TOOL, '--onnx', ONNX,
                           '--rules', os.path.join(ARCH, 'schedule-rules.json'),
                           '--library', os.path.join(ARCH, 'config-library.json'),
                           '--layout', os.path.join(ARCH, 'symbolic-layout.json'),
                           '--base', VENDOR, '--out', out, '--weight', out + '.weight']
                if typed:
                    command.append('--rebuild-shell')
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                with open(out, 'rb') as stream:
                    outputs.append(stream.read())
            network = struct.unpack_from('<Q', outputs[0], 0x40)[0]
            self.assertEqual(outputs[0][network:], outputs[1][network:])
            self.assertNotEqual(outputs[0][:network], outputs[1][:network])

    def test_one_command_produces_both_artifacts(self):
        d = tempfile.mkdtemp()
        out = os.path.join(d, "layer0.rknn")
        weight = os.path.join(d, "layer0.weight")
        r = subprocess.run([sys.executable, TOOL,
                            "--onnx", ONNX,
                            "--rules", os.path.join(ARCH, "schedule-rules.json"),
                            "--library", os.path.join(ARCH, "config-library.json"),
                            "--layout", os.path.join(ARCH, "symbolic-layout.json"),
                            "--base", VENDOR, "--out", out, "--weight", weight],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertGreater(os.path.getsize(out), 100000)
        vend_weight = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.weight")
        self.assertEqual(os.path.getsize(weight), os.path.getsize(vend_weight))
        blob = open(out, "rb").read()
        vend = open(VENDOR, "rb").read()
        self.assertNotEqual(blob[0xb360:0xb370], vend[0xb360:0xb370])


if __name__ == "__main__":
    unittest.main()
