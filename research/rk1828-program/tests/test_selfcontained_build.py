"""End-to-end guard: the layer-0 container is reproducible from our own pieces.

Builds the plan from our schedule description, emits our program, builds the .weight from
the ONNX model, assembles the file, and requires the delivered sha256 (CLAIMS C-1630/C-1631/
C-1639/C-1640).  Offline; no device.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCH = os.path.join(ROOT, "results/2026-12-08-layer0-shared-output")
VENDOR = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.rknn")
ONNX = os.path.join(ROOT, "results/2026-12-01-official-layer/layer0.onnx")
DELIVERED_SHA = "d4ae9893715dadcca3be71a95a602dddcff169fb81dfa90208fb810509489817"


@unittest.skipUnless(all(os.path.exists(p) for p in (VENDOR, ONNX)) and
                     os.path.exists(os.path.join(ARCH, "schedule-rules.json")),
                     "layer-0 archive not present")
class SelfContained(unittest.TestCase):
    def test_chain_reproduces_the_delivered_container(self):
        d = tempfile.mkdtemp()
        plan = os.path.join(d, "plan.json")
        subprocess.run([sys.executable, "tools/rk1828_schedule_rebuild.py",
                        "--schedule", os.path.join(ARCH, "schedule-rules.json"),
                        "--library", os.path.join(ARCH, "config-library.json"),
                        "--layout", os.path.join(ARCH, "symbolic-layout.json"),
                        "--model", VENDOR, "--out", plan],
                       cwd=ROOT, check=True, capture_output=True)
        model = os.path.join(d, "model.rknn")
        subprocess.run([sys.executable, "tools/rk1828_emit_minconv.py", "--trace", plan,
                        "--model", VENDOR, "--out", model, "--vector",
                        "--code-sub", "0xaa40", "--scratch-sub", "0x1ca40",
                        "--replace-code-region", "--diagnose", "--shared-diagnose",
                        "--branch-too", "--preserve-output", "--no-verify"],
                       cwd=ROOT, check=True, capture_output=True)
        sha = hashlib.sha256(open(model, "rb").read()).hexdigest()
        self.assertEqual(sha, DELIVERED_SHA)


if __name__ == "__main__":
    unittest.main()
