"""Offline guard: the .weight file is reproducible from the ONNX model (CLAIMS C-1623).

Builds the layer-0 weight blob with tools/rk1828_weight_build.py and requires it to match
the vendor archive byte for byte.  No device is involved.
"""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools/rk1828_weight_build.py")
ONNX = os.path.join(ROOT, "results/2026-12-01-official-layer/layer0.onnx")
WEIGHT = os.path.join(ROOT, "results/2026-12-01-official-layer/vendor/model_full.weight")


@unittest.skipUnless(os.path.exists(ONNX) and os.path.exists(WEIGHT),
                     "layer-0 archive not present")
class WeightBuild(unittest.TestCase):
    def test_blob_matches_the_archive(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "ours.weight")
            r = subprocess.run([sys.executable, TOOL, "--onnx", ONNX, "--out", out,
                                "--reference", WEIGHT], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("differing bytes vs reference: 0", r.stdout)


if __name__ == "__main__":
    unittest.main()
