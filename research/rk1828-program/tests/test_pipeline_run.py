import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_pipeline as pipeline
import rk1828_pipeline_run as runner


class PipelineReadoutTests(unittest.TestCase):
    def fixture(self, injection=0):
        plan = pipeline.PipelinePlan(3, "diagnostic")
        raw_input = bytearray(9216)
        struct.pack_into("<I", raw_input, 8968, injection)
        output = bytearray(b"\x00\x7e" * (plan.capacity // 2))
        refs = [np.full((1, 16, 20, 14), i + 1, dtype=np.float32) for i in range(3)]
        count = 3 if injection == 0 else injection - 1
        for i in range(count):
            output[i * 8960:(i + 1) * 8960] = refs[i].astype("<f2").tobytes()
        mask = (1 << count) - 1
        context = [pipeline.TAG, 1, 3, 4 if not injection else 2, count, count, mask, mask,
                   0x02220000, 0x03330000, 0x01110000, 0x04440000,
                   0x04449200 if count >= 2 else 0, 0, 0x10, injection]
        struct.pack_into("<16I", output, plan.logical_bytes, *context)
        return plan, raw_input, output, refs

    def evaluate(self, fixture, injection=0):
        plan, initial, output, refs = fixture
        return runner.validate_buffers(plan, bytes(initial), bytes(initial), bytes(output), refs, [.01] * 3, injection)

    def test_valid_arrays_and_diagnostic_gate_zero_pass_normal_inference(self):
        result = self.evaluate(self.fixture())
        self.assertTrue(result["complete_pipeline_inference_PASS"])
        self.assertFalse(result["expected_application_failure"])

    def test_partial_failure_passes_gate_but_never_normal_inference(self):
        result = self.evaluate(self.fixture(3), 3)
        self.assertTrue(result["gate_pass"])
        self.assertFalse(result["complete_pipeline_inference_PASS"])
        self.assertEqual(result["numerical_verdict"], "FAIL_EXPECTED_APPLICATION_FAILURE")
        self.assertTrue(result["compare"][2]["full_logical_poison"])

    def test_finite_array_cannot_hide_wrong_completed_mask(self):
        fixture = self.fixture()
        struct.pack_into("<I", fixture[2], fixture[0].logical_bytes + 28, 3)
        self.assertFalse(self.evaluate(fixture)["gate_pass"])

    def test_nonfinite_computed_output_is_rejected(self):
        fixture = self.fixture()
        fixture[2][:2] = b"\x00\x7e"
        result = self.evaluate(fixture)
        self.assertFalse(result["gate_pass"])
        self.assertFalse(result["compare"][0]["finite"])

    def test_failed_suffix_must_be_entirely_poison(self):
        fixture = self.fixture(3)
        fixture[2][2 * 8960:2 * 8960 + 2] = b"\x00\x00"
        self.assertFalse(self.evaluate(fixture, 3)["gate_pass"])

    def test_padding_overwrite_is_rejected_even_when_all_math_is_correct(self):
        fixture = self.fixture()
        fixture[2][-2:] = b"\x00\x00"
        self.assertFalse(self.evaluate(fixture)["gate_pass"])


class PipelineHealthStopTests(unittest.TestCase):
    def fake_freeze(self, directory):
        data = dict(candidate=dict(stages=2, completion="diagnostic", core_mask="0x2",
                    model=dict(path="unused-model"), weight=dict(path="unused-weight"),
                    raw_input=dict(path="unused-input")), native_executable=dict(path="never-executed"),
                    health=dict(oracle=runner.onboard.HEALTH_ORACLE,
                    **{k: dict(path="unused") for k in ("model", "weight", "input", "executable")}))
        path = Path(directory) / "freeze.json"
        path.write_text(json.dumps(data))
        return path

    def check_stop(self, after):
        with tempfile.TemporaryDirectory() as directory:
            path = self.fake_freeze(directory)
            out = Path(directory) / "run"
            health = [dict(ok=True, checksum=runner.onboard.HEALTH_ORACLE), SystemExit("health failed")] if after else [SystemExit("health failed")]
            with mock.patch.object(runner, "verify_pins"), \
                 mock.patch.object(runner.common, "check_mask_declaration"), \
                 mock.patch.object(runner.onboard, "health_check", side_effect=health), \
                 mock.patch.object(runner.subprocess, "Popen") as process, \
                 mock.patch.object(runner, "evaluate_archive") as evaluate, \
                 contextlib.redirect_stdout(io.StringIO()):
                process.return_value.wait.return_value = 0
                with self.assertRaises(SystemExit) as raised:
                    runner.main(["--freeze", str(path), "--out-dir", str(out), "--tag", "sample"])
                self.assertEqual(raised.exception.code, 86)
                self.assertEqual(process.call_count, int(after))
                evaluate.assert_not_called()
                self.assertFalse((out / "ours-sample.json").exists())

    def test_pre_health_failure_prevents_execution(self):
        self.check_stop(False)

    def test_post_health_failure_prevents_any_output_analysis(self):
        self.check_stop(True)


if __name__ == "__main__":
    unittest.main()
