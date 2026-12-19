from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rk1828_vector_probe as probe
import rk1828_command_scan as scan
import rk1828_emulate as emu


class VectorProbeTests(unittest.TestCase):
    def test_emulator_scales_capacity_by_type_and_handles_zero_register(self):
        machine = emu.Emu(bytes(0x100), 0, 100, {})
        machine.setreg("t0", 128)
        for element, group, expected in (("e32", "m8", 32), ("e16", "m8", 64),
                                         ("e32", "m1", 4), ("e8", "m8", 128)):
            machine.set_vector_length(["a1", "t0", element, group])
            self.assertEqual(machine.vl, expected)
            self.assertEqual(machine.get("a1"), expected)
        machine.set_vector_length(["a1", "zero", "e32", "m8"])
        self.assertEqual(machine.get("a1"), 32)
        machine.set_vector_length(["zero", "7", "e32", "m8"], immediate=True)
        machine.set_vector_length(["zero", "zero", "e32", "m8"])
        self.assertEqual(machine.vl, 7)

    def output(self, maximum):
        output = np.zeros((1, 280, 576), dtype=np.float16)
        words = output.view(np.uint32).ravel()
        words[:probe.OUTPUT_BYTES // 4] = probe.POISON
        words[:3] = [probe.MARK, len(probe.REQUESTS), probe.MARK]
        for index, requested in enumerate(probe.REQUESTS):
            offset = (probe.HEADER_BYTES + index * probe.RECORD_BYTES) // 4
            length = min(maximum, requested)
            words[offset:offset + 2] = [requested, length]
            start = offset + probe.DATA_OFFSET // 4
            words[start:start + length] = probe.SOURCE[:length]
        return output.astype(np.float32)

    def test_supports_multiple_capacities_without_assuming_forty(self):
        for maximum in (16, 32, 40, 64, 128):
            with self.subTest(maximum=maximum):
                result = probe.judge(self.output(maximum))
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["records"][-1]["vl"], maximum)

    def test_detects_reported_length_without_corresponding_stores(self):
        output = self.output(32).astype(np.float16)
        words = output.view(np.uint32).ravel()
        offset = (probe.HEADER_BYTES + 3 * probe.RECORD_BYTES) // 4
        words[offset + 1] = 40
        self.assertFalse(probe.judge(output.astype(np.float32))["ok"])

    def test_detects_overwrite_after_reported_length(self):
        output = self.output(32).astype(np.float16)
        words = output.view(np.uint32).ravel()
        offset = (probe.HEADER_BYTES + 3 * probe.RECORD_BYTES) // 4
        words[offset + probe.DATA_OFFSET // 4 + 32] = 0
        self.assertFalse(probe.judge(output.astype(np.float32))["ok"])

    def test_rejects_wrong_shape_or_nonfinite(self):
        self.assertFalse(probe.judge(self.output(32).reshape(-1))["ok"])
        output = self.output(32)
        output.flat[-1] = np.nan
        self.assertFalse(probe.judge(output)["ok"])

    @unittest.skipUnless((probe.BASE / "results/2026-12-01-official-layer/vendor/model_full.rknn").exists(),
                         "local Layer 0 container unavailable")
    def test_final_program_writes_bounded_output_without_dpu_submission(self):
        source = (probe.BASE / "results/2026-12-01-official-layer/vendor/model_full.rknn").read_bytes()
        model, record = probe.build(source)
        magic = model.index(b"NNRV")
        code = model[magic + probe.CODE:magic + probe.CODE + record["program_bytes"]]
        with tempfile.TemporaryDirectory() as directory:
            instructions, _ = scan.parse_llvm(scan.disassemble_llvm(code, probe.CODE, directory))
        decoded = {instruction["pc"]: instruction for instruction in instructions}
        for maximum in (16, 32, 40, 64, 128):
            with self.subTest(maximum=maximum), mock.patch.object(emu, "VLMAX_E32M8", maximum):
                machine = emu.Emu(model[magic:], probe.CODE, 5000, decoded)
                output = bytearray(280 * 576 * 2)
                machine.mem_segments = [(0x1100000, output)]
                machine.dev[0xf0] = 0x1100000
                for _ in range(4000):
                    self.assertTrue(machine.step())
                result = probe.judge(np.frombuffer(output, dtype=np.float16).reshape(1, 280, 576))
                self.assertTrue(result["ok"], result)
                self.assertEqual(output[probe.OUTPUT_BYTES:], bytes(len(output) - probe.OUTPUT_BYTES))
                self.assertEqual([event for event in machine.trace if event["kind"] == "w"],
                                 [{"kind": "w", "addr": 0xfff00060, "value": 1}])


if __name__ == "__main__":
    unittest.main()
