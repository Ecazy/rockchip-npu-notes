import copy
import json
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_pipeline as pipeline

SOURCE = ROOT / "results/2026-11-27-m1-dualcore/m1-single-core0-mask1.rknn"
TRACE = ROOT / "results/2026-11-24-minconv/e43-blind20x14/trace-20x14-predicted.json"
BUILD = ROOT / "results/2026-11-24-minconv/e43-blind20x14/ours-20x14-build.json"


class PipelineContractTests(unittest.TestCase):
    def test_invalid_stage_count_and_implicit_completion_are_rejected(self):
        for value in (0, 9, True, 2.0):
            with self.assertRaises(ValueError):
                pipeline.PipelinePlan(value, "diagnostic")
        with self.assertRaises(ValueError):
            pipeline.PipelinePlan(3, "automatic")

    def test_every_supported_output_has_diagnostic_room(self):
        for count in range(1, 9):
            plan = pipeline.PipelinePlan(count, "diagnostic")
            self.assertGreaterEqual(plan.capacity, plan.logical_bytes + 64)
            self.assertEqual(plan.capacity % 512, 0)
            self.assertEqual(plan.logical_bytes, 8960 * count)

    def test_unknown_fence_is_not_silently_accepted(self):
        pc = 0x1000
        memory = bytearray(pc + 4)
        struct.pack_into("<I", memory, pc, 0x0000000f)
        machine = pipeline.SequentialEmu(bytes(memory), pc, 10, {pc: {"mnemonic": "fence"}})
        with self.assertRaisesRegex(ValueError, "unmodelled FENCE"):
            machine.step()


@unittest.skipUnless(SOURCE.exists() and TRACE.exists() and BUILD.exists(), "archived E43 source assets absent")
class PipelineExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, layout, cls.header, cls.submodel = pipeline.carrier.load(SOURCE)
        cls.original = data[layout["network_offset"]:]
        cls.trace = json.loads(TRACE.read_text())
        cls.build = json.loads(BUILD.read_text())

    def test_header_graph_shape_disagreement_is_rejected(self):
        header = copy.deepcopy(self.header)
        header["io_configs"][0]["inputs"][0]["orig"] = [1, 7, 20, 14]
        with self.assertRaisesRegex(ValueError, "original shapes differ"):
            pipeline.make_metadata(header, self.submodel, pipeline.PipelinePlan(3, "diagnostic"))

    def test_nonreproducible_source_command_is_rejected(self):
        command = bytearray(self.original)
        command[int(self.build["entry"]["new"], 0)] ^= 1
        with self.assertRaisesRegex(ValueError, "exact own-emitter"):
            pipeline.build_command(bytes(command), self.trace, self.build, pipeline.PipelinePlan(3, "diagnostic"))

    def test_partial_weight_block_is_rejected_before_building(self):
        with self.assertRaisesRegex(ValueError, "10240-byte"):
            pipeline.build_pipeline(SOURCE, self.trace, self.build, [b"\0" * 10239], pipeline.PipelinePlan(1, "diagnostic"))

    def test_three_stages_pack_the_previous_phase_and_skip_failed_suffix(self):
        plan = pipeline.PipelinePlan(3, "diagnostic")
        command, assembly, info = pipeline.build_command(self.original, self.trace, self.build, plan)
        report, _ = pipeline.verify_command(command, assembly, info, self.trace, plan)
        self.assertEqual(report["paths"]["inject0_gate0"]["completed"], 3)
        self.assertEqual(report["paths"]["inject3_gate1"]["completed"], 2)
        self.assertEqual(report["paths"]["inject3_gate1"]["context"][6:8], [3, 3])
        self.assertEqual(report["paths"]["inject4_gate1"]["status"], 5)
        self.assertTrue(report["prior_phase_pack_exact"])

    def test_gated_transport_does_not_report_when_gate_is_zero(self):
        plan = pipeline.PipelinePlan(2, "gated")
        command, assembly, info = pipeline.build_command(self.original, self.trace, self.build, plan)
        report, _ = pipeline.verify_command(command, assembly, info, self.trace, plan)
        self.assertEqual(report["paths"]["inject0_gate0"]["transport_completion_writes"], 0)
        self.assertEqual(report["paths"]["inject0_gate1"]["transport_completion_writes"], 1)

    def test_maximum_stage_count_fits_and_all_failure_boundaries_terminate(self):
        plan = pipeline.PipelinePlan(8, "diagnostic")
        command, assembly, info = pipeline.build_command(self.original, self.trace, self.build, plan)
        report, _ = pipeline.verify_command(command, assembly, info, self.trace, plan)
        self.assertEqual(len(report["paths"]), 20)
        self.assertEqual(report["paths"]["inject8_gate0"]["completed"], 7)
        self.assertEqual(report["paths"]["inject0_gate1"]["context"][6:8], [255, 255])


if __name__ == "__main__":
    unittest.main()
