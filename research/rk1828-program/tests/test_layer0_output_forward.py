import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from rk1828_layer0_output_forward import (COPY_DPU, COPY_RDMA, EPILOGUE, INPUT, KICK,
                                          OUTPUT, forward_terminal_copies)


def pointer(address, slot, offset):
    base = {"internal_addr": 0x100000, "io_addr1": 0x200000}[slot]
    return {"kind": "w", "addr": address, "value": base + offset,
            "src": {"slot": slot, "addend": offset}}


def fixture():
    trace = [pointer(OUTPUT, "internal_addr", 256), dict(EPILOGUE[0]),
             {"kind": "w", "addr": KICK, "value": 0x18}]
    for offset in (0, 4):
        dpu, rdma = list(COPY_DPU), list(COPY_RDMA)
        dpu[5], rdma[6] = 0x10001, 1
        trace += [{"kind": "v", "addr": 0xFFF04010, "words": dpu[:32]},
                  {"kind": "v", "addr": 0xFFF04090, "words": dpu[32:]},
                  {"kind": "v", "addr": 0xFFF05020, "words": rdma},
                  pointer(OUTPUT, "io_addr1", offset), pointer(INPUT, "internal_addr", 256 + offset),
                  dict(EPILOGUE[0]), {"kind": "w", "addr": KICK, "value": 0x18}]
    return {"trace": trace + copy.deepcopy(EPILOGUE), "status": "old_emulation", "steps": 123}


class OutputForwardTests(unittest.TestCase):
    def test_complete_output_forward_and_completion_preserved(self):
        plan = fixture()
        original = copy.deepcopy(plan)
        transformed, report = forward_terminal_copies(plan, 1, 8)
        self.assertEqual(plan, original)
        self.assertEqual(transformed["trace"], [pointer(OUTPUT, "io_addr1", 0)] +
                         original["trace"][1:3] + EPILOGUE)
        self.assertEqual(report["removed_event_window"], [3, 17])
        self.assertEqual(report["submissions_after"], 1)
        self.assertNotIn("status", transformed)
        self.assertEqual(transformed["source_emulation"]["status"], "old_emulation")

    def test_shortened_extent_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "complete certified output extent"):
            forward_terminal_copies(fixture(), 1, 10)

    def test_gap_or_overlap_is_rejected(self):
        for offset in (2, 6):
            plan = fixture()
            plan["trace"][13] = pointer(OUTPUT, "io_addr1", offset)
            with self.assertRaisesRegex(ValueError, "contiguous"):
                forward_terminal_copies(plan, 1, 8)

    def test_noncopy_descriptor_is_rejected(self):
        plan = fixture()
        plan["trace"][3]["words"][16] ^= 1
        with self.assertRaisesRegex(ValueError, "raw copy"):
            forward_terminal_copies(plan, 1, 8)

    def test_missing_final_poll_or_remaining_consumer_is_rejected(self):
        for index in (17, 20):
            plan = fixture()
            del plan["trace"][index]
            with self.assertRaisesRegex(ValueError, "epilogue"):
                forward_terminal_copies(plan, 1, 8)

    def test_wrong_source_region_is_rejected(self):
        plan = fixture()
        plan["trace"][7] = pointer(INPUT, "internal_addr", 512)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            forward_terminal_copies(plan, 1, 8)

    def test_wrong_literal_is_rejected(self):
        plan = fixture()
        plan["trace"][7]["value"] += 4
        with self.assertRaisesRegex(ValueError, "literal"):
            forward_terminal_copies(plan, 1, 8)

    def test_inherited_producer_pointer_is_rejected(self):
        plan = fixture()
        plan["trace"].insert(1, {"kind": "w", "addr": KICK, "value": 0x18})
        with self.assertRaisesRegex(ValueError, "own scalar"):
            forward_terminal_copies(plan, 2, 8)

    @unittest.skipUnless((ROOT / "results/2026-12-08-layer0-shared-output/plan.json").exists(),
                         "local frozen Layer 0 evidence unavailable")
    def test_actual_layer0_changes_exactly_one_pointer_and_three_copy_windows(self):
        plan = json.loads((ROOT / "results/2026-12-08-layer0-shared-output/plan.json").read_text())
        transformed, report = forward_terminal_copies(plan, 187, 322560)
        self.assertEqual(report["output_pointer_event"], 2341)
        self.assertEqual(report["removed_event_window"], [2345, 2366])
        self.assertEqual([item["bytes"] for item in report["copy_ranges"]], [131072, 131072, 60416])
        self.assertEqual(transformed["trace"][:2341], plan["trace"][:2341])
        self.assertEqual(transformed["trace"][2342:2345], plan["trace"][2342:2345])
        self.assertEqual(transformed["trace"][2345:], plan["trace"][2366:])
        self.assertEqual(transformed["polls"], 189)


if __name__ == "__main__":
    unittest.main()
