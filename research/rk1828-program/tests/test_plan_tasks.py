import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rk1828_plan_fields import effective_at_kicks
from rk1828_plan_tasks import KICK, inventory

OUTPUT = 0xFFF04030


def write(address, value, source=None):
    event = {"kind": "w", "addr": address, "value": value}
    if source is not None:
        event["src"] = source
    return event


class TaskInventoryTests(unittest.TestCase):
    def test_pointer_source_and_inherited_bytes(self):
        source = {"slot": "internal_addr", "addend": 7000000}
        trace = [write(OUTPUT, 123, source), {"kind": "poll"}, write(KICK, 24),
                 {"kind": "poll"}, write(KICK, 24)]
        original = copy.deepcopy(trace)
        record = inventory(trace)
        first, second = [task["pointer_candidates"][hex(OUTPUT)] for task in record["submissions"]]
        self.assertEqual(first["src"], source)
        self.assertEqual(first["source_kind"], "runtime")
        self.assertEqual(first["carried_byte_mask"], 0)
        self.assertEqual(second["carried_byte_mask"], 15)
        self.assertIsNone(second["bytes"])
        self.assertEqual(record["submissions"][0]["writes_before_last_poll"], [0])
        self.assertEqual(trace, original)
        first["src"]["addend"] = 0
        self.assertEqual(trace, original)

    def test_partial_runtime_overwrite_is_not_a_relocatable_pointer(self):
        trace = [write(OUTPUT, 0x12345678, {"slot": "internal_addr", "addend": 0}),
                 {"kind": "v8", "addr": OUTPUT + 1, "words": [0]}, write(KICK, 24)]
        field = effective_at_kicks(trace, [OUTPUT], provenance=True)[0]["fields"][OUTPUT]
        self.assertEqual(field["value"], 0x12340078)
        self.assertEqual(field["source_kind"], "mixed_runtime")
        self.assertIsNone(field["src"])

    def test_vector_defaults_erase_runtime_provenance(self):
        trace = [write(OUTPUT, 123, {"slot": "io_addr1", "addend": 0}),
                 {"kind": "v16", "addr": OUTPUT, "words": [1, 2]}, write(KICK, 24)]
        field = effective_at_kicks(trace, [OUTPUT], provenance=True)[0]["fields"][OUTPUT]
        self.assertEqual(field["source_kind"], "literal")
        self.assertIsNone(field["src"])
        self.assertEqual(field["value"], 0x20001)

    def test_vector_kick_sees_only_earlier_elements(self):
        trace = [{"kind": "v", "addr": KICK - 4, "words": [42, 24, 99]}]
        snapshot = effective_at_kicks(trace, [KICK - 4, KICK + 4], provenance=True)[0]
        self.assertEqual(snapshot["fields"][KICK - 4]["value"], 42)
        self.assertIsNone(snapshot["fields"][KICK + 4]["value"])
        with self.assertRaisesRegex(ValueError, "element-level"):
            inventory(trace)

    def test_unknown_events_do_not_silently_propagate(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            inventory([write(OUTPUT, 1), {"kind": "unknown"}, write(KICK, 24)])

    def test_lut_repeats_and_final_poll_are_not_lost(self):
        trace = [write(0xFFF04104, 11), write(0xFFF04104, 22), write(KICK, 24),
                 {"kind": "poll"}]
        record = inventory(trace)
        self.assertEqual(record["ordered_port_writes"]["0xfff04104"], [0, 1])
        self.assertEqual(record["trailing_event_window"], [3, 4])
        self.assertEqual(record["polls"], 1)


if __name__ == "__main__":
    unittest.main()
