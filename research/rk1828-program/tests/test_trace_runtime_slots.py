import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_emulate as emu


class RuntimeSlotTests(unittest.TestCase):
    def test_spilled_pointer_survives_large_addend_and_move(self):
        operations = [
            ("lw", "a0, 120(zero)"),
            ("li", "a1, 1073741823"),
            ("and", "a0, a0, a1"),
            ("li", "a1, 6291456"),
            ("add", "a0, a0, a1"),
            ("li", "a2, 8192"),
            ("sw", "a0, 0(a2)"),
            ("lw", "a3, 0(a2)"),
            ("mv", "a4, a3"),
            ("li", "a5, 4293939288"),
            ("sw", "a4, 0(a5)"),
        ]
        decoded = {0x1000 + index * 4: {"pc": 0x1000 + index * 4,
                   "mnemonic": mnemonic, "ops": operands}
                   for index, (mnemonic, operands) in enumerate(operations)}
        machine = emu.Emu(bytes(0x3000), 0x1000, 100, decoded)
        machine.runtime_slots = {120}
        machine.dev[120] = 0x01110000
        for _ in operations:
            self.assertTrue(machine.step())
        event = machine.trace[-1]
        self.assertEqual(event["value"], 0x01710000)
        self.assertEqual(event["src"], {"slot": 120, "addend": 6291456, "mask": True})
        machine.store(0x2001, 0, size=1)
        self.assertNotIn(0x2000, machine.memory_taint)

    @unittest.skipUnless((ROOT / "results/2026-12-01-official-layer/vendor/model_full.rknn").exists(),
                         "local Layer 0 evidence unavailable")
    def test_whole_layer_write_stream_relocates(self):
        placements = [
            {"const_addr": 0x01110000, "internal_addr": 0x04440000,
             "io_addr0": 0x02220000, "io_addr1": 0x03330000},
            {"const_addr": 0x000d4c00, "internal_addr": 0x007d1000,
             "io_addr0": 0x00dd2000, "io_addr1": 0x00e22000},
            {"const_addr": 0x06100000, "internal_addr": 0x08100000,
             "io_addr0": 0x09100000, "io_addr1": 0x0a100000},
        ]
        offsets = {"const_addr": 8, "internal_addr": 16, "io_addr0": 136, "io_addr1": 144}
        traces = []
        with tempfile.TemporaryDirectory() as directory:
            for index, slots in enumerate(placements):
                target = os.path.join(directory, "%d.json" % index)
                command = [sys.executable, str(ROOT / "tools/rk1828_trace_sub.py"),
                           "--model", str(ROOT / "results/2026-12-01-official-layer/vendor/model_full.rknn"),
                           "--start", "0xa100", "--end", "0x2ec10", "--entry", "0xa110",
                           "--budget", "20000", "--out", target, "--slots",
                           ",".join("%d=%d" % (offsets[name], value) for name, value in slots.items())]
                result = subprocess.run(command, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                record = json.loads(Path(target).read_text())
                self.assertEqual(record["status"], "budget")
                self.assertIn(int(record["stopped_at"], 0), range(0xa200, 0xa214, 4))
                self.assertEqual(record["polls"], 192)
                traces.append(record["trace"])
        self.assertEqual(len(traces[0]), 2370)
        pointers = [event for event in traces[0] if "src" in event]
        self.assertEqual(len(pointers), 600)
        self.assertTrue(any(event["src"]["addend"] > 0x200000 for event in pointers))
        for slots, actual in zip(placements[1:], traces[1:]):
            self.assertEqual(len(actual), len(traces[0]))
            for index, (original, observed) in enumerate(zip(traces[0], actual)):
                expected = dict(original)
                source = expected.get("src")
                if source:
                    expected["value"] = (slots[source["slot"]] + source["addend"]) & 0xffffffff
                self.assertEqual(expected, observed, "event %d" % index)


if __name__ == "__main__":
    unittest.main()
