from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_emulate as emu


class VectorRegisterAliasTests(unittest.TestCase):
    def test_m8_load_is_visible_through_m2_subgroups(self):
        machine = emu.Emu(bytes(0x100), 0, 100, {})
        machine.setreg("t0", 64)
        machine.set_vector_length(["zero", "t0", "e16", "m8"])
        machine.vregs["v8"] = list(range(64))
        machine.set_vector_length(["zero", "16", "e16", "m2"], immediate=True)
        for name, start in (("v8", 0), ("v10", 16), ("v12", 32), ("v14", 48)):
            self.assertEqual(machine.vregs.read(name), list(range(start, start + 16)))
        machine.vregs["v10"] = list(range(100, 116))
        machine.set_vector_length(["zero", "t0", "e16", "m8"])
        self.assertEqual(machine.vregs.read("v8"), list(range(16)) + list(range(100, 116)) + list(range(32, 64)))

    def test_subgroup_slide_preserves_neighbours_and_reads_before_write(self):
        operations = [("vslide1down.vx", "v10, v10, zero"),
                      ("vslide1down.vx", "v16, v8, zero")]
        decoded = {index * 4: {"mnemonic": mnemonic, "ops": operands}
                   for index, (mnemonic, operands) in enumerate(operations)}
        machine = emu.Emu(bytes(0x100), 0, 100, decoded)
        machine.element_bits = 16
        machine.vl = 64
        machine.vregs["v8"] = list(range(64))
        machine.vl = 16
        self.assertTrue(machine.step())
        self.assertEqual(machine.vregs.read("v10"), list(range(17, 32)) + [0])
        self.assertEqual(machine.vregs.read("v12"), list(range(32, 48)))
        self.assertTrue(machine.step())
        self.assertEqual(machine.vregs.read("v16"), list(range(1, 16)) + [0])
        self.assertEqual(machine.vregs.read("v8"), list(range(16)))

    @unittest.skipUnless((ROOT / "results/2026-12-01-official-layer/vendor/model_full.rknn").exists(),
                         "local Layer 0 container unavailable")
    def test_complete_silu_lut_matches_independent_image_halfwords(self):
        model = ROOT / "results/2026-12-01-official-layer/vendor/model_full.rknn"
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "trace.json"
            result = subprocess.run([sys.executable, str(ROOT / "tools/rk1828_trace_sub.py"),
                                     "--model", str(model), "--start", "0xa100", "--end", "0x2ec10",
                                     "--entry", "0xa110", "--budget", "20000", "--out", str(target)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            record = json.loads(target.read_text())
        self.assertEqual(record["polls"], 192)
        writes = [event["value"] for event in record["trace"]
                  if event["kind"] == "w" and event["addr"] == 0xfff04104]
        image = model.read_bytes()
        sub_base = image.index(b"NNRV") - 16
        expected = list(struct.unpack_from("<513H", image, sub_base + 0x23510))
        expected += list(struct.unpack_from("<513H", image, sub_base + 0x23990))
        self.assertEqual(len(writes), 1026)
        self.assertEqual(writes, expected)


if __name__ == "__main__":
    unittest.main()
