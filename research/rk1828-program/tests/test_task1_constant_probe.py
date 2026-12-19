import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_single_core_command_audit as audit
import rk1828_task1_constant_probe as probe

R3 = ROOT / "results" / "2026-11-27-m1-dualcore" / "m1-dualcore-r3.rknn"
WEIGHT = ROOT / "results" / "2026-11-27-m1-dualcore" / "m1-dualcore-r3.weight"


@unittest.skipUnless(R3.exists(), "R3 carrier absent")
class Task1ConstantProbeTest(unittest.TestCase):
    def test_fbs_and_task0_command_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "probe.rknn"
            rec = probe.make_probe(str(R3), str(out), 0x3C003C00)
            self.assertTrue(out.exists())
            self.assertEqual(rec["program_bytes"], 68)
            src = audit._load_container(R3)
            dst = audit._load_container(out)
            self.assertEqual(src["layout"], dst["layout"])
            offs = audit._nnrv_offsets(src["command_image"])
            self.assertEqual(len(offs), 2)
            # task0 segment must be byte-identical
            off0, off1 = offs
            self.assertEqual(src["command_image"][off0:off1],
                             dst["command_image"][off0:off1])
            # task1 segment differs only at entry word and code region
            s = src["command_image"][off1:]
            d = dst["command_image"][off1:]
            diffs = [i for i, (a, b) in enumerate(zip(s, d)) if a != b]
            self.assertTrue(diffs)
            code = 0x1502C
            for i in diffs:
                self.assertTrue(i == 8 or code <= i < code + 68, i)

    def test_probe_json_has_no_input_or_internal_use(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "probe.rknn"
            rec = probe.make_probe(str(R3), str(out), 0x3C003C00)
            self.assertEqual(rec["expected"], "output1 should be all 1.000000 (FP16 0x3c00 repeated)")
            self.assertEqual(rec["bytes_written_to_io1"], 9216)
            self.assertIn("command-only", rec["scope"])


if __name__ == "__main__":
    unittest.main()
