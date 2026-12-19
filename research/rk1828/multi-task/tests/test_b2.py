import json, hashlib, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
REPO = PKG.parents[2]
B1 = REPO / "research" / "rk1828-program"
sys.path.insert(0, str(B1 / "tools"))
sys.path.insert(0, str(PKG / "tools"))
import rk1828_min_container as mc
import rk1828_b2_build as b2
import rk1828_emit_minconv as em
import rk1828_command_scan as scan
import rk1828_emulate as emu
from rknn.fbs.Header import Header
from rknn.fbs.SubModel import SubModel
from rk1828_multicore_layout import normalize_bytes

ART = PKG / "artifacts"
MODEL = ART / "b2-dependent.rknn"
BUILD = ART / "b2-build.json"
REFS = ART / "references" / "references.json"
C160 = B1 / "results" / "2026-11-27-m1-dualcore" / "m1-single-core0-mask1.rknn"
EMIT_BUILD = B1 / "results" / "2026-11-24-minconv" / "e43-blind20x14" / "ours-20x14-build.json"
TRACE = B1 / "results" / "2026-11-24-minconv" / "e43-blind20x14" / "trace-20x14-predicted.json"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@unittest.skipUnless(MODEL.exists() and BUILD.exists(), "B2 artifacts absent")
class B2ModelTest(unittest.TestCase):
    def test_explicit_tensor_dependency_and_adapter_scratch(self):
        d = MODEL.read_bytes(); lay = mc.top_layout_parse(d)
        h = normalize_bytes(mc.dump_header(Header.GetRootAs(d, 0x50)))
        s = normalize_bytes(mc.dump_submodel(SubModel.GetRootAs(d, lay["sub_fbs_offset"])))
        cg = s["compute_graphs"][0]; tasks = cg["tasks"]; tensors = cg["tensors"]
        self.assertEqual(h["hardware"]["npu"], 1)
        self.assertEqual(len(h["io_configs"][0]["inputs"]), 1)
        self.assertEqual(len(h["io_configs"][0]["outputs"]), 2)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0]["outputs"][0], 1)
        self.assertEqual(tasks[1]["inputs"][0], 1)
        self.assertEqual(tasks[0]["commands"][0], [0, 127488])
        self.assertEqual(tasks[1]["commands"][0], [127488, 127488])
        self.assertEqual(tasks[1]["memory_info"]["internal"], 46592)
        self.assertEqual(tasks[1]["weights"], [[10752, 9728]])
        b = json.loads(BUILD.read_text())
        self.assertTrue(b["command"]["task1_adapter"]["emulator"]["scratch_exact_match"])


@unittest.skipUnless(REFS.exists(), "B2 references absent")
class B2ReferenceTest(unittest.TestCase):
    def test_references_separable_and_recheck_passes(self):
        r = json.loads(REFS.read_text())
        self.assertGreater(r["differences"]["zfull_A_vs_B_max_abs"],
                           r["zfull_A"]["budget_refmax_over_256"])
        self.assertGreater(r["differences"]["y_A_vs_B_max_abs"],
                           r["y-fp16_A"]["budget_refmax_over_256"])
        rc = json.loads((ART / "reference-check.json").read_text())
        self.assertEqual(rc["status"], "PASS")
        self.assertTrue(all(v["exact"] for d in rc["tags"].values() for v in d.values()))


class B2EmulatorHalfwordTest(unittest.TestCase):
    def test_lh_sh_roundtrip(self):
        asm = """    .option norvc
    .section .text,"ax",@progbits
    .org 4096
    .globl _prog
_prog:
    lui   t0, 8
    lh    t1, 0(t0)
    lui   t2, 9
    sh    t1, 0(t2)
    j     .
"""
        prog = em.assemble(asm, 4096)
        image = bytearray(4096 + len(prog)); image[4096:] = prog
        td = tempfile.mkdtemp()
        text = scan.disassemble_llvm(bytes(image[4096:]), 4096, td)
        insns, _ = scan.parse_llvm(text); decoded = {i["pc"]: i for i in insns}
        e = emu.Emu(bytes(image), 4096, 1000, decoded)
        src = bytearray(b"\x34\x12"); dst = bytearray(2)
        e.mem_segments = [(0x8000, src), (0x9000, dst)]
        for _ in range(20):
            if not e.step(): break
            if e.pc == 4096 + len(prog) - 4: break
        self.assertEqual(e.status, "ok")
        self.assertEqual(dst, b"\x34\x12")


@unittest.skipUnless((ART / "runs" / "task1_adapter_a" / "run1" / "ours-run1.json").exists(),
                     "adapter device record absent")
class B2DeviceEvidenceTest(unittest.TestCase):
    def test_adapter_actual_command_matches_standard_baseline(self):
        a = json.loads((ART / "runs" / "task1_adapter_a" / "run1" / "ours-run1.json").read_text())
        t = json.loads((ART / "runs" / "task1a" / "run1" / "ours-run1.json").read_text())
        self.assertEqual(a["verdict"], "PASS")
        self.assertEqual(a["compare"][0]["sha256"], t["compare"][0]["sha256"])

    def test_dependency_output1_does_not_change_with_A_B(self):
        a = json.loads((ART / "runs" / "dependent_a" / "run1" / "ours-run1.json").read_text())
        b = json.loads((ART / "runs" / "dependent_b" / "run1" / "ours-run1.json").read_text())
        self.assertEqual(a["compare"][0]["sha256"][:16], "8218edee3f970b91")
        self.assertNotEqual(a["compare"][0]["sha256"], b["compare"][0]["sha256"])
        self.assertEqual(a["compare"][1]["sha256"], b["compare"][1]["sha256"])

    def test_failure_injection_stops_task1(self):
        f = json.loads((PKG / "B2-FAILURE-INJECTION.json").read_text())
        self.assertFalse(f["task1"]["invoked"])
        self.assertEqual(f["propagation"]["task1_invocation_count"], 0)
        self.assertEqual(f["propagation"]["status"], "PASS_HOST_SOFTWARE_LAYER")


if __name__ == "__main__":
    unittest.main()
