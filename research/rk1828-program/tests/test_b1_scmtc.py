import contextlib, hashlib, io, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_b1_scmtc_build as build
import rk1828_b1_scmtc_runner as runner

M1 = ROOT / "results" / "2026-11-27-m1-dualcore"
B1 = ROOT / "results" / "2026-11-28-b1-scmtc"
C160 = M1 / "m1-single-core0-mask1.rknn"
C160W = M1 / "m1-single-core0-mask1.weight"
ORIGW = ROOT / "results" / "2026-11-24-minconv" / "e43-blind20x14" / "target" / "model.weight"
INPUT_A = ROOT / "results" / "2026-11-24-minconv" / "e43-blind20x14" / "input-a.npy"
INPUT_B = ROOT / "results" / "2026-11-24-minconv" / "e43-blind20x14" / "input-b.npy"


class B1BuildTest(unittest.TestCase):
    @unittest.skipUnless(C160.exists() and C160W.exists() and ORIGW.exists(), "B1 source assets absent")
    def test_two_task_fbs_has_distinct_io_and_contiguous_commands(self):
        _, _, h0, s0 = build.load(C160)
        hdr, sm, tensors = build.make_fbs(h0, s0)
        self.assertEqual(hdr["hardware"]["npu"], 1)
        self.assertEqual(sm["npu_per_vrv"], 1)
        cg = sm["compute_graphs"][0]
        self.assertEqual(len(cg["tasks"]), 2)
        self.assertEqual([t["plan_core"] for t in cg["tasks"]], [0, 0])
        self.assertEqual([a["core"] for a in cg["allocs"]], [0])
        self.assertNotEqual(cg["tasks"][0]["inputs"], cg["tasks"][1]["inputs"])
        self.assertNotEqual(cg["tasks"][0]["outputs"], cg["tasks"][1]["outputs"])
        self.assertNotEqual(cg["tasks"][0]["internals"], cg["tasks"][1]["internals"])
        self.assertEqual([t["commands"][0] for t in cg["tasks"]],
                         [[0, 127488], [127488, 127488]])
        self.assertEqual(len(tensors), 6)
        self.assertEqual(len({t["name"] for t in tensors}), 6)
        hdr2, sm2, _ = build.make_fbs(h0, s0, 10752)
        self.assertEqual(sm2["compute_graphs"][0]["tasks"][1]["weights"], [[10752, 9728]])
        self.assertEqual(hdr2["hardware"]["npu"], 1)


class B1HostLogTest(unittest.TestCase):
    def test_two_output_log_parser(self):
        text = (
            "Core number: 1\n"
            "Loop 1 output[0] baseline checksum: 0x1111111111111111\n"
            "Loop 1 output[1] baseline checksum: 0x2222222222222222\n"
            "Saved output[0] to rt_output0.npy\n"
            "Saved output[1] to rt_output1.npy\n"
            "All 1 loops completed successfully\n"
        )
        h = runner.parse_host_log(text)
        self.assertEqual(h["core_number"], 1)
        self.assertTrue(h["completed"])
        self.assertEqual(h["completed_loop_count"], 1)
        self.assertEqual(h["loop_output_checksums"]["1"]["0"], "0x1111111111111111")
        self.assertEqual(h["loop_output_checksums"]["1"]["1"], "0x2222222222222222")
        self.assertTrue(h["has_saved_output0"] and h["has_saved_output1"])
        self.assertFalse(h["per_task_hw_completion_exposed"])


class B1RunnerMockTest(unittest.TestCase):
    def _freeze(self, root: Path, out0, out1, distinct: bool = True) -> Path:
        import numpy as np
        inputs = []
        for i in range(2):
            p = root / ("input%d.bin" % i); p.write_bytes(("input%d" % i).encode())
            inputs.append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        expected = []
        for i, arr in enumerate((out0, out1)):
            p = root / ("expected%d.npy" % i); np.save(p, arr)
            expected.append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                             "budget": 0.1})
        model = root / "model.bin"; model.write_bytes(b"model")
        weight = root / "weight.bin"; weight.write_bytes(b"weight")
        health = {"oracle": runner.ob.HEALTH_ORACLE}
        for name, content in (("model", b"hm"), ("weight", b"hw"), ("input", b"hi")):
            p = root / ("health-%s.bin" % name); p.write_bytes(content)
            health[name] = {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        health["executable"] = {"path": sys.executable,
                                "sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()}
        f = {
            "candidate": {
                "model": {"path": str(model), "sha256": hashlib.sha256(model.read_bytes()).hexdigest()},
                "weight": {"path": str(weight), "sha256": hashlib.sha256(weight.read_bytes()).hexdigest()},
                "inputs": inputs, "expected": expected, "single_output": False,
                "require_distinct_outputs": distinct, "core_mask": "0x2", "loops": 1,
                "timeout_s": 20,
            },
            "health": health,
        }
        p = root / "freeze.json"; p.write_text(json.dumps(f)); return p

    def _run(self, out0, out1, distinct=True):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fp = self._freeze(root, np.asarray(out0, dtype=np.float32),
                              np.asarray(out1, dtype=np.float32), distinct)
            outd = root / "run"
            calls = []
            health_kwargs = []
            class FakePopen:
                returncode = 0
                def __init__(self, cmd, cwd=None, stdout=None, stderr=None, stdin=None, **kw):
                    calls.append(cmd)
                    cwd = Path(cwd)
                    np.save(cwd / "rt_output0.npy", np.asarray(out0, dtype=np.float32))
                    np.save(cwd / "rt_output1.npy", np.asarray(out1, dtype=np.float32))
                    stdout.write((b"Core number: 1\n"
                                  b"Loop 1 output[0] baseline checksum: 0x1111111111111111\n"
                                  b"Loop 1 output[1] baseline checksum: 0x2222222222222222\n"
                                  b"Saved output[0] to rt_output0.npy\n"
                                  b"Saved output[1] to rt_output1.npy\n"
                                  b"All 1 loops completed successfully\n"))
                    stdout.flush()
                def wait(self, timeout=None): return 0
                def kill(self): pass
            old = sys.argv
            buf = io.StringIO()
            try:
                sys.argv = ["runner", "--freeze", str(fp), "--out-dir", str(outd), "--tag", "t"]
                def fake_health(*args, **kwargs):
                    health_kwargs.append(kwargs)
                    return {"ok": True, "checksum": runner.ob.HEALTH_ORACLE}
                with mock.patch.object(runner.ob, "health_check", side_effect=fake_health), \
                     mock.patch.object(runner, "check_mask_declaration",
                                       return_value={"header_npu": 1, "core_mask_bits": 1}), \
                     mock.patch.object(runner.subprocess, "Popen", FakePopen), \
                     contextlib.redirect_stdout(buf):
                    rc = runner.main()
            finally:
                sys.argv = old
            rec = json.loads((outd / "ours-t.json").read_text())
            if health_kwargs:
                self.assertIsInstance(health_kwargs[0].get("executable"), str)
                self.assertIsInstance(health_kwargs[0].get("model"), str)
            return rc, rec, len(calls)

    def test_two_output_pass_calls_device_once(self):
        import numpy as np
        a = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
        b = a + 10.0
        rc, rec, calls = self._run(a, b)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 1)
        self.assertEqual(rec["verdict"], "PASS")
        self.assertTrue(all(x["within_budget"] for x in rec["compare"]))
        self.assertTrue(rec["distinct"]["outputs_distinct"])
        self.assertEqual(rec["host"]["core_number"], 1)
        self.assertFalse(rec["per_task_hw_completion_exposed"])

    def test_cross_contamination_fails(self):
        import numpy as np
        a = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
        rc, rec, calls = self._run(a, a)
        self.assertNotEqual(rc, 0)
        self.assertEqual(calls, 1)
        self.assertEqual(rec["verdict"], "FAIL")
        self.assertFalse(rec["distinct"]["outputs_distinct"])


class B1AuditArtifactTest(unittest.TestCase):
    def test_real_candidate_audit_passes(self):
        req = [B1 / "b1-scmtc-audit.json", B1 / "b1-scmtc-build.json",
               B1 / "dual-command-provenance.json", B1 / "reference-check-task0.json",
               B1 / "reference-check-task1.json"]
        if not all(p.exists() for p in req):
            self.skipTest("B1 audit artifacts absent")
        rec = json.loads((B1 / "b1-scmtc-audit.json").read_text())
        self.assertEqual(rec["status"], "PASS")
        self.assertEqual(rec["checks"]["two_tasks_same_core"]["task_plan_cores"], [0, 0])
        self.assertEqual(rec["checks"]["command_segments_exact_source"]["candidate_segment_sha256"][0],
                         rec["checks"]["command_segments_exact_source"]["source_command_sha256"])


if __name__ == "__main__":
    unittest.main()
