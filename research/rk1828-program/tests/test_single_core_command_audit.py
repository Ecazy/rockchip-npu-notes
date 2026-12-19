"""Offline tests for tools/rk1828_single_core_command_audit.py.

No device, no network, no runtime API.  The asset-backed tests reuse the
archived E43 command + plan and the M1 single-task logical-core0/physical-core1
carrier; they are skipped if the archives or the FlatBuffer bindings are absent.
"""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_single_core_command_audit as audit_mod  # noqa: E402

M1D = ROOT / "results" / "2026-11-27-m1-dualcore"
E43 = ROOT / "results" / "2026-11-24-minconv" / "e43-blind20x14"

SINGLE = M1D / "m1-single-core0-mask1.rknn"
DUAL = M1D / "m1-dualcore-r3.rknn"
FREEZE = M1D / "freeze-single-core0-mask1.json"
RUN_DIR = M1D / "run-single-core0-mask1" / "m1"
PLAN = E43 / "trace-20x14-predicted.json"
SOURCE = E43 / "ours-20x14.rknn"
EMITTER_BUILD = E43 / "ours-20x14-build.json"
VENDOR = E43 / "target" / "model.rknn"

# Hash of the serialized NNRV command image, not of the whole .rknn file.
E43_COMMAND_SHA = "0cc09357c2a434977eba42830c796a0122ae6027eda4af5ee6f3776d2fafc87d"


def _fbs_available() -> bool:
    try:
        import rk1828_min_container  # noqa: F401
        from rknn.fbs.Header import Header  # noqa: F401
        return True
    except Exception:
        return False


def _assets_available() -> bool:
    return (_fbs_available()
            and all(p.exists() for p in
                    (SINGLE, DUAL, FREEZE, RUN_DIR, PLAN, SOURCE, EMITTER_BUILD, VENDOR)))


def _jal(rd: int, target: int, pc: int) -> bytes:
    imm = (target - pc) & 0x1FFFFF
    word = (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21
            | ((imm >> 11) & 1) << 20 | ((imm >> 12) & 0xFF) << 12
            | ((rd & 31) << 7) | 0x6F)
    return struct.pack("<I", word)


def _lui(rd: int, imm20: int) -> bytes:
    return struct.pack("<I", ((imm20 & 0xFFFFF) << 12) | ((rd & 31) << 7) | 0x37)


def _addi(rd: int, rs1: int, imm: int) -> bytes:
    return struct.pack("<I", ((imm & 0xFFF) << 20) | ((rs1 & 31) << 15)
                       | ((rd & 31) << 7) | 0x13)


class AuditHelpersTest(unittest.TestCase):
    """Pure byte-level safety helpers; no archives required."""

    def test_self_loop_is_not_a_cave(self):
        res = audit_mod.scan_control_transfers(b"\x6f\x00\x00\x00", 0x1000)
        self.assertTrue(res["decoded"])
        self.assertEqual(res["out_of_range"], [])
        self.assertEqual(res["indirect"], [])
        self.assertEqual(len(res["direct_ok"]), 1)

    def test_out_of_range_jal_is_flagged(self):
        prog = _jal(0, 0x1800, 0x1000)
        res = audit_mod.scan_control_transfers(prog, 0x1000)
        self.assertEqual(len(res["out_of_range"]), 1)
        self.assertEqual(res["out_of_range"][0]["target"], "0x1800")

    def test_indirect_transfer_is_unresolved_not_guessed(self):
        # jalr x0, 0(x5)
        jalr = struct.pack("<I", (5 << 15) | 0x67)
        res = audit_mod.scan_control_transfers(jalr, 0x1000)
        self.assertEqual(res["out_of_range"], [])
        self.assertEqual(len(res["indirect"]), 1)

    def test_raw_probe_marker_word_is_detected(self):
        marker = struct.pack("<I", 0xA5A5A5A5)
        hits = audit_mod.scan_probe_markers(marker, marker, 0x1000)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["kind"], "raw_word")

    def test_li_probe_marker_is_detected(self):
        # t1 = 0xA5A5A5A5 via lui t1, 0xa5a5a / addi t1, t1, 0x5a5
        prog = _lui(6, 0xA5A5A) + _addi(6, 6, 0x5A5)
        hits = audit_mod.scan_probe_markers(b"\0" * 16, prog, 0x1000)
        self.assertTrue(any(h["kind"] == "li_constant" for h in hits), hits)


@unittest.skipUnless(_assets_available(), "E43/M1 archives or FlatBuffer bindings absent")
class SingleCoreAuditTest(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.base = audit_mod.audit(
            model=SINGLE, plan=PLAN, source_model=SOURCE,
            emitter_build=EMITTER_BUILD, vendor_model=VENDOR,
            freeze=FREEZE, result_dir=RUN_DIR, core_mask="0x2")
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def kwargs(self, **overrides):
        base = dict(model=SINGLE, plan=PLAN, source_model=SOURCE,
                    emitter_build=EMITTER_BUILD, vendor_model=VENDOR,
                    freeze=FREEZE, result_dir=RUN_DIR, core_mask="0x2")
        base.update(overrides)
        return base

    def test_pass_archived_single_core_carrier(self):
        rec = self.base
        self.assertEqual(rec["status"], "PASS", rec["status_reasons"])
        self.assertEqual({k: v["status"] for k, v in rec["checks"].items()},
                         {k: "pass" for k in rec["checks"]})
        # exact command identity
        self.assertEqual(rec["command"]["command_image_sha256"], E43_COMMAND_SHA)
        self.assertEqual(rec["command"]["entry"], 0x1501C)
        self.assertEqual(rec["command"]["entry_runtime"], 0x1502C)
        self.assertEqual(rec["command"]["exec_params_sub"], 0x60)
        self.assertEqual(rec["command"]["exec_params_runtime"], 0x70)
        self.assertEqual(rec["command"]["io_slots"], {"io0": 0, "io1": 0})
        self.assertEqual(rec["command"]["segment_count"], 1)
        # generator source hash is whatever revision of OUR emitter is on disk; the frozen
        # revision is provenance metadata and may drift (CLAIMS "工具演进与归档 freeze 的可复核性")
        import hashlib
        from pathlib import Path as _P
        current = hashlib.sha256(
            _P(rec["generator"]["emitter"]["path"]).read_bytes()).hexdigest()
        self.assertEqual(rec["generator"]["emitter"]["sha256"], current)
        # provenance / safety / plan
        self.assertTrue(rec["provenance"]["from_our_emitter"])
        self.assertFalse(rec["provenance"]["vendor_command_copy"])
        self.assertEqual(rec["provenance"]["exact_reemission"]["mode"],
                         {"runtime_branch": True, "poll_simple": False, "branch_too": False})
        self.assertTrue(rec["safety"]["probe_free"])
        self.assertTrue(rec["safety"]["jal_cave_free"])
        self.assertTrue(rec["plan"]["match"])
        self.assertEqual(rec["plan"]["writes_expected"], 388)
        self.assertEqual(rec["plan"]["writes_matched"], 388)
        # single-core declaration
        self.assertTrue(rec["single_core"]["is_single_core"])
        ind = rec["single_core"]["indicators"]
        self.assertEqual(ind["header_npu"], 1)
        self.assertEqual(ind["npu_per_vrv"], 1)
        self.assertEqual(ind["task_count"], 1)
        self.assertEqual(ind["allocation_cores"], [0])
        self.assertEqual(ind["core_mask_bits"], 1)
        # numeric
        self.assertEqual(rec["numeric"]["shape"], [1, 16, 20, 14])
        self.assertTrue(rec["numeric"]["finite"])
        self.assertTrue(rec["numeric"]["within_budget"])
        self.assertAlmostEqual(rec["numeric"]["max_abs_diff"], 0.0006680488586425781)
        self.assertEqual(rec["checks"]["run_record"]["record_path"],
                         str(RUN_DIR / "ours-m1.json"))

    def test_missing_evidence_is_inconclusive_not_guessed(self):
        rec = audit_mod.audit(model=SINGLE)
        self.assertEqual(rec["status"], "INCONCLUSIVE")
        self.assertIsNone(rec["provenance"]["from_our_emitter"])
        self.assertIsNone(rec["provenance"]["vendor_command_copy"])
        for name in ("plan_match", "numeric", "run_record", "exact_reemission"):
            self.assertIn(rec["checks"][name]["status"], ("inconclusive", "not_evaluated"))

    def test_vendor_command_copy_is_rejected(self):
        rec = audit_mod.audit(**self.kwargs(vendor_model=SOURCE))
        self.assertEqual(rec["status"], "FAIL")
        self.assertTrue(rec["provenance"]["vendor_command_copy"])
        self.assertEqual(rec["checks"]["vendor_copy"]["status"], "fail")
        self.assertIn("byte-identical", str(rec["checks"]["vendor_copy"]["detail"]))

    def test_explicit_vendor_flag_is_rejected(self):
        build = json.loads(EMITTER_BUILD.read_text())
        build["command_vendor_copy"] = True
        p = self.tmp / "build-vendor-flag.json"
        p.write_text(json.dumps(build))
        rec = audit_mod.audit(**self.kwargs(emitter_build=p))
        self.assertEqual(rec["status"], "FAIL")
        self.assertEqual(rec["checks"]["vendor_copy"]["status"], "fail")

    def test_dual_core_is_rejected(self):
        rec = audit_mod.audit(model=DUAL)
        self.assertEqual(rec["status"], "FAIL")
        self.assertEqual(rec["checks"]["single_core"]["status"], "fail")
        self.assertFalse(rec["single_core"]["is_single_core"])
        self.assertEqual(rec["single_core"]["indicators"]["header_npu"], 2)
        self.assertEqual(rec["single_core"]["indicators"]["nnrv_segments"], 2)

    def test_non_finite_output_is_rejected(self):
        import numpy as np
        expected = np.load(FREEZE.parent / "reference-a-variant.npy").astype("float32")
        bad = expected.copy()
        bad.flat[0] = np.inf
        p = self.tmp / "out-nonfinite.npy"
        np.save(p, bad)
        rec = audit_mod.audit(**self.kwargs(output=p))
        self.assertEqual(rec["status"], "FAIL")
        self.assertEqual(rec["checks"]["numeric"]["status"], "fail")
        self.assertFalse(rec["numeric"]["finite"])

    def test_bad_shape_output_is_rejected(self):
        import numpy as np
        bad = np.zeros((1, 16, 20, 13), dtype="float32")
        p = self.tmp / "out-badshape.npy"
        np.save(p, bad)
        rec = audit_mod.audit(**self.kwargs(output=p))
        self.assertEqual(rec["status"], "FAIL")
        self.assertEqual(rec["checks"]["numeric"]["status"], "fail")
        self.assertFalse(rec["numeric"]["shape_ok"])
        self.assertFalse(rec["numeric"]["declared_shape_ok"])

    def test_freeze_hash_mismatch_is_rejected(self):
        fz = json.loads(FREEZE.read_text())
        fz["candidate"]["model"]["sha256"] = "0" * 64
        p = self.tmp / "freeze-bad-model.json"
        p.write_text(json.dumps(fz))
        rec = audit_mod.audit(**self.kwargs(freeze=p))
        self.assertEqual(rec["status"], "FAIL")
        self.assertEqual(rec["checks"]["freeze_assets"]["status"], "fail")
        self.assertTrue(any("mismatch" in str(x) or "!= frozen"
                            for x in rec["checks"]["freeze_assets"]["detail"]))

    def test_emitter_build_hash_mismatch_is_rejected(self):
        build = json.loads(EMITTER_BUILD.read_text())
        build["patched_sha256"] = "0" * 64
        p = self.tmp / "build-bad-hash.json"
        p.write_text(json.dumps(build))
        rec = audit_mod.audit(**self.kwargs(emitter_build=p))
        self.assertEqual(rec["status"], "FAIL")
        self.assertEqual(rec["checks"]["emitter_build_binding"]["status"], "fail")
        self.assertFalse(rec["provenance"]["from_our_emitter"])

    def test_expected_emitter_hash_pin_is_reported_then_enforced_under_strict(self):
        """Tool pins report drift by default and fail only under the strict switch."""
        import os
        rec = audit_mod.audit(**self.kwargs(expected_emitter_sha256="0" * 64))
        self.assertEqual(rec["checks"]["source_hashes"].get("tool_drift") is not None, True)
        self.assertEqual(rec["status"], "PASS")
        os.environ["RK1828_STRICT_TOOL_PINS"] = "1"
        try:
            strict = audit_mod.audit(**self.kwargs(expected_emitter_sha256="0" * 64))
        finally:
            os.environ.pop("RK1828_STRICT_TOOL_PINS", None)
        self.assertEqual(strict["status"], "FAIL")
        self.assertEqual(strict["checks"]["source_hashes"]["status"], "fail")


    def test_raw_command_input_is_supported_but_single_core_inconclusive(self):
        src = audit_mod._load_container(SINGLE)
        cmd_path = self.tmp / "command.bin"
        cmd_path.write_bytes(src["command_image"])
        rec = audit_mod.audit(command=cmd_path, plan=PLAN, source_model=SOURCE,
                              emitter_build=EMITTER_BUILD, vendor_model=VENDOR)
        self.assertEqual(rec["command"]["command_image_sha256"], E43_COMMAND_SHA)
        self.assertEqual(rec["checks"]["command_structure"]["status"], "pass")
        self.assertEqual(rec["checks"]["plan_match"]["status"], "pass")
        self.assertEqual(rec["checks"]["exact_reemission"]["status"], "pass")
        self.assertEqual(rec["checks"]["single_core"]["status"], "inconclusive")
        self.assertEqual(rec["status"], "INCONCLUSIVE")

    def test_json_serializable(self):
        json.dumps(self.base)

    def _run_record_case(self):
        root = Path(self.tmp) / ("record-case-%d" % len(list(Path(self.tmp).iterdir())))
        run = root / "m1"
        run.mkdir(parents=True)
        out = run / "out-t.npy"
        out.write_bytes(b"npy")
        rec = {
            "verdict": "PASS", "rc": 0, "out0_fresh": True,
            "out0": str(out.resolve()),
            "health_before": {"ok": True, "checksum": audit_mod.HEALTH_ORACLE,
                              "exit_code": 0},
            "health_after": {"ok": True, "checksum": audit_mod.HEALTH_ORACLE,
                             "exit_code": 0},
            "compare0": {"exists": True, "shape_ok": True, "finite": True,
                         "within_budget": True, "max_abs_diff": 0.0},
        }
        serial = {"verdict": "PASS", "ok": True, "record_fresh": True,
                  "child_exit_code": 0}
        (run / "ours-t.json").write_text(json.dumps(rec))
        (root / "m1-serial-t.json").write_text(json.dumps(serial))
        return root, run, out, rec, serial

    def test_complete_run_record_passes(self):
        root, run, out, rec, _ = self._run_record_case()
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "pass", res)

    def test_null_verdict_is_inconclusive(self):
        root, run, out, rec, _ = self._run_record_case()
        rec["verdict"] = None
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)

    def test_null_rc_is_inconclusive(self):
        root, run, out, rec, _ = self._run_record_case()
        rec["rc"] = None
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)

    def test_null_freshness_is_inconclusive(self):
        root, run, out, rec, _ = self._run_record_case()
        rec["out0_fresh"] = None
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)

    def test_all_three_null_fields_do_not_pass(self):
        root, run, out, rec, _ = self._run_record_case()
        rec["verdict"] = None
        rec["rc"] = None
        rec["out0_fresh"] = None
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)
        self.assertNotEqual(res["status"], "pass")

    def test_invalid_rc_type_is_fail(self):
        root, run, out, rec, _ = self._run_record_case()
        rec["rc"] = "0"
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "fail", res)

    def test_minimal_pass_record_is_inconclusive(self):
        root, run, out, rec, _ = self._run_record_case()
        (run / "ours-t.json").write_text(json.dumps({"verdict": "PASS"}))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)
        self.assertTrue(any("out0_fresh" in str(x) or "health_before" in str(x)
                            for x in res["detail"]))

    def test_zero_health_checksum_is_fail(self):
        root, run, out, rec, _ = self._run_record_case()
        rec["health_before"]["checksum"] = "0x0"
        rec["health_after"]["checksum"] = "0x0"
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "fail", res)

    def test_missing_serial_gate_is_inconclusive(self):
        root, run, out, rec, _ = self._run_record_case()
        (root / "m1-serial-t.json").unlink()
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)

    def test_output_record_binding_mismatch_is_fail(self):
        root, run, out, rec, _ = self._run_record_case()
        other = run / "other.npy"
        other.write_bytes(b"other")
        res = audit_mod.check_run_record(run, other, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "fail", res)

    def test_missing_freshness_is_inconclusive(self):
        root, run, out, rec, _ = self._run_record_case()
        rec.pop("out0_fresh")
        (run / "ours-t.json").write_text(json.dumps(rec))
        res = audit_mod.check_run_record(run, out, {"record_diff_agrees": True})
        self.assertEqual(res["status"], "inconclusive", res)


if __name__ == "__main__":
    unittest.main()
