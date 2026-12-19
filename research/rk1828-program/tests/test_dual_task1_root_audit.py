"""Offline tests for the dual-Task task1 root-cause audit / candidate builder.

No device access and no execution: every test reads archived ``.rknn`` bytes, parses
Header/SubModel, or reserializes metadata.  The module-under-test is additionally
scanned for forbidden device entry points.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_dual_task1_root_audit as audit_tool  # noqa: E402
import rk1828_min_container as mc  # noqa: E402

M1 = ROOT / "results" / "2026-11-27-m1-dualcore"
R3 = M1 / "m1-dualcore-r3.rknn"
SAME_CORE = M1 / "m1-shared-marker-task1core0-r2.rknn"
VENDOR_LIKE = M1 / "m1-shared-marker-vendorlike.rknn"
VENDOR = ROOT / "results" / "2026-11-25-multicore-fit" / "core2-3op" / "target" / "model.rknn"
VENDOR_SHELL = ROOT / "results" / "2026-11-25-multicore-fit" / "core2-3op" / "self-built-shell.rknn"
PROBE = ROOT / "results" / "2026-11-25-task-binding" / "binding-probe-r3.rknn"
E43 = ROOT / "results" / "2026-11-24-minconv" / "e43-blind20x14" / "ours-20x14.rknn"

ARCHIVES_PRESENT = all(p.exists() for p in
                       (R3, SAME_CORE, VENDOR_LIKE, VENDOR, VENDOR_SHELL, PROBE, E43))


@unittest.skipUnless(ARCHIVES_PRESENT, "dual-task audit archives absent")
class AuditR3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = audit_tool.audit(str(R3), str(VENDOR))

    def test_structurally_complete_and_inconclusive(self):
        d = self.rec["decision"]
        self.assertEqual(d["structural_completeness"], "PASS")
        self.assertFalse(d["freezeable"])
        self.assertEqual(d["verdict"], "INCONCLUSIVE")
        # Every task1 independent-output / allocation / command / weight check passes.
        self.assertTrue(all(v is True for v in self.rec["focus_checks"].values()),
                        self.rec["focus_checks"])
        self.assertTrue(all(v is True for v in self.rec["command_segments"]["checks"].values()),
                        self.rec["command_segments"]["checks"])
        self.assertTrue(all(v is True for v in self.rec["weight_layout"]["checks"].values()),
                        self.rec["weight_layout"]["checks"])

    def test_r3_passes_all_vendor_reference_checks(self):
        checks = self.rec["vendor_reference_checks"]["checks"]
        self.assertEqual(len(checks), 20)
        self.assertTrue(all(v is True for v in checks.values()), checks)

    def test_blockers_name_the_runtime_side_unknown(self):
        blockers = " ".join(self.rec["decision"]["blockers"])
        self.assertIn("runtime-side", blockers)
        self.assertIn("no static invariant is violated", blockers)

    def test_task1_output_binding_is_complete(self):
        s = self.rec["summary"]
        task1 = s["tasks"][1]
        self.assertEqual(task1["outputs"], [3])
        self.assertEqual(task1["plan_core"], 1)
        out1 = s["tensors"][3]
        self.assertEqual(out1["category"], 2)
        self.assertEqual(out1["plan_core"], 1)
        self.assertEqual(out1["plan_offset"], 0)
        self.assertEqual(task1["memory_info"]["outputs"], [out1["plan_size"]])
        self.assertEqual(s["graph_outputs"], [1, 3])
        self.assertEqual(len(s["header_outputs"]), 2)
        self.assertEqual(
            [(h["name"], h["plan_core"], h["plan_offset"]) for h in s["header_outputs"]],
            [("output0", 0, 0), ("output1", 1, 0)])

    def test_both_command_chunks_are_the_validated_e43_program(self):
        e43 = audit_tool.load_container(str(E43))
        segs = self.rec["command_segments"]["segments"]
        self.assertEqual(len(segs), 2)
        for seg in segs:
            self.assertEqual(seg["nnrv_magic"], "NNRV")
            self.assertEqual(seg["exec_params_magic"], "DMXE")
            self.assertEqual(seg["local_exec_params_nnrv_relative"], 0x60)
            self.assertTrue(0 <= seg["local_entry_nnrv_relative"] < seg["segment_size"])
            self.assertEqual(seg["exec_params_io_addr_file_values"],
                             ["0x0000000000000000"] * 4)
            # Both task chunks are byte-identical to the blind-validated single-task E43
            # command; the command image is therefore not corrupt or truncated.
            self.assertEqual(seg["command_sha256"], e43["command_sha256"])
        self.assertEqual(segs[0]["command_sha256"], segs[1]["command_sha256"])

    def test_audit_is_json_serializable_and_renders(self):
        json.dumps(self.rec, default=mc.json_default)
        md = audit_tool.render_markdown(self.rec)
        self.assertIn("structural completeness", md)
        self.assertIn("INCONCLUSIVE", md)


@unittest.skipUnless(ARCHIVES_PRESENT, "dual-task audit archives absent")
class CrossCarrierCompareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = {"r3": str(R3), "vendor": str(VENDOR), "vendor_shell": str(VENDOR_SHELL),
                 "same_core": str(SAME_CORE), "vendor_like": str(VENDOR_LIKE),
                 "probe": str(PROBE)}
        cls.rec = audit_tool.compare_carriers(paths)

    def test_base_is_r3(self):
        self.assertEqual(self.rec["base_name"], "r3")
        self.assertEqual(self.rec["missing"], [])

    def test_summaries_capture_the_known_carrier_shapes(self):
        s = self.rec["summaries"]
        # R3: dual core, independent output1, per-core allocations.
        self.assertEqual(s["r3"]["header_npu"], 2)
        self.assertEqual(s["r3"]["npu_per_vrv"], 2)
        self.assertEqual(s["r3"]["graph_outputs"], [1, 3])
        self.assertEqual([t["outputs"] for t in s["r3"]["tasks"]], [[1], [3]])
        self.assertEqual([a["core"] for a in s["r3"]["allocs"]], [0, 1])
        # Vendor core2-3op: dual core but ONE shared graph output; task1 outputs [1].
        self.assertEqual(s["vendor"]["header_npu"], 2)
        self.assertEqual(s["vendor"]["npu_per_vrv"], 2)
        self.assertEqual(s["vendor"]["graph_outputs"], [1])
        self.assertEqual([t["outputs"] for t in s["vendor"]["tasks"]], [[1], [1]])
        self.assertEqual(len(s["vendor"]["tensors"]), 7)
        # Self-built shell preserves the vendor metadata exactly.
        self.assertEqual(s["vendor_shell"]["graph_outputs"], [1])
        self.assertEqual(s["vendor_shell"]["npu_per_vrv"], 2)
        # C-169: same-core0 dual Task, one allocation, absolute task1 command offset.
        self.assertEqual(s["same_core"]["header_npu"], 1)
        self.assertEqual(s["same_core"]["npu_per_vrv"], 1)
        self.assertEqual([a["core"] for a in s["same_core"]["allocs"]], [0])
        self.assertEqual(s["same_core"]["allocs"][0]["cmd"], 254976)
        self.assertEqual(s["same_core"]["tasks"][1]["commands"], [[127488, 127488]])
        # C-170 vendor-like: 7 tensors, dual core allocations, shared output0.
        self.assertEqual(s["vendor_like"]["header_npu"], 2)
        self.assertEqual(len(s["vendor_like"]["tensors"]), 7)
        self.assertEqual([t["outputs"] for t in s["vendor_like"]["tasks"]], [[1], [1]])
        # Binding probe: the only carrier that published a sparse task1 record into
        # output1 uses an independent output1 but non-vendor ids/names/internals.
        self.assertEqual([t["outputs"] for t in s["probe"]["tasks"]], [[1], [3]])
        self.assertEqual([t["id"] for t in s["probe"]["tasks"]], [0, 1])

    def test_vendor_diff_findings_include_independent_output_and_shadow_io(self):
        findings = {f["path"]: f for f in self.rec["diffs_vs_base"]["vendor"]["findings"]}
        self.assertIn("cg.outputs", findings)
        self.assertEqual(findings["cg.outputs"]["base"], [1, 3])
        self.assertEqual(findings["cg.outputs"]["other"], [1])
        # The vendor tensor table has 7 entries with per-task shadow I/O; R3 has 5.
        tensors = findings["cg.tensors"]["other"]
        names = [t["name"] for t in tensors]
        categories = [t["category"] for t in tensors]
        self.assertIn("core1_fake_in", names)
        self.assertIn("core1_fake_out", names)
        self.assertIn(3, categories)          # category-3 input staging tensor
        self.assertEqual(len(findings["cg.tensors"]["base"]), 5)

    def test_vendor_task1_memory_info_points_at_shadow_io(self):
        """Vendor task1 declares Task.outputs=[1] but memory_info.outputs=[512]; that
        size belongs to the core1_fake_out shadow tensor, not to the graph output."""
        findings = {f["path"]: f for f in self.rec["diffs_vs_base"]["vendor"]["findings"]}
        vendor_tasks = findings["cg.tasks"]["other"]
        tensors = findings["cg.tensors"]["other"]
        t1 = vendor_tasks[1]
        self.assertEqual(t1["outputs"], [1])
        self.assertEqual(t1["meminfo_outputs"], [512])
        fake_out = [t for t in tensors if t["name"] == "core1_fake_out"][0]
        self.assertEqual(fake_out["plan_size"], 512)
        # R3 instead binds task1 to its independent graph output with matching size.
        r3_t1 = findings["cg.tasks"]["base"][1]
        self.assertEqual(r3_t1["outputs"], [3])
        self.assertEqual(r3_t1["meminfo_outputs"], [9216])

    def test_same_core_diff_has_no_second_output(self):
        findings = {f["path"]: f for f in self.rec["diffs_vs_base"]["same_core"]["findings"]}
        self.assertEqual(findings["header.hardware.npu"]["other"], 1)
        self.assertEqual(findings["cg.outputs"]["other"], [1])

    def test_compare_renders(self):
        md = audit_tool.render_markdown(self.rec)
        self.assertIn("Cross-carrier comparison", md)


@unittest.skipUnless(ARCHIVES_PRESENT, "dual-task audit archives absent")
class CandidateBuilderTest(unittest.TestCase):
    def _build(self, variable):
        tmp = tempfile.mkdtemp(prefix="rk1828-cand-")
        out = Path(tmp) / ("%s.rknn" % variable)
        rec = audit_tool.build_candidate(str(R3), variable, str(out))
        return rec, out

    def test_every_declared_variable_is_a_proven_single_variable_edit(self):
        for variable, spec in audit_tool.CANDIDATES.items():
            with self.subTest(variable=variable):
                rec, out = self._build(variable)
                self.assertTrue(out.exists())
                self.assertTrue(rec["exactly_declared_edits"])
                expected = sorted(audit_tool._canonical_path(p) for p, _ in spec["edits"])
                self.assertEqual(sorted(r["path"] for r in rec["semantic_leaf_diff"]),
                                 expected)
                # The command image and weight file are byte-identical to R3; only the
                # FBS metadata changed.
                self.assertTrue(rec["command_unchanged"])
                self.assertTrue(rec["weight_unchanged"])
                self.assertEqual(rec["candidate"]["model_sha256"],
                                 audit_tool.sha256(out.read_bytes()))
                # Re-loading the candidate must reproduce the same decision.
                reloaded = audit_tool.audit(str(out))
                self.assertEqual(reloaded["decision"]["freezeable"], False)

    def test_no_candidate_is_freezeable_and_each_has_a_blocker(self):
        for variable in audit_tool.CANDIDATES:
            with self.subTest(variable=variable):
                rec, _ = self._build(variable)
                self.assertFalse(rec["freezeable"])
                self.assertTrue(rec["blockers"])
                self.assertFalse(any("none" == b for b in rec["blockers"]))

    def test_output1_tensor_core_0_fails_the_task1_output_plan_core_check(self):
        rec, _ = self._build("output1-tensor-core-0")
        self.assertFalse(rec["static"]["all_pass"])
        self.assertFalse(rec["static"]["focus_checks"]["task1_output_plan_core_matches_task"])
        self.assertEqual(rec["verdict"], "CANDIDATE_STATICALLY_INVALID")
        # Two semantic leaves move, but they are the header mirror of one variable.
        self.assertEqual(len(rec["declared_edits"]), 2)

    def test_task1_cmd_absolute_offset_falls_outside_core1_allocation(self):
        rec, _ = self._build("task1-cmd-absolute-offset")
        self.assertFalse(rec["static"]["all_pass"])
        self.assertFalse(
            rec["static"]["focus_checks"]["task_declared_command_ranges_within_alloc"])
        self.assertEqual(rec["verdict"], "CANDIDATE_STATICALLY_INVALID")

    def test_task1_id_1_is_contradicted_by_the_vendor_carrier(self):
        rec, _ = self._build("task1-id-1")
        self.assertTrue(rec["static"]["all_pass"])
        self.assertFalse(rec["freezeable"])
        self.assertIn("contradicted", " ".join(rec["blockers"]))

    def test_unknown_variable_and_unknown_path_are_rejected(self):
        with self.assertRaises(SystemExit):
            audit_tool.build_candidate(str(R3), "does-not-exist",
                                       str(Path(tempfile.mkdtemp()) / "x.rknn"))
        c = audit_tool.load_container(str(R3))
        root = audit_tool.semantic_root(c)
        with self.assertRaises(KeyError):
            audit_tool.apply_edit(root, "task[1].not_a_field", 1)
        with self.assertRaises(KeyError):
            audit_tool.apply_edit(root, "tensor[99].plan_core", 0)


class OfflineGuardTest(unittest.TestCase):
    """The audit tool must not be able to touch a device."""

    FORBIDDEN = ("subprocess", "socket", "rknn3_model_test", "rknn-console",
                 "rknn-smi", "rknn3_api", "librknn3", "rknn3_run",
                 "rk1828_run_ours", "rk1828_onboard", "rk1828_serial_calib")

    def test_no_forbidden_device_entry_points(self):
        src = Path(audit_tool.__file__).read_text(encoding="utf-8")
        import re
        # Ignore the docstring's explanatory mentions by only scanning import lines and
        # executable string literals that look like calls.
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            for token in self.FORBIDDEN:
                if token in ("subprocess", "socket"):
                    self.assertNotIn("import " + token, stripped,
                                     "%s imports %s" % (audit_tool.__file__, token))
                self.assertNotIn('"%s"' % token, stripped)
                self.assertNotIn("'%s'" % token, stripped)

    def test_only_offline_modules_are_imported(self):
        src = Path(audit_tool.__file__).read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), 1):
            if line.lstrip().startswith(("import ", "from ")):
                for bad in ("subprocess", "socket", "http", "urllib", "requests"):
                    self.assertNotIn(bad, line, "line %d imports %s" % (lineno, bad))


if __name__ == "__main__":
    unittest.main()


class NumericScanTest(unittest.TestCase):
    """The probe-free numeric scan (no device, no markers)."""

    def _write(self, arr):
        import numpy as np
        d = tempfile.mkdtemp(prefix="rk1828-scan-")
        p = Path(d) / "x.npy"
        np.save(p, arr)
        return p

    def test_all_zero_output_has_no_shifted_copy(self):
        import numpy as np
        rng = np.random.default_rng(0)
        expected = rng.standard_normal((16,)).astype("float32")
        out = np.zeros((16,), dtype="float32")
        rec = audit_tool.numeric_scan(self._write(out), self._write(expected))
        self.assertTrue(rec["all_zero"])
        self.assertEqual(rec["nonzero"], 0)
        self.assertFalse(rec["shift_scan"]["expected"]["any_shift_within_1e-3"])

    def test_shifted_copy_is_detected(self):
        import numpy as np
        rng = np.random.default_rng(1)
        expected = rng.standard_normal((64,)).astype("float32")
        shifted = np.concatenate([np.zeros(8, "float32"), expected[:-8]])
        rec = audit_tool.numeric_scan(self._write(shifted), self._write(expected))
        self.assertFalse(rec["all_zero"])
        scan = rec["shift_scan"]["expected"]
        self.assertEqual(scan["best_shift_elements"], 8)
        self.assertLess(scan["best_max_abs_diff"], 1e-6)
        self.assertTrue(scan["any_shift_within_1e-3"])
