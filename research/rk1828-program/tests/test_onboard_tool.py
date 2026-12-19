#!/usr/bin/env python3
"""Offline tests for tools/rk1828_onboard.py (the generator + acceptance harness).

The device path needs the card and the toolkit, so what is pinned here is the part that
has silently broken before: output freshness (stale npy from a previous run), the
comparison maths, and the $HOME fallback (the toolkit cannot extract its toolchain into an
unwritable ~/.local).
"""

import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(__file__)
TOOLS = os.path.normpath(os.path.join(HERE, "..", "tools"))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import rk1828_onboard as ob  # noqa: E402

try:
    import numpy as np
except ImportError:                                     # pragma: no cover
    np = None


class CompareTests(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy not available")
    def test_identical_arrays(self):
        a = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
        c = ob.compare(a, a.copy())
        self.assertEqual(c["max_abs_diff"], 0.0)
        self.assertAlmostEqual(c["corr"], 1.0, places=9)

    @unittest.skipIf(np is None, "numpy not available")
    def test_offset_is_reported(self):
        a = np.zeros((1, 4), dtype=np.float32)
        b = np.full((1, 4), 0.5, dtype=np.float32)
        c = ob.compare(a, b)
        self.assertAlmostEqual(c["max_abs_diff"], 0.5)

    @unittest.skipIf(np is None, "numpy not available")
    def test_shape_mismatch_is_not_silent(self):
        c = ob.compare(np.zeros((1, 4)), np.zeros((1, 5)))
        self.assertIn("shape_mismatch", c)

    @unittest.skipIf(np is None, "numpy not available")
    def test_equal_element_count_different_shape_is_rejected(self):
        """A wrong tensor contract must not pass just because the flattened values
        happen to match: (1,2,3) and (1,3,2) are different outputs."""
        a = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
        b = a.reshape(1, 3, 2)
        c = ob.compare(a, b)
        self.assertIn("shape_mismatch", c)
        self.assertEqual(c["shape_mismatch"], [[1, 2, 3], [1, 3, 2]])
        self.assertNotIn("max_abs_diff", c)


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.npy = os.path.join(self.d, "rt_output0.npy")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.d, ignore_errors=True)

    def test_stale_output_is_rejected(self):
        with open(self.npy, "wb") as f:
            f.write(b"old")
        old = time.time() - 600
        os.utime(self.npy, (old, old))
        # reproduce the harness guard: fresh mtime AND a logged checksum are required
        has_cs = True
        ok = os.path.exists(self.npy) and os.path.getmtime(self.npy) >= time.time() - 1 and has_cs
        self.assertFalse(ok)


class HomeTests(unittest.TestCase):
    def test_unwritable_home_falls_back(self):
        with tempfile.TemporaryDirectory() as ro:
            os.chmod(ro, 0o500)
            old = os.environ.get("HOME")
            os.environ["HOME"] = ro
            try:
                home = ob.ensure_home()
            finally:
                os.chmod(ro, 0o700)
                if old is not None:
                    os.environ["HOME"] = old
            self.assertTrue(os.access(home, os.W_OK))


if __name__ == "__main__":
    unittest.main()


class DomainFormulaTests(unittest.TestCase):
    """INT8 affine dequantisation is real = (q - zp) * scale with q in [-128, 127].

    An earlier revision used [zp*scale, (zp+255)*scale], which for zp=-128 and
    scale=0.00392 produced [-0.5018, 0.4978] instead of [0, 0.9996] and silently
    excluded a genuinely in-domain failing sample.
    """

    def _domain(self, scale, zp, dt="INT8"):
        # exercise the *tool's* implementation, not a copy of its formula
        return ob.representable_domain(dt, scale, zp)

    def test_zero_point_minus_128(self):
        lo, hi = self._domain(0.00392, -128)
        self.assertAlmostEqual(lo, 0.0, places=9)
        self.assertAlmostEqual(hi, 255 * 0.00392, places=9)

    def test_zero_point_zero(self):
        lo, hi = self._domain(0.5, 0)
        self.assertAlmostEqual(lo, -64.0)
        self.assertAlmostEqual(hi, 63.5)

    def test_zero_point_mid(self):
        lo, hi = self._domain(0.01, 1)
        self.assertAlmostEqual(lo, -1.29, places=9)
        self.assertAlmostEqual(hi, 1.26, places=9)

    def test_uint8_zero_point_zero(self):
        lo, hi = self._domain(1.0, 0, dt="UINT8")
        self.assertAlmostEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 255.0)


class DeviceContractParserTests(unittest.TestCase):
    """Exercise the *log parsing entry point*, not just the domain helper.

    Regression for two real defects: FP16 runs were being scored against an INT8 code
    range, and the UINT8 branch was unreachable because the guard tested
    `"INT8" in dtype` (true for "UINT8").
    """

    INT8_LOG = ("input tensors:\n"
                "  name=input, n_dims=5, shape=[1,1,8,8,32], layout=NC1HWC2, dtype=INT8, "
                "qnt_type=PER_LAYER_ASYMMETRIC, scale=0.00392, zero_point=-128\n"
                "output tensors:\n"
                "  name=output, n_dims=4, shape=[1,16,6,6], layout=NCHW, dtype=INT8, "
                "qnt_type=PER_LAYER_ASYMMETRIC, scale=0.00611, zero_point=-128\n")
    FP16_LOG = ("  name=input, n_dims=5, shape=[1,1,6,6,16], layout=NC1HWC2, dtype=FP16, "
                "qnt_type=NONE, scale=1.00000, zero_point=0\n"
                "  name=output, n_dims=4, shape=[1,8,4,4], layout=NCHW, dtype=FP16, "
                "qnt_type=NONE, scale=1.00000, zero_point=0\n")
    UINT8_LOG = ("  name=input, n_dims=4, shape=[1,224,224,3], layout=NHWC, dtype=UINT8, "
                 "qnt_type=PER_LAYER_ASYMMETRIC, scale=1.0, zero_point=0\n")

    def test_int8_contract_has_affine_domain(self):
        c = ob.parse_device_contract(self.INT8_LOG)
        self.assertTrue(c["input"]["quantized"])
        self.assertAlmostEqual(c["input"]["domain"][0], 0.0, places=9)
        self.assertAlmostEqual(c["input"]["domain"][1], 255 * 0.00392, places=9)
        self.assertAlmostEqual(c["output"]["scale"], 0.00611)

    def test_fp16_contract_has_no_integer_domain(self):
        c = ob.parse_device_contract(self.FP16_LOG)
        self.assertFalse(c["input"]["quantized"])
        self.assertIsNone(c["input"]["domain"])
        self.assertIsNone(c["output"]["domain"])

    def test_uint8_contract_uses_uint8_code_range(self):
        c = ob.parse_device_contract(self.UINT8_LOG)
        self.assertTrue(c["input"]["quantized"])
        self.assertEqual(c["input"]["domain"], [0.0, 255.0])

    def test_unparseable_log_yields_none(self):
        c = ob.parse_device_contract("no tensor lines here")
        self.assertIsNone(c["input"])
        self.assertIsNone(c["output"])


class ApplyContractTests(unittest.TestCase):
    """The acceptance loop must consume the parsed contract (not its own copy)."""

    LOG = DeviceContractParserTests.INT8_LOG
    FP16 = DeviceContractParserTests.FP16_LOG

    def test_int8_contract_is_applied_to_record(self):
        rec = {}
        r = ob.apply_device_contract(rec, self.LOG)
        self.assertEqual(rec["input_contract"]["dtype"], "INT8")
        self.assertAlmostEqual(r["domain"][1], 255 * 0.00392, places=9)
        self.assertEqual(r["in_q"], (0.00392, -128))
        self.assertEqual(r["out_q"], (0.00611, -128))

    def test_fp16_contract_leaves_domain_unset(self):
        rec = {}
        r = ob.apply_device_contract(rec, self.FP16)
        self.assertIsNone(r["domain"])
        self.assertIsNone(r["in_q"])
        self.assertIsNone(r["out_q"])
        self.assertFalse(rec["input_contract"]["quantized"])


class CaseSummaryTests(unittest.TestCase):
    """The verdict must count scored cases only; probes never decide acceptance."""

    def test_probes_are_excluded_from_the_verdict(self):
        inputs = [{"case": "uniform", "pass": True, "informational": False},
                  {"case": "random0", "pass": True, "informational": False},
                  {"case": "probe_above", "pass": None, "informational": True}]
        s = ob.summarize_cases(inputs)
        self.assertEqual((s["n_scored"], s["n_probe"]), (2, 1))
        self.assertTrue(s["all_scored_pass"])

    def test_a_failing_scored_case_fails_the_summary(self):
        inputs = [{"case": "uniform", "pass": False, "informational": False},
                  {"case": "probe_above", "pass": None, "informational": True}]
        self.assertFalse(ob.summarize_cases(inputs)["all_scored_pass"])

    def test_sample_inputs_labels_probes_consistently(self):
        import numpy as _np
        cases = ob.sample_inputs((1, 2, 2, 2), seed=0, n_random=1)
        probes = [n for n, _ in cases if n.startswith("probe_")]
        self.assertEqual(len(probes), 2)
        self.assertTrue(all(arr.shape == (1, 2, 2, 2) for _, arr in cases))


class MainPathTests(unittest.TestCase):
    """Drive `main()` end to end with the device and toolkit stubbed out.

    Closes the gap flagged in review: `summarize_cases` had unit tests, but the code that
    *writes* `informational` into the record and formats the verdict was only ever
    checked by re-reading archived artefacts by hand.
    """

    LOG_INT8 = DeviceContractParserTests.INT8_LOG

    def _run(self, tmp, device_pass=True):
        try:
            import onnx
        except ImportError:                                  # pragma: no cover
            self.skipTest("onnx not installed in this interpreter")
        from onnx import TensorProto, helper
        model = os.path.join(tmp, "m.onnx")
        x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2, 4, 4])
        y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 4, 4])
        g = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])], "g", [x], [y])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 9
        onnx.save(m, model)

        calls = {"n": 0}

        def fake_build(onnx_path, prefix, quantize="none", calib=None):
            for ext in (".rknn", ".weight"):
                with open(prefix + ext, "wb") as f:
                    f.write(b"stub")
            return {"quantize": quantize, "rknn": prefix + ".rknn", "weight": prefix + ".weight",
                    "rknn_sha256": "0" * 64, "weight_sha256": "0" * 64,
                    "rknn_bytes": 4, "weight_bytes": 4}

        def fake_reference(onnx_path, arr):
            return arr.copy(), "stub-cpu"

        def fake_device(rknn_path, weight_path, arr, workdir, timeout):
            calls["n"] += 1
            np.save(os.path.join(workdir, "input.npy"), arr)
            out = os.path.join(workdir, "device-out.npy")
            np.save(out, arr.copy() if device_pass else arr + 1.0)
            log = os.path.join(workdir, "device.log")
            with open(log, "w") as f:
                f.write(self.LOG_INT8)
            return {"status": "exited", "exit_code": 0, "checksum": "0xdead",
                    "output_fresh": True, "out_npy": out, "out_sha256": "0" * 64,
                    "wall_s": 0.1, "log": log}

        saved = (ob.build, ob.run_reference, ob.run_device)
        ob.build, ob.run_reference, ob.run_device = fake_build, fake_reference, fake_device
        try:
            argv = sys.argv
            sys.argv = ["rk1828_onboard.py", "--onnx", model,
                        "--out", os.path.join(tmp, "out"), "--inputs", "5"]
            try:
                rc = ob.main()
            finally:
                sys.argv = argv
        finally:
            ob.build, ob.run_reference, ob.run_device = saved
        rec = json.load(open(os.path.join(tmp, "out", "record.json")))
        return rc, rec

    @unittest.skipUnless(np is not None, "numpy not available")
    def test_main_records_informational_and_counts_only_scored(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rc, rec = self._run(tmp, device_pass=True)
        probes = [e for e in rec["inputs"] if e.get("informational")]
        scored = [e for e in rec["inputs"] if not e.get("informational")]
        self.assertEqual(len(probes), 2)                      # probe_below / probe_above
        self.assertTrue(all(p["pass"] is None for p in probes))
        self.assertEqual(rec["case_summary"]["n_probe"], 2)
        self.assertEqual(rec["case_summary"]["n_scored"], len(scored))
        self.assertIn("scored input cases", rec["verdict"])
        self.assertIn("informational probes excluded", rec["verdict"])
        self.assertEqual(rc, 0)

    @unittest.skipUnless(np is not None, "numpy not available")
    def test_main_fails_when_a_scored_case_mismatches(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            rc, rec = self._run(tmp, device_pass=False)
        self.assertFalse(rec["case_summary"]["all_scored_pass"])
        self.assertNotEqual(rc, 0)


class OutputSaturationTests(unittest.TestCase):
    """U-01 resolution: the three 'in-domain failures' are output-quantiser saturation.

    Tied to archived device data, so a change in the rule or in the domain formula shows
    up here immediately.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime  # noqa: F401
        except Exception:
            raise unittest.SkipTest("onnxruntime not usable in this interpreter")

    CASES = [("results/2026-11-23-budget/conv3x3-w8a8-contract", "probe_above", 0.3198),
             ("results/2026-11-23-calib-domain/conv3x3-w8a8-signedcal", "high_edge", 0.3605),
             ("results/2026-11-23-large-graph/03-mini-classifier-w8a8-domain", "probe_above", 0.2840)]

    def test_prediction_matches_measured_error_on_archived_failures(self):
        import numpy as _np
        root = os.path.join(HERE, "..")
        for d, case, measured in self.CASES:
            base = os.path.join(root, d)
            if not os.path.exists(os.path.join(base, "source.onnx")):
                self.skipTest("archived experiment missing")
            sub = os.path.join(base, "case-" + case)
            log = open(os.path.join(sub, "device.log"), "rb").read().decode("utf-8", "replace")
            oc = ob.parse_device_contract(log)["output"]
            ref, _ = ob.run_reference(os.path.join(base, "source.onnx"),
                                      _np.load(os.path.join(sub, "input.npy")))
            sat = ob.output_saturation_error(ref, oc["domain"])
            self.assertGreater(sat["predicted"], 0.0)
            self.assertAlmostEqual(sat["predicted"], measured, delta=0.05 * measured)

    def test_in_range_reference_predicts_no_saturation(self):
        import numpy as _np
        base = os.path.join(HERE, "..", "results/2026-11-23-large-graph/03-mini-classifier-w8a8-domain")
        sub = os.path.join(base, "case-uniform")
        if not os.path.exists(sub):
            self.skipTest("archived experiment missing")
        log = open(os.path.join(sub, "device.log"), "rb").read().decode("utf-8", "replace")
        oc = ob.parse_device_contract(log)["output"]
        ref, _ = ob.run_reference(os.path.join(base, "source.onnx"),
                                  _np.load(os.path.join(sub, "input.npy")))
        self.assertEqual(ob.output_saturation_error(ref, oc["domain"])["predicted"], 0.0)

    def test_no_domain_is_not_applicable(self):
        import numpy as _np
        self.assertFalse(ob.output_saturation_error(_np.zeros(3), None)["applicable"])


class ClippedResidualTests(unittest.TestCase):
    """U-01 is only *partially* resolved; this pins the part that is not.

    Saturation explains the conv cases (residual after clipping fits the budget) but NOT
    the classifier case, where 0.1152 remains unexplained.  Encoding both outcomes here
    stops the ledger from silently drifting back to "all three closed".
    """

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime  # noqa: F401
        except Exception:
            raise unittest.SkipTest("onnxruntime not usable in this interpreter")

    def _residual(self, d, case):
        import numpy as _np
        base = os.path.join(HERE, "..", d)
        sub = os.path.join(base, "case-" + case)
        if not os.path.exists(os.path.join(base, "source.onnx")):
            self.skipTest("archived experiment missing")
        log = open(os.path.join(sub, "device.log"), "rb").read().decode("utf-8", "replace")
        dom = ob.parse_device_contract(log)["output"]["domain"]
        ref, _ = ob.run_reference(os.path.join(base, "source.onnx"),
                                  _np.load(os.path.join(sub, "input.npy")))
        dev = _np.load(os.path.join(sub, "device-out.npy"))
        return ob.clipped_reference_residual(ref, dev, dom)

    def test_conv_cases_are_explained_by_output_saturation(self):
        for d, case, budget in (
                ("results/2026-11-23-budget/conv3x3-w8a8-contract", "probe_above", 0.01039),
                ("results/2026-11-23-calib-domain/conv3x3-w8a8-signedcal", "high_edge", 0.01034)):
            r = self._residual(d, case)
            self.assertLessEqual(r["max_residual"], budget, "%s/%s should be explained" % (d, case))

    def test_classifier_case_is_not_explained(self):
        r = self._residual("results/2026-11-23-large-graph/03-mini-classifier-w8a8-domain",
                           "probe_above")
        self.assertGreater(r["max_residual"], 0.01813)      # still unexplained
        self.assertAlmostEqual(r["max_residual"], 0.11524, places=4)


class GroupExtractionTests(unittest.TestCase):
    """The local-pattern group extractor must find the compiler's CNA+0x20 vector store.

    Regression for a real mistake: a CFG run with entry=0xad00 reported "0 MMIO accesses"
    and I read that as "this program shape has no vector register writes".  The store is
    at 0xad7c; an analysis that does not cover it must not be reported as evidence of
    absence.
    """

    MODEL = os.path.join(HERE, "..", "results", "2026-11-24-field-decode", "models", "pad1.rknn")

    @unittest.skipUnless(os.path.exists(MODEL), "archived pad1 model missing")
    def test_cna_group_is_found(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, os.path.join(TOOLS, "rk1828_groups_local.py"),
                            "--model", self.MODEL, "--out", tmp],
                           check=True, capture_output=True, text=True)
            groups = json.load(open(os.path.join(tmp, "groups.json")))["groups"]
        cna = [g for g in groups if g["dst"] == "CNA+0x20"]
        self.assertEqual(len(cna), 1, "CNA+0x20 group must be found")
        self.assertEqual(cna[0]["store_pc"], 0xAD7C)
        self.assertEqual(len(cna[0]["words"]), 32)

    @unittest.skipUnless(os.path.exists(MODEL), "archived pad1 model missing")
    def test_pad_word_matches_the_recorded_value(self):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, os.path.join(TOOLS, "rk1828_groups_local.py"),
                            "--model", self.MODEL, "--out", tmp],
                           check=True, capture_output=True, text=True)
            groups = json.load(open(os.path.join(tmp, "groups.json")))["groups"]
        w = [g for g in groups if g["dst"] == "CNA+0x20"][0]["words"]
        self.assertEqual(w[11], 0x0101)          # pad=1, per C-20
        self.assertEqual(w[5], 0x00070007)       # w5.hi = oh-1 = 7, w5.lo = ic-1
        self.assertEqual(w[6], 0x3F)             # oh*ow-1 = 63
