#!/usr/bin/env python3
"""Regression for the single geometry-driven entry (reviewer R61).

The delivery entry must pick the segmentation by the rule (N % 16), build the whole rule table
for that segmentation, and reproduce a known vendor plan write-for-write.  These tests use the
compiled samples already on disk, so they stay offline.
"""
import json
import os
import sys
import tempfile
import unittest

def _find_root() -> str:
    """Locate the program root regardless of the CWD / discovery top-level dir."""
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, "tools", "rk1828_cfg_retarget.py")):
            return d
        d = os.path.dirname(d)
    raise RuntimeError("cannot locate the rk1828-program root from %r" % __file__)


ROOT = _find_root()
sys.path.insert(0, os.path.join(ROOT, "tools"))

import rk1828_cfg_retarget as cr          # noqa: E402
import rk1828_gen_config as gc           # noqa: E402

try:                                     # the ONNX-contract tests need `onnx`
    import onnx as _onnx                # noqa: F401
    HAVE_ONNX = True
except Exception:
    HAVE_ONNX = False

SAMPLE = os.path.join(ROOT, "results", "2026-11-24-minconv")


class SegmentationTests(unittest.TestCase):
    def test_a_type_when_area_is_multiple_of_16(self):
        self.assertEqual(gc.segmentation({"ih": 24, "iw": 14, "k": 3, "s": 1, "p": 1}), "A")

    def test_b_type_when_area_is_not(self):
        self.assertEqual(gc.segmentation({"ih": 20, "iw": 14, "k": 3, "s": 1, "p": 1}), "B")

    def test_divisibility_branch(self):
        env = cr.geometry_env({"ih": 24, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})
        self.assertEqual((env["N"], env["N"] % 32, env["cols"], env["rows"]), (336, 16, 16, 21))
        env = cr.geometry_env({"ih": 20, "iw": 16, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})
        self.assertEqual((env["N"], env["cols"], env["rows"]), (320, 32, 10))


class PlanReproductionTests(unittest.TestCase):
    """The entry's plan must equal the vendor's own trace for a sampling of both types."""

    def _check(self, onnx_rel, trace_rel, geometry):
        seg = gc.segmentation(geometry)
        spec = gc.build_spec(geometry, seg, gc.default_template(seg, geometry["oc"]))
        gen, _ = cr.retarget(json.load(open(cr.resolve_path(spec["template_trace"]))), spec)
        trace_path = (os.path.join(ROOT, "results", trace_rel)
                      if trace_rel.startswith("2026-11-25-")
                      else os.path.join(SAMPLE, trace_rel))
        ref = json.load(open(trace_path))
        self.assertEqual(cr.compare_plans(gen, ref), [], "plan mismatch for %s" % trace_rel)

    def test_a_type_24x14(self):
        self._check("e44-24x14/spec/source.onnx", "e44-24x14/vendor-trace-24x14.json",
                    {"ih": 24, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})

    def test_a_type_oc8_18x16(self):
        self._check("2026-11-25-oc-fit/fit-18x16-oc8/spec/source.onnx",
                    "2026-11-25-oc-fit/fit-18x16-oc8/vendor-trace.json",
                    {"ih": 18, "iw": 16, "ic": 8, "oc": 8, "k": 3, "s": 1, "p": 1})

    def test_a_type_oc32_24x20(self):
        self._check("2026-11-25-oc-fit/fit-24x20-oc32/spec/source.onnx",
                    "2026-11-25-oc-fit/fit-24x20-oc32/vendor-trace.json",
                    {"ih": 24, "iw": 20, "ic": 8, "oc": 32, "k": 3, "s": 1, "p": 1})

    def test_b_type_oc8_14x14(self):
        self._check("2026-11-25-oc-fit/fit-14x14-oc8/spec/source.onnx",
                    "2026-11-25-oc-fit/fit-14x14-oc8/vendor-trace.json",
                    {"ih": 14, "iw": 14, "ic": 8, "oc": 8, "k": 3, "s": 1, "p": 1})

    def test_b_type_oc32_20x14(self):
        self._check("2026-11-25-oc-fit/fit-20x14-oc32/spec/source.onnx",
                    "2026-11-25-oc-fit/fit-20x14-oc32/vendor-trace.json",
                    {"ih": 20, "iw": 14, "ic": 8, "oc": 32, "k": 3, "s": 1, "p": 1})

    def test_a_type_24x20(self):
        self._check("e36-blind24x20/spec/source.onnx", "e36-blind24x20/vendor-trace-24x20.json",
                    {"ih": 24, "iw": 20, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})

    def test_b_type_20x14(self):
        self._check("e43-blind20x14/spec/source.onnx", "e43-blind20x14/vendor-trace-20x14.json",
                    {"ih": 20, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})

    def test_b_type_18x6(self):
        self._check("e39-btype-sweep/18x6/spec/source.onnx", "e39-btype-sweep/18x6/vendor-trace.json",
                    {"ih": 18, "iw": 6, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 1})

    def test_ksp_k1s1p0_a(self):
        self._check("2026-11-25-ksp-fit/fit-18x16-k1s1p0/spec/source.onnx",
                    "2026-11-25-ksp-fit/fit-18x16-k1s1p0/vendor-trace.json",
                    {"ih": 18, "iw": 16, "ic": 8, "oc": 16, "k": 1, "s": 1, "p": 0})

    def test_ksp_k5s1p2_a(self):
        self._check("2026-11-25-ksp-fit/fit-18x16-k5s1p2/spec/source.onnx",
                    "2026-11-25-ksp-fit/fit-18x16-k5s1p2/vendor-trace.json",
                    {"ih": 18, "iw": 16, "ic": 8, "oc": 16, "k": 5, "s": 1, "p": 2})

    def test_ksp_k3s2p1_b(self):
        self._check("2026-11-25-ksp-fit/fit-18x16-k3s2p1/spec/source.onnx",
                    "2026-11-25-ksp-fit/fit-18x16-k3s2p1/vendor-trace.json",
                    {"ih": 18, "iw": 16, "ic": 8, "oc": 16, "k": 3, "s": 2, "p": 1})

    def test_ksp_k3s2p1_b_22x16_calibration(self):
        self._check("2026-11-25-ksp-blind/b-k3s2p1-22x16/spec/source.onnx",
                    "2026-11-25-ksp-blind/b-k3s2p1-22x16/target/vendor-trace.json",
                    {"ih": 22, "iw": 16, "ic": 8, "oc": 16, "k": 3, "s": 2, "p": 1})

    def test_ksp_k3s1p0_b_24x14_calibration(self):
        self._check("2026-11-25-ksp-blind/b-k3s1p0-24x14-v2/spec/source.onnx",
                    "2026-11-25-ksp-blind/b-k3s1p0-24x14-v2/target/vendor-trace.json",
                    {"ih": 24, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 0})

    def test_ksp_k3s1p0_b_28x14_calibration(self):
        self._check("2026-11-25-ksp-blind/b-k3s1p0-28x14/spec/source.onnx",
                    "2026-11-25-ksp-blind/b-k3s1p0-28x14/target/vendor-trace.json",
                    {"ih": 28, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 0})

    def test_ksp_k3s1p0_b_30x16_calibration(self):
        self._check("2026-11-25-ksp-blind/b-k3s1p0-30x16/spec/source.onnx",
                    "2026-11-25-ksp-blind/b-k3s1p0-30x16/target/vendor-trace.json",
                    {"ih": 30, "iw": 16, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 0})

    def test_ksp_k3s1p0_b_31x14_holdout(self):
        self._check("2026-11-25-ksp-blind/b-k3s1p0-31x14/spec/source.onnx",
                    "2026-11-25-ksp-blind/b-k3s1p0-31x14/target/vendor-trace.json",
                    {"ih": 31, "iw": 14, "ic": 8, "oc": 16, "k": 3, "s": 1, "p": 0})


@unittest.skipUnless(HAVE_ONNX, "onnx is not installed in this interpreter")
class ModelContractTests(unittest.TestCase):
    """R62 P2: the entry must refuse ONNX graphs outside the validated contract."""

    def setUp(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        import numpy as np
        self.onnx, self.helper, self.TensorProto = onnx, helper, TensorProto
        self.np_helpers = numpy_helper
        self.np = np
        self.tmp = tempfile.mkdtemp()

    def _model(self, nodes=None, ic=8, oc=16, ih=16, iw=16, k=3, s=1, pads=(1, 1, 1, 1),
               dil=(1, 1), group=1, batch=1, extra_inits=None):
        np, helper, T = self.np, self.helper, self.TensorProto
        numpy_helper = self.np_helpers
        onnx = self.onnx
        W = np.zeros((oc, ic, k, k), dtype=np.float32)
        B = np.zeros((oc,), dtype=np.float32)
        if nodes is None:
            conv = helper.make_node("Conv", ["input", "W", "B"], ["c"], kernel_shape=[k, k],
                                    strides=[s, s], pads=list(pads), dilations=list(dil),
                                    group=group)
            relu = helper.make_node("Relu", ["c"], ["output"])
            nodes = [conv, relu]
        oh = (ih + pads[0] + pads[2] - k) // s + 1
        ow = (iw + pads[1] + pads[3] - k) // s + 1
        g = helper.make_graph(
            nodes, "t",
            [helper.make_tensor_value_info("input", T.FLOAT, [batch, ic, ih, iw])],
            [helper.make_tensor_value_info("output", T.FLOAT, [batch, oc, oh, ow])],
            initializer=[numpy_helper.from_array(W, "W"),
                         numpy_helper.from_array(B, "B")] + (extra_inits or []))
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        p = os.path.join(self.tmp, "m%d.onnx" % len(os.listdir(self.tmp)))
        onnx.save(m, p)
        return p

    def test_conv_relu_is_accepted(self):
        self.assertEqual(gc.read_geometry(self._model())["ic"], 8)

    def test_conv_relu_oc8_requires_experimental_opt_in_outside_formal_geometry(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(oc=8, ih=16, iw=16))
        self.assertEqual(gc.read_geometry(self._model(oc=8, ih=16, iw=16),
                                          allow_experimental_oc=True)["oc"], 8)

    def test_conv_relu_oc32_requires_experimental_opt_in_outside_formal_geometry(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(oc=32, ih=16, iw=16))
        self.assertEqual(gc.read_geometry(self._model(oc=32, ih=16, iw=16),
                                          allow_experimental_oc=True)["oc"], 32)

    def test_conv_relu_oc8_formal_holdout_geometry(self):
        self.assertEqual(gc.read_geometry(self._model(oc=8, ih=24, iw=14))["oc"], 8)

    def test_conv_relu_oc32_formal_holdout_geometry(self):
        self.assertEqual(gc.read_geometry(self._model(oc=32, ih=18, iw=10))["oc"], 32)

    def test_oc64_is_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(oc=64))

    def test_conv_only_is_refused(self):
        from onnx import helper
        conv = helper.make_node("Conv", ["input", "W", "B"], ["output"], kernel_shape=[3, 3],
                                strides=[1, 1], pads=[1, 1, 1, 1])
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(nodes=[conv]))

    def test_group_is_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(group=2))

    def test_dilation_is_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(dil=(2, 2)))

    def test_asymmetric_pads_are_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(pads=(1, 1, 0, 0)))

    def test_batch_is_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(batch=2))

    def test_channel_counts_are_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(ic=16, oc=16))

    def test_kernel_and_stride_are_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(k=5, pads=(2, 2, 2, 2)))
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(s=2))

    def test_ksp_requires_experimental_opt_in(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(k=5, pads=(2, 2, 2, 2)))
        self.assertEqual(gc.read_geometry(self._model(k=5, pads=(2, 2, 2, 2)),
                                          allow_experimental_ksp=True)["k"], 5)

    def test_stride_requires_experimental_opt_in(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(s=2))
        self.assertEqual(gc.read_geometry(self._model(s=2),
                                          allow_experimental_ksp=True)["s"], 2)

    def test_oc8_with_ksp_is_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._model(oc=8, s=2),
                             allow_experimental_oc=True,
                             allow_experimental_ksp=True)

    def _constant_data_model(self):
        """Conv reads a CONSTANT instead of the external input (R63 P2)."""
        np, helper, T = self.np, self.helper, self.TensorProto
        numpy_helper = self.np_helpers
        X = np.zeros((1, 8, 16, 16), dtype=np.float32)
        W = np.zeros((16, 8, 3, 3), dtype=np.float32)
        B = np.zeros((16,), dtype=np.float32)
        conv = helper.make_node("Conv", ["X", "W", "B"], ["c"], kernel_shape=[3, 3],
                                strides=[1, 1], pads=[1, 1, 1, 1])
        relu = helper.make_node("Relu", ["c"], ["output"])
        g = helper.make_graph([conv, relu], "t",
            [helper.make_tensor_value_info("input", T.FLOAT, [1, 8, 16, 16])],
            [helper.make_tensor_value_info("output", T.FLOAT, [1, 16, 16, 16])],
            initializer=[numpy_helper.from_array(X, "X"), numpy_helper.from_array(W, "W"),
                         numpy_helper.from_array(B, "B")])
        m = self.onnx.helper.make_model(g, opset_imports=[self.onnx.helper.make_opsetid("", 13)])
        m.ir_version = 8
        p = os.path.join(self.tmp, "const.onnx")
        self.onnx.save(m, p)
        return p

    def test_constant_data_source_is_refused(self):
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(self._constant_data_model())

    def test_two_external_inputs_are_refused(self):
        np, helper, T = self.np, self.helper, self.TensorProto
        numpy_helper = self.np_helpers
        W = np.zeros((16, 8, 3, 3), dtype=np.float32)
        B = np.zeros((16,), dtype=np.float32)
        conv = helper.make_node("Conv", ["input", "W", "B"], ["c"], kernel_shape=[3, 3],
                                strides=[1, 1], pads=[1, 1, 1, 1])
        relu = helper.make_node("Relu", ["c"], ["output"])
        g = helper.make_graph([conv, relu], "t",
            [helper.make_tensor_value_info("input", T.FLOAT, [1, 8, 16, 16]),
             helper.make_tensor_value_info("aux", T.FLOAT, [1, 8, 16, 16])],
            [helper.make_tensor_value_info("output", T.FLOAT, [1, 16, 16, 16])],
            initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(B, "B")])
        m = self.onnx.helper.make_model(g, opset_imports=[self.onnx.helper.make_opsetid("", 13)])
        m.ir_version = 8
        p = os.path.join(self.tmp, "two_in.onnx")
        self.onnx.save(m, p)
        with self.assertRaises(gc.UnsupportedModel):
            gc.read_geometry(p)


if __name__ == "__main__":
    unittest.main()
