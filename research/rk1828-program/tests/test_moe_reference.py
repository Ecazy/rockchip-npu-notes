#!/usr/bin/env python3
"""Offline regression tests for the MoE EP phase A reference archive.

Default command (system python3, numpy only):
    python3 -m unittest tests.test_moe_reference

The tests consume the frozen real-checkpoint archive under
results/2026-12-19-moe-ep-A and do not touch any device.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import rk1828_moe_reference as refmod  # noqa: E402
from rk1828_weight_pack import pack_matrix, unpack_matrix  # noqa: E402

ARTIFACT = Path(os.environ.get("RK1828_MOE_A_ARCHIVE", ROOT / "results" / "2026-12-19-moe-ep-A"))


def load_json(rel: str):
    return json.loads((ARTIFACT / rel).read_text(encoding="utf-8"))


@unittest.skipUnless((ARTIFACT / "manifest.json").exists(), "MoE EP phase A archive not present")
class MoeReferenceArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = load_json("source/source_metadata.json")
        cls.manifest = load_json("manifest.json")
        cls.weights_meta = load_json("weights/weights_metadata.json")
        cls.budget = load_json("budget/frozen_budget.json")
        cls.conversion = load_json("errors/conversion_error.json")
        cls.inventory = load_json("memory_inventory.json")
        cls.config = json.loads((ARTIFACT / "source/config.json").read_text(encoding="utf-8"))
        cls.index = json.loads((ARTIFACT / "source/model.safetensors.index.json").read_text(encoding="utf-8"))
        cls.gate_up_bits = refmod.load_bf16_bits(
            ARTIFACT / refmod.RAW_GATE_UP_REL, (2 * refmod.INTERMEDIATE, refmod.HIDDEN)
        )
        cls.down_bits = refmod.load_bf16_bits(
            ARTIFACT / refmod.RAW_DOWN_REL, (refmod.HIDDEN, refmod.INTERMEDIATE)
        )

    # ---- source & mapping ----

    def test_locked_revisions_and_real_checkpoint_sources(self):
        self.assertEqual(self.meta["model"]["repo_id"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(self.meta["model"]["revision"], "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        self.assertEqual(self.meta["upstream_transformers"]["repo"], "huggingface/transformers")
        self.assertEqual(
            self.meta["upstream_transformers"]["revision"],
            "71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405",
        )
        self.assertTrue(self.meta["raw_weight_provenance"]["real_checkpoint_weights"])
        self.assertFalse(self.meta["raw_weight_provenance"]["synthetic_fallback_used"])
        self.assertFalse(self.meta["raw_weight_provenance"]["device_access_in_phase_a"])
        self.assertFalse(self.meta["raw_weight_provenance"]["full_model_downloaded"])
        for rel, expected in (
            ("source/config.json", self.meta["model"]["config"]["sha256"]),
            ("source/model.safetensors.index.json", self.meta["model"]["index"]["sha256"]),
        ):
            self.assertEqual(refmod.sha256_file(ARTIFACT / rel), expected)
        for spec in self.meta["upstream_transformers"]["files"].values():
            self.assertEqual(refmod.sha256_file(ARTIFACT / spec["path"]), spec["sha256"])

    def test_config_index_and_upstream_mapping_contract(self):
        text = self.config["text_config"]
        self.assertEqual(self.config["model_type"], "qwen4_moe")
        self.assertEqual(text["model_type"], "qwen4_moe_text")
        self.assertEqual(text["hidden_size"], 2048)
        self.assertEqual(text["moe_intermediate_size"], 512)
        self.assertEqual(text["num_experts"], 256)
        self.assertEqual(text["num_experts_per_tok"], 8)
        self.assertEqual(text["hidden_act"], "silu")
        self.assertEqual(text["dtype"], "bfloat16")
        self.assertEqual(text["num_hidden_layers"], 40)
        weight_map = self.index["weight_map"]
        self.assertEqual(weight_map[refmod.GATE_UP_KEY], refmod.SOURCE_SHARD_GATE_UP)
        self.assertEqual(weight_map[refmod.DOWN_KEY], refmod.SOURCE_SHARD_DOWN)
        # Layer 0 is the first text-branch layer carrying routed expert weights.
        layers = set()
        for key in weight_map:
            if key.startswith("model.language_model.layers.") and ".mlp.experts." in key:
                layers.add(int(key.split(".")[3]))
        self.assertEqual(min(layers), 0)
        self.assertEqual(len(layers), 40)
        # No routed-expert bias keys exist in the checkpoint index.
        for key in weight_map:
            if key.startswith("model.language_model.layers.0.mlp.experts."):
                self.assertNotIn("bias", key)
        self.assertIn("model.language_model.layers.0.mlp.experts.gate_up_proj", weight_map)
        self.assertIn("model.language_model.layers.0.mlp.experts.down_proj", weight_map)
        self.assertTrue(any(k.startswith("mtp.layers.0.mlp.experts.") for k in weight_map))

        modeling = (ARTIFACT / "source/modeling_qwen4_moe.py").read_text(encoding="utf-8")
        self.assertIn("self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))", modeling)
        self.assertIn("self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))", modeling)
        self.assertIn("gate, up = nn.functional.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)", modeling)
        self.assertIn("current_hidden_states = self.act_fn(gate) * up", modeling)
        self.assertIn("current_hidden_states = nn.functional.linear(current_hidden_states, self.down_proj[expert_idx])", modeling)
        self.assertNotIn("gate_proj.weight", modeling.split("class Qwen4MoeTextExperts")[1].split("class Qwen4MoeTextTopKRouter")[0])
        config_src = (ARTIFACT / "source/configuration_qwen4_moe.py").read_text(encoding="utf-8")
        self.assertIn('hidden_act: str = "silu"', config_src)

    def test_raw_slice_provenance_headers_and_hashes(self):
        for slice_key, shard_name in (
            ("gate_up_proj_expert0", refmod.SOURCE_SHARD_GATE_UP),
            ("down_proj_expert0", refmod.SOURCE_SHARD_DOWN),
        ):
            rec = self.meta["raw_slices"][slice_key]
            path = ARTIFACT / rec["path"]
            self.assertEqual(path.stat().st_size, rec["bytes"])
            self.assertEqual(refmod.sha256_file(path), rec["sha256"])
            shard = self.meta["shards"][shard_name]
            header = json.loads(
                (ARTIFACT / "source/shard_headers" / f"{shard_name}.header.json").read_text(encoding="utf-8")
            )
            entry = header[rec["record_key"]]
            self.assertEqual(entry["dtype"], "BF16")
            self.assertEqual(entry["shape"], [refmod.NUM_EXPERTS] + rec["shape"])
            self.assertEqual(entry["data_offsets"], rec["tensor_data_offsets_in_shard"])
            self.assertEqual(shard["header_len"], len((ARTIFACT / "source/shard_headers" / f"{shard_name}.header.json").read_bytes()))
            self.assertEqual(shard["data_start"], 8 + shard["header_len"])
            start, end = rec["absolute_file_range_inclusive"]
            self.assertEqual(end - start + 1, rec["bytes"])
            self.assertEqual(start, shard["data_start"] + rec["slice_data_offsets_in_shard"][0])
            self.assertEqual(shard["observed_range_response"]["status_code"], 206)
            self.assertEqual(shard["observed_range_response"]["content-length"], str(rec["bytes"]))
            self.assertIn(
                f"bytes {start}-{end}/",
                shard["observed_range_response"]["content-range"],
            )
        self.assertEqual(self.meta["raw_slices"]["gate_up_proj_expert0"]["shape"], [1024, 2048])
        self.assertEqual(self.meta["raw_slices"]["down_proj_expert0"]["shape"], [2048, 512])

    # ---- weights, conversion, packing ----

    def test_weight_conversion_layout_and_shapes(self):
        wg_h, wu_h, wd_h = refmod.converted_weights_fp16(self.gate_up_bits, self.down_bits)
        self.assertEqual(wg_h.shape, (2048, 512))
        self.assertEqual(wu_h.shape, (2048, 512))
        self.assertEqual(wd_h.shape, (512, 2048))
        self.assertEqual(wg_h.dtype, np.float16)
        self.assertEqual(wu_h.dtype, np.float16)
        self.assertEqual(wd_h.dtype, np.float16)
        self.assertTrue(np.isfinite(wg_h).all() and np.isfinite(wu_h).all() and np.isfinite(wd_h).all())
        saved_wg, saved_wu, saved_wd = refmod.load_frozen_weights(ARTIFACT)
        for name, got, saved in (("Wg", wg_h, saved_wg), ("Wu", wu_h, saved_wu), ("Wd", wd_h, saved_wd)):
            self.assertTrue(np.array_equal(refmod.fp16_bits(got), refmod.fp16_bits(saved)), name)
        # Row-vector weights transposed back must be bit-identical to checkpoint layout.
        gate_up_fp16 = refmod.convert_bf16_bits_to_fp16(self.gate_up_bits)
        down_fp16 = refmod.convert_bf16_bits_to_fp16(self.down_bits)
        self.assertTrue(np.array_equal(refmod.fp16_bits(wg_h.T), refmod.fp16_bits(gate_up_fp16[:512, :])))
        self.assertTrue(np.array_equal(refmod.fp16_bits(wu_h.T), refmod.fp16_bits(gate_up_fp16[512:, :])))
        self.assertTrue(np.array_equal(refmod.fp16_bits(wd_h.T), refmod.fp16_bits(down_fp16)))
        # First gate/up half order is explicit: Wg comes from [:512], Wu from [512:].
        self.assertFalse(np.array_equal(refmod.fp16_bits(wg_h), refmod.fp16_bits(wu_h)))
        # Conversion error is small and only from FP16 subnormal range.
        for key in ("gate_up_proj", "down_proj"):
            stats = self.weights_meta["conversion"][key]
            self.assertTrue(stats["finite"])
            self.assertLessEqual(stats["max_abs_error"], 1.0e-7)
            self.assertGreater(stats["subnormal_fp16_count"], 0)
        self.assertLessEqual(self.conversion["summary"]["max_abs_error_any_stage_or_weight"], 1.0e-5)

    def test_pack_unpack_roundtrip_bitwise_identical(self):
        wg, wu, wd = refmod.load_frozen_weights(ARTIFACT)
        for name, arr, shape in (
            ("Wg", wg, (2048, 512)),
            ("Wu", wu, (2048, 512)),
            ("Wd", wd, (512, 2048)),
        ):
            raw_packed = (ARTIFACT / f"weights/packed/{name}.packed.bin").read_bytes()
            expected_packed = np.ascontiguousarray(pack_matrix(arr), dtype="<f2").tobytes()
            self.assertEqual(raw_packed, expected_packed, name)
            unpacked = unpack_matrix(np.frombuffer(raw_packed, dtype="<f2"), shape[0], shape[1])
            self.assertTrue(np.array_equal(refmod.fp16_bits(unpacked), refmod.fp16_bits(arr)), name)
        self.assertTrue(self.weights_meta["packed"]["roundtrip_bitwise_identical"])
        self.assertEqual(len((ARTIFACT / "weights/packed/Wg.packed.bin").read_bytes()), 2048 * 512 * 2)
        self.assertEqual(len((ARTIFACT / "weights/packed/Wd.packed.bin").read_bytes()), 512 * 2048 * 2)

    # ---- references, upstream crosscheck, budget ----

    def test_reference_recomputation_matches_archive_for_frozen_samples(self):
        for sample in ("sample_T1", "sample_T8"):
            x = refmod.load_frozen_input(ARTIFACT, sample)
            recomputed = refmod.compute_references_from_bits(x, self.gate_up_bits, self.down_bits)
            for ref_kind, outputs in recomputed.items():
                for stage in ("G", "U", "Z", "F"):
                    saved = np.load(ARTIFACT / f"reference/{ref_kind}/{sample}_{stage}.npy")
                    self.assertEqual(saved.dtype, np.float32)
                    self.assertTrue(np.array_equal(saved, outputs[stage]), f"{sample} {ref_kind} {stage}")
                    self.assertTrue(np.isfinite(saved).all())
        zero_f = np.load(ARTIFACT / "reference/fp16_converted_weights/zero_T1_F.npy")
        self.assertTrue(np.all(zero_f == 0.0))

    def test_upstream_torch_crosscheck_record_is_passing(self):
        crossing = load_json("upstream/upstream_crosscheck.json")
        self.assertTrue(crossing["pass"])
        self.assertEqual(crossing["upstream_revision"], "71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405")
        self.assertIsInstance(crossing["torch_version"], str)
        self.assertGreater(len(crossing["torch_version"]), 0)
        for sample in ("zero_T1", "sample_T1", "sample_T8"):
            for ref_kind in ("raw_bf16_weights", "fp16_converted_weights"):
                for stage in ("G", "U", "Z", "F"):
                    rec = crossing["samples"][sample][ref_kind][stage]
                    self.assertTrue(rec["pass_fp32_semantic_check"])
                    self.assertLessEqual(
                        rec["max_abs_diff_torch_vs_numpy_reference"],
                        crossing["max_abs_diff_threshold_fp32"],
                    )

    def test_conversion_error_report_is_consistent(self):
        for sample in refmod.INPUT_SPECS:
            for stage in ("G", "U", "Z", "F"):
                raw = np.load(ARTIFACT / f"reference/raw_bf16_weights/{sample}_{stage}.npy")
                fp16 = np.load(ARTIFACT / f"reference/fp16_converted_weights/{sample}_{stage}.npy")
                diff = np.abs(raw.astype(np.float64) - fp16.astype(np.float64))
                rec = self.conversion["output_conversion_error"][sample][stage]
                self.assertAlmostEqual(rec["max_abs_error"], float(diff.max()), places=12)
                self.assertEqual(rec["nonzero_diff_count"], int(np.count_nonzero(diff)))
                self.assertLessEqual(float(diff.max()), 1.0e-5)

    def test_frozen_budget_structure_source_and_validation(self):
        self.assertTrue(self.budget["frozen_before_device_run"])
        self.assertIn("atol + rtol", self.budget["criterion"])
        self.assertIn("finite", self.budget["criterion"])
        self.assertEqual(self.budget["calibration_set"], "calibration_T32")
        self.assertEqual(self.budget["reserved_validation_set"], "validation_T16")
        self.assertNotEqual(self.budget["calibration_set"], self.budget["reserved_validation_set"])
        self.assertEqual(self.budget["frozen_device_samples"], ["zero_T1", "sample_T1", "sample_T8"])
        self.assertIn("FP16", self.budget["source"])
        self.assertIn("validation_T16", self.budget["source"])
        for stage in ("G", "U", "Z", "F"):
            spec = self.budget["stages"][stage]
            self.assertEqual(spec["atol"], refmod.FROZEN_BUDGET[stage]["atol"])
            self.assertEqual(spec["rtol"], refmod.FROZEN_BUDGET[stage]["rtol"])
            self.assertTrue(spec["source"])
            for name in ("calibration", "validation"):
                rep = spec[name]
                self.assertTrue(rep["ok"], f"{stage} {name}")
                self.assertTrue(rep["finite"])
                self.assertEqual(rep["exceeds_count"], 0)
                self.assertIsNone(rep["first_exceed_index"])
                self.assertIsNotNone(rep["max_abs_error"])
                self.assertIsNotNone(rep["max_abs_error_index"])
                self.assertIsNotNone(rep["max_tolerance_ratio"])
                self.assertLess(rep["max_tolerance_ratio"], 1.0)
                self.assertGreater(1.0 / rep["max_tolerance_ratio"], 1.5, f"{stage} {name} margin")
            self.assertGreater(spec["calibration_margin"], 1.5)
            self.assertGreater(spec["validation_margin"], 1.5)
        # Re-simulate validation sample and ensure the archived report matches recomputation.
        x = refmod.load_frozen_input(ARTIFACT, "validation_T16")
        wg, wu, wd = refmod.load_frozen_weights(ARTIFACT)
        wg32, wu32, wd32 = refmod.fp16_to_fp32(wg), refmod.fp16_to_fp32(wu), refmod.fp16_to_fp32(wd)
        sim = refmod.simulated_fp16_execution(x.astype(np.float32), wg32, wu32, wd32)
        ref = refmod.routed_expert_forward(x.astype(np.float32), wg32, wu32, wd32)
        for stage in ("G", "U", "Z", "F"):
            tol = refmod.FROZEN_BUDGET[stage]
            rep = refmod.compare_tensors(sim[stage], ref[stage], tol["atol"], tol["rtol"])
            self.assertTrue(rep["ok"], stage)
            archived = self.budget["stages"][stage]["validation"]
            self.assertAlmostEqual(rep["max_abs_error"], archived["max_abs_error"], places=12)
            self.assertEqual(rep["max_abs_error_index"], archived["max_abs_error_index"])
            self.assertEqual(rep["first_exceed_index"], archived["first_exceed_index"])

    # ---- negative cases: transposition and gate/up swap ----

    def test_transposed_layout_and_gate_up_swap_are_detected(self):
        x = refmod.load_frozen_input(ARTIFACT, "sample_T1")
        wg, wu, wd = refmod.load_frozen_weights(ARTIFACT)
        wg32, wu32, wd32 = refmod.fp16_to_fp32(wg), refmod.fp16_to_fp32(wu), refmod.fp16_to_fp32(wd)
        ref = refmod.routed_expert_forward(x.astype(np.float32), wg32, wu32, wd32)
        f_tol = refmod.FROZEN_BUDGET["F"]
        z_tol = refmod.FROZEN_BUDGET["Z"]
        self.assertTrue(
            refmod.compare_tensors(ref["F"], ref["F"], f_tol["atol"], f_tol["rtol"])["ok"]
        )

        # Explicit transpose gives wrong shape and must be rejected by the layout guard.
        with self.assertRaises(ValueError):
            refmod.routed_expert_forward(x, wg.T, wu, wd)
        with self.assertRaises(ValueError):
            refmod.routed_expert_forward(x, wg, wu, wd.T)

        # Same-shape wrong-transpose reinterpretation of the converted storage.
        gate_up_fp16 = refmod.convert_bf16_bits_to_fp16(self.gate_up_bits)
        down_fp16 = refmod.convert_bf16_bits_to_fp16(self.down_bits)
        wg_bad = gate_up_fp16[:512, :].reshape(2048, 512).astype(np.float32)
        wu_bad = gate_up_fp16[512:, :].reshape(2048, 512).astype(np.float32)
        wd_bad = down_fp16.reshape(512, 2048).astype(np.float32)
        bad = refmod.routed_expert_forward(x.astype(np.float32), wg_bad, wu_bad, wd_bad)
        report_bad_f = refmod.compare_tensors(bad["F"], ref["F"], f_tol["atol"], f_tol["rtol"])
        self.assertFalse(report_bad_f["ok"])
        self.assertGreater(report_bad_f["exceeds_count"], 0)
        self.assertIsNotNone(report_bad_f["first_exceed_index"])
        self.assertIsNotNone(report_bad_f["first_exceed"])
        self.assertEqual(len(report_bad_f["first_exceed_index"]), 2)
        report_bad_z = refmod.compare_tensors(bad["Z"], ref["Z"], z_tol["atol"], z_tol["rtol"])
        self.assertFalse(report_bad_z["ok"])

        # Gate/up swap is numerically detected in both Z and F.
        swapped = refmod.routed_expert_forward(x.astype(np.float32), wu32, wg32, wd32)
        report_swap_z = refmod.compare_tensors(swapped["Z"], ref["Z"], z_tol["atol"], z_tol["rtol"])
        report_swap_f = refmod.compare_tensors(swapped["F"], ref["F"], f_tol["atol"], f_tol["rtol"])
        self.assertFalse(report_swap_z["ok"])
        self.assertFalse(report_swap_f["ok"])
        self.assertGreater(report_swap_z["exceeds_count"], 0)
        self.assertGreater(report_swap_f["exceeds_count"], 0)
        self.assertIsNotNone(report_swap_f["first_exceed_index"])

    def test_compare_tensors_reports_finiteness_budget_and_first_position(self):
        reference = np.zeros((4, 5), dtype=np.float32)
        actual = reference.copy()
        atol, rtol = 1.0e-3, 1.0e-2
        ok = refmod.compare_tensors(actual, reference, atol, rtol)
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["exceeds_count"], 0)
        self.assertIsNone(ok["first_exceed_index"])
        actual[2, 3] = 2.0e-3  # > atol at zero reference
        bad = refmod.compare_tensors(actual, reference, atol, rtol)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["exceeds_count"], 1)
        self.assertEqual(bad["first_exceed_index"], [2, 3])
        self.assertEqual(bad["first_exceed"]["index"], [2, 3])
        self.assertAlmostEqual(bad["max_abs_error"], 2.0e-3)
        self.assertEqual(bad["max_abs_error_index"], [2, 3])
        nan_actual = reference.copy()
        nan_actual[0, 1] = np.nan
        nan_rep = refmod.compare_tensors(nan_actual, reference, atol, rtol)
        self.assertFalse(nan_rep["ok"])
        self.assertFalse(nan_rep["finite"])
        self.assertGreaterEqual(nan_rep["exceeds_count"], 1)
        self.assertEqual(nan_rep["first_exceed_index"], [0, 1])
        shape_rep = refmod.compare_tensors(reference[:, :4], reference, atol, rtol)
        self.assertFalse(shape_rep["ok"])
        self.assertIn("shape mismatch", shape_rep["error"])

    # ---- memory inventory and manifest ----

    def test_memory_inventory_matches_plan_and_marks_unmeasured_device_facts(self):
        self.assertFalse(self.inventory["phase_a_device_measurements"])
        self.assertEqual(self.inventory["single_expert_total_fp16_bytes"], 6 * 1024 * 1024)
        self.assertEqual(self.inventory["dimensions"], {"H": 2048, "I": 512, "E": 256, "K": 8, "layer": 0, "expert": 0})
        plan = self.inventory["four_core_64_experts_per_core_planning"]
        self.assertEqual(plan["per_core_experts"], 64)
        self.assertEqual(plan["per_core_packed_weights_bytes"], 384 * 1024 * 1024)
        self.assertEqual(plan["four_cores_packed_weights_bytes"], 3 * 512 * 1024 * 1024)
        self.assertIsNone(plan["actual_allocatable_bytes_measured"])
        self.assertIsNone(plan["largest_contiguous_free_bytes_measured"])
        self.assertEqual(plan["nominal_local_window_bytes_per_core"], 1024 ** 3)
        self.assertGreater(plan["nominal_remaining_after_64_experts_bytes"], 0)
        scenario = self.inventory["phase_B_single_core_scenario"]
        self.assertEqual(scenario["packed_weights_bytes"], 6 * 1024 * 1024)
        self.assertEqual(scenario["input_X_bytes_T8_fp16"], 32768)
        self.assertIsNone(scenario["program_descriptor_scratch_bytes"])
        self.assertEqual(self.inventory["per_token_flops_estimate"]["value"], 8 * 2 * (2 * 2048 * 512 + 512 * 2048))
        self.assertEqual(self.inventory["per_token_flops_estimate"]["value"], 50331648)

    def test_manifest_hashes_all_artifacts_and_binds_code(self):
        result = refmod.verify_manifest(ARTIFACT)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertEqual(result["unlisted_files"], [])
        self.assertTrue(self.manifest["device_access"] is False)
        self.assertTrue(self.manifest["real_checkpoint_weights"])
        self.assertFalse(self.manifest["synthetic_fallback_used"])
        self.assertEqual(self.manifest["model_revision"], "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        self.assertEqual(self.manifest["transformers_revision"], "71c2a8c1ddbffc2890ce51e6bc019d86a9d6f405")
        self.assertEqual(self.manifest["layer"], 0)
        self.assertEqual(self.manifest["expert"], 0)
        self.assertGreater(self.manifest["file_count"], 40)
        self.assertIn("budget/frozen_budget.json", self.manifest["files"])
        self.assertIn("reference/fp16_converted_weights/sample_T1_F.npy", self.manifest["files"])
        self.assertIn("raw/layer0_expert0_gate_up_proj.bf16.bin", self.manifest["files"])
        for rel, rec in self.manifest["code"].items():
            p = ROOT / rel
            self.assertTrue(p.exists(), rel)
            self.assertEqual(refmod.sha256_file(p), rec["sha256"], rel)
        readme = (ARTIFACT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme.startswith("<!-- claims-header -->"))
        self.assertIn("moe-ep-plan.md", readme)
        self.assertIn("C-1919", readme)


if __name__ == "__main__":
    unittest.main()
