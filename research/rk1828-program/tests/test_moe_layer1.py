#!/usr/bin/env python3
"""Offline validation and negative controls for the layer-1 archive (P1)."""
import copy
import hashlib
import json
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_cross_corpus as CC  # noqa: E402
import rk1828_layer1_prepare as L1  # noqa: E402
import rk1828_moe_baseline as MB  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-layer1-validation"
LAYER0 = ROOT / "results/2026-12-20-moe-cross-corpus-layer0"
STAGE_A = ROOT / "results/2026-12-19-moe-ep-A/source"


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class _DummyResp:
    def __init__(self, status, headers, content):
        self.status_code = status
        self.headers = headers
        self.content = content


@unittest.skipUnless((ARCH / "prepare_manifest.json").exists(), "layer-1 archive not prepared")
class Layer1ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep = json.loads((ARCH / "prepare_manifest.json").read_text())
        cls.plan = json.loads((ARCH / "experiment_plan.json").read_text())
        cls.spec = json.loads((ARCH / "source/ple/ple_spec.json").read_text())
        cls.fetch = json.loads((ARCH / "source/ple/ple_fetch_report.json").read_text())
        cls.prefix = json.loads((ARCH / "source/ple/prefix_check.json").read_text())
        cls.ext = json.loads((ARCH / "source/extraction_manifest.json").read_text())

    def test_layer1_source_weights_are_distinct_and_complete(self):
        src = json.loads((ARCH / "source/source_metadata.json").read_text())
        for fn in ("config.json", "modeling_qwen4_moe.py", "modular_qwen4_moe.py",
                   "configuration_qwen4_moe.py", "model.safetensors.index.json"):
            self.assertEqual(_sha_file(ARCH / "source" / fn), _sha_file(STAGE_A / fn), fn)
        self.assertEqual(src["layer"], 1)
        self.assertEqual(self.prep["layer"], 1)
        self.assertEqual(self.plan["layer"], 1)
        self.assertEqual(self.ext["layer"], 1)
        self.assertEqual(src["upstream_contract"]["ple_layer_index_zero_based"], 0)
        self.assertEqual(src["upstream_contract"]["layer_type"], "linear_attention")
        stage = json.loads((ARCH / "stage_e_prepare_manifest.json").read_text())
        self.assertEqual(stage["layer"], 1)
        self.assertEqual(len(stage["experts"]), 256)
        # Router and shared weights are layer-1 specific and differ from layer 0.
        rm1 = json.loads((ARCH / "router/router_weight_metadata.json").read_text())
        rm0 = json.loads((LAYER0 / "router/router_weight_metadata.json").read_text())
        self.assertEqual(rm1["layer"], 1)
        self.assertNotEqual(rm1["sha256"], rm0["sha256"])
        self.assertTrue((ARCH / "router/layer1_router_gate_weight.bf16.bin").exists())
        self.assertFalse((ARCH / "router/layer0_router_gate_weight.bf16.bin").exists())
        sm1 = json.loads((ARCH / "shared/shared_weight_metadata.json").read_text())
        sm0 = json.loads((LAYER0 / "shared/shared_weight_metadata.json").read_text())
        self.assertEqual(sm1["layer"], 1)
        self.assertNotEqual(sm1["files"]["gate_up"]["sha256"], sm0["files"]["gate_up"]["sha256"])
        for label in ("gate_up", "up", "down", "gate", "gate_up_combined"):
            m = sm1["files"][label]
            self.assertTrue((ARCH / m["path"]).exists(), label)
            self.assertEqual(_sha_file(ARCH / m["path"]), m["sha256"], label)
        for wn in ("Wg", "Wu", "Wd"):
            m = sm1["packed_weights"][wn]
            self.assertEqual(_sha_file(ARCH / m["path"]), m["sha256"], wn)
        # Selected experts raw/packed hashes and layer-0 separation.
        for e in (0, 1, 127, 255):
            em = stage["experts"][str(e)]
            gu = ARCH / "experts" / f"expert{e}/raw" / f"layer1_expert{e}_gate_up_proj.bf16.bin"
            dn = ARCH / "experts" / f"expert{e}/raw" / f"layer1_expert{e}_down_proj.bf16.bin"
            self.assertEqual(gu.stat().st_size, 1024 * 2048 * 2)
            self.assertEqual(dn.stat().st_size, 2048 * 512 * 2)
            self.assertEqual(_sha_file(gu), em["raw_gate_up_sha256"])
            self.assertEqual(_sha_file(dn), em["raw_down_sha256"])
            for wn in ("Wg", "Wu", "Wd"):
                p = ARCH / "experts" / f"expert{e}/weights/packed/{wn}.packed.bin"
                self.assertEqual(_sha_file(p), em["weights"][wn]["sha256"])
        self.assertNotEqual(stage["experts"]["0"]["raw_gate_up_sha256"],
                            json.loads((LAYER0 / "stage_e_prepare_manifest.json").read_text())["experts"]["0"]["raw_gate_up_sha256"])
        self.assertFalse((ARCH / f"experts/expert0/raw/layer0_expert0_gate_up_proj.bf16.bin").exists())
        # Hash verifier understands layer=1 and all 256 raw/packed files.
        hc = MB.verify_all_weights_hashes(ARCH, stage)
        self.assertTrue(hc["ok"], hc.get("mismatches"))
        self.assertEqual(hc["raw_files_checked"], 512)
        self.assertEqual(hc["packed_files_checked"], 768)
        self.assertEqual(_sha_file(ARCH / "budget/frozen_budget.json"),
                         _sha_file(CC.B2_ROOT / "budget/frozen_budget.json"))

    def test_ple_spec_buffers_mapping_and_row_cache(self):
        spec = self.spec
        self.assertEqual(spec["ple_layer_index"], 0)
        self.assertEqual(spec["ngram_heads"], 16)
        self.assertEqual(spec["head_vocab_sizes_formula"], [10000019, 10000079, 10000103, 10000121,
                                                            10000139, 10000141, 10000169, 10000189,
                                                            10000223, 10000229, 10000247, 10000253,
                                                            10000261, 10000271, 10000303, 10000339])
        self.assertEqual(spec["total_vocab_size"], 160003086)
        self.assertEqual(spec["padded_vocab_size"], 160003584)
        self.assertEqual(spec["rows_per_shard"], 1250028)
        self.assertEqual(spec["row_bytes"], 256)
        self.assertEqual(len(spec["shards"]), 128)
        self.assertEqual(spec["physical_file_count"], 11)
        self.assertEqual(spec["shards"][0]["file"], "model-00001-of-00033.safetensors")
        self.assertEqual(spec["shards"][127]["file"], "model-00011-of-00033.safetensors")
        for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            buf = spec["checkpoint_buffers"][name]
            self.assertTrue(buf["matches_formula"], name)
            self.assertEqual(buf["dtype"], "I64")
        self.assertEqual(self.fetch["schema"], "rk1828-layer1-ple-fetch-v1")
        self.assertEqual(self.fetch["unique_ids_docs"], 73830)
        self.assertEqual(self.fetch["total_ids_docs"], 12 * 512 * 16)
        self.assertEqual(self.fetch["shards_used_docs"], 128)
        self.assertEqual(len(self.fetch["doc_ngram_ids"]), 12)
        for did, m in self.fetch["doc_ngram_ids"].items():
            self.assertTrue(m["independent_python_equal"], did)
            self.assertEqual(m["shape"], [512, 16])
        rm = self.fetch["range_merging"]
        self.assertTrue(rm["adjacent_only"], rm)
        self.assertTrue(rm["all_responses_status_206"], rm)
        self.assertFalse(rm["server_ignored_range"], rm)
        rs = self.fetch["range_stats_this_run"]
        self.assertEqual(rm["content_range_checked"], rs["requests"])
        self.assertEqual(rm["length_checked"], rs["requests"])
        self.assertEqual(rm["row_sha256_checked"], rs["rows_fetched"])
        # Boundary IDs include global ends, across-tensor-shard and across-physical-file boundaries.
        bids = [b["ngram_id"] for b in self.fetch["boundary_ids_fetched"]]
        self.assertIn(0, bids)
        self.assertIn(spec["total_vocab_size"] - 1, bids)
        self.assertIn(spec["rows_per_shard"] - 1, bids)
        self.assertIn(spec["rows_per_shard"], bids)
        self.assertGreaterEqual(len(bids), 20)
        con = sqlite3.connect(str(ARCH / "source/ple/ple_row_cache.sqlite"))
        for b in self.fetch["boundary_ids_fetched"]:
            row = con.execute("SELECT shard_id,row_in_shard,sha256,length(data),data FROM rows WHERE ngram_id=?",
                              (int(b["ngram_id"]),)).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], b["shard_id"])
            self.assertEqual(row[1], b["row_in_shard"])
            self.assertEqual(row[2], b["sha256"])
            self.assertEqual(row[3], 256)
            self.assertEqual(hashlib.sha256(row[4]).hexdigest(), row[2])
        con.close()
        # Strict Range response rejection (HTTP 200 ignored Range / mismatched Content-Range / length).
        with self.assertRaises(RuntimeError):
            L1._check_range_response(_DummyResp(200, {"Content-Range": "bytes 0-255/1000"}, b"x" * 256),
                                     0, 255, 1000)
        with self.assertRaises(RuntimeError):
            L1._check_range_response(_DummyResp(206, {"Content-Range": "bytes 0-254/1000"}, b"x" * 255),
                                     0, 255, 1000)
        with self.assertRaises(RuntimeError):
            L1._check_range_response(_DummyResp(206, {"Content-Range": "bytes 0-255/999"}, b"x" * 256),
                                     0, 255, 1000)
        ok_data = L1._check_range_response(_DummyResp(206, {"Content-Range": "bytes 10-11/1000"}, b"ab"),
                                           10, 11, 1000)
        self.assertEqual(ok_data, b"ab")
        # Independent Python and torch n-gram IDs agree for a short prefix.
        tok = L1._doc_token_ids(ARCH, "encyclopedia_dev")[:16]
        self.assertTrue(np.array_equal(L1._torch_ngram_ids(tok, spec), L1.ngram_ids_independent(tok, spec)))

    def test_layer1_forward_prefix_and_archive(self):
        self.assertEqual(len(self.ext["docs"]), 12)
        self.assertEqual(self.prefix["layer0_prefix_bf16_matches_archive"], True)
        self.assertEqual(self.prefix["ngram_ids_equal_independent_python"], True)
        self.assertEqual(self.prefix["layer1_mlp_input_finite"], True)
        self.assertLess(self.prefix["ple_bf16_vs_fp32_reference"]["max_abs"], 0.02)
        self.assertLess(self.prefix["gdn_chunk_vs_recurrent_max_abs"], 1e-4)
        for ed in self.ext["docs"]:
            did = ed["doc_id"]
            hm = ed["hidden"]
            self.assertEqual(hm["layer"], 1)
            self.assertEqual(hm["shape"], [1, 512, 2048])
            self.assertTrue(hm["finite"])
            self.assertTrue(hm["fp16_finite"])
            self.assertTrue(hm["layer0_prefix_bf16_matches_archive"])
            fp = ARCH / hm["files"]["fp16_npy"]["path"]
            bf = ARCH / hm["files"]["bf16_bits"]["path"]
            self.assertEqual(_sha_file(fp), hm["files"]["fp16_npy"]["sha256"])
            self.assertEqual(_sha_file(bf), hm["files"]["bf16_bits"]["sha256"])
            fp16 = np.load(fp)
            self.assertEqual(fp16.shape, (512, 2048))
            self.assertTrue(np.isfinite(fp16).all())
            for name, info in hm["intermediates"].items():
                p = ARCH / info["path"]
                self.assertTrue(p.exists(), f"{did}/{name}")
                self.assertEqual(_sha_file(p), info["sha256"], f"{did}/{name}")
            ng = np.load(ARCH / "source/ple/ngram_ids" / f"{did}.npy")
            self.assertEqual(ng.shape, (512, 16))
            self.assertGreaterEqual(int(ng.min()), 0)
            self.assertLess(int(ng.max()), self.spec["total_vocab_size"])
        # Archive integrity: 12 docs, 60 routes, layer 1, references and weights hashes.
        self.assertTrue(self.plan["frozen_before_device_run"])
        self.assertEqual(self.plan["layer"], 1)
        self.assertEqual(len(self.plan["docs"]), 12)
        self.assertEqual(self.plan["pairing"]["formal_request_count"], 5400)
        self.assertEqual(self.plan["pairing"]["warmup_request_count"], 1080)
        self.assertTrue((ARCH / "eval_plan.json").exists())
        rep = CC.validate_matrix_archive(ARCH, verify_hashes=True, verify_references=True)
        self.assertTrue(rep["ok"], rep)
        # Spot route binding and negative injections.
        doc = next(d for d in self.prep["docs"] if d["doc_id"] == "encyclopedia_dev")
        rid = doc["routes"]["T8"]
        rdir = ARCH / "routes" / rid
        meta = json.loads((rdir / "route_meta.json").read_text())
        X = np.load(rdir / "X.npy")
        fp16 = np.load(ARCH / doc["hidden"]["files"]["fp16_npy"]["path"])
        CC.validate_route_binding(rid, X, meta, doc, fp16, {"start": 8, "T": 8}, expected_layer=1)
        bad_meta = copy.deepcopy(meta); bad_meta["layer"] = 0
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, bad_meta, doc, fp16, {"start": 8, "T": 8}, expected_layer=1)
        bad_doc = copy.deepcopy(doc); bad_doc["layer"] = 0
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, meta, bad_doc, fp16, {"start": 8, "T": 8}, expected_layer=1)
        bad_doc2 = copy.deepcopy(doc); bad_doc2["doc_id"] = "wrong_doc"
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, meta, bad_doc2, fp16, {"start": 8, "T": 8}, expected_layer=1)
        bad_meta2 = copy.deepcopy(meta); bad_meta2["doc_token_ids_sha256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, bad_meta2, doc, fp16, {"start": 8, "T": 8}, expected_layer=1)
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X[:, :4], meta, doc, fp16, {"start": 8, "T": 8}, expected_layer=1)
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, meta, doc, fp16[:16], {"start": 8, "T": 8}, expected_layer=1)
        # All routes must have layer-1 references, independent router metadata and features.
        self.assertEqual(len(self.prep["routes"]), 60)
        for rid, rmeta in self.prep["routes"].items():
            m = json.loads((ARCH / "routes" / rid / "route_meta.json").read_text())
            self.assertEqual(m["layer"], 1)
            self.assertEqual(m["suite"], "cross_corpus_layer1")
            for fn in ("slot_F.npy", "fused_fp32.npy", "fused_fp64.npy",
                       "shared_F_fp32.npy", "gate_sigmoid_fp32.npy", "Y_full_fp32.npy"):
                p = ARCH / "routes" / rid / "reference" / fn
                self.assertTrue(p.exists(), f"{rid}/{fn}")
                self.assertEqual(_sha_file(p), m["reference_files"][fn])
            for k in ("tasks", "rounds", "m4_tasks", "m8_tasks"):
                self.assertIn(k, rmeta["features"])

    def test_p1_device_validation_and_failed_attempt_preserved(self):
        single = json.loads((ARCH / "runs/p1_single_expert/result.json").read_text())
        self.assertTrue(single["ok"], single.get("failure_class"))
        self.assertTrue(all(v["ok"] for v in single["metrics"].values()))
        self.assertLess(single["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual(single["device_checks"]["err_event_after_hex"], "00" * 32)
        self.assertEqual(single["weights"]["Wg"]["sha256"], L1._sha_file(ARCH / "experts/expert0/weights/packed/Wg.packed.bin"))
        cov = json.loads((ARCH / "runs/p1_coverage_T32/result.json").read_text())
        self.assertTrue(cov["ok"], cov.get("failure_class"))
        self.assertEqual(cov["used_expert_count"], 256)
        self.assertTrue(cov["leak_ok"])
        self.assertTrue(all(v == 0 for v in cov["leak_bytes_banks"].values()))
        sample = cov["samples"][0]
        self.assertTrue(sample["fusion"]["ok"])
        self.assertTrue(sample["fusion"]["end_to_end_ok"])
        self.assertEqual(sample["err_event_hex"], "00" * 32)
        self.assertLess(cov["health_timing"]["ratio_post_over_pre"], 2.0)
        sub = json.loads((ARCH / "runs/p1_full_sublayer/result.json").read_text())
        self.assertTrue(sub["ok"], sub.get("failure_class"))
        self.assertTrue(sub["summary"]["all_ok"])
        self.assertTrue(sub["summary"]["all_router_ids_exact"])
        self.assertEqual(sub["summary"]["request_count"], 8)
        self.assertTrue(sub["leak_ok"])
        self.assertEqual(sub["err_event_hex_after"], "00" * 32)
        self.assertLess(sub["health_timing"]["ratio_post_over_pre"], 2.0)
        failed = ARCH / "runs/p1_coverage_T32_failed_budget_key"
        self.assertTrue((failed / "container_run.log").exists())
        self.assertIn("KeyError", (failed / "container_run.log").read_text(errors="replace"))
        self.assertFalse((failed / "result.json").exists())

    def test_p2_layer1_matrix_and_analysis(self):
        sessions = ("matrix_s0", "matrix_s1")
        for s in sessions:
            r = json.loads((ARCH / "runs" / s / "result.json").read_text())
            self.assertTrue(r["ok"], s)
            self.assertEqual(r["layer"], 1)
            self.assertEqual(r["formal_request_count"], 2700)
            self.assertEqual(r["warmup_request_count"], 540)
            self.assertEqual(r["hash_mismatch_count"], 0)
            self.assertTrue(r["leak_ok"])
            self.assertEqual(r["free_errors"], [])
            self.assertEqual(r["err_event_hex_after"], "00" * 32)
            self.assertLess(r["health_timing"]["ratio_post_over_pre"], 2.0)
            self.assertEqual(len(r["windows"]), 60)
            self.assertTrue(all(w["all_checks_ok"] and w["hash_identical"] for w in r["windows"].values()))
            self.assertTrue(all(w["arms"]["C"]["marker_validation_all_ok"] for w in r["windows"].values()))
            self.assertTrue(all(w["arms"][a]["config_readback_all_ok"]
                                for w in r["windows"].values() for a in "ABC"))
        r0 = json.loads((ARCH / "runs/matrix_s0/result.json").read_text())
        r1 = json.loads((ARCH / "runs/matrix_s1/result.json").read_text())
        self.assertEqual(r1["docs_run"], list(reversed(r0["docs_run"])))
        ds = json.loads((ARCH / "analysis/domain_summary.json").read_text())
        held_expect = {1: (7, 9, 0.341), 8: (6, 6, 0.589), 16: (8, 9, 1.050),
                       32: (8, 9, 1.584), 128: (9, 9, 6.332)}
        for T, (both, mean_pos, mean_ms) in held_expect.items():
            h = ds["heldout_overall"][str(T)]["paired_diffs"]["B_minus_C"]
            self.assertEqual(h["docs_positive_both_sessions"], both)
            self.assertEqual(h["docs_mean_positive"], mean_pos)
            self.assertAlmostEqual(h["two_session_doc_mean_ms"], mean_ms, places=3)
        over_expect = {1: (9, 12, 0.331), 8: (8, 8, 0.614), 16: (11, 12, 1.069),
                       32: (11, 12, 1.859), 128: (12, 12, 6.074)}
        for T, (both, mean_pos, mean_ms) in over_expect.items():
            o = ds["overall"][str(T)]["paired_diffs"]["B_minus_C"]
            self.assertEqual(o["docs_positive_both_sessions"], both)
            self.assertEqual(o["docs_mean_positive"], mean_pos)
            self.assertAlmostEqual(o["two_session_doc_mean_ms"], mean_ms, places=3)
        summary = json.loads((ARCH / "result_summary.json").read_text())
        self.assertEqual(summary["formal_requests"], 5400)
        self.assertEqual(summary["warmup_requests"], 1080)
        self.assertEqual(summary["hash_mismatches"], 0)
        self.assertEqual(summary["layer"], 1)
        self.assertLess(summary["max_final_Y_ratio"], 0.05)
        act = json.loads((ARCH / "analysis/activation_comparison.json").read_text())
        self.assertEqual(act["layer0_active_experts"], 249)
        self.assertEqual(act["layer1_active_experts"], 243)
        self.assertAlmostEqual(act["cosine_similarity_256"], 0.53147, places=4)
        self.assertEqual(act["top16_overlap"], 0)
        cost = json.loads((ARCH / "analysis/cost_model_cross_layer.json").read_text())
        for arm, want in {"A": 2.23, "B": 2.53, "C": 2.35}.items():
            self.assertAlmostEqual(cost["blind_with_layer0_model"]["arms"][arm]["blind_heldout_metrics"]["mape_pct"],
                                   want, delta=0.05)
        self.assertGreater(cost["blind_with_layer0_model"]["old_C1948_model_blind_vs_B_heldout"]["mape_pct"], 15.0)
        for arm in "ABC":
            self.assertTrue((ARCH / "analysis/window_summary.json").exists())
        for name in ("window_summary.json", "domain_summary.json", "activation_comparison.json",
                     "cross_layer_comparison.json", "cost_model_cross_layer.json",
                     "scheduling_upper_bound.json"):
            self.assertTrue((ARCH / "analysis" / name).exists(), name)
        self.assertTrue((ARCH / "README.md").exists())
        self.assertTrue((ARCH / "DECISION.md").exists())

    def test_p3_offline_capacity_and_failure_preserved(self):
        cap = json.loads((ARCH / "analysis/residency_capacity.json").read_text())["two_layers"]
        self.assertEqual(cap["weight_bytes_two_layers_per_core"], 805306368)
        self.assertEqual(cap["two_layers_separate_scratch_desc_per_core"], 810762240)
        self.assertEqual(cap["two_layers_headroom_no_reuse_bytes"], 262979584)
        self.assertEqual(cap["m8_descriptor_bytes_one_expert"], 20160)
        self.assertEqual(cap["m4_descriptor_bytes_one_expert"], 20160)
        out = json.loads((ARCH / "analysis/residency_outcome.json").read_text())
        self.assertTrue(out["reset_recovery"]["ok"])
        self.assertFalse(out["failed_full_two_layer_run"]["ok"])
        self.assertIn("RAW_MEM_ALLOC failed with status=-12",
                      out["failed_full_two_layer_run"]["exception_message"])
        self.assertIn("MSG_SETUP_MODEL_MEMORY failed with status=1",
                      out["failed_full_two_layer_run"]["health_after_error"])
        self.assertEqual(out["failed_full_two_layer_run"]["alternating_requests_completed"], 0)
        run = json.loads((ARCH / "runs/p3_two_layer_residency/result.json").read_text())
        self.assertFalse(run["ok"])
        self.assertIn("RAW_MEM_ALLOC failed with status=-12", run["exception"]["message"])
        self.assertNotIn("health_after", run)
        self.assertTrue(run["health_before"]["exact_match"])
        probe = json.loads((ARCH / "runs/p3_capacity_probe/result.json").read_text())
        self.assertTrue(probe["ok"])
        self.assertTrue(probe["leak_ok"])
        self.assertTrue(probe["err_event_zero"])
        self.assertLess(probe["health_timing"]["ratio_post_over_pre"], 2.0)
        self.assertEqual({c: v["blocks_allocated"] for c, v in probe["per_bank_6mib_blocks"].items()},
                         {"0": 106, "1": 106, "2": 103, "3": 106})
        self.assertEqual(probe["combined_all_banks_128x6mib_each"]["blocks_per_bank"],
                         {"0": 104, "1": 104, "2": 103, "3": 103})
        self.assertFalse(probe["capacity_128x6mib_blocks_per_core_all_banks"])
        probe_sum = out["post_reset_capacity_probe"]
        self.assertEqual(probe_sum["partial_second_layer_upper_bound_experts_total"], 158)
        self.assertEqual(probe_sum["missing_second_layer_experts_for_full_two_layers"], 98)
        self.assertTrue((ARCH / "boot_prepare_after_p3_reset/boot_prepare_result.json").exists())
        boot = json.loads((ARCH / "boot_prepare_after_p3_reset/boot_prepare_result.json").read_text())
        self.assertTrue(boot["ok"] and boot["ping_ok"] and boot["health_ok"])
        import inspect
        self.assertIn("allocs_ext", inspect.signature(MB.setup_resident_session).parameters)


if __name__ == "__main__":
    unittest.main()
