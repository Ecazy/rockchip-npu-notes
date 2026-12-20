#!/usr/bin/env python3
"""Offline verification of frozen real-corpus hidden-state and evaluation artifacts."""
import hashlib
import json
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/2026-12-20-moe-real-corpus"
B2 = ROOT / "results/2026-12-19-moe-baseline2"


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class RealCorpusArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep = json.loads((R / "prepare_manifest.json").read_text())
        cls.plan = json.loads((R / "eval_plan.json").read_text())

    def test_frozen_budget_and_source_provenance(self):
        self.assertTrue(self.prep["frozen_before_device_run"])
        self.assertTrue(self.plan["frozen_before_device_run"])
        self.assertEqual(_sha_file(R / "budget/frozen_budget.json"),
                         _sha_file(B2 / "budget/frozen_budget.json"))
        self.assertEqual(_sha_file(R / "budget/frozen_budget.json"), self.plan["budget_sha256"])
        self.assertEqual(_sha_file(R / "prepare_manifest.json"),
                         self.plan["prepare_manifest_sha256"])
        tok = self.prep["corpus_tokenization"]
        self.assertEqual(tok["dataset"], "Salesforce/wikitext")
        self.assertEqual(tok["dataset_revision"], "b08601e04326c79dfdd32d625aee71d232d685c3")
        self.assertEqual(tok["used_token_count"], 512)
        self.assertEqual(len(tok["used_token_ids"]), 512)
        ids_blob = struct.pack(f"<{len(tok['used_token_ids'])}I", *tok["used_token_ids"])
        self.assertEqual(hashlib.sha256(ids_blob).hexdigest(), tok["used_token_ids_sha256"])
        self.assertEqual(tok["used_token_ids_sha256"], self.plan["corpus_used_token_ids_sha256"])
        self.assertEqual(self.prep["model"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(self.prep["revision"], "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        self.assertEqual(
            _sha_file(R / "source/tokenizer/tiktoken.model"),
            "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315")
        self.assertEqual(
            _sha_file(R / "source/corpus/wikitext-2-raw-validation.parquet"),
            "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c")
        self.assertEqual(self.prep["hidden_states"]["computation"]["torch_num_threads"], 1)

    def test_hidden_states_bf16_and_fp16_hashes_and_values(self):
        stats = self.prep["hidden_states"]["stats"]
        bf = R / "source/hidden/layer0_mlp_input_bf16.bin"
        fp = R / "source/hidden/layer0_mlp_input_fp16.npy"
        self.assertEqual(_sha_file(bf), stats["bf16_bits_sha256"])
        self.assertEqual(_sha_file(fp), stats["fp16_npy_sha256"])
        self.assertEqual(stats["bf16_bits_sha256"], self.plan["hidden_states_bf16_sha256"])
        self.assertEqual(stats["fp16_npy_sha256"], self.plan["hidden_states_fp16_sha256"])
        bits = np.frombuffer(bf.read_bytes(), dtype="<u2").reshape(512, 2048)
        self.assertEqual(bits.size, 512 * 2048)
        f32 = (bits.astype(np.uint32) << 16).view(np.float32)
        self.assertTrue(np.isfinite(f32).all())
        self.assertAlmostEqual(float(f32.min()), stats["min"], places=6)
        self.assertAlmostEqual(float(f32.max()), stats["max"], places=6)
        self.assertAlmostEqual(float(f32.mean()), stats["mean"], places=5)
        self.assertAlmostEqual(float(f32.std()), stats["std"], places=5)
        fp16 = np.load(fp)
        self.assertEqual(fp16.shape, (512, 2048))
        self.assertEqual(fp16.dtype, np.float16)
        self.assertTrue(np.isfinite(fp16).all())

    def test_real_routes_are_exact_fp16_slices_of_hidden_states(self):
        fp16 = np.load(R / "source/hidden/layer0_mlp_input_fp16.npy")
        for rn, rm in self.plan["routes"].items():
            rdir = R / "routes" / rn
            X = np.load(rdir / "X.npy")
            self.assertEqual(X.shape, (rm["T"], 2048))
            self.assertEqual(X.dtype, np.float16)
            self.assertTrue(np.array_equal(X, fp16[rm["token_start"]:rm["token_end"]]))
            self.assertEqual(hashlib.sha256(X.tobytes()).hexdigest(), rm["X_sha256"])
            self.assertEqual(_sha_file(rdir / "X.npy"), rm["X_npy_file_sha256"])
            meta = json.loads((rdir / "route_meta.json").read_text())
            self.assertIn("real-corpus", meta["description"])
            self.assertTrue(meta["upstream_alignment"]["ids_exact"])
            self.assertEqual(meta["upstream_alignment"]["ids_slot_mismatches"], 0)
            self.assertTrue(all(meta["upstream_alignment"][k]["ok"]
                                for k in ("logits", "probs", "top8_weights")))
            self.assertEqual(rm["ids_sha256"], _sha_file(rdir / "ids.npy"))
            self.assertEqual(rm["alpha_sha256"], _sha_file(rdir / "alpha.npy"))

    def test_layer0_weight_slices_and_embedding_rows_match_metadata(self):
        wm = self.prep["layer0_weights"]
        self.assertEqual(wm["unique_token_count"], len(wm["embed_rows"]))
        self.assertGreater(wm["unique_token_count"], 100)
        self.assertEqual(len(wm["tensors"]), 17)
        for key, m in wm["tensors"].items():
            p = R / m["path"]
            self.assertTrue(p.exists(), key)
            self.assertEqual(p.stat().st_size, m["bytes"])
            self.assertEqual(_sha_file(p), m["sha256"])
        # sample embedding rows all match metadata
        for tid in list(wm["embed_rows"])[:24]:
            m = wm["embed_rows"][tid]
            p = R / m["path"]
            self.assertEqual(p.stat().st_size, 4096)
            self.assertEqual(_sha_file(p), m["sha256"])
        self.assertEqual(wm["source_mirror"]["hf_pinned_revision"],
                         "c93e56b88723044caa5fb44d752795e41f7a0cc8")

    def test_real_corpus_device_sessions_pass_and_preserve_distinction(self):
        for sess in ("real_corpus1", "real_corpus2"):
            res = json.loads((R / "runs" / sess / "result.json").read_text())
            self.assertTrue(res["ok"], sess)
            self.assertTrue(res["leak_ok"])
            self.assertEqual(res["err_event_hex_after"], "00" * 32)
            self.assertLess(res["health_timing"]["ratio_post_over_pre"], 2.0)
            self.assertTrue(res["distinction"]["real_corpus_hidden_states"])
            self.assertEqual(res["source"]["hidden_states_bf16_sha256"],
                             self.plan["hidden_states_bf16_sha256"])
            for rn in ("RC_T1", "RC_T8", "RC_T16", "RC_T32", "RC_T128"):
                ro = res["routes_out"][rn]
                self.assertTrue(ro["dispatch_features"]["N_task_formula_matches"])
                for arm in ("m4_bucket", "chain2_param", "m4_bucket_chain2"):
                    summ = ro["arms"][arm]["summary"]
                    self.assertTrue(summ["all_checks_ok"], (sess, rn, arm))
                    self.assertEqual(summ["Y_hash_identical_pairs"], 15)
                    self.assertEqual(summ["pairs"], 15)
                    if arm in ("chain2_param", "m4_bucket_chain2"):
                        self.assertTrue(summ[arm]["marker_validation_all_ok"])


if __name__ == "__main__":
    unittest.main()
