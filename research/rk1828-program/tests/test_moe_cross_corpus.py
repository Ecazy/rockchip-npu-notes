#!/usr/bin/env python3
"""Offline validation and negative injection tests for the layer-0 cross-corpus matrix."""
import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_cross_corpus as CC  # noqa: E402

ARCH = ROOT / "results/2026-12-20-moe-cross-corpus-layer0"


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@unittest.skipUnless((ARCH / "prepare_manifest.json").exists(), "cross-corpus matrix not prepared")
class CrossCorpusArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prep = json.loads((ARCH / "prepare_manifest.json").read_text())
        cls.plan = json.loads((ARCH / "experiment_plan.json").read_text())
        cls.sel = json.loads((ARCH / "corpus_selection.json").read_text())

    def test_matrix_quota_ids_layers_and_budget(self):
        self.assertTrue(self.prep["frozen_before_device_run"])
        self.assertTrue(self.plan["frozen_before_device_run"])
        self.assertEqual(self.plan["layer"], 0)
        self.assertEqual(len(self.prep["docs"]), 12)
        for dom in ("encyclopedia", "code", "dialogue"):
            docs = [d for d in self.prep["docs"] if d["domain"] == dom]
            self.assertEqual(len(docs), 4)
            self.assertEqual(sum(1 for d in docs if d["role"] == "dev"), 1)
            self.assertEqual(sum(1 for d in docs if d["role"] == "validation"), 3)
            self.assertTrue(all(d["layer"] == 0 for d in docs))
            self.assertTrue(all(len(d["routes"]) == 5 for d in docs))
        self.assertEqual(len({d["doc_id"] for d in self.prep["docs"]}), 12)
        self.assertEqual(_sha_file(ARCH / "budget/frozen_budget.json"),
                         _sha_file(CC.B2_ROOT / "budget/frozen_budget.json"))
        self.assertEqual(self.plan["pairing"]["formal_request_count"], 5400)
        self.assertEqual(self.plan["pairing"]["warmup_request_count"], 1080)
        self.assertTrue((ARCH / "eval_plan.json").exists())
        self.assertEqual(self.plan["arms"]["A"]["m4_bucket"], False)
        self.assertEqual(self.plan["arms"]["B"]["m4_bucket"], True)
        self.assertEqual(self.plan["arms"]["C"]["chain_mode"], True)

    def test_corpus_provenance_and_dialogue_template(self):
        docs = self.prep["docs"]
        code_projects = {d["source"]["repo"] for d in docs if d["domain"] == "code"}
        self.assertEqual(len(code_projects), 4)
        for d in docs:
            if d["domain"] == "code":
                self.assertIn(d["source_record"]["license_spdx"], ("BSD-3-Clause", "Apache-2.0", "MIT"))
                self.assertTrue((ARCH / d["files"]["source"]["path"]).exists())
            if d["domain"] == "dialogue":
                self.assertIsNotNone(d["chat_template"])
                self.assertIn("chat_template.jinja", d["chat_template"]["source_path"])
                self.assertTrue(d["chat_template"]["rendering"])
            self.assertEqual(d["used_token_count"], 512)
            ids = json.loads((ARCH / d["files"]["token_ids"]["path"]).read_text())
            self.assertEqual(ids["count"], 512)
            self.assertEqual(ids["sha256"], d["token_ids_sha256"])
        self.assertIn("Homarus gammarus",
                      [e.get("title") for e in self.sel["domain_metadata"]["encyclopedia"]["exclusions"]])

    def test_archive_validation_and_negative_injections(self):
        rep = CC.validate_matrix_archive(ARCH, verify_hashes=False, verify_references=False)
        self.assertTrue(rep["ok"])
        doc = self.prep["docs"][0]
        rid = doc["routes"]["T1"]
        rdir = ARCH / "routes" / rid
        meta = json.loads((rdir / "route_meta.json").read_text())
        X = np.load(rdir / "X.npy")
        fp16 = np.load(ARCH / doc["hidden"]["files"]["fp16_npy"]["path"])
        win = {"start": 0, "T": 1}
        CC.validate_route_binding(rid, X, meta, doc, fp16, win)
        # wrong layer
        bad_layer = copy.deepcopy(meta); bad_layer["layer"] = 1
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, bad_layer, doc, fp16, win)
        bad_doc = copy.deepcopy(doc); bad_doc["layer"] = 1
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, meta, bad_doc, fp16, win)
        # wrong document / token hash binding
        bad_meta = copy.deepcopy(meta); bad_meta["doc_id"] = "wrong_doc"
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, bad_meta, doc, fp16, win)
        bad_meta2 = copy.deepcopy(meta); bad_meta2["doc_token_ids_sha256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, bad_meta2, doc, fp16, win)
        # truncated route or hidden input
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X[:, :10], meta, doc, fp16, win)
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, np.concatenate([X, X], axis=0), meta, doc, fp16, win)
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, X, meta, doc, fp16[:100], win)
        # changed X bytes
        badX = X.copy(); badX[0, 0] = np.float16(badX[0, 0] + 1)
        with self.assertRaises(RuntimeError):
            CC.validate_route_binding(rid, badX, meta, doc, fp16, win)

    def test_formal_sessions_control_and_analysis_artifacts(self):
        for sess in ("matrix_postreset_s0", "matrix_postreset_s1"):
            r = json.loads((ARCH / "runs" / sess / "result.json").read_text())
            self.assertTrue(r["ok"], sess)
            self.assertEqual(r["layer"], 0)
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
        r0 = json.loads((ARCH / "runs/matrix_postreset_s0/result.json").read_text())
        r1 = json.loads((ARCH / "runs/matrix_postreset_s1/result.json").read_text())
        self.assertEqual(r1["docs_run"], list(reversed(r0["docs_run"])))
        # failed pre-reset degradation preserved and not used as formal
        bad = json.loads((ARCH / "runs/matrix_s1/result.json").read_text())
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["failure_class"], "health_degradation")
        self.assertGreaterEqual(bad["health_timing"]["ratio_post_over_pre"], 2.0)
        for sess in ("control_s0_fixed", "control_s1_fixed"):
            c = json.loads((ARCH / "runs" / sess / "result.json").read_text())
            self.assertTrue(c["ok"], sess)
            self.assertEqual(c["formal_request_count"], 225)
            self.assertTrue(c["leak_ok"])
            self.assertEqual(c["err_event_hex_after"], "00" * 32)
        self.assertFalse(json.loads((ARCH / "runs/control_s0/result.json").read_text())["ok"])
        summary = json.loads((ARCH / "result_summary.json").read_text())
        self.assertEqual(summary["formal_requests"], 5400)
        self.assertEqual(summary["warmup_requests"], 1080)
        self.assertEqual(summary["hash_mismatches"], 0)
        self.assertTrue(summary["all_checks_ok"])
        heldout_expect = {1: (9, 9, 0.434), 8: (2, 2, -0.313), 16: (6, 8, 0.768),
                          32: (9, 9, 2.124), 128: (9, 9, 5.766)}
        for T, (both, mean_pos, mean_ms) in heldout_expect.items():
            h = summary["heldout_9_by_T"][str(T)]["B_minus_C"]
            self.assertEqual(h["docs_positive_both_sessions"], both)
            self.assertEqual(h["docs_mean_positive"], mean_pos)
            self.assertAlmostEqual(h["two_session_doc_mean_ms"], mean_ms, places=3)
            self.assertEqual(h["docs_total"], 9)
        self.assertEqual(summary["overall_by_T"]["16"]["B_minus_C"]["docs_positive_both_sessions"], 9)
        self.assertEqual(summary["overall_by_T"]["16"]["B_minus_C"]["docs_mean_positive"], 11)
        self.assertIn("docs_mean_positive", summary["metric_definitions"])
        self.assertFalse(summary["decision"]["scheduling_now"])
        self.assertTrue(summary["decision"]["layer1_next"])
        self.assertLess(summary["cost_model_recalibration"]["validation_metrics"]["B"]["mape_pct"], 5.0)
        self.assertGreater(summary["cost_model_recalibration"]["old_model_blind_vs_B"]["mape_pct"], 10.0)
        self.assertTrue((ARCH / "DECISION.md").exists())
        for name in ("window_summary.json", "domain_summary.json", "control_regression.json",
                     "scheduling_upper_bound.json", "cost_model_recalibration.json"):
            p = ARCH / "analysis" / name
            self.assertTrue(p.exists(), name)
            self.assertEqual(_sha_file(p), summary["analysis_files"][name])

    def test_stale_embedding_cache_rejected(self):
        wm = json.loads((ARCH / "source/layer0_weights_meta.json").read_text())
        tid = next(iter(wm["embed_rows"]))
        CC.validate_embed_row_cache(ARCH, int(tid), wm)
        with tempfile.TemporaryDirectory() as td:
            troot = Path(td)
            row_dir = troot / "source/weights/embed_rows"
            row_dir.mkdir(parents=True)
            m = wm["embed_rows"][tid]
            src = ARCH / m["path"]
            dst = row_dir / src.name
            shutil.copyfile(src, dst)
            m2 = copy.deepcopy(m); m2["path"] = str(dst.relative_to(troot))
            wm2 = {"source_mirror": wm["source_mirror"], "embed_rows": {tid: m2}}
            CC.validate_embed_row_cache(troot, int(tid), wm2)
            data = bytearray(dst.read_bytes()); data[0] ^= 0xFF; dst.write_bytes(data)
            with self.assertRaises(RuntimeError):
                CC.validate_embed_row_cache(troot, int(tid), wm2)
            # wrong revision metadata rejected too
            wm_rev = copy.deepcopy(wm2); wm_rev["source_mirror"]["modelscope_revision"] = "bad"
            dst.write_bytes(src.read_bytes())
            with self.assertRaises(RuntimeError):
                CC.validate_embed_row_cache(troot, int(tid), wm_rev)


if __name__ == "__main__":
    unittest.main()
