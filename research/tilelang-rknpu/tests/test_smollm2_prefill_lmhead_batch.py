"""`SMOLLM_LM_HEAD_BATCH=1` must also cover the generation (last-row) prefill path.

The full-logits reference path (`return_all_logits`, used by teacher forcing)
keeps its 12 shard calls; only the single-row generation tail switches to the
batch submit, and `SMOLLM_LM_HEAD_BATCH_VERIFY=1` cross-checks it.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np

SOURCE = (Path(__file__).resolve().parents[1]
          / "python/rknpu_backend/smollm.py")


def _prefill_method():
    tree = ast.parse(SOURCE.read_text())
    runner = next(node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "SmolLM2Runner")
    return next(node for node in runner.body
                if isinstance(node, ast.FunctionDef) and node.name == "_layer_prefill")


class _Call:
    def __init__(self, rows):
        self.rows = rows
        self.calls = 0

    def __call__(self, key, inputs, **kw):          # stand-in for _run_plan
        self.calls += 1
        return [np.zeros((inputs[0].shape[0], 8), dtype=np.float16)]


class _Batch:
    def __init__(self):
        self.calls = 0

    def run(self, hidden):
        self.calls += 1
        return np.zeros((hidden.shape[0], 96), dtype=np.float16)


class PrefillLmHeadBatchTests(unittest.TestCase):
    def test_source_shard_loop_is_guarded_by_the_batch_object(self):
        src = SOURCE.read_text()
        self.assertIn("if self._lm_head_batch is not None:", src)
        # the reference (full-logits) path must stay on the shard loop
        ref = src.index("if return_all_logits:")
        guard = src.index("if self._lm_head_batch is not None:")
        self.assertLess(ref, guard)
        self.assertIn("self._lm_head_logits_batched(last)", src)

    def test_decode_one_and_prefill_both_use_the_batch(self):
        src = SOURCE.read_text()
        self.assertEqual(src.count("self._lm_head_logits_batched("), 2)  # prefill tail + decode_one


if __name__ == '__main__':
    unittest.main()
