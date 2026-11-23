from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


SOURCE = (Path(__file__).resolve().parents[1]
          / "python/rknpu_backend/smollm.py")


def _decode_tail():
    tree = ast.parse(SOURCE.read_text())
    runner = next(node for node in tree.body
                  if isinstance(node, ast.ClassDef) and node.name == "SmolLM2Runner")
    method = next(node for node in runner.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_layer_decode")
    start = next(index for index, node in enumerate(method.body)
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "next_norm"
                         for target in node.targets))
    method.body = method.body[start:]
    module = ast.Module(body=[method], type_ignores=[])
    namespace = {"np": np, "_gt": False}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace["_layer_decode"]


class DecodeFfnNormTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.residual = np.zeros((1, 576), dtype=np.float16)
        self.normed = np.ones((1, 576), dtype=np.float16)

        def fused(first, second, key):
            self.calls.append(key)
            return self.residual, self.normed

        self.runner = SimpleNamespace(
            _in_decode=True, fuse_decode_ffn_norm=True, profile=False,
            fuse_decode_ffn_norm_calls=0,
            _prefill_add_rmsnorm_native=fused,
            _add=lambda first, second: self.residual,
        )
        self.tail = _decode_tail()
        self.tail.__globals__["down"] = self.residual

    def test_returns_norm_for_actual_next_layer_without_instance_state(self):
        residual, normed = self.tail(
            self.runner, 2, self.residual, 0, next_layer=7)
        self.assertIs(residual, self.residual)
        self.assertIs(normed, self.normed)
        self.assertEqual(self.calls, ["layer.7.input_norm"])
        self.assertEqual(self.runner.fuse_decode_ffn_norm_calls, 1)
        self.assertFalse(hasattr(self.runner, "_fused_next_norm"))

    def test_single_token_prefill_does_not_fuse(self):
        self.runner._in_decode = False
        _, normed = self.tail(self.runner, 0, self.residual, 0, next_layer=1)
        self.assertIsNone(normed)
        self.assertEqual(self.calls, [])

    def test_last_layer_does_not_fuse(self):
        _, normed = self.tail(self.runner, 29, self.residual, 0)
        self.assertIsNone(normed)
        self.assertEqual(self.calls, [])

    def test_disabled_and_unsupported_shapes_do_not_fuse(self):
        self.runner.fuse_decode_ffn_norm = False
        _, normed = self.tail(self.runner, 0, self.residual, 0, next_layer=1)
        self.assertIsNone(normed)
        self.runner.fuse_decode_ffn_norm = True
        for shape in ((2, 576), (1, 128)):
            _, normed = self.tail(
                self.runner, 0, np.zeros(shape, dtype=np.float16), 0, next_layer=1)
            self.assertIsNone(normed)
        self.assertEqual(self.calls, [])

    def test_failed_fusion_does_not_publish_state_or_increment_counter(self):
        def fail(*args):
            raise RuntimeError("injected failure")

        self.runner._prefill_add_rmsnorm_native = fail
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            self.tail(self.runner, 0, self.residual, 0, next_layer=1)
        self.assertFalse(hasattr(self.runner, "_fused_next_norm"))
        self.assertEqual(self.runner.fuse_decode_ffn_norm_calls, 0)
