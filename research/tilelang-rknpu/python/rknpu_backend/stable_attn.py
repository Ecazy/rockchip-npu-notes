# SPDX-License-Identifier: GPL-3.0-or-later
"""Stable-softmax GQA attention for the SmolLM2 geometry (d64, 9Q/3KV).

This is a thin ctypes bridge to ``rk_npu_attention_f16_*`` in the source
library, reached through the same adapter library and the same device context /
IOMMU domain as the GEMM entry points.  The library keeps one native KV cache
per layer and one shared workspace; ``run`` is the chunked prefill query and
``decode`` appends a single new token before querying it.

Q is passed **unscaled**; the library applies 1/sqrt(head_dim) internally, so the
runner must not pre-scale it and must not use the old Host causal softmax.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

from .errors import RK_E_INVALID, RK_E_SHAPE, RK_E_UNSUPPORTED, reject


class _Library:
    def __init__(self, path: str):
        self.path = path
        self.cdll = ctypes.CDLL(path)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        self.cdll.smollm_attn_probe.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int)]
        self.cdll.smollm_attn_probe.restype = ctypes.c_int
        self.cdll.smollm_attn_cache_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p)]
        self.cdll.smollm_attn_cache_create.restype = ctypes.c_int
        self.cdll.smollm_attn_cache_free.argtypes = [ctypes.c_void_p]
        self.cdll.smollm_attn_cache_free.restype = None
        self.cdll.smollm_attn_cache_load.argtypes = [
            ctypes.c_void_p, u16p, u16p, ctypes.c_int]
        self.cdll.smollm_attn_cache_load.restype = ctypes.c_int
        self.cdll.smollm_attn_cache_info.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        self.cdll.smollm_attn_cache_info.restype = ctypes.c_int
        self.cdll.smollm_attn_workspace_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p)]
        self.cdll.smollm_attn_workspace_create.restype = ctypes.c_int
        self.cdll.smollm_attn_cache_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p)]
        self.cdll.smollm_attn_cache_create.restype = ctypes.c_int
        self.cdll.smollm_attn_cache_free.argtypes = [ctypes.c_void_p]
        self.cdll.smollm_attn_cache_free.restype = None
        self.cdll.smollm_attn_cache_load.argtypes = [
            ctypes.c_void_p, u16p, u16p, ctypes.c_int]
        self.cdll.smollm_attn_cache_load.restype = ctypes.c_int
        self.cdll.smollm_attn_cache_info.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        self.cdll.smollm_attn_cache_info.restype = ctypes.c_int
        self.cdll.smollm_attn_workspace_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p)]
        self.cdll.smollm_attn_workspace_create.restype = ctypes.c_int
        _ei = getattr(self.cdll, 'smollm_attn_exec_info', None)
        if _ei is not None:
            _ei.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                            ctypes.POINTER(ctypes.c_uint),
                            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int),
                            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
            _ei.restype = ctypes.c_int
        self.cdll.smollm_attn_workspace_free.argtypes = [ctypes.c_void_p]
        self.cdll.smollm_attn_workspace_free.restype = None
        self.cdll.smollm_attn_run.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, u16p, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)]
        self.cdll.smollm_attn_run.restype = ctypes.c_int
        self.cdll.smollm_attn_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, u16p, u16p, u16p,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)]
        self.cdll.smollm_attn_decode.restype = ctypes.c_int
        self.cdll.smollm_attn_last_error.argtypes = []
        self.cdll.smollm_attn_last_error.restype = ctypes.c_char_p

    def last_error(self) -> str:
        value = self.cdll.smollm_attn_last_error()
        return value.decode("utf-8", "replace") if value else "unknown error"


_LIBRARIES: dict[str, _Library] = {}


def _library(path: str | None = None) -> _Library:
    if path is None:
        path = os.environ.get("SMOLLM_GEMM_BACKEND_LIB", "")
    if not path:
        reject(RK_E_UNSUPPORTED,
               "SMOLLM_GEMM_BACKEND_LIB must name the attention-capable adapter",
               stage="stable_attn")
    key = str(Path(path).resolve())
    lib = _LIBRARIES.get(key)
    if lib is None:
        lib = _Library(key)
        _LIBRARIES[key] = lib
    return lib


def _f16_contig(a, shape, name: str) -> np.ndarray:
    x = np.ascontiguousarray(a, dtype=np.float16)
    if tuple(x.shape) != tuple(shape):
        reject(RK_E_SHAPE, f"{name} shape mismatch", stage="stable_attn",
               actual=list(x.shape), required=list(shape))
    return x


class StableAttentionCache:
    """One layer's native KV cache (capacity fixed at creation)."""

    def dump(self, start: int, count: int):
        """Debug-only read-only export of valid logical K/V: [heads,count,dim]."""
        fn = getattr(self.lib.cdll, 'smollm_attn_cache_dump', None)
        if fn is None:
            reject(RK_E_UNSUPPORTED, 'adapter lacks smollm_attn_cache_dump',
                   stage='stable_attn')
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                       ctypes.POINTER(ctypes.c_uint16),
                       ctypes.POINTER(ctypes.c_uint16)]
        fn.restype = ctypes.c_int
        length = int(self.info()['length'])
        if start < 0 or count < 0 or start > length or count > length - start:
            reject(RK_E_INVALID, 'cache_dump range outside valid length',
                   stage='stable_attn', actual=[start, count, length])
        kvh, dim = int(self.kv_heads), int(self.head_dim)
        k = np.empty((kvh, count, dim), dtype=np.uint16)
        v = np.empty((kvh, count, dim), dtype=np.uint16)
        rc = fn(self.handle, int(start), int(count),
                k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   'cache_dump failed: ' + self.lib.last_error(),
                   stage='stable_attn')
        return k, v

    def __init__(self, lib: _Library, handle, *, capacity: int):
        self.lib = lib
        self.handle = handle
        self.capacity = int(capacity)

    def load(self, k: np.ndarray, v: np.ndarray, length: int) -> None:
        """Replace the whole prefix (length=0 clears, pointers are then unused)."""
        if length == 0:
            rc = self.lib.cdll.smollm_attn_cache_load(
                self.handle, None, None, 0)
        else:
            rc = self.lib.cdll.smollm_attn_cache_load(
                self.handle,
                k.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), int(length))
        if rc != 0:
            reject(RK_E_UNSUPPORTED, f"attention cache load failed: {self.lib.last_error()}",
                   stage="stable_attn")

    def info(self) -> dict:
        length = ctypes.c_int()
        capacity = ctypes.c_int()
        kb = ctypes.c_uint64()
        vb = ctypes.c_uint64()
        tb = ctypes.c_uint64()
        if self.lib.cdll.smollm_attn_cache_info(
                self.handle, ctypes.byref(length), ctypes.byref(capacity),
                ctypes.byref(kb), ctypes.byref(vb), ctypes.byref(tb)) != 0:
            reject(RK_E_UNSUPPORTED, f"attention cache info failed: {self.lib.last_error()}",
                   stage="stable_attn")
        return {"length": int(length.value), "capacity": int(capacity.value),
                "key_bytes": int(kb.value), "value_bytes": int(vb.value),
                "tail_bytes": int(tb.value)}

    def free(self) -> None:
        if self.handle:
            self.lib.cdll.smollm_attn_cache_free(self.handle)
            self.handle = None


def _dump_bind(lib):
    fn = getattr(lib.cdll, 'rk_npu_attention_f16_cache_dump', None)
    if fn is None:
        return None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                   ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)]
    fn.restype = ctypes.c_int
    return fn


class StableAttention:
    """Shared workspace + one native KV cache per layer."""

    def __init__(self, query_heads: int, kv_heads: int, head_dim: int,
                 capacity: int, layers: int, *, kv_tile: int = 256,
                 library_path: str | None = None):
        self.lib = _library(library_path)
        self.query_heads = int(query_heads)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.capacity = int(capacity)
        self.kv_tile = int(kv_tile)
        kb = ctypes.c_uint64()
        vb = ctypes.c_uint64()
        tasks = ctypes.c_int()
        if self.lib.cdll.smollm_attn_probe(
                self.query_heads, self.kv_heads, self.head_dim, self.capacity,
                self.kv_tile, ctypes.byref(kb), ctypes.byref(vb),
                ctypes.byref(tasks)) != 0:
            reject(RK_E_UNSUPPORTED,
                   f"attention geometry rejected: {self.lib.last_error()}",
                   stage="stable_attn",
                   actual={"query_heads": self.query_heads,
                           "kv_heads": self.kv_heads,
                           "head_dim": self.head_dim,
                           "capacity": self.capacity})
        self.sizes = {"key_bytes": int(kb.value), "value_bytes": int(vb.value),
                      "tasks": int(tasks.value)}
        self.handle = ctypes.c_void_p()
        if self.lib.cdll.smollm_attn_workspace_create(
                self.query_heads, self.kv_heads, self.head_dim, self.capacity,
                self.kv_tile, ctypes.byref(self.handle)) != 0 or not self.handle.value:
            reject(RK_E_UNSUPPORTED,
                   f"attention workspace create failed: {self.lib.last_error()}",
                   stage="stable_attn")
        self.caches: list[StableAttentionCache] = []
        for _ in range(int(layers)):
            h = ctypes.c_void_p()
            if self.lib.cdll.smollm_attn_cache_create(
                    self.query_heads, self.kv_heads, self.head_dim,
                    self.capacity, self.kv_tile, ctypes.byref(h)) != 0 or not h.value:
                reject(RK_E_UNSUPPORTED,
                       f"attention cache create failed: {self.lib.last_error()}",
                       stage="stable_attn")
            cache = StableAttentionCache(self.lib, h, capacity=self.capacity)
            cache.kv_heads = int(self.kv_heads)
            cache.head_dim = int(self.head_dim)
            self.caches.append(cache)
        self.run_us: list[float] = []
        self.decode_us: list[float] = []
        self.load_us: list[float] = []
        self.reset_us: list[float] = []

    def exec_info(self) -> dict:
        """Read back what actually executed on this attention workspace.

        Everything comes from the last real run/decode step: submit mask of the
        graph's config, phase (0 prefill / 1 decode), real rows, KV length and
        the task count the library returned.  Read-only.
        """
        fn = getattr(self.lib.cdll, 'smollm_attn_exec_info', None)
        if fn is None:
            return {'available': False,
                    'reason': 'adapter lacks smollm_attn_exec_info'}
        if not getattr(self, 'handle', None) or not self.handle.value:
            return {'available': False, 'reason': 'workspace handle is null'}
        import ctypes as _ct
        fn.argtypes = [ctypes.c_void_p, _ct.POINTER(_ct.c_int),
                       _ct.POINTER(_ct.c_int), _ct.POINTER(_ct.c_int),
                       _ct.POINTER(_ct.c_int), _ct.POINTER(_ct.c_int),
                       _ct.POINTER(_ct.c_uint), _ct.POINTER(_ct.c_uint),
                       _ct.POINTER(_ct.c_int), _ct.POINTER(_ct.c_int),
                       _ct.POINTER(_ct.c_int), _ct.POINTER(_ct.c_int),
                       _ct.POINTER(_ct.c_int)]
        fn.restype = ctypes.c_int
        phase = _ct.c_int(-1); rows = _ct.c_int(0); qs = _ct.c_int(0)
        kv = _ct.c_int(0); span = _ct.c_int(0)
        req = _ct.c_uint(); act = _ct.c_uint(); cores = _ct.c_int()
        heads = _ct.c_int(); tasks = _ct.c_int(-1); matched = _ct.c_int(0)
        state = _ct.c_int(1)
        rc = fn(self.handle, _ct.byref(phase), _ct.byref(rows), _ct.byref(qs),
                _ct.byref(kv), _ct.byref(span), _ct.byref(req), _ct.byref(act),
                _ct.byref(cores), _ct.byref(heads), _ct.byref(tasks),
                _ct.byref(matched), _ct.byref(state))
        return {'available': True, 'rc': int(rc), 'state': int(state.value),
                'phase': 'prefill' if phase.value == 0 else
                         ('decode' if phase.value == 1 else 'unknown'),
                'rows': int(rows.value), 'query_start': int(qs.value),
                'kv_length': int(kv.value), 'compute_length': int(span.value),
                'requested_npu_core_mask': int(req.value),
                'actual_npu_core_mask': int(act.value),
                'cores': int(cores.value), 'heads_first': int(heads.value),
                'tasks': int(tasks.value), 'matched': bool(matched.value)}

    def reset(self) -> None:
        """Clear every layer's KV so no warmup/previous request state survives."""
        for cache in self.caches:
            cache.load(None, None, 0)
        for cache in self.caches:
            if cache.info()["length"] != 0:
                reject(RK_E_INVALID, "attention cache did not clear",
                       stage="stable_attn")

    def load_prefix(self, layer: int, k: np.ndarray, v: np.ndarray,
                    length: int) -> None:
        if length < 0 or length > self.capacity:
            reject(RK_E_SHAPE, "attention prefix length outside capacity",
                   stage="stable_attn", actual=length)
        kk = _f16_contig(k, (self.kv_heads, length, self.head_dim), "load k")
        vv = _f16_contig(v, (self.kv_heads, length, self.head_dim), "load v")
        self.caches[layer].load(kk, vv, length)
        info = self.caches[layer].info()
        if info["length"] != length:
            reject(RK_E_INVALID, "attention cache length after prefix load",
                   stage="stable_attn", actual=info["length"],
                   required=length)

    def run(self, layer: int, q: np.ndarray, rows: int, start: int) -> np.ndarray:
        """Query `rows` (1..32) real positions starting at absolute `start`."""
        qq = _f16_contig(q, (self.query_heads, rows, self.head_dim), "run q")
        out = np.empty((self.query_heads, rows, self.head_dim), dtype=np.float32)
        elapsed = ctypes.c_double()
        rc = self.lib.cdll.smollm_attn_run(
            self.handle, self.caches[layer].handle,
            qq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), int(rows),
            int(start), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(elapsed))
        if rc != 0:
            reject(RK_E_UNSUPPORTED, f"attention run failed: {self.lib.last_error()}",
                   stage="stable_attn")
        self.run_us.append(elapsed.value)
        return out

    def decode(self, layer: int, q: np.ndarray, k: np.ndarray,
               v: np.ndarray, timed: list | None = None) -> np.ndarray:
        """Append one token's K/V and query it; position comes from the cache."""
        qq = _f16_contig(q, (self.query_heads, 1, self.head_dim), "decode q")
        kk = _f16_contig(k, (self.kv_heads, 1, self.head_dim), "decode k")
        vv = _f16_contig(v, (self.kv_heads, 1, self.head_dim), "decode v")
        out = np.empty((self.query_heads, 1, self.head_dim), dtype=np.float32)
        elapsed = ctypes.c_double()
        if timed is not None:
            fn = getattr(self.lib.cdll, 'smollm_attn_decode_timed', None)
            if fn is None:
                reject(RK_E_UNSUPPORTED, 'adapter lacks timed decode',
                       stage='stable_attn')
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                           ctypes.POINTER(ctypes.c_uint16),
                           ctypes.POINTER(ctypes.c_uint16),
                           ctypes.POINTER(ctypes.c_uint16),
                           ctypes.POINTER(ctypes.c_float),
                           ctypes.POINTER(ctypes.c_double)]
            fn.restype = ctypes.c_int
            buf = (ctypes.c_double * 16)(*[0.0] * 16)
            rc = fn(self.handle, self.caches[layer].handle,
                    qq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    kk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    vv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), buf)
            for i in range(16):
                timed[i] = buf[i]
            elapsed = ctypes.c_double(timed[8])
        else:
            rc = self.lib.cdll.smollm_attn_decode(
                self.handle, self.caches[layer].handle,
                qq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                kk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                vv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(elapsed))
        if rc != 0:
            reject(RK_E_UNSUPPORTED, f"attention decode failed: {self.lib.last_error()}",
                   stage="stable_attn")
        self.decode_us.append(elapsed.value)
        return out

    def length(self, layer: int) -> int:
        return self.caches[layer].info()["length"]

    def inventory(self) -> dict:
        return {
            "backend": "stable_native",
            "query_heads": self.query_heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "capacity": self.capacity,
            "kv_tile": self.kv_tile,
            "layers": len(self.caches),
            "shared_workspace": 1,
            "sizes": dict(self.sizes),
            "cache_bytes_total": sum(
                c.info()["key_bytes"] + c.info()["value_bytes"]
                for c in self.caches),
        }

    def free(self) -> None:
        for cache in self.caches:
            cache.free()
        self.caches = []
        if self.handle and self.handle.value:
            self.lib.cdll.smollm_attn_workspace_free(self.handle)
            self.handle = ctypes.c_void_p()
