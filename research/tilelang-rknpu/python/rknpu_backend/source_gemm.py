# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin ctypes bridge to the SmolLM2 GEMM backend adapter.

The adapter exposes two backends behind one host boundary:
  0 = rknpu2_matmul_open rk_npu_mm FP16
  1 = Rockchip RKNN matmul FP16 normal A/C / native B

Two entry points exist for backend 0:
  * ``SourceGemmCall``       immutable packed B (projection / lm_head weights)
  * ``DynamicGemm``          streamed B supplied on every run (attention QK/PV)

Both are the same generic rk_npu_mm matrix interface.  The pure-source runner
uses ``DynamicGemm`` for attention so no TileLang RKPlan remains on its path.
"""
from __future__ import annotations

import ctypes
import os
import types
from pathlib import Path

import time

import numpy as np

from .errors import RK_E_INVALID, RK_E_SHAPE, RK_E_UNSUPPORTED, reject


class _Library:
    def __init__(self, path: str):
        self.path = path
        self.cdll = ctypes.CDLL(path)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        self.cdll.smollm_gemm_init.argtypes = [ctypes.c_char_p]
        self.cdll.smollm_gemm_init.restype = ctypes.c_int
        self.cdll.smollm_gemm_shutdown.argtypes = []
        self.cdll.smollm_gemm_shutdown.restype = None
        self.cdll.smollm_gemm_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p)]
        self.cdll.smollm_gemm_create.restype = ctypes.c_int
        create_rows = getattr(self.cdll, "smollm_gemm_create_rows", None)
        if create_rows is not None:
            create_rows.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_void_p)]
            create_rows.restype = ctypes.c_int
        self.has_rows_clone = create_rows is not None
        self.cdll.smollm_gemm_run.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_double)]
        self.cdll.smollm_gemm_run.restype = ctypes.c_int
        self.cdll.smollm_gemm_destroy.argtypes = [ctypes.c_void_p]
        self.cdll.smollm_gemm_destroy.restype = None
        self.cdll.smollm_gemm_last_error.argtypes = []
        self.cdll.smollm_gemm_last_error.restype = ctypes.c_char_p
        self.cdll.smollm_gemm_info.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int)]
        self.cdll.smollm_gemm_info.restype = ctypes.c_int
        # Dynamic-B (attention QK/PV) entry points.  Absent in older builds.
        create_dynamic = getattr(self.cdll, "smollm_gemm_create_dynamic", None)
        if create_dynamic is not None:
            create_dynamic.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
            create_dynamic.restype = ctypes.c_int
            run_dynamic = self.cdll.smollm_gemm_run_dynamic
            run_dynamic.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16),
                ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_double)]
            run_dynamic.restype = ctypes.c_int
            info_dynamic = self.cdll.smollm_gemm_dynamic_info
            info_dynamic.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
            info_dynamic.restype = ctypes.c_int
        self.has_dynamic = create_dynamic is not None
        rc = self.cdll.smollm_gemm_init(None)
        if rc != 0:
            raise RuntimeError(self.last_error())

    def last_error(self) -> str:
        value = self.cdll.smollm_gemm_last_error()
        return value.decode("utf-8", "replace") if value else "unknown error"


_LIBRARIES: dict[str, _Library] = {}


def _library(path: str | None = None) -> _Library:
    if path is None:
        path = os.environ.get("SMOLLM_GEMM_BACKEND_LIB", "")
    if not path:
        root = Path(__file__).resolve().parents[2]
        candidates = [
            root.parent / "custom-ops" / "build-host-mvp" /
            "libsmollm_gemm_backend.so",
            Path.cwd() / "libsmollm_gemm_backend.so",
        ]
        for candidate in candidates:
            if candidate.is_file():
                path = str(candidate)
                break
    if not path:
        reject(RK_E_UNSUPPORTED,
               "SMOLLM_GEMM_BACKEND_LIB is not set and no adapter was found",
               stage="source_gemm")
    key = str(Path(path).resolve())
    lib = _LIBRARIES.get(key)
    if lib is None:
        lib = _Library(key)
        _LIBRARIES[key] = lib
    return lib


class SourceGemmCall:
    """One prepared projection GEMM with immutable packed B."""

    BACKEND_IDS = {"source_mm": 0, "official_matmul": 1}

    def __init__(self, backend: str, plan, B: np.ndarray, *,
                 core_mask: int = 1, n_tile: int = 0, split_k: int = 0,
                 ac_layout: int = 0, library_path: str | None = None):
        if backend not in self.BACKEND_IDS:
            reject(RK_E_INVALID, f"unknown GEMM backend {backend!r}",
                   stage="source_gemm")
        self.backend = backend
        self.plan = plan
        self.last_profile = None
        self.shared_constant_actions = 0
        self.shared_constant_created = 0
        self.shared_constant_reused = 0
        self.shared_constant_bytes = 0
        self._closed = False
        inputs = [b for b in plan.bindings if b.role == "input"]
        outputs = [b for b in plan.bindings if b.role == "output"]
        constants = [b for b in plan.bindings if b.role == "constant"]
        if len(inputs) != 1 or len(outputs) != 1 or len(constants) != 1:
            reject(RK_E_UNSUPPORTED,
                   "source GEMM adapter only supports one A, one B, one C",
                   stage="source_gemm",
                   actual={"inputs": len(inputs), "outputs": len(outputs),
                           "constants": len(constants)})
        self.input_spec = inputs[0]
        self.output_spec = outputs[0]
        self.outputs = [self.output_spec]
        self.B = np.ascontiguousarray(B, dtype=np.float16)
        M = int(self.input_spec.shape[0])
        K = int(self.input_spec.shape[1])
        if tuple(self.B.shape) != (K, int(self.output_spec.shape[1])):
            reject(RK_E_SHAPE, "source GEMM B shape mismatch",
                   stage="source_gemm", actual=list(self.B.shape),
                   required=[K, int(self.output_spec.shape[1])])
        N = int(self.output_spec.shape[1])
        self.K = K
        self.N = N
        self.rows = M
        self.n_tile = int(n_tile)
        self.split_count = None
        self.part_k = None
        self.lib = _library(library_path)
        self._rows_handles: dict[int, ctypes.c_void_p] = {}
        # W8A8 (uniform): every external GEMM gets a quantized handle per M.
        import os as _os
        self.w8a8 = _os.environ.get('SMOLLM_W8A8', '0') == '1'
        self._quant: dict[int, object] = {}
        self.quant_rel_err = None
        self.handle = ctypes.c_void_p()
        b_ptr = self.B.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        rc = self.lib.cdll.smollm_gemm_create(
            self.BACKEND_IDS[backend], M, N, K, int(core_mask), b_ptr,
            ctypes.c_uint64(self.B.nbytes), int(n_tile), int(split_k),
            int(ac_layout), ctypes.byref(self.handle))
        if rc != 0 or not self.handle.value:
            reject(RK_E_UNSUPPORTED,
                   f"{backend} create failed: {self.lib.last_error()}",
                   stage="source_gemm")
        split = ctypes.c_int()
        part_k = ctypes.c_int()
        requested_mask = ctypes.c_uint()
        set_mask_rc = ctypes.c_int()
        actual_known = ctypes.c_int()
        actual_mask = ctypes.c_uint()
        a_bytes = ctypes.c_uint64()
        c_bytes = ctypes.c_uint64()
        layout = ctypes.c_int()
        if self.lib.cdll.smollm_gemm_info(
                self.handle, ctypes.byref(split), ctypes.byref(part_k),
                ctypes.byref(requested_mask), ctypes.byref(set_mask_rc),
                ctypes.byref(actual_known), ctypes.byref(actual_mask),
                ctypes.byref(a_bytes), ctypes.byref(c_bytes),
                ctypes.byref(layout)) != 0:
            reject(RK_E_UNSUPPORTED,
                   f"{backend} info failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self.info = {
            "n_tile": int(self.n_tile),
            "backend": backend,
            "M": M, "N": N, "K": K,
            "split_count": int(split.value), "part_k": int(part_k.value),
            "requested_npu_core_mask": int(requested_mask.value),
            "set_core_mask_rc": int(set_mask_rc.value),
            "actual_npu_core_mask_known": bool(actual_known.value),
            "actual_npu_core_mask": (int(actual_mask.value)
                                     if actual_known.value else None),
            "ac_layout": "native" if int(layout.value) else "normal",
            "host_a_bytes": int(a_bytes.value),
            "host_c_bytes": int(c_bytes.value),
        }

    def output_shape(self, inputs) -> tuple[int, int]:
        """Output shape for this call's actual A rows (M bucket by request)."""
        return (int(np.asarray(inputs[0]).shape[0]), self.N)

    def release_fp16_reference(self) -> None:
        """Drop the FP16 plan weights once quant handles own the data.

        In W8A8 mode every row-count handle owns a quantised copy inside the
        library, so the plan-level FP16 tensor is dead weight in RSS.
        """
        if (self.w8a8 and os.environ.get('SMOLLM_QUANT_RELEASE', '0') == '1'
                and getattr(self, 'B', None) is not None):
            try:
                rows_needed = set(self._quant) | {int(self.rows)}
                for r in list(rows_needed):
                    self._quant_for(r)
            except Exception:
                return
            self.B = None

    def _quant_for(self, rows: int):
        q = self._quant.get(int(rows))
        if q is None:
            from .source_gemm import QuantGemm
            q = QuantGemm(self.B, int(rows), core_mask=self.info.get(
                'requested_npu_core_mask') or 1, autotune=True)
            self._quant[int(rows)] = q
            if self.quant_rel_err is None:
                self.quant_rel_err = q.rel_err
        return q

    def prepare_rows(self, rows: int) -> None:
        """Create one extra workspace for a different M, sharing packed B."""
        rows = int(rows)
        if rows == self.rows or rows in self._rows_handles:
            return
        if self.backend != "source_mm" or not getattr(self.lib, "has_rows_clone", False):
            reject(RK_E_UNSUPPORTED,
                   f"{self.backend} cannot clone a workspace for another M",
                   stage="source_gemm", actual=rows)
        handle = ctypes.c_void_p()
        rc = self.lib.cdll.smollm_gemm_create_rows(
            self.handle, rows, int(self.n_tile), ctypes.byref(handle))
        if rc != 0 or not handle.value:
            reject(RK_E_UNSUPPORTED,
                   f"row workspace create failed: {self.lib.last_error()}",
                   stage="source_gemm", actual=rows)
        self._rows_handles[rows] = handle

    def _handle_for(self, rows: int) -> ctypes.c_void_p:
        if rows == self.rows:
            return self.handle
        handle = self._rows_handles.get(rows)
        if handle is None:
            self.prepare_rows(rows)
            handle = self._rows_handles[rows]
        return handle

    def run_into(self, inputs, outputs):
        if self.w8a8:
            rows = int(np.asarray(inputs[0]).shape[0])
            q = self._quant_for(rows)
            t0 = time.perf_counter()
            out = q.run(np.asarray(inputs[0]))
            elapsed = (time.perf_counter() - t0) * 1e6
            outputs[0][...] = out
            class _R:
                total_us = q.last_us
                submit_count = 1
                task_count = 0
            return _R(), elapsed
        if self._closed or not self.handle.value:
            reject(RK_E_INVALID, "source GEMM call is closed", stage="source_gemm")
        if len(inputs) != 1 or len(outputs) != 1:
            reject(RK_E_SHAPE, "source GEMM run arity must be 1/1",
                   stage="source_gemm")
        a = np.ascontiguousarray(inputs[0], dtype=np.float16)
        c = outputs[0]
        if c.dtype != np.float16 or not c.flags.c_contiguous:
            reject(RK_E_SHAPE, "source GEMM output must be contiguous FP16",
                   stage="source_gemm")
        rows = int(a.shape[0])
        if tuple(a.shape) != (rows, self.K) or tuple(c.shape) != (rows, self.N):
            reject(RK_E_SHAPE, "source GEMM run shape mismatch",
                   stage="source_gemm",
                   actual={"A": list(a.shape), "C": list(c.shape)},
                   required={"A": [rows, self.K], "C": [rows, self.N]})
        if rows != self.rows and rows not in self._rows_handles:
            self.prepare_rows(rows)
        elapsed_ms = ctypes.c_double()
        a_ptr = a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        c_ptr = c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        rc = self.lib.cdll.smollm_gemm_run(
            self._handle_for(rows), a_ptr, c_ptr, ctypes.byref(elapsed_ms))
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   f"{self.backend} run failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self.last_profile = {"c_runtime_us": elapsed_ms.value * 1000.0}
        report = types.SimpleNamespace(
            total_us=elapsed_ms.value * 1000.0,
            task_count=1, submit_count=1,
            upload_calls=1, upload_bytes=int(a.nbytes),
            download_calls=1, download_bytes=int(c.nbytes),
        )
        return report, elapsed_ms.value * 1000.0

    def close(self) -> None:
        if self._closed:
            return
        for handle in self._rows_handles.values():
            if handle and handle.value:
                self.lib.cdll.smollm_gemm_destroy(handle)
        self._rows_handles.clear()
        if self.handle.value:
            self.lib.cdll.smollm_gemm_destroy(self.handle)
            self.handle = ctypes.c_void_p()
        self._closed = True


class NativeSwiGLU:
    """Native FP32 SwiGLU for one packed FP16 [rows, 2*inter] tensor.

    Same formula and writeback as the NumPy host action (g*sigmoid(g)*u in
    FP32, one FP16 narrowing) but without materialising float32 gate/up/sigmoid
    temporaries, so the A/B only changes the implementation of one host action.
    """

    def __init__(self, *, threads: int = 4, library_path: str | None = None):
        self.threads = int(threads)
        self.lib = _library(library_path)
        fn = getattr(self.lib.cdll, "smollm_swiglu_f16", None)
        if fn is None:
            reject(RK_E_UNSUPPORTED,
                   "adapter library lacks smollm_swiglu_f16",
                   stage="source_gemm")
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
                       ctypes.c_int, ctypes.c_int,
                       ctypes.POINTER(ctypes.c_uint16)]
        fn.restype = ctypes.c_int
        self._fn = fn

    def run(self, gate_up: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(gate_up, dtype=np.float16)
        if x.ndim != 2 or x.shape[1] % 2:
            reject(RK_E_SHAPE, "native swiglu needs FP16 [rows, 2*inter]",
                   stage="source_gemm", actual=list(x.shape))
        rows, width = x.shape
        inter = width // 2
        out = np.empty((rows, inter), dtype=np.float16)
        rc = self._fn(x.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                      int(rows), int(inter), int(self.threads),
                      out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        if rc != 0:
            reject(RK_E_UNSUPPORTED, f"native swiglu failed: {self.lib.last_error()}",
                   stage="source_gemm")
        return out


class NativeAddRMSNorm:
    """Native FP32 residual add + last-axis RMSNorm, same rounding points as the
    NumPy ``tensor.add_rmsnorm.last_axis.v1`` host action: the residual sum is
    narrowed to FP16 and returned, and the norm reads that narrowed value."""

    def __init__(self, *, library_path: str | None = None):
        self.lib = _library(library_path)
        fn = getattr(self.lib.cdll, "smollm_add_rmsnorm_f16", None)
        if fn is None:
            reject(RK_E_UNSUPPORTED, "adapter lacks smollm_add_rmsnorm_f16",
                   stage="source_gemm")
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
                       ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int,
                       ctypes.c_float, ctypes.POINTER(ctypes.c_uint16),
                       ctypes.POINTER(ctypes.c_uint16)]
        fn.restype = ctypes.c_int
        self._fn = fn

    def run(self, a: np.ndarray, b: np.ndarray, gamma: np.ndarray, eps: float):
        aa = np.ascontiguousarray(a, dtype=np.float16)
        bb = np.ascontiguousarray(b, dtype=np.float16)
        gg = np.ascontiguousarray(gamma, dtype=np.float16)
        if aa.shape != bb.shape or aa.ndim != 2 or gg.shape != (aa.shape[1],):
            reject(RK_E_SHAPE, "native add_rmsnorm shape mismatch",
                   stage="source_gemm",
                   actual={"a": list(aa.shape), "b": list(bb.shape),
                           "gamma": list(gg.shape)})
        rows, dim = aa.shape
        h = np.empty((rows, dim), dtype=np.float16)
        y = np.empty((rows, dim), dtype=np.float16)
        rc = self._fn(aa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                      bb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                      gg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                      int(rows), int(dim), float(eps),
                      h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                      y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   f"native add_rmsnorm failed: {self.lib.last_error()}",
                   stage="source_gemm")
        return h, y


class MmStageProfile:
    """Cumulative stage profile of the library host-run path (run_packed_b).

    Stages are the code regions separable in that path: pack_a, pack_b (0 for a
    packed-B run), sync_in, bind (device-buffer binding), submit, sync_out,
    unpack.  `submit` covers driver submission plus the wait for completion and
    may include device execution, so it is NOT pure NPU execution time.  Count
    fields come from the real submit entry (attempted / ok / failed).
    """

    FIELDS = ("pack_a_us", "pack_b_us", "sync_in_us", "bind_us",
              "submit_us", "sync_out_us", "unpack_us", "total_us")

    class _S(ctypes.Structure):
        _fields_ = ([('calls', ctypes.c_uint64), ('attempted', ctypes.c_uint64),
                     ('ok', ctypes.c_uint64), ('failed', ctypes.c_uint64)] +
                    [(f, ctypes.c_double) for f in
                     ('pack_a_us', 'pack_b_us', 'sync_in_us', 'bind_us',
                      'submit_us', 'sync_out_us', 'unpack_us', 'total_us')])

    def __init__(self, library: str = 'librk_npu_matmul.so'):
        self.lib = ctypes.CDLL(library)
        self.lib.rk_npu_mm_profile_reset.argtypes = []
        try:
            self.lib.rk_npu_mm_profile_enable.argtypes = [ctypes.c_int]
            self.lib.rk_npu_mm_profile_enable(0)   # default: no clock reads
            self._can_enable = True
        except AttributeError:
            self._can_enable = False   # plain library: instrumentation absent
        self.lib.rk_npu_mm_profile_get.argtypes = [ctypes.POINTER(self._S)]
        self._s = self._S()
        self._prev = {k: 0.0 for k in self.FIELDS}

    def enable(self, on: bool):
        if self._can_enable:
            self.lib.rk_npu_mm_profile_enable(1 if on else 0)

    def reset(self):
        self.lib.rk_npu_mm_profile_reset()
        for k in self.FIELDS:
            self._prev[k] = 0.0

    def delta(self):
        self.lib.rk_npu_mm_profile_get(ctypes.byref(self._s))
        d = {}
        prev = self._prev
        for k in self.FIELDS:
            v = float(getattr(self._s, k))
            d[k] = v - prev[k]
            prev[k] = v
        d['calls'] = float(self._s.calls)
        d['attempted'] = float(self._s.attempted)
        d['ok'] = float(self._s.ok)
        d['failed'] = float(self._s.failed)
        return d


class LmHeadBatch:
    """One typed batch submit for the lm_head shards (shared A, distinct B).

    batch_count=shards, batch_stride_a=0, batch_stride_b=K*N,
    batch_stride_c=M*N, single core, split-K off.  Weights are packed and the
    plan/workspace created here, at init; nothing is rebuilt per request.
    """

    def __init__(self, B_shards: np.ndarray, rows: int, *, core_mask: int = 1,
                 n_tile: int = 0, ac_layout: int = 0,
                 library_path: str | None = None):
        self.lib = _library(library_path)
        w = np.ascontiguousarray(B_shards, dtype=np.float16)
        if w.ndim != 3:
            reject(RK_E_SHAPE, "lm_head batch B must be [shards,K,N]",
                   stage="source_gemm", actual=list(w.shape))
        self.shards, self.K, self.N = (int(x) for x in w.shape)
        # The C entry copies B into a device-side packed image, so the host
        # array is only needed for the call below.  Keeping it alive would pin
        # ~54 MiB for the whole process for no reason.
        self.host_weight_bytes = int(w.nbytes)
        self.handle = ctypes.c_void_p()
        fn = self.lib.cdll.smollm_lm_head_batch_create
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.POINTER(ctypes.c_uint16), ctypes.c_uint64,
                       ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
                       ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_int
        self._M = int(rows)
        rc = fn(self._M, self.N, self.K, self.shards,
                w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_uint64(w.nbytes), ctypes.c_uint32(int(core_mask)),
                int(n_tile), int(ac_layout), ctypes.byref(self.handle))
        del w   # C side copied it into the packed device image
        if rc != 0 or not self.handle.value:
            reject(RK_E_UNSUPPORTED,
                   f"lm_head batch create failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self._run = self.lib.cdll.smollm_lm_head_batch_run
        self._run.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
                              ctypes.POINTER(ctypes.c_uint16),
                              ctypes.POINTER(ctypes.c_double)]
        self._run.restype = ctypes.c_int
        self._info = self.lib.cdll.smollm_lm_head_batch_info
        self._info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
                               ctypes.POINTER(ctypes.c_uint64),
                               ctypes.POINTER(ctypes.c_uint64),
                               ctypes.POINTER(ctypes.c_double)]
        self._info.restype = ctypes.c_int
        self.completed_calls = 0
        self.failed_calls = 0
        self.tasks_per_submit = 0
        self.last_inner_us = 0.0

    def run(self, hidden: np.ndarray) -> np.ndarray:
        """hidden [M,K] -> logits [M, shards*N] in shard order."""
        a = np.ascontiguousarray(hidden, dtype=np.float16)
        if a.ndim != 2 or a.shape[1] != self.K:
            reject(RK_E_SHAPE, "lm_head batch needs [M,K] hidden",
                   stage="source_gemm", actual=list(a.shape))
        rows = int(a.shape[0])
        if rows != self._M:
            reject(RK_E_UNSUPPORTED,
                   "lm_head batch plan was created for a different row count",
                   stage="source_gemm", actual=[rows, self._M])
        out = np.empty((self.shards, rows, self.N), dtype=np.float16)
        inner = ctypes.c_double()
        rc = self._run(self.handle,
                       a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                       ctypes.byref(inner))
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   f"lm_head batch run failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self.last_inner_us = float(inner.value)
        self._refresh()
        # shard-major [shards,M,N] -> [M, shards*N] (the original vocab order)
        return np.ascontiguousarray(out.transpose(1, 0, 2).reshape(rows, -1))

    def _refresh(self):
        a = ctypes.c_uint64(); t = ctypes.c_uint64()
        s = ctypes.c_uint64(); i = ctypes.c_double()
        if self._info(self.handle, ctypes.byref(a), ctypes.byref(t),
                      ctypes.byref(s), ctypes.byref(i)) == 0:
            self.completed_calls, self.failed_calls, self.tasks_per_submit = (
                int(a.value), int(t.value), int(s.value))
            self.last_inner_us = float(i.value)

    def close(self):
        if self.handle.value:
            self.lib.cdll.smollm_lm_head_batch_destroy(self.handle)
            self.handle = ctypes.c_void_p()


class QuantGemm:
    """W8A8 (f16i8f16 dynamic) projection built from the FP16 plan weights.

    Per-output-channel symmetric INT8 RTN of B at load time; per-token dynamic
    activation quantisation inside the library.  The author's autotuner picks
    k_tile / n_tile / masks for this exact (M,N,K) once, at creation.
    """

    def __init__(self, B_kn: np.ndarray, M: int, *, core_mask: int = 1,
                 autotune: bool = True, library_path: str | None = None):
        self.lib = _library(library_path)
        b = np.ascontiguousarray(B_kn, dtype=np.float32)      # [K, N]
        if b.ndim != 2:
            reject(RK_E_SHAPE, "quant B must be [K,N]", stage="source_gemm",
                   actual=list(b.shape))
        self.K, self.N = int(b.shape[0]), int(b.shape[1])
        # Offline cache: per-channel INT8 RTN is deterministic, so hash the FP32
        # weights and reuse a stored (q, scale) pair instead of recomputing it on
        # every process start (that recomputation was the startup CPU cost).
        import hashlib
        cache_dir = os.environ.get('SMOLLM_QUANT_CACHE', '')
        digest = hashlib.sha256(b.tobytes()).hexdigest()[:32]
        cache_path = (Path(cache_dir) / (digest + '.npz')) if cache_dir else None
        q = scale = None
        if cache_path is not None and cache_path.exists():
            try:
                with np.load(cache_path) as z:
                    q, scale = z['q'], z['s']
                if q.shape != b.shape:
                    q = scale = None
            except Exception:
                q = scale = None
        if q is None:
            amax = np.abs(b).max(axis=0)
            scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.rint(b / scale[None, :]), -127, 127).astype(np.int8)
            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(cache_path, q=q, s=scale)
                except OSError:
                    pass
        self.Bq, self.scale = q, scale
        self.rel_err = float(np.linalg.norm(b - q.astype(np.float32) * scale[None, :])
                             / max(np.linalg.norm(b), 1e-12))
        self.M = int(M)
        self.handle = ctypes.c_void_p()
        fn = self.lib.cdll.smollm_quant_create
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
                       ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
                       ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_int
        rc = fn(self.M, self.N, self.K, ctypes.c_uint32(int(core_mask)),
                q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1 if autotune else 0, ctypes.byref(self.handle))
        if rc != 0 or not self.handle.value:
            reject(RK_E_UNSUPPORTED,
                   f"quant create failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self._run = self.lib.cdll.smollm_quant_run
        self._run.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
                              ctypes.POINTER(ctypes.c_uint16),
                              ctypes.POINTER(ctypes.c_double)]
        self._run.restype = ctypes.c_int
        info = self.lib.cdll.smollm_quant_info
        info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                         ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint),
                         ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
        info.restype = ctypes.c_int
        k_t, n_t = ctypes.c_int(), ctypes.c_int()
        mask, threads = ctypes.c_uint(), ctypes.c_int()
        tot = ctypes.c_double()
        info(self.handle, ctypes.byref(k_t), ctypes.byref(n_t), ctypes.byref(mask),
             ctypes.byref(threads), ctypes.byref(tot))
        self.k_tile, self.n_tile = int(k_t.value), int(n_t.value)
        self.npu_mask, self.cpu_threads = int(mask.value), int(threads.value)

    def run(self, A_mk: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(A_mk, dtype=np.float16)
        if a.shape != (self.M, self.K):
            reject(RK_E_SHAPE, "quant run needs [M,K] FP16 input",
                   stage="source_gemm", actual=list(a.shape),
                   required=[self.M, self.K])
        out = np.empty((self.M, self.N), dtype=np.float16)
        us = ctypes.c_double()
        rc = self._run(self.handle,
                       a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                       out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                       ctypes.byref(us))
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   f"quant run failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self.last_us = float(us.value)
        return out

    def close(self):
        if self.handle.value:
            self.lib.cdll.smollm_quant_destroy(self.handle)
            self.handle = ctypes.c_void_p()


class DynamicGemm:
    """One streamed-B FP16 GEMM on the generic rk_npu_mm interface.

    Used for attention QK (B = K^T, optional trans_b) and PV (B = V).  The B
    operand is supplied per call, so the same plan/workspace serves every
    layer, KV head and decode step of the model.
    """

    def __init__(self, M: int, N: int, K: int, *, core_mask: int = 1,
                 trans_b: int = 0, split_k: int = 0,
                 library_path: str | None = None):
        self.M, self.N, self.K = int(M), int(N), int(K)
        self.trans_b = int(trans_b)
        self.lib = _library(library_path)
        if not getattr(self.lib, "has_dynamic", False):
            reject(RK_E_UNSUPPORTED,
                   "adapter library lacks smollm_gemm_create_dynamic",
                   stage="source_gemm")
        self.handle = ctypes.c_void_p()
        rc = self.lib.cdll.smollm_gemm_create_dynamic(
            self.M, self.N, self.K, int(core_mask), self.trans_b,
            int(split_k), ctypes.byref(self.handle))
        if rc != 0 or not self.handle.value:
            reject(RK_E_UNSUPPORTED,
                   f"dynamic create failed: {self.lib.last_error()}",
                   stage="source_gemm",
                   actual={"M": self.M, "N": self.N, "K": self.K,
                           "trans_b": self.trans_b})
        trans_b = ctypes.c_int()
        split = ctypes.c_int()
        part_k = ctypes.c_int()
        mask = ctypes.c_uint()
        a_bytes = ctypes.c_uint64()
        b_bytes = ctypes.c_uint64()
        c_bytes = ctypes.c_uint64()
        if self.lib.cdll.smollm_gemm_dynamic_info(
                self.handle, ctypes.byref(trans_b), ctypes.byref(split),
                ctypes.byref(part_k), ctypes.byref(mask),
                ctypes.byref(a_bytes), ctypes.byref(b_bytes),
                ctypes.byref(c_bytes)) != 0:
            reject(RK_E_UNSUPPORTED,
                   f"dynamic info failed: {self.lib.last_error()}",
                   stage="source_gemm")
        self.info = {
            "backend": "source_mm_dynamic_b",
            "M": self.M, "N": self.N, "K": self.K,
            "trans_b": int(trans_b.value),
            "split_count": int(split.value),
            "part_k": int(part_k.value),
            "actual_npu_core_mask": int(mask.value),
            "host_a_bytes": int(a_bytes.value),
            "host_b_bytes": int(b_bytes.value),
            "host_c_bytes": int(c_bytes.value),
        }
        self._closed = False

    def run(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float,
                                                         object]:
        if self._closed or not self.handle.value:
            reject(RK_E_INVALID, "dynamic GEMM is closed", stage="source_gemm")
        a = np.ascontiguousarray(A, dtype=np.float16)
        b = np.ascontiguousarray(B, dtype=np.float16)
        b_expected = ((self.N, self.K) if self.trans_b
                      else (self.K, self.N))
        if tuple(a.shape) != (self.M, self.K) or tuple(b.shape) != b_expected:
            reject(RK_E_SHAPE, "dynamic GEMM operand shape mismatch",
                   stage="source_gemm",
                   actual={"A": list(a.shape), "B": list(b.shape)},
                   required={"A": [self.M, self.K],
                             "B": list(b_expected)})
        c = np.empty((self.M, self.N), dtype=np.float16)
        elapsed_ms = ctypes.c_double()
        rc = self.lib.cdll.smollm_gemm_run_dynamic(
            self.handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(elapsed_ms))
        if rc != 0:
            reject(RK_E_UNSUPPORTED,
                   f"dynamic run failed: {self.lib.last_error()}",
                   stage="source_gemm")
        elapsed_us = elapsed_ms.value * 1000.0
        report = types.SimpleNamespace(
            total_us=elapsed_us, task_count=1, submit_count=1,
            upload_calls=1, upload_bytes=int(a.nbytes + b.nbytes),
            download_calls=1, download_bytes=int(c.nbytes))
        return c, elapsed_us, report

    def close(self) -> None:
        if self._closed:
            return
        for handle in self._rows_handles.values():
            if handle and handle.value:
                self.lib.cdll.smollm_gemm_destroy(handle)
        self._rows_handles.clear()
        if self.handle.value:
            self.lib.cdll.smollm_gemm_destroy(self.handle)
            self.handle = ctypes.c_void_p()
        self._closed = True
