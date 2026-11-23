#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""RK3588 board runner for the frozen SmolLM2 package.

The Host prepares a request JSON with token ids (chat-template rendering is a
Host responsibility).  This process opens the NPU provider exactly once, loads
the compiled package, executes one or more requests, and writes raw arrays plus
run statistics.  It never opens RKNN/RKLLM or a CPU model implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import ctypes
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except Exception:
        return ""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_info() -> dict:
    info = {"ru_maxrss_kb": int(resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss)}
    try:
        status = Path("/proc/self/status").read_text()
        for line in status.splitlines():
            if line.startswith(("VmPeak:", "VmHWM:", "VmRSS:")):
                key, value = line.split(":", 1)
                info[key.lower()] = value.strip()
    except Exception:
        pass
    info["npu_load_after"] = _read("/sys/kernel/debug/rknpu/load")
    return info


def _nofile_limit() -> int | None:
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY:
        return None
    return int(soft)


_PATH_COUNTER_ATTRS = (
    "prefill_qkv_rope_calls",
    "attn_out_copy_calls",
    "fuse_prefill_ffn_norm_calls",
    "prefill_rmsnorm_calls",
    "prefill_add_rmsnorm_calls",
    "decode_rmsnorm_calls",
    "fuse_decode_ffn_norm_calls",
)


def summarize_dispatch_audit(audit: dict, strict: bool) -> dict:
    """Summarise the dispatch audit without ever hiding an unverified handle.

    `audit` maps ``key -> {rows: record}`` (one record per executed row count, so
    evidence for different M values never overwrites each other).  Query errors,
    unknown `actual` masks, failed `set_core_mask`, and requested/actual
    mismatches are counted in `failed_or_unverified` and kept verbatim in
    `failures`; only clean handles go into `sample`.
    """
    flat = {}
    for key, per_rows in audit.items():
        if isinstance(per_rows, dict) and per_rows and all(
                isinstance(v, dict) for v in per_rows.values()):
            for rows, rec in per_rows.items():
                flat['%s@%s' % (key, rows)] = rec
        else:                       # legacy shape: one record per key
            flat[key] = per_rows
    bad = {}
    for key, rec in flat.items():
        if ('error' in rec
                or rec.get('actual_npu_core_mask') is None
                or rec.get('set_core_mask_rc') not in (0, None)
                or rec.get('actual_npu_core_mask')
                != rec.get('requested_npu_core_mask')):
            bad[key] = rec
    ok = {k: v for k, v in flat.items() if k not in bad}
    prefill = {k: v for k, v in ok.items() if k.split('@')[0].endswith('.prefill')}
    keys = sorted(prefill)
    return {
        'prefill_audited': len(prefill),
        'prefill_multi_core': sum(1 for v in prefill.values()
                                  if int(v.get('actual_npu_core_mask') or 1) > 1),
        'prefill_mask7': sum(1 for v in prefill.values()
                             if int(v.get('actual_npu_core_mask') or 0) == 7),
        'decode_mask3': sum(1 for k, v in ok.items()
                            if k.split('@')[0].endswith('.decode')
                            and int(v.get('actual_npu_core_mask') or 0) == 3),
        'prefill_sample': ({'requested': prefill[keys[0]].get('requested_npu_core_mask'),
                            'actual': prefill[keys[0]].get('actual_npu_core_mask'),
                            'evidence_key': keys[0]} if keys else None),
        'handles': len(flat),
        'verified': len(ok),
        'failed_or_unverified': len(bad),
        'degraded': sum(1 for v in bad.values()
                        if v.get('actual_npu_core_mask') is not None
                        and v['actual_npu_core_mask']
                        != v.get('requested_npu_core_mask')),
        'failures': bad,
        'sample': {k: ok[k] for k in sorted(ok)[:2]},
        'strict': bool(strict)}


def _path_counters(runner) -> dict[str, int]:
    """Executed-path counters, so a saved result proves which route ran."""
    return {name: int(getattr(runner, name, 0)) for name in _PATH_COUNTER_ATTRS}


def _cpu_clock() -> tuple[float, float, int]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return (float(usage.ru_utime), float(usage.ru_stime),
            int(usage.ru_maxrss))


def loaded_libraries() -> dict:
    """Prove which shared objects are actually mapped into this process."""
    entries = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        path = parts[-1]
        if not path.startswith("/") or path in entries:
            continue
        if ".so" not in Path(path).name and "/ld-linux" not in path:
            continue
        entries[path] = sha256(Path(path)) if Path(path).is_file() else ""
    return entries


def environment(package: Path, lib) -> dict:
    compat = _read("/proc/device-tree/compatible")
    lib_path = os.environ.get("RKNPU_PLAN_LIB", "") if lib is not None else ""
    package_manifest = json.loads((package / "manifest.json").read_text())
    compiler = package_manifest.get("compiler", {})
    return {
        "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "board_model": _read("/proc/device-tree/model").replace("\x00", ""),
        "chip": "rk3588" if "rk3588" in compat else "unknown",
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "driver_version": _read("/sys/kernel/debug/rknpu/version"),
        "npu_freq_hz": _read("/sys/kernel/debug/rknpu/freq"),
        "npu_load_before": _read("/sys/kernel/debug/rknpu/load"),
        "core_mask_env": os.environ.get("RKNPU_CORE_MASK", "unset"),
        "cpu_affinity": sorted(int(v) for v in os.sched_getaffinity(0)),
        "nofile_soft": _nofile_limit(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY", ""),
        "gomp_spincount": os.environ.get("GOMP_SPINCOUNT", ""),
        "runtime_abi_version": (int(lib.abi_version())
                                if lib is not None else None),
        "plan_lib_basename": os.path.basename(lib_path),
        "plan_lib_sha256": sha256(Path(lib_path)) if lib_path and
                           Path(lib_path).is_file() else "",
        "gemm_backend_lib_path": os.environ.get("SMOLLM_GEMM_BACKEND_LIB", ""),
        "gemm_backend_lib_sha256": sha256(Path(os.environ["SMOLLM_GEMM_BACKEND_LIB"]))
            if os.environ.get("SMOLLM_GEMM_BACKEND_LIB") and
            Path(os.environ["SMOLLM_GEMM_BACKEND_LIB"]).is_file() else "",
        "gemm_ac_layout_env": os.environ.get("SMOLLM_GEMM_AC_LAYOUT", "0"),
        "package_manifest_sha256": sha256(package / "manifest.json"),
        "package_weights_sha256": sha256(package / "weights.npz"),
        "profile_hash": compiler.get("profile_hash"),
        "numeric_mode": compiler.get("numeric_mode"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-share-constants", action="store_true",
                    help="A/B control: repack/upload immutable weights per plan")
    ap.add_argument("--no-persistent-kv", action="store_true",
                    help="A/B control: re-pack/upload the full KV cache per step")
    ap.add_argument("--no-cache-host-weights", action="store_true",
                    help="A/B control: re-read embedding/norm weights from the "
                         "NPZ on every use instead of the immutable cached views")
    ap.add_argument("--profile", action="store_true",
                    help="collect layered timing; keep this off for final "
                         "performance measurements")
    ap.add_argument("--profile-scope", default="full",
                    choices=("full", "split"),
                    help="full: one profile over reset+prefill+decode; split: "
                         "separate prefill and decode profiles")
    ap.add_argument("--schedule-policy", default="",
                    help="external plan-override policy for an opt-in schedule")
    ap.add_argument("--gemm-backend", default="tilelang",
                    choices=("tilelang", "source_mm", "official_matmul"),
                    help="route projection/lm_head GEMMs through this backend")
    ap.add_argument("--attention-backend", default="tilelang",
                    choices=("tilelang", "source_mm", "stable_native"),
                    help="attention path: TileLang RKPlan, generic source "
                         "matmul with streamed B, or the source library's "
                         "stable-softmax native-KV attention")
    ap.add_argument("--prefill-mode", default="capacity",
                    choices=("capacity", "request"),
                    help="capacity: dense prefill always runs the 256-row "
                         "bucket; request: use the smallest declared bucket "
                         "that holds the real prompt length")
    ap.add_argument("--pure-source", action="store_true",
                    help="do not open RKPlan at all: requires source_mm for "
                         "projection and a non-TileLang attention backend")
    args = ap.parse_args(argv)

    package = Path(args.package).resolve()
    request_path = Path(args.request).resolve()
    request = json.loads(request_path.read_text())
    request_sha256 = sha256(request_path)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    from rknpu_backend.models import RunStats
    from rknpu_backend.runtime.ffi import LibRKPlan, configure_rocket_abi
    from rknpu_backend.smollm import SmolLM2Runner

    if args.pure_source:
        if args.gemm_backend != "source_mm" or \
                args.attention_backend == "tilelang":
            raise SystemExit("--pure-source requires --gemm-backend source_mm and "
                             "--attention-backend source_mm|stable_native")
        # No RKPlan handle, no rocket fd, no TileLang runtime: every matrix
        # operator goes through rk_npu_mm in the source adapter library.
        lib = None
        fd = -1
    else:
        lib = LibRKPlan(os.environ.get("RKNPU_PLAN_LIB") or None)
        configure_rocket_abi(lib.cdll)
        fd = int(lib.cdll.rocket_open())
        if fd < 0:
            print(f"rocket_open failed: {fd}", file=sys.stderr)
            return 3
    overrides = None
    policy_identity = None
    if args.schedule_policy:
        policy_path = Path(args.schedule_policy).resolve()
        policy = json.loads(policy_path.read_text())
        if policy.get("kind") != "smollm2-plan-overrides-v1":
            raise SystemExit("unsupported schedule policy kind")
        overrides = policy.get("overrides")
        if not isinstance(overrides, dict):
            raise SystemExit("schedule policy overrides must be an object")
        policy_identity = {
            "path": str(policy_path),
            "sha256": sha256(policy_path),
            "kind": policy["kind"],
            "source": policy.get("source", ""),
            "override_keys": sorted(overrides),
            "overrides": {
                key: {k: value.get(k) for k in (
                    "replacement_kind", "base_plan_hash", "plan_hash",
                    "plan_sha256", "task_count", "cache_key")}
                for key, value in overrides.items()
            },
        }
    overall = {"kind": "smollm2-board-run",
               "fd_owned_by_runner": lib is not None,
               "request_sha256": request_sha256,
               "schedule_policy": policy_identity,
               "environment": environment(package, lib), "requests": []}
    prefill_buckets = None
    if args.prefill_mode == "request":
        used = set()
        for item in request["runs"]:
            if item.get("mode", "generate") == "expect_reject":
                continue
            tokens = len(item.get("token_ids") or [])
            if tokens:
                used.add((tokens + 3) // 4 * 4)
        prefill_buckets = tuple(sorted(used)) or (4,)
    status = 0
    runner = None
    try:
        stats = RunStats()
        layer_indices = request.get("layer_indices")
        load_t0 = time.perf_counter()
        runner = SmolLM2Runner(
            lib, package, fd=fd, stats=stats,
            layer_indices=(tuple(int(v) for v in layer_indices)
                           if layer_indices is not None else None),
            share_constants=not bool(args.no_share_constants),
            persistent_kv=not bool(args.no_persistent_kv),
            profile=bool(args.profile),
            cache_host_weights=not bool(args.no_cache_host_weights),
            plan_overrides=overrides,
            gemm_backend=args.gemm_backend,
            attention_backend=args.attention_backend,
            prefill_buckets=prefill_buckets,
            profile_scope=args.profile_scope)
        load_elapsed = (time.perf_counter() - load_t0) * 1e6
        overall["load_us"] = load_elapsed
        overall["loaded_plan_count"] = len(runner._calls)
        if policy_identity is not None:
            policy_identity["loaded_plan_hashes"] = dict(
                runner.loaded_plan_override_hashes)
            overall["schedule_policy"] = policy_identity
        overall["backend_options"] = {
            "share_constants": bool(runner.share_constants),
            "persistent_kv": bool(runner.persistent_kv),
            "profile": bool(runner.profile),
            "cache_host_weights": bool(runner.cache_host_weights),
            "plan_override_keys": sorted(runner.plan_overrides),
            "gemm_backend": runner.gemm_backend,
            "external_gemm_keys": list(runner.external_gemm_keys),
            "external_gemm_count": len(runner.external_gemm_keys),
            "tilelang_plan_keys": list(runner.tilelang_plan_keys),
            "tilelang_plan_count": len(runner.tilelang_plan_keys),
            "gemm_backend_info": runner.gemm_backend_summary(),
            "attention_backend": runner.attention_backend,
            "prefill_mode": args.prefill_mode,
            "prefill_buckets": list(runner.prefill_buckets),
            "prefill_bucket_last": int(runner.active_bucket),
            "pure_source": bool(args.pure_source),
            "rkplan_handle_opened": lib is not None,
            "execution_inventory": runner.execution_inventory(),
            "loaded_libraries": loaded_libraries(),
            "python_modules": {
                name: getattr(sys.modules[name], "__file__", "")
                for name in ("tilelang", "tvm", "rkllm", "rknpu_backend.smollm",
                             "rknpu_backend.source_gemm",
                             "rknpu_backend.stable_attn")
                if name in sys.modules},
        }
        if args.attention_backend == "stable_native":
            rt = runner._attn_runtime
            overall["backend_options"]["stable_attention_runtime"] = rt.inventory()
            overall["backend_options"]["attention_call_counts"] = {
                "prefill_runs": len(rt.run_us),
                "decode_runs": len(rt.decode_us),
            }
        _req_cpu0 = time.process_time()
        for index, item in enumerate(request["runs"]):
            mode = item.get("mode", "generate")
            run_dir = out / f"run-{index:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            ids = item["token_ids"]
            repeat = int(item.get("repeat", 1))
            _act0 = (float(getattr(runner, 'act_us', 0.0)),
                     int(getattr(runner, 'act_calls', 0)))
            _led0 = dict(getattr(runner, 'attn_ledger', {}) or {})
            _pn0 = (int(getattr(runner, 'prefill_rmsnorm_calls', 0)),
                    int(getattr(runner, 'prefill_add_rmsnorm_calls', 0)))
            _pf0 = int(getattr(runner, 'fuse_prefill_ffn_norm_calls', 0))
            _qr0 = int(getattr(runner, 'prefill_qkv_rope_calls', 0))
            _ao0 = int(getattr(runner, 'attn_out_copy_calls', 0))
            _dr0 = int(getattr(runner, 'decode_rmsnorm_calls', 0))
            _df0 = int(getattr(runner, 'fuse_decode_ffn_norm_calls', 0))
            def _submit_counters():
                try:
                    rt = runner._attn_runtime
                    fn = getattr(rt.lib.cdll, 'smollm_attn_path_counters', None) \
                        if rt is not None else None
                    if fn is None:
                        return (0.0, 0.0, 0.0, 0.0)
                    fn.argtypes = [ctypes.POINTER(ctypes.c_double)] * 4
                    fn.restype = ctypes.c_int
                    vals = [ctypes.c_double() for _ in range(4)]
                    fn(*[ctypes.byref(v) for v in vals])
                    return tuple(v.value for v in vals)
                except Exception:
                    return (0.0, 0.0)
            _sub0 = _submit_counters()
            _br0 = int(getattr(runner, 'bridge_steps', 0))
            results = []
            t0 = time.perf_counter()
            for rep in range(repeat):
                _path0 = _path_counters(runner)
                if mode == "generate":
                    cpu_user0, cpu_sys0, _rss0 = _cpu_clock()
                    res = runner.generate(
                        ids, max_new_tokens=int(item["max_new_tokens"]),
                        return_all_logits=bool(item.get("return_all_logits",
                                                         False)),
                        stop_on_eos=bool(item.get("stop_on_eos", True)),
                        suppress_eos_logits=bool(item.get(
                            "suppress_eos_logits", False)),
                        record_token_events=bool(item.get(
                            "record_token_events", False)))
                    payload = {
                        "prompt_ids": res.prompt_ids,
                        "generated_ids": res.generated_ids,
                        "all_ids": res.all_ids,
                        "stopped_by_eos": res.stopped_by_eos,
                        "stop_reason": res.stop_reason,
                        "output_tokens": res.output_tokens,
                        "decode_forwards": res.decode_forwards,
                        "prefill_us": res.prefill_us,
                        "decode_us": res.decode_us,
                        "reset_us": res.reset_us,
                        "sampling_us": res.sampling_us,
                        "first_sample_us": res.first_sample_us,
                        "ttft_us": res.ttft_us,
                        "generate_wall_us": res.generate_wall_us,
                        "stages": res.stages,
                        "steps": res.steps,
                        "events": res.events,
                        "eos_policy": res.eos_policy,
                    }
                    cpu_user1, cpu_sys1, rss_kb = _cpu_clock()
                    payload.update({
                        "cpu_user_us": (cpu_user1 - cpu_user0) * 1e6,
                        "cpu_sys_us": (cpu_sys1 - cpu_sys0) * 1e6,
                        "cpu_time_us": ((cpu_user1 - cpu_user0) +
                                        (cpu_sys1 - cpu_sys0)) * 1e6,
                        "ru_maxrss_kb": rss_kb,
                    })
                    if runner.mm_stage is not None:
                        payload['mm_stage'] = dict(runner.mm_stage)
                        runner.mm_stage.clear()
                        if runner.mm_profile is not None:
                            runner.mm_profile.reset()
                    if runner.group_trace is not None:
                        payload["group_trace"] = dict(runner.group_trace)
                        runner.group_trace.clear()
                    _sub1 = _submit_counters()
                    payload["submit_counters_run"] = {
                        "gemm_ioctl_submits": _sub1[0] - _sub0[0],
                        "gemm_tasks": _sub1[1] - _sub0[1],
                        "attn_ioctl_submits": _sub1[2] - _sub0[2],
                        "attn_tasks": _sub1[3] - _sub0[3]}
                    if getattr(runner, 'attn_timing', False) and _led0:
                        payload["attention_ledger_run"] = {
                            k: float(v) - float(_led0.get(k, 0.0))
                            for k, v in runner.attn_ledger.items()}
                    payload["prefill_norm_calls"] = {
                        "pure_rmsnorm": int(runner.prefill_rmsnorm_calls) - _pn0[0],
                        "add_rmsnorm": int(runner.prefill_add_rmsnorm_calls) - _pn0[1]}
                    payload["prefill_fuse_ffn_norm_calls"] = (
                        int(runner.fuse_prefill_ffn_norm_calls) - _pf0)
                    payload["prefill_qkv_rope_calls"] = (
                        int(runner.prefill_qkv_rope_calls) - _qr0)
                    payload["prefill_attn_out_copy_calls"] = (
                        int(runner.attn_out_copy_calls) - _ao0)
                    payload["bridge_steps"] = (int(runner.bridge_steps) - _br0)
                    payload["bridge_mode"] = bool(runner.bridge_mode)
                    if getattr(runner, 'act_timer', False):
                        payload["action_timing"] = {
                            "total_us": float(runner.act_us) - _act0[0],
                            "calls": int(runner.act_calls) - _act0[1],
                            "arm": ("bridge" if runner.bridge_mode else "legacy"),
                            "per_generation_delta": True}
                    if runner.min_trace is not None:
                        payload["min_trace"] = list(runner.min_trace)
                        runner.min_trace.clear()
                    if runner.call_trace is not None:
                        payload["call_trace"] = list(runner.call_trace)
                        runner.call_trace.clear()
                    if args.profile:
                        payload["profile"] = res.profile
                        if res.profile_prefill is not None:
                            payload["profile_prefill"] = res.profile_prefill
                elif mode == "teacher_forcing":
                    res = runner.teacher_forcing_logits(ids)
                    np.save(run_dir / f"logits-{rep:02d}.npy", res["logits"])
                    payload = {"valid_len": res["valid_len"],
                               "elapsed_us": res["elapsed_us"],
                               "logits_shape": list(res["logits"].shape),
                               "logits_sha256": hashlib.sha256(
                                   res["logits"].tobytes()).hexdigest()}
                    # stage decomposition for the prefill path: same window
                    # isolation as the generate branch (copy + clear)
                    if runner.group_trace is not None:
                        payload["group_trace"] = dict(runner.group_trace)
                        runner.group_trace.clear()
                    if getattr(runner, 'dispatch_audit', None):
                        payload['dispatch_audit'] = summarize_dispatch_audit(
                            runner.dispatch_audit,
                            bool(getattr(runner, 'dispatch_strict', True)))
                elif mode == "prefill":
                    runner.reset()
                    res = runner.prefill(
                        ids, return_all_logits=bool(
                            item.get("return_all_logits", True)))
                    np.save(run_dir / f"logits-{rep:02d}.npy", res["logits"])
                    if res["all_logits"] is not None:
                        np.save(run_dir / f"all-logits-{rep:02d}.npy",
                                res["all_logits"])
                    payload = {"valid_len": res["valid_len"],
                               "elapsed_us": res["elapsed_us"],
                               "logits_shape": list(res["logits"].shape)}
                elif mode == "capture":
                    res = runner.capture_prefill(
                        ids, layers=tuple(item.get("capture_layers",
                                                    [0, 15, 29])),
                        return_all_logits=bool(
                            item.get("return_all_logits", True)))
                    np.savez(run_dir / f"captured-{rep:02d}.npz",
                             **res["captured"])
                    np.save(run_dir / f"logits-{rep:02d}.npy", res["logits"])
                    if res["all_logits"] is not None:
                        np.save(run_dir / f"all-logits-{rep:02d}.npy",
                                res["all_logits"])
                    payload = {"valid_len": res["valid_len"],
                               "elapsed_us": res["elapsed_us"],
                               "captured": sorted(res["captured"]),
                               "logits_shape": list(res["logits"].shape)}
                elif mode == "score":
                    res = runner.teacher_forcing_logits(ids)
                    logits = res["logits"]
                    ids_arr = np.asarray(ids, dtype=np.int64)
                    # Logits at position i score token i+1.  The final row has
                    # no target and is intentionally excluded.
                    pred = logits[:-1].astype(np.float32)
                    labels = ids_arr[1:]
                    if pred.shape[0] != labels.size:
                        raise RuntimeError("score logits/label length mismatch")
                    mx = np.max(pred, axis=1, keepdims=True)
                    with np.errstate(over="ignore"):
                        lse = mx[:, 0] + np.log(
                            np.sum(np.exp(pred - mx), axis=1))
                    logp = pred[np.arange(labels.size), labels] - lse
                    nll = -logp.astype(np.float64)
                    top1 = np.argmax(pred, axis=1).astype(np.int64)
                    np.save(run_dir / f"nll-{rep:02d}.npy", nll)
                    payload = {
                        "valid_len": res["valid_len"],
                        "token_ids": [int(v) for v in ids],
                        "token_seq_sha256": hashlib.sha256(
                            ids_arr.astype("<i8").tobytes()).hexdigest(),
                        "scored_label_ids": [int(v) for v in labels],
                        "scored_label_sha256": hashlib.sha256(
                            labels.astype("<i8").tobytes()).hexdigest(),
                        "scored_tokens": int(labels.size),
                        "sum_nll": float(nll.sum()),
                        "mean_nll": float(nll.mean()),
                        "ppl": float(np.exp(nll.mean())),
                        "top1_accuracy": float(np.mean(top1 == labels)),
                        "nll_sha256": hashlib.sha256(nll.tobytes()).hexdigest(),
                        "logits_shape": list(logits.shape),
                        "logits_sha256": hashlib.sha256(
                            logits.tobytes()).hexdigest(),
                    }
                elif mode == "expect_reject":
                    from rknpu_backend.errors import BackendError, code_name
                    expected = str(item.get("expected_code", "RK_E_SHAPE"))
                    try:
                        runner.reset()
                        runner.generate(
                            ids,
                            max_new_tokens=int(item.get("max_new_tokens", 1)),
                            stop_on_eos=bool(item.get("stop_on_eos", False)))
                    except BackendError as exc:
                        actual = code_name(exc.code)
                        if actual != expected:
                            raise
                        payload = {"rejected": True, "expected_code": expected,
                                   "actual_code": actual,
                                   "message": str(exc)}
                    else:
                        payload = {"rejected": False,
                                   "expected_code": expected,
                                   "actual_code": None,
                                   "message": "request was accepted"}
                elif mode == "prefill_only":
                    # Minimal gate check: one prefill, no decode, counter delta.
                    runner.reset()
                    before = int(getattr(runner, 'fuse_decode_ffn_norm_calls', 0))
                    runner.prefill(ids, return_all_logits=False)
                    after = int(getattr(runner, 'fuse_decode_ffn_norm_calls', 0))
                    payload = {"tokens": int(len(ids)),
                               "fuse_calls_before": before,
                               "fuse_calls_after": after,
                               "fuse_calls_delta": after - before,
                               "fuse_switch": bool(getattr(
                                   runner, 'fuse_decode_ffn_norm', False))}
                elif mode == "ab_switch":
                    # In-process balanced A/B of the prefill-Norm switch: every
                    # arm does reset -> identical prefill -> identical forced
                    # decode, so the prefill execution difference is preserved
                    # and process-to-process noise is removed.
                    continuation = [int(v) for v in item.get(
                        "continuation_ids", [])]
                    pairs = int(item.get("pairs", 4))
                    arms = []
                    # Generic arm switch: name -> (attribute, value).  Defaults to
                    # the prefill-Norm switch when the request does not specify.
                    spec = item.get("switch") or [
                        ["off", "prefill_norm_native", False],
                        ["on", "prefill_norm_native", True]]
                    def _apply(name):
                        for nm, attr, val in spec:
                            if nm == name:
                                setattr(runner, attr,
                                        bool(val) if isinstance(val, bool) else val)
                    # Warm both arms identically before any measured pair so the
                    # first-pair startup cost cannot leak into the comparison.
                    _warm_names = []
                    for _wname, _wa, _wv in spec:
                        if _wname not in _warm_names:
                            _warm_names.append(_wname)
                    for _wname in _warm_names:
                        _apply(_wname)
                        runner.reset()
                        runner.prefill(ids, return_all_logits=False)
                        for token in continuation:
                            runner.decode_one(token)
                    for _warm in ():
                        runner.prefill_norm_native = _warm
                        runner.reset()
                        runner.prefill(ids, return_all_logits=False)
                        for token in continuation:
                            runner.decode_one(token)
                    for pair in range(1, pairs + 1):
                        names = [nm for nm, _a, _v in spec]
                        order = names if pair % 2 else list(reversed(names))
                        for name in order:
                            _apply(name)
                            runner.reset()
                            t0 = time.perf_counter()
                            runner.prefill(ids, return_all_logits=False)
                            ttft_us = (time.perf_counter() - t0) * 1e6
                            t1 = time.perf_counter()
                            logits_rows = []
                            for token in continuation:
                                step = runner.decode_one(token)
                                logits_rows.append(np.asarray(step["logits"]))
                            decode_us = (time.perf_counter() - t1) * 1e6
                            arms.append({
                                "pair": pair, "arm": name,
                                "swiglu_native_calls": int(getattr(
                                    runner, 'swiglu_native_calls', 0)),
                                "swiglu_numpy_calls": int(getattr(
                                    runner, 'swiglu_numpy_calls', 0)),
                                "decode_rmsnorm_calls": int(getattr(
                                    runner, 'decode_rmsnorm_calls', 0)),
                                "swiglu_lut_native_calls": int(getattr(
                                    runner, 'swiglu_lut_native_calls', 0)),
                                "fuse_ffn_norm_calls": int(getattr(
                                    runner, 'fuse_decode_ffn_norm_calls', 0)),
                                "prefill_fuse_ffn_norm_calls": int(getattr(
                                    runner, 'fuse_prefill_ffn_norm_calls', 0)),
                                "prefill_qkv_rope_calls": int(getattr(
                                    runner, 'prefill_qkv_rope_calls', 0)),
                                "prefill_attn_out_copy_calls": int(getattr(
                                    runner, 'attn_out_copy_calls', 0)),
                                "prefill_norm_calls": dict(
                                    pure_rmsnorm=int(getattr(
                                        runner, 'prefill_rmsnorm_calls', 0)),
                                    add_rmsnorm=int(getattr(
                                        runner, 'prefill_add_rmsnorm_calls', 0))),
                                "ttft_us": ttft_us, "decode_us": decode_us,
                                "wall_us": ttft_us + decode_us,
                                "logits_sha256": hashlib.sha256(
                                    np.stack(logits_rows).tobytes()).hexdigest(),
                                "valid_len": int(runner.valid_len)})
                    payload = {"arms": arms, "pairs": pairs,
                               "continuation_len": len(continuation)}
                elif mode == "incremental":
                    continuation = [int(v) for v in item.get(
                        "continuation_ids", [])]
                    reset_before = runner._stats_snapshot()
                    reset_t0 = time.perf_counter()
                    runner.reset()
                    reset_us = (time.perf_counter() - reset_t0) * 1e6
                    reset_stats = runner._stats_delta(
                        reset_before, runner._stats_snapshot())
                    prefill_before = runner._stats_snapshot()
                    first = runner.prefill(ids, return_all_logits=False)
                    prefill_stats = runner._stats_delta(
                        prefill_before, runner._stats_snapshot())
                    logits_rows = [first["logits"]]
                    step_logs = [{"kind": "prefill_after_prompt",
                                  "valid_len": runner.valid_len,
                                  "elapsed_us": first["elapsed_us"],
                                  "stats_delta": prefill_stats}]
                    decode_rows = []
                    for pos, token in enumerate(continuation):
                        before = runner._stats_snapshot()
                        decode_t0 = time.perf_counter()
                        step = runner.decode_one(token)
                        step_us = (time.perf_counter() - decode_t0) * 1e6
                        delta = runner._stats_delta(
                            before, runner._stats_snapshot())
                        decode_rows.append(delta)
                        logits_rows.append(step["logits"])
                        step_logs.append({"kind": "decode_after_token",
                                          "token_id": token,
                                          "valid_len": step["valid_len"],
                                          "elapsed_us": step_us,
                                          "stats_delta": delta})
                    # Shape [prompt+continuation, vocab]; each row is the
                    # prediction that selects the next supplied token.
                    np.save(run_dir / f"incremental-logits-{rep:02d}.npy",
                            np.concatenate(logits_rows, axis=0))
                    payload = {"prompt_len": len(ids),
                               "prompt_ids": [int(v) for v in ids],
                               "continuation_ids": continuation,
                               "valid_len": runner.valid_len,
                               "reset_us": reset_us,
                               "reset_stats_delta": reset_stats,
                               "prefill_stats_delta": prefill_stats,
                               "decode_stats_delta": runner._stats_sum(
                                   decode_rows),
                               "decode_forwards": len(decode_rows),
                               "steps": step_logs,
                               "logits_shape": [len(logits_rows),
                                                runner.config.vocab_size]}
                else:
                    raise SystemExit(f"unknown request mode {mode!r}")
                _applied = getattr(runner, 'decode_recipe_applied', {}) or {}
                if _applied:
                    _by_role = {}
                    for _k, _v in _applied.items():
                        _by_role.setdefault(_v['role'], {
                            'handles': 0, 'requested_npu_core_mask': _v[
                                'requested_npu_core_mask'],
                            'actual_npu_core_mask': _v['actual_npu_core_mask'],
                            'n_tile': _v['n_tile'],
                            'split_count': _v['split_count'],
                            'part_k': _v['part_k'],
                            'M': _v['M'], 'N': _v['N'], 'K': _v['K']})
                        _by_role[_v['role']]['handles'] += 1
                    payload['decode_recipe_applied'] = _by_role
                _aei = getattr(runner, 'attn_exec_info', None)
                if _aei:
                    payload['attn_exec_info'] = dict(_aei)
                _audit = getattr(runner, 'dispatch_audit', None) or {}
                if _audit:
                    payload['dispatch_audit'] = summarize_dispatch_audit(
                        _audit, bool(getattr(runner, 'dispatch_strict', True)))
                _pfd = getattr(runner, 'prefill_down_applied', {}) or {}
                if _pfd:
                    payload['prefill_down_applied'] = {
                        'handles': len(_pfd),
                        'sample': next(iter(_pfd.values()))}
                _path1 = _path_counters(runner)
                # Uniform across modes: proves which path each run executed.
                payload["path_counters"] = {
                    name: _path1[name] - _path0[name] for name in _path1}
                results.append(payload)
            elapsed = (time.perf_counter() - t0) * 1e6
            row = {"index": index, "mode": mode, "repeat": repeat,
                   "token_ids": [int(v) for v in ids],
                   "token_count": len(ids), "wall_us": elapsed,
                   "runs": results,
                   "valid_len_after": runner.valid_len}
            (run_dir / "result.json").write_text(
                json.dumps(row, indent=1, sort_keys=True) + "\n")
            overall["requests"].append(row)
            print(json.dumps({k: row[k] for k in
                              ("index", "mode", "repeat", "token_count",
                               "wall_us", "valid_len_after")},
                             sort_keys=True), flush=True)
        if runner is not None:
            from rknpu_backend.hybrid import rope_table_cache_info
            overall["backend_options"]["rope_table_cache_final"] = \
                rope_table_cache_info()
            if runner._lm_head_batch is not None:
                runner._lm_head_batch._refresh()
                b = runner._lm_head_batch
                overall["backend_options"]["lm_head_batch_final"] = {
                    "completed_calls": int(b.completed_calls),
                    "failed_calls": int(b.failed_calls),
                    "tasks_per_submit": int(b.tasks_per_submit),
                    "counter_note": "API-level counters; the library exposes no "
                                    "per-call hardware submit counter",
                    "last_inner_us": float(b.last_inner_us),
                    "batched_logits_calls": int(runner.batch_logits_calls),
                    "verify_steps": int(runner.batch_verify_steps),
                    "verify_max_abs": float(runner.batch_verify_max_abs),
                    "verify_mismatches": int(runner.batch_verify_mismatches),
                }
            overall["backend_options"]["swiglu_calls_final"] = {
                "native": int(runner.swiglu_native_calls),
                "numpy": int(runner.swiglu_numpy_calls),
            }
        if runner is not None and runner._attn_runtime is not None:
            rt = runner._attn_runtime
            overall["backend_options"]["attention_call_counts"] = {
                "prefill_runs": len(rt.run_us),
                "decode_runs": len(rt.decode_us),
            }
            overall["backend_options"]["attention_lib_us"] = {
                "prefill_total_us": float(sum(rt.run_us)),
                "decode_total_us": float(sum(rt.decode_us)),
            }
        overall["request_cpu_s"] = time.process_time() - _req_cpu0
        if runner is not None and getattr(runner, "attn_timing", False):
            overall["attention_ledger"] = {k: float(v) for k, v in
                                           runner.attn_ledger.items()}
        if runner is not None and getattr(runner, "act_timer", False):
            overall["action_timing_cumulative"] = {
                "total_us": float(runner.act_us),
                "calls": int(runner.act_calls),
                "arm": ("bridge" if runner.bridge_mode else "legacy")}
        if runner is not None and getattr(runner, "bridge_mode", False):
            overall["bridge_check_final"] = {
                "steps": int(runner.bridge_steps),
                "expected": int(runner.bridge_expected),
                "completed": int(runner.bridge_cmp),
                "mismatch": int(runner.bridge_mismatch),
                "errors": list(runner.bridge_errors),
                "mirror": runner._bridge_rt is not None,
            }
        if runner is not None and (getattr(runner, "o_check_modes", None)
                                   or getattr(runner, "check_role", "")):
            expected_layers = int(runner.config.num_hidden_layers)
            overall["o_ntile_check_final"] = {
                "modes": list(runner.o_check_modes),
                "steps": int(runner.o_check_steps),
                "expected_comparisons": int(runner.o_check_expected),
                "completed_comparisons": int(runner.o_check_done),
                "mismatch": int(runner.o_check_mismatch),
                "max_abs_diff": float(runner.o_check_maxdiff),
                "errors": list(runner.o_check_errors),
                "planned_per_step": expected_layers * len(runner.o_check_modes),
                "complete": (int(runner.o_check_done) == int(runner.o_check_expected)
                             and int(runner.o_check_mismatch) == 0
                             and not runner.o_check_errors),
            }
        overall["stats"] = stats.to_dict()
        overall["process"] = process_info()
        (out / "stats.json").write_text(
            json.dumps(overall["stats"], indent=1, sort_keys=True) + "\n")
    except BaseException as exc:
        status = 1
        overall["error"] = {"type": type(exc).__name__, "text": str(exc)}
        (out / "error.json").write_text(
            json.dumps(overall["error"], indent=1, sort_keys=True) + "\n")
        raise
    finally:
        if runner is not None:
            try:
                runner.close()
            except BaseException as exc:
                overall["close_error"] = repr(exc)
                status = 1
        # Only close the fd after workspace destruction has quiesced.  A
        # poisoned workspace raises during close and keeps the fd/context.
        if lib is not None:
            try:
                lib.cdll.rocket_close(fd)
            except Exception as exc:
                overall["fd_close_error"] = repr(exc)
        (out / "run.json").write_text(
            json.dumps(overall, indent=1, sort_keys=True) + "\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
