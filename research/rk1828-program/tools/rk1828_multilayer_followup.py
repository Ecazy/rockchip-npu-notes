#!/usr/bin/env python3
"""Follow-up device validation:
  1) real Layer0-device -> CPU Layer0 residual/PLE/GDN glue -> Layer1-device data dependency;
  2) three-layer footprint capacity on top of the real two-layer resident weights (placeholders,
     no Layer2 weights downloaded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_cross_corpus as CC  # noqa: E402
import rk1828_layer1_prepare as L1  # noqa: E402
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_full as MF  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_moe_router as RT  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402
import rk1828_real_corpus_prepare as RP  # noqa: E402
import rk1828_two_layer_ext_bank as TLE  # noqa: E402

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
ROOT0 = WORKSPACE / "results/2026-12-20-moe-cross-corpus-layer0"
ROOT1 = WORKSPACE / "results/2026-12-20-moe-layer1-validation"
STAGE0_MANIFEST = WORKSPACE / "results/2026-12-19-moe-stage-e/prepare_manifest.json"
HEAP_END = TLE.HEAP_END
WEIGHT_BLOCK = TLE.WEIGHT_BLOCK
M = 8
HIDDEN = 2048


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str, device: str = DEVICE) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=device, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _decode_ping(ping: dict) -> dict:
    return TLE._decode_ping(ping)


class OfflineChainContext:
    def __init__(self, out: Path):
        import torch
        self.torch = torch
        self.out = out
        self.root = ROOT1
        self.root0 = ROOT0
        self.config = json.loads((ROOT1 / "source/config.json").read_text())["text_config"]
        self.spec = json.loads((ROOT1 / "source/ple/ple_spec.json").read_text())
        self.fw0, self.sw0, self.router0, self.wm0 = L1.load_layer0_fw_and_moe()
        self.fw1 = L1.load_layer1_fw_weights(ROOT1)
        self.sw1 = SL.load_shared_weights(ROOT1)
        self.W1, _ = MB._load_router_weight(ROOT1)
        self.budget = json.loads((ROOT1 / "budget/frozen_budget.json").read_text())
        meta = json.loads((ROOT1 / "source/hidden/encyclopedia_dev/meta.json").read_text())
        info = meta["intermediates"]["layer0_output_streams"]
        hp = ROOT1 / info["path"]
        raw_bits = hp.read_bytes()
        if _sha(raw_bits) != info["sha256"]:
            raise RuntimeError("layer0_output_streams hash mismatch")
        arr = np.frombuffer(raw_bits, dtype="<u2").reshape(info["shape"]).copy()
        self.hidden0_archive = torch.from_numpy(arr).view(torch.bfloat16)
        self.token_ids = L1._doc_token_ids(ROOT1, "encyclopedia_dev")
        self.ng_full = np.load(ROOT1 / "source/ple/ngram_ids/encyclopedia_dev.npy")
        self._ctx_cache = {}

    def window_prefix(self, start: int, T: int) -> dict:
        key = (start, T)
        if key in self._ctx_cache:
            return self._ctx_cache[key]
        torch = self.torch
        end = start + T
        emb = L1._read_embed_sequence(self.token_ids[:end], self.wm0)
        with torch.no_grad():
            hc = int(self.config["hc_count"])
            hidden0 = emb.repeat(1, 1, hc)
            mixed_attn0, hyper0, attn_inject0 = RP.gated_residual(
                hidden0, self.fw0["attn_hyper_connection"], self.config)
            attn0 = RP.gated_delta_net(mixed_attn0, self.fw0["linear_attn"], self.config)
            hidden_after_attn0 = hyper0 + (attn0.unsqueeze(-2) * attn_inject0.unsqueeze(-1)).flatten(-2)
            mixed_mlp0, hyper0b, mlp_inject0 = RP.gated_residual(
                hidden_after_attn0, self.fw0["mlp_hyper_connection"], self.config)
        X0_frozen = np.load(ROOT0 / f"routes/encyclopedia_dev_T{T}/X.npy")
        X0_from_bf16 = mixed_mlp0[0, start:end].to(torch.float16).numpy()
        if not np.array_equal(X0_frozen, X0_from_bf16):
            raise RuntimeError(f"T{T} reconstructed layer0 MoE input differs from frozen route X")
        ng = self.ng_full[:end]
        row_map = L1._load_ple_rows(ROOT1, ng)
        ctx = {"end": end, "start": start, "T": T, "hyper0b": hyper0b,
               "mlp_inject0": mlp_inject0, "mixed_mlp0": mixed_mlp0,
               "ng": ng, "row_map": row_map,
               "X0_frozen": X0_frozen}
        self._ctx_cache[key] = ctx
        return ctx

    def derive_layer1_input(self, ctx: dict, Y0: np.ndarray | None) -> np.ndarray:
        torch = self.torch
        start, end, T = ctx["start"], ctx["end"], ctx["T"]
        if Y0 is None:
            moe_bf = torch.zeros((1, T, HIDDEN), dtype=torch.bfloat16)
        else:
            if Y0.shape != (T, HIDDEN) or not np.isfinite(Y0).all():
                raise RuntimeError(f"bad device layer0 output {Y0.shape}")
            moe_bf = torch.from_numpy(np.asarray(Y0, dtype=np.float32)).to(torch.bfloat16).unsqueeze(0)
        with torch.no_grad():
            hidden_win = ctx["hyper0b"][:, start:end] + (
                moe_bf.unsqueeze(-2) * ctx["mlp_inject0"][:, start:end].unsqueeze(-1)).flatten(-2)
            hidden_prefix = self.hidden0_archive[:, :end].clone()
            hidden_prefix[:, start:end] = hidden_win
            mixed1, _vis = L1.compute_layer1_mlp_input_bf16(
                hidden_prefix, ctx["ng"], self.fw1, self.config, ctx["row_map"], self.spec)
        X1 = np.ascontiguousarray(mixed1[0, start:end].to(torch.float16).numpy())
        if not np.isfinite(X1).all():
            raise RuntimeError("derived layer1 input non-finite")
        return X1

    def build_derived_routes(self, out: Path, inputs: dict[str, np.ndarray]) -> tuple[dict, dict]:
        import torch
        tmp_root = out / "derived_ref_root"
        if tmp_root.exists():
            # keep previous as unique? out fresh; fail closed if collision
            raise RuntimeError(f"derived ref root already exists: {tmp_root}")
        (tmp_root / "routes").mkdir(parents=True)
        os.symlink((ROOT1 / "experts").resolve(), tmp_root / "experts")
        route_refs = {}
        meta = {}
        for tag, X in inputs.items():
            X = np.ascontiguousarray(X, dtype=np.float16)
            ok, cmp, ind = CC._router_screen(X, self.W1, self.budget["router"])
            if not ok:
                raise RuntimeError(f"derived route {tag} router screen failed")
            tfp = RT.torch_router_reference(X, self.W1, bf16=False)
            if not np.array_equal(ind["ids"], tfp["ids"]):
                raise RuntimeError(f"derived route {tag} torch/router ids mismatch")
            rdir = tmp_root / "routes" / tag
            rdir.mkdir(parents=True)
            np.save(rdir / "X.npy", X)
            np.save(rdir / "ids.npy", np.ascontiguousarray(ind["ids"], dtype=np.int32))
            np.save(rdir / "alpha.npy", np.ascontiguousarray(ind["alpha"], dtype=np.float32))
            np.save(rdir / "torch_logits.npy", np.ascontiguousarray(tfp["logits"], dtype=np.float32))
            np.save(rdir / "torch_probs.npy", np.ascontiguousarray(tfp["probs"], dtype=np.float32))
            np.save(rdir / "torch_ids.npy", np.ascontiguousarray(tfp["ids"], dtype=np.int32))
            np.save(rdir / "torch_alpha.npy", np.ascontiguousarray(tfp["alpha"], dtype=np.float32))
            route_refs[tag] = {"X": X, "ids": ind["ids"], "alpha": ind["alpha"]}
            meta[tag] = {
                "T": int(X.shape[0]), "X_sha256": _sha(X.tobytes(order="C")),
                "ids_sha256": _sha(np.ascontiguousarray(ind["ids"], dtype="<i4").tobytes()),
                "alpha_sha256": _sha(np.ascontiguousarray(ind["alpha"], dtype="<f4").tobytes()),
                "router_ok": True, "ids_exact_torch": True,
                "router_logits_max_ratio": cmp["fp32_upstream_reference"]["logits"]["max_ratio"],
                "router_probs_max_ratio": cmp["fp32_upstream_reference"]["probs"]["max_ratio"],
                "router_alpha_max_ratio": cmp["fp32_upstream_reference"]["top8_weights"]["max_ratio"],
                "used_experts": int(np.count_nonzero(np.bincount(ind["ids"].reshape(-1), minlength=256))),
            }
        t0 = time.monotonic()
        MF._build_all_references(tmp_root, route_refs, layer=1)
        build_ms = (time.monotonic() - t0) * 1000.0
        routes = {}
        for tag, ref in route_refs.items():
            rdir = tmp_root / "routes" / tag
            stats = CC._shared_references_for_route(tmp_root, tag, self.sw1, self.W1, self.budget)
            tfp = RT.torch_router_reference(ref["X"], self.W1, bf16=False)
            route_data = {
                "X": ref["X"],
                "torch_logits": tfp["logits"], "torch_probs": tfp["probs"],
                "torch_ids": tfp["ids"], "torch_alpha": tfp["alpha"],
                "ref_slot": np.load(rdir / "reference/slot_F.npy"),
                "ref_routed_Y": np.load(rdir / "reference/fused_fp32.npy"),
                "ref_shared_F": np.load(rdir / "reference/shared_F_fp32.npy"),
                "ref_gate_logit": np.load(rdir / "reference/gate_logit_fp32.npy"),
                "ref_gate_sig": np.load(rdir / "reference/gate_sigmoid_fp32.npy"),
                "ref_gated": np.load(rdir / "reference/gated_shared_fp32.npy"),
                "ref_Y": np.load(rdir / "reference/Y_full_fp32.npy"),
            }
            routes[tag] = route_data
            meta[tag]["shared_reference_ms"] = stats["reference_ms"]
            meta[tag]["ref_Y_sha256"] = _sha(np.ascontiguousarray(route_data["ref_Y"], dtype="<f4").tobytes())
        meta["_build_ms"] = round(build_ms, 3)
        return routes, meta


def _exec_request(raw, items, sw, W, route_data, budget, ctx, out, token_source, monitor, timeout_ms=4000):
    monitor.start()
    t0 = time.monotonic()
    rec = SL.execute_sublayer_request(
        raw, items, sw, W, route_data, "mixed_cpu_shared", budget, ctx, out,
        timeout_ms=timeout_ms, completion_mode="token", token_source=token_source,
        save_arrays_dir=None, m4_bucket=True, chain_mode=False)
    wall_ms = (time.monotonic() - t0) * 1000.0
    dma = monitor.stop()
    if dma["write_overlap_weight_bytes"] != 0 or dma["read_overlap_weight_bytes"] != 0:
        raise RuntimeError(f"weight DMA overlap during {ctx['request_id']}: {dma}")
    if not rec.get("verification", {}).get("ok"):
        raise RuntimeError(f"request verification failed {ctx['request_id']}")
    clean = SL._strip_records(rec)
    clean["wall_ms"] = round(wall_ms, 4)
    clean["verification_ok"] = bool(rec.get("verification", {}).get("ok"))
    clean["weight_dma_monitor"] = dma
    return rec, clean


def phase_dependency(raw, out: Path, core_items0: dict, core_items1: dict,
                     sw0: dict, sw1: dict, W0: np.ndarray, W1: np.ndarray,
                     budget: dict, token_source, monitor) -> dict:
    dep_out = out / "dependency"
    dep_out.mkdir(parents=True, exist_ok=True)
    chain = OfflineChainContext(dep_out)
    windows = [(8, 8), (32, 32)]
    result = {"ok": False, "windows": {}, "negative_control_zero_T8": None}
    l0_results = {}
    derived_inputs = {}
    for T, start in windows:
        rid = f"encyclopedia_dev_T{T}"
        route0 = SL._load_sublayer_route(ROOT0, rid)
        ctx0 = {"session_id": "interlayer_dep", "request_id": f"dep_L0_{rid}",
                "route": rid, "layer": 0, "group": "dependency", "arm_id": "B", "arm": "m4_bucket"}
        rec0, clean0 = _exec_request(raw, core_items0, sw0, W0, route0, budget, ctx0,
                                     dep_out, token_source, monitor)
        Y0 = np.ascontiguousarray(rec0["Y_actual"], dtype=np.float32)
        np.save(dep_out / f"Y0_T{T}_device.npy", Y0)
        l0 = chain.window_prefix(start, T)
        X1_dev = chain.derive_layer1_input(l0, Y0)
        np.save(dep_out / f"X1_T{T}_from_device_L0.npy", X1_dev)
        frozen_X1 = np.load(ROOT1 / f"routes/{rid}/X.npy")
        diff = np.abs(X1_dev.astype(np.float32) - frozen_X1.astype(np.float32))
        derived_inputs[f"T{T}_dev"] = X1_dev
        if T == 8:
            X1_zero = chain.derive_layer1_input(l0, None)
            np.save(dep_out / "X1_T8_zero_L0_moe.npy", X1_zero)
            derived_inputs["T8_zero"] = X1_zero
        l0_results[str(T)] = {
            "layer0_request": {"ok": clean0.get("ok"), "total_ms": clean0.get("total_ms"),
                               "Y_sha256": clean0.get("Y_sha256"),
                               "verification": clean0.get("verification"),
                               "weight_dma_monitor": clean0.get("weight_dma_monitor")},
            "X1_from_device_L0_vs_frozen_X1": {
                "bitwise_equal": bool(np.array_equal(X1_dev, frozen_X1)),
                "max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                "changed_elements": int(np.count_nonzero(diff)),
                "elements": int(diff.size),
            },
        }
    # Build independent CPU references for the derived Layer1 inputs.
    routes_dev, meta = chain.build_derived_routes(dep_out, derived_inputs)
    result["derived_route_meta"] = meta
    # Run Layer1 device for each derived route.
    l1_results = {}
    for tag in derived_inputs:
        T = 8 if tag.startswith("T8") else 32
        rid = f"encyclopedia_dev_T{T}"
        X = routes_dev[tag]["X"]
        ctx1 = {"session_id": "interlayer_dep", "request_id": f"dep_L1_{tag}",
                "route": rid, "layer": 1, "group": "dependency", "arm_id": "B",
                "arm": "m4_bucket", "variant": "mixed_cpu_shared"}
        rec1, clean1 = _exec_request(raw, core_items1, sw1, W1, routes_dev[tag], budget,
                                     ctx1, dep_out, token_source, monitor)
        Y1 = np.ascontiguousarray(rec1["Y_actual"], dtype=np.float32)
        np.save(dep_out / f"Y1_{tag}_device.npy", Y1)
        l1_results[tag] = {
            "ok": bool(clean1.get("ok") and clean1.get("verification_ok")),
            "total_ms": clean1.get("total_ms"),
            "Y_sha256": clean1.get("Y_sha256"),
            "verification": clean1.get("verification"),
            "weight_dma_monitor": clean1.get("weight_dma_monitor"),
        }
    # Compare T8 dev vs zero control and vs frozen-route redundant reference.
    y_dev = np.load(dep_out / "Y1_T8_dev_device.npy")
    y_zero = np.load(dep_out / "Y1_T8_zero_device.npy")
    diff_zero = np.abs(y_zero - y_dev)
    # validate zero control changed output strongly and matched own CPU reference via device verification
    result["negative_control_zero_T8"] = {
        "layer1_zero_ok": l1_results["T8_zero"]["ok"],
        "max_abs_zero_minus_device_chain": float(diff_zero.max()),
        "mean_abs_zero_minus_device_chain": float(diff_zero.mean()),
        "changed_elements": int(np.count_nonzero(diff_zero)),
        "elements": int(diff_zero.size),
        "zero_X1_sha256": _sha(derived_inputs["T8_zero"].tobytes(order="C")),
        "dev_X1_sha256": _sha(derived_inputs["T8_dev"].tobytes(order="C")),
    }
    merged_windows = {}
    for T, _start in windows:
        key = f"T{T}_dev"
        merged_windows[str(T)] = {
            **l0_results[str(T)],
            "layer1_derived_request": l1_results[key],
            "derived_X1_sha256": _sha(derived_inputs[key].tobytes(order="C")),
        }
    result["windows"] = merged_windows
    result["ok"] = bool(
        all(w["layer0_request"]["ok"] and w["layer1_derived_request"]["ok"] and
            w["layer1_derived_request"]["verification"]["ok"] and
            w["layer0_request"]["verification"]["ok"] for w in result["windows"].values())
        and result["negative_control_zero_T8"]["layer1_zero_ok"]
        and result["negative_control_zero_T8"]["max_abs_zero_minus_device_chain"] > 1e-3
    )
    return result


def phase_three_layer_capacity(raw, out: Path, core_items0: dict, core_items1: dict,
                               intervals_by_bank: dict, ephemeral: list) -> dict:
    before = _decode_ping(raw.ping())
    used_before = {int(b): v["used_bytes"] for b, v in before.items()}
    l2_by_bank = {b: [] for b in range(8)}
    records_by_bank = {b: [] for b in range(8)}
    t0 = time.monotonic()
    ok_alloc = True
    error = None
    try:
        def ealloc(bank: int, size: int, name: str):
            buf = raw.alloc_dram(size, bank_id=bank, align=256, zero=False, track=False)
            if int(buf.bank_id) != bank:
                raise RuntimeError(f"L2 placeholder {name} bank mismatch {buf.bank_id} != {bank}")
            ephemeral.append(buf)
            l2_by_bank[bank].append(buf)
            records_by_bank[bank].append({
                "name": name, "bank": bank, "size": int(buf.size),
                "local_addr": int(buf.local_addr), "local_end": int(buf.local_addr) + int(buf.size),
                "ep_paddr": hex(int(buf.ep_paddr)),
            })
            return buf

        # 32 routed experts per bank (8 * 32 = 256) + shared weights in bank 4.
        for bank in range(8):
            for i in range(32):
                ealloc(bank, WEIGHT_BLOCK, f"L2_placeholder_weight_b{bank}_{i}")
        ealloc(4, WEIGHT_BLOCK, "L2_placeholder_shared_weight_b4")
        # Per-core layer2 scratch + descriptor placeholder buffers in core banks 0-3.
        for core in range(4):
            ealloc(core, 147456, f"L2_placeholder_scratch_c{core}")
            for j in range(64):
                ealloc(core, 20160, f"L2_placeholder_desc_local_c{core}_{j}")
            for j in range(64):
                ealloc(core, 20224, f"L2_placeholder_desc_ext_c{core}_{j}")
        ealloc(0, 20224, "L2_placeholder_desc_shared_c0")
    except BaseException as exc:
        ok_alloc = False
        error = f"{type(exc).__name__}: {exc}"
        error_tb = traceback.format_exc()
    alloc_ms = (time.monotonic() - t0) * 1000.0
    after_alloc = _decode_ping(raw.ping()) if ok_alloc else None
    per_bank = {}
    for bank in range(8):
        max_end = max((r["local_end"] for r in records_by_bank[bank]), default=0)
        existing = sorted(intervals_by_bank.get(bank, []), key=lambda x: x["local_addr"])
        combined = sorted(existing + records_by_bank[bank], key=lambda x: x["local_addr"])
        overlaps = []
        prev_end = -1; prev_name = None
        for iv in combined:
            if prev_end > iv["local_addr"]:
                overlaps.append({"prev": prev_name, "cur": iv["name"]})
            prev_end = iv["local_end"]; prev_name = iv["name"]
        combined_max = max((iv["local_end"] for iv in combined), default=0)
        per_bank[str(bank)] = {
            "placeholder_count": len(records_by_bank[bank]),
            "placeholder_bytes": sum(r["size"] for r in records_by_bank[bank]),
            "max_local_end": hex(max_end),
            "combined_max_local_end": hex(combined_max),
            "combined_headroom_to_heap_end": HEAP_END - combined_max,
            "combined_overlap_count": len(overlaps),
            "combined_overlaps": overlaps[:8],
            "headroom_to_heap_end": HEAP_END - max_end,
            "alloc_ok": ok_alloc,
        }
    # Free placeholders in reverse allocation order per bank.
    free_errors = []
    t1 = time.monotonic()
    for bank in range(8):
        for b in reversed(l2_by_bank[bank]):
            try:
                raw.free(int(b.ep_paddr))
                if b in ephemeral:
                    ephemeral.remove(b)
            except BaseException as exc:
                free_errors.append(f"bank{bank} {hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
        l2_by_bank[bank] = []
    free_ms = (time.monotonic() - t1) * 1000.0
    after_free = _decode_ping(raw.ping())
    used_after_free = {int(b): v["used_bytes"] for b, v in after_free.items()}
    return {
        "ok": bool(ok_alloc and not free_errors and
                   all(used_after_free[b] == used_before[b] for b in range(8))),
        "placeholder_only_no_layer2_weights_downloaded": True,
        "allocation_ok": ok_alloc,
        "error": error,
        "error_traceback": error_tb if error else None,
        "alloc_ms": round(alloc_ms, 3),
        "free_ms": round(free_ms, 3),
        "placeholder_counts": {
            "routed_weight_blocks": 256,
            "shared_weight_blocks": 1,
            "descriptor_blocks": 4 * 128 + 1,
            "scratch_blocks": 4,
            "total_allocations": 256 + 1 + 4 * 128 + 4 + 1,
        },
        "planned_bytes": {
            "routed_weights": 256 * WEIGHT_BLOCK,
            "shared_weights": WEIGHT_BLOCK,
            "descriptors": 4 * (64 * 20160 + 64 * 20224) + 20224,
            "scratch": 4 * 147456,
        },
        "per_bank": per_bank,
        "used_before": {str(k): v for k, v in used_before.items()},
        "used_after_alloc": ({str(k): v["used_bytes"] for k, v in after_alloc.items()} if after_alloc else None),
        "used_after_free": {str(k): v for k, v in used_after_free.items()},
        "free_errors": free_errors,
        "freed_clean": bool(not free_errors and
                            all(used_after_free[b] == used_before[b] for b in range(8))),
    }


def run(out: Path, device: str = DEVICE, timeout_ms: int = 4000) -> int:
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "rk1828-multilayer-followup-v1",
        "out_dir": str(out), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": False, "device": device,
        "scope": "Layer0-device -> CPU post-MoE/PLE/GDN glue -> Layer1-device dependency; "
                 "three-layer footprint capacity placeholders (no Layer2 weights)",
    }
    raw = None
    allocs_by_bank = {b: [] for b in range(8)}
    intervals_by_bank = {b: [] for b in range(8)}
    ephemeral = []
    used0 = None
    try:
        hb = _health(out, "before", device)
        result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        prep0 = json.loads(STAGE0_MANIFEST.read_text())
        prep1 = json.loads((ROOT1 / "prepare_manifest.json").read_text())
        sw0 = SL.load_shared_weights(ROOT0)
        sw1 = SL.load_shared_weights(ROOT1)
        W0, _ = MB._load_router_weight(ROOT0)
        W1, _ = MB._load_router_weight(ROOT1)
        budget = json.loads((ROOT1 / "budget/frozen_budget.json").read_text())
        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix="multilayer_followup")
        raw.open(); ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        result["bank_stats_before"] = _decode_ping(ping0)
        used0 = {b: int(ping0["dram_banks"][b]["used_bytes"]) >> 32 for b in range(8)}
        if ping0.get("service_magic_hex") != "0x52415732":
            raise RuntimeError("unexpected RAW magic")
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before run")
        # Two-layer real resident setup (reuse validated setup paths).
        t0 = time.monotonic()
        core_items0, allocs0, setup0 = MB.setup_resident_session(
            raw, ROOT0, prep0, do_weight_readback=True, shared_weights=sw0,
            m4_bucket=True, chain_setup=False, allocs_ext=allocs_by_bank)
        TLE._record_core_items(core_items0, intervals_by_bank, layer="L0")
        result["setup_layer0_ms_wall"] = round((time.monotonic() - t0) * 1000.0, 3)
        result["setup_layer0_readback_ok"] = bool(setup0["readback"] and setup0["readback"]["ok"])
        if not result["setup_layer0_readback_ok"]:
            raise RuntimeError("layer0 readback failed")
        t1 = time.monotonic()
        core_items1, setup1 = TLE.setup_layer_ext(
            raw, ROOT1, prep1, TLE.LAYER1_BANKS, shared_weights=sw1, m4_bucket=True,
            do_weight_readback=True, allocs_by_bank=allocs_by_bank,
            intervals_by_bank=intervals_by_bank, layer_tag="L1")
        result["setup_layer1_ms_wall"] = round((time.monotonic() - t1) * 1000.0, 3)
        result["setup_layer1_readback_ok"] = bool(setup1["readback"] and setup1["readback"]["ok"])
        if not result["setup_layer1_readback_ok"]:
            raise RuntimeError("layer1 readback failed")
        ping_setup = _decode_ping(raw.ping())
        result["bank_stats_after_setup"] = ping_setup
        result["used_delta_setup"] = {str(b): int(ping_setup[str(b)]["used_bytes"]) - used0[b]
                                      for b in range(8)}
        print(f"[followup] setup ok: L0 {result['setup_layer0_ms_wall']} ms, "
              f"L1 {result['setup_layer1_ms_wall']} ms", flush=True)
        # Monitor host DMA against all weights during dependency requests.
        weight_ranges, wr_info = TLE._weight_ranges(core_items0, core_items1)
        result["weight_ranges"] = wr_info
        monitor = TLE.DmaMonitor(raw, weight_ranges)
        token_source = MC.SubmissionTokenSource()

        print("[followup] phase dependency...", flush=True)
        dep = phase_dependency(raw, out, core_items0, core_items1, sw0, sw1, W0, W1,
                               budget, token_source, monitor)
        result["interlayer_dependency"] = dep
        print(f"[followup] dependency ok={dep['ok']} windows={list(dep['windows'])}", flush=True)

        print("[followup] phase three-layer capacity placeholders...", flush=True)
        cap = phase_three_layer_capacity(raw, out, core_items0, core_items1, intervals_by_bank, ephemeral)
        result["three_layer_capacity_placeholders"] = cap
        print(f"[followup] three-layer placeholder capacity ok={cap['ok']} alloc_ms={cap['alloc_ms']}", flush=True)

        result["ok"] = bool(dep["ok"] and cap["ok"])
        if not result["ok"]:
            result["failure_class"] = result.get("failure_class") or "verification"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"
        result["ok"] = False
    finally:
        if raw is not None:
            free_errors = []
            for b in reversed(ephemeral):
                try:
                    raw.free(int(b.ep_paddr))
                except BaseException as exc:
                    free_errors.append(f"ephemeral {hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
            ephemeral.clear()
            for bank in range(8):
                for b in reversed(allocs_by_bank.get(bank, [])):
                    try:
                        raw.free(int(b.ep_paddr))
                    except BaseException as exc:
                        free_errors.append(f"bank{bank} {hex(int(b.ep_paddr))}: {type(exc).__name__}: {exc}")
                allocs_by_bank[bank] = []
            result["free_errors"] = free_errors
            try:
                p = raw.ping()
                result["raw_ping_after"] = p
                result["bank_stats_after_free"] = _decode_ping(p)
                if used0 is not None:
                    result["leak_bytes_banks_decoded"] = {
                        str(b): (int(p["dram_banks"][b]["used_bytes"]) >> 32) - used0[b]
                        for b in range(8)
                    }
                    result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks_decoded"].values())
                result["err_event_hex_after"] = raw.read_err_event().hex()
                result["err_event_zero"] = result["err_event_hex_after"] == "00" * 32
            except BaseException as exc:
                result["ping_after_error"] = str(exc)
                result["leak_ok"] = False; result["err_event_zero"] = False
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after", device)
            result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc)
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_degradation"
        if result.get("leak_ok") is False or result.get("err_event_zero") is False or result.get("free_errors"):
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "cleanup"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({
        "schema": result["schema"], "ok": result.get("ok"),
        "failure_class": result.get("failure_class"),
        "interlayer_dependency_ok": (result.get("interlayer_dependency") or {}).get("ok"),
        "three_layer_capacity_ok": (result.get("three_layer_capacity_placeholders") or {}).get("ok"),
        "leak_ok": result.get("leak_ok"), "err_event_zero": result.get("err_event_zero"),
        "health": result.get("health_timing"),
    }, indent=2))
    return 0 if result.get("ok") else 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--purpose", default="MOE-MULTILAYER followup")
    ap.add_argument("--timeout-ms", type=int, default=4000)
    a = ap.parse_args()
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock}))
        return 75
    return run(a.out_dir.resolve(), a.device, a.timeout_ms)


if __name__ == "__main__":
    raise SystemExit(main())
