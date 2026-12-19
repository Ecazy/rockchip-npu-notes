#!/usr/bin/env python3
"""Post-run offline analysis correction for control window 4.

The frozen run_window4.py failed only in its S0 diagnostic parser (line 201 looked up
cfg["expected_polls"] instead of protocol["s0_diag_interpretation"]["expected_polls"])
after both raw device calls had completed.  This script reads only the already-captured
raw outputs (no device calls) and writes window4_analysis.json; original result and raw
files are not modified.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = WIN.parents[1]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def strict_metric(got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    diff = np.abs(got - ref)
    scale = float(np.abs(ref).max())
    p99 = float(np.quantile(diff, 0.99))
    tail = int(np.count_nonzero(diff > scale * 0.01)) if scale else int(np.count_nonzero(diff > 0))
    ok = (p99 <= scale * 0.001 and tail == 0) if scale else (p99 == 0.0 and tail == 0)
    return {"n": int(ref.size), "reference_absmax": scale, "p99_abs": p99,
            "p99_budget": scale * 0.001, "p99_ratio": (p99 / scale if scale else 0.0),
            "tail_gt_1pct": tail, "ok": bool(ok)}


def decode_words(output_npy: Path):
    a = np.load(output_npy)
    flat = np.asarray(a).reshape(-1)
    h = flat.view(np.uint16)
    h = h[:56]
    words = (h[0::2].astype(np.uint32) | (h[1::2].astype(np.uint32) << 16))
    names = ["stage", "reason", "polls", "iters", "raw_first", "raw_gate",
             "io0", "io1", "const", "internal", "ep78", "ep80", "dev04",
             "csr_last", "mark", "zero",
             "poll_raw0", "poll_raw1", "poll_raw2", "poll_raw3", "poll_raw4", "poll_raw5",
             "poll_it0", "poll_it1", "poll_it2", "poll_it3", "poll_it4", "poll_it5"]
    return {n: int(words[i]) for i, n in enumerate(names)}


def main():
    raw_result = json.load(open(HERE / "window4_result.json"))
    protocol = json.load(open(WIN / "window4_protocol.json"))
    scratch = json.load(open(HERE / "s0_diag" / "scratch.json"))
    words = scratch["words"]
    redecoded = decode_words(HERE / "s0_diag" / "output.npy")
    scratch_matches = redecoded == words and all(words[k] == v for k, v in scratch["words"].items())
    mark_ok = words.get("mark") == 0xA5A5A5A5
    level = int(protocol["s0_diag_interpretation"]["expected_polls"])
    control_parsed = bool(
        raw_result.get("s0_diag", {}).get("runner", {}).get("rc") == 0
        and not raw_result.get("s0_diag", {}).get("runner", {}).get("timed_out")
        and raw_result.get("s0_diag", {}).get("meta_ok")
        and raw_result.get("s0_diag", {}).get("sentinel_not_all")
        and raw_result.get("s0_diag", {}).get("input_after_matches_source")
        and mark_ok and words.get("polls") == level
        and words.get("stage") == level
        and words.get("reason") == 4
        and scratch_matches)
    ring = [{"slot": i, "raw": words.get("poll_raw%d" % i),
             "raw_hex": "0x%08x" % words.get("poll_raw%d" % i, 0),
             "iters": words.get("poll_it%d" % i)} for i in range(6)]
    by_stage = {}
    for st in range(1, level + 1):
        slot = st - 1
        rawv = words.get("poll_raw%d" % slot, 0)
        by_stage[str(st)] = {
            "ring_slot": slot, "raw": rawv, "raw_hex": "0x%08x" % rawv,
            "iters": words.get("poll_it%d" % slot, 0),
            "busy_masked": "0x%08x" % (rawv & 0x80000300),
            "is_busy_only": (rawv & 0x80000300) == 0x80000000,
            "meaning": protocol["s0_diag_interpretation"]["poll_stage_meaning"][str(st)],
        }
    if control_parsed:
        interpretation = ("report_path_reached_all_5_polls: reason=4 is the fixed diagnostic "
                          "epilogue write, NOT numeric success/idle; poll4(reorder) and "
                          "poll5(copyout) raw are non-busy samples 0x80100105 with iters=1")
    elif words.get("reason") == 2:
        interpretation = "bounded_poll_limit_hit_at_stage_%s" % words.get("stage")
    elif words.get("reason") == 1:
        interpretation = "fault_sample_at_stage_%s" % words.get("stage")
    else:
        interpretation = "incomplete_or_unexpected_reason_%s" % words.get("reason")

    # independently recompute vendor numeric strict from captured raw output
    vraw = (HERE / "vendor_512" / "output-0.bin").read_bytes()
    varr = np.frombuffer(vraw, dtype="<f2").astype(np.float64).reshape(1, 512, 576)
    vref = np.load(WIN / "inputs" / "vendor512_ref.npy")
    vmetric = strict_metric(varr, vref)
    vhw = bool(raw_result.get("vendor_512", {}).get("hardware_accepted")
               and raw_result.get("vendor_512", {}).get("meta_ok")
               and raw_result.get("vendor_512", {}).get("sentinel_not_all")
               and raw_result.get("vendor_512", {}).get("finite")
               and len(vraw) == 589824 and vmetric["ok"])
    health_ok = all(raw_result.get(k, {}).get("ok") is True for k in ("health_pre", "health_mid", "health_post"))
    runner_failure = None
    for arm in ("s0_diag", "vendor_512"):
        r = raw_result.get(arm, {}).get("runner", {})
        if r.get("rc") != 0 or r.get("timed_out") or not (HERE / arm / "output-0.bin").exists():
            runner_failure = arm
    corrected = {
        "source": "offline analysis of captured raw outputs; no device calls",
        "original_result": "device/window4_result.json",
        "original_result_sha256": sha(HERE / "window4_result.json"),
        "analysis_bug": {
            "where": "frozen run_window4.py:201 used cfg['expected_polls'] instead of protocol['s0_diag_interpretation']['expected_polls']",
            "effect": "after both raw calls completed, S0 parser raised KeyError('expected_polls'); original window4_result.json kept its raw error and marked window_complete=false",
            "raw_data_intact": True,
            "no_rerun": True,
        },
        "lock_text_while_held": raw_result.get("lock_text_while_held"),
        "device_node": raw_result.get("device_node"),
        "device_node_exists": raw_result.get("device_node_exists"),
        "protocol_sha256": raw_result.get("protocol_sha256"),
        "health": {
            "pre": raw_result.get("health_pre"),
            "mid": raw_result.get("health_mid"),
            "post": raw_result.get("health_post"),
            "all_ok": health_ok,
        },
        "s0_diag": {
            "container": raw_result.get("s0_diag", {}).get("container"),
            "container_sha256": raw_result.get("s0_diag", {}).get("container_sha256"),
            "plan_sha256": raw_result.get("s0_diag", {}).get("plan_sha256"),
            "shell_sha256": raw_result.get("s0_diag", {}).get("shell_sha256"),
            "weight_sha256": raw_result.get("s0_diag", {}).get("weight_sha256"),
            "input_sha256": raw_result.get("s0_diag", {}).get("input_sha256"),
            "runner": {k: raw_result.get("s0_diag", {}).get("runner", {}).get(k)
                       for k in ("rc", "timed_out", "wall_s")},
            "native": raw_result.get("s0_diag", {}).get("native"),
            "meta_ok": raw_result.get("s0_diag", {}).get("meta_ok"),
            "output_sha256": raw_result.get("s0_diag", {}).get("output_sha256"),
            "output_bytes": raw_result.get("s0_diag", {}).get("output_bytes"),
            "sentinel_byte_count": raw_result.get("s0_diag", {}).get("sentinel_byte_count"),
            "sentinel_not_all": raw_result.get("s0_diag", {}).get("sentinel_not_all"),
            "input_after_matches_source": raw_result.get("s0_diag", {}).get("input_after_matches_source"),
            "decoded": {
                "words": words, "words_hex": scratch["words_hex"],
                "scratch_redecoded_matches": scratch_matches,
                "mark_ok": mark_ok, "ring": ring, "poll_samples_by_stage": by_stage,
                "reason4_is_not_success": True,
                "control_parsed": control_parsed,
                "interpretation": interpretation,
            },
        },
        "vendor_512": {
            "container": raw_result.get("vendor_512", {}).get("container"),
            "container_sha256": raw_result.get("vendor_512", {}).get("container_sha256"),
            "weight_sha256": raw_result.get("vendor_512", {}).get("weight_sha256"),
            "input_sha256": raw_result.get("vendor_512", {}).get("input_sha256"),
            "reference_sha256": raw_result.get("vendor_512", {}).get("reference_sha256"),
            "runner": {k: raw_result.get("vendor_512", {}).get("runner", {}).get(k)
                       for k in ("rc", "timed_out", "wall_s")},
            "native": raw_result.get("vendor_512", {}).get("native"),
            "meta_ok": raw_result.get("vendor_512", {}).get("meta_ok"),
            "output_sha256": raw_result.get("vendor_512", {}).get("output_sha256"),
            "output_bytes": raw_result.get("vendor_512", {}).get("output_bytes"),
            "sentinel_byte_count": raw_result.get("vendor_512", {}).get("sentinel_byte_count"),
            "sentinel_not_all": raw_result.get("vendor_512", {}).get("sentinel_not_all"),
            "input_after_matches_source": raw_result.get("vendor_512", {}).get("input_after_matches_source"),
            "finite": bool(np.isfinite(varr).all()),
            "strict_vs_ref_recomputed": vmetric,
            "max_abs_vs_ref": float(np.abs(varr - vref).max()),
            "hardware_accepted": vhw,
            "numeric_informational_ok": vmetric["ok"],
        },
        "checks": {
            "health_pre_mid_post": health_ok,
            "s0_diag_control_parsed": control_parsed,
            "vendor_512_hardware_accepted": vhw,
            "no_runner_failure": runner_failure is None,
            "vendor_512_numeric_informational": vmetric["ok"],
        },
        "window_complete_corrected": bool(health_ok and control_parsed and vhw and runner_failure is None),
        "scope_note": "S0 diag raw poll values are from the diagnostic build of the frozen S0 main config (window 1 numeric PASS); they are non-busy fault-bit samples, not idle, and reason=4 is a fixed epilogue write. Vendor 512 run confirms the original vendor container executes and matches the CPU reference; no S2/S1 variant was run."
    }
    (HERE / "window4_analysis.json").write_text(json.dumps(corrected, indent=1))
    print(json.dumps({"window_complete_corrected": corrected["window_complete_corrected"],
                      "checks": corrected["checks"],
                      "s0_poll_samples": by_stage,
                      "vendor_strict": vmetric}, indent=1))


if __name__ == "__main__":
    main()
