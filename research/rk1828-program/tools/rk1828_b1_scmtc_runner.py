#!/usr/bin/env python3
"""Freeze-driven single-attempt runner for B1 same-core two-Task experiments.

The runner:
  * verifies every frozen asset hash before touching the device;
  * enforces core_mask popcount == Header NpuCoreNumber;
  * performs one pre-health check, exactly one rknn3_model_test call, and one post-health
    check (via rk1828_onboard.health_check);
  * copies every fresh rt_outputN.npy and compares it to its independent CPU reference;
  * records the host's actual completion surface.  RKNN3's host API exposes a global
    per-loop completed flag, not a per-Task hardware completion register; the record says so.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rk1828_onboard as ob  # noqa: E402
import rk1828_min_container as mc  # noqa: E402
from rknn.fbs.Header import Header  # noqa: E402
from rk1828_multicore_layout import normalize_bytes  # noqa: E402

LOOP_CS_RE = re.compile(r"Loop\s+(\d+)\s+output\[(\d+)\]\s+baseline checksum:\s+(0x[0-9a-fA-F]+)")
COMPLETED_RE = re.compile(r"All\s+(\d+)\s+loops completed successfully")
CORE_RE = re.compile(r"Core number:\s+(\d+)")
SAVED_RE = re.compile(r"Saved output\[(\d+)\] to (rt_output\d+\.npy)")


def sha(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve_freeze(freeze_path: str) -> tuple[dict, dict]:
    f = json.loads(Path(freeze_path).read_text())
    c = f.get("candidate") or {}
    assets = {}
    def pin(name, item):
        if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
            raise SystemExit("freeze asset %s is missing path/sha256" % name)
        p = Path(item["path"])
        if not p.exists():
            raise SystemExit("missing frozen asset %s: %s" % (name, p))
        got = sha(p)
        if got != item["sha256"]:
            raise SystemExit("frozen asset hash mismatch %s: %s != %s" % (name, got, item["sha256"]))
        assets[name] = p
    pin("model", c.get("model"))
    pin("weight", c.get("weight"))
    for i, item in enumerate(c.get("inputs", [])):
        pin("input%d" % i, item)
    for i, item in enumerate(c.get("expected", [])):
        pin("expected%d" % i, item)
    for i, item in enumerate(c.get("baseline_outputs", []) or []):
        pin("baseline%d" % i, item)
    for name in ("model", "weight", "input"):
        h = f.get("health", {}).get(name)
        if h is not None:
            pin("health_" + name, h)
    hx = f.get("health", {}).get("executable")
    if hx is not None:
        pin("health_executable", hx)
    return f, assets


def check_mask_declaration(model_path: str | Path, core_mask: str) -> dict:
    data = Path(model_path).read_bytes()
    lay = mc.top_layout_parse(data)
    h = normalize_bytes(mc.dump_header(Header.GetRootAs(data, 0x50)))
    npu = int(h["hardware"]["npu"])
    try:
        bits = bin(int(str(core_mask), 0)).count("1")
    except Exception:
        raise SystemExit("invalid core_mask: %r" % core_mask)
    if bits != npu:
        raise SystemExit("core_mask popcount %d != Header NpuCoreNumber %d" % (bits, npu))
    return {"header_npu": npu, "core_mask_bits": bits, "core_mask": core_mask}


def cmp_npy(path: Path, expected: Path, budget: float) -> dict:
    import numpy as np
    if not path.exists():
        return {"exists": False, "path": str(path)}
    a = np.load(path).astype("float32")
    b = np.load(expected).astype("float32")
    if a.shape != b.shape:
        return {"exists": True, "shape_ok": False, "shape": list(a.shape),
                "expected_shape": list(b.shape)}
    d = np.abs(a - b)
    mx = float(d.max()) if d.size else 0.0
    return {
        "exists": True, "shape_ok": True, "shape": list(a.shape),
        "n": int(a.size), "finite": bool(np.isfinite(a).all()),
        "all_zero": bool(not np.any(a)), "max_abs": float(np.max(np.abs(a))) if a.size else 0.0,
        "max_abs_diff": mx, "budget": float(budget),
        "within_budget": bool(mx <= float(budget)),
        "corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.size > 1 else 1.0,
        "sha256": sha(path),
    }


def pairwise_distinct(paths: list[Path], budgets: list[float]) -> dict:
    import numpy as np
    arrays = [np.load(p).astype("float32") for p in paths if Path(p).exists()]
    if len(arrays) != len(paths):
        return {"all_present": False, "outputs_distinct": False}
    if len({a.shape for a in arrays}) != 1:
        return {"all_present": True, "shape_ok": False, "outputs_distinct": False}
    pairs = []
    ok = True
    for i in range(len(arrays)):
        for j in range(i + 1, len(arrays)):
            d = float(np.max(np.abs(arrays[i] - arrays[j]))) if arrays[i].size else 0.0
            thr = max(float(budgets[i]), float(budgets[j]))
            item = {"i": i, "j": j, "max_abs_diff": d, "threshold": thr,
                    "distinct": bool(d > thr)}
            ok = ok and item["distinct"]
            pairs.append(item)
    return {"all_present": True, "shape_ok": True,
            "outputs_distinct": bool(ok), "pairs": pairs}


def parse_host_log(text: str) -> dict:
    checksums: dict[str, dict[str, str]] = {}
    for loop, out, cs in LOOP_CS_RE.findall(text):
        checksums.setdefault(loop, {})[out] = cs
    done = COMPLETED_RE.search(text)
    core = CORE_RE.search(text)
    saved = {int(i): name for i, name in SAVED_RE.findall(text)}
    return {
        "core_number": int(core.group(1)) if core else None,
        "loop_output_checksums": checksums,
        "completed": bool(done),
        "completed_loop_count": int(done.group(1)) if done else None,
        "saved_outputs": saved,
        "has_saved_output0": 0 in saved,
        "has_saved_output1": 1 in saved,
        "per_task_hw_completion_exposed": False,
        "completion_scope": "global per-model_test-loop flag; no per-Task hardware completion register is exposed by the host API",
    }


def write_record(outd: Path, rec: dict) -> None:
    outd.mkdir(parents=True, exist_ok=True)
    tag = rec.get("tag", "b1")
    (outd / ("ours-%s.json" % tag)).write_text(json.dumps(rec, indent=1) + "\n")
    (outd / ("b1-%s.json" % tag)).write_text(json.dumps(rec, indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="b1")
    ap.add_argument("--core-mask", default=None)
    ap.add_argument("--rknn")
    ap.add_argument("--weight")
    ap.add_argument("--input")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    f, assets = resolve_freeze(a.freeze)
    c = f["candidate"]
    core_mask = a.core_mask or c.get("core_mask", "0x2")
    mask_check = check_mask_declaration(assets["model"], core_mask)
    inputs = [Path(x["path"]) for x in c.get("inputs", [])]
    expected = [Path(x["path"]) for x in c.get("expected", [])]
    budgets = [float(x["budget"]) for x in c["expected"]]
    loops = int(c.get("loops", 1))
    timeout_s = float(c.get("timeout_s", 60))
    single_output = bool(c.get("single_output", len(expected) == 1))
    require_distinct = bool(c.get("require_distinct_outputs", not single_output))
    if not inputs:
        raise SystemExit("freeze has no inputs")
    if not expected:
        raise SystemExit("freeze has no expected outputs")
    if single_output and len(expected) != 1:
        raise SystemExit("single_output freeze must have exactly one expected output")
    if len(inputs) != len(set(inputs)):
        raise SystemExit("duplicate input paths in freeze")
    if not single_output and len(expected) < 2:
        raise SystemExit("multi-output freeze needs at least two expected outputs")

    if a.dry_run:
        print(json.dumps({
            "dry_run": True, "freeze": str(Path(a.freeze).resolve()),
            "model": str(assets["model"]), "weight": str(assets["weight"]),
            "inputs": [str(p) for p in inputs],
            "expected": [str(p) for p in expected],
            "core_mask": core_mask, "mask_check": mask_check,
            "loops": loops, "single_output": single_output,
            "require_distinct_outputs": require_distinct,
        }, indent=1))
        return 0

    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    wd = outd.parent / (a.tag + "-wd")
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)

    # ---- mandatory pre-health gate -------------------------------------------------
    # health entries are pinned {path, sha256, bytes} objects; rknn3_onboard expects the
    # path string, not the JSON object.  This preflight bug was caught before any model
    # run (the failed subprocess was only the health executable), fixed, and recorded.
    health = {}
    for k, v in f.get("health", {}).items():
        if k == "oracle":
            continue
        health[k] = v["path"] if isinstance(v, dict) else str(v)
    try:
        pre = ob.health_check(str(outd), "before-%s" % a.tag,
                              model=health.get("model"),
                              weight=health.get("weight"),
                              input_path=health.get("input"),
                              oracle=f.get("health", {}).get("oracle", ob.HEALTH_ORACLE),
                              executable=health.get("executable"))
    except SystemExit as exc:
        rec = {"tag": a.tag, "verdict": "PRE_HEALTH_FAIL", "error": str(exc),
               "core_mask": core_mask, "freeze": str(Path(a.freeze).resolve())}
        write_record(outd, rec)
        print(json.dumps(rec, indent=1))
        return 3

    input_arg = "#".join(str(p.resolve()) for p in inputs)
    child = [health.get("executable") or "rknn3_model_test",
             str(assets["model"].resolve()), str(assets["weight"].resolve()),
             str(core_mask), input_arg, "", "0", str(loops), "0", "path", "none", "1"]
    log = outd / ("ours-%s.log" % a.tag)
    started = time.time()
    for i in range(len(expected)):
        p = wd / ("rt_output%d.npy" % i)
        if p.exists():
            p.unlink()
    timed_out = False
    rc = None
    try:
        with open(log, "wb") as fh:
            p = subprocess.Popen(child, cwd=str(wd), stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            try:
                rc = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                p.kill()
                p.wait()
                rc = p.returncode
    finally:
        text = log.read_text("utf-8", "replace") if log.exists() else ""
        host = parse_host_log(text)
        # Post-health is mandatory on every exit path.  If it fails, stop and report.
        try:
            post = ob.health_check(str(outd), "after-%s" % a.tag,
                                   model=health.get("model"),
                                   weight=health.get("weight"),
                                   input_path=health.get("input"),
                                   oracle=f.get("health", {}).get("oracle", ob.HEALTH_ORACLE),
                                   executable=health.get("executable"))
            health_after_error = None
        except SystemExit as exc:
            post = None
            health_after_error = str(exc)

    outputs = [wd / ("rt_output%d.npy" % i) for i in range(len(expected))]
    out_fresh = [p.exists() and p.stat().st_mtime >= started - 1.0 for p in outputs]
    saved = [None] * len(expected)
    for i, p in enumerate(outputs):
        if out_fresh[i]:
            saved[i] = outd / ("out-%s-%d.npy" % (a.tag, i))
            shutil.copyfile(p, saved[i])
    alias = outd / ("out-%s.npy" % a.tag)
    if saved and saved[0] is not None:
        shutil.copyfile(saved[0], alias)

    comps = [cmp_npy(saved[i], expected[i], budgets[i]) if saved[i] is not None
             else {"exists": False} for i in range(len(expected))]
    distinct = pairwise_distinct([p for p in saved if p is not None], budgets) \
        if all(p is not None for p in saved) else {"all_present": False, "outputs_distinct": False}

    # Each output must be closer to its own reference than to every sibling reference.
    own_ref_ok = True
    cross = []
    if all(p is not None for p in saved):
        import numpy as np
        arrs = [np.load(p).astype("float32") for p in saved]
        refs = [np.load(p).astype("float32") for p in expected]
        for i, arr in enumerate(arrs):
            for j, ref in enumerate(refs):
                if i == j:
                    continue
                d = float(np.max(np.abs(arr - ref))) if arr.size else 0.0
                good = d > float(budgets[i])
                own_ref_ok = own_ref_ok and good
                cross.append({"output": i, "reference": j, "max_abs_diff": d,
                              "threshold": float(budgets[i]), "distinct_from_ref": good})

    baseline = []
    baseline_ok = True
    for i, item in enumerate(c.get("baseline_outputs", []) or []):
        bp = Path(item["path"])
        bcomp = cmp_npy(saved[i], bp, budgets[i]) if i < len(saved) and saved[i] is not None else {"exists": False}
        baseline.append(bcomp)
        baseline_ok = baseline_ok and bool(bcomp.get("within_budget"))

    loop_checks = host["loop_output_checksums"]
    loop_ok = bool(loop_checks)
    if loops > 1:
        base_cs = loop_checks.get("1", {})
        loop_ok = loop_ok and all(loop_checks.get(str(k), {}) == base_cs for k in range(1, loops + 1))
    expected_checksums_present = all(str(i) in loop_checks.get("1", {}) for i in range(len(expected)))

    numeric_ok = all(x.get("exists") and x.get("shape_ok") and x.get("finite")
                     and x.get("within_budget") for x in comps)
    distinct_ok = (not require_distinct) or (distinct.get("outputs_distinct") and own_ref_ok)
    health_ok = bool(pre.get("ok") and post and post.get("ok") and not health_after_error)
    ok = bool(rc == 0 and not timed_out and host["completed"] and expected_checksums_present
              and all(out_fresh) and health_ok and numeric_ok and distinct_ok
              and loop_ok and baseline_ok)

    rec = {
        "schema": "rk1828-b1-scmtc-run/v1",
        "tag": a.tag,
        "verdict": "PASS" if ok else "FAIL",
        "freeze": str(Path(a.freeze).resolve()),
        "freeze_sha256": sha(a.freeze),
        "core_mask": core_mask,
        "mask_check": mask_check,
        "model": {"path": str(assets["model"].resolve()), "sha256": sha(assets["model"])},
        "weight": {"path": str(assets["weight"].resolve()), "sha256": sha(assets["weight"])},
        "inputs": [{"path": str(p.resolve()), "sha256": sha(p)} for p in inputs],
        "expected": [{"path": str(p.resolve()), "sha256": sha(p), "budget": b}
                     for p, b in zip(expected, budgets)],
        "loops": loops,
        "single_output": single_output,
        "require_distinct_outputs": require_distinct,
        "rc": rc, "timed_out": timed_out,
        "log": str(log),
        "host": host,
        "health_before": pre,
        "health_after": post,
        "health_after_error": health_after_error,
        "outputs": [str(p) if p is not None else None for p in saved],
        "output0_alias": str(alias) if alias.exists() else None,
        "output_fresh": out_fresh,
        "compare": comps,
        "distinct": distinct,
        "cross_reference": cross,
        "each_output_closer_to_own_reference": bool(own_ref_ok),
        "baseline_compare": baseline,
        "baseline_within_budget": bool(baseline_ok),
        "loop_checksums_consistent": bool(loop_ok),
        "per_task_hw_completion_exposed": False,
        "completion_semantics": host["completion_scope"],
        "scope": "B1 same-core dual-Task functional execution; not M2 dependency or M3 completion verdict",
    }
    write_record(outd, rec)
    print(json.dumps({k: rec[k] for k in ("tag", "verdict", "rc", "timed_out",
                                           "output_fresh", "compare", "distinct",
                                           "each_output_closer_to_own_reference",
                                           "health_before", "health_after")}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
