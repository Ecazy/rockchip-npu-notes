#!/usr/bin/env python3
"""Stage-3 single/dual Task **timing differential** analyser (pure offline).

Why this tool exists
--------------------
RK1828 has no usable per-task profiler (C-178 ``No-profile model``).  The remaining
route, borrowed from RK3588 practice, is "control entry + result differential":
run the *same* workload(s) as one Task and as two Tasks and compare the host-visible
``run`` time reported by ``rknn3_model_test``:

    loop 1: input sync 0.179 ms, run 0.295 ms, output sync 0.484 ms, total 0.958 ms

If two independent Tasks really execute on two Cores the dual run should be near
``max(t0, t1)``; if one Core runs them back to back it should be near ``t0 + t1``.
This tool only *classifies that timing signal*.  It deliberately cannot turn the
signal into a multi-core proof: ``stage3.multicore_proof`` is always ``false`` and a
``PARALLEL_SUPPORT`` timing class is downgraded to ``INCONCLUSIVE`` unless a frozen
Stage-2 numeric attribution gate is also ``PASS`` (CLAIMS C-181).

Hard rules implemented here
---------------------------
* **offline only** -- reads archived logs/records, never imports the runtime API,
  never spawns ``rknn3_model_test``/``rknn-smi``/``rknn-console``, never writes into
  an evidence directory;
* **strict evidence** -- a missing timing field is INCONCLUSIVE, an explicit
  contradiction (non-finite value, declared/parsed loop mismatch, health mismatch,
  stale artifact, non-zero exit) is FAIL; nothing is guessed or filled in;
* **pre-registered tolerance** -- the decision thresholds must come from a frozen
  ``preregistration`` block; missing thresholds => INCONCLUSIVE, never a default
  "looks parallel" pass;
* **health/serial gate** -- every invocation needs ``health_before``/``health_after``
  with ``ok=true``, ``exit_code=0`` and the frozen oracle, and the on-disk health
  logs must bracket the run log in mtime order;
* **no noise shortcut** -- repeat count, coefficient of variation, CI width and the
  ``sum/max`` separation power are all checked before any class is emitted.

Input: a frozen manifest (``schema = rk1828-timing-diff-input/v1``)
-------------------------------------------------------------------
    {
      "schema": "rk1828-timing-diff-input/v1",
      "experiment": "stage3 ...",
      "pairing": "two_workloads" | "same_workload_two_masks",
      "stage2_numeric": {"status": "PASS",
                         "record": {"path": "...", "sha256": "..."}},
      "preregistration": {
        "metric": "run",              # primary metric: "run" | "total"
        "loop_count": 10,             # frozen rknn3_model_test loop_count
        "min_repeats": 5,             # device invocations per configuration
        "max_cv": 0.10,               # per-config repeat CV ceiling
        "ci_k": 2.0,                  # dual mean CI half-width in standard errors
        "parallel_max_factor": 1.25,  # dual_mean <= 1.25 * expected_max
        "parallel_sum_factor": 0.75,  # dual_mean <= 0.75 * expected_sum
        "sequential_min_factor": 0.80,# dual_mean >= 0.80 * expected_sum
        "min_sum_over_max": 1.60,     # discriminating-power floor
        "health_oracle": "0x15ad8318e64ce586",
        "fresh_after_local": "2026-11-28T00:00:00+08:00",
        "require_distinct_masks": true
      },
      "single_task_baselines": [
        {"id": "s-w0-r0", "workload": "w0", "core_mask": "0x1",
         "log": ".../ours-s-w0-r0.log", "record": ".../ours-s-w0-r0.json"},
        ...
      ],
      "dual_task": [
        {"id": "d-r0", "workload": "dual", "core_mask": "0x3",
         "log": ".../ours-d-r0.log", "record": ".../ours-d-r0.json"},
        ...
      ]
    }

Every manifest entry is one archived invocation (one ``ours-*.log`` plus its
``ours-*.json`` record).  Repeats are expressed as several entries, so the freeze
cannot hide a single sample behind an averaged line.

Output (``--json-out``) has ``schema = rk1828-timing-diff/v1``.  Key blocks:
``runs`` (every loop sample's ``run_us``/``total_us``), ``single_task`` (mean and
variance per workload), ``dual_task``, ``expectation`` (expected ``max``/``sum`` and
the dual/max, dual/sum ratios with the pre-registered tolerance), ``decision``
(``parallel_support`` / ``sequential_compatible`` / ``inconclusive``) and
``stage3`` (gated status; ``multicore_proof`` is always false).

Exit codes: 0 = decisive timing class (PARALLEL_SUPPORT or SEQUENTIAL_COMPATIBLE),
2 = evidence FAIL, 3 = INCONCLUSIVE, 4 = argument/manifest error.

Examples
--------
    python3 tools/rk1828_timing_diff.py --manifest stage3-freeze.json \\
        --json-out results/<dir>/stage3-timing-diff.json
    python3 tools/rk1828_timing_diff.py --manifest stage3-freeze.json --json-out -
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

SCHEMA_INPUT = "rk1828-timing-diff-input/v1"
SCHEMA_OUTPUT = "rk1828-timing-diff/v1"

PAIRINGS = ("two_workloads", "same_workload_two_masks")
METRICS = ("run", "total")

# Timestamps in health/run logs are written to 1 ms; allow this much wall-clock
# slack when checking that health/run/record artifacts bracket each other.
SERIAL_SLACK_S = 2.0

NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
TIMING_RE = re.compile(
    r"loop\s+(\d+):\s*input sync\s+(%s)\s*ms,\s*run\s+(%s)\s*ms,"
    r"\s*output sync\s+(%s)\s*ms,\s*total\s+(%s)\s*ms" % (NUM, NUM, NUM, NUM))
RUNNING_RE = re.compile(r"Running model\s+(\d+)\s+times")
ALLDONE_RE = re.compile(r"All\s+(\d+)\s+loops completed successfully")
CHECKSUM_RE = re.compile(r"baseline checksum:\s*(0x[0-9a-fA-F]+)")
NONFINITE_RE = re.compile(
    r"\b(?:input sync|run|output sync|total)\s+(nan|inf|-inf|infinity)\s*ms",
    re.IGNORECASE)
AVERAGE_RES = {
    "input_sync_us": re.compile(r"Average input sync time:\s*(%s)\s*ms" % NUM),
    "run_us": re.compile(r"Average model run time:\s*(%s)\s*ms" % NUM),
    "output_sync_us": re.compile(r"Average output sync time:\s*(%s)\s*ms" % NUM),
    "total_us": re.compile(r"Average total time per loop:\s*(%s)\s*ms" % NUM),
}

# Thresholds that must be frozen by the experiment owner, never silently defaulted.
PREREG_KEYS = (
    "metric", "loop_count", "min_repeats", "max_cv", "ci_k",
    "parallel_max_factor", "parallel_sum_factor", "sequential_min_factor",
    "min_sum_over_max", "health_oracle", "fresh_after_local",
    "require_distinct_masks",
)


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(value, *bases) -> Path:
    """Resolve a manifest-recorded path, trying each base directory in order."""
    p = Path(str(value))
    if p.is_absolute():
        return p
    for base in bases:
        if base is None:
            continue
        cand = Path(base) / p
        if cand.exists():
            return cand
    for base in bases:
        if base is not None:
            return Path(base) / p
    return p


def _mtime_local(path: Path):
    """Artifact mtime as an aware local datetime (None when the file is gone)."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    except OSError:
        return None


def _iso_mtime(path: Path):
    dt = _mtime_local(path)
    return None if dt is None else dt.isoformat()


def _parse_local(text: str):
    """Parse an ISO-8601 timestamp and attach the local timezone if missing."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("not an ISO-8601 string: %r" % (text,))
    dt = datetime.fromisoformat(text.strip())
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.astimezone()


def _r(value, nd=6):
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd)


def _check(status, detail, problems=None, missing=None, **extra):
    out = {"status": status, "detail": detail,
           "problems": list(problems or []), "missing": list(missing or [])}
    out.update(extra)
    return out


def _popcount(mask_text):
    try:
        return bin(int(str(mask_text), 0)).count("1")
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# log parsing
# --------------------------------------------------------------------------------------
def parse_timing_log_text(text: str) -> dict:
    """Parse one ``rknn3_model_test`` log into per-invocation timing blocks.

    The vendor binary prints (format strings confirmed offline in
    ``/usr/bin/rknn3_model_test``)::

        Running model N times...
        Loop 1 output[0] baseline checksum: 0x...
        loop 1: input sync X ms, run Y ms, output sync Z ms, total T ms
        ...
        All N loops completed successfully
        Average input sync time: ...
        Average model run time: ...
        Average output sync time: ...
        Average total time per loop: ...

    A log is expected to contain exactly one such block (one device call); a
    concatenation of several calls is flagged because it cannot carry per-call
    health gating.  Missing fields are *not* filled in.
    """
    out = {"blocks": [], "block_count": 0, "problems": [], "missing": [],
           "warnings": [],
           "non_finite_tokens": [m.group(0) for m in NONFINITE_RE.finditer(text)]}
    if out["non_finite_tokens"]:
        out["problems"].append(
            "non-finite timing token(s) in log: %s" % ", ".join(out["non_finite_tokens"]))

    starts = list(RUNNING_RE.finditer(text or ""))
    if not starts:
        out["missing"].append("no 'Running model N times' block in log")
        return out
    out["block_count"] = len(starts)
    if len(starts) > 1:
        out["problems"].append(
            "log contains %d 'Running model N times' blocks; a Stage-3 record must be "
            "one device call per log so health gating is per call" % len(starts))

    for pos, start in enumerate(starts):
        end = starts[pos + 1].start() if pos + 1 < len(starts) else len(text)
        body = text[start.end():end]
        declared = int(start.group(1))
        block = {
            "index": pos,
            "declared_loops": declared,
            "loops": [],
            "checksums": CHECKSUM_RE.findall(body),
            "completed": None,
            "averages_us": {},
        }
        if declared < 1:
            out["problems"].append("block %d declares loop count %d (< 1)" % (pos, declared))

        for m in TIMING_RE.finditer(body):
            block["loops"].append({
                "loop": int(m.group(1)),
                "input_sync_us": float(m.group(2)) * 1000.0,
                "run_us": float(m.group(3)) * 1000.0,
                "output_sync_us": float(m.group(4)) * 1000.0,
                "total_us": float(m.group(5)) * 1000.0,
            })

        if not block["loops"]:
            out["missing"].append("block %d has no parsable loop timing line" % pos)

        # every declared loop must be present exactly once, in range.
        # A *missing* loop line is missing evidence (INCONCLUSIVE); a duplicate or an
        # out-of-range index is an explicit contradiction (FAIL).
        indices = [lp["loop"] for lp in block["loops"]]
        if len(set(indices)) != len(indices):
            out["problems"].append("block %d has duplicate loop indices %s" % (pos, indices))
        missing_idx = sorted(set(range(1, declared + 1)) - set(indices))
        extra_idx = sorted(set(indices) - set(range(1, declared + 1)))
        if missing_idx:
            out["missing"].append(
                "block %d declares %d loop(s) but has no timing line for loop(s) %s"
                % (pos, declared, missing_idx))
        if extra_idx:
            out["problems"].append(
                "block %d has loop index(es) outside 1..%d: %s" % (pos, declared, extra_idx))
        if len(block["loops"]) < declared and not missing_idx and not extra_idx:
            out["missing"].append(
                "block %d declares %d loop(s) but parsed only %d timing line(s)"
                % (pos, declared, len(block["loops"])))
        elif len(block["loops"]) > declared and not missing_idx and not extra_idx:
            out["problems"].append(
                "block %d declares %d loop(s) but parsed %d timing line(s)"
                % (pos, declared, len(block["loops"])))

        failed = re.search(r"Run failed at loop\s+(\d+)", body)
        if failed:
            out["problems"].append(
                "block %d reports 'Run failed at loop %s'" % (pos, failed.group(1)))

        done = ALLDONE_RE.search(body)
        if done is None:
            out["missing"].append("block %d has no 'All N loops completed successfully'" % pos)
        else:
            block["completed"] = int(done.group(1))
            if block["completed"] != declared:
                out["problems"].append(
                    "block %d completion line says %d loop(s), header says %d"
                    % (pos, block["completed"], declared))

        for key, rx in AVERAGE_RES.items():
            m = rx.search(body)
            if m:
                block["averages_us"][key] = float(m.group(1)) * 1000.0
        if block["loops"]:
            for key in ("input_sync_us", "run_us", "output_sync_us", "total_us"):
                if key not in block["averages_us"]:
                    out["warnings"].append(
                        "block %d has no 'Average ...' line for %s (cross-check "
                        "skipped)" % (pos, key))
                    continue
                calc = statistics.fmean(lp[key] for lp in block["loops"])
                delta = abs(block["averages_us"][key] - calc)
                block.setdefault("average_consistency_us", {})[key] = delta
                # values are rounded to 1 us and the average to 1 us; >5 us is
                # suspicious, >50 us (or >10%) means the log is internally
                # inconsistent (mixed/stale block).
                if delta > max(50.0, 0.10 * max(calc, 1.0)):
                    out["problems"].append(
                        "block %d average %s=%.1fus disagrees with parsed mean %.1fus"
                        % (pos, key, block["averages_us"][key], calc))

            for lp in block["loops"]:
                if lp["run_us"] <= 0.0:
                    out["problems"].append(
                        "block %d loop %d has non-positive run_us=%.3f"
                        % (pos, lp["loop"], lp["run_us"]))
                if lp["total_us"] <= 0.0:
                    out["problems"].append(
                        "block %d loop %d has non-positive total_us=%.3f"
                        % (pos, lp["loop"], lp["total_us"]))
                if lp["total_us"] + 1.0 < lp["run_us"]:
                    out["problems"].append(
                        "block %d loop %d total_us=%.1f < run_us=%.1f"
                        % (pos, lp["loop"], lp["total_us"], lp["run_us"]))
                comp = lp["input_sync_us"] + lp["run_us"] + lp["output_sync_us"]
                if abs(lp["total_us"] - comp) > max(20.0, 0.20 * max(lp["total_us"], 1.0)):
                    block.setdefault("component_warnings", []).append(
                        "loop %d total %.1fus != input+run+output %.1fus"
                        % (lp["loop"], lp["total_us"], comp))
        out["blocks"].append(block)
    return out


def parse_timing_log(path: Path) -> dict:
    try:
        text = Path(path).read_text(errors="replace")
    except OSError as exc:
        return {"blocks": [], "block_count": 0, "problems": [], "warnings": [],
                "missing": ["cannot read log %s: %s" % (path, exc)],
                "non_finite_tokens": []}
    out = parse_timing_log_text(text)
    out["text_sha256"] = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    return out


# --------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------
def summarize(values) -> dict:
    """Mean/variance over *per-invocation* means; never silently drops samples."""
    vals = [float(v) for v in values]
    n = len(vals)
    out = {"n": n, "values_us": [_r(v) for v in vals],
           "mean_us": None, "variance_us2": None, "variance_kind": "sample",
           "stdev_us": None, "cv": None, "stderr_us": None,
           "min_us": None, "max_us": None}
    if n == 0:
        return out
    mean = statistics.fmean(vals)
    out["mean_us"] = _r(mean)
    out["min_us"] = _r(min(vals))
    out["max_us"] = _r(max(vals))
    if n >= 2:
        var = statistics.variance(vals)
        sd = math.sqrt(var)
        out["variance_us2"] = _r(var)
        out["stdev_us"] = _r(sd)
        out["stderr_us"] = _r(sd / math.sqrt(n))
        out["cv"] = _r(sd / mean) if mean > 0 else None
    else:
        out["variance_kind"] = "undefined (n=1)"
    return out


def _invocation_mean(entry: dict, metric: str):
    """Mean of the per-loop samples of one archived invocation (None if unusable)."""
    blocks = (entry.get("timing") or {}).get("blocks") or []
    if not blocks:
        return None
    loops = blocks[0].get("loops") or []
    if not loops:
        return None
    vals = [lp["%s_us" % metric] for lp in loops]
    if not vals or any(not math.isfinite(v) for v in vals):
        return None
    return statistics.fmean(vals)


# --------------------------------------------------------------------------------------
# per-record evidence gate
# --------------------------------------------------------------------------------------
def _health_block(rec: dict, side: str, oracle: str, record_dir: Path,
                  manifest_dir: Path) -> dict:
    """Return {"missing": [...], "problems": [...], "log_mtime": datetime|None}."""
    h = rec.get(side)
    res = {"missing": [], "problems": [], "log_mtime": None, "checksum": None}
    if not isinstance(h, dict):
        res["missing"].append("run record.%s missing/not an object" % side)
        return res
    ok = h.get("ok", "__missing__")
    if ok == "__missing__":
        res["missing"].append("%s.ok missing" % side)
    elif ok is not True:
        res["problems"].append("%s.ok=%r" % (side, ok))
    chk = h.get("checksum", "__missing__")
    if chk == "__missing__":
        res["missing"].append("%s.checksum missing" % side)
    else:
        res["checksum"] = str(chk)
        if str(chk).lower() != str(oracle).lower():
            res["problems"].append("%s.checksum=%r != frozen oracle %r" % (side, chk, oracle))
    exit_code = h.get("exit_code", "__missing__")
    if exit_code == "__missing__":
        res["missing"].append("%s.exit_code missing" % side)
    elif not isinstance(exit_code, int) or isinstance(exit_code, bool):
        res["problems"].append("%s.exit_code has invalid type %s"
                               % (side, type(exit_code).__name__))
    elif exit_code != 0:
        res["problems"].append("%s.exit_code=%r" % (side, exit_code))

    hlog = h.get("log", "__missing__")
    if hlog == "__missing__":
        res["missing"].append("%s.log path missing (cannot bind health to a device call)"
                              % side)
        return res
    hp = _resolve(hlog, record_dir, manifest_dir)
    if not hp.exists():
        res["missing"].append("%s.log file missing: %s" % (side, hp))
        return res
    try:
        text = hp.read_text(errors="replace")
    except OSError as exc:
        res["missing"].append("%s.log unreadable: %s" % (side, exc))
        return res
    checks = CHECKSUM_RE.findall(text)
    if not checks:
        res["missing"].append("%s.log has no 'baseline checksum' line" % side)
    elif str(checks[0]).lower() != str(oracle).lower():
        res["problems"].append("%s.log checksum=%r != frozen oracle %r"
                               % (side, checks[0], oracle))
    res["log_mtime"] = _mtime_local(hp)
    return res


def check_record(entry: dict, role: str, prereg: dict, base_dir: Path,
                 manifest_dir: Path) -> dict:
    """Gate one archived invocation: log parse, run record, health and serial order."""
    eid = str(entry.get("id") or "<unnamed>")
    core_mask = entry.get("core_mask")
    out = {
        "id": eid, "role": role, "workload": entry.get("workload"),
        "core_mask": core_mask,
        "log": None, "log_sha256": None,
        "record": None, "record_sha256": None,
        "fresh": {"ok": None, "fresh_after_local": prereg.get("fresh_after_local"),
                  "log_mtime_local": None, "record_mtime_local": None,
                  "health_before_mtime_local": None, "health_after_mtime_local": None},
        "health": {"oracle": prereg.get("health_oracle"),
                   "health_before": None, "health_after": None,
                   "serial_order_ok": None},
        "run_gate": {"exit_code": None, "completed": None, "checksum": None,
                     "verdict": None},
        "timing": None,
        "status": None, "problems": [], "missing": [],
    }
    problems, missing = out["problems"], out["missing"]

    # --- structural mask check (C-181: npu=1 -> popcount 1, npu=2 -> popcount 2) ----
    bits = _popcount(core_mask)
    if bits is None:
        missing.append("core_mask missing/invalid: %r" % (core_mask,))
    elif role == "single" and bits != 1:
        problems.append("single-task baseline core_mask=%r selects %d core(s); the "
                        "single-task carrier must select exactly one" % (core_mask, bits))
    elif role == "dual" and bits != 2:
        problems.append("dual-task core_mask=%r selects %d core(s); the dual carrier "
                        "must select two" % (core_mask, bits))

    # --- log -----------------------------------------------------------------------
    log_path = entry.get("log")
    if not log_path:
        missing.append("log path missing")
        log_path = None
    else:
        lp = _resolve(log_path, base_dir, manifest_dir)
        out["log"] = str(lp)
        if not lp.exists():
            missing.append("log file missing: %s" % lp)
            log_path = None
        else:
            out["log_sha256"] = sha256_file(lp)
            out["fresh"]["log_mtime_local"] = _iso_mtime(lp)
            parsed = parse_timing_log(lp)
            out["timing"] = parsed
            problems.extend(parsed.get("problems", []))
            missing.extend(parsed.get("missing", []))
            # a single Stage-3 record must be exactly one device call
            if parsed.get("block_count", 0) == 0:
                pass  # already reported
            elif parsed.get("block_count") == 1:
                block = parsed["blocks"][0]
                if prereg.get("loop_count") is not None:
                    if block.get("declared_loops") != prereg["loop_count"]:
                        problems.append(
                            "loop_count=%d in log != frozen loop_count=%d"
                            % (block.get("declared_loops"), prereg["loop_count"]))
                    if block.get("completed") is not None \
                            and block.get("completed") != prereg["loop_count"]:
                        problems.append(
                            "completed loop count %d != frozen loop_count=%d"
                            % (block.get("completed"), prereg["loop_count"]))
                if not block.get("checksums"):
                    missing.append("no baseline checksum line in run log (completion "
                                   "cannot be bound)")

    # --- run record ----------------------------------------------------------------
    rec_path = entry.get("record")
    rec = None
    if not rec_path:
        missing.append("run record path missing (health evidence cannot be bound)")
        record_dir = base_dir
    else:
        rp = _resolve(rec_path, base_dir, manifest_dir)
        out["record"] = str(rp)
        record_dir = rp.parent
        if not rp.exists():
            missing.append("run record missing: %s" % rp)
        else:
            out["record_sha256"] = sha256_file(rp)
            out["fresh"]["record_mtime_local"] = _iso_mtime(rp)
            try:
                rec = json.loads(rp.read_text())
                if not isinstance(rec, dict):
                    raise ValueError("record root is not an object")
            except Exception as exc:  # noqa: BLE001 - reported as evidence, not raised
                problems.append("cannot parse run record: %s" % exc)
                rec = None

    if isinstance(rec, dict):
        # record must point at the same log, otherwise the timing sample and the
        # health evidence belong to different device calls
        rec_log = rec.get("log")
        if rec_log:
            rlp = _resolve(rec_log, record_dir, manifest_dir)
            if out["log"] is None or (rlp.name != Path(out["log"]).name):
                problems.append("run record.log=%r does not match parsed log %r"
                                % (str(rec_log), out["log"]))
        # exit code / completion / checksum
        rc = rec.get("rc", rec.get("exit_code", "__missing__"))
        if rc == "__missing__":
            missing.append("run record.rc/exit_code missing")
        elif not isinstance(rc, int) or isinstance(rc, bool):
            problems.append("run record exit code has invalid type %s"
                            % type(rc).__name__)
        elif rc != 0:
            problems.append("run record exit code rc=%r" % rc)
        out["run_gate"]["exit_code"] = rc if rc != "__missing__" else None

        completed = rec.get("completed", "__missing__")
        if completed != "__missing__":
            if not isinstance(completed, bool):
                problems.append("run record.completed has invalid type %s"
                                % type(completed).__name__)
            elif completed is not True:
                problems.append("run record.completed=%r" % completed)
            out["run_gate"]["completed"] = completed
        checksum = rec.get("record_checksum", rec.get("checksum"))
        if not checksum:
            missing.append("run record has no record_checksum/checksum (completion "
                           "cannot be bound)")
        out["run_gate"]["checksum"] = checksum
        if "verdict" in rec:
            out["run_gate"]["verdict"] = rec.get("verdict")
        if rec.get("core_mask") is not None:
            if str(rec.get("core_mask")).lower() != str(core_mask).lower():
                problems.append("run record.core_mask=%r != manifest core_mask=%r"
                                % (rec.get("core_mask"), core_mask))
        # health before/after, each bound to its own on-disk health log
        oracle = prereg.get("health_oracle")
        if not oracle:
            missing.append("health_oracle not frozen; health cannot be verified")
        else:
            for side in ("health_before", "health_after"):
                hres = _health_block(rec, side, str(oracle), record_dir,
                                     manifest_dir)
                missing.extend(hres["missing"])
                problems.extend(hres["problems"])
                out["health"][side] = {"checksum": hres["checksum"],
                                       "log_mtime_local":
                                           None if hres["log_mtime"] is None
                                           else hres["log_mtime"].isoformat()}
                out["fresh"]["%s_mtime_local" % side] = out["health"][side][
                    "log_mtime_local"]
        # serial order: health_before <= run log <= health_after <= record
        hb = out["fresh"]["health_before_mtime_local"]
        hl = out["fresh"]["log_mtime_local"]
        ha = out["fresh"]["health_after_mtime_local"]
        rr = out["fresh"]["record_mtime_local"]
        order_ok = None
        if all(x is not None for x in (hb, hl, ha, rr)):
            def _ts(x):
                return datetime.fromisoformat(x).timestamp()
            order_ok = True
            if _ts(hb) > _ts(hl) + SERIAL_SLACK_S:
                order_ok = False
                problems.append("health_before log was written after the run log "
                                "(instants: %s > %s)" % (hb, hl))
            if _ts(hl) > _ts(ha) + SERIAL_SLACK_S:
                order_ok = False
                problems.append("health_after log predates the run log (%s < %s)"
                                % (ha, hl))
            if _ts(ha) > _ts(rr) + SERIAL_SLACK_S:
                order_ok = False
                problems.append("run record predates health_after (%s < %s)" % (rr, ha))
        out["health"]["serial_order_ok"] = order_ok
        if order_ok is False:
            pass  # already appended
        elif order_ok is None:
            missing.append("serial health ordering not verifiable (missing mtime)")

    # --- freshness against the frozen window ---------------------------------------
    cut_text = prereg.get("fresh_after_local")
    cut = None
    if cut_text:
        try:
            cut = _parse_local(cut_text)
        except ValueError as exc:
            problems.append("preregistration.fresh_after_local invalid: %s" % exc)
    else:
        missing.append("fresh_after_local not frozen; artifact freshness unverifiable")
    fresh_ok = None
    if cut is not None:
        fresh_ok = True
        for label in ("log", "record", "health_before", "health_after"):
            mt = out["fresh"].get("%s_mtime_local" % label)
            if mt is None:
                continue
            if datetime.fromisoformat(mt).timestamp() + SERIAL_SLACK_S < cut.timestamp():
                fresh_ok = False
                problems.append("%s artifact is stale (mtime %s < frozen "
                                "fresh_after_local %s)" % (label, mt, cut_text))
    out["fresh"]["ok"] = fresh_ok

    if problems:
        out["status"] = "invalid"
    elif missing:
        out["status"] = "incomplete"
    else:
        out["status"] = "ok"
    return out


# --------------------------------------------------------------------------------------
# manifest validation
# --------------------------------------------------------------------------------------
def validate_prereg(prereg) -> tuple[list, list]:
    missing, problems = [], []
    if not isinstance(prereg, dict):
        return ["preregistration block missing"], ["preregistration is not an object"]
    for key in PREREG_KEYS:
        if key not in prereg:
            missing.append("preregistration.%s missing" % key)

    def _num(key, lo=None, hi=None, integer=False):
        if key not in prereg:
            return
        v = prereg[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            problems.append("preregistration.%s has invalid type %s"
                            % (key, type(v).__name__))
            return
        if integer and (not isinstance(v, int) or isinstance(v, bool)):
            problems.append("preregistration.%s must be an integer" % key)
            return
        if not math.isfinite(float(v)):
            problems.append("preregistration.%s is not finite" % key)
            return
        if lo is not None and v < lo:
            problems.append("preregistration.%s=%r < %r" % (key, v, lo))
        if hi is not None and v > hi:
            problems.append("preregistration.%s=%r > %r" % (key, v, hi))

    if "metric" in prereg and prereg["metric"] not in METRICS:
        problems.append("preregistration.metric=%r not in %s"
                        % (prereg["metric"], list(METRICS)))
    _num("loop_count", lo=1, integer=True)
    _num("min_repeats", lo=2, integer=True)
    _num("max_cv", lo=0.0, hi=1.0)
    _num("ci_k", lo=0.0)
    _num("parallel_max_factor", lo=1.0)
    _num("parallel_sum_factor", lo=0.0, hi=1.0)
    _num("sequential_min_factor", lo=0.0, hi=2.0)
    _num("min_sum_over_max", lo=1.0)
    if "require_distinct_masks" in prereg \
            and not isinstance(prereg["require_distinct_masks"], bool):
        problems.append("preregistration.require_distinct_masks must be a boolean")
    oracle = prereg.get("health_oracle")
    if oracle is not None and not re.fullmatch(r"0x[0-9a-fA-F]{1,16}", str(oracle)):
        problems.append("preregistration.health_oracle=%r is not a hex 0x... value"
                        % (oracle,))
    fresh = prereg.get("fresh_after_local")
    if fresh is not None:
        try:
            _parse_local(fresh)
        except ValueError as exc:
            problems.append("preregistration.fresh_after_local invalid: %s" % exc)

    # the two classes must be mutually exclusive for every admissible sum/max, or
    # the pre-registered criteria could "prove" both at once.
    try:
        pmax = float(prereg["parallel_max_factor"])
        psum = float(prereg["parallel_sum_factor"])
        seq = float(prereg["sequential_min_factor"])
        smin = float(prereg["min_sum_over_max"])
    except (KeyError, TypeError, ValueError):
        pass
    else:
        if psum >= seq:
            problems.append(
                "preregistration is not decidable: parallel_sum_factor=%.3f must be "
                "< sequential_min_factor=%.3f" % (psum, seq))
        if pmax >= seq * smin:
            problems.append(
                "preregistration is not decidable: parallel_max_factor=%.3f must be "
                "< sequential_min_factor*min_sum_over_max=%.3f; raise "
                "min_sum_over_max or tighten the factors" % (pmax, seq * smin))
    return missing, problems


def _validate_manifest(manifest) -> tuple[list, list]:
    missing, problems = [], []
    if not isinstance(manifest, dict):
        return ["manifest root must be a JSON object"], []
    if manifest.get("schema") != SCHEMA_INPUT:
        problems.append("manifest.schema=%r != %r"
                        % (manifest.get("schema"), SCHEMA_INPUT))
    pairing = manifest.get("pairing")
    if pairing is None:
        missing.append("manifest.pairing missing")
    elif pairing not in PAIRINGS:
        problems.append("manifest.pairing=%r not in %s" % (pairing, list(PAIRINGS)))
    singles = manifest.get("single_task_baselines")
    if not isinstance(singles, list):
        missing.append("manifest.single_task_baselines missing/not a list")
        singles = []
    elif len(singles) < 2:
        missing.append("at least two single-task baselines are required (core0/core1 "
                       "or one Task under two masks); got %d" % len(singles))
    duals = manifest.get("dual_task")
    if not isinstance(duals, list):
        missing.append("manifest.dual_task missing/not a list")
        duals = []
    elif not duals:
        missing.append("at least one dual-task result record is required")
    stress = 0
    _pre = manifest.get("preregistration")
    if isinstance(_pre, dict):
        try:
            stress = int(_pre.get("min_repeats") or 0)
        except (TypeError, ValueError):
            stress = 0
    for entry in list(singles) + list(duals):
        if not isinstance(entry, dict):
            problems.append("manifest entry is not an object: %r" % (entry,))
            continue
        if not entry.get("id"):
            missing.append("manifest entry without id: %r" % (entry,))
    # repeat-count gate (per configuration, not per manifest)
    if isinstance(pairing, str) and pairing in PAIRINGS and stress:
        if pairing == "same_workload_two_masks":
            same = [e for e in singles if isinstance(e, dict)]
            per_mask = {}
            for e in same:
                per_mask.setdefault(str(e.get("core_mask")), []).append(e)
            for mask, es in sorted(per_mask.items()):
                if len(es) < stress:
                    missing.append("single-task baseline mask %s has %d invocation(s) "
                                   "< frozen min_repeats=%d" % (mask, len(es), stress))
            if len(per_mask) != 2:
                problems.append("same_workload_two_masks needs exactly two distinct "
                                "core masks, got %s" % sorted(per_mask))
        else:
            per_work = {}
            for e in singles:
                if isinstance(e, dict):
                    if not e.get("workload"):
                        missing.append("single-task entry %r has no workload id"
                                       % (e.get("id"),))
                        continue
                    per_work.setdefault(str(e.get("workload")), []).append(e)
            if len(per_work) != 2:
                problems.append("two_workloads needs exactly two single-task workloads, "
                                "got %s" % sorted(per_work))
            for wl, es in sorted(per_work.items()):
                if len(es) < stress:
                    missing.append("single-task workload %s has %d invocation(s) < "
                                   "frozen min_repeats=%d" % (wl, len(es), stress))
                masks = {str(e.get("core_mask")) for e in es}
                if len(masks) != 1:
                    problems.append("single-task workload %s mixes core masks %s"
                                    % (wl, sorted(masks)))
            if len(per_work) == 2 and _pre.get("require_distinct_masks", True):
                masks = [{str(e.get("core_mask")) for e in es} for es in per_work.values()]
                if len(masks) == 2 and masks[0] == masks[1]:
                    problems.append("two single-task workloads use the same core mask "
                                    "%s; Stage 3 needs core0/core1 (0x1 vs 0x2)"
                                    % sorted(masks[0]))
        if len(duals) < stress:
            missing.append("dual-task records: %d invocation(s) < frozen min_repeats=%d"
                           % (len(duals), stress))
        dual_masks = {str(e.get("core_mask")) for e in duals if isinstance(e, dict)}
        if len(dual_masks) > 1:
            problems.append("dual-task records mix core masks %s" % sorted(dual_masks))
    return missing, problems


# --------------------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------------------
def _metric_block(metric, single_groups, dual_means, prereg, *, same_workload=False):
    """Compute expected max/sum and ratios for one metric ("run" or "total").

    ``same_workload`` means both single-task baselines measure the same workload
    under two masks, so there is one pooled workload mean and the two-Task
    expectation is ``max = mean``, ``sum = 2 * mean``.  Otherwise each baseline is
    its own workload and ``max``/``sum`` are taken over the per-workload means.
    """
    means = {name: statistics.fmean(vals) for name, vals in single_groups.items() if vals}
    out = {"metric": metric, "single_workload_means_us": {},
           "expected_max_us": None, "expected_sum_us": None, "sum_over_max": None,
           "workload_balance": None,
           "dual_mean_us": None, "dual_ci_us": None,
           "dual_to_max_ratio": None, "dual_to_max_ratio_ci": None,
           "dual_to_sum_ratio": None, "dual_to_sum_ratio_ci": None,
           "tolerance": dict(prereg)}
    if not means or not dual_means:
        return out
    out["single_workload_means_us"] = {k: _r(v) for k, v in means.items()}
    if same_workload:
        emax = statistics.fmean(list(means.values()))
        esum = 2.0 * emax
    else:
        emax = max(means.values())
        esum = sum(means.values())
    out["expected_max_us"] = _r(emax)
    out["expected_sum_us"] = _r(esum)
    if emax > 0:
        out["sum_over_max"] = _r(esum / emax)
        out["workload_balance"] = _r(min(means.values()) / emax)
    dual_mean = statistics.fmean(dual_means)
    dual_sd = statistics.stdev(dual_means) if len(dual_means) >= 2 else None
    se = (dual_sd / math.sqrt(len(dual_means))) if dual_sd is not None else None
    k = float(prereg.get("ci_k") or 0.0)
    lo = hi = dual_mean
    if se is not None:
        lo, hi = dual_mean - k * se, dual_mean + k * se
    out["dual_mean_us"] = _r(dual_mean)
    out["dual_ci_us"] = [_r(lo), _r(hi)]
    if emax > 0 and esum > 0:
        out["dual_to_max_ratio"] = _r(dual_mean / emax)
        out["dual_to_max_ratio_ci"] = [_r(lo / emax), _r(hi / emax)]
        out["dual_to_sum_ratio"] = _r(dual_mean / esum)
        out["dual_to_sum_ratio_ci"] = [_r(lo / esum), _r(hi / esum)]
    return out


def analyze(manifest: dict, *, manifest_path: Path | None = None,
            base_dir: Path | None = None) -> dict:
    """Run the offline differential analysis and return the JSON record."""
    manifest_dir = Path(base_dir) if base_dir else (
        manifest_path.parent if manifest_path else Path.cwd())
    out = {
        "schema": SCHEMA_OUTPUT,
        "generated_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "manifest": {"path": None if manifest_path is None else str(manifest_path),
                     "sha256": (sha256_file(manifest_path)
                                if manifest_path is not None and manifest_path.exists()
                                else None)},
        "experiment": manifest.get("experiment") if isinstance(manifest, dict) else None,
        "scope": {
            "offline_only": True,
            "device_calls": 0,
            "proves": "a pre-registered host-visible run-time differential between one "
                      "and two Tasks, under the frozen health/serial gate",
            "does_not_prove": [
                "physical core assignment or core identity",
                "per-task completion / dependency merge",
                "per-task profiler attribution",
                "numeric attribution (Stage 2 must PASS separately)",
                "M2/M3 acceptance",
            ],
        },
        "inputs_sha256": {},
        "preregistration": manifest.get("preregistration")
                           if isinstance(manifest, dict) else None,
        "evidence_status": "INCONCLUSIVE",
        "evidence_problems": [],
        "evidence_missing": [],
        "records": [],
        "runs": [],
        "single_task": {},
        "dual_task": {},
        "expectation": {},
        "decision": {"parallel_support": False, "sequential_compatible": False,
                     "inconclusive": True, "class": "INCONCLUSIVE", "reasons": []},
        "stage2_numeric_gate": {"present": False, "pass": False, "status": None},
        "stage3": {"status": "INCONCLUSIVE", "timing_class": "INCONCLUSIVE",
                   "multicore_proof": False, "requires_stage2_numeric": True,
                   "limits": []},
        "status_reasons": [],
    }
    problems = out["evidence_problems"]
    missing = out["evidence_missing"]

    if not isinstance(manifest, dict):
        missing.append("manifest root must be a JSON object")
        out["status_reasons"].append("manifest unreadable")
        return out

    man_missing, man_problems = _validate_manifest(manifest)
    missing.extend(man_missing)
    problems.extend(man_problems)

    prereg = manifest.get("preregistration")
    pre_missing, pre_problems = validate_prereg(prereg)
    missing.extend(pre_missing)
    problems.extend(pre_problems)
    if not isinstance(prereg, dict):
        prereg = {}

    # --- Stage-2 numeric gate (a timing result alone can never be a proof) ----------
    stage2 = manifest.get("stage2_numeric")
    gate = out["stage2_numeric_gate"]
    if not isinstance(stage2, dict):
        gate["missing"] = ["stage2_numeric gate missing; timing alone cannot be a "
                           "multi-core proof"]
    else:
        gate["present"] = True
        gate["status"] = stage2.get("status")
        gate["pass"] = stage2.get("status") == "PASS"
        rec_ref = stage2.get("record")
        if not (isinstance(rec_ref, dict) and rec_ref.get("path")):
            gate.setdefault("missing", []).append(
                "stage2_numeric.record artifact missing; a typed status field alone "
                "is not a Stage-2 numeric attribution gate")
            gate["pass"] = False
        if isinstance(rec_ref, dict) and rec_ref.get("path"):
            sp = _resolve(rec_ref["path"], manifest_dir)
            if not sp.exists():
                gate.setdefault("missing", []).append(
                    "stage2_numeric.record missing: %s" % sp)
                gate["pass"] = False
            else:
                digest = sha256_file(sp)
                gate["record"] = str(sp)
                gate["record_sha256"] = digest
                if rec_ref.get("sha256") and rec_ref["sha256"] != digest:
                    problems.append("stage2_numeric.record hash mismatch: %s != %s"
                                    % (digest, rec_ref["sha256"]))
                    gate["pass"] = False
                # the gate must be backed by an artifact that itself says PASS --
                # "status": "PASS" typed into the timing manifest is not evidence.
                try:
                    s2rec = json.loads(sp.read_text())
                except Exception as exc:  # noqa: BLE001 - reported as missing evidence
                    gate.setdefault("missing", []).append(
                        "stage2_numeric.record unreadable: %s" % exc)
                    gate["pass"] = False
                else:
                    if not isinstance(s2rec, dict):
                        gate.setdefault("missing", []).append(
                            "stage2_numeric.record root is not an object")
                        gate["pass"] = False
                    else:
                        observed = (s2rec.get("status") or s2rec.get("verdict")
                                    or s2rec.get("m1_verdict"))
                        gate["record_status"] = observed
                        if observed is None:
                            gate.setdefault("missing", []).append(
                                "stage2_numeric.record has no status/verdict field")
                            gate["pass"] = False
                        elif str(observed).upper() != "PASS":
                            gate["pass"] = False

    # --- per-invocation evidence ----------------------------------------------------
    singles = manifest.get("single_task_baselines") or []
    duals = manifest.get("dual_task") or []
    for entry in singles:
        if isinstance(entry, dict):
            out["records"].append(check_record(entry, "single", prereg,
                                               manifest_dir, manifest_dir))
    for entry in duals:
        if isinstance(entry, dict):
            out["records"].append(check_record(entry, "dual", prereg,
                                               manifest_dir, manifest_dir))

    for rec in out["records"]:
        problems.extend("%s: %s" % (rec["id"], p) for p in rec["problems"])
        missing.extend("%s: %s" % (rec["id"], m) for m in rec["missing"])
        if rec.get("log_sha256"):
            out["inputs_sha256"][rec["log"]] = rec["log_sha256"]
        if rec.get("record_sha256"):
            out["inputs_sha256"][rec["record"]] = rec["record_sha256"]
        timing = rec.get("timing") or {}
        for block in timing.get("blocks", []):
            for lp in block.get("loops", []):
                out["runs"].append({
                    "record_id": rec["id"], "role": rec["role"],
                    "workload": rec.get("workload"),
                    "core_mask": rec.get("core_mask"),
                    "loop": lp["loop"],
                    "input_sync_us": _r(lp["input_sync_us"]),
                    "run_us": _r(lp["run_us"]),
                    "output_sync_us": _r(lp["output_sync_us"]),
                    "total_us": _r(lp["total_us"]),
                })

    # --- aggregate evidence status --------------------------------------------------
    if problems:
        out["evidence_status"] = "FAIL"
    elif missing:
        out["evidence_status"] = "INCONCLUSIVE"
    else:
        out["evidence_status"] = "PASS"

    # --- group statistics (invocation means; loops stay visible in runs[]) ----------
    ok_singles = [r for r in out["records"]
                  if r["role"] == "single" and r["status"] == "ok"]
    ok_duals = [r for r in out["records"]
                if r["role"] == "dual" and r["status"] == "ok"]
    pairing = manifest.get("pairing")
    per_metric_groups = {}
    for metric in METRICS:
        groups = {}
        if pairing == "same_workload_two_masks":
            vals = [v for v in (_invocation_mean(r, metric) for r in ok_singles)
                    if v is not None]
            groups["same"] = vals
        else:
            for rec in ok_singles:
                wl = str(rec.get("workload"))
                v = _invocation_mean(rec, metric)
                if v is not None:
                    groups.setdefault(wl, []).append(v)
        per_metric_groups[metric] = groups

    baseline_rows = []
    for r in out["records"]:
        if r["role"] != "single":
            continue
        run_v = _invocation_mean(r, "run")
        total_v = _invocation_mean(r, "total")
        baseline_rows.append({
            "id": r["id"], "workload": r.get("workload"),
            "core_mask": r.get("core_mask"), "status": r["status"],
            "invocation_mean_run_us": _r(run_v),
            "invocation_mean_total_us": _r(total_v),
            "run": summarize([run_v] if run_v is not None else []),
            "total": summarize([total_v] if total_v is not None else []),
        })
    out["single_task"] = {
        "pairing": pairing,
        "baselines": baseline_rows,
        "workloads": {},
        "mask_control": None,
    }
    for metric in METRICS:
        # pooled per-workload stats over invocation means
        out["single_task"]["workloads"].setdefault(metric, {})
        for wl, vals in per_metric_groups[metric].items():
            out["single_task"]["workloads"][metric][wl] = summarize(vals)
        if pairing == "same_workload_two_masks":
            per_mask = {}
            for rec in ok_singles:
                v = _invocation_mean(rec, metric)
                if v is not None:
                    per_mask.setdefault(str(rec.get("core_mask")), []).append(v)
            if metric == prereg.get("metric"):
                means = {k: statistics.fmean(v) for k, v in per_mask.items() if v}
                control = {"metric": metric,
                           "per_mask_mean_us": {k: _r(v) for k, v in means.items()},
                           "distinct_masks": sorted(means)}
                if len(means) == 2:
                    lo, hi = min(means.values()), max(means.values())
                    control["max_over_min"] = _r(hi / lo) if lo > 0 else None
                out["single_task"]["mask_control"] = control

    dual_means = {}
    out["dual_task"] = {"records": [r["id"] for r in ok_duals]}
    for metric in METRICS:
        vals = [v for v in (_invocation_mean(r, metric) for r in ok_duals) if v is not None]
        dual_means[metric] = vals
        out["dual_task"][metric] = summarize(vals)

    # --- expected max/sum and ratios -------------------------------------------------
    for metric in METRICS:
        out["expectation"][metric] = _metric_block(
            metric, per_metric_groups[metric], dual_means[metric], prereg,
            same_workload=(pairing == "same_workload_two_masks"))

    # --- decision ------------------------------------------------------------------
    decision = out["decision"]
    reasons = decision["reasons"]
    metric = prereg.get("metric")
    metrics_to_check = [metric] if metric in METRICS else []
    stage3 = out["stage3"]

    def _inconclusive(reason):
        reasons.append(reason)
        decision.update({"parallel_support": False, "sequential_compatible": False,
                         "inconclusive": True, "class": "INCONCLUSIVE"})

    if out["evidence_status"] != "PASS":
        _inconclusive("evidence_status=%s: timing evidence is not usable"
                      % out["evidence_status"])
    elif not metrics_to_check:
        _inconclusive("preregistration.metric missing/invalid")
    elif not per_metric_groups[metric] or not dual_means[metric]:
        _inconclusive("no usable single-task or dual-task samples for metric %r" % metric)
    else:
        min_repeats = int(prereg.get("min_repeats") or 0)
        too_few = []
        if pairing == "same_workload_two_masks":
            if len(per_metric_groups[metric].get("same", [])) < min_repeats:
                too_few.append("same-workload baseline")
        else:
            for wl, vals in per_metric_groups[metric].items():
                if len(vals) < min_repeats:
                    too_few.append("workload %s" % wl)
        if len(dual_means[metric]) < min_repeats:
            too_few.append("dual-task")
        if too_few:
            _inconclusive("repeat count below frozen min_repeats=%d for: %s"
                          % (min_repeats, ", ".join(too_few)))
        else:
            stats = {wl: summarize(vals)
                     for wl, vals in per_metric_groups[metric].items()}
            noisy = {wl: st["cv"] for wl, st in stats.items()
                     if st["cv"] is None or st["cv"] > prereg["max_cv"]}
            dual_stats = summarize(dual_means[metric])
            if dual_stats["cv"] is None or dual_stats["cv"] > prereg["max_cv"]:
                noisy["dual-task"] = dual_stats["cv"]
            if noisy:
                _inconclusive("repeat CV exceeds frozen max_cv=%s: %s"
                              % (prereg["max_cv"], noisy))
            else:
                blk = out["expectation"][metric]
                emax, esum = blk["expected_max_us"], blk["expected_sum_us"]
                lo, hi = blk["dual_ci_us"]
                if not emax or not esum or emax <= 0 or esum <= 0:
                    _inconclusive("expected max/sum is zero or undefined")
                elif blk["sum_over_max"] is None \
                        or blk["sum_over_max"] < prereg["min_sum_over_max"]:
                    _inconclusive(
                        "discriminating power too low: expected sum/max=%.3f < frozen "
                        "min_sum_over_max=%.3f (workloads are too unbalanced to tell "
                        "max from sum)" % (blk["sum_over_max"] or 0.0,
                                           prereg["min_sum_over_max"]))
                else:
                    upper_max = hi / emax
                    upper_sum = hi / esum
                    lower_sum = lo / esum
                    para = (upper_max <= prereg["parallel_max_factor"]
                            and upper_sum <= prereg["parallel_sum_factor"])
                    seq = lower_sum >= prereg["sequential_min_factor"]
                    decision["observed"] = {
                        "upper_dual_to_max": _r(upper_max),
                        "upper_dual_to_sum": _r(upper_sum),
                        "lower_dual_to_sum": _r(lower_sum),
                        "parallel_max_factor": prereg["parallel_max_factor"],
                        "parallel_sum_factor": prereg["parallel_sum_factor"],
                        "sequential_min_factor": prereg["sequential_min_factor"],
                    }
                    if para and not seq:
                        decision.update({"parallel_support": True,
                                         "sequential_compatible": False,
                                         "inconclusive": False,
                                         "class": "PARALLEL_SUPPORT"})
                        reasons.append(
                            "dual %.1fus is within %.2fx of expected max %.1fus and "
                            "below %.2fx of expected sum %.1fus"
                            % (blk["dual_mean_us"], prereg["parallel_max_factor"],
                               emax, prereg["parallel_sum_factor"], esum))
                    elif seq and not para:
                        decision.update({"parallel_support": False,
                                         "sequential_compatible": True,
                                         "inconclusive": False,
                                         "class": "SEQUENTIAL_COMPATIBLE"})
                        reasons.append(
                            "dual %.1fus is not below %.2fx of expected sum %.1fus; a "
                            "single Core running both Tasks back to back is compatible"
                            % (blk["dual_mean_us"], prereg["sequential_min_factor"], esum))
                    else:  # both or neither
                        _inconclusive(
                            "pre-registered factors do not classify this sample "
                            "(parallel=%s, sequential=%s)" % (para, seq))

    # same-workload mask control: the two single-core masks must measure the same
    # workload comparably, otherwise max/sum is not a meaningful expectation.
    if out["evidence_status"] == "PASS" and pairing == "same_workload_two_masks" \
            and decision["class"] != "INCONCLUSIVE":
        ctl = out["single_task"].get("mask_control") or {}
        ratio = ctl.get("max_over_min")
        if ratio is None:
            _inconclusive("same-workload mask control not computable")
        elif ratio > prereg["parallel_max_factor"]:
            _inconclusive("single-task masks disagree: max/min mean=%.3f > %.3f; the "
                          "single-task baseline is not stable across masks"
                          % (ratio, prereg["parallel_max_factor"]))

    # --- Stage-3 gating: timing alone is never a multi-core proof -------------------
    gate_pass = bool(gate.get("pass"))
    timing_class = decision["class"]
    if out["evidence_status"] == "FAIL":
        stage3["status"] = "FAIL"
        out["status_reasons"].append("evidence contains explicit contradictions")
    elif timing_class == "PARALLEL_SUPPORT":
        if gate_pass:
            stage3["status"] = "PARALLEL_SUPPORT"
            out["status_reasons"].append(
                "timing differential supports non-sequential execution AND the frozen "
                "Stage-2 numeric attribution gate is PASS")
        else:
            stage3["status"] = "INCONCLUSIVE"
            out["status_reasons"].append(
                "timing differential supports parallel execution, but the Stage-2 "
                "numeric attribution gate is not PASS; timing alone cannot prove "
                "multi-core execution")
            for reason in gate.get("missing", []):
                out["status_reasons"].append("stage2 gate: %s" % reason)
            if gate.get("record_status") is not None \
                    and str(gate["record_status"]).upper() != "PASS":
                out["status_reasons"].append(
                    "stage2 gate: recorded status is %r, not PASS"
                    % (gate["record_status"],))
    elif timing_class == "SEQUENTIAL_COMPATIBLE":
        stage3["status"] = "SEQUENTIAL_COMPATIBLE"
        out["status_reasons"].append(
            "timing differential is compatible with one Core executing both Tasks "
            "sequentially; no multi-core claim is allowed")
    else:
        stage3["status"] = "INCONCLUSIVE"
        out["status_reasons"].append("timing differential is inconclusive")
    stage3["timing_class"] = timing_class
    stage3["multicore_proof"] = False
    stage3["limits"] = [
        "run_us is a host-visible per-loop aggregate; it cannot attribute time to a "
        "specific core or task",
        "input/output sync overhead is excluded by metric=run but the metric is still "
        "a whole-model number",
        "a PASS requires Stage-2 numeric attribution on the same frozen carrier; this "
        "tool only classifies the timing signal",
    ]
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Offline Stage-3 single/dual Task timing differential analyser "
                    "(never touches the device).")
    ap.add_argument("--manifest", required=True,
                    help="frozen rk1828-timing-diff-input/v1 manifest")
    ap.add_argument("--json-out", default="-",
                    help="output JSON path ('-' = stdout)")
    ap.add_argument("--pretty", action="store_true", help="indent the JSON output")
    a = ap.parse_args(argv)

    mpath = Path(a.manifest)
    if not mpath.exists():
        print("manifest not found: %s" % mpath, file=sys.stderr)
        return 4
    try:
        manifest = json.loads(mpath.read_text())
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print("cannot parse manifest: %s" % exc, file=sys.stderr)
        return 4
    try:
        rec = analyze(manifest, manifest_path=mpath.resolve(),
                      base_dir=mpath.resolve().parent)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print("analysis failed: %s" % exc, file=sys.stderr)
        return 4

    text = json.dumps(rec, indent=1 if a.pretty else None,
                      sort_keys=a.pretty) + "\n"
    if a.json_out in ("-", ""):
        sys.stdout.write(text)
    else:
        outp = Path(a.json_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(text)
        print(json.dumps({"json_out": str(outp),
                          "evidence_status": rec["evidence_status"],
                          "timing_class": rec["stage3"]["timing_class"],
                          "stage3_status": rec["stage3"]["status"],
                          "multicore_proof": rec["stage3"]["multicore_proof"]},
                         indent=1))
    return {"FAIL": 2, "INCONCLUSIVE": 3}.get(rec["stage3"]["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
