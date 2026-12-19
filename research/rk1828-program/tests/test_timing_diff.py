import json
import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_timing_diff as td  # noqa: E402

ORACLE = "0x15ad8318e64ce586"
M1 = ROOT / "results" / "2026-11-27-m1-dualcore"


def prereg(**overrides):
    """Pre-registered block used by the synthetic fixtures (same shape as a freeze)."""
    out = {
        "metric": "run",
        "loop_count": 1,
        "min_repeats": 5,
        "max_cv": 0.10,
        "ci_k": 2.0,
        "parallel_max_factor": 1.25,
        "parallel_sum_factor": 0.75,
        "sequential_min_factor": 0.80,
        "min_sum_over_max": 1.60,
        "health_oracle": ORACLE,
        "fresh_after_local": (datetime.now().astimezone()
                              - timedelta(hours=2)).isoformat(timespec="seconds"),
        "require_distinct_masks": True,
    }
    out.update(overrides)
    return out


def _health_log(path: Path, checksum: str = ORACLE):
    path.write_text(
        "Found 1 RK182X devices\n"
        "Loop 1 output[0] baseline checksum: %s\n"
        "loop 1: input sync 1.000 ms, run 3.000 ms, output sync 0.400 ms, total 4.400 ms\n"
        "All 1 loops completed successfully\n" % checksum)


def make_invocation(base: Path, eid: str, runs_ms, core_mask: str, workload: str,
                    *, loops=None, rc=0, completed=True, health_ok=True,
                    health_exit=0, drop_timing_for=(), run_nan=False,
                    omit_health_after=False, log_prefix="ours"):
    """Write one synthetic archived invocation: health logs + run log + run record."""
    loops = len(runs_ms) if loops is None else loops
    hb = base / ("health-before-%s.log" % eid)
    log = base / ("%s-%s.log" % (log_prefix, eid))
    ha = base / ("health-after-%s.log" % eid)
    rec = base / ("%s-%s.json" % (log_prefix, eid))

    _health_log(hb)                                  # created first
    lines = ["Running model %d times..." % loops]
    valid = []
    for i, run_ms in enumerate(runs_ms, 1):
        lines.append("Loop %d output[0] baseline checksum: 0x%016x" % (i, 0xabc0 + i))
        if i in drop_timing_for:
            continue
        if run_nan and i == 1:
            lines.append("loop %d: input sync 0.100 ms, run nan ms, output sync "
                         "0.100 ms, total 0.700 ms" % i)
            continue
        valid.append(run_ms)
        lines.append("loop %d: input sync 0.100 ms, run %.3f ms, output sync "
                     "0.100 ms, total %.3f ms" % (i, run_ms, run_ms + 0.200))
    lines.append("All %d loops completed successfully" % loops)
    avg_run = (sum(valid) / len(valid)) if valid else 0.0
    lines.append("Average input sync time: 0.100 ms")
    lines.append("Average model run time: %.3f ms" % avg_run)
    lines.append("Average output sync time: 0.100 ms")
    lines.append("Average total time per loop: %.3f ms" % (avg_run + 0.200))
    log.write_text("\n".join(lines) + "\n")

    if not omit_health_after:
        _health_log(ha)                              # created third

    record = {
        "tag": eid, "log": str(log), "core_mask": core_mask,
        "rc": rc, "exit_code": rc, "completed": completed,
        "record_checksum": "0x%016x" % (0x1234 + len(eid)),
        "verdict": "PASS",
        "health_before": {"ok": health_ok, "exit_code": health_exit,
                          "checksum": ORACLE if health_ok else "0xdeadbeef",
                          "log": str(hb)},
    }
    if not omit_health_after:
        record["health_after"] = {"ok": health_ok, "exit_code": health_exit,
                                  "checksum": ORACLE if health_ok else "0xdeadbeef",
                                  "log": str(ha)}
    else:
        record["health_after"] = None
    rec.write_text(json.dumps(record, indent=1))
    return {"id": eid, "workload": workload, "core_mask": core_mask,
            "log": str(log), "record": str(rec)}


def stage2_record(base: Path, status="PASS"):
    """A Stage-2 numeric attribution record the timing gate can bind to."""
    p = base / "stage2-numeric.json"
    p.write_text(json.dumps({"status": status,
                             "scope": "synthetic stage-2 numeric attribution"}))
    return {"status": status,
            "record": {"path": str(p), "sha256": td.sha256_file(p)}}


def manifest(singles, duals, *, pairing="two_workloads", stage2=True, **prereg_over):
    man = {
        "schema": td.SCHEMA_INPUT,
        "experiment": "synthetic stage3",
        "pairing": pairing,
        "preregistration": prereg(**prereg_over),
        "single_task_baselines": singles,
        "dual_task": duals,
    }
    if stage2:
        man["stage2_numeric"] = stage2_record(
            Path(singles[0]["log"]).parent, status="PASS")
    return man


class TimingDiffTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    # -- fixture builders -----------------------------------------------------------
    def parallel_like(self, **kw):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500 + 0.001 * i], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520 + 0.001 * i], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545 + 0.001 * i], "0x3", "dual")
                for i in range(5)]
        return manifest(w0 + w1, dual, **kw)

    # -- 1. parallel-like ------------------------------------------------------------
    def test_parallel_like_is_parallel_support_with_stage2(self):
        rec = td.analyze(self.parallel_like(), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS", rec["evidence_problems"])
        self.assertEqual(rec["stage3"]["timing_class"], "PARALLEL_SUPPORT")
        self.assertEqual(rec["stage3"]["status"], "PARALLEL_SUPPORT")
        self.assertTrue(rec["decision"]["parallel_support"])
        self.assertFalse(rec["decision"]["sequential_compatible"])
        self.assertFalse(rec["decision"]["inconclusive"])
        self.assertFalse(rec["stage3"]["multicore_proof"])
        exp = rec["expectation"]["run"]
        self.assertAlmostEqual(exp["expected_max_us"], 522.0, delta=2.0)
        self.assertAlmostEqual(exp["expected_sum_us"], 1024.0, delta=3.0)
        self.assertLess(exp["dual_to_max_ratio"], 1.10)
        self.assertLess(exp["dual_to_sum_ratio"], 0.60)
        # every loop sample is reported with run_us and total_us
        self.assertEqual(len(rec["runs"]), 15)
        for run in rec["runs"]:
            self.assertTrue(run["run_us"] > 0)
            self.assertTrue(run["total_us"] > run["run_us"])

    # -- 2. sequential-like ----------------------------------------------------------
    def test_sequential_like_is_sequential_compatible(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500 + 0.001 * i], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520 + 0.001 * i], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [1.030 + 0.001 * i], "0x3", "dual")
                for i in range(5)]
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS", rec["evidence_problems"])
        self.assertEqual(rec["stage3"]["timing_class"], "SEQUENTIAL_COMPATIBLE")
        self.assertTrue(rec["decision"]["sequential_compatible"])
        self.assertFalse(rec["decision"]["parallel_support"])
        self.assertFalse(rec["stage3"]["multicore_proof"])
        self.assertGreater(rec["expectation"]["run"]["dual_to_sum_ratio"], 0.95)

    # -- 3. noisy / overlapping ------------------------------------------------------
    def test_noisy_repeats_are_inconclusive(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        noisy = [0.30, 1.60, 0.45, 1.40, 0.60]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [v], "0x3", "dual")
                for i, v in enumerate(noisy)]
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS", rec["evidence_problems"])
        self.assertEqual(rec["stage3"]["timing_class"], "INCONCLUSIVE")
        self.assertTrue(rec["decision"]["inconclusive"])
        self.assertIn("CV", " ".join(rec["decision"]["reasons"]))

    def test_overlap_between_max_and_sum_is_inconclusive(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.800], "0x3", "dual")
                for i in range(5)]
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["stage3"]["timing_class"], "INCONCLUSIVE")
        self.assertTrue(rec["decision"]["inconclusive"])

    # -- 4. missing fields ------------------------------------------------------------
    def test_missing_timing_line_is_inconclusive_not_pass(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(4)]
        dual.append(make_invocation(self.tmp, "d-broken", [0.545], "0x3", "dual",
                                    drop_timing_for=(1,)))
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "INCONCLUSIVE")
        self.assertNotEqual(rec["stage3"]["status"], "PARALLEL_SUPPORT")
        self.assertTrue(any("no timing line" in m or "no parsable" in m
                            for m in rec["evidence_missing"]),
                        rec["evidence_missing"])

    def test_loop_count_mismatch_against_freeze_is_fail(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(5)]
        rec = td.analyze(manifest(w0 + w1, dual, loop_count=5), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertEqual(rec["stage3"]["status"], "FAIL")
        self.assertTrue(any("loop_count=1 in log != frozen loop_count=5" in p
                            for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    def test_non_finite_timing_is_fail(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(4)]
        dual.append(make_invocation(self.tmp, "d-nan", [0.545], "0x3", "dual",
                                    run_nan=True))
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("non-finite" in p for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    # -- 5. health missing / wrong ------------------------------------------------------
    def test_missing_health_record_is_inconclusive(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(4)]
        dual.append(make_invocation(self.tmp, "d-nohealth", [0.545], "0x3", "dual",
                                    omit_health_after=True))
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "INCONCLUSIVE")
        self.assertNotEqual(rec["stage3"]["status"], "PARALLEL_SUPPORT")
        self.assertTrue(any("health_after" in m for m in rec["evidence_missing"]),
                        rec["evidence_missing"])

    def test_wrong_health_oracle_is_fail(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(4)]
        dual.append(make_invocation(self.tmp, "d-badhealth", [0.545], "0x3", "dual",
                                    health_ok=False))
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("checksum" in p and "oracle" in p
                            for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    # -- 6. timing alone cannot PASS -----------------------------------------------------
    def test_timing_alone_never_proves_multicore(self):
        man = self.parallel_like()
        man.pop("stage2_numeric")
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS")
        self.assertEqual(rec["stage3"]["timing_class"], "PARALLEL_SUPPORT")
        self.assertEqual(rec["stage3"]["status"], "INCONCLUSIVE")
        self.assertFalse(rec["stage3"]["multicore_proof"])
        self.assertFalse(rec["stage2_numeric_gate"]["pass"])
        self.assertTrue(any("timing alone" in r for r in rec["status_reasons"]),
                        rec["status_reasons"])

    def test_stage2_not_pass_downgrades_parallel_support(self):
        man = self.parallel_like(stage2=False)
        man["stage2_numeric"] = stage2_record(self.tmp, status="FAIL")
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS")
        self.assertEqual(rec["stage3"]["timing_class"], "PARALLEL_SUPPORT")
        self.assertEqual(rec["stage3"]["status"], "INCONCLUSIVE")
        self.assertFalse(rec["stage2_numeric_gate"]["pass"])

    def test_stage2_typed_status_without_artifact_is_not_a_gate(self):
        man = self.parallel_like(stage2=False)
        man["stage2_numeric"] = {"status": "PASS"}
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["stage3"]["timing_class"], "PARALLEL_SUPPORT")
        self.assertEqual(rec["stage3"]["status"], "INCONCLUSIVE")
        self.assertFalse(rec["stage2_numeric_gate"]["pass"])
        self.assertTrue(any("artifact missing" in r for r in rec["status_reasons"]),
                        rec["status_reasons"])

    def test_stage2_record_hash_mismatch_is_fail(self):
        man = self.parallel_like()
        man["stage2_numeric"]["record"]["sha256"] = "0" * 64
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("hash mismatch" in p for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    # -- 7. stale evidence ----------------------------------------------------------------
    def test_stale_log_is_fail(self):
        man = self.parallel_like()
        stale = self.tmp / "ours-w0-r0.log"
        old = (datetime.now().astimezone() - timedelta(days=30)).timestamp()
        os.utime(stale, (old, old))
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("stale" in p for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    def test_health_log_after_record_breaks_serial_order(self):
        man = self.parallel_like()
        hb = self.tmp / "health-before-w0-r0.log"
        future = time.time() + 3600
        os.utime(hb, (future, future))
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("health_before" in p and "after the run log" in p
                            for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    # -- 8. repeat counts and discriminating power -------------------------------------------
    def test_too_few_repeats_is_inconclusive(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(2)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(2)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(2)]
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "INCONCLUSIVE")
        self.assertEqual(rec["stage3"]["timing_class"], "INCONCLUSIVE")
        self.assertTrue(any("min_repeats" in m for m in rec["evidence_missing"]),
                        rec["evidence_missing"])

    def test_unbalanced_workloads_lack_discriminating_power(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.200], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.900], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.950], "0x3", "dual")
                for i in range(5)]
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS", rec["evidence_problems"])
        self.assertEqual(rec["stage3"]["timing_class"], "INCONCLUSIVE")
        self.assertLess(rec["expectation"]["run"]["sum_over_max"], 1.60)

    # -- 9. same-workload / two-mask pairing ------------------------------------------------
    def test_same_workload_two_masks_parallel(self):
        w = [make_invocation(self.tmp, "m1-r%d" % i, [0.500], "0x1", "same")
             for i in range(5)]
        w += [make_invocation(self.tmp, "m2-r%d" % i, [0.505], "0x2", "same")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.530 + 0.001 * i], "0x3",
                                "dual") for i in range(5)]
        rec = td.analyze(manifest(w, dual, pairing="same_workload_two_masks"),
                         base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "PASS", rec["evidence_problems"])
        self.assertEqual(rec["stage3"]["timing_class"], "PARALLEL_SUPPORT")
        # same workload => expected sum is twice the pooled single-task mean
        exp = rec["expectation"]["run"]
        self.assertAlmostEqual(exp["expected_sum_us"], 2 * exp["expected_max_us"],
                               delta=1.0)
        self.assertEqual(rec["single_task"]["mask_control"]["distinct_masks"],
                         ["0x1", "0x2"])

    def test_two_workloads_with_identical_masks_rejected(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x1", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(5)]
        rec = td.analyze(manifest(w0 + w1, dual), base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("same core mask" in p for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    # -- 10. pre-registration sanity -------------------------------------------------------
    def test_overlapping_preregistered_criteria_are_rejected(self):
        w0 = [make_invocation(self.tmp, "w0-r%d" % i, [0.500], "0x1", "w0")
              for i in range(5)]
        w1 = [make_invocation(self.tmp, "w1-r%d" % i, [0.520], "0x2", "w1")
              for i in range(5)]
        dual = [make_invocation(self.tmp, "d-r%d" % i, [0.545], "0x3", "dual")
                for i in range(5)]
        rec = td.analyze(manifest(w0 + w1, dual, parallel_max_factor=1.50),
                         base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "FAIL")
        self.assertTrue(any("not decidable" in p for p in rec["evidence_problems"]),
                        rec["evidence_problems"])

    def test_missing_preregistration_key_is_inconclusive(self):
        man = self.parallel_like()
        man["preregistration"].pop("min_sum_over_max")
        rec = td.analyze(man, base_dir=self.tmp)
        self.assertEqual(rec["evidence_status"], "INCONCLUSIVE")
        self.assertEqual(rec["stage3"]["status"], "INCONCLUSIVE")

    # -- 11. parser units -------------------------------------------------------------------
    def test_parser_reports_multi_loop_blocks(self):
        log = self.tmp / "multi.log"
        log.write_text(
            "Running model 3 times...\n"
            "Loop 1 output[0] baseline checksum: 0x1\n"
            "loop 1: input sync 0.100 ms, run 0.500 ms, output sync 0.100 ms, total 0.700 ms\n"
            "Loop 2 output[0] baseline checksum: 0x1\n"
            "loop 2: input sync 0.100 ms, run 0.502 ms, output sync 0.100 ms, total 0.702 ms\n"
            "Loop 3 output[0] baseline checksum: 0x1\n"
            "loop 3: input sync 0.100 ms, run 0.504 ms, output sync 0.100 ms, total 0.704 ms\n"
            "All 3 loops completed successfully\n"
            "Average input sync time: 0.100 ms\n"
            "Average model run time: 0.502 ms\n"
            "Average output sync time: 0.100 ms\n"
            "Average total time per loop: 0.702 ms\n")
        parsed = td.parse_timing_log(log)
        self.assertEqual(parsed["block_count"], 1)
        self.assertEqual(parsed["problems"], [])
        self.assertEqual(parsed["missing"], [])
        block = parsed["blocks"][0]
        self.assertEqual(block["completed"], 3)
        self.assertEqual([lp["run_us"] for lp in block["loops"]],
                         [500.0, 502.0, 504.0])

    def test_parser_flags_multiple_device_calls_in_one_log(self):
        log = self.tmp / "two-calls.log"
        one = ("Running model 1 times...\n"
               "Loop 1 output[0] baseline checksum: 0x1\n"
               "loop 1: input sync 0.100 ms, run 0.500 ms, output sync 0.100 ms, "
               "total 0.700 ms\n"
               "All 1 loops completed successfully\n")
        log.write_text(one + one)
        parsed = td.parse_timing_log(log)
        self.assertEqual(parsed["block_count"], 2)
        self.assertTrue(any("one device call per log" in p for p in parsed["problems"]),
                        parsed["problems"])

    def test_output_json_is_serializable(self):
        rec = td.analyze(self.parallel_like(), base_dir=self.tmp)
        json.dumps(rec)


@unittest.skipUnless((M1 / "run-single-core0-mask1" / "m1" / "ours-m1.log").exists(),
                     "M1 dual-core archives absent")
class ArchivedTimingTest(unittest.TestCase):
    """The parser must work on the real archived vendor logs, offline."""

    def test_parses_archived_single_task_log(self):
        parsed = td.parse_timing_log(M1 / "run-single-core0-mask1" / "m1" / "ours-m1.log")
        self.assertEqual(parsed["block_count"], 1)
        self.assertEqual(parsed["problems"], [])
        self.assertEqual(parsed["missing"], [])
        block = parsed["blocks"][0]
        self.assertEqual(block["declared_loops"], 1)
        self.assertAlmostEqual(block["loops"][0]["run_us"], 456.0, delta=1.0)
        self.assertAlmostEqual(block["loops"][0]["total_us"], 1253.0, delta=1.0)

    def test_parses_archived_dual_task_log(self):
        parsed = td.parse_timing_log(M1 / "run-m1-r3" / "m1" / "ours-m1.log")
        self.assertEqual(parsed["problems"], [])
        self.assertAlmostEqual(parsed["blocks"][0]["loops"][0]["run_us"], 295.0, delta=1.0)

    def test_existing_archives_cannot_be_passed_off_as_stage3(self):
        """Only one invocation exists per configuration today -> INCONCLUSIVE."""
        w0 = M1 / "run-shared-marker-task1core0-r2" / "tc"
        w1 = M1 / "run-single-core0-mask1" / "m1"
        dual = M1 / "run-m1-r3" / "m1"
        man = {
            "schema": td.SCHEMA_INPUT,
            "experiment": "archived runs re-used as a Stage-3 input (must not pass)",
            "pairing": "two_workloads",
            "preregistration": prereg(loop_count=1, min_repeats=3,
                                      fresh_after_local="2026-11-26T00:00:00+08:00"),
            "stage2_numeric": {"status": "PASS"},
            "single_task_baselines": [
                {"id": "tc", "workload": "w0", "core_mask": "0x1",
                 "log": str(w0 / "ours-tc.log"), "record": str(w0 / "ours-tc.json")},
                {"id": "m1", "workload": "w1", "core_mask": "0x2",
                 "log": str(w1 / "ours-m1.log"), "record": str(w1 / "ours-m1.json")},
            ],
            "dual_task": [
                {"id": "r3", "workload": "dual", "core_mask": "0x3",
                 "log": str(dual / "ours-m1.log"), "record": str(dual / "ours-m1.json")},
            ],
        }
        rec = td.analyze(man, base_dir=ROOT)
        self.assertEqual(rec["evidence_status"], "INCONCLUSIVE", rec["evidence_problems"])
        self.assertEqual(rec["stage3"]["timing_class"], "INCONCLUSIVE")
        self.assertNotEqual(rec["stage3"]["status"], "PARALLEL_SUPPORT")
        self.assertFalse(rec["stage3"]["multicore_proof"])
        self.assertTrue(any("min_repeats" in m for m in rec["evidence_missing"]),
                        rec["evidence_missing"])
        # the archived loops are still reported individually
        self.assertEqual(len(rec["runs"]), 3)


if __name__ == "__main__":
    unittest.main()
