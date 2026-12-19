import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import rk1828_profile_ops_entry as pe


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_freeze(root: Path):
    for name in ("model.rknn", "model.weight"):
        (root / name).write_bytes(name.encode())
    harness = root / "rknn3_profile_ops_runner"
    harness.write_text("#!/bin/sh\nprintf 'NPU core:1 task:1 blk:0 sub:0 op:conv time:12 us cycles:99\\n'\n")
    harness.chmod(0o755)
    assets = {}
    for role in ("health_model", "health_weight", "health_input"):
        p = root / role
        p.write_bytes(role.encode())
        assets[role] = {"path": str(p), "sha256": sha(p)}
    tool_helpers = [Path(pe.__file__).resolve().parent / "rk1828_onboard.py"]
    f = {
        "experiment": "profile-test",
        "model": {"path": str(root / "model.rknn"), "sha256": sha(root / "model.rknn")},
        "weight": {"path": str(root / "model.weight"), "sha256": sha(root / "model.weight")},
        "harness": {"path": str(harness), "sha256": sha(harness)},
        "health_executable": {"path": "/usr/bin/rknn3_model_test",
                              "sha256": sha("/usr/bin/rknn3_model_test")},
        "health_assets": assets,
        "expected_health_checksum": "0x15ad8318e64ce586",
        "prediction": {"expected_per_op_cores": [0, 1]},
        "core_mask": "0x3",
        "log_level": 2,
        "shape_id": 0,
        "timeout_s": 5,
        "tool_binding": {
            "entry": {"path": str(Path(pe.__file__).resolve()),
                      "sha256": sha(Path(pe.__file__).resolve())},
            "helpers": [{"path": str(p), "sha256": sha(p)} for p in tool_helpers],
        },
    }
    p = root / "freeze.json"
    p.write_text(json.dumps(f))
    return p


class ProfileParseTest(unittest.TestCase):
    def test_parse_core_task_op_and_total(self):
        text = (
            "NPU core:1 task:3 blk:0 sub:0 inter_sub:0 op:conv time:12 us cycles:99\n"
            "NPU core:0 task:2 blk:0 sub:0 op:add time:7 us cycles:42\n"
            "Total(core 1) CPU:1 NPU:2 All:3 us NPU_Cycles:99\n"
            "Bandwidth Table (core 0)\n"
        )
        p = pe.parse_profile_output(text)
        self.assertEqual(p["record_count"], 2)
        self.assertEqual(p["core_ids"], [0, 1])
        self.assertTrue(p["has_core1"])
        self.assertEqual(p["core_task_pairs"],
                         [{"core": 0, "task": 2}, {"core": 1, "task": 3}])
        self.assertEqual(p["event_status"], "PER_CORE_TASK_RECORDS")


class ProfileEntryTest(unittest.TestCase):
    def test_dry_run_no_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(pe.ob, "health_check") as health, \
                 mock.patch.object(pe.subprocess, "run") as run:
                rc, rec = pe.run_entry(str(freeze), str(root / "out"), "p", True)
            self.assertEqual(rc, 0)
            self.assertTrue(rec["dry_run"])
            health.assert_not_called()
            run.assert_not_called()

    def test_one_profile_call_and_health_gate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                kwargs["stdout"].write(
                    b"NPU core:0 task:0 blk:0 sub:0 op:conv time:8 us cycles:50\n"
                    b"NPU core:1 task:1 blk:0 sub:0 op:conv time:12 us cycles:99\n")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(pe.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]) as health, \
                 mock.patch.object(pe.subprocess, "run", side_effect=fake_run):
                rc, rec = pe.run_entry(str(freeze), str(root / "out"), "p")
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(health.call_count, 2)
            self.assertEqual(rec["verdict"], "PROFILE_PASS_PER_CORE_TASK_RECORDS")
            self.assertTrue(rec["profile"]["has_core1"])
            _, kwargs = health.call_args_list[0]
            self.assertEqual(kwargs["executable"], "/usr/bin/rknn3_model_test")

    def _profile_with(self, lines: bytes):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                kwargs["stdout"].write(lines)
                return SimpleNamespace(returncode=0)

            with mock.patch.object(pe.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]) as health, \
                 mock.patch.object(pe.subprocess, "run", side_effect=fake_run):
                rc, rec = pe.run_entry(str(freeze), str(root / "out"), "p")
            return rc, rec, calls, health

    def test_only_core0_is_inconclusive(self):
        rc, rec, calls, health = self._profile_with(
            b"NPU core:0 task:0 blk:0 sub:0 op:conv time:8 us cycles:50\n")
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(health.call_count, 2)
        self.assertEqual(rec["verdict"], "PROFILE_PASS_DISTRIBUTION_INCONCLUSIVE")
        self.assertEqual(rec["distribution_evidence"], "INCONCLUSIVE")
        self.assertEqual(rec["distribution"]["missing_per_op_cores"], [1])

    def test_only_core1_is_inconclusive(self):
        rc, rec, calls, health = self._profile_with(
            b"NPU core:1 task:1 blk:0 sub:0 op:conv time:12 us cycles:99\n")
        self.assertEqual(rc, 0)
        self.assertEqual(rec["verdict"], "PROFILE_PASS_DISTRIBUTION_INCONCLUSIVE")
        self.assertEqual(rec["distribution"]["missing_per_op_cores"], [0])

    def test_core1_op_plus_core0_summary_is_inconclusive(self):
        rc, rec, calls, health = self._profile_with(
            b"NPU core:1 task:1 blk:0 sub:0 op:conv time:12 us cycles:99\n"
            b"Total(core 0) CPU:1 NPU:2 All:3 us NPU_Cycles:50\n")
        self.assertEqual(rc, 0)
        self.assertEqual(rec["verdict"], "PROFILE_PASS_DISTRIBUTION_INCONCLUSIVE")
        self.assertEqual(rec["profile"]["summary_core_ids"], [0])
        self.assertEqual(rec["profile"]["op_core_ids"], [1])

    def test_summary_only_is_inconclusive(self):
        rc, rec, calls, health = self._profile_with(
            b"Total(core 0) CPU:1 NPU:2 All:3 us NPU_Cycles:50\n")
        self.assertEqual(rc, 0)
        self.assertEqual(rec["verdict"], "PROFILE_PASS_DISTRIBUTION_INCONCLUSIVE")
        self.assertTrue(rec["distribution"]["summary_only"])

    def test_empty_profile_is_inconclusive(self):
        rc, rec, calls, health = self._profile_with(b"")
        self.assertEqual(rc, 0)
        self.assertEqual(rec["verdict"], "PROFILE_PASS_DISTRIBUTION_INCONCLUSIVE")
        self.assertEqual(rec["profile"]["event_status"], "NO_PROFILE_RECORDS")

    def test_signal_termination_stops_before_post_health(self):
        for sig in (-9, -11, -15):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                freeze = make_freeze(root)
                with mock.patch.object(pe.ob, "health_check",
                                       side_effect=[{"ok": True}]) as health, \
                     mock.patch.object(pe.subprocess, "run",
                                       side_effect=lambda *a, _sig=sig, **kw: (
                                           kw["stdout"].write(b"partial\n"),
                                           SimpleNamespace(returncode=_sig))[1]) as run:
                    rc, rec = pe.run_entry(str(freeze), str(root / "out"), "p")
                self.assertEqual(rc, 2)
                self.assertEqual(health.call_count, 1)
                self.assertEqual(run.call_count, 1)
                self.assertIsNone(rec["health_after"])
                self.assertEqual(rec["device_state"], "UNKNOWN_STOP")
                self.assertEqual(rec["verdict"], "PROFILE_DEVICE_UNKNOWN_STOP")

    def test_timeout_stops_before_post_health(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(pe.ob, "health_check",
                                   side_effect=[{"ok": True}]) as health, \
                 mock.patch.object(pe.subprocess, "run",
                                   side_effect=pe.subprocess.TimeoutExpired("x", 1)) as run:
                rc, rec = pe.run_entry(str(freeze), str(root / "out"), "p")
            self.assertEqual(rc, 2)
            self.assertEqual(health.call_count, 1)
            self.assertEqual(run.call_count, 1)
            self.assertIsNone(rec["health_after"])
            self.assertEqual(rec["device_state"], "UNKNOWN_STOP")
            self.assertEqual(rec["verdict"], "PROFILE_DEVICE_UNKNOWN_STOP")

    def test_pre_health_failure_stops_before_harness(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(pe.ob, "health_check",
                                   side_effect=SystemExit("pre-health")) as health, \
                 mock.patch.object(pe.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    pe.run_entry(str(freeze), str(root / "out"), "p")
            self.assertEqual(health.call_count, 1)
            run.assert_not_called()

    def test_missing_or_bad_harness_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            f = json.loads(freeze.read_text())
            f["harness"]["sha256"] = "0" * 64
            freeze.write_text(json.dumps(f))
            with mock.patch.object(pe.ob, "health_check") as health, \
                 mock.patch.object(pe.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    pe.run_entry(str(freeze), str(root / "out"), "p")
            health.assert_not_called()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
