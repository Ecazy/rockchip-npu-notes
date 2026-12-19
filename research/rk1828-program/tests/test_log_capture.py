import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import rk1828_log_capture as lc


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_freeze(root: Path, *, argv=None, checksum="0x15ad8318e64ce586"):
    assets = {}
    for role in ("health_model", "health_weight", "health_input"):
        p = root / role
        p.write_bytes(role.encode())
        assets[role] = {"path": str(p), "sha256": sha(p.read_bytes())}
    argv = argv or ["rknn-smi", "log", "-t", "collect", "-d", "0", "-s", "{log_dir}"]
    f = {
        "capture": {"argv": argv, "device_id": 0, "timeout_s": 1},
        "health_assets": assets,
        "expected_health_checksum": checksum,
        "tool_binding": {
            "entry": {"path": str(Path(lc.__file__).resolve()),
                      "sha256": sha(Path(lc.__file__).read_bytes())},
            "helpers": [
                {"path": str((Path(lc.__file__).resolve().parent / "rk1828_onboard.py")),
                 "sha256": sha((Path(lc.__file__).resolve().parent / "rk1828_onboard.py").read_bytes())}
            ],
        },
        "executables": {
            name: {"path": str(Path(shutil.which(name)).resolve()),
                   "sha256": sha(Path(shutil.which(name)).read_bytes())}
            for name in ("rknn3_model_test", "rknn-smi")
        },
    }
    p = root / "freeze.json"
    p.write_text(json.dumps(f))
    return p


class LogParseTest(unittest.TestCase):
    def test_event_shapes_are_extracted_without_semantic_upgrade(self):
        text = (
            "request[7] core[1]: INTR[0x10], HW_STATUS[0x2], "
            "CMD_STATUS[0x0], WORK_CYCLE[0x1f(31)]\n"
            "NPU core:1 task:3 blk:0 sub:0 op:conv time:12 us cycles:99\n"
            "Core 1 reset: base_addr: 0x1000, entry_point: 0x1010, "
            "pc: 0x1020, raw_status: 0x4\n"
            "Task 3 timeout, binAddr: 0x1, reset core 1, task state: 2\n"
            "Info: IRQ for core 1, task 3 was in READY state, updating to RUNNING first\n"
            "irq handler, INTR[0x1], HW_STATUS[0x2], CMD_STATUS[0x0], "
            "WORK_CYCLE[0x3(3)]\n"
        )
        p = lc.parse_log_text(text, "fake.log")
        self.assertEqual(p["counts"]["request_core"], 1)
        self.assertEqual(p["counts"]["npu_task"], 1)
        self.assertEqual(p["counts"]["task_core"], 1)
        self.assertEqual(p["counts"]["reset"], 1)
        self.assertEqual(p["counts"]["timeout"], 1)
        self.assertEqual(p["counts"]["irq"], 1)
        self.assertTrue(p["has_core1_event"])
        self.assertIn({"core": 1, "task": 3}, p["core_task_pairs"])
        self.assertNotIn({"core": 1, "task": 7}, p["core_task_pairs"])
        self.assertIn({"core": 1, "request": 7}, p["request_core_pairs"])
        self.assertEqual(p["records"]["request_core"][0]["work_cycle_dec"], 31)
        self.assertEqual(p["records"]["npu_task"][0]["time_us"], 12)
        self.assertEqual(p["records"]["npu_task"][0]["cycles"], 99)
        self.assertEqual(p["records"]["npu_task"][0]["op"], "conv")
        self.assertEqual(p["records"]["task_core"][0]["task"], 3)

    def test_plain_text_is_not_upgraded_to_event(self):
        p = lc.parse_log_text("All 1 loops completed successfully\n", "stdout")
        self.assertEqual(p["event_kinds"], [])
        self.assertFalse(p["has_core1_event"])


class LogCaptureBindingTest(unittest.TestCase):
    def test_missing_health_asset_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            f = json.loads(freeze.read_text())
            del f["health_assets"]["health_input"]
            freeze.write_text(json.dumps(f))
            with mock.patch.object(lc.ob, "health_check") as health, \
                 mock.patch.object(lc.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    lc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()
            run.assert_not_called()

    def test_tool_hash_mismatch_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            f = json.loads(freeze.read_text())
            f["tool_binding"]["entry"]["sha256"] = "0" * 64
            freeze.write_text(json.dumps(f))
            with mock.patch.object(lc.ob, "health_check") as health, \
                 mock.patch.object(lc.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    lc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()
            run.assert_not_called()

    def test_environment_override_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.dict(os.environ, {"RK1828_HEALTH_MODEL": "/tmp/not-frozen"}):
                with mock.patch.object(lc.ob, "health_check") as health, \
                     mock.patch.object(lc.subprocess, "run") as run:
                    with self.assertRaises(SystemExit):
                        lc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()
            run.assert_not_called()

    def test_pre_health_failure_stops_before_capture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(lc.ob, "health_check",
                                   side_effect=SystemExit("pre-health failed")) as health, \
                 mock.patch.object(lc.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    lc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(health.call_count, 1)
            run.assert_not_called()


class LogCaptureTest(unittest.TestCase):
    def test_dry_run_does_not_call_health_or_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(lc.ob, "health_check") as health, \
                 mock.patch.object(lc.subprocess, "run") as run:
                rc, rec = lc.run_capture(str(freeze), str(root / "out"), "t", dry_run=True)
            self.assertEqual(rc, 0)
            self.assertTrue(rec["dry_run"])
            health.assert_not_called()
            run.assert_not_called()

    def test_frozen_hash_mismatch_is_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            f = json.loads(freeze.read_text())
            f["health_assets"]["health_model"]["sha256"] = "0" * 64
            freeze.write_text(json.dumps(f))
            with mock.patch.object(lc.ob, "health_check") as health:
                with self.assertRaises(SystemExit):
                    lc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()

    def test_single_capture_and_event_parse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                log_dir = Path(cmd[cmd.index("-s") + 1])
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / "dev0.log").write_text(
                    "request[5] core[1]: INTR[0x1], HW_STATUS[0x2], "
                    "CMD_STATUS[0x0], WORK_CYCLE[0x8(8)]\n"
                )
                return SimpleNamespace(returncode=0)

            with mock.patch.object(lc.ob, "health_check",
                                   side_effect=[{"ok": True, "checksum": lc.HEALTH_ORACLE},
                                                {"ok": True, "checksum": lc.HEALTH_ORACLE}]) as health, \
                 mock.patch.object(lc.subprocess, "run", side_effect=fake_run):
                rc, rec = lc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(health.call_count, 2)
            _, hkwargs = health.call_args_list[0]
            self.assertEqual(hkwargs["model"], rec["health_assets"]["health_model"]["path"])
            self.assertEqual(hkwargs["oracle"], "0x15ad8318e64ce586")
            self.assertEqual(hkwargs["executable"], shutil.which("rknn3_model_test"))
            self.assertEqual(rec["verdict"], "CAPTURE_PASS_WITH_NPU_EVENTS")
            self.assertTrue(rec["event_summary"]["has_core1_event"])

    def test_nonzero_capture_still_runs_one_health_after_and_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)

            def fake_run(cmd, **kwargs):
                log_dir = Path(cmd[cmd.index("-s") + 1])
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / "empty.log").write_bytes(b"")
                return SimpleNamespace(returncode=7)

            with mock.patch.object(lc.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]) as health, \
                 mock.patch.object(lc.subprocess, "run", side_effect=fake_run):
                rc, rec = lc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(rc, 2)
            self.assertEqual(health.call_count, 2)
            self.assertEqual(rec["verdict"], "CAPTURE_FAIL")

    def test_no_log_files_is_empty_not_process_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(lc.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]), \
                 mock.patch.object(lc.subprocess, "run",
                                   return_value=SimpleNamespace(returncode=0)):
                rc, rec = lc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(rc, 0)
            self.assertTrue(rec["capture_process_ok"])
            self.assertFalse(rec["fresh_nonempty_log"])
            self.assertEqual(rec["verdict"], "CAPTURE_EMPTY")

    def test_empty_log_is_capture_pass_but_no_events(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)

            def fake_run(cmd, **kwargs):
                log_dir = Path(cmd[cmd.index("-s") + 1])
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / "dev0.log").write_text("boot complete\n")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(lc.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]), \
                 mock.patch.object(lc.subprocess, "run", side_effect=fake_run):
                rc, rec = lc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(rc, 0)
            self.assertEqual(rec["verdict"], "CAPTURE_PASS_NO_NPU_EVENTS")
            self.assertFalse(rec["event_summary"]["has_core1_event"])

    def test_rejects_non_collect_or_shell_command(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for argv in (
                ["rknn-smi", "info"],
                ["rknn-smi", "log", "-t", "collect", "-s", "{log_dir}", "|", "sh"],
            ):
                freeze = make_freeze(root, argv=argv)
                with self.assertRaises(SystemExit):
                    lc.run_capture(str(freeze), str(root / "out"), "t")


if __name__ == "__main__":
    unittest.main()
