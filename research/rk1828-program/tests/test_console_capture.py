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
import rk1828_console_capture as cc


def make_freeze(root: Path, argv=None):
    assets = {}
    for role in ("health_model", "health_weight", "health_input"):
        p = root / role
        p.write_bytes(role.encode())
        assets[role] = {"path": str(p),
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    argv = argv or ["rknn-console", "rk1820", "run", "dmesg"]
    tools = [Path(cc.__file__).resolve(),
             Path(cc.__file__).resolve().parent / "rk1828_log_capture.py",
             Path(cc.__file__).resolve().parent / "rk1828_onboard.py"]
    f = {
        "capture": {"argv": argv, "timeout_s": 1},
        "health_assets": assets,
        "expected_health_checksum": "0x15ad8318e64ce586",
        "tool_binding": {
            "entry": {"path": str(tools[0]),
                      "sha256": hashlib.sha256(tools[0].read_bytes()).hexdigest()},
            "helpers": [{"path": str(p),
                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                        for p in tools[1:]],
        },
        "executables": {
            name: {"path": str(Path(shutil.which(name)).resolve()),
                   "sha256": hashlib.sha256(Path(shutil.which(name)).read_bytes()).hexdigest()}
            for name in ("rknn3_model_test", "rknn-console")
        },
    }
    p = root / "freeze.json"
    p.write_text(json.dumps(f))
    return p


class ConsoleCaptureTest(unittest.TestCase):
    def test_dry_run_no_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(cc.ob, "health_check") as health, \
                 mock.patch.object(cc.subprocess, "run") as run:
                rc, rec = cc.run_capture(str(freeze), str(root / "out"), "t", True)
            self.assertEqual(rc, 0)
            self.assertTrue(rec["dry_run"])
            health.assert_not_called()
            run.assert_not_called()

    def test_allowlisted_dmesg_and_parse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            calls = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                kwargs["stdout"].write(
                    b"request[9] core[1]: INTR[0x1], HW_STATUS[0x2], "
                    b"CMD_STATUS[0x0], WORK_CYCLE[0x4(4)]\n")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(cc.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]) as health, \
                 mock.patch.object(cc.subprocess, "run", side_effect=fake_run):
                rc, rec = cc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 1)
            self.assertEqual(health.call_count, 2)
            _, hkwargs = health.call_args_list[0]
            self.assertEqual(hkwargs["model"], rec["health_assets"]["health_model"]["path"])
            self.assertEqual(hkwargs["oracle"], "0x15ad8318e64ce586")
            self.assertEqual(hkwargs["executable"], shutil.which("rknn3_model_test"))
            self.assertEqual(rec["verdict"], "CAPTURE_PASS_WITH_NPU_EVENTS")
            self.assertTrue(rec["parsed"]["has_core1_event"])

    def test_non_allowlisted_command_rejected_before_health(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for cmd in ("reboot", "dmesg | sh", "../rk_pcba temp"):
                freeze = make_freeze(root, ["rknn-console", "rk1820", "run", cmd])
                with mock.patch.object(cc.ob, "health_check") as health:
                    with self.assertRaises(SystemExit):
                        cc.run_capture(str(freeze), str(root / "out"), "t")
                health.assert_not_called()

    def test_missing_health_asset_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            f = json.loads(freeze.read_text())
            del f["health_assets"]["health_weight"]
            freeze.write_text(json.dumps(f))
            with mock.patch.object(cc.ob, "health_check") as health, \
                 mock.patch.object(cc.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    cc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()
            run.assert_not_called()

    def test_tool_hash_mismatch_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            f = json.loads(freeze.read_text())
            f["tool_binding"]["entry"]["sha256"] = "0" * 64
            freeze.write_text(json.dumps(f))
            with mock.patch.object(cc.ob, "health_check") as health, \
                 mock.patch.object(cc.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    cc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()
            run.assert_not_called()

    def test_environment_override_rejected_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.dict(os.environ, {"RK1828_HEALTH_INPUT": "/tmp/not-frozen"}):
                with mock.patch.object(cc.ob, "health_check") as health, \
                     mock.patch.object(cc.subprocess, "run") as run:
                    with self.assertRaises(SystemExit):
                        cc.run_capture(str(freeze), str(root / "out"), "t")
            health.assert_not_called()
            run.assert_not_called()

    def test_pre_health_failure_stops_before_console_capture(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(cc.ob, "health_check",
                                   side_effect=SystemExit("pre-health failed")) as health, \
                 mock.patch.object(cc.subprocess, "run") as run:
                with self.assertRaises(SystemExit):
                    cc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(health.call_count, 1)
            run.assert_not_called()

    def test_capture_failure_still_checks_health_after_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            freeze = make_freeze(root)
            with mock.patch.object(cc.ob, "health_check",
                                   side_effect=[{"ok": True}, {"ok": True}]) as health, \
                 mock.patch.object(cc.subprocess, "run",
                                   return_value=SimpleNamespace(returncode=5)):
                rc, rec = cc.run_capture(str(freeze), str(root / "out"), "t")
            self.assertEqual(rc, 2)
            self.assertEqual(health.call_count, 2)
            self.assertEqual(rec["verdict"], "CAPTURE_FAIL")


if __name__ == "__main__":
    unittest.main()
