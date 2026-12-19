"""P2-E offline host validation entry tests (no device access)."""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_host_validation as H  # noqa: E402
import rk1828_nbuf_validation_diagnostics as D  # noqa: E402


class P2EHostValidationTests(unittest.TestCase):
    def test_r3_archive_loader_verifies_manifest_and_rejects_tamper(self):
        for case in ("N0", "N1", "N2", "N3"):
            prog = H.load_r3_program(case)
            self.assertEqual(prog["case"], case)
            self.assertEqual(prog["metadata"]["protocol_revision"], "P2-D-R3")
            self.assertEqual(H.sha256_hex(prog["image"]), prog["image_sha256"])
        with tempfile.TemporaryDirectory(prefix="p2e_archive_") as td:
            root = Path(td) / "r3"
            shutil.copytree(H.DEFAULT_R3_ARCHIVE, root)
            image_path = root / "N1" / "N1.image.bin"
            data = bytearray(image_path.read_bytes())
            data[-1] ^= 0xFF
            image_path.write_bytes(bytes(data))
            with self.assertRaises(H.HostValidationPrepError) as ctx:
                H.load_r3_program("N1", root)
            self.assertEqual(ctx.exception.code, "ARCHIVE_HASH_MISMATCH")

    def test_offline_host_entry_all_cases_binds_request_clears_and_releases(self):
        with tempfile.TemporaryDirectory(prefix="p2e_host_") as td:
            for idx, case in enumerate(("N0", "N2", "N1", "N3")):
                device = H.OfflineValidationDevice()
                out = Path(td) / case
                res = H.run_validation(
                    device,
                    case=case,
                    seed=0x12345678 + idx,
                    test_size=256,
                    poll_limit=10,
                    core_id=0,
                    out_dir=out,
                )
                self.assertTrue(res["ok"], (case, res))
                self.assertTrue(res["validation_success"], case)
                self.assertTrue(res["engine_state_known"], case)
                self.assertTrue(res["may_reuse_resources"], case)
                self.assertEqual(res["resource_state"], "released", case)
                self.assertFalse(res["hardware_verified"])
                self.assertTrue(all(res["external_checks"].values()), (case, res["external_checks"]))
                self.assertEqual(device.active, {})
                self.assertEqual(len(device.freed), 5 if case == "N0" else 6)
                self.assertEqual(device.last_result_before_submit, b"\x00" * D.DIAG_BYTES)
                req = res["request"]
                self.assertEqual(req["case"], case)
                self.assertEqual(req["expected_source_checksum"], req["expected_readback_checksum"])
                self.assertEqual(len(res["request_id"]), 32)
                diag = bytes.fromhex(res["diagnostic_hex"])
                parsed = D.parse_diagnostic(diag)
                self.assertEqual(parsed["test_offset"], req["test_offset"])
                self.assertEqual(parsed["poll_limit"], req["poll_limit"])
                self.assertEqual(parsed["aux0"], req["seed"])
                # Archive is self-contained and points at the claims ledger.
                self.assertTrue((out / "request.json").is_file())
                self.assertTrue((out / "result.json").is_file())
                self.assertTrue((out / "diagnostic.bin").is_file())
                readme = (out / "README.md").read_text(encoding="utf-8")
                self.assertIn("<!-- claims-header -->", readme)
                self.assertIn("hardware_verified", readme)

    def test_semantically_valid_tamper_rejected_by_request_binding_and_quarantined(self):
        class TamperDevice(H.OfflineValidationDevice):
            def __init__(self, off: int, delta: int):
                super().__init__()
                self._off = off
                self._delta = delta

            def submit_rv32(self, **kwargs):
                job = super().submit_rv32(**kwargs)
                result_buf = next(b for b in self.active.values() if b.name == "result")
                data = bytearray(self.dram.read(result_buf.local_addr, D.DIAG_BYTES))
                import struct
                w = struct.unpack_from("<I", data, self._off)[0]
                struct.pack_into("<I", data, self._off, (w + self._delta) & 0xFFFFFFFF)
                self.dram.write(result_buf.local_addr, bytes(data))
                return job

        for field_off, delta in ((D.D_OFF_TEST_OFFSET, 256), (D.D_OFF_POLL_LIMIT, 1)):
            device = TamperDevice(field_off, delta)
            res = H.run_validation(device, case="N1")
            self.assertFalse(res["ok"], (hex(field_off), res))
            self.assertFalse(res["validation_success"])
            self.assertFalse(res["may_reuse_resources"])
            self.assertEqual(res["resource_state"], "quarantined")
            self.assertEqual(device.freed, [])
            self.assertEqual(len(device.active), 6)

    def test_timeout_and_submit_errors_quarantine_without_free(self):
        # Post-kick timeout: program exits, diagnostics are timeout_unknown, not reusable.
        timeout_dev = H.OfflineValidationDevice(
            pre_kick_csr_sequence=[0], post_kick_csr_sequence=[0x80000000],
        )
        res = H.run_validation(timeout_dev, case="N0", poll_limit=3)
        self.assertFalse(res["ok"])
        self.assertFalse(res["validation_success"])
        self.assertFalse(res["engine_state_known"])
        self.assertFalse(res["may_reuse_resources"])
        self.assertEqual(res["resource_state"], "quarantined")
        self.assertEqual(timeout_dev.freed, [])
        self.assertEqual(len(timeout_dev.active), 5)
        self.assertEqual(D.parse_diagnostic(bytes.fromhex(res["diagnostic_hex"]))["task_state_code"],
                         D.TASK_TIMEOUT_UNKNOWN)

        class SubmitFailDevice(H.OfflineValidationDevice):
            def submit_rv32(self, **kwargs):
                raise RuntimeError("simulated transport failure")

        fail_dev = SubmitFailDevice()
        res2 = H.run_validation(fail_dev, case="N2")
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["resource_state"], "quarantined")
        self.assertEqual(fail_dev.freed, [])
        self.assertEqual(len(fail_dev.active), 6)
        self.assertIn("SUBMIT_FAILED", res2["reason"])

    def test_preflight_layout_failure_releases_without_submit(self):
        class HighHeapDevice(H.OfflineValidationDevice):
            def __init__(self):
                super().__init__()
                self.next_local = 0x80000  # approximates live heap local base >= 512 KiB

        dev = HighHeapDevice()
        res = H.run_validation(dev, case="N2")
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "preflight")
        self.assertEqual(res["resource_state"], "released")
        self.assertEqual(dev.freed and len(dev.freed), 6)
        self.assertEqual(dev.active, {})
        self.assertIsNone(dev.last_job)
        self.assertIn("SHADOW_OFFSET_EXCEEDS_NBUF_WINDOW", res["reason"])
        self.assertIsNone(res["diagnostic_hex"])

        # N0 has no DRAM shadow access, so it remains compatible with a high heap base.
        dev_n0 = HighHeapDevice()
        res_n0 = H.run_validation(dev_n0, case="N0")
        self.assertTrue(res_n0["ok"], res_n0)
        self.assertEqual(res_n0["request"]["test_offset"], D.GUARD_BYTES)
        self.assertEqual(res_n0["resource_state"], "released")
        self.assertEqual(len(dev_n0.freed), 5)

    def test_tampered_manifest_fails_before_alloc_or_submit(self):
        with tempfile.TemporaryDirectory(prefix="p2e_tamper_") as td:
            root = Path(td) / "r3"
            shutil.copytree(H.DEFAULT_R3_ARCHIVE, root)
            p = root / "N0" / "N0.image.bin"
            b = bytearray(p.read_bytes()); b[0] ^= 1; p.write_bytes(bytes(b))
            dev = H.OfflineValidationDevice()
            res = H.run_validation(dev, case="N0", archive_root=root)
            self.assertFalse(res["ok"])
            self.assertEqual(res["stage"], "preflight")
            self.assertIn("ARCHIVE_HASH_MISMATCH", res["reason"])
            self.assertEqual(dev.freed, [])
            self.assertEqual(dev.active, {})

    def test_result_block_is_explicitly_cleared_before_submit(self):
        class StaleResultDevice(H.OfflineValidationDevice):
            def alloc_dram(self, name, size, **kwargs):
                buf = super().alloc_dram(name, size, **kwargs)
                if name == "result":
                    self.dma_write(buf, b"\x5A" * size)
                return buf

        dev = StaleResultDevice()
        res = H.run_validation(dev, case="N0")
        self.assertTrue(res["ok"], res)
        self.assertEqual(dev.last_result_before_submit, b"\x00" * D.DIAG_BYTES)
        self.assertTrue(res["external_checks"]["result_block_cleared_before_submit"])

    def test_core_bank_must_match(self):
        for core_id, bank_id in ((0, 1), (1, 0), (2, 3)):
            dev = H.OfflineValidationDevice()
            res = H.run_validation(dev, case="N0", core_id=core_id, bank_id=bank_id)
            self.assertFalse(res["ok"])
            self.assertEqual(res["stage"], "preflight")
            self.assertIn("CORE_BANK_MISMATCH", res["reason"])
            self.assertEqual(dev.freed, [])
            self.assertEqual(dev.active, {})
        match = H.OfflineValidationDevice()
        ok = H.run_validation(match, case="N0", core_id=2, bank_id=2)
        self.assertTrue(ok["ok"], ok)

    def test_result_clear_requires_actual_readback_and_blocks_submit(self):
        class DirtyReadbackDevice(H.OfflineValidationDevice):
            def __init__(self):
                super().__init__()
                self.submitted = False

            def submit_rv32(self, **kwargs):
                self.submitted = True
                return super().submit_rv32(**kwargs)

            def dma_read(self, buf, size, *, offset=0):
                data = super().dma_read(buf, size, offset=offset)
                if buf.name == "result" and not self.submitted and size == D.DIAG_BYTES:
                    b = bytearray(data)
                    b[0] = 0x5A
                    return bytes(b)
                return data

        dirty = DirtyReadbackDevice()
        res = H.run_validation(dirty, case="N0")
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "prepare")
        self.assertIn("RESULT_CLEAR_VERIFY_FAILED", res["reason"])
        self.assertIsNone(dirty.last_job)
        self.assertFalse(dirty.submitted)
        self.assertEqual(dirty.active, {})
        self.assertEqual(len(dirty.freed), 5)
        self.assertEqual(res["resource_state"], "released")
        self.assertFalse(res["result_cleared_verified"])
        self.assertTrue(res["cleared_readback_hex"].startswith("5a"))

        class ReadbackFailDevice(DirtyReadbackDevice):
            def dma_read(self, buf, size, *, offset=0):
                if buf.name == "result" and not self.submitted and size == D.DIAG_BYTES:
                    raise RuntimeError("readback link failed")
                return H.OfflineValidationDevice.dma_read(self, buf, size, offset=offset)

        fail = ReadbackFailDevice()
        res2 = H.run_validation(fail, case="N0")
        self.assertFalse(res2["ok"])
        self.assertIn("RESULT_CLEAR_READBACK_FAILED", res2["reason"])
        self.assertIsNone(fail.last_job)
        self.assertTrue(res2["phase_trace"])
        self.assertEqual(fail.active, {})

    def test_request_is_persisted_before_submit_and_phases_recorded(self):
        with tempfile.TemporaryDirectory(prefix="p2e_frontier_") as td:
            out = Path(td) / "N0"

            class ObserveDevice(H.OfflineValidationDevice):
                def __init__(self):
                    super().__init__()
                    self.request_seen_at_submit = False
                    self.result_stage_at_submit = None
                    self.submit_enter_in_frontier = False

                def submit_rv32(self, **kwargs):
                    req = Path(out) / "request.json"
                    self.request_seen_at_submit = req.is_file()
                    snap = json.loads((Path(out) / "result.json").read_text(encoding="utf-8"))
                    self.result_stage_at_submit = snap.get("stage")
                    self.submit_enter_in_frontier = any(
                        p.get("phase") == "submit.enter" for p in snap.get("phase_trace", [])
                    )
                    return super().submit_rv32(**kwargs)

            dev = ObserveDevice()
            res = H.run_validation(dev, case="N0", out_dir=out)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["request_persisted_before_submit"])
            self.assertTrue(dev.request_seen_at_submit)
            self.assertEqual(dev.result_stage_at_submit, "submit")
            self.assertTrue(dev.submit_enter_in_frontier)
            persisted_req = json.loads((out / "request.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted_req["request_id"], res["request_id"])
            phases = [
                json.loads(line)["phase"]
                for line in (out / "phases.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for required in ("request.persisted", "prepare.done", "submit.enter",
                             "submit.returned", "result.done"):
                self.assertIn(required, phases)
            final = json.loads((out / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(final["ok"])
            self.assertTrue(final["result_cleared_verified"])

    def test_release_errors_are_recorded_as_release_error(self):
        class FreeFailDevice(H.OfflineValidationDevice):
            def __init__(self, fail_name: str, start_local: int = 0x10000):
                super().__init__()
                self.next_local = start_local
                self.fail_name = fail_name

            def free(self, buf):
                if buf.name == self.fail_name:
                    raise RuntimeError(f"free failed for {buf.name}")
                super().free(buf)

        # Pre-submit preflight failure path: high heap fails layout, then one free errors.
        pre = FreeFailDevice("arg", start_local=0x80000)
        res = H.run_validation(pre, case="N2")
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "preflight")
        self.assertEqual(res["resource_state"], "release_error")
        self.assertTrue(res["resource_errors"])
        self.assertNotEqual(res["resource_state"], "released")

        # Post-validation release failure: data validation passes, but release is not clean.
        post = FreeFailDevice("result")
        res2 = H.run_validation(post, case="N0")
        self.assertTrue(res2["validation_success"], res2)
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["resource_state"], "release_error")
        self.assertFalse(res2["may_reuse_resources"])
        self.assertTrue(res2["resource_errors"])

    def test_live_preflight_rejects_fp16_nan_pattern(self):
        class LooksLiveDevice(H.OfflineValidationDevice):
            is_offline = False

        dev = LooksLiveDevice()
        res = H.run_validation(dev, case="N0", seed=0x12345678, test_size=256)
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "preflight")
        self.assertIn("PATTERN_CONTAINS_FP16_NAN", res["reason"])
        self.assertEqual(dev.freed, [])
        self.assertEqual(dev.active, {})

    def test_cli_offline_single_case_archive(self):
        with tempfile.TemporaryDirectory(prefix="p2e_cli_") as td:
            out = Path(td) / "N0"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = H.main(["--case", "N0", "--offline", "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            doc = json.loads((out / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(doc["ok"])
            self.assertFalse(doc["hardware_verified"])
            self.assertEqual(doc["case"], "N0")


if __name__ == "__main__":
    unittest.main()
