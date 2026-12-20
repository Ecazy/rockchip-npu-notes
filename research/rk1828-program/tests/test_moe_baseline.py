#!/usr/bin/env python3
"""Offline negative tests for per-submission descriptor completion evidence."""
import copy, json, struct, sys, unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import rk1828_moe_baseline as MB  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_dispatch as MD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402

E = ROOT / "results/2026-12-19-moe-stage-e"


def _full_image_and_meta():
    base = {"x_row": 0x100000, "xnative": 0x110000, "S": 0x120000, "Z": 0x130000,
            "F": 0x140000, "Wg": 0x200000, "Wu": 0x400000, "Wd": 0x600000}
    events, _ = ME.plan_buffers_and_events("full", base, M=8)
    img = ME.compile_plan(events)
    return img, MC.descriptor_meta_from_image(img)


class CompletionHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img, cls.meta = _full_image_and_meta()

    def test_compiled_meta_and_fresh_header(self):
        self.assertEqual(self.meta["op_count"], 1094)
        self.assertEqual(self.meta["expected_polls"], 8)
        fresh = MC.fresh_telemetry_bytes(self.meta)
        self.assertEqual(len(fresh), 32)
        hdr = RD.parse_l1_descriptor_header(b"RV32" + b"\x00" * (0x40 - 4) + fresh)
        self.assertEqual(hdr["status"], 0)
        self.assertEqual(hdr["completed_ops"], 0)
        self.assertEqual(hdr["polls_done"], 0)
        self.assertEqual(hdr["core_id_seen"], 0)

    def test_validate_completion_header_rejects_short_timeout_stale_core_polls(self):
        ok = {"magic_hex": "0x4c314453", "op_count": 1094, "status": 4,
              "completed_ops": 1094, "last_csr7d0_hex": "0x80100155",
              "poll_limit": 25000000, "core_id_seen": 2, "polls_done": 8}
        self.assertTrue(MC.validate_completion_header(ok, expected_core=2, meta=self.meta)["ok"])
        for mutate, reason in [
            (lambda h: h.update(status=2), "status_not_4"),
            (lambda h: h.update(completed_ops=1071), "completed_ops_not_all"),
            (lambda h: h.update(magic_hex="0x00000000"), "magic"),
            (lambda h: h.update(core_id_seen=1), "core_id_seen"),
            (lambda h: h.update(polls_done=7), "polls_done"),
            (lambda h: h.update(last_csr7d0_hex="0x00000000"), "last_csr7d0_zero"),
            (lambda h: h.update(op_count=1080), "op_count"),
        ]:
            bad = copy.deepcopy(ok); mutate(bad)
            rep = MC.validate_completion_header(bad, expected_core=2, meta=self.meta)
            self.assertFalse(rep["ok"])
            self.assertIn(reason, rep["reasons"])

    def test_reset_descriptor_telemetry_clears_stale_success(self):
        class Backend:
            def __init__(self, mem): self.mem = mem
            def dcache_maint(self, *a): return None
        class Buf: ep_paddr = 0x2000
        class Raw:
            def __init__(self, img):
                self.mem = bytearray(img[:0x200]); self.backend = Backend(self.mem)
            def dma_write(self, ep, data, offset=0):
                self.mem[offset:offset + len(data)] = data
            def inline_read(self, ep, size): return bytes(self.mem[:size])
        # Put a stale successful header in the image.
        img = bytearray(self.img)
        struct.pack_into("<8I", img, 0x40, 0x4C314453, 1094, 4, 1094, 0x80100155, 25000000, 2, 8)
        raw = Raw(bytes(img))
        pre_stale = RD.parse_l1_descriptor_header(raw.inline_read(0, 0x60))
        self.assertEqual(pre_stale["status"], 4)
        rec = MC.reset_descriptor_telemetry(raw, Buf(), self.meta, verify=True)
        self.assertTrue(rec["reset_verified"])
        self.assertEqual(rec["pre_submit_header"]["status"], 0)
        self.assertEqual(rec["pre_submit_header"]["completed_ops"], 0)
        self.assertEqual(rec["pre_submit_header"]["polls_done"], 0)
        # Code/payload beyond the 32-byte telemetry header must be unchanged.
        self.assertEqual(raw.mem[0x60:], self.img[0x60:0x200])

    def test_validate_completion_header_expected_token_and_wrong_token(self):
        tok = 25_000_123
        ok = {"magic_hex": "0x4c314453", "op_count": 1094, "status": 4,
              "completed_ops": 1094, "last_csr7d0_hex": "0x80100155",
              "poll_limit": tok, "core_id_seen": 2, "polls_done": 8}
        self.assertTrue(MC.validate_completion_header(
            ok, expected_core=2, meta=self.meta, expected_token=tok)["ok"])
        # A matching numeric token is insufficient if the telemetry fields are stale/failed.
        for mutate, reason in [
            (lambda h: h.update(poll_limit=tok - 1), "submission_token"),
            (lambda h: h.update(poll_limit=25000000), "submission_token"),
            (lambda h: h.update(status=2), "status_not_4"),
            (lambda h: h.update(completed_ops=1093), "completed_ops_not_all"),
        ]:
            bad = copy.deepcopy(ok); mutate(bad)
            rep = MC.validate_completion_header(bad, expected_core=2, meta=self.meta,
                                                expected_token=tok)
            self.assertFalse(rep["ok"])
            self.assertIn(reason, rep["reasons"])
        # Legacy mode (no expected_token) still requires the original poll limit.
        self.assertTrue(MC.validate_completion_header(
            {**ok, "poll_limit": 25000000}, expected_core=2, meta=self.meta)["ok"])
        self.assertIn("poll_limit", MC.validate_completion_header(
            ok, expected_core=2, meta=self.meta)["reasons"])

    def test_token_fast_reset_writes_32b_without_dcache_maint(self):
        class Backend:
            def __init__(self): self.maint = []
            def dcache_maint(self, *a): self.maint.append(a)
        class Buf: ep_paddr = 0x2000
        class Raw:
            def __init__(self, img):
                self.mem = bytearray(img[:0x200]); self.backend = Backend()
            def dma_write(self, ep, data, offset=0):
                self.mem[offset:offset + len(data)] = data
        raw = Raw(self.img)
        tok = 25_000_777
        rec = MC.reset_descriptor_telemetry_fast(
            raw, Buf(), self.meta, verify=False, token=tok, dcache_maint=False)
        self.assertTrue(rec["fresh_reset_verified"])
        self.assertEqual(rec["freshness_mode"], "token_reset")
        self.assertEqual(rec["submission_token"], tok)
        self.assertFalse(rec["dcache_maint_used"])
        self.assertEqual(raw.backend.maint, [])
        self.assertEqual(raw.mem[0x40:0x60],
                         MC.fresh_telemetry_bytes(self.meta, poll_limit_override=tok))
        self.assertEqual(raw.mem[0:0x40], self.img[0:0x40])
        self.assertEqual(raw.mem[0x60:], self.img[0x60:0x200])
        # Header fields after a token reset must still be zero-status until submit.
        pre = RD.parse_l1_descriptor_header(bytes(raw.mem[0:0x60]))
        self.assertEqual(pre["status"], 0)
        self.assertEqual(pre["completed_ops"], 0)
        self.assertEqual(pre["poll_limit"], tok)


@unittest.skipUnless((E / "routes/hot8_balanced/X.npy").exists(), "Stage-E routes not prepared")
class SubmissionRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img, cls.meta = _full_image_and_meta()
        d = E / "routes/hot8_balanced"
        cls.X = np.load(d / "X.npy"); cls.ids = np.load(d / "ids.npy"); cls.alpha = np.load(d / "alpha.npy")
        cls.slot_ref = np.load(d / "reference/slot_F.npy")
        cls.plan = MD.dispatch_plan(cls.X, cls.ids, cls.alpha, resident_by_core=MB.FULL_RESIDENT_BY_CORE)

    def _records(self):
        pre = {"magic_hex": "0x4c314453", "op_count": 1094, "status": 0,
               "completed_ops": 0, "last_csr7d0_hex": "0x00000000",
               "poll_limit": 25000000, "core_id_seen": 0, "polls_done": 0}
        post = {"magic_hex": "0x4c314453", "op_count": 1094, "status": 4,
                "completed_ops": 1094, "last_csr7d0_hex": "0x80100155",
                "poll_limit": 25000000, "core_id_seen": 0, "polls_done": 8}
        recs = []
        for ri, r in enumerate(self.plan["rounds"]):
            for tid in r["tasks"]:
                task = self.plan["tasks"][tid]
                core = int(task["core"])
                p = dict(post); p["core_id_seen"] = core
                recs.append({
                    "request_id": "req0", "route": "hot8_balanced", "round": int(r["round"]),
                    "job_id": 100 + ri, "task_id": tid, "core": core,
                    "expert": int(task["expert"]), "block_index": int(task["block_index"]),
                    "valid_rows": int(task["valid_rows"]),
                    "fresh_reset_verified": True, "pre_submit_header": dict(pre),
                    "post_submit_header": p,
                    "completion_validation": MC.validate_completion_header(p, expected_core=core, meta=self.meta),
                    "job": {"submit_status": 1, "wait_status": 0, "job_id": 100 + ri},
                    "err_event_hex": "00" * 32,
                })
        return recs

    def test_valid_records_pass(self):
        recs = self._records()
        self.assertEqual(len(recs), 32)
        rep = MC.validate_submission_records(recs, self.plan, request_id="req0")
        self.assertTrue(rep["ok"], rep["failures"][:3])
        self.assertEqual(rep["unique_submissions"], 32)

    def test_first_block_failure_not_masked_by_last_block_success(self):
        recs = self._records()
        # Find first and last block records of the same expert descriptor.
        same = [r for r in recs if r["core"] == 0 and r["expert"] == 0]
        self.assertGreaterEqual(len(same), 2)
        first = same[0]; last = same[-1]
        self.assertEqual(first["block_index"], 0)
        self.assertGreater(last["block_index"], 0)
        first["fresh_reset_verified"] = True
        first["post_submit_header"]["status"] = 2
        first["post_submit_header"]["completed_ops"] = 1071
        first["completion_validation"] = MC.validate_completion_header(
            first["post_submit_header"], expected_core=0, meta=self.meta)
        rep = MC.validate_submission_records(recs, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertTrue(any(f.get("task_id") == first["task_id"] and
                            f.get("reason") == "descriptor_completion_invalid"
                            for f in rep["failures"]))
        # Last block remains valid but must not hide the first failure.
        self.assertTrue(last["completion_validation"]["ok"])

    def test_stale_success_header_detected(self):
        recs = self._records()
        recs[0]["fresh_reset_verified"] = False
        recs[0]["pre_submit_header"]["status"] = 4
        recs[0]["pre_submit_header"]["completed_ops"] = 1094
        rep = MC.validate_submission_records(recs, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        reasons = {f.get("reason") for f in rep["failures"]}
        self.assertIn("freshness_not_verified", reasons)
        self.assertIn("stale_or_missing_pre_header", reasons)

    def test_duplicate_missing_and_failed_job_or_err_event(self):
        recs = self._records()
        # Duplicate submission record.
        rep = MC.validate_submission_records(recs + [copy.deepcopy(recs[0])], self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertTrue(any(f.get("reason") == "duplicate_submission" for f in rep["failures"]))
        # Missing submission record.
        rep = MC.validate_submission_records(recs[:-1], self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertTrue(any(f.get("reason") == "missing_submission" for f in rep["failures"]))
        # Failed job / non-zero err_event.
        bad = self._records(); bad[0]["job"]["wait_status"] = -110
        bad[1]["err_event_hex"] = "01" + "00" * 31
        rep = MC.validate_submission_records(bad, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        reasons = {f.get("reason") for f in rep["failures"]}
        self.assertIn("job_status_failed", reasons)
        self.assertIn("err_event_nonzero", reasons)

    def _token_records(self):
        recs = self._records()
        tok = 25_000_000
        for rec in recs:
            tok += 1
            rec["freshness_mode"] = "token_reset"
            rec["submission_token"] = tok
            rec["pre_submit_header"] = None
            rec["fresh_reset_verified"] = True
            rec["post_submit_header"]["poll_limit"] = tok
            rec["completion_validation"] = MC.validate_completion_header(
                rec["post_submit_header"], expected_core=rec["core"], meta=self.meta,
                expected_token=tok)
        return recs

    def test_token_records_pass_without_pre_submit_readback(self):
        recs = self._token_records()
        self.assertTrue(all(r["pre_submit_header"] is None for r in recs))
        self.assertTrue(all(r["freshness_mode"] == "token_reset" for r in recs))
        rep = MC.validate_submission_records(recs, self.plan, request_id="req0")
        self.assertTrue(rep["ok"], rep["failures"][:3])
        self.assertEqual(rep["unique_submissions"], 32)

    def test_token_stale_duplicate_missing_and_wrong_header_rejected(self):
        base = self._token_records()
        # Missing token cannot establish freshness even with a success header.
        missing = copy.deepcopy(base)
        missing[0]["submission_token"] = None
        rep = MC.validate_submission_records(missing, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("missing_or_small_submission_token",
                      {f.get("reason") for f in rep["failures"]})
        # Small/legacy poll_limit value is not a valid submission token.
        small = copy.deepcopy(base)
        small[0]["submission_token"] = 25000000
        small[0]["post_submit_header"]["poll_limit"] = 25000000
        small[0]["completion_validation"] = MC.validate_completion_header(
            small[0]["post_submit_header"], expected_core=small[0]["core"],
            meta=self.meta, expected_token=25000000)
        rep = MC.validate_submission_records(small, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("missing_or_small_submission_token",
                      {f.get("reason") for f in rep["failures"]})
        # Duplicate token across two task records is rejected.
        dup = copy.deepcopy(base)
        dup[1]["submission_token"] = dup[0]["submission_token"]
        dup[1]["post_submit_header"]["poll_limit"] = dup[0]["submission_token"]
        dup[1]["completion_validation"] = MC.validate_completion_header(
            dup[1]["post_submit_header"], expected_core=dup[1]["core"], meta=self.meta,
            expected_token=dup[0]["submission_token"])
        rep = MC.validate_submission_records(dup, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("duplicate_submission_token",
                      {f.get("reason") for f in rep["failures"]})
        # Wrong token field in the post-submit header is a stale success header.
        wrong = copy.deepcopy(base)
        wrong[0]["post_submit_header"]["poll_limit"] -= 1
        wrong[0]["completion_validation"] = MC.validate_completion_header(
            wrong[0]["post_submit_header"], expected_core=wrong[0]["core"],
            meta=self.meta, expected_token=wrong[0]["submission_token"])
        self.assertFalse(wrong[0]["completion_validation"]["ok"])
        self.assertIn("submission_token", wrong[0]["completion_validation"]["reasons"])
        rep = MC.validate_submission_records(wrong, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        reasons = {f.get("reason") for f in rep["failures"]}
        self.assertIn("stale_success_header_token_mismatch", reasons)
        self.assertIn("descriptor_completion_invalid", reasons)
        # A full stale success header from an older submission has old token/status=4:
        # token mismatch is caught even though the header looks like a successful run.
        stale = copy.deepcopy(base)
        stale[0]["post_submit_header"]["poll_limit"] = base[1]["submission_token"]
        stale[0]["completion_validation"] = MC.validate_completion_header(
            stale[0]["post_submit_header"], expected_core=stale[0]["core"],
            meta=self.meta, expected_token=stale[0]["submission_token"])
        rep = MC.validate_submission_records(stale, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("stale_success_header_token_mismatch",
                      {f.get("reason") for f in rep["failures"]})
        # Freshness flag false is still rejected even when the token matches.
        unfresh = copy.deepcopy(base)
        unfresh[0]["fresh_reset_verified"] = False
        rep = MC.validate_submission_records(unfresh, self.plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("freshness_not_verified",
                      {f.get("reason") for f in rep["failures"]})

    def test_missing_and_duplicate_slot_outputs_rejected(self):
        outs = {}
        for tid, task in self.plan["tasks"].items():
            outs[tid] = np.asarray([self.slot_ref[int(r["token"]), int(r["slot"])].astype(np.float16)
                                    for r in task["rows"]], dtype=np.float16)
        assembled = MD.assemble_slot_outputs(self.plan, outs)
        self.assertEqual(assembled["coverage_count"], 256)
        with self.assertRaises(KeyError):
            missing_task = dict(outs); missing_task.pop(next(iter(missing_task)))
            MD.assemble_slot_outputs(self.plan, missing_task)
        # Duplicate token/slot mapping in plan must be rejected even if task outputs exist.
        pdup = copy.deepcopy(self.plan)
        tids = list(pdup["tasks"])
        src_row = pdup["tasks"][tids[0]]["rows"][0]
        pdup["tasks"][tids[1]]["rows"][0].update({"token": src_row["token"], "slot": src_row["slot"]})
        with self.assertRaises(ValueError):
            MD.assemble_slot_outputs(pdup, outs)


if __name__ == "__main__":
    unittest.main()
