#!/usr/bin/env python3
"""Offline tests for parameterized chain descriptors, per-expert markers, and default bucket."""
import copy
import inspect
import json
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_moe_chain as CH  # noqa: E402
import rk1828_moe_completion as MC  # noqa: E402
import rk1828_moe_sublayer as SL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402

SCRATCH = {"x_row": 0x100000, "xnative": 0x200000, "S": 0x300000,
           "Z": 0x400000, "F": 0x500000}
W = {"Wg": 0x600000, "Wu": 0x800000, "Wd": 0xA00000}
CHAIN_META = {"magic_hex": "0x4c314453", "op_count": 2175,
              "expected_polls": 16, "poll_limit": 25_000_000}


class ChainDescriptorOfflineTests(unittest.TestCase):
    def test_parameterized_chain_shapes_compile_with_markers(self):
        for ma, mb in CH.CHAIN_SHAPES:
            events = CH.build_chain_events(
                SCRATCH, f0_local=0x500000, f1_local=0x600000,
                marker_local=0x700000, param_table_local=0x110000, M0=ma, M1=mb)
            headers = [e for e in events if e.get("kind") == "w_table"]
            markers = [e for e in events if e.get("kind") == "marker"]
            self.assertEqual(len(headers), 8)
            self.assertEqual(len(markers), 2)
            self.assertEqual({int(e["offset"]) for e in headers}, set(CH.PARAM_TABLE_OFFSETS))
            self.assertTrue(all(int(e["table_local"]) == 0x110000 for e in headers))
            self.assertEqual([int(e["offset"]) for e in markers], [0, 32])
            img, meta = CH.compile_chain_descriptor(
                SCRATCH, f0_local=0x500000, f1_local=0x600000,
                marker_local=0x700000, param_table_local=0x110000, M0=ma, M1=mb)
            self.assertEqual(meta["descriptor_kind"], "chain2_param")
            self.assertEqual(meta["M_pair"], [ma, mb])
            self.assertEqual(meta["op_count"], 2175)
            self.assertEqual(meta["expected_polls"], 16)
            self.assertEqual([m["completed_ops"] for m in meta["marker_expected"]], [1094, 2175])
            self.assertEqual([m["polls_done"] for m in meta["marker_expected"]], [8, 16])
            self.assertEqual(meta["param_table_offsets"], list(CH.PARAM_TABLE_OFFSETS))
            self.assertEqual(meta["param_table_local"], 0x110000)
            for sentinel in (CH._SENT_WG, CH._SENT_WU, CH._SENT_WD, CH._SENT_X):
                self.assertNotIn(struct.pack("<I", sentinel), img)
            for base in (0x126A2A00, 0x126A2B00):
                audit = CH.branch_audit(img, base)
                self.assertTrue(audit["ok"], audit)

    def test_header_param_pack_order(self):
        core_items = {0: {"weights": {
            0: {"addrs": {"Wg": 0x1000, "Wu": 0x2000, "Wd": 0x3000}},
            1: {"addrs": {"Wg": 0x4000, "Wu": 0x5000, "Wd": 0x6000}},
        }}}
        vals, blob = CH.pack_chain_header_params(core_items, 0, 0, 1, 0x7000, 0x8000)
        self.assertEqual(vals, [0x1000, 0x2000, 0x3000, 0x7000, 0x4000, 0x5000, 0x6000, 0x8000])
        self.assertEqual(len(blob), 32)
        self.assertEqual(list(struct.unpack("<8I", blob)), vals)
        with self.assertRaises(RuntimeError):
            CH.pack_chain_header_params(core_items, 0, 0, 2, 0x7000, 0x8000)

    def test_pack_order_matches_compiled_event_offsets(self):
        core_items = {0: {"weights": {
            0: {"addrs": {"Wg": 0x1000, "Wu": 0x2000, "Wd": 0x3000}},
            1: {"addrs": {"Wg": 0x4000, "Wu": 0x5000, "Wd": 0x6000}},
        }}}
        vals, blob = CH.pack_chain_header_params(core_items, 0, 0, 1, 0x7000, 0x8000)
        table = list(struct.unpack("<8I", blob))
        events = CH.build_chain_events(
            SCRATCH, f0_local=0x500000, f1_local=0x600000,
            marker_local=0x700000, param_table_local=0x110000, M0=8, M1=8)
        # Event offsets must select the matching role from the packed table.
        wt_events = [e for e in events if e.get("kind") == "w_table"]
        xrow_offsets = [int(e["offset"]) for e in wt_events if e["addr"] == 0xFFF05054]
        weight_offsets = [int(e["offset"]) for e in wt_events if e["addr"] == 0xFFF01070]
        self.assertEqual(xrow_offsets, [12, 28])
        self.assertEqual(weight_offsets, [0, 4, 8, 16, 20, 24])
        self.assertEqual(table[xrow_offsets[0] // 4], 0x7000)
        self.assertEqual(table[xrow_offsets[1] // 4], 0x8000)
        self.assertEqual([table[i // 4] for i in weight_offsets],
                         [0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000])

    def test_chain_setup_uses_single_template_per_shape_not_pair_cache(self):
        class Backend:
            def dcache_maint(self, *a):
                return None

        class Buf:
            next_local = 0x126A2A00
            next_ep = 0x400000000

            def __init__(self, size):
                self.local_addr = Buf.next_local
                self.ep_paddr = Buf.next_ep
                self.size = size
                self.bank_id = 0
                Buf.next_local += ((int(size) + 255) // 256) * 256
                Buf.next_ep += ((int(size) + 255) // 256) * 256

        class Raw:
            def __init__(self):
                self.backend = Backend()
                self.writes = []

            def dma_write(self, ep, data, offset=0):
                self.writes.append((ep, offset, len(data)))

        raw = Raw()

        def alloc_fn(core, name, size, kind):
            b = Buf(size)
            b.bank_id = core
            return b

        core_items = {
            c: {"scratch": dict(SCRATCH)}
            for c in range(4)
        }
        rep = CH.setup_chain_session(raw, core_items, alloc_fn=alloc_fn, shapes=((8, 8),))
        self.assertEqual(rep["chain_descriptor_count"], 4)
        self.assertEqual(rep["chain_cold_pair_compile_count"], 0)
        self.assertEqual(rep["chain_descriptor_families"], ["M8M8"])
        for c in range(4):
            self.assertEqual(len(core_items[c]["chain"]["descriptors"]), 1)
            d = core_items[c]["chain"]["descriptors"][(8, 8)]
            self.assertEqual(d["meta"]["op_count"], 2175)
            self.assertTrue(d["branch_audit"]["ok"])
            self.assertEqual(len(core_items[c]["chain"]["slots"]), 2)


class MarkerAndValidatorOfflineTests(unittest.TestCase):
    def test_marker_parse_reset_and_validation(self):
        class Buf:
            ep_paddr = 0x2000

        class Raw:
            def __init__(self):
                self.mem = bytearray(64)

            def dma_write(self, ep, data, offset=0):
                self.mem[offset:offset + len(data)] = data

            def dma_read(self, ep, size, offset=0):
                return bytes(self.mem[offset:offset + size])

        raw = Raw()
        raw.mem[:] = b"\xAA" * 64
        rr = MC.reset_marker_buffer(raw, Buf(), total_bytes=64)
        self.assertEqual(rr["cleared_bytes"], 64)
        self.assertEqual(raw.mem, bytes(64))
        recs, blob = MC.read_marker_records(raw, Buf(), count=2)
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["magic_hex"], "0x00000000")
        tok = 25_000_123
        for i, (ops, polls) in enumerate([(1094, 8), (2175, 16)]):
            struct.pack_into("<5I", raw.mem, i * 32, ops, polls, tok, MC.MARKER_MAGIC, 0)
        recs, _ = MC.read_marker_records(raw, Buf(), count=2)
        v0 = MC.validate_marker_record(recs[0], expected_core=0, expected_token=tok,
                                       expected_completed_ops=1094, expected_polls_done=8)
        v1 = MC.validate_marker_record(recs[1], expected_core=0, expected_token=tok,
                                       expected_completed_ops=2175, expected_polls_done=16)
        self.assertTrue(v0["ok"], v0)
        self.assertTrue(v1["ok"], v1)
        for mutate, reason in [
            (lambda r: r.update(completed_ops=1093), "completed_ops"),
            (lambda r: r.update(polls_done=7), "polls_done"),
            (lambda r: r.update(poll_limit=tok - 1), "submission_token"),
            (lambda r: r.update(core_id_seen=1), "core_id_seen"),
            (lambda r: r.update(magic_hex="0x00000000"), "magic"),
        ]:
            bad = dict(recs[0]); mutate(bad)
            rep = MC.validate_marker_record(bad, expected_core=0, expected_token=tok,
                                            expected_completed_ops=1094, expected_polls_done=8)
            self.assertFalse(rep["ok"])
            self.assertIn(reason, rep["reasons"])

    def _plan_and_chain_records(self):
        plan = {"tasks": {
            0: {"core": 0, "expert": 0, "block_index": 0, "valid_rows": 2},
            1: {"core": 0, "expert": 1, "block_index": 0, "valid_rows": 8},
            2: {"core": 1, "expert": 64, "block_index": 0, "valid_rows": 4},
            3: {"core": 1, "expert": 65, "block_index": 0, "valid_rows": 1},
        }}
        recs = []
        for ri, (tids, core, tok, Ms) in enumerate([
            ([0, 1], 0, 25_000_001, [4, 8]),
            ([2, 3], 1, 25_000_002, [4, 4]),
        ]):
            hdr = {"magic_hex": "0x4c314453", "op_count": 2175, "status": 4,
                   "completed_ops": 2175, "last_csr7d0_hex": "0x80100155",
                   "poll_limit": tok, "core_id_seen": core, "polls_done": 16}
            hv = MC.validate_completion_header(hdr, expected_core=core, meta=CHAIN_META,
                                               expected_token=tok)
            mvs = []
            for mi, expected in enumerate(plan["tasks"] and [{"completed_ops": 1094, "polls_done": 8},
                                                             {"completed_ops": 2175, "polls_done": 16}]):
                mrec = {"index": mi, "offset": mi * 32,
                        "completed_ops": expected["completed_ops"],
                        "polls_done": expected["polls_done"],
                        "poll_limit": tok, "magic_hex": "0x57415443",
                        "core_id_seen": core}
                mv = MC.validate_marker_record(
                    mrec, expected_core=core, expected_token=tok,
                    expected_completed_ops=expected["completed_ops"],
                    expected_polls_done=expected["polls_done"])
                mv["offset"] = mi * 32
                mvs.append(mv)
            covered = []
            for mi, tid in enumerate(tids):
                task = plan["tasks"][tid]
                covered.append({
                    "task_id": tid, "core": core, "expert": task["expert"],
                    "block_index": task["block_index"], "valid_rows": task["valid_rows"],
                    "descriptor_M": Ms[mi], "marker_index": mi,
                    "marker_expected": {"completed_ops": [1094, 2175][mi],
                                        "polls_done": [8, 16][mi]},
                })
            recs.append({
                "request_id": "req0", "descriptor_kind": "chain2", "core": core,
                "covered_task_ids": list(tids), "covered_tasks": covered,
                "fresh_reset_verified": True, "freshness_mode": "token_reset",
                "submission_token": tok, "pre_submit_header": None,
                "post_submit_header": hdr, "completion_validation": hv,
                "marker_validations": mvs,
                "job": {"submit_status": 1, "wait_status": 0, "job_id": 100 + ri},
                "err_event_hex": "00" * 32,
            })
        return plan, recs

    def test_chain_records_pass_independent_task_coverage(self):
        plan, recs = self._plan_and_chain_records()
        rep = MC.validate_submission_records(recs, plan, request_id="req0")
        self.assertTrue(rep["ok"], rep["failures"][:3])
        self.assertEqual(rep["submitted_records"], 2)
        self.assertEqual(rep["logical_task_coverage"], 4)
        self.assertEqual(rep["unique_submissions"], 4)
        self.assertEqual(rep["expected_unique_submissions"], 4)

    def test_missing_marker_or_forged_marker_rejected(self):
        plan, recs = self._plan_and_chain_records()
        missing = copy.deepcopy(recs)
        missing[0]["marker_validations"] = missing[0]["marker_validations"][:1]
        rep = MC.validate_submission_records(missing, plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("missing_per_expert_marker",
                      {f.get("reason") for f in rep["failures"]})
        # A validator claim ok=True is insufficient if the raw marker record is wrong.
        forged = copy.deepcopy(recs)
        forged[0]["marker_validations"][1]["record"]["completed_ops"] = 2174
        self.assertTrue(forged[0]["marker_validations"][1]["ok"])
        rep = MC.validate_submission_records(forged, plan, request_id="req0")
        self.assertFalse(rep["ok"])
        bad = [f for f in rep["failures"]
               if f.get("reason") == "marker_completion_invalid" and f.get("task_id") == 1]
        self.assertTrue(bad)
        self.assertIn("completed_ops", bad[0]["reasons"])
        # First-stage failure remains visible while second task marker is still valid.
        self.assertFalse(any(f.get("task_id") == 2 and f.get("reason") == "marker_completion_invalid"
                             for f in rep["failures"]))

    def test_stale_marker_token_rejected_per_task(self):
        plan, recs = self._plan_and_chain_records()
        stale = copy.deepcopy(recs)
        stale[0]["marker_validations"][0]["record"]["poll_limit"] = 25_000_002
        self.assertTrue(stale[0]["marker_validations"][0]["ok"])
        rep = MC.validate_submission_records(stale, plan, request_id="req0")
        self.assertFalse(rep["ok"])
        reasons = {f.get("reason") for f in rep["failures"]}
        self.assertIn("marker_completion_invalid", reasons)
        self.assertIn("stale_marker_token_mismatch", reasons)
        stale_fail = [f for f in rep["failures"] if f.get("reason") == "stale_marker_token_mismatch"]
        self.assertEqual(stale_fail[0]["task_id"], 0)
        self.assertFalse(stale[0]["marker_validations"][1]["ok"] is False)

    def test_duplicate_coverage_and_malformed_chain_rejected(self):
        plan, recs = self._plan_and_chain_records()
        dup = copy.deepcopy(recs)
        # Second record claims task 0 again with same core while replacing task 2.
        dup[1]["covered_tasks"][0] = copy.deepcopy(recs[0]["covered_tasks"][0])
        dup[1]["covered_task_ids"][0] = 0
        rep = MC.validate_submission_records(dup, plan, request_id="req0")
        self.assertFalse(rep["ok"])
        self.assertIn("duplicate_task_coverage",
                      {f.get("reason") for f in rep["failures"]})
        self.assertIn("missing_submission",
                      {f.get("reason") for f in rep["failures"]})
        bad_len = copy.deepcopy(recs)
        bad_len[0]["covered_tasks"] = bad_len[0]["covered_tasks"][:1]
        bad_len[0]["covered_task_ids"] = bad_len[0]["covered_task_ids"][:1]
        bad_len[0]["marker_validations"] = bad_len[0]["marker_validations"][:1]
        rep = MC.validate_submission_records(bad_len, plan, request_id="req0")
        self.assertIn("chain2_covered_task_count",
                      {f.get("reason") for f in rep["failures"]})

    def test_marker_expectations_must_end_at_descriptor_end(self):
        plan, recs = self._plan_and_chain_records()
        bad = copy.deepcopy(recs)
        bad[0]["marker_validations"][1]["expected"]["completed_ops"] = 2173
        bad[0]["marker_validations"][1]["record"]["completed_ops"] = 2173
        rep = MC.validate_submission_records(bad, plan, request_id="req0")
        self.assertFalse(rep["ok"])
        reasons = {f.get("reason") for f in rep["failures"]}
        self.assertIn("last_marker_not_descriptor_end", reasons)

    def test_default_executor_bucket_integration_surface(self):
        params = inspect.signature(SL.execute_sublayer_request).parameters
        self.assertTrue(params["m4_bucket"].default)
        self.assertFalse(params["chain_mode"].default)
        setup_params = inspect.signature(SL._setup_baseline2_session).parameters
        self.assertTrue(setup_params["m4_bucket"].default)
        # Missing M4 descriptors must fail loudly rather than silently falling back.
        with self.assertRaises(RuntimeError):
            SL.run_routed_device_fast(None, {c: {} for c in range(4)}, {"rounds": [], "tasks": {}},
                                      None, None, {}, Path("/tmp"), token_source=None)


if __name__ == "__main__":
    unittest.main()
