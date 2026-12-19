#!/usr/bin/env python3
"""Parser/attribution tests for rk1828_command_scan.py.

These are pure-data tests: they feed synthetic instruction records into the
scanner and assert that the constant tracker refuses to attribute a store when
the register state cannot be proven.  They exist because an earlier revision of
this tool silently carried a `lui` value across undecodable words and calls and
mis-attributed MMIO stores.

Run: python3 -m unittest discover -s research/rk1828-program/tests -p 'test_*.py'
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

import rk1828_command_scan as scan  # noqa: E402


def I(pc, mnemonic, ops="", unknown=False):
    return {"pc": pc, "mnemonic": mnemonic, "ops": ops, "unknown": unknown}


class AttributionTests(unittest.TestCase):
    def test_store_attributed_when_base_is_proven(self):
        insns = [I(0x100, "lui", "a0, 1048321"),          # 0xfff01000 = CNA
                 I(0x104, "sw", "a1, 32(a0)")]
        r = scan.scan(insns)
        self.assertEqual(len(r["scalars"]), 1)
        self.assertEqual(r["scalars"][0]["block"], "CNA+0x20")

    def test_undecodable_word_invalidates_base(self):
        insns = [I(0x100, "lui", "a0, 1048321"),
                 I(0x104, "<unknown>", "", unknown=True),
                 I(0x108, "sw", "a1, 32(a0)")]
        r = scan.scan(insns)
        self.assertEqual(len(r["scalars"]), 0)
        self.assertEqual(r["unresolved"], 1)

    def test_call_invalidates_base(self):
        insns = [I(0x100, "lui", "a0, 1048321"),
                 I(0x104, "jal", "ra, 0x200"),
                 I(0x108, "sw", "a1, 32(a0)")]
        r = scan.scan(insns)
        self.assertEqual(len(r["scalars"]), 0)
        self.assertEqual(r["unresolved"], 1)

    def test_branch_join_invalidates_base(self):
        insns = [I(0x100, "lui", "a0, 1048321"),
                 I(0x104, "beq", "a2, a3, 0x120"),
                 I(0x108, "sw", "a1, 32(a0)")]
        r = scan.scan(insns)
        self.assertEqual(len(r["scalars"]), 0)

    def test_vector_store_without_offset_operand(self):
        insns = [I(0x100, "lui", "t4, 1048324"),          # 0xfff04000 = DPU
                 I(0x104, "addi", "t6, t4, 16"),
                 I(0x108, "vsetvli", "zero, a5, e32, m8, ta, ma"),
                 I(0x10c, "vse32.v", "v8, (t6)")]
        r = scan.scan(insns)
        self.assertEqual(len(r["vectors"]), 1)
        self.assertEqual(r["vectors"][0]["block"], "DPU+0x10")
        self.assertEqual(r["vectors"][0]["vl"], "dynamic:a5")

    def test_unknown_source_drops_only_destination(self):
        # t4's value comes from auipc (not modeled); t6 must survive.
        insns = [I(0x100, "lui", "t6, 1048323"),          # 0xfff03000 = CORE
                 I(0x104, "auipc", "t4, 17"),
                 I(0x108, "addi", "t3, t4, 236"),
                 I(0x10c, "sw", "t3, 32(t6)")]
        r = scan.scan(insns)
        self.assertEqual(len(r["scalars"]), 1)
        self.assertEqual(r["scalars"][0]["block"], "CORE+0x20")


class SegmentTests(unittest.TestCase):
    def test_segments_split_at_poll_csr(self):
        insns = [I(0x100, "lui", "a0, 1048321"),
                 I(0x104, "sw", "a1, 32(a0)"),
                 I(0x108, "csrr", "t3, 2000"),
                 I(0x10c, "lui", "a0, 1048321"),
                 I(0x110, "sw", "a1, 32(a0)"),
                 I(0x114, "csrr", "t3, 2000")]
        r = scan.scan(insns)
        self.assertEqual(r["poll_csr_count"], 2)
        self.assertEqual(len(r["segments"]), 3)
        self.assertEqual(r["segments"][0]["vector_stores"], 0)
        self.assertEqual(r["segments"][0]["basis"], "entry")
        self.assertEqual(r["segments"][1]["basis"],
                         "linear-order; opens at previous poll-csr")

    def test_non_uniform_segment_counts_are_reported(self):
        # One segment with a vector store, one without: the scanner must not
        # force a single template.
        insns = [I(0x100, "lui", "t4, 1048324"),
                 I(0x104, "vsetivli", "zero, 4, e32, m8, ta, ma"),
                 I(0x108, "vse32.v", "v8, (t4)"),
                 I(0x10c, "csrr", "t3, 2000"),
                 I(0x110, "csrr", "t3, 2000")]
        r = scan.scan(insns)
        # entry segment holds the vector store; the two segments opened by the
        # poll-csr reads hold none.
        self.assertEqual(r["segment_vector_store_counts"], {0: 2, 1: 1})


class ParseTests(unittest.TestCase):
    def test_unknown_lines_are_kept_as_events(self):
        text = ("    aae0:\t\tlui\tt0, 1048322\n"
                "    aae4:\t\t<unknown>\n"
                "    aae8:\t\tsw\ta1, 32(t0)\n")
        insns, unknown = scan.parse_llvm(text)
        self.assertEqual(unknown, 1)
        self.assertEqual([i["unknown"] for i in insns], [False, True, False])

    def test_decimal_and_hex_immediates(self):
        self.assertEqual(scan._imm("1048322"), 0xFFF02)
        self.assertEqual(scan._imm("0xfff02"), 0xFFF02)
        self.assertEqual(scan._imm("-1372"), -1372)


class TableTrackingTests(unittest.TestCase):
    """The task-table analyser must not invent a source address it cannot prove."""

    def _insns(self, rows):
        return [I(*r) for r in rows]

    def test_auipc_plus_addi_resolves_table_slot(self):
        import rk1828_tasktable as tt
        insns = self._insns([
            (0x1000, "auipc", "a3, 15"),
            (0x1004, "addi", "t0, a3, -1096"),
            (0x1008, "li", "a5, 32"),
            (0x100c, "vsetvli", "zero, a5, e32, m8, ta, ma"),
            (0x1010, "vle32.v", "v8, (t0)"),
            (0x1014, "lui", "a1, 1048324"),
            (0x1018, "addi", "a3, a1, 16"),
            (0x101c, "vse32.v", "v8, (a3)"),
        ])
        r = tt.track(insns)
        self.assertEqual(len(r["pairs"]), 1)
        self.assertEqual(r["pairs"][0]["dst"], "DPU+0x10")
        self.assertEqual(r["pairs"][0]["src"], (0x1000 + (15 << 12) - 1096) & 0xFFFFFFFF)
        self.assertEqual(r["pairs"][0]["vl"], "32")

    def test_control_transfer_clears_table_pointer(self):
        import rk1828_tasktable as tt
        insns = self._insns([
            (0x1000, "auipc", "a3, 15"),
            (0x1004, "jal", "ra, 0x200"),
            (0x1008, "addi", "t0, a3, -1096"),
            (0x100c, "vle32.v", "v8, (t0)"),
        ])
        r = tt.track(insns)
        self.assertEqual(len(r["pairs"]), 0)


class PatchToolTests(unittest.TestCase):
    """The patch tool must refuse a stale expectation and must report only real diffs."""

    def _image(self, tmp):
        import rk1828_patch as pt
        data = bytearray(0x1000)
        data[0:4] = b"RKNX"
        data[0x380:0x388] = b"RKNX_SUB"
        data[0x900:0x904] = bytes.fromhex("51208040")
        path = os.path.join(tmp, "m.rknn")
        open(path, "wb").write(bytes(data))
        return pt, path

    def test_refuses_stale_expectation(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pt, path = self._image(td)
            with self.assertRaises(SystemExit):
                pt.apply(path, [{"offset": 0x900, "expect": "deadbeef",
                                 "new": "deadbeee"}], os.path.join(td, "o.rknn"))

    def test_reports_only_changed_bytes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            pt, path = self._image(td)
            rep = pt.apply(path, [{"offset": 0x900, "expect": "51208040",
                                   "new": "51208140"}], os.path.join(td, "o.rknn"))
            self.assertEqual(rep["diff_ranges"], [{"start": "0x902", "length": 1}])
            self.assertTrue(rep["diff_matches_declared"])


class ProbeParserTests(unittest.TestCase):
    """The runtime-log parser must not invent stages it did not see."""

    LINE = ("D RKNNAPI(1): submodel[0] checksum: 35044, fbs size: 1536, "
            "const size: 182272, padding size: 8\n"
            "D RKNNAPI(1): model desc checksum: 62441, size: 2528\n"
            "E RKNNAPI(1): rknn3_outputs_get, msg_finish fail, result = 1(ACK_FAIL)\n")

    def test_parses_sizes_and_failure(self):
        import rknn3_probe
        o = rknn3_probe.parse(self.LINE)
        self.assertEqual(o["model_desc"]["size"], 2528)
        self.assertEqual(o["submodels"][0]["fbs_size"], 1536)
        self.assertEqual(o["submodels"][0]["const_size"], 182272)
        self.assertEqual(o["msg_finish"]["name"], "ACK_FAIL")
        self.assertNotIn("output_checksum", o)

    def test_success_log_has_no_msg_finish(self):
        import rknn3_probe
        o = rknn3_probe.parse("Loop 1 output[0] baseline checksum: 0x15ad8318e64ce586\n")
        self.assertEqual(o["output_checksum"], "0x15ad8318e64ce586")
        self.assertNotIn("msg_finish", o)


def _fb_block(root_off, soff, vlen, vsize, offs, extra=b""):
    """Build a synthetic FlatBuffers-like block for bounds tests."""
    import struct
    n = 64 + len(extra)
    buf = bytearray(n)
    struct.pack_into("<I", buf, 0, root_off)
    root = root_off
    struct.pack_into("<i", buf, root, soff)
    vt = root - soff
    if 0 <= vt and vt + 4 <= n:
        struct.pack_into("<HH", buf, vt, vlen, vsize)
        for i, o in enumerate(offs):
            if vt + 6 + 2 * i <= n:
                struct.pack_into("<H", buf, vt + 4 + 2 * i, o)
    if extra:
        buf[n - len(extra):] = extra
    return bytes(buf)


class FbsBoundsTests(unittest.TestCase):
    """The scanner must refuse to report `valid` for out-of-object fields."""

    def test_field_outside_object_is_rejected(self):
        import rk1828_fbs_scan as fb
        # root=16, object_size=8, one field at offset 12 -> outside the object
        buf = _fb_block(16, 16, 6, 8, [12])
        with self.assertRaises(fb.Bad):
            fb.scan_table(buf, 16, len(buf))

    def test_vtable_after_table_is_allowed(self):
        import rk1828_fbs_scan as fb
        # negative soffset -> shared vtable placed after the table
        buf = _fb_block(16, -16, 6, 8, [4])
        t = fb.scan_table(buf, 16, len(buf))
        self.assertGreater(t["vtable"], t["root"])

    def test_truncated_buffer_fails_structured(self):
        import rk1828_fbs_scan as fb
        with self.assertRaises(fb.Bad):
            fb.scan_table(b"\x10\x00\x00\x00", 16, 4)

    def test_root_outside_block_fails_structured(self):
        import tempfile, os, json
        import rk1828_fbs_scan as fb
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "m.rknn")
            open(p, "wb").write(b"\x00" * 64)
            r = fb.scan(p, 0, 64, None)
            self.assertFalse(r["checks"]["valid"])
            self.assertIn("reason", r["checks"])


def _fb_block_tail(off_in_obj, obj_size, tail_byte):
    """Object whose last byte is `tail_byte`; bytes after the object are 0xab."""
    import struct
    buf = bytearray(64)
    struct.pack_into("<I", buf, 0, 16)
    struct.pack_into("<i", buf, 16, 12)      # vtable at 4
    struct.pack_into("<HH", buf, 4, 6, obj_size)
    struct.pack_into("<H", buf, 8, off_in_obj)   # vtable field entry at vt+4 = 8
    buf[16 + obj_size - 1] = tail_byte
    for i in range(16 + obj_size, len(buf)):
        buf[i] = 0xAB
    return bytes(buf)


class FbsWidthTests(unittest.TestCase):
    """Reads must never widen past the object's end."""

    def test_last_byte_field_is_one_byte_not_u16(self):
        import rk1828_fbs_scan as fb
        buf = _fb_block_tail(7, 8, 0x12)      # field at object offset 7, object size 8
        t = fb.scan_table(buf, 16, len(buf))
        f = t["fields"][0]
        self.assertEqual(f["width"], 1)
        self.assertEqual(f["u8"], 0x12)       # must not be 0xab12
        self.assertNotIn("u16", f)

    def test_object_at_buffer_end_still_reads_last_byte(self):
        import rk1828_fbs_scan as fb
        buf = _fb_block_tail(7, 8, 0x34)[:24]  # truncate right after the object
        t = fb.scan_table(buf, 16, len(buf))
        self.assertEqual(t["fields"][0]["u8"], 0x34)

    def test_two_byte_field_uses_u16(self):
        import rk1828_fbs_scan as fb
        buf = _fb_block_tail(6, 8, 0x56)
        t = fb.scan_table(buf, 16, len(buf))
        self.assertEqual(t["fields"][0]["width"], 2)
        self.assertIn("u16", t["fields"][0])


class FbsTreeCandidateTests(unittest.TestCase):
    """A structural shape match must never be reported as a certified reference."""

    def test_scalar_pointing_at_valid_bytes_stays_a_candidate(self):
        import struct
        import rk1828_fbs_tree as tt
        # root table at 16, one 4-byte field whose value 12 happens to point at
        # bytes that look like a 1-element vector.  The field may simply be 12.
        buf = bytearray(64)
        struct.pack_into("<I", buf, 0, 16)
        struct.pack_into("<i", buf, 16, 12)          # vtable at 4
        struct.pack_into("<HH", buf, 4, 6, 8)        # vlen=6, objsize=8
        struct.pack_into("<H", buf, 8, 4)            # field 0 at object offset 4
        struct.pack_into("<I", buf, 20, 12)          # field value = 12
        struct.pack_into("<I", buf, 20 + 12, 1)      # at the candidate target: looks like a vector
        r = tt.walk(bytes(buf), len(buf), 16)
        kinds = [e["kind"] for e in r["edges"]]
        self.assertIn("candidate", kinds)
        self.assertNotIn("child_vector", kinds)
        self.assertNotIn("child_table", kinds)
        self.assertEqual(r["certified_edges"], 0)
        self.assertFalse(r["tree_complete"])


class DepsTrackerTests(unittest.TestCase):
    """Register state must be invalidated on overwrite; no register-as-immediate."""

    def _run(self, rows):
        import rk1828_deps as nd
        insns = [I(*r) for r in rows]
        return nd.collect(insns)

    def test_inplace_addi_keeps_base(self):
        g = self._run([(0x1000, "auipc", "a0, 1"),
                       (0x1004, "addi", "a0, a0, -904"),
                       (0x1008, "lw", "a2, 4(a0)")])
        self.assertEqual(g["reads"][-1]["evidence"], "proved")

    def test_lw_dest_equal_to_base_still_resolves_address(self):
        g = self._run([(0x1000, "auipc", "a0, 1"),
                       (0x1004, "lw", "a0, 4(a0)")])
        self.assertEqual(g["reads"][-1]["evidence"], "proved")

    def test_sw_keeps_source_state(self):
        g = self._run([(0x1000, "auipc", "a0, 1"),
                       (0x1004, "addi", "a1, zero, 7"),
                       (0x1008, "sw", "a0, 0(a1)"),
                       (0x100c, "lw", "a2, 4(a0)")])
        self.assertEqual(g["reads"][-1]["evidence"], "proved")

    def test_lw_overwrites_auipc_base(self):
        g = self._run([(0x1000, "auipc", "a0, 1"),
                       (0x1004, "lw", "a0, 0(a1)"),
                       (0x1008, "lw", "a2, 4(a0)")])
        self.assertEqual(g["reads"][-1]["evidence"], "unknown")

    def test_add_does_not_treat_register_as_immediate(self):
        g = self._run([(0x1000, "auipc", "a0, 1"),
                       (0x1004, "add", "a0, a0, a1"),
                       (0x1008, "lw", "a2, 4(a0)")])
        self.assertEqual(g["reads"][-1]["evidence"], "unknown")

    def test_one_operand_jal_records_call(self):
        g = self._run([(0x1000, "jal", "0x2000 <sym+0x10>")])
        self.assertEqual(g["calls"][0]["kind"], "call")
        self.assertEqual(g["calls"][0]["target"], "0x2000")

    def test_jalr_recorded_as_unknown_indirect_call(self):
        g = self._run([(0x1000, "jalr", "ra, 72(ra)")])
        self.assertEqual(g["calls"][0]["kind"], "call")
        self.assertEqual(g["calls"][0]["evidence"], "unknown")


class RegionEndTests(unittest.TestCase):
    """Range-end classification must use the real encoding length (RVC is 2 bytes)."""

    def test_two_byte_instruction_is_complete(self):
        import rk1828_deps as nd
        data = b"\x01\x00" + b"\x00" * 8          # 0x0001 = c.nop
        r = nd.region_end_status(data, 0, True, 2)
        self.assertEqual(r["status"], "complete")
        self.assertEqual(r["insn_len"], 2)

    def test_four_byte_instruction_is_complete(self):
        import rk1828_deps as nd
        data = b"\x13\x00\x00\x00" + b"\x00" * 8  # addi x0,x0,0 (4 bytes)
        r = nd.region_end_status(data, 0, True, 4)
        self.assertEqual(r["status"], "complete")
        self.assertEqual(r["insn_len"], 4)

    def test_truncated_four_byte_instruction_is_flagged(self):
        import rk1828_deps as nd
        data = b"\x13\x00\x00\x00" + b"\x00" * 8
        r = nd.region_end_status(data, 0, True, 2)
        self.assertEqual(r["status"], "truncated")

    def test_undecoded_last_record_is_unknown(self):
        import rk1828_deps as nd
        r = nd.region_end_status(b"\x00" * 8, 0, False, 4)
        self.assertEqual(r["status"], "unknown")


class SegStateTests(unittest.TestCase):
    """Instruction semantics must be respected when computing live-in sets."""

    def _segs(self, rows):
        import rk1828_segstate as ss
        insns = [I(*r) for r in rows]
        return ss.analyse(insns)[0]

    def test_csrr_boundary_writes_target_in_new_segment(self):
        segs = self._segs([(0x1000, "csrr", "a4, 2000"),
                           (0x1004, "sw", "a4, 0(a1)")])
        self.assertEqual(len(segs), 2)
        self.assertNotIn("a4", segs[-1]["carried_in"])
        self.assertIn("a4", segs[-1]["written"])

    def test_branch_sources_include_first_operand(self):
        segs = self._segs([(0x1000, "beqz", "a0, 0x1010")])
        self.assertIn("a0", segs[0]["carried_in"])

    def test_two_operand_branch_reads_both(self):
        segs = self._segs([(0x1000, "bne", "a0, a1, 0x1010")])
        self.assertIn("a0", segs[0]["carried_in"])
        self.assertIn("a1", segs[0]["carried_in"])

    def test_ret_reads_ra(self):
        segs = self._segs([(0x1000, "ret", "")])
        self.assertIn("ra", segs[0]["carried_in"])

    def test_source_equal_to_destination_is_not_carried(self):
        segs = self._segs([(0x1000, "addi", "a0, a0, 16")])
        self.assertEqual(segs[0]["carried_in"], ["a0"])


class CallSemanticsTests(unittest.TestCase):
    """jal/jalr/jr/ret must record the real link register and base reads."""

    def _segs(self, rows):
        import rk1828_segstate as ss
        return ss.analyse([I(*r) for r in rows])[0]

    def test_one_operand_jal_writes_ra_without_reading_it(self):
        segs = self._segs([(0x1000, "jal", "0x2000 <sym>"),
                           (0x1004, "sw", "ra, 0(sp)")])
        self.assertNotIn("ra", segs[0]["carried_in"])
        self.assertIn("ra", segs[0]["written"])

    def test_jalr_with_base_reads_ra_and_writes_ra(self):
        segs = self._segs([(0x1000, "jalr", "ra, 72(ra)")])
        self.assertIn("ra", segs[0]["carried_in"])   # old value read as base
        self.assertIn("ra", segs[0]["written"])

    def test_single_operand_jalr_writes_ra(self):
        # the form the real program uses at 0xae9c: `jalr 72(ra)`
        segs = self._segs([(0x1000, "jalr", "72(ra)")])
        self.assertIn("ra", segs[0]["carried_in"])   # old value read as base
        self.assertIn("ra", segs[0]["written"])      # implicit link write

    def test_jr_t0_reads_t0_not_ra(self):
        segs = self._segs([(0x1000, "jr", "t0")])
        self.assertIn("t0", segs[0]["carried_in"])
        self.assertNotIn("ra", segs[0]["carried_in"])


class SafeRunTests(unittest.TestCase):
    """Failure paths must produce structured records and non-zero status."""

    def _mod(self):
        import rknn3_safe_run as sr
        return sr

    def test_launch_failure_is_structured(self):
        import unittest.mock as mock
        sr = self._mod()
        held = []
        with mock.patch("subprocess.Popen", side_effect=OSError("boom")):
            rec, text = sr.run_new_log(["x"], "/tmp/sr_test.log", held=held)
        self.assertEqual(rec["status"], "launch_failed")
        self.assertIsNone(rec["pid"])
        self.assertEqual(text, "")
        self.assertEqual(held[0]["status"], "launch_failed")

    def test_timeout_records_pid_and_is_not_killed(self):
        import unittest.mock as mock
        sr = self._mod()
        class P:
            pid = 4242
            def wait(self, timeout=None):
                raise __import__("subprocess").TimeoutExpired("x", timeout)
        held = []
        with mock.patch("subprocess.Popen", return_value=P()):
            rec, _ = sr.run_new_log(["x"], "/tmp/sr_test2.log", held=held)
        self.assertEqual(rec["status"], "timeout_observed_not_killed")
        self.assertEqual(rec["pid"], 4242)
        self.assertTrue(rec["still_running"])
        self.assertEqual(held[-1]["pid"], 4242)


if __name__ == "__main__":
    unittest.main()


class CfgValueTests(unittest.TestCase):
    """CFG-level constant propagation used by rk1828_groupdump.py.

    These tests exist because the earlier ad-hoc pairing script got the
    `lui` + `addi` accumulation wrong: it kept the `lui` value and dropped the
    addend, so every store was reported as `<block>+0x0` (CNA+0x0, CORE+0x0, ...)
    while the *load* addresses happened to come out right.  That produced the
    false conclusion "seg42 is missing the CORE and DPU_RDMA groups".
    """

    def _mod(self):
        import rk1828_cfgvals
        return rk1828_cfgvals

    def test_lui_addi_accumulates_into_block_offset(self):
        cv = self._mod()
        insns = [I(0x100, "lui", "t3, 1048321"),
                 I(0x104, "addi", "t3, t3, 32"),
                 I(0x108, "lui", "t4, 1048324"),
                 I(0x10c, "addi", "t6, t4, 16"),
                 I(0x110, "vse32.v", "v8, (t3)"),
                 I(0x114, "vse32.v", "v8, (t6)")]
        res = cv.analyse(insns, 0x100)
        dsts = {e["pc"]: e["dst"] for e in res["events"]}
        self.assertEqual(dsts[0x110], 0xFFF01020)   # CNA+0x20, not CNA+0x0
        self.assertEqual(dsts[0x114], 0xFFF04010)   # DPU+0x10, not DPU+0x0
        self.assertEqual([scan.block_name(d) for d in dsts.values()],
                         ["CNA+0x20", "DPU+0x10"])

    def test_addi_with_second_base_register(self):
        # `addi t3, t4, 144` must inherit t4's constant, not t3's stale one.
        cv = self._mod()
        insns = [I(0x100, "lui", "t4, 1048324"),         # 0xfff04000 = DPU
                 I(0x104, "addi", "t3, t4, 144"),         # -> DPU+0x90
                 I(0x108, "vse32.v", "v8, (t3)")]
        res = cv.analyse(insns, 0x100)
        self.assertEqual(res["events"][0]["dst"], 0xFFF04090)

    def test_carried_register_across_join_is_kept(self):
        cv = self._mod()
        insns = [I(0x100, "lui", "s11, 1048323"),        # 0xfff03000 = CORE
                 I(0x104, "addi", "s11, s11, 32"),        # CORE+0x20
                 I(0x108, "beqz", "t1, 0x114"),
                 I(0x10c, "nop"),                         # fallthrough path
                 I(0x110, "j", "0x118"),
                 I(0x114, "nop"),                         # branch path
                 I(0x118, "vse32.v", "v8, (s11)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x118]
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["dst"], 0xFFF03020)
        self.assertEqual(ev[0]["dst_pc"], 0x104)

    def test_conflicting_values_at_join_become_unknown(self):
        cv = self._mod()
        insns = [I(0x100, "beqz", "t1, 0x10c"),
                 I(0x104, "lui", "t3, 1048321"),          # CNA
                 I(0x108, "j", "0x110"),
                 I(0x10c, "lui", "t3, 1048323"),          # CORE -- disagrees
                 I(0x110, "vse32.v", "v8, (t3)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x110]
        self.assertEqual(len(ev), 1)
        self.assertIsNone(ev[0]["dst"])
        self.assertNotIn("0xfff", (ev[0]["dst_expr"] or "").lower())

    def test_unknown_load_base_does_not_fabricate_a_table(self):
        cv = self._mod()
        insns = [I(0x100, "lui", "t3, 1048321"),
                 I(0x104, "addi", "t3, t3, 32"),
                 I(0x108, "vle32.v", "v8, (s11)"),        # no static value
                 I(0x10c, "vse32.v", "v8, (t3)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x10c][0]
        self.assertIsNone(ev["src"])
        self.assertIn("no-live-load", ev["src_expr"])

    def test_vector_length_flows_through_state(self):
        cv = self._mod()
        insns = [I(0x100, "li", "a5, 32"),
                 I(0x104, "vsetvli", "zero, a5, e32, m8, ta, ma"),
                 I(0x108, "vse32.v", "v8, (t3)")]
        res = cv.analyse(insns, 0x100)
        ev = res["events"][0]
        self.assertIsNotNone(ev["vl"])
        self.assertEqual(ev["vl"].value, 32)

    def test_call_clobbers_caller_saved_but_keeps_saved_regs(self):
        cv = self._mod()
        insns = [I(0x100, "lui", "s11, 1048323"),
                 I(0x104, "lui", "t3, 1048321"),
                 I(0x108, "jal", "0x200"),
                 I(0x10c, "vse32.v", "v8, (s11)"),
                 I(0x110, "vse32.v", "v8, (t3)")]
        res = cv.analyse(insns, 0x100)
        ev = {e["pc"]: e for e in res["events"]}
        self.assertEqual(ev[0x10c]["dst"], 0xFFF03000)   # s11 preserved
        self.assertIsNone(ev[0x110]["dst"])              # t3 clobbered


class CfgArithmeticSemanticsTests(unittest.TestCase):
    """Semantics that a constant tracker must not fake.

    An independent review found three ways the first version could invent a
    value: `add` with one unknown operand kept the known one (i.e. treated the
    unknown as zero), `ori` was implemented as addition (`1|1` -> 2), and `srai`
    was implemented as a logical shift.  Each of these can produce a bogus MMIO
    or table address, so each gets a test that asserts *unknown stays unknown*.
    """

    def _cv(self):
        import rk1828_cfgvals
        return rk1828_cfgvals

    def test_add_with_unknown_addend_stays_unknown(self):
        cv = self._cv()
        insns = [I(0x100, "lui", "a0, 1048321"),         # 0xfff01000
                 I(0x104, "addi", "t3, a0, 32"),          # t3 = 0xfff01020
                 I(0x108, "add", "t0, t3, a1"),           # a1 unknown
                 I(0x10c, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x10C][0]
        self.assertIsNone(ev["dst"], "unknown addend must not be treated as zero")

    def test_add_with_both_known_is_summed(self):
        cv = self._cv()
        insns = [I(0x100, "lui", "a0, 1048321"),         # 0xfff01000
                 I(0x104, "li", "a1, 32"),
                 I(0x108, "add", "t0, a0, a1"),           # 0xfff01020
                 I(0x10c, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x10C][0]
        self.assertEqual(ev["dst"], 0xFFF01020)

    def test_zero_register_is_a_constant(self):
        cv = self._cv()
        insns = [I(0x100, "lui", "a0, 1048321"),         # 0xfff01000
                 I(0x104, "add", "t0, a0, zero"),         # = 0xfff01000
                 I(0x108, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x108][0]
        self.assertEqual(ev["dst"], 0xFFF01000)

    def test_ori_is_bitwise_not_addition(self):
        cv = self._cv()
        insns = [I(0x100, "li", "a0, 1"),
                 I(0x104, "ori", "a0, a0, 1"),            # 1|1 == 1, not 2
                 I(0x108, "lui", "t0, 1048321"),
                 I(0x10c, "add", "t0, t0, a0")]           # must stay 0xfff01001
        res = cv.analyse(insns, 0x100)
        insns2 = insns + [I(0x110, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns2, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x110][0]
        self.assertEqual(ev["dst"], 0xFFF01001)

    def test_ori_overlapping_bits(self):
        cv = self._cv()
        insns = [I(0x100, "li", "a0, 6"),                # 0b110
                 I(0x104, "ori", "a0, a0, 3"),            # 0b111 == 7
                 I(0x108, "lui", "t0, 1048321"),
                 I(0x10c, "add", "t0, t0, a0"),
                 I(0x110, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x110][0]
        self.assertEqual(ev["dst"], 0xFFF01007)

    def test_srai_is_arithmetic(self):
        cv = self._cv()
        insns = [I(0x100, "lui", "a0, 524288"),          # 0x80000000
                 I(0x104, "srai", "a0, a0, 1"),           # -> 0xc0000000 (logical would be 0x40000000)
                 I(0x108, "lui", "t0, 1048321"),
                 I(0x10c, "add", "t0, t0, a0"),
                 I(0x110, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x110][0]
        self.assertEqual(ev["dst"], (0xFFF01000 + 0xC0000000) & 0xFFFFFFFF)

    def test_srli_is_logical(self):
        cv = self._cv()
        insns = [I(0x100, "lui", "a0, 524288"),          # 0x80000000
                 I(0x104, "srli", "a0, a0, 1"),           # -> 0x40000000
                 I(0x108, "lui", "t0, 1048321"),
                 I(0x10c, "add", "t0, t0, a0"),
                 I(0x110, "vse32.v", "v8, (t0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x110][0]
        self.assertEqual(ev["dst"], (0xFFF01000 + 0x40000000) & 0xFFFFFFFF)

    def test_unknown_propagation_through_chain_reaches_the_store(self):
        cv = self._cv()
        insns = [I(0x100, "lui", "a0, 1048321"),
                 I(0x104, "addi", "a0, a0, 32"),
                 I(0x108, "add", "a0, a0, a1"),           # poisoned here
                 I(0x10c, "addi", "a0, a0, 4"),
                 I(0x110, "vse32.v", "v8, (a0)")]
        res = cv.analyse(insns, 0x100)
        ev = [e for e in res["events"] if e["pc"] == 0x110][0]
        self.assertIsNone(ev["dst"], "poison must survive later addi")


class GeneratorContractTests(unittest.TestCase):
    """The generator and the analyser must agree on `w4`/`w5` halfword order.

    They used to disagree: `rk1828_cfg_gen.py` wrote `w4=(ow-1)<<16|(oh-1)` while
    `rk1828_groupdump.py` read it back as `oh=hi, ow=lo`.  Every sample in the
    single reference model is square on the spatial axes except under tiling, so
    seg42 (28x28) never exposed it.  Both tools now use neutral `*_hi`/`*_lo`
    names; this test pins the round trip with a NON-square configuration.
    """

    def _mods(self):
        import rk1828_cfg_gen, rk1828_groupdump
        return rk1828_cfg_gen, rk1828_groupdump

    def test_non_square_round_trip(self):
        gen, gd = self._mods()
        g = gen.generate(out_hi=28, out_lo=56, in_hi=28, in_lo=32, oc=192, ic=32)
        words = [0, 0, 0, g["w3.lo"], g["w4"], g["w5"]]
        dec = gd.decode(words)
        self.assertEqual(dec["w3_lo_v"], 192)
        self.assertEqual(dec["w4_hi_v"], 28)
        self.assertEqual(dec["w4_lo_v"], 56)
        self.assertEqual(dec["w5_hi_v"], 28)
        self.assertEqual(dec["w5_lo_v"], 32)

    def test_round_trip_is_stable_for_many_shapes(self):
        gen, gd = self._mods()
        for out_hi, out_lo in [(1, 1), (7, 7), (14, 56), (224, 50), (100, 12)]:
            for in_hi, in_lo in [(1, 1), (28, 32), (112, 3)]:
                g = gen.generate(out_hi=out_hi, out_lo=out_lo,
                                 in_hi=in_hi, in_lo=in_lo, oc=64, ic=96)
                dec = gd.decode([0, 0, 0, g["w3.lo"], g["w4"], g["w5"]])
                self.assertEqual(dec["w4_hi_v"], out_hi)
                self.assertEqual(dec["w4_lo_v"], out_lo)
                self.assertEqual(dec["w5_hi_v"], in_hi)
                self.assertEqual(dec["w5_lo_v"], in_lo)

    def test_axis_mapping_is_declared_unresolved(self):
        gen, _ = self._mods()
        self.assertIn("unresolved", gen.AXIS_MAPPING)
