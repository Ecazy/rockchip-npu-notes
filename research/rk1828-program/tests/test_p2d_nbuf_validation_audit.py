"""P2-D-R1 machine-code disassembly/simulation audit tests (offline only)."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_validation_audit as A  # noqa: E402
import rk1828_nbuf_validation_diagnostics as D  # noqa: E402
import rk1828_nbuf_validation_programs as P  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402


class ValidationMachineAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audits = A.audit_all()
        cls.progs = P.generate_all()

    def test_static_disassembly_and_machine_audit_all_cases(self):
        for case, rec in self.audits.items():
            st = rec["static_audit"]
            self.assertTrue(st["ok"], (case, st["errors"]))
            self.assertTrue(st["gpr_whitelist_ok"], case)
            self.assertTrue(st["uncompressed_ok"], case)
            self.assertEqual(st["instruction_count"], st["disassembly_count"])
            self.assertTrue(st["has_poll_csr_7d0"])
            self.assertGreaterEqual(st["fence_count"], 2)
            text = "\n".join(i["mnemonic"] + " " + i["ops"] for i in st["disassembly"])
            self.assertNotIn("<unknown>", text)

    def test_normal_poll_sequences_and_ack_contract(self):
        for case, rec in self.audits.items():
            self.assertTrue(rec["offline_audit_ok"], case)
            self.assertFalse(rec["hardware_verified"])
            self.assertFalse(rec["metadata"]["hardware_verified"])
            for sc in ("normal", "normal_busy_busy"):
                normal = rec["scenario_audits"][sc]
                self.assertTrue(normal["audit_ok"], (case, sc, normal["external_checks"]))
                self.assertFalse(normal["hardware_verified"])
                self.assertTrue(normal["simulator"]["completion_seen"])
                self.assertTrue(normal["simulator"]["restored_defaults"])
                self.assertEqual(normal["simulator"]["final_axi_sel"], D.DEFAULT_AXI_SEL)
                self.assertEqual(normal["simulator"]["final_addr_sel"], D.DEFAULT_ADDR_SEL)
                self.assertEqual(normal["simulator"]["final_addr7"], D.DEFAULT_ADDR7)
                self.assertFalse(normal["simulator"]["pending_task_at_exit"])
                if case in ("N0", "N1", "N3"):
                    self.assertEqual(normal["simulator"]["completion_csr_value"], 0x80000100)
                    parsed_normal = D.parse_diagnostic(bytes.fromhex(normal["diagnostic_bytes_hex"]))
                    self.assertEqual(parsed_normal["poll_iters"], 2)
                    self.assertEqual(parsed_normal["last_csr"], 0x80000100)
                else:
                    self.assertIsNone(normal["simulator"]["completion_csr_value"])
                self.assertEqual(normal["simulator"]["engine_commits"],
                                 1 if case in ("N0", "N1", "N3") else 0)
                if case in ("N0", "N1", "N3"):
                    aw = normal["simulator"]["ack_writes"]
                    self.assertEqual(len(aw), 2)
                    self.assertEqual((aw[0][1], aw[0][2]), (0xFFF00040, 0x007FFFFF))
                    self.assertEqual((aw[1][1], aw[1][2]), (0xFFF00804, 1))
                else:
                    self.assertEqual(normal["simulator"]["ack_writes"], [])
                self.assertFalse(normal["external_checks"]["path_change_while_active"])
                self.assertTrue(all(
                    v for k, v in normal["external_checks"].items()
                    if v is not None and k not in ("path_change_while_active", "nbuf_full_unchanged")
                ), (case, normal["external_checks"]))
                dv = normal["diagnostic_verdict"]
                self.assertTrue(dv["passed"], (case, dv))
                self.assertFalse(dv["hardware_verified"])
                if case == "N3":
                    self.assertEqual(dv["code"], "OFFLINE_AUDIT_PASS_PROVISIONAL")
                    self.assertTrue(dv["assumes_unverified_capability"])
                else:
                    self.assertEqual(dv["code"], "OFFLINE_AUDIT_PASS")
                parsed = D.parse_diagnostic(bytes.fromhex(normal["diagnostic_bytes_hex"]))
                self.assertEqual(parsed["version"], 2)
                self.assertEqual(parsed["task_state_code"], D.TASK_COMPLETED)
                self.assertEqual(parsed["restore_performed"], 1)
                self.assertEqual(parsed["cleanup_magic"], D.CLEANUP_MAGIC)
                self.assertEqual(parsed["ack_performed"], 1 if case in ("N0", "N1", "N3") else 0)
                self.assertEqual(parsed["status"], D.STATUS_PASS)
                self.assertEqual(parsed["exit_path_code"], D.EXIT_NORMAL)
                self.assertEqual(rec["prerequisites"],
                                 {"N0": [], "N1": ["N2"], "N2": [], "N3": ["N2"]}[case])

    def test_timeout_zero_and_busy_do_not_claim_restore(self):
        for case in ("N0", "N1", "N3"):
            rec = self.audits[case]
            for sc, exp_last in (("poll_timeout_zero", 0), ("poll_timeout_busy", 0x80000000)):
                timeout = rec["scenario_audits"][sc]
                self.assertTrue(timeout["audit_ok"], (case, sc, timeout["external_checks"]))
                sim = timeout["simulator"]
                self.assertTrue(sim["pending_task_at_exit"])
                self.assertEqual(sim["engine_commits"], 0)
                self.assertFalse(sim["path_change_while_active"])
                self.assertEqual(sim["ack_writes"], [])
                # Post-kick timeout must not write DDMA restore registers or fault.
                self.assertNotIn("fault", sim)
                cfg = D.CASE_CONFIG[case]
                self.assertEqual(sim["final_axi_sel"], cfg["axi_sel"])
                self.assertEqual(sim["final_addr_sel"], cfg["addr_sel"])
                self.assertEqual(sim["final_addr7"], cfg["addr7"])
                parsed = D.parse_diagnostic(bytes.fromhex(timeout["diagnostic_bytes_hex"]))
                self.assertEqual(parsed["status"], D.STATUS_POLL_TIMEOUT)
                self.assertEqual(parsed["exit_path_code"], D.EXIT_POLL_TIMEOUT)
                self.assertEqual(parsed["task_state_code"], D.TASK_TIMEOUT_UNKNOWN)
                self.assertEqual(parsed["restore_performed"], 0)
                self.assertEqual(parsed["restore_axi_sel"], 0)
                self.assertEqual(parsed["restore_addr_sel"], 0)
                self.assertEqual(parsed["restore_addr7"], 0)
                self.assertEqual(parsed["cleanup_magic"], D.TIMEOUT_FINAL_MAGIC)
                self.assertEqual(parsed["ack_performed"], 0)
                self.assertEqual(parsed["poll_iters"], parsed["poll_limit"])
                self.assertEqual(parsed["last_csr"], exp_last)
                self.assertFalse(timeout["hardware_verified"])
                dv = timeout["diagnostic_verdict"]
                self.assertEqual(dv["code"], "OFFLINE_TIMEOUT_UNCONFIRMED_PASS")
                self.assertFalse(dv["hardware_verified"])
        # N2 has no poll path, so timeout scenarios are not present.
        self.assertNotIn("poll_timeout_zero", self.audits["N2"]["scenario_audits"])
        self.assertNotIn("poll_timeout_busy", self.audits["N2"]["scenario_audits"])

    def test_abnormal_prestart_path_is_safe_and_separate(self):
        for case, rec in self.audits.items():
            abnormal = rec["scenario_audits"]["abnormal"]
            self.assertTrue(abnormal["audit_ok"], (case, abnormal["external_checks"]))
            sim = abnormal["simulator"]
            self.assertTrue(sim["completion_seen"])
            self.assertFalse(sim["pending_task_at_exit"])
            self.assertEqual(sim["engine_commits"], 0)
            self.assertEqual(sim["ack_writes"], [])
            self.assertTrue(sim["restored_defaults"])
            parsed = D.parse_diagnostic(bytes.fromhex(abnormal["diagnostic_bytes_hex"]))
            self.assertEqual(parsed["status"], D.STATUS_ABNORMAL_ARG)
            self.assertEqual(parsed["exit_path_code"], D.EXIT_ABNORMAL)
            self.assertEqual(parsed["stage"], D.STAGE_ABNORMAL)
            self.assertEqual(parsed["task_state_code"], D.TASK_NOT_STARTED)
            self.assertEqual(parsed["restore_performed"], 1)
            self.assertEqual(parsed["cleanup_magic"], D.CLEANUP_MAGIC)
            self.assertEqual(parsed["ack_performed"], 0)
            dv = abnormal["diagnostic_verdict"]
            self.assertEqual(dv["code"], "OFFLINE_PRESTART_ABNORMAL_PASS")
            self.assertFalse(dv["hardware_verified"])

    def test_fatal_address_safety_paths_write_no_diagnostic(self):
        for case, rec in self.audits.items():
            for sc in ("param_invalid_result", "param_overflow",
                       "param_overlap_result_src", "param_unaligned_offset"):
                rec_sc = rec["scenario_audits"][sc]
                self.assertTrue(rec_sc["audit_ok"], (case, sc, rec_sc["external_checks"]))
                sim = rec_sc["simulator"]
                self.assertTrue(sim["completion_seen"])
                self.assertNotIn("fault", sim)
                self.assertFalse(sim["pending_task_at_exit"])
                self.assertEqual(sim["engine_commits"], 0)
                self.assertEqual(sim["ack_writes"], [])
                self.assertTrue(sim["restored_defaults"])
                self.assertIsNone(rec_sc["diagnostic_verdict"])
                self.assertTrue(rec_sc["external_checks"]["fatal_no_result_write"], (case, sc))
                self.assertFalse(rec_sc["hardware_verified"])
                if rec_sc["result_segment_unchanged"] is not None:
                    self.assertTrue(rec_sc["result_segment_unchanged"])

    def test_task_not_complete_restore_attempt_is_fault(self):
        # Tiny program kicks a task then illegally writes DDMA path before completion.
        asm = (
            "    li t0, 0xFFF00808\n"
            "    li t1, 24\n"
            "    sw t1, 0(t0)\n"
            "    li t0, 0xFFF02404\n"
            "    li t1, 0x2AAA4\n"
            "    sw t1, 0(t0)\n"
            "    li t0, 0xFFF00060\n"
            "    li t1, 1\n"
            "    sw t1, 0(t0)\n"
            "1:  jal zero, 1b\n"
        )
        code = P.assemble_code(asm)
        image = P.wrap_image(code)
        dram = A.SparseDram()
        dram.add_segment(0x01000000, image)
        sim = A.Rv32ValidationSimulator(
            image=image, entry_off=0x100, dram=dram,
            nbuf=bytearray(D.NBUF_TOTAL_BYTES),
            image_base=0x01000000, arg_addr=0x30000, result_addr=0x31000,
            pre_kick_csr_sequence=[0], post_kick_csr_sequence=[0, 0x80000000, 0x80000100],
        )
        res = sim.run()
        self.assertIn("fault", res)
        self.assertEqual(res["fault"]["code"], "PATH_CHANGE_WHILE_ACTIVE")
        self.assertTrue(res["path_change_while_active"])

    def test_gate1_copy_init_and_register_sequence_aligned(self):
        prog = self.progs["N0"]
        sc = A.simulate_case(prog, "normal", seed=0x12345678, size=256)
        actual = [(int(a), int(v)) for a, v in sc["simulator"]["mmio_writes"]]
        # Expected prefix = Gate 1 NPU_INIT_PREFIX_EVENTS (MMIO writes) + Copy descriptor
        # register order + destination/source pointers + kick + post-kick ACK.
        expected = []
        for ev in RD.NPU_INIT_PREFIX_EVENTS:
            if ev.get("kind") == "w" and int(ev["addr"]) >= 0xFFF00000:
                expected.append((int(ev["addr"]), int(ev["value"]) & 0xFFFFFFFF))
        em1 = 127  # 256 bytes / 2 - 1
        dpu = list(P.DPU_COPY_WORDS)
        dpu[5] = ((em1 << 16) | em1) & 0xFFFFFFFF
        rdma = list(P.RDMA_COPY_WORDS)
        rdma[6] = em1
        for i, w in enumerate(dpu):
            expected.append((0xFFF04010 + 4 * i, w))
        for i, w in enumerate(P.DPU_TAIL_WORDS):
            expected.append((0xFFF04090 + 4 * i, w))
        for i, w in enumerate(rdma):
            expected.append((0xFFF05020 + 4 * i, w))
        expected.append((0xFFF04030, 0x21000))  # dst first
        expected.append((0xFFF05054, 0x20000))  # src second
        expected.append((0xFFF00808, 24))
        expected.append((0xFFF00040, 0x007FFFFF))
        expected.append((0xFFF00804, 1))
        self.assertEqual(actual[:len(expected)], expected)
        # ACK writes must also have occurred exactly once and in order.
        self.assertEqual(sc["simulator"]["ack_writes"],
                         [[sc["simulator"]["ack_writes"][0][0], 0xFFF00040, 0x007FFFFF],
                          [sc["simulator"]["ack_writes"][1][0], 0xFFF00804, 1]])

    def test_nbuf_boundary_edge_and_underflow_regression(self):
        for case, rec in self.audits.items():
            edge = rec["scenario_audits"]["boundary_edge_normal"]
            self.assertTrue(edge["audit_ok"], (case, edge["external_checks"]))
            self.assertEqual(edge["diagnostic_verdict"]["code"],
                             "OFFLINE_AUDIT_PASS_PROVISIONAL" if case == "N3" else "OFFLINE_AUDIT_PASS")
            parsed = D.parse_diagnostic(bytes.fromhex(edge["diagnostic_bytes_hex"]))
            self.assertEqual(parsed["test_offset"], 0x47E00)
            self.assertEqual(parsed["test_size"], 0x100)
            self.assertFalse(edge["external_checks"]["path_change_while_active"])
            self.assertTrue(edge["external_checks"]["nbuf_reserved_uncouched"])
            if case in ("N1", "N2", "N3"):
                self.assertTrue(edge["external_checks"]["nbuf_target_ok"])
                self.assertTrue(edge["external_checks"]["nbuf_guards_ok"])
            # offset=0x47F80, size=0x100 invades bank 9-11 and previously underflowed.
            bad = rec["scenario_audits"]["param_boundary_underflow"]
            self.assertTrue(bad["audit_ok"], (case, bad["external_checks"]))
            self.assertIsNone(bad["diagnostic_verdict"])
            sim = bad["simulator"]
            self.assertTrue(sim["completion_seen"])
            self.assertNotIn("fault", sim)
            self.assertFalse(sim["pending_task_at_exit"])
            self.assertEqual(sim["engine_commits"], 0)
            self.assertEqual(sim["ack_writes"], [])
            self.assertTrue(sim["restored_defaults"])
            self.assertTrue(bad["external_checks"]["nbuf_reserved_uncouched"])
            self.assertTrue(bad["external_checks"]["nbuf_full_unchanged"], (case, bad["external_checks"]))
            self.assertTrue(bad["external_checks"]["fatal_no_result_write"], (case, bad["external_checks"]))
            self.assertTrue(bad["result_segment_unchanged"])
            self.assertFalse(bad["hardware_verified"])

    def test_readiness_timeout_busy_reports_existing_unknown_without_restore(self):
        for case, rec in self.audits.items():
            sc = rec["scenario_audits"]["readiness_timeout_busy"]
            self.assertTrue(sc["audit_ok"], (case, sc["external_checks"]))
            sim = sc["simulator"]
            self.assertTrue(sim["completion_seen"])
            self.assertTrue(sim["existing_task_at_exit"])
            self.assertFalse(sim["pending_task_at_exit"])
            self.assertEqual(sim["engine_commits"], 0)
            self.assertFalse(sim["path_change_while_active"])
            self.assertEqual(sim["ack_writes"], [])
            self.assertNotIn("fault", sim)
            # No DDMA restore/config writes were attempted; engine remains as entered.
            self.assertEqual(sim["final_axi_sel"], D.DEFAULT_AXI_SEL)
            self.assertEqual(sim["final_addr_sel"], D.DEFAULT_ADDR_SEL)
            self.assertEqual(sim["final_addr7"], D.DEFAULT_ADDR7)
            self.assertTrue(sc["external_checks"]["nbuf_full_unchanged"],
                            (case, sc["external_checks"]))
            self.assertTrue(sc["external_checks"]["existing_task_state_ok"])
            parsed = D.parse_diagnostic(bytes.fromhex(sc["diagnostic_bytes_hex"]))
            self.assertEqual(parsed["status"], D.STATUS_READINESS_TIMEOUT)
            self.assertEqual(parsed["exit_path_code"], D.EXIT_READINESS_TIMEOUT)
            self.assertEqual(parsed["stage"], D.STAGE_READINESS_TIMEOUT)
            self.assertEqual(parsed["task_state_code"], D.TASK_EXISTING_UNKNOWN)
            self.assertEqual(parsed["restore_performed"], 0)
            self.assertEqual(parsed["restore_axi_sel"], 0)
            self.assertEqual(parsed["restore_addr_sel"], 0)
            self.assertEqual(parsed["restore_addr7"], 0)
            self.assertEqual(parsed["cleanup_magic"], D.TIMEOUT_FINAL_MAGIC)
            self.assertEqual(parsed["ack_performed"], 0)
            self.assertEqual(parsed["poll_iters"], parsed["poll_limit"])
            self.assertEqual(parsed["last_csr"], 0x80000000)
            dv = sc["diagnostic_verdict"]
            self.assertEqual(dv["code"], "OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS")
            self.assertEqual(dv["code"], "OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS")
            self.assertFalse(dv["hardware_verified"])
            # Tamper restore_performed -> must reject readiness timeout diag.
            blob = bytearray(bytes.fromhex(sc["diagnostic_bytes_hex"]))
            struct.pack_into("<I", blob, D.D_OFF_RESTORE_PERFORMED, 1)
            v = D.evaluate_diagnostic(bytes(blob), case=case, scenario="readiness_timeout")
            self.assertFalse(v.passed)
            self.assertEqual(v.code, "READINESS_TIMEOUT_CHECK_FAILED")

    def test_existing_task_active_change_is_fault(self):
        asm = (
            "    li t0, 0xFFF02404\n"
            "    li t1, 0x2AAA4\n"
            "    sw t1, 0(t0)\n"
            "    li t0, 0xFFF00060\n"
            "    li t1, 1\n"
            "    sw t1, 0(t0)\n"
            "1:  jal zero, 1b\n"
        )
        code = P.assemble_code(asm)
        image = P.wrap_image(code)
        dram = A.SparseDram()
        dram.add_segment(0x01000000, image)
        sim = A.Rv32ValidationSimulator(
            image=image, entry_off=0x100, dram=dram,
            nbuf=bytearray(D.NBUF_TOTAL_BYTES),
            image_base=0x01000000, arg_addr=0x30000, result_addr=0x31000,
            existing_task_active=True,
        )
        res = sim.run()
        self.assertIn("fault", res)
        self.assertEqual(res["fault"]["code"], "PATH_CHANGE_WHILE_ACTIVE")
        self.assertTrue(res["path_change_while_active"])

    def test_pre_readiness_failures_with_existing_busy_never_write_ddma(self):
        def ddma_writes(sim):
            return [
                (a, v) for a, v in sim["mmio_writes"]
                if 0xFFF02400 <= int(a) < 0xFFF02400 + 0xB0
            ]
        for case, rec in self.audits.items():
            # Illegal result address + pre-existing busy task: fatal_no_diag must not
            # restore/config DDMA, must not write result, and must not fault.
            fatal = rec["scenario_audits"]["param_invalid_result_existing_busy"]
            self.assertTrue(fatal["audit_ok"], (case, fatal["external_checks"]))
            sim = fatal["simulator"]
            self.assertTrue(sim["completion_seen"])
            self.assertNotIn("fault", sim)
            self.assertFalse(sim["path_change_while_active"])
            self.assertTrue(sim["existing_task_at_exit"])
            self.assertFalse(sim["pending_task_at_exit"])
            self.assertEqual(sim["engine_commits"], 0)
            self.assertEqual(sim["ack_writes"], [])
            self.assertEqual(ddma_writes(sim), [], (case, sim["mmio_writes"]))
            self.assertIsNone(fatal["diagnostic_verdict"])
            self.assertTrue(fatal["external_checks"]["fatal_no_result_write"])
            self.assertTrue(fatal["external_checks"]["existing_task_state_ok"])
            # Wrong magic + persistent readiness busy: readiness timeout wins before
            # functional param validation; existing_unknown/no-restore, no DDMA writes.
            ab = rec["scenario_audits"]["abnormal_existing_busy"]
            self.assertTrue(ab["audit_ok"], (case, ab["external_checks"]))
            sim2 = ab["simulator"]
            self.assertTrue(sim2["completion_seen"])
            self.assertNotIn("fault", sim2)
            self.assertFalse(sim2["path_change_while_active"])
            self.assertTrue(sim2["existing_task_at_exit"])
            self.assertFalse(sim2["pending_task_at_exit"])
            self.assertEqual(sim2["engine_commits"], 0)
            self.assertEqual(sim2["ack_writes"], [])
            self.assertEqual(ddma_writes(sim2), [], (case, sim2["mmio_writes"]))
            parsed = D.parse_diagnostic(bytes.fromhex(ab["diagnostic_bytes_hex"]))
            self.assertEqual(parsed["status"], D.STATUS_READINESS_TIMEOUT)
            self.assertEqual(parsed["task_state_code"], D.TASK_EXISTING_UNKNOWN)
            self.assertEqual(parsed["restore_performed"], 0)
            self.assertEqual(parsed["restore_axi_sel"], 0)
            self.assertEqual(parsed["restore_addr_sel"], 0)
            self.assertEqual(parsed["restore_addr7"], 0)
            self.assertEqual(parsed["cleanup_magic"], D.TIMEOUT_FINAL_MAGIC)
            self.assertEqual(parsed["ack_performed"], 0)
            self.assertEqual(ab["diagnostic_verdict"]["code"],
                             "OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS")

    def test_host_lifecycle_rejects_all_field_tampering(self):
        for case, rec in self.audits.items():
            normal = rec["scenario_audits"]["normal"]
            blob = bytes.fromhex(normal["diagnostic_bytes_hex"])
            parsed = D.parse_diagnostic(blob)
            expected = dict(
                case=case,
                expected_seed=parsed["aux0"],
                expected_size=parsed["test_size"],
                expected_offset=parsed["test_offset"],
                expected_source_checksum=parsed["source_checksum"],
                expected_readback_checksum=parsed["readback_checksum"],
                expected_shadow_checksum=parsed["shadow_checksum"],
                expected_poll_limit=parsed["poll_limit"],
            )
            base = D.host_resource_lifecycle_decision(blob, **expected)
            self.assertTrue(base["validation_success"], (case, base))
            self.assertTrue(base["engine_state_known"])
            self.assertTrue(base["may_reuse_resources"])
            self.assertFalse(base["hardware_verified"])
            # With no external expectation args, all fields must still be internally
            # consistent enough to reject the named single-field corruptions.
            base2 = D.host_resource_lifecycle_decision(blob, case=case)
            self.assertTrue(base2["validation_success"], (case, base2))
            special_bad = {
                D.D_OFF_TEST_OFFSET: 0,
                D.D_OFF_TEST_SIZE: 0,
                D.D_OFF_GUARD_BYTES: 0,
                D.D_OFF_POLL_LIMIT: 0,
                D.D_OFF_POLL_ITERS: parsed["poll_limit"],
                D.D_OFF_LAST_CSR: 0 if case in ("N0", "N1", "N3") else 1,
                D.D_OFF_SOURCE_CKSUM: 0,
                D.D_OFF_READBACK_CKSUM: 0,
                D.D_OFF_SHADOW_CKSUM: 0 if parsed["shadow_checksum"] != 0 else 1,
                D.D_OFF_GUARD_BEFORE_WORD: 0 if parsed["guard_before_word"] != 0 else 1,
                D.D_OFF_GUARD_AFTER_WORD: 0 if parsed["guard_after_word"] != 0 else 1,
                D.D_OFF_ACK_PERFORMED: 0 if parsed["ack_performed"] != 0 else 1,
            }
            for off in range(0, D.DIAG_BYTES, 4):
                w = struct.unpack_from("<I", blob, off)[0]
                bad = special_bad.get(off, (w ^ 1) & 0xFFFFFFFF)
                tampered = bytearray(blob)
                struct.pack_into("<I", tampered, off, bad & 0xFFFFFFFF)
                got = D.host_resource_lifecycle_decision(bytes(tampered), **expected)
                self.assertFalse(got["validation_success"], (case, hex(off), got))
                self.assertFalse(got["may_reuse_resources"], (case, hex(off), got))
                # Every field-only tamper must also be rejected without external
                # expectation args when the corrupt value is internally implausible.
                got_noext = D.host_resource_lifecycle_decision(bytes(tampered), case=case)
                self.assertFalse(got_noext["validation_success"], (case, hex(off), got_noext))
                self.assertFalse(got_noext["may_reuse_resources"], (case, hex(off), got_noext))
            # Named tamper cases without caller-supplied expectations.
            for off, new_val in (
                (D.D_OFF_RESTORE_AXI, 0),
                (D.D_OFF_GUARD_OK, 0),
                (D.D_OFF_ACK_PERFORMED, 0 if parsed["ack_performed"] != 0 else 1),
            ):
                tampered = bytearray(blob)
                struct.pack_into("<I", tampered, off, new_val)
                got = D.host_resource_lifecycle_decision(bytes(tampered), case=case)
                self.assertFalse(got["validation_success"], (case, hex(off), got))
                self.assertFalse(got["may_reuse_resources"], (case, hex(off), got))
            # Engine-known vs data-validated distinction: data flag corruption keeps
            # task completion/restore lifecycle known, but never validates or reuses.
            tampered = bytearray(blob)
            struct.pack_into("<I", tampered, D.D_OFF_GUARD_OK, 0)
            got = D.host_resource_lifecycle_decision(bytes(tampered), case=case)
            self.assertEqual(got["engine_state_known"], True, (case, got))
            # Corrupting restore marker removes both validation and engine-known claims.
            tampered = bytearray(blob)
            struct.pack_into("<I", tampered, D.D_OFF_RESTORE_AXI, 0)
            got = D.host_resource_lifecycle_decision(bytes(tampered), case=case)
            self.assertEqual(got["engine_state_known"], False, (case, got))

    def test_semantically_valid_tamper_needs_external_expected_binding(self):
        # Evidence boundary: internal consistency cannot prove the diagnostic belongs
        # to this request.  Semantically legal test_offset+256 / poll_limit+1 tampering
        # is accepted without external expected_* values, and rejected when bound.
        for case, rec in self.audits.items():
            normal = rec["scenario_audits"]["normal"]
            blob = bytes.fromhex(normal["diagnostic_bytes_hex"])
            parsed = D.parse_diagnostic(blob)
            expected = dict(
                case=case,
                expected_seed=parsed["aux0"],
                expected_size=parsed["test_size"],
                expected_offset=parsed["test_offset"],
                expected_source_checksum=parsed["source_checksum"],
                expected_readback_checksum=parsed["readback_checksum"],
                expected_shadow_checksum=parsed["shadow_checksum"],
                expected_poll_limit=parsed["poll_limit"],
            )
            for off, delta in (
                (D.D_OFF_TEST_OFFSET, 256),
                (D.D_OFF_POLL_LIMIT, 1),
            ):
                tampered = bytearray(blob)
                w = struct.unpack_from("<I", blob, off)[0]
                struct.pack_into("<I", tampered, off, w + delta)
                noext = D.host_resource_lifecycle_decision(bytes(tampered), case=case)
                self.assertTrue(noext["validation_success"], (case, hex(off), noext))
                self.assertTrue(noext["may_reuse_resources"], (case, hex(off), noext))
                ext = D.host_resource_lifecycle_decision(bytes(tampered), **expected)
                self.assertFalse(ext["validation_success"], (case, hex(off), ext))
                self.assertFalse(ext["may_reuse_resources"], (case, hex(off), ext))

    def test_host_lifecycle_requires_completed_safe_diag_not_irq_only(self):
        def blob(case, scenario):
            return bytes.fromhex(self.audits[case]["scenario_audits"][scenario]["diagnostic_bytes_hex"])
        ok = D.host_resource_lifecycle_decision(blob("N1", "normal"), case="N1")
        self.assertTrue(ok["validation_success"])
        self.assertTrue(ok["engine_state_known"])
        self.assertTrue(ok["may_reuse_resources"])
        self.assertEqual(ok["reason"], "VALIDATED_COMPLETED")
        ab = D.host_resource_lifecycle_decision(blob("N1", "abnormal"), case="N1")
        self.assertFalse(ab["validation_success"])
        self.assertFalse(ab["may_reuse_resources"])
        self.assertTrue(ab["engine_state_known"])
        to = D.host_resource_lifecycle_decision(blob("N1", "poll_timeout_busy"), case="N1")
        self.assertFalse(to["validation_success"])
        self.assertFalse(to["engine_state_known"])
        self.assertFalse(to["may_reuse_resources"])
        ro = D.host_resource_lifecycle_decision(blob("N1", "readiness_timeout_busy"), case="N1")
        self.assertFalse(ro["validation_success"])
        self.assertFalse(ro["engine_state_known"])
        self.assertFalse(ro["may_reuse_resources"])
        fatal = D.host_resource_lifecycle_decision(None, case="N1")
        self.assertFalse(fatal["validation_success"])
        self.assertFalse(fatal["may_reuse_resources"])
        self.assertEqual(fatal["reason"], "NO_DIAGNOSTIC")
        bad = D.host_resource_lifecycle_decision(blob("N1", "normal"), case="N0")
        self.assertEqual(bad["reason"], "CASE_MISMATCH")
        self.assertFalse(bad["may_reuse_resources"])

    def test_diagnostic_tamper_rejected_isolated_criteria(self):
        rec = self.audits["N2"]
        blob = bytearray(bytes.fromhex(rec["scenario_audits"]["normal"]["diagnostic_bytes_hex"]))
        struct.pack_into("<I", blob, D.D_OFF_SOURCE_CKSUM, 0xDEADBEEF)
        parsed = D.parse_diagnostic(bytes(blob))
        v = D.evaluate_diagnostic(
            bytes(blob), case="N2", scenario="normal", seed=0x12345678, size=256,
            test_offset=0x10000, expected_source_checksum=parsed["source_checksum"] ^ 1,
            expected_readback_checksum=parsed["readback_checksum"],
            expected_shadow_checksum=parsed["shadow_checksum"],
        )
        self.assertFalse(v.passed)
        # Tamper restore field on abnormal-path diagnostic -> reject.
        rec_ab = self.audits["N1"]["scenario_audits"]["abnormal"]
        blob2 = bytearray(bytes.fromhex(rec_ab["diagnostic_bytes_hex"]))
        struct.pack_into("<I", blob2, D.D_OFF_RESTORE_AXI, 0x1234)
        v2 = D.evaluate_diagnostic(bytes(blob2), case="N1", scenario="abnormal")
        self.assertFalse(v2.passed)
        self.assertEqual(v2.code, "ABNORMAL_CHECK_FAILED")
        # Tamper timeout diag to claim restore or swap timeout magic -> reject.
        rec_to = self.audits["N0"]["scenario_audits"]["poll_timeout_zero"]
        blob3 = bytearray(bytes.fromhex(rec_to["diagnostic_bytes_hex"]))
        struct.pack_into("<I", blob3, D.D_OFF_RESTORE_PERFORMED, 1)
        v3 = D.evaluate_diagnostic(bytes(blob3), case="N0", scenario="poll_timeout")
        self.assertFalse(v3.passed)
        self.assertEqual(v3.code, "TIMEOUT_CHECK_FAILED")

    def test_separate_archives_written_to_temp_dir(self):
        with tempfile.TemporaryDirectory(prefix="p2d_artifacts_") as td:
            manifest = A.write_artifacts(td)
            out = Path(td)
            self.assertFalse(manifest["hardware_verified"])
            self.assertTrue(manifest["bundle_independence_ok"])
            self.assertEqual(set(manifest["cases"]), {"N0", "N1", "N2", "N3"})
            for case in ("N0", "N1", "N2", "N3"):
                cdir = out / case
                self.assertTrue((cdir / f"{case}.image.bin").is_file())
                self.assertTrue((cdir / f"{case}.code.bin").is_file())
                self.assertTrue((cdir / f"{case}.asm").is_file())
                meta = json.loads((cdir / "metadata.json").read_text())
                self.assertFalse(meta["hardware_verified"])
                self.assertEqual(meta["protocol_revision"], "P2-D-R3")
                audit = json.loads((cdir / "audit.json").read_text())
                self.assertEqual(audit["case"], case)
                self.assertFalse(audit["hardware_verified"])
                self.assertTrue(audit["offline_audit_ok"])


if __name__ == "__main__":
    unittest.main()
