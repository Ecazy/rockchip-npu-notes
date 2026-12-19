"""P2-C2 compile-time storage-domain and path-switch contract tests (offline only)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rk1828_nbuf_contract as C  # noqa: E402
from rk1828_nbuf_contract import (  # noqa: E402
    Access,
    Kick,
    KickSpec,
    Operand,
    Port,
    RestorePath,
    SetPath,
    Wait,
)


def kick(name, reads=(), writes=()):
    return KickSpec(
        name,
        tuple(Operand(n, p, d) for n, p, d in reads),
        tuple(Operand(n, p, d) for n, p, d in writes),
    )


class KickContractTests(unittest.TestCase):
    def test_n0_dram_copy_allowed_even_under_strict(self):
        k = kick("n0", [("src", Port.RD_DPU, "dram")], [("dst", Port.WR_DPU, "dram")])
        for pol in (C.STRICT_POLICY, C.STATIC_POLICY, C.OFFLINE_P2C_POLICY):
            d = C.check_kick(k, pol)
            self.assertTrue(d.allowed, (pol.name, d.message))
            self.assertEqual(d.requires_hardware_validation, [])

    def test_n1_read_dram_write_nbuf_is_independent_and_static(self):
        k = kick("n1", [("src", Port.RD_DPU, "dram")], [("dst", Port.WR_DPU, "nbuf")])
        d_static = C.check_kick(k, C.STATIC_POLICY)
        self.assertTrue(d_static.allowed)
        self.assertEqual(d_static.evidence["dst"], "N1:vendor_static")
        self.assertEqual(d_static.evidence["src"], "N0:verified_device")
        d_strict = C.check_kick(k, C.STRICT_POLICY)
        self.assertFalse(d_strict.allowed)
        self.assertEqual(d_strict.code, "STATIC_CAPABILITY_NOT_ALLOWED_BY_POLICY")

    def test_n2_lsu_nbuf_read_write_static(self):
        k = kick("n2", [("rd", Port.RD_LSU, "nbuf")], [("wr", Port.WR_LSU, "nbuf")])
        d = C.check_kick(k, C.STATIC_POLICY)
        self.assertTrue(d.allowed)
        self.assertEqual(d.evidence["rd"], "N2:vendor_static")
        self.assertEqual(d.evidence["wr"], "N2:vendor_static")

    def test_n3_nbuf_dpu_read_is_provisional_only_under_offline_policy(self):
        k = kick(
            "n3",
            [("input", Port.RD_DPU, "nbuf"), ("table", Port.RD_DPU, "nbuf")],
            [("output", Port.WR_DPU, "dram")],
        )
        d = C.check_kick(k, C.OFFLINE_P2C_POLICY)
        self.assertTrue(d.allowed)
        self.assertEqual(d.evidence["input"], "N3:provisional_assumed")
        self.assertEqual(d.requires_hardware_validation, ["N3"])
        self.assertTrue(any("N3" in a for a in d.assumptions))
        d_static = C.check_kick(k, C.STATIC_POLICY)
        self.assertFalse(d_static.allowed)
        self.assertEqual(d_static.code, "PROVISIONAL_CAPABILITY_REQUIRES_OFFLINE_POLICY")

    def test_independent_read_write_domain_combinations(self):
        dr_nb = kick("rD_wN", [("r", Port.RD_DPU, "dram")], [("w", Port.WR_DPU, "nbuf")])
        nb_dr = kick("rN_wD", [("r", Port.RD_DPU, "nbuf")], [("w", Port.WR_DPU, "dram")])
        nb_nb = kick("rN_wN", [("r", Port.RD_DPU, "nbuf")], [("w", Port.WR_DPU, "nbuf")])
        self.assertTrue(C.check_kick(dr_nb, C.STATIC_POLICY).allowed)
        self.assertTrue(C.check_kick(nb_dr, C.OFFLINE_P2C_POLICY).allowed)
        self.assertTrue(C.check_kick(nb_nb, C.OFFLINE_P2C_POLICY).allowed)
        self.assertFalse(C.check_kick(nb_dr, C.STATIC_POLICY).allowed)

    def test_n4_mixed_dpu_read_rejected_in_all_policies(self):
        k = kick(
            "n4",
            [("input", Port.RD_DPU, "dram"), ("table", Port.RD_DPU, "nbuf")],
            [("output", Port.WR_DPU, "dram")],
        )
        for pol in (C.OFFLINE_P2C_POLICY, C.STATIC_POLICY, C.STRICT_POLICY):
            d = C.check_kick(k, pol)
            self.assertFalse(d.allowed, pol.name)
            self.assertEqual(d.code, "N4_MIXED_DPU_READ_DOMAIN")

    def test_n5_n6_cna_nbuf_rejected_and_cna_dram_allowed(self):
        for port in C.CNA_READ_PORTS:
            k = kick("cna_nbuf", [(port.value, port, "nbuf")], [("out", Port.WR_DPU, "dram")])
            for pol in (C.OFFLINE_P2C_POLICY, C.STATIC_POLICY, C.STRICT_POLICY):
                d = C.check_kick(k, pol)
                self.assertFalse(d.allowed, (port, pol.name))
                self.assertEqual(d.code, "CNA_NBUF_UNSUPPORTED")
            kd = kick("cna_dram", [(port.value, port, "dram")], [("out", Port.WR_DPU, "dram")])
            self.assertTrue(C.check_kick(kd, C.STRICT_POLICY).allowed)

    def test_node2_sram_compute_rejected_and_unknown_domain_rejected(self):
        k = kick("n2s", [("input", Port.RD_DPU, "node2_sram")], [("out", Port.WR_DPU, "dram")])
        d = C.check_kick(k)
        self.assertFalse(d.allowed)
        self.assertEqual(d.code, "NODE2_SRAM_COMPUTE_UNSUPPORTED")
        ku = kick("unk", [("x", Port.RD_DPU, "weird")])
        self.assertEqual(C.check_kick(ku).code, "UNKNOWN_DOMAIN")


class SequenceContractTests(unittest.TestCase):
    def test_valid_lsu_nbuf_switch_access_restore(self):
        seq = [
            SetPath(Port.RD_LSU, "nbuf"),
            SetPath(Port.WR_LSU, "nbuf"),
            Access(Port.WR_LSU, "nbuf", "write pattern"),
            Access(Port.RD_LSU, "nbuf", "read pattern"),
            RestorePath(Port.RD_LSU),
            RestorePath(Port.WR_LSU),
            Access(Port.RD_LSU, "dram", "stack", is_stack=True),
        ]
        d = C.check_sequence(seq)
        self.assertTrue(d.allowed, d.message)

    def test_stack_while_lsu_remapped_rejected(self):
        seq = [
            SetPath(Port.WR_LSU, "nbuf"),
            Access(Port.WR_LSU, "dram", "stack", is_stack=True),
        ]
        d = C.check_sequence(seq)
        self.assertFalse(d.allowed)
        self.assertEqual(d.code, "STACK_WHILE_REMAPPED")

    def test_lsu_access_without_matching_path_rejected(self):
        d = C.check_sequence([Access(Port.RD_LSU, "nbuf")])
        self.assertFalse(d.allowed)
        self.assertEqual(d.code, "PATH_DOMAIN_MISMATCH")

    def test_dpu_task_requires_completion_and_restore_after_wait(self):
        k = kick("n3", [("r", Port.RD_DPU, "nbuf")], [("w", Port.WR_DPU, "dram")])
        ok_seq = [
            SetPath(Port.RD_DPU, "nbuf"),
            SetPath(Port.WR_DPU, "dram"),
            Kick(k),
            Wait("n3"),
            RestorePath(Port.RD_DPU),
        ]
        d = C.check_sequence(ok_seq)
        self.assertTrue(d.allowed, d.message)
        self.assertEqual(d.requires_hardware_validation, ["N3"])

        no_wait = ok_seq[:3] + [RestorePath(Port.RD_DPU)]
        d2 = C.check_sequence(no_wait)
        self.assertFalse(d2.allowed)
        self.assertEqual(d2.code, "PATH_CHANGE_WHILE_ACTIVE")

        no_restore = ok_seq[:-1]
        d3 = C.check_sequence(no_restore)
        self.assertFalse(d3.allowed)
        self.assertEqual(d3.code, "MISSING_RESTORE")

        missing_wait = ok_seq[:3]
        self.assertEqual(C.check_sequence(missing_wait).code, "MISSING_COMPLETION")

    def test_restore_required_before_next_kick(self):
        k1 = kick("n3", [("r", Port.RD_DPU, "nbuf")], [("w", Port.WR_DPU, "dram")])
        k2 = kick("n0", [("r", Port.RD_DPU, "dram")], [("w", Port.WR_DPU, "dram")])
        seq = [
            SetPath(Port.RD_DPU, "nbuf"),
            Kick(k1),
            Wait("n3"),
            Kick(k2),
        ]
        d = C.check_sequence(seq)
        self.assertFalse(d.allowed)
        self.assertEqual(d.code, "MISSING_RESTORE")

    def test_kick_requires_path_configured_and_mixed_rejected(self):
        k = kick("n3", [("r", Port.RD_DPU, "nbuf")], [("w", Port.WR_DPU, "dram")])
        d = C.check_sequence([Kick(k), Wait("n3")])
        self.assertFalse(d.allowed)
        self.assertEqual(d.code, "PATH_NOT_CONFIGURED")

        kmix = kick(
            "n4",
            [("a", Port.RD_DPU, "dram"), ("b", Port.RD_DPU, "nbuf")],
            [("w", Port.WR_DPU, "dram")],
        )
        d2 = C.check_sequence([Kick(kmix), Wait("n4")])
        self.assertFalse(d2.allowed)
        self.assertEqual(d2.code, "N4_MIXED_DPU_READ_DOMAIN")

    def test_wait_without_active_task_and_wrong_task(self):
        self.assertEqual(C.check_sequence([Wait("x")]).code, "WAIT_WITHOUT_ACTIVE_TASK")
        k = kick("n0", [("r", Port.RD_DPU, "dram")], [("w", Port.WR_DPU, "dram")])
        d = C.check_sequence([Kick(k), Wait("other")])
        self.assertFalse(d.allowed)
        self.assertEqual(d.code, "WAIT_TASK_MISMATCH")


if __name__ == "__main__":
    unittest.main()
