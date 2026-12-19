#!/usr/bin/env python3
"""Offline unit tests for RK1828 `.rknn`-free Raw Direct Control Stack."""
from __future__ import annotations

import ctypes
import hashlib
import json
import struct
import sys
import unittest
from pathlib import Path

PROG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROG_ROOT / "tools"))

import rk1828_fw_loader as FWL  # noqa: E402
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_fw_patch as FWP  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402


class TestRawDirectControl(unittest.TestCase):
    def test_ram_firmware_patcher_preserves_disk_and_resc_digests(self) -> None:
        fw_path = FWP.DEFAULT_STOCK_FW_PATH
        raw_before = fw_path.read_bytes()
        self.assertEqual(hashlib.sha256(raw_before).hexdigest(), FWP.EXPECTED_STOCK_FW_SHA256)

        patched, summary = FWP.patch_rkfw_bytes(raw_before)
        self.assertEqual(len(patched), len(raw_before))
        self.assertNotEqual(summary["patched_fw_sha256"], summary["stock_fw_sha256"])
        self.assertLess(summary["subsoc_os"]["c_blob_bytes"], summary["subsoc_os"]["cave_capacity_bytes"])
        self.assertLess(summary["node2_os"]["c_blob_bytes"], summary["node2_os"]["cave_capacity_bytes"])

        # Re-verify every RESC partition inside patched RKFW passes dual SHA256 verification
        parsed = FWL.parse_rkfw_image(patched, expected_sha256=None)
        by_name = {it.name: it for it in parsed.rkaf_items}
        self.assertTrue(FWP.verify_resc_digests(by_name["subsoc_os"].data))
        self.assertTrue(FWP.verify_resc_digests(by_name["node2_os"].data))

        # Verify fs_mount_oneshot fast-return (`c.li a0, 0; c.jr ra`) in subsoc_os
        sub_body = by_name["subsoc_os"].data[0x800:]
        off_fsm = FWP.SUBSOC_FS_MOUNT_VA - FWP.SUBSOC_BASE
        self.assertEqual(sub_body[off_fsm : off_fsm + 4].hex(), "01458280")

        # Verify stock disk file is completely untouched
        self.assertEqual(hashlib.sha256(fw_path.read_bytes()).hexdigest(), FWP.EXPECTED_STOCK_FW_SHA256)

    def test_fw_loader_patch_raw_service_mode(self) -> None:
        sim_stock = FWL.SimulatedFwBootBackend()
        rep_stock = FWL.load_firmware(
            backend=sim_stock, patch_raw_service=False, uuid_factory=lambda: bytes(range(16))
        )
        self.assertFalse(rep_stock["patch_raw_service"])
        self.assertEqual(rep_stock["fw_sha256"], FWP.EXPECTED_STOCK_FW_SHA256)

        sim_patched = FWL.SimulatedFwBootBackend()
        rep_patched = FWL.load_firmware(
            backend=sim_patched, patch_raw_service=True, uuid_factory=lambda: bytes(range(16))
        )
        self.assertTrue(rep_patched["patch_raw_service"])
        self.assertNotEqual(rep_patched["fw_sha256"], FWP.EXPECTED_STOCK_FW_SHA256)
        self.assertEqual(len(sim_stock.lba_writes), len(sim_patched.lba_writes))

    def test_c_shared_library_abi_and_struct_sizes(self) -> None:
        self.assertTrue(RD.DEFAULT_SO_PATH.is_file(), "librk1828_raw.so must be compiled")
        be = RD.CRawLibraryBackend()
        self.assertEqual(be.lib.rk1828_raw_abi_version(), RD.RK1828_RAW_ABI_VERSION)
        self.assertEqual(ctypes.sizeof(RD.CRawInfo), 192)
        self.assertEqual(ctypes.sizeof(RD.CRawAlloc), 40)
        self.assertEqual(ctypes.sizeof(RD.CRawTaskSpec), 24)
        self.assertEqual(ctypes.sizeof(RD.CRawTaskFault), 32)
        self.assertEqual(ctypes.sizeof(RD.CRawJobResult), 160)
        self.assertEqual(ctypes.sizeof(RD.CRawMmio32Op), 16)

    def test_rv32_register_whitelist_enforcement_rule_u10(self) -> None:
        # All 3 production RV32 kernels must pass strict U-10 GPR audit
        k0 = RD.build_l0_affine_xor_kernel()
        kh, spin_off = RD.build_l0_stamped_hang_kernel()
        l1 = RD.build_l1_micro_executor()
        self.assertEqual(struct.unpack_from("<I", kh, spin_off)[0], 0x0000006F)
        self.assertGreater(len(k0), 64)
        self.assertGreater(len(l1), 64)

        # Forbidden registers `s0` (x8), `sp` (x2), `s2` (x18) must fail closed
        for bad_reg in ("s0", "sp", "s2", "gp", "tp"):
            with self.assertRaises(ValueError):
                RD.assemble_rv32_image(f"    addi {bad_reg}, zero, 1\n1:  jal zero, 1b")

    def test_l1_descriptor_16byte_vector_payload_alignment(self) -> None:
        s0_plan = json.loads((RVG.S0_DIR / "main/plan.json").read_text(encoding="utf-8"))
        blob = RD.compile_events_to_l1(
            s0_plan["trace"],
            {
                "io_addr0": 0x01000000,
                "io_addr1": 0x01020000,
                "const_addr": 0x01040000,
                "internal_addr": 0x01080000,
            },
        )
        self.assertEqual(len(blob) % 64, 0)
        self.assertEqual(blob[:4], b"RV32")
        self.assertEqual(struct.unpack_from("<II", blob, 0x04), (1, RD.RV32_ENTRY_OFF))
        hdr = RD.parse_l1_descriptor_header(blob)
        self.assertEqual(hdr["magic_hex"], f"0x{RD.L1_MAGIC:08x}")
        self.assertEqual(hdr["status"], 0)
        self.assertEqual(hdr["completed_ops"], 0)
        self.assertEqual(hdr["polls_done"], 0)
        self.assertGreater(hdr["op_count"], 0)

        # Metadata at +0x60 exposes exact code length so U-10/loop audits scan only instructions.
        meta_magic, code_len, poll_count, action_count = struct.unpack_from("<4I", blob, RD.L1_META_OFF)
        self.assertEqual(meta_magic, RD.L1_META_MAGIC)
        self.assertGreater(code_len, 0)
        self.assertEqual(code_len % 4, 0)
        self.assertEqual(poll_count, 5)
        self.assertGreaterEqual(action_count, 1)
        code = blob[RD.RV32_ENTRY_OFF : RD.RV32_ENTRY_OFF + code_len]
        RD.verify_rv32_allowed_registers(code)
        padded_len = ((code_len + 63) // 64) * 64
        self.assertEqual((RD.RV32_ENTRY_OFF + padded_len) % 16, 0)
        self.assertLessEqual(RD.RV32_ENTRY_OFF + padded_len, len(blob))

        # C-31 / U-12: only bounded CSR 0x7d0 poll loops may branch backward; all other
        # control flow is straight-line or the final self-spin `jal zero, 0`.
        def sext(val: int, bits: int) -> int:
            sign = 1 << (bits - 1)
            return (val & (sign - 1)) - (val & sign)

        vec_loads = 0
        vec_stores = 0
        backward_branches = 0
        spins = 0
        for off in range(0, code_len, 4):
            w = struct.unpack_from("<I", code, off)[0]
            opc = w & 0x7F
            if opc == 0x07:
                vec_loads += 1
            elif opc == 0x27:
                vec_stores += 1
            elif opc == 0x63:
                imm = (
                    (((w >> 31) & 1) << 12)
                    | (((w >> 7) & 1) << 11)
                    | (((w >> 25) & 0x3F) << 5)
                    | (((w >> 8) & 0xF) << 1)
                )
                delta = sext(imm, 13)
                if delta < 0:
                    target = off + delta
                    self.assertGreaterEqual(target, 0)
                    self.assertLess(target, code_len)
                    tw = struct.unpack_from("<I", code, target)[0]
                    self.assertEqual(tw & 0x7F, 0x73, f"backward branch at +0x{off:x} not to CSR poll loop")
                    self.assertEqual((tw >> 12) & 0x7, 2)
                    self.assertEqual((tw >> 20) & 0xFFF, 0x7D0)
                    backward_branches += 1
            elif opc == 0x6F:
                imm = (
                    (((w >> 31) & 1) << 20)
                    | (((w >> 12) & 0xFF) << 12)
                    | (((w >> 20) & 1) << 11)
                    | (((w >> 21) & 0x3FF) << 1)
                )
                delta = sext(imm, 21)
                self.assertGreaterEqual(delta, 0, f"backward JAL at +0x{off:x} violates C-31/U-12")
                if delta == 0:
                    self.assertEqual(w, 0x0000006F)
                    spins += 1
            elif opc == 0x67:
                self.fail(f"unexpected JALR at +0x{off:x}")
        self.assertEqual(vec_loads, 13)
        self.assertEqual(vec_stores, 13)
        self.assertEqual(backward_branches, poll_count)
        self.assertGreaterEqual(spins, 1)

        # Keep the legacy L1DescriptorBuilder utility verified as well (16B-aligned payloads).
        legacy = RD.L1DescriptorBuilder()
        legacy.write32(0xFFF00018, 0)
        legacy.vec32(0xFFF04010, [0x11111111] * 28)
        legacy.vec16(0xFFF05020, list(range(7)))
        legacy.ddma_handshake()
        legacy.read32_discard(0x2C)
        legacy.poll_7d0()
        lb = legacy.build()
        self.assertEqual(len(lb) % 64, 0)
        self.assertEqual(RD.parse_l1_descriptor_header(lb)["magic_hex"], f"0x{RD.L1_MAGIC:08x}")
        pos = 32
        legacy_vecs = 0
        while pos < len(lb):
            op = struct.unpack_from("<I", lb, pos)[0]
            pos += 4
            if op == RD.L1_OP_END:
                break
            elif op in (RD.L1_OP_NOP, RD.L1_OP_DDMA_HANDSHAKE):
                continue
            elif op in (RD.L1_OP_WRITE32, RD.L1_OP_WRITE16):
                pos += 8
            elif op in (RD.L1_OP_READ32_DISCARD, RD.L1_OP_POLL_7D0):
                pos += 4
            elif op == RD.L1_OP_VEC32:
                _, cnt = struct.unpack_from("<II", lb, pos)
                pos += 8
                self.assertEqual(pos % 16, 0)
                pos += 4 * cnt
                legacy_vecs += 1
            elif op == RD.L1_OP_VEC16:
                _, cnt = struct.unpack_from("<II", lb, pos)
                pos += 8
                self.assertEqual(pos % 16, 0)
                pos += 4 * ((cnt + 1) // 2)
                legacy_vecs += 1
            else:
                self.fail(f"unexpected legacy L1 op={op} at {pos - 4}")
        self.assertEqual(legacy_vecs, 2)

    def test_rv32iv_machine_code_emulator_executes_l0_and_l1_kernels(self) -> None:
        """Execute the actual assembled RV32I+V machine code of L0, hang, and L1 micro-executor."""
        import numpy as np

        def sext(val: int, bits: int) -> int:
            sign = 1 << (bits - 1)
            return (val & (sign - 1)) - (val & sign)

        def run_rv32(mem: dict[int, int], start_pc: int, max_steps: int = 200000, csr7d0_seq: list[int] | None = None):
            regs = [0] * 32
            vbuf = bytearray(256)
            vl = 0
            sew_bytes = 4
            pc = start_pc & 0xFFFFFFFF
            mmio_writes: list[tuple[int, int, int]] = []
            rvv_load_addrs: list[int] = []
            rvv_store_addrs: list[int] = []
            csr_idx = 0

            def r8(a: int) -> int:
                return mem.get(a & 0xFFFFFFFF, 0)

            def w8(a: int, v: int) -> None:
                mem[a & 0xFFFFFFFF] = v & 0xFF

            def r32(a: int) -> int:
                if a >= 0xFFF00000:
                    return 0
                return r8(a) | (r8(a + 1) << 8) | (r8(a + 2) << 16) | (r8(a + 3) << 24)

            def w16(a: int, v: int) -> None:
                if a >= 0xFFF00000:
                    mmio_writes.append((2, a & 0xFFFFFFFF, v & 0xFFFF))
                    return
                w8(a, v)
                w8(a + 1, v >> 8)

            def w32(a: int, v: int) -> None:
                if a >= 0xFFF00000:
                    mmio_writes.append((4, a & 0xFFFFFFFF, v & 0xFFFFFFFF))
                    return
                w8(a, v)
                w8(a + 1, v >> 8)
                w8(a + 2, v >> 16)
                w8(a + 3, v >> 24)

            for step in range(max_steps):
                regs[0] = 0
                w = r32(pc)
                if w == 0x0000006F:  # jal zero, 0 (halt/spin)
                    return pc, regs, mmio_writes, step, rvv_load_addrs, rvv_store_addrs
                opc = w & 0x7F
                rd = (w >> 7) & 0x1F
                f3 = (w >> 12) & 0x7
                rs1 = (w >> 15) & 0x1F
                rs2 = (w >> 20) & 0x1F
                f7 = (w >> 25) & 0x7F
                next_pc = (pc + 4) & 0xFFFFFFFF

                if opc == 0x37:  # LUI
                    regs[rd] = w & 0xFFFFF000
                elif opc == 0x17:  # AUIPC
                    regs[rd] = (pc + (w & 0xFFFFF000)) & 0xFFFFFFFF
                elif opc == 0x6F:  # JAL
                    imm = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
                    off = sext(imm, 21)
                    regs[rd] = next_pc
                    next_pc = (pc + off) & 0xFFFFFFFF
                elif opc == 0x67:  # JALR
                    off = sext(w >> 20, 12)
                    t = (regs[rs1] + off) & 0xFFFFFFFE
                    regs[rd] = next_pc
                    next_pc = t
                elif opc == 0x63:  # BRANCH
                    imm = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
                    off = sext(imm, 13)
                    a, b = regs[rs1] & 0xFFFFFFFF, regs[rs2] & 0xFFFFFFFF
                    sa, sb = sext(a, 32), sext(b, 32)
                    cond = (
                        (f3 == 0 and a == b)
                        or (f3 == 1 and a != b)
                        or (f3 == 4 and sa < sb)
                        or (f3 == 5 and sa >= sb)
                        or (f3 == 6 and a < b)
                        or (f3 == 7 and a >= b)
                    )
                    if cond:
                        next_pc = (pc + off) & 0xFFFFFFFF
                elif opc == 0x03:  # LOAD
                    off = sext(w >> 20, 12)
                    addr = (regs[rs1] + off) & 0xFFFFFFFF
                    assert f3 == 2, f"unsupported load funct3={f3}"
                    regs[rd] = r32(addr)
                elif opc == 0x23:  # STORE
                    imm = ((w >> 25) << 5) | ((w >> 7) & 0x1F)
                    off = sext(imm, 12)
                    addr = (regs[rs1] + off) & 0xFFFFFFFF
                    if f3 == 2:
                        w32(addr, regs[rs2])
                    elif f3 == 1:
                        w16(addr, regs[rs2])
                    else:
                        raise AssertionError(f"unsupported store funct3={f3}")
                elif opc == 0x13:  # OP-IMM
                    imm = sext(w >> 20, 12)
                    u1 = regs[rs1] & 0xFFFFFFFF
                    sh = (w >> 20) & 0x1F
                    if f3 == 0:
                        regs[rd] = (u1 + imm) & 0xFFFFFFFF
                    elif f3 == 1:
                        regs[rd] = (u1 << sh) & 0xFFFFFFFF
                    elif f3 == 4:
                        regs[rd] = (u1 ^ (imm & 0xFFFFFFFF)) & 0xFFFFFFFF
                    elif f3 == 5:
                        if (w >> 30) & 1:
                            regs[rd] = (sext(u1, 32) >> sh) & 0xFFFFFFFF
                        else:
                            regs[rd] = (u1 >> sh) & 0xFFFFFFFF
                    elif f3 == 6:
                        regs[rd] = (u1 | (imm & 0xFFFFFFFF)) & 0xFFFFFFFF
                    elif f3 == 7:
                        regs[rd] = (u1 & (imm & 0xFFFFFFFF)) & 0xFFFFFFFF
                    else:
                        raise AssertionError(f"unsupported OP-IMM funct3={f3}")
                elif opc == 0x33:  # OP
                    u1, u2 = regs[rs1] & 0xFFFFFFFF, regs[rs2] & 0xFFFFFFFF
                    if f3 == 0 and f7 == 0:
                        regs[rd] = (u1 + u2) & 0xFFFFFFFF
                    elif f3 == 0 and f7 == 0x20:
                        regs[rd] = (u1 - u2) & 0xFFFFFFFF
                    elif f3 == 1 and f7 == 0:
                        regs[rd] = (u1 << (u2 & 0x1F)) & 0xFFFFFFFF
                    elif f3 == 4 and f7 == 0:
                        regs[rd] = u1 ^ u2
                    elif f3 == 7 and f7 == 0:
                        regs[rd] = u1 & u2
                    else:
                        raise AssertionError(f"unsupported OP f3={f3} f7={f7}")
                elif opc == 0x0F:  # FENCE
                    pass
                elif opc == 0x73:  # SYSTEM / CSRRS (csrr rd, 0x7d0)
                    csr = (w >> 20) & 0xFFF
                    assert csr == 0x7D0 and f3 == 2
                    if csr7d0_seq and csr_idx < len(csr7d0_seq):
                        val = csr7d0_seq[csr_idx]
                        csr_idx += 1
                    else:
                        val = 0
                    regs[rd] = val & 0xFFFFFFFF
                elif opc == 0x57:  # vsetvli
                    assert f3 == 7
                    zimm = (w >> 20) & 0x7FF
                    vsew = (zimm >> 3) & 0x7
                    sew_bytes = 1 << vsew
                    avl = regs[rs1] & 0xFFFFFFFF
                    vlmax = 256 // sew_bytes  # VLEN=256, LMUL=8 => 256 B
                    vl = min(avl, vlmax)
                    regs[rd] = vl
                elif opc == 0x07:  # vle16.v / vle32.v
                    base = regs[rs1] & 0xFFFFFFFF
                    rvv_load_addrs.append(base)
                    nbytes = vl * sew_bytes
                    for bi in range(nbytes):
                        vbuf[bi] = r8(base + bi)
                elif opc == 0x27:  # vse16.v / vse32.v
                    base = regs[rs1] & 0xFFFFFFFF
                    rvv_store_addrs.append(base)
                    for ei in range(vl):
                        if sew_bytes == 4:
                            val = struct.unpack_from("<I", vbuf, ei * 4)[0]
                            w32(base + ei * 4, val)
                        elif sew_bytes == 2:
                            val = struct.unpack_from("<H", vbuf, ei * 2)[0]
                            w16(base + ei * 2, val)
                        else:
                            raise AssertionError(f"unsupported sew_bytes={sew_bytes}")
                else:
                    raise AssertionError(f"unsupported opcode 0x{opc:02x} at pc=0x{pc:x}")
                pc = next_pc
            raise AssertionError("emulator exceeded max_steps without reaching spin loop")

        def load_bytes(mem: dict[int, int], addr: int, data: bytes) -> None:
            for i, b in enumerate(data):
                mem[(addr + i) & 0xFFFFFFFF] = b

        def read_bytes(mem: dict[int, int], addr: int, n: int) -> bytes:
            return bytes(mem.get((addr + i) & 0xFFFFFFFF, 0) for i in range(n))

        # 1. Emulate npu_kick_core boot stub at 0x0 -> L0 affine_xor kernel on core_id=2
        k0 = bytearray(RD.build_l0_affine_xor_kernel())
        bin_base = 0x00100000
        src_base = 0x00110000
        dst_base = 0x00120000
        arg_base = 0x00130000
        cid = 2
        struct.pack_into("<IIII", k0, 0x08, RD.RV32_ENTRY_OFF, cid, arg_base, arg_base)

        mem0: dict[int, int] = {}
        # npu_kick_core writes lw t1, 8(zero); jalr zero, 0(t1); bin_base + RD.RV32_ENTRY_OFF at 0x0..0x8
        load_bytes(mem0, 0x0, struct.pack("<III", 0x00802303, 0x00030067, bin_base + RD.RV32_ENTRY_OFF))
        load_bytes(mem0, bin_base, bytes(k0))
        src_u32 = np.arange(1, 33, dtype=np.uint32) * np.uint32(0x01010103)
        load_bytes(mem0, src_base, src_u32.tobytes())
        load_bytes(mem0, arg_base, struct.pack("<6I", src_base, dst_base, 32, 5, 0x12345678, 0xA5A5F00D) + b"\x00" * 40)

        halt_pc, _, mmio0, _, _, _ = run_rv32(mem0, 0x0)
        got_u32 = np.frombuffer(read_bytes(mem0, dst_base, 32 * 4), dtype=np.uint32)
        exp_u32 = ((((src_u32 << np.uint32(5)) + src_u32) + np.uint32(0x12345678)) ^ np.uint32(0xA5A5F00D)) + np.uint32(cid)
        self.assertTrue(np.array_equal(got_u32, exp_u32))
        stamp = struct.unpack_from("<4I", read_bytes(mem0, arg_base, 48), 32)
        self.assertEqual(stamp[:3], (0x52415730, cid, 32))
        # Entry initializes 0xfff02400 NOC window once, ends with completion IRQ 0xfff00060 = 1 (never exit-flushes 0xfff02404)!
        self.assertEqual(mmio0[-1], (4, 0xFFF00060, 1))
        self.assertEqual([x for x in mmio0 if x[1] == 0xFFF02404][-1][2], 0x2AAA4)

        # 2. Emulate L0 stamped hang kernel -> stops cleanly at exact spin_off with stamp written
        kh, spin_off = RD.build_l0_stamped_hang_kernel()
        kh_mut = bytearray(kh)
        struct.pack_into("<IIII", kh_mut, 0x08, RD.RV32_ENTRY_OFF, 3, arg_base, arg_base)
        mem_h: dict[int, int] = {}
        load_bytes(mem_h, 0x0, struct.pack("<III", 0x00802303, 0x00030067, bin_base + RD.RV32_ENTRY_OFF))
        load_bytes(mem_h, bin_base, bytes(kh_mut))
        halt_pc_h, _, mmio_h, _, _, _ = run_rv32(mem_h, 0x0)
        self.assertEqual(halt_pc_h, bin_base + spin_off)
        self.assertEqual(struct.unpack_from("<II", read_bytes(mem_h, arg_base, 8), 0), (0xDEAD1828, 3))
        self.assertEqual([x for x in mmio_h if x[1] == 0xFFF02404][-1][2], 0x2AAA4)

        # 3. Emulate self-contained unrolled RV32+V image of build_hw_fp16_copy_l1
        copy_img = bytearray(RD.build_hw_fp16_copy_l1(0x00300000, 0x00320000, 36864))
        poll_count_cp = struct.unpack_from("<I", copy_img, 0x68)[0]
        self.assertEqual(poll_count_cp, 2)
        # node2_os populates +0x08..+0x1b before launch (entry_off, core_id, arg_local/lo/hi)
        struct.pack_into("<IIIII", copy_img, 0x08, RD.RV32_ENTRY_OFF, 1, bin_base, bin_base, 0)
        mem_l1: dict[int, int] = {}
        load_bytes(mem_l1, 0x0, struct.pack("<III", 0x00070000, 0xABCD0000, 0))  # 0x4(zero) DDMA handshake word
        load_bytes(mem_l1, bin_base, bytes(copy_img))
        _, _, mmio_l1, _, rvv_loads_l1, rvv_stores_l1 = run_rv32(
            mem_l1,
            bin_base + RD.RV32_ENTRY_OFF,
            csr7d0_seq=[0x80000000, 0x00000001, 0x80000000, 0x00000001],
        )
        self.assertGreaterEqual(len(rvv_loads_l1), 3)
        self.assertTrue(all((a % 16) == 0 for a in rvv_loads_l1))
        self.assertTrue(all((a % 16) == 0 for a in rvv_stores_l1))
        cp_code_len = struct.unpack_from("<I", copy_img, 0x64)[0]
        cp_payload_off = RD.RV32_ENTRY_OFF + ((cp_code_len + 63) // 64) * 64
        self.assertEqual(rvv_loads_l1[0], bin_base + cp_payload_off)
        first_vec_l1 = [x for x in mmio_l1 if x[1] == 0xFFF04010]
        self.assertEqual(first_vec_l1[0], (4, 0xFFF04010, 0x40802211))
        hdr_after = RD.parse_l1_descriptor_header(read_bytes(mem_l1, bin_base, 0x60))
        self.assertEqual(hdr_after["status"], 4)
        self.assertEqual(hdr_after["core_id_seen"], 1)
        self.assertEqual(hdr_after["polls_done"], 2)
        self.assertEqual(hdr_after["completed_ops"], hdr_after["op_count"])
        self.assertEqual(hdr_after["last_csr7d0_hex"], "0x00000001")
        # Verify final MMIO write is completion IRQ 0xfff00060 = 1 and NO exit write to 0xfff02404!
        self.assertEqual(mmio_l1[-1], (4, 0xFFF00060, 1))
        fff02404_writes = [x for x in mmio_l1 if x[1] == 0xFFF02404]
        self.assertEqual(fff02404_writes[-1][2], 0x2AAA4)

        # 4. Emulate self-contained unrolled RV32+V image of S0 trace
        s0_plan = json.loads((RVG.S0_DIR / "main/plan.json").read_text(encoding="utf-8"))
        s0_img = bytearray(
            RD.compile_events_to_l1(
                s0_plan["trace"],
                {
                    "io_addr0": 0x01000000,
                    "io_addr1": 0x01020000,
                    "const_addr": 0x01040000,
                    "internal_addr": 0x01080000,
                },
            )
        )
        s0_polls = struct.unpack_from("<I", s0_img, 0x68)[0]
        self.assertEqual(s0_polls, 5)
        struct.pack_into("<IIIII", s0_img, 0x08, RD.RV32_ENTRY_OFF, 0, bin_base, bin_base, 0)
        mem_s0: dict[int, int] = {}
        load_bytes(mem_s0, 0x0, struct.pack("<III", 0x00070000, 0xABCD0000, 0))
        load_bytes(mem_s0, bin_base, bytes(s0_img))
        _, _, mmio_s0, _, rvv_loads_s0, rvv_stores_s0 = run_rv32(
            mem_s0,
            bin_base + RD.RV32_ENTRY_OFF,
            csr7d0_seq=[0x80000000, 0x00000001] * s0_polls,
        )
        self.assertGreaterEqual(len(rvv_loads_s0), 10)
        self.assertTrue(all((a % 16) == 0 for a in rvv_loads_s0))
        self.assertTrue(all((a % 16) == 0 for a in rvv_stores_s0))
        s0_code_len = struct.unpack_from("<I", s0_img, 0x64)[0]
        s0_payload_off = RD.RV32_ENTRY_OFF + ((s0_code_len + 63) // 64) * 64
        self.assertEqual(rvv_loads_s0[0], bin_base + s0_payload_off)
        first_vec_s0 = [x for x in mmio_s0 if x[1] == 0xFFF04010]
        self.assertEqual(first_vec_s0[0], (4, 0xFFF04010, 0x40804411))
        hdr_s0 = RD.parse_l1_descriptor_header(read_bytes(mem_s0, bin_base, 0x60))
        self.assertEqual(hdr_s0["status"], 4)
        self.assertEqual(hdr_s0["core_id_seen"], 0)
        self.assertEqual(hdr_s0["polls_done"], s0_polls)
        self.assertEqual(hdr_s0["completed_ops"], hdr_s0["op_count"])
        self.assertEqual(hdr_s0["last_csr7d0_hex"], "0x00000001")
        self.assertEqual(mmio_s0[-1], (4, 0xFFF00060, 1))
        self.assertEqual([x for x in mmio_s0 if x[1] == 0xFFF02404][-1][2], 0x2AAA4)

    def test_p0a_noc_probe_static_layout_and_counter_reads(self) -> None:
        specs = RD.expected_noc_probe_specs()
        self.assertEqual(len(specs), 22)
        self.assertEqual(specs[0].base, 0x1034020000)
        self.assertEqual(specs[1].base, 0x1034020400)
        self.assertNotIn(0x0103F40200, [s.base for s in specs])
        self.assertEqual(specs[0].kind, "cbuf")
        self.assertEqual(specs[1].kind, "cbuf")
        for s in list(specs[:2]) + [x for x in specs if x.kind == "dram_b"]:
            self.assertEqual(
                (s.main_ctl_init, s.main_ctl_final), (0x80, 0x88)
            )
            self.assertEqual(
                (s.byte_src_off, s.chain_src_off, s.byte_val_off, s.chain_val_off),
                (0x284, 0x294, 0x28C, 0x29C),
            )
        dram_a = [s for s in specs if s.kind == "dram_a"]
        self.assertEqual(len(dram_a), 8)
        for s in dram_a:
            self.assertEqual(
                (s.main_ctl_init, s.main_ctl_final), (0x08, 0x08)
            )
            self.assertEqual(
                (s.byte_src_off, s.chain_src_off, s.byte_val_off, s.chain_val_off),
                (0x204, 0x214, 0x20C, 0x21C),
            )
        self.assertEqual(
            specs[0].arm_ops(),
            [
                (1, 0x103402000C, 0x00),
                (1, 0x1034020008, 0x80),
                (1, 0x1034020284, 0x08),
                (1, 0x1034020294, 0x10),
                (1, 0x1034020008, 0x88),
                (1, 0x103402000C, 0x01),
            ],
        )
        self.assertEqual(
            specs[2].arm_ops(),
            [
                (1, 0x0C0203000C, 0x00),
                (1, 0x0C02030008, 0x08),
                (1, 0x0C02030204, 0x08),
                (1, 0x0C02030214, 0x10),
                (1, 0x0C0203000C, 0x01),
            ],
        )

        class RecordingBackend(RD.SimulatedRawBackend):
            def __init__(self):
                super().__init__()
                self.batches = []

            def mmio32_batch(self, domain_mode, ops):
                rdt, vals = super().mmio32_batch(domain_mode, ops)
                self.batches.append([tuple(int(x) for x in op) for op in ops])
                return rdt, vals

        backend = RecordingBackend()
        backend.mmio[RD.NOC_LOCAL_NOC_BASES[0]] = 0xA0
        dev = RD.RawNpuDevice(backend=backend)
        probe = dev.noc_probe()
        probe.start()
        self.assertEqual(len(probe.probe_specs), 22)
        self.assertEqual([len(b) for b in backend.batches[:6]], [52, 56, 56, 12, 26, 52])
        arm_expected = [op for s in specs for op in s.arm_ops()]
        self.assertEqual(backend.batches[1] + backend.batches[2] + backend.batches[3], arm_expected)
        go_read = backend.batches[4]
        self.assertEqual(go_read[0], (0, specs[0].base + 0x08, 0))
        go = backend.batches[5]
        self.assertIn((1, specs[0].base + 0x08, 0x88), go)
        self.assertIn((1, specs[0].base + 0x28, 1), go)
        self.assertIn((1, specs[2].base + 0x08, 0x08), go)
        self.assertIn((1, RD.NOC_LOCAL_NOC_BASES[0], 0xA4), go)
        self.assertIn((0, RD.NOC_LOCAL_NOC_BASES[0] + 0x40, 0), go)

        backend.sim_cbuf_traffic = 0x12345
        backend.sim_dram_traffic[0] = 0x1ABCD
        backend.sim_dram_traffic[1] = 0x2345
        stat = probe.stop()
        self.assertEqual(len(backend.batches), 8)
        self.assertEqual([len(backend.batches[6]), len(backend.batches[7])], [52, 26])
        self.assertEqual(stat["cbuf_probes_bytes"], [0x12345, 0])
        self.assertEqual(stat["cbuf_bytes"], 0x12345)
        self.assertEqual(stat["dram_node_bytes"][0], 0x1ABCD)
        self.assertEqual(stat["dram_node_bytes"][1], 0x2345)
        stop_read = backend.batches[6]
        self.assertIn((0, specs[2].base + 0x20C, 0), stop_read)
        self.assertIn((0, specs[2].base + 0x21C, 0), stop_read)
        self.assertIn((0, specs[4].base + 0x28C, 0), stop_read)
        self.assertIn((0, specs[4].base + 0x29C, 0), stop_read)
        disarm = backend.batches[7]
        self.assertIn((1, RD.NOC_LOCAL_NOC_BASES[0], 0xA0), disarm)
        self.assertIn((1, specs[0].base + 0x0C, 0), disarm)

    def test_p0b_discovery_fail_closed_and_old_address_rejected(self) -> None:
        specs = RD.expected_noc_probe_specs()
        valid = list(RD.NOC_LOCAL_NOC_BASES) + [
            specs[0].base, specs[1].base
        ] + [s.base for s in specs[2:]]
        _, _, report = RD.validate_noc_discovery_values(valid)
        self.assertTrue(report["ok"])
        self.assertEqual(report["reason"], "static_table_match")

        cases = [
            ("all_zero_table", [0] * 26),
            ("mixed_invalid_table", [valid[0], 0] + valid[2:]),
            ("duplicate_addresses", valid[:5] + [valid[4]] + valid[6:]),
            ("out_of_window_or_unknown_address", [0x1234567800] + valid[1:]),
        ]
        for reason, vals in cases:
            with self.subTest(reason=reason):
                with self.assertRaises(RD.NocProbeUnavailable) as cm:
                    RD.validate_noc_discovery_values(vals)
                self.assertEqual(cm.exception.reason, reason)
                self.assertFalse(cm.exception.discovery_report["ok"])
                self.assertEqual(len(cm.exception.raw_discovery), 26)

        bad = valid[:]
        bad[4] = 0x0103F40200  # old, wrong CBUF0 default must fail closed
        with self.assertRaises(RD.NocProbeUnavailable) as cm:
            RD.validate_noc_discovery_values(bad)
        self.assertEqual(cm.exception.reason, "unaligned_address")

        backend = RD.SimulatedRawBackend()
        cbuf0_table_va = RD.NocBandwidthProbe.PROBE_SYS_VA + 0x70
        backend._set_u64(cbuf0_table_va, 0x0103F40200)
        probe = RD.NocBandwidthProbe(RD.RawNpuDevice(backend=backend))
        with self.assertRaises(RD.NocProbeUnavailable) as cm:
            probe.start()
        self.assertEqual(cm.exception.reason, "unaligned_address")
        self.assertEqual(probe.probe_specs, ())
        self.assertFalse(probe.discovery_report["ok"])
        self.assertEqual(backend.rpc_seq_count(), 1)
        self.assertEqual(cbuf0_table_va, 0x54029E990)

    def test_p0c_subsoc_mmio_whitelist_and_batch_atomicity(self) -> None:
        valid_batch = [
            (1, 0x103402000C, 0),
            (1, 0x1034020008, 0x80),
            (1, 0x1034020284, 0x08),
            (1, 0x1034020294, 0x10),
            (1, 0x1034020008, 0x88),
            (1, 0x103402000C, 1),
            (0, 0x1034020008, 0),
            (0, 0x103402028C, 0),
            (1, 0x0C02030204, 0x08),
            (1, 0x0C02030214, 0x10),
            (0, 0x0C01010040, 0),
        ]
        RD.validate_subsoc_mmio_batch_ops(valid_batch)
        bad_cases = [
            (0, 0x0103F4020C, 0),  # old CBUF0 address
            (1, 0x1034020284, 0x10),  # wrong BYTE source value
            (1, 0x0C02030284, 0x08),  # wrong counter bank for type A
            (2, 0x103402000C, 0),  # illegal op
            (1, 0x1034020000, 0x01),  # offset not whitelisted
            (1, 0x54029E950, 0),  # probe_sys table is read-only
            (0, 0x0C01010004, 0),  # local NoC offset not readable
        ]
        for op, addr, val in bad_cases:
            with self.subTest(op=op, addr=hex(addr), val=hex(val)):
                with self.assertRaises(RD.SubsocMmioRejected):
                    RD.validate_subsoc_mmio_batch_ops([(op, addr, val)])

        backend = RD.SimulatedRawBackend()
        before_mmio = dict(backend.mmio)
        before_rpc = backend.rpc_seq_count()
        trailing_bad = valid_batch + [(1, 0x0103F4020C, 0)]
        with self.assertRaises(RD.RawRpcError) as cm:
            backend.mmio32_batch(RD.MMIO_DOMAIN_SUBSOC, trailing_bad)
        self.assertEqual(cm.exception.rc, -22)
        self.assertEqual(backend.mmio, before_mmio)
        self.assertEqual(backend.rpc_seq_count(), before_rpc)

    def test_p0c_firmware_cave_layout_and_relocation_preserved(self) -> None:
        subsoc_blob, _ = FWP.get_compiled_blobs()
        cap = FWP.SUBSOC_MQ_VA - FWP.SUBSOC_C_ENTRY_VA
        self.assertLessEqual(len(subsoc_blob), cap)
        raw = FWP.DEFAULT_STOCK_FW_PATH.read_bytes()
        patched, summary = FWP.patch_rkfw_bytes(raw)
        parsed = FWL.parse_rkfw_image(patched, expected_sha256=None)
        by_name = {it.name: it for it in parsed.rkaf_items}
        sub = by_name["subsoc_os"].data
        body = sub[0x800:]
        base = FWP.SUBSOC_BASE
        rep, req = FWP.build_subsoc_trampolines()
        off = lambda va: va - base
        self.assertEqual(
            body[off(FWP.SUBSOC_REPLY_TRAMP_VA) : off(FWP.SUBSOC_REPLY_TRAMP_VA) + len(rep)],
            rep,
        )
        self.assertEqual(
            body[off(FWP.SUBSOC_REQ_TRAMP_VA) : off(FWP.SUBSOC_REQ_TRAMP_VA) + len(req)],
            req,
        )
        self.assertEqual(
            body[off(FWP.SUBSOC_C_ENTRY_VA) : off(FWP.SUBSOC_C_ENTRY_VA) + len(subsoc_blob)],
            subsoc_blob,
        )
        self.assertLessEqual(off(FWP.SUBSOC_C_ENTRY_VA) + len(subsoc_blob), off(FWP.SUBSOC_MQ_VA))
        self.assertLessEqual(FWP.SUBSOC_MQ_POOL_VA + 4 * 24, FWP.SUBSOC_SLOT_VA)
        self.assertEqual(len(rep), 0x38)
        self.assertEqual(rep[0x30:], FWP.struct.pack("<Q", FWP.RAWSERV_TAG))
        self.assertEqual(body[off(FWP.SUBSOC_MQ_VA):off(FWP.SUBSOC_SLOT_VA)], b"\x00" * (FWP.SUBSOC_SLOT_VA - FWP.SUBSOC_MQ_VA))
        self.assertTrue(FWP.verify_resc_digests(sub))
        self.assertEqual(summary["subsoc_os"]["c_blob_bytes"], len(subsoc_blob))

    def test_p0d_rpc_timeout_persists_failure_before_close(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)

            class TimeoutBackend(RD.SimulatedRawBackend):
                def __init__(self) -> None:
                    super().__init__()
                    self.failure_seen_at_close = False
                    self.snapshot: dict = {}
                    self.close_called = False

                def mmio32_batch(self, domain_mode, ops):
                    raise RD.RawRpcError(
                        "rk1828_raw_mmio32_batch",
                        -110,
                        "ctrl msg type=3 ACK timeout on vid=1",
                        host_elapsed_ms=4500.0,
                        tainted=True,
                    )

                def close(self) -> None:
                    self.close_called = True
                    f = td_path / "failure_diagnostic.json"
                    self.failure_seen_at_close = f.is_file()
                    if f.is_file():
                        self.snapshot = json.loads(f.read_text(encoding="utf-8"))
                    super().close()

            backend = TimeoutBackend()
            dev = RD.RawNpuDevice(
                backend=backend, diagnostic_dir=td_path, phase_prefix="gate4"
            )
            with self.assertRaises(RD.RawRpcError):
                with dev:
                    dev.record_phase("alloc.done", note="simulated")
                    dev.noc_probe().start()
            self.assertTrue(backend.close_called)
            self.assertTrue(backend.failure_seen_at_close)
            doc = backend.snapshot
            self.assertFalse(doc["ok"])
            self.assertTrue(doc["persisted_before_close"])
            self.assertEqual(doc["phase"], "pre_close_failure")
            self.assertEqual(doc["exception_diagnostic"]["raw_rc"], -110)
            phases = [r["phase"] for r in doc["recent_phase_trace"]]
            self.assertIn("gate4.alloc.done", phases)
            self.assertIn("gate4.probe.discover.enter", phases)
            self.assertIn("gate4.probe.discover.error", phases)
            for rec in doc["recent_phase_trace"]:
                self.assertIn("time", rec)
                self.assertIn("phase", rec)
                self.assertIn("rpc_seq", rec)
            enter = next(
                r for r in doc["recent_phase_trace"]
                if r["phase"] == "gate4.probe.discover.enter"
            )
            self.assertEqual(enter["ops_count"], 52)
            self.assertTrue(enter["addr_min"].startswith("0x"))
            self.assertTrue(enter["addr_max"].startswith("0x"))
            err = next(
                r for r in doc["recent_phase_trace"]
                if r["phase"] == "gate4.probe.discover.error"
            )
            self.assertEqual(err["rc"], -110)
            phase_log = td_path / "device_phase_trace.jsonl"
            self.assertTrue(phase_log.is_file())
            log_lines = [json.loads(x) for x in phase_log.read_text(encoding="utf-8").splitlines() if x]
            log_phases = [r["phase"] for r in log_lines]
            self.assertIn("gate4.close.enter", log_phases)
            self.assertIn("gate4.close.backend.enter", log_phases)

    def test_p1_gate4_split_independent_json_and_phase_buffering(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dev = RD.RawNpuDevice(
                backend=RD.SimulatedRawBackend(),
                diagnostic_dir=td_path,
                phase_prefix="gate4c",
            )
            dev.record_phase("before_buffering")
            log_p = td_path / "device_phase_trace.jsonl"
            lines0 = log_p.read_text(encoding="utf-8").splitlines()
            dev.begin_phase_buffering()
            dev.record_phase("inside_buffering.one", ops_count=1)
            dev.record_phase("inside_buffering.two", ops_count=2)
            self.assertEqual(log_p.read_text(encoding="utf-8").splitlines(), lines0)
            dev.end_phase_buffering()
            lines1 = log_p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines1), len(lines0) + 2)
            self.assertIn("gate4c.inside_buffering.one", "\n".join(lines1))

            out = td_path / "gates"
            rep = RVG.run_all_gates(
                dev_path=RD.DEFAULT_DEV,
                fw_path=FWP.DEFAULT_STOCK_FW_PATH,
                live=False,
                out_dir=out,
            )
            self.assertTrue(rep["ok"])
            for key in ("gate1", "gate2", "gate3", "gate4a", "gate4b", "gate4c", "gate4"):
                self.assertIn(key, rep)
            self.assertTrue(rep["gate4a"]["pass"])
            self.assertTrue(rep["gate4b"]["pass"])
            self.assertTrue(rep["gate4c"]["pass"])
            self.assertFalse(rep["gate4a"]["noc_dependency"])
            self.assertFalse(rep["gate4b"]["noc_dependency"])
            self.assertTrue(rep["gate4c"]["noc_dependency"])
            self.assertTrue(rep["gate4c"]["probe_available"])
            self.assertEqual(rep["gate4c"]["probe_types"], {"cbuf": 2, "dram_a": 8, "dram_b": 12})
            self.assertTrue(rep["gate4c"]["noc_telemetry"]["cbuf_bytes"] > 0)
            self.assertTrue(rep["gate4c"]["noc_telemetry"]["dram_total_bytes"] > 0)
            acc = rep["gate4c"]["traffic_accounting"]
            self.assertEqual(
                acc["workload_payload_bytes"]["dram_subtotal"], 90112
            )
            self.assertEqual(
                acc["workload_payload_bytes"]["cbuf_subtotal"], 16384
            )
            self.assertEqual(
                acc["host_setup_before_probe_start_bytes"]["dram_subtotal"], 39296
            )
            self.assertEqual(
                acc["verification_readback_before_probe_stop_bytes"]["dram_subtotal"], 53248
            )
            self.assertEqual(
                acc["simulated_expected_totals_bytes"]["dram_bank0_bytes"], 182656
            )
            self.assertEqual(
                rep["gate4c"]["noc_telemetry"]["dram_total_bytes"], 182656
            )
            self.assertEqual(
                rep["gate4c"]["noc_telemetry"]["cbuf_bytes"], 16384
            )
            for fname in (
                "gate1_boot_dma_l0_coexistence.json",
                "gate2_hang_soft_reset.json",
                "gate3_multicore_async_l1.json",
                "gate4a_s0_golden.json",
                "gate4b_layer0_operators.json",
                "gate4c_noc_telemetry.json",
                "raw_direct_acceptance_summary.json",
            ):
                self.assertTrue((out / fname).is_file(), fname)
            phases = [
                json.loads(ln)["phase"]
                for ln in (out / "device_phase_trace.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertFalse(any(p.startswith("gate4a.probe.") for p in phases))
            self.assertFalse(any(p.startswith("gate4b.probe.") for p in phases))
            self.assertTrue(any(p.startswith("gate4c.probe.") for p in phases))

    def test_p1_gate4c_failure_preserves_4a_4b_outputs(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            orig = RVG.run_gate4c
            try:
                def _boom(**_kw):
                    raise RD.RawRpcError(
                        "rk1828_raw_mmio32_batch",
                        -110,
                        "simulated Gate 4C timeout",
                        host_elapsed_ms=4500.0,
                        tainted=True,
                    )

                RVG.run_gate4c = _boom
                with self.assertRaises(RD.RawRpcError):
                    RVG.run_all_gates(
                        dev_path=RD.DEFAULT_DEV,
                        fw_path=FWP.DEFAULT_STOCK_FW_PATH,
                        live=False,
                        out_dir=out,
                    )
            finally:
                RVG.run_gate4c = orig
            for fname in (
                "gate4a_s0_golden.json",
                "gate4b_layer0_operators.json",
            ):
                self.assertTrue((out / fname).is_file(), fname)
            self.assertFalse((out / "gate4c_noc_telemetry.json").exists())
            diag = json.loads((out / "failure_diagnostic.json").read_text(encoding="utf-8"))
            self.assertFalse(diag["ok"])
            self.assertIn("gate4a", diag["completed_gates"])
            self.assertIn("gate4b", diag["completed_gates"])
            self.assertNotIn("gate4c", diag["completed_gates"])
            self.assertEqual(diag["exception_diagnostic"]["raw_rc"], -110)

    def test_p1_independent_cli_gate4a_entry(self) -> None:
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = RVG.main(
                    ["--dry-run", "--only-gate", "4a", "--out-dir", str(out)]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((out / "gate4a_s0_golden.json").is_file())
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["gate"], "Gate 4A")

    def test_all_four_gates_offline_simulation(self) -> None:
        rep = RVG.run_all_gates(
            dev_path=RD.DEFAULT_DEV,
            fw_path=FWP.DEFAULT_STOCK_FW_PATH,
            live=False,
        )
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["gate1"]["pass"])
        self.assertTrue(rep["gate2"]["pass"])
        self.assertEqual(rep["gate2"]["power_cycles_used"], 0)
        self.assertEqual(rep["gate2"]["post_reset_consecutive_runs"]["passed"], 100)
        self.assertTrue(rep["gate3"]["pass"])
        self.assertTrue(rep["gate4"]["pass"])
        self.assertEqual(rep["gate4"]["rknn_containers_used"], 0)




def _build_rpc_reply_frame(req_bytes: bytes, payload: bytes, *, override_seq: int | None = None, override_op: int | None = None) -> bytes:
    assert len(req_bytes) >= 0x80
    hdr = bytearray(req_bytes[:0x80])
    seq = struct.unpack_from("<I", req_bytes, 0x24)[0] if override_seq is None else int(override_seq)
    op = struct.unpack_from("<I", req_bytes, 0x34)[0] if override_op is None else int(override_op)
    total_len = 0x80 + len(payload)
    struct.pack_into("<I", hdr, 0x00, 0x05019D62)
    struct.pack_into("<I", hdr, 0x24, seq & 0xFFFFFFFF)
    struct.pack_into("<I", hdr, 0x30, 0x01352891)
    struct.pack_into("<I", hdr, 0x34, op & 0xFFFFFFFF)
    struct.pack_into("<Q", hdr, 0x38, total_len)
    return bytes(hdr) + payload


def _build_job_payload(
    *,
    status: int = 0,
    job_id: int = 1,
    task_count: int = 1,
    done_mask: int = 1,
    submit_rdtime: int = 24_000_000,
    done_rdtime: int = 24_001_200,
    tasks: list[tuple[int, int, int, int, int, int, int, int]] | None = None,
) -> bytes:
    buf = bytearray(160)
    struct.pack_into(
        "<iIIIQQ",
        buf,
        0,
        int(status),
        int(job_id),
        int(task_count),
        int(done_mask),
        int(submit_rdtime),
        int(done_rdtime),
    )
    tlist = tasks if tasks is not None else [(0, 3, 0x100, 0, 0, 0, 1, 0)]
    for idx, t in enumerate(tlist[:4]):
        struct.pack_into("<i7I", buf, 0x20 + idx * 32, *t)
    return bytes(buf)


class TestRawRpcFaultInjection(unittest.TestCase):
    """P3 pure offline fault-injection tests exercising compiled librk1828_raw.so + Python SDK."""

    def test_p3_1_c_transport_timeout_minus110_never_masquerades_as_success(self) -> None:
        import ctypes

        for method_name in ("submit", "poll", "wait"):
            with self.subTest(method=method_name):
                backend = RD.CRawLibraryBackend.from_mock_transport(lambda _req, _tmo: (-110, b""))
                try:
                    with self.assertRaises(RD.RawRpcError) as cm:
                        if method_name == "submit":
                            backend.submit([(0, 0x100, 0x400080100, 0x400088880)], sync=True, timeout_ms=1000)
                        elif method_name == "poll":
                            backend.poll(1)
                        else:
                            backend.wait(1, timeout_ms=1000)
                    self.assertEqual(cm.exception.rc, -110)
                    self.assertTrue(cm.exception.tainted)
                    self.assertTrue(backend.is_tainted())
                finally:
                    backend.close()

        backend = RD.CRawLibraryBackend.from_mock_transport(lambda _req, _tmo: (-110, b""))
        try:
            spec = (RD.CRawTaskSpec * 1)()
            spec[0].core_id = 0
            spec[0].entry_off = 0x100
            spec[0].bin_paddr = 0x400080100
            spec[0].arg_paddr = 0x400088880
            jr_c = RD.CRawJobResult()
            rc = backend.lib.rk1828_raw_submit(backend.ctx, spec, 1, 1, 1000, ctypes.byref(jr_c))
            self.assertEqual(rc, -110)
            self.assertEqual(jr_c.status, -110)
        finally:
            backend.close()

    def test_p3_2_valid_device_task_timeout_reply_preserves_fault_snapshot(self) -> None:
        calls = [0]

        def _seq_handler(req: bytes, _tmo: int) -> tuple[int, bytes]:
            calls[0] += 1
            if calls[0] == 1:
                pay = _build_job_payload(
                    status=RD.ERR_CORE_TIMEOUT_RESET,
                    job_id=9,
                    task_count=1,
                    done_mask=0,
                    submit_rdtime=48_000_000,
                    done_rdtime=48_600_000,
                    tasks=[(2, 2, 0x0, 0x00080210, 0x1, 0x14, 0x0, 1)],
                )
                return 0, _build_rpc_reply_frame(req, pay)
            pay_ok = _build_job_payload(
                status=0,
                job_id=10,
                task_count=1,
                done_mask=1,
                tasks=[(0, 3, 0x0, 0x0, 0x0, 0x0, 0x1, 0)],
            )
            return 0, _build_rpc_reply_frame(req, pay_ok)

        backend = RD.CRawLibraryBackend.from_mock_transport(_seq_handler)
        try:
            jr_tmo = backend.submit([(2, 0x100, 0x480080100, 0x480088880)], sync=True, timeout_ms=25)
            RD.validate_job_result(jr_tmo, expected_cores=[2], expected_status=RD.ERR_CORE_TIMEOUT_RESET)
            self.assertEqual(jr_tmo.raw_rc, 0)
            self.assertEqual(jr_tmo.status, -110)
            self.assertTrue(jr_tmo.timed_out_and_reset)
            self.assertEqual(jr_tmo.job_id, 9)
            self.assertEqual(jr_tmo.tasks[0].core_id, 2)
            self.assertEqual(jr_tmo.tasks[0].pc, 0x00080210)
            self.assertEqual(jr_tmo.tasks[0].raw_status, 0x14)
            self.assertTrue(jr_tmo.tasks[0].was_reset)
            self.assertFalse(backend.is_tainted())

            jr_next = backend.submit([(0, 0x100, 0x400080100, 0x400088880)], sync=True, timeout_ms=1000)
            RD.validate_job_result(jr_next, expected_cores=[0], expected_status=0)
            self.assertEqual(jr_next.job_id, 10)
        finally:
            backend.close()

    def test_p3_3_status0_with_job_id_zero_rejected(self) -> None:
        def _handler(req: bytes, _tmo: int) -> tuple[int, bytes]:
            pay = _build_job_payload(status=0, job_id=0, task_count=1, done_mask=1)
            return 0, _build_rpc_reply_frame(req, pay)

        backend = RD.CRawLibraryBackend.from_mock_transport(_handler)
        try:
            with self.assertRaises(RD.RawJobValidationError) as cm:
                backend.submit([(0, 0x100, 0x400080100, 0x400088880)], sync=True, timeout_ms=1000)
            self.assertEqual(cm.exception.job_result.job_id, 0)
        finally:
            backend.close()

    def test_p3_4_status0_with_bad_done_mask_or_task_invariants_rejected(self) -> None:
        bad_cases = [
            ("done_mask_zero", dict(done_mask=0)),
            ("task_state_running", dict(tasks=[(0, 2, 0, 0, 0, 0, 0, 0)])),
            ("was_reset_true", dict(tasks=[(0, 3, 0, 0, 0, 0, 0, 1)])),
            ("core_id_mismatch", dict(tasks=[(1, 3, 0, 0, 0, 0, 0, 0)])),
            ("done_before_submit", dict(submit_rdtime=5000, done_rdtime=4000)),
        ]
        for name, overrides in bad_cases:
            with self.subTest(case=name):
                def _handler(req: bytes, _tmo: int, ov=overrides) -> tuple[int, bytes]:
                    pay = _build_job_payload(status=0, job_id=3, task_count=1, **ov)
                    return 0, _build_rpc_reply_frame(req, pay)

                backend = RD.CRawLibraryBackend.from_mock_transport(_handler)
                try:
                    jr = backend.submit([(0, 0x100, 0x400080100, 0x400088880)], sync=True, timeout_ms=1000)
                    with self.assertRaises(RD.RawJobValidationError):
                        RD.validate_job_result(jr, expected_cores=[0], expected_status=0)
                finally:
                    backend.close()

    def test_p3_5_short_reply_raises_eproto(self) -> None:
        b1 = RD.CRawLibraryBackend.from_mock_transport(lambda req, _tmo: (0, req[:0x60]))
        try:
            with self.assertRaises(RD.RawRpcError) as cm1:
                b1.submit([(0, 0x100, 0x400080100, 0x400088880)])
            self.assertEqual(cm1.exception.rc, -71)
            self.assertTrue(b1.is_tainted())
        finally:
            b1.close()

        b2 = RD.CRawLibraryBackend.from_mock_transport(
            lambda req, _tmo: (0, _build_rpc_reply_frame(req, b"\x00" * 80))
        )
        try:
            with self.assertRaises(RD.RawRpcError) as cm2:
                b2.submit([(0, 0x100, 0x400080100, 0x400088880)])
            self.assertEqual(cm2.exception.rc, -71)
        finally:
            b2.close()

    def test_p3_6_stale_rpc_seq_rejected_and_taints_session(self) -> None:
        def _handler(req: bytes, _tmo: int) -> tuple[int, bytes]:
            req_seq = struct.unpack_from("<I", req, 0x24)[0]
            pay = _build_job_payload(status=0, job_id=5, task_count=1, done_mask=1)
            return 0, _build_rpc_reply_frame(req, pay, override_seq=(req_seq - 1) & 0xFFFFFFFF)

        backend = RD.CRawLibraryBackend.from_mock_transport(_handler)
        try:
            with self.assertRaises(RD.RawRpcError) as cm:
                backend.submit([(0, 0x100, 0x400080100, 0x400088880)])
            self.assertEqual(cm.exception.rc, -71)
            self.assertTrue(backend.is_tainted())

            with self.assertRaises(RD.RawRpcError) as cm_next:
                backend.poll(5)
            self.assertEqual(cm_next.exception.rc, RD.ERR_SESSION_TAINTED)
        finally:
            backend.close()

    def test_p3_bridge_timeout_minus62_distinct_from_host_and_device_timeout(self) -> None:
        def _handler(req: bytes, _tmo: int) -> tuple[int, bytes]:
            op = struct.unpack_from("<I", req, 0x34)[0]
            err_pay = struct.pack(
                "<iIII", RD.ERR_BRIDGE_TIMEOUT, RD.BRIDGE_ERR_MAGIC0, RD.BRIDGE_ERR_MAGIC1, op
            ) + (b"\x00" * 112)
            return 0, _build_rpc_reply_frame(req, err_pay)

        backend = RD.CRawLibraryBackend.from_mock_transport(_handler)
        try:
            with self.assertRaises(RD.RawRpcError) as cm:
                backend.submit([(0, 0x100, 0x400080100, 0x400088880)], sync=True, timeout_ms=1000)
            self.assertEqual(cm.exception.rc, RD.ERR_BRIDGE_TIMEOUT)
            self.assertTrue(backend.is_tainted())
        finally:
            backend.close()

    def test_p3_7_normal_single_core_complete_reply_passes_and_aligns_deadlines(self) -> None:
        seen_tmos: list[int] = []

        def _handler(req: bytes, tmo: int) -> tuple[int, bytes]:
            seen_tmos.append(tmo)
            pay = _build_job_payload(
                status=0,
                job_id=42,
                task_count=1,
                done_mask=1,
                submit_rdtime=100_000_000,
                done_rdtime=100_002_400,
                tasks=[(0, 3, 0x0, 0x00080240, 0x0, 0x0, 0x1, 0)],
            )
            return 0, _build_rpc_reply_frame(req, pay)

        backend = RD.CRawLibraryBackend.from_mock_transport(_handler)
        try:
            jr = backend.submit([(0, 0x100, 0x400080100, 0x400088880)], sync=True, timeout_ms=1000)
            RD.validate_job_result(jr, expected_cores=[0], expected_status=0)
            self.assertEqual(jr.raw_rc, 0)
            self.assertEqual(jr.status, 0)
            self.assertEqual(jr.job_id, 42)
            self.assertEqual(jr.card_elapsed_us, 100.0)
            self.assertEqual(seen_tmos, [4500])
            self.assertFalse(backend.is_tainted())
        finally:
            backend.close()

    def test_cbuf_window1_local_address_and_failure_diagnostic_json(self) -> None:
        import json
        import tempfile

        with RD.RawNpuDevice(backend=RD.SimulatedRawBackend()) as dev:
            b_dram1 = dev.alloc_dram(4096, bank_id=1, align=256)
            b_cbuf = dev.alloc_cbuf(4096, align=256)
            self.assertLess(b_dram1.local_addr, 0x40000000)
            self.assertGreaterEqual(b_cbuf.local_addr, 0x40000000)
            self.assertLess(b_cbuf.local_addr, 0x40020000)
            l1 = RD.build_hw_fp16_copy_l1(
                b_cbuf.local_addr, b_dram1.local_addr, 256, prepend_init_prefix=False
            )
            self.assertIn(struct.pack("<I", b_cbuf.local_addr), l1)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td)
            orig_g2 = RVG.run_gate2
            try:
                def _boom(**_kw):
                    raise RD.RawRpcError(
                        "rk1828_raw_submit",
                        -62,
                        "simulated bridge timeout",
                        host_elapsed_ms=2501.2,
                        tainted=True,
                    )

                RVG.run_gate2 = _boom
                with self.assertRaises(RD.RawRpcError):
                    RVG.run_all_gates(
                        dev_path=RD.DEFAULT_DEV,
                        fw_path=FWP.DEFAULT_STOCK_FW_PATH,
                        live=False,
                        out_dir=out_p,
                    )
                diag_file = out_p / "failure_diagnostic.json"
                self.assertTrue(diag_file.is_file())
                doc = json.loads(diag_file.read_text(encoding="utf-8"))
                self.assertFalse(doc["ok"])
                self.assertEqual(doc["completed_gates"], ["gate1"])
                self.assertEqual(doc["exception_diagnostic"]["raw_rc"], -62)
            finally:
                RVG.run_gate2 = orig_g2



class _FakeReply:
    def __init__(self, seq: int) -> None:
        self.seq = seq
        self.ack = False


class _FakeSubsocMq:
    """Offline model of the stock RT-Thread rt_mq contract used by sub-soc bridge.

    Success returns the previous interrupt level (a non-negative value, possibly
    non-zero) and timeout returns -116, matching the firmware disassembly.
    """

    TICK_RDTIME = 480000

    def __init__(self, init_rc: int = 0) -> None:
        self.init_rc = init_rc
        self.ready = False
        self.queue: list[_FakeReply] = []
        self.calls: list[int] = []
        self.released: list[_FakeReply] = []
        self.now = 0
        self.on_block = None
        self.on_poll = None

    def init(self) -> int:
        if self.init_rc != 0:
            return self.init_rc
        self.ready = True
        return 0

    def send_ptr(self, reply: _FakeReply) -> int:
        if not self.ready:
            return -22
        self.queue.append(reply)
        return 0x1880  # non-zero non-negative success value

    def drain_recv(self):
        if self.queue:
            return 0x1880, self.queue.pop(0)
        return -116, None

    def recv(self, timeout_ticks: int):
        self.calls.append(timeout_ticks)
        if self.queue:
            return 0x1880, self.queue.pop(0)
        if timeout_ticks > 0:
            if self.on_block is not None:
                self.on_block(timeout_ticks)
                if self.queue:
                    return 0x1880, self.queue.pop(0)
            self.now += timeout_ticks * self.TICK_RDTIME
            return -116, None
        if self.on_poll is not None:
            self.on_poll()
        if self.queue:
            return 0x1880, self.queue.pop(0)
        self.now += 1000  # bounded sub-tick poll step
        return -116, None


def _subsoc_wait_model(mq: _FakeSubsocMq, bseq: int, timeout_ms: int):
    deadline = mq.now + timeout_ms * 24000
    n2_rep = None
    wait_err = 0
    while True:
        now = mq.now
        if now >= deadline:
            break
        ticks = (deadline - now) // _FakeSubsocMq.TICK_RDTIME
        if ticks > 0x7FFFFFFF:
            ticks = 0x7FFFFFFF
        rc, cand = mq.recv(ticks)
        if rc >= 0:
            if cand is None:
                continue
            if cand.seq == bseq:
                n2_rep = cand
                break
            cand.ack = True
            mq.released.append(cand)
            continue
        if rc != -116:
            wait_err = -5
            break
    if wait_err != 0:
        return None, wait_err, mq.now
    if n2_rep is None:
        return None, -62, mq.now
    return n2_rep, 0, mq.now


def _subsoc_request_model(mq: _FakeSubsocMq, bseq: int, timeout_ms: int, *, reply_on_send=None):
    if not mq.ready:
        rc = mq.init()
        if rc != 0:
            return None, -12, mq.now
    while True:
        rc, stale = mq.drain_recv()
        if rc >= 0:
            if stale is not None:
                stale.ack = True
                mq.released.append(stale)
            continue
        if rc != -116:
            return None, -5, mq.now
        break
    if reply_on_send is not None:
        reply_on_send(mq)
    return _subsoc_wait_model(mq, bseq, timeout_ms)


class _FakeEvent:
    OPTION_OR_CLEAR = 6

    def __init__(self) -> None:
        self.bits = 0
        self.calls: list[tuple[int, int, int]] = []
        self.on_block = None
        self.spurious_wakes = 0
        self.error_once = 0

    def send(self, bits: int) -> None:
        self.bits |= bits & 0xFFFFFFFF

    def recv(self, env, set_mask: int, option: int, timeout_ticks: int):
        self.calls.append((set_mask, option, timeout_ticks))
        if self.error_once != 0:
            rc = self.error_once
            self.error_once = 0
            return rc, 0
        match = self.bits & set_mask
        if match:
            self.bits &= ~match  # CLEAR only matched bits
            return 0, match
        if self.spurious_wakes > 0:
            self.spurious_wakes -= 1
            return 0, 0  # fake wake with no event bit
        if timeout_ticks > 0:
            if self.on_block is not None:
                self.on_block(timeout_ticks)
                match = self.bits & set_mask
                if match:
                    self.bits &= ~match
                    return 0, match
            env.now += timeout_ticks * 480000
            return -116, 0
        return -116, 0


class _FakeNode2WaitEnv:
    """Offline model of the node2 event-driven do_wait_job state machine."""

    def __init__(self) -> None:
        self.now = 0
        self.tasks = [{"core_id": 0, "state": 0}]
        self.event = _FakeEvent()
        self.logs: list[tuple] = []
        self.done_tasks_wait_rc = 0
        self.timeout_tasks_wait_rc = 2
        self.on_tail = None
        self.mdelay_calls = 0

    def tasks_wait(self, timeout_ms: int) -> int:
        self.logs.append(("tasks_wait", timeout_ms))
        if all(t["state"] == 3 for t in self.tasks):
            return self.done_tasks_wait_rc
        for t in self.tasks:
            if t["state"] != 3:
                t["state"] = 4
        return self.timeout_tasks_wait_rc

    def wait(self, timeout_ms: int):
        deadline = self.now + timeout_ms * 24000
        wait_err = 0
        while True:
            all_done = True
            pending_mask = 0
            for i, task in enumerate(self.tasks):
                if task["state"] != 3:
                    all_done = False
                    pending_mask |= 1 << int(task["core_id"])
            if all_done:
                tw = self.tasks_wait(50)
                return (0 if tw == 0 else -5), pending_mask, self.now
            now = self.now
            if now >= deadline:
                break
            remaining = deadline - now
            if self.event is None:
                if remaining >= 480000:
                    self.mdelay_calls += 1
                    self.now += 480000
                    continue
            else:
                ticks = remaining // 480000
                if ticks > 0x7FFFFFFF:
                    ticks = 0x7FFFFFFF
                if ticks > 0:
                    rc, _recved = self.event.recv(self, pending_mask, 6, ticks)
                    if rc != 0 and rc != -116:
                        wait_err = -5
                        break
                    continue
            while self.now < deadline:
                if self.on_tail is not None:
                    self.on_tail()
                if all(t["state"] == 3 for t in self.tasks):
                    break
                self.now += 1000
        if all(t["state"] == 3 for t in self.tasks):
            tw = self.tasks_wait(50)
            return (0 if tw == 0 else -5), 0, self.now
        snaps = []
        for i, task in enumerate(self.tasks):
            if task["state"] != 3:
                self.logs.append(("read_fault", task["core_id"], i))
                snaps.append((i, task["core_id"]))
        tw = self.tasks_wait(1)
        if wait_err != 0:
            status = wait_err
        else:
            status = -110 if tw in (0, 2) else -5
        return status, snaps, self.now


class TestRawWaitOptimization(unittest.TestCase):
    def test_subsoc_trampoline_calls_native_mq_and_preserves_boundaries(self) -> None:
        rep, req = FWP.build_subsoc_trampolines()
        self.assertEqual(len(rep), 0x38)
        self.assertEqual(len(req), 0x40)
        self.assertEqual(FWP.SUBSOC_REPLY_TRAMP_VA + len(rep), FWP.SUBSOC_REQ_TRAMP_VA)
        self.assertEqual(FWP.SUBSOC_REQ_TRAMP_VA + len(req), FWP.SUBSOC_C_ENTRY_VA)
        self.assertEqual(FWP.SUBSOC_MQ_VA + 112, FWP.SUBSOC_MQ_POOL_VA)
        self.assertEqual(FWP.SUBSOC_MQ_POOL_VA + 4 * 24, FWP.SUBSOC_SLOT_VA)
        va = FWP.SUBSOC_REPLY_TRAMP_VA
        self.assertEqual(struct.unpack_from("<I", rep, 0x20)[0], FWP.enc_j(va + 0x20, 0x540157480, rd=1))
        self.assertEqual(struct.unpack_from("<I", rep, 0x24)[0], FWP.enc_j(va + 0x24, 0x54016E2BC))
        self.assertEqual(struct.unpack_from("<I", rep, 0x28)[0], FWP.enc_j(va + 0x28, 0x54016E2FC))
        self.assertEqual(rep[0x30:0x38], struct.pack("<Q", FWP.RAWSERV_TAG))
        subsoc_blob, node2_blob = FWP.get_compiled_blobs()
        self.assertLessEqual(len(subsoc_blob), FWP.SUBSOC_MQ_VA - FWP.SUBSOC_C_ENTRY_VA)
        self.assertLessEqual(len(node2_blob), FWP.NODE2_STATE_PTR_VA - FWP.NODE2_C_ENTRY_VA)
        self.assertIn("0x540154030ULL", FWP.SUBSOC_C_SRC)  # rt_mq_init
        self.assertIn("0x540157a80ULL", FWP.SUBSOC_C_SRC)  # rt_mq_recv
        self.assertIn("0x48009d650ULL", FWP.NODE2_C_SRC)  # rt_event_recv
        self.assertIn("0x48008c920ULL", FWP.NODE2_C_SRC)  # native tasks_wait
        self.assertIn("0x00020001U", FWP.NODE2_C_SRC)     # ping patch version

    def test_subsoc_reply_before_wait_and_reply_after_wait(self) -> None:
        mq = _FakeSubsocMq()
        self.assertEqual(mq.init(), 0)
        pre = _FakeReply(1)
        mq.send_ptr(pre)
        rep, rc, elapsed = _subsoc_wait_model(mq, 1, 100)
        self.assertEqual(rc, 0)
        self.assertIs(rep, pre)
        self.assertEqual(elapsed, 0)

        mq2 = _FakeSubsocMq()
        self.assertEqual(mq2.init(), 0)
        post = _FakeReply(2)
        mq2.on_block = lambda _ticks: (mq2.send_ptr(post), post)[1]
        rep2, rc2, elapsed2 = _subsoc_wait_model(mq2, 2, 100)
        self.assertEqual(rc2, 0)
        self.assertIs(rep2, post)
        self.assertEqual(elapsed2, 0)
        self.assertEqual(mq2.calls, [5])  # 100 ms budget -> floor 5 ticks, immediate wake

    def test_subsoc_timeout_and_subtick_budget_do_not_add_full_tick(self) -> None:
        mq = _FakeSubsocMq()
        self.assertEqual(mq.init(), 0)
        rep, rc, elapsed = _subsoc_wait_model(mq, 7, 25)  # 600000 rdtime = 1.25 ticks
        self.assertIsNone(rep)
        self.assertEqual(rc, -62)
        self.assertEqual(mq.calls[0], 1)
        self.assertTrue(all(c <= 1 for c in mq.calls))
        self.assertGreaterEqual(elapsed, 600000)
        self.assertLessEqual(elapsed, 602000)

        mq2 = _FakeSubsocMq()
        self.assertEqual(mq2.init(), 0)
        rep2, rc2, elapsed2 = _subsoc_wait_model(mq2, 8, 5)  # 120000 rdtime < one tick
        self.assertIsNone(rep2)
        self.assertEqual(rc2, -62)
        self.assertTrue(mq2.calls and all(c == 0 for c in mq2.calls))
        self.assertGreaterEqual(elapsed2, 120000)
        self.assertLessEqual(elapsed2, 122000)

    def test_subsoc_stale_and_late_replies_do_not_pollute_next_request(self) -> None:
        mq = _FakeSubsocMq()
        self.assertEqual(mq.init(), 0)
        # Simulate a timed-out request whose late reply arrives afterwards.
        rep, rc, _ = _subsoc_request_model(mq, 1, 5)
        self.assertIsNone(rep)
        self.assertEqual(rc, -62)
        late = _FakeReply(1)
        old_mismatch = _FakeReply(3)
        mq.send_ptr(late)
        mq.send_ptr(old_mismatch)
        own = _FakeReply(2)
        rep2, rc2, _ = _subsoc_request_model(
            mq, 2, 100, reply_on_send=lambda q: q.send_ptr(own)
        )
        self.assertEqual(rc2, 0)
        self.assertIs(rep2, own)
        self.assertTrue(late.ack and old_mismatch.ack)
        self.assertIn(late, mq.released)
        self.assertIn(old_mismatch, mq.released)

        # A mismatched reply delivered during the wait is released and does not
        # satisfy the request; the matching reply is still awaited.
        mq_mid = _FakeSubsocMq()
        self.assertEqual(mq_mid.init(), 0)
        mid_mismatch = _FakeReply(9)
        mid_own = _FakeReply(10)
        delivered = [mid_mismatch, mid_own]
        mq_mid.on_block = lambda _ticks: mq_mid.send_ptr(delivered.pop(0))
        rep_mid, rc_mid, _ = _subsoc_wait_model(mq_mid, 10, 100)
        self.assertEqual(rc_mid, 0)
        self.assertIs(rep_mid, mid_own)
        self.assertTrue(mid_mismatch.ack)
        self.assertIn(mid_mismatch, mq_mid.released)
        self.assertFalse(mid_own.ack)

        # Repeated sequential requests with reply arriving after wait starts.
        mq3 = _FakeSubsocMq()
        self.assertEqual(mq3.init(), 0)
        for seq in range(1, 31):
            target = _FakeReply(seq)
            mq3.on_block = lambda _ticks, seq=seq, target=target: (mq3.send_ptr(target), target)[1]
            mq3.now = 0
            rep_n, rc_n, _ = _subsoc_request_model(mq3, seq, 100)
            self.assertEqual(rc_n, 0)
            self.assertIs(rep_n, target)
            self.assertEqual(len(mq3.queue), 0)

    def test_subsoc_mq_init_failure_is_fail_closed_and_retriable(self) -> None:
        mq = _FakeSubsocMq(init_rc=-22)
        rep, rc, _ = _subsoc_request_model(mq, 1, 100)
        self.assertIsNone(rep)
        self.assertEqual(rc, -12)
        self.assertFalse(mq.ready)
        mq.init_rc = 0
        target = _FakeReply(1)
        mq.on_block = lambda _ticks: (mq.send_ptr(target), target)[1]
        rep2, rc2, _ = _subsoc_request_model(mq, 1, 100)
        self.assertEqual(rc2, 0)
        self.assertIs(rep2, target)
        self.assertTrue(mq.ready)

    def test_node2_normal_event_wake_and_partial_multicore_completion(self) -> None:
        env = _FakeNode2WaitEnv()
        env.tasks = [
            {"core_id": 0, "state": 3},
            {"core_id": 1, "state": 0},
            {"core_id": 2, "state": 0},
            {"core_id": 3, "state": 0},
        ]
        # Other task's residual completion bit must not be consumed or wake us.
        env.event.bits = 0x1
        wakes = [0]

        def _on_block(_ticks):
            wakes[0] += 1
            if wakes[0] == 1:
                env.tasks[1]["state"] = 3
                env.event.send(0x2)  # partial completion only
            else:
                env.tasks[2]["state"] = 3
                env.tasks[3]["state"] = 3
                env.event.send(0xC)

        env.event.on_block = _on_block
        status, _mask, elapsed = env.wait(200)
        self.assertEqual(status, 0)
        self.assertEqual(elapsed, 0)
        self.assertEqual(wakes[0], 2)
        self.assertEqual(env.event.bits & 0x1, 0x1)  # untouched foreign residual bit
        self.assertEqual(env.logs, [("tasks_wait", 50)])
        self.assertTrue(all(m[1] == 6 for m in env.event.calls))
        # First wait mask 0b1110, second mask 0b1100 (completed task 1 excluded).
        self.assertEqual(env.event.calls[0][0], 0xE)
        self.assertEqual(env.event.calls[1][0], 0xC)

    def test_node2_fake_wake_residual_and_event_error_are_negative_controls(self) -> None:
        env = _FakeNode2WaitEnv()
        env.event.spurious_wakes = 2
        env.event.bits = 0x1  # stale bit for our pending mask (state not done)
        env.event.on_block = lambda _ticks: (env.tasks[0].__setitem__("state", 3), env.event.send(0x1))
        status, _mask, _elapsed = env.wait(100)
        self.assertEqual(status, 0)
        # stale bit + 2 fake wakes + final real wake
        self.assertGreaterEqual(len(env.event.calls), 4)
        self.assertLessEqual(len(env.event.calls), 5)

        env_err = _FakeNode2WaitEnv()
        env_err.event.error_once = -255
        status_e, snaps, _ = env_err.wait(100)
        self.assertEqual(status_e, -5)
        self.assertEqual(snaps, [(0, 0)])
        self.assertEqual([x[0] for x in env_err.logs], ["read_fault", "tasks_wait"])
        self.assertEqual(env_err.logs[-1], ("tasks_wait", 1))

    def test_node2_real_timeout_fault_snapshot_before_tasks_wait_and_subtick_budget(self) -> None:
        env = _FakeNode2WaitEnv()
        env.tasks = [{"core_id": 0, "state": 0}, {"core_id": 2, "state": 0}]
        status, snaps, elapsed = env.wait(25)  # 600000 rdtime = 1.25 ticks
        self.assertEqual(status, -110)
        self.assertEqual(snaps, [(0, 0), (1, 2)])
        ordering = [x[0] for x in env.logs]
        self.assertEqual(ordering, ["read_fault", "read_fault", "tasks_wait"])
        self.assertEqual(env.logs[-1], ("tasks_wait", 1))
        # Exactly one 1-tick wait, then bounded sub-tick spin; no 2-tick wait.
        self.assertEqual([c[2] for c in env.event.calls], [1])
        self.assertGreaterEqual(elapsed, 600000)
        self.assertLessEqual(elapsed, 602000)

        env2 = _FakeNode2WaitEnv()
        status2, snaps2, elapsed2 = env2.wait(5)  # 120000 rdtime < one tick
        self.assertEqual(status2, -110)
        self.assertEqual(len(snaps2), 1)
        self.assertEqual(env2.event.calls, [])  # no blocking event wait for sub-tick budget
        self.assertEqual(env2.logs[-1], ("tasks_wait", 1))
        self.assertGreaterEqual(elapsed2, 120000)
        self.assertLessEqual(elapsed2, 122000)

    def test_node2_tasks_wait_return_checks_and_missing_event_fallback(self) -> None:
        env = _FakeNode2WaitEnv()
        env.tasks[0]["state"] = 3
        env.done_tasks_wait_rc = 0
        status, _mask, _ = env.wait(20)
        self.assertEqual(status, 0)
        env.done_tasks_wait_rc = 1
        status_fail, _mask, _ = env.wait(20)
        self.assertEqual(status_fail, -5)

        env_timeout = _FakeNode2WaitEnv()
        env_timeout.timeout_tasks_wait_rc = 3
        status_t, snaps_t, _ = env_timeout.wait(5)
        self.assertEqual(status_t, -5)
        self.assertEqual(len(snaps_t), 1)
        self.assertEqual(env_timeout.logs[-1], ("tasks_wait", 1))

        env_missing = _FakeNode2WaitEnv()
        env_missing.event = None
        status_m, snaps_m, elapsed_m = env_missing.wait(5)
        self.assertEqual(status_m, -110)
        self.assertEqual(len(snaps_m), 1)
        self.assertEqual(env_missing.mdelay_calls, 0)  # sub-tick budget uses bounded spin
        self.assertLessEqual(elapsed_m, 122000)
        env_missing2 = _FakeNode2WaitEnv()
        env_missing2.event = None
        status_m2, _snaps_m2, elapsed_m2 = env_missing2.wait(50)
        self.assertEqual(status_m2, -110)
        self.assertGreater(env_missing2.mdelay_calls, 0)
        self.assertGreaterEqual(elapsed_m2, 50 * 24000 - 1000)

    def test_node2_event_mask_uses_physical_core_id_not_task_index(self) -> None:
        # Single task at task index 0 submitted to Core 1/2/3: ISR sends 1 << core_id,
        # so the wait mask must be 0x2/0x4/0x8 rather than 0x1.
        for cid, bit in ((1, 0x2), (2, 0x4), (3, 0x8)):
            with self.subTest(core_id=cid):
                env = _FakeNode2WaitEnv()
                env.tasks = [{"core_id": cid, "state": 0}]
                env.event.on_block = lambda _ticks, cid=cid, bit=bit: (
                    env.tasks[0].__setitem__("state", 3),
                    env.event.send(bit),
                )
                status, _snaps, elapsed = env.wait(25)
                self.assertEqual(status, 0)
                self.assertLess(elapsed, 600000)
                self.assertEqual(env.event.calls[0][0], bit)
                self.assertEqual(env.logs, [("tasks_wait", 50)])

        # Non-contiguous [1, 3] multi-core job: task indices 0,1 -> bits 0x2|0x8 = 0xA.
        env = _FakeNode2WaitEnv()
        env.tasks = [{"core_id": 1, "state": 0}, {"core_id": 3, "state": 0}]
        env.event.on_block = lambda _ticks: (
            env.tasks[0].__setitem__("state", 3),
            env.event.send(0x2),
        )
        status, _snaps, _elapsed = env.wait(100)
        self.assertEqual(status, -110)
        self.assertEqual(env.event.calls[0][0], 0xA)

    def test_node2_consecutive_waits_and_ping_patch_version(self) -> None:
        env = _FakeNode2WaitEnv()
        for it in range(1, 51):
            env.tasks = [{"core_id": 0, "state": 0}]
            env.event.bits = 0
            env.event.calls = []
            env.event.on_block = lambda _ticks: (
                env.tasks[0].__setitem__("state", 3),
                env.event.send(0x1),
            )
            status, _mask, _ = env.wait(100)
            self.assertEqual(status, 0, f"iteration {it}")
            self.assertEqual(env.event.bits, 0)
        with RD.RawNpuDevice(backend=RD.SimulatedRawBackend()) as dev:
            ping = dev.ping()
            self.assertEqual(ping["patch_version_hex"], f"0x{RD.RK1828_RAW_PATCH_VERSION:08x}")
            self.assertEqual(ping["patch_version"], 0x00020001)


if __name__ == "__main__":
    unittest.main()
