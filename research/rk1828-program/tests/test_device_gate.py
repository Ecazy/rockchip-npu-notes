#!/usr/bin/env python3
"""WO-3c Stage B offline pre-hardware gate tests (B1, B2, B3).

  B1: Automatic C-compiler verification of all ioctl codes, struct sizes, field offsets,
      and enums against `/usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h` across `rk1828_host_client.py`
      and active hardware scripts (plus positive detection of `t4-1` `p2_runner_v9.py` bug).
  B2: Protocol invariants (`session_id` positive 31-bit uniqueness, card-global monotonic
      `msg_id`, `vid` in 1..7, hardware destroy barrier ordering for `vid=1` `other_vid=0`
      and `vid=2` `other_vid=1`, unconfirmed-destroy DMA hold safety, and `cmd=2` rejection).
  B3: Full end-to-end dry-run of `Rk1828HostClient` + `RkepTransport` over
      `SimulatedRkepBackend` against `cold-2` and `t4-2` reference recordings.
"""
from __future__ import annotations

import ast
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROG_ROOT.parents[1]
KERNEL_HDR = Path("/usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h")
sys.path.insert(0, str(PROG_ROOT / "tools"))

import rk1828_host_client as HC  # noqa: E402


def probe_kernel_header(hdr_path: Path = KERNEL_HDR) -> dict:
    """Compile and run a C probe extracting exact UAPI constants, sizeofs, and offsetofs."""
    c_src = f"""
#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/ioctl.h>
#ifndef BIT
#define BIT(nr) (1UL << (nr))
#endif
#include "{hdr_path}"

int main(void) {{
    printf("{{\\n");
    printf("  \\"ioctls\\": {{\\n");
    printf("    \\"PCIE_EP_GET_FUNC_DRV_VERSION\\": %lu,\\n", (unsigned long)PCIE_EP_GET_FUNC_DRV_VERSION);
    printf("    \\"PCIE_DMA_CACHE_INVALIDE\\": %lu,\\n", (unsigned long)PCIE_DMA_CACHE_INVALIDE);
    printf("    \\"PCIE_DMA_CACHE_FLUSH\\": %lu,\\n", (unsigned long)PCIE_DMA_CACHE_FLUSH);
    printf("    \\"PCIE_DMA_IRQ_MASK_ALL\\": %lu,\\n", (unsigned long)PCIE_DMA_IRQ_MASK_ALL);
    printf("    \\"PCIE_EP_RAISE_MSI\\": %lu,\\n", (unsigned long)PCIE_EP_RAISE_MSI);
    printf("    \\"PCIE_EP_SET_MMAP_RESOURCE\\": %lu,\\n", (unsigned long)PCIE_EP_SET_MMAP_RESOURCE);
    printf("    \\"PCIE_EP_RAISE_ELBI\\": %lu,\\n", (unsigned long)PCIE_EP_RAISE_ELBI);
    printf("    \\"PCIE_EP_REQUEST_VIRTUAL_ID\\": %lu,\\n", (unsigned long)PCIE_EP_REQUEST_VIRTUAL_ID);
    printf("    \\"PCIE_EP_RELEASE_VIRTUAL_ID\\": %lu,\\n", (unsigned long)PCIE_EP_RELEASE_VIRTUAL_ID);
    printf("    \\"PCIE_EP_RAISE_IRQ_USER\\": %lu,\\n", (unsigned long)PCIE_EP_RAISE_IRQ_USER);
    printf("    \\"PCIE_EP_POLL_IRQ_USER\\": %lu,\\n", (unsigned long)PCIE_EP_POLL_IRQ_USER);
    printf("    \\"PCIE_EP_OBJ_INFO_SYNC\\": %lu,\\n", (unsigned long)PCIE_EP_OBJ_INFO_SYNC);
    printf("    \\"PCIE_EP_ELBI_DATA_COMPARE_AND_SWAP\\": %lu,\\n", (unsigned long)PCIE_EP_ELBI_DATA_COMPARE_AND_SWAP);
    printf("    \\"PCIE_EP_DMA_XFER_BLOCK\\": %lu,\\n", (unsigned long)PCIE_EP_DMA_XFER_BLOCK);
    printf("    \\"PCIE_EP_CONTINUOUS_BUFFER_ALLOC\\": %lu,\\n", (unsigned long)PCIE_EP_CONTINUOUS_BUFFER_ALLOC);
    printf("    \\"PCIE_EP_CONTINUOUS_BUFFER_FREE\\": %lu,\\n", (unsigned long)PCIE_EP_CONTINUOUS_BUFFER_FREE);
    printf("    \\"PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER\\": %lu\\n", (unsigned long)PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER);
    printf("  }},\\n");
    printf("  \\"sizeof\\": {{\\n");
    printf("    \\"pcie_ep_dma_cache_cfg\\": %zu,\\n", sizeof(struct pcie_ep_dma_cache_cfg));
    printf("    \\"pcie_ep_dma_block\\": %zu,\\n", sizeof(struct pcie_ep_dma_block));
    printf("    \\"pcie_ep_dma_block_req\\": %zu,\\n", sizeof(struct pcie_ep_dma_block_req));
    printf("    \\"pcie_ep_obj_info\\": %zu,\\n", sizeof(struct pcie_ep_obj_info));
    printf("    \\"pcie_ep_obj_poll_virtual_id_cfg\\": %zu,\\n", sizeof(struct pcie_ep_obj_poll_virtual_id_cfg));
    printf("    \\"pcie_ep_continuous_buffer_param\\": %zu,\\n", sizeof(struct pcie_ep_continuous_buffer_param));
    printf("    \\"pcie_ep_elbi_data_compare_and_swap_param\\": %zu\\n", sizeof(struct pcie_ep_elbi_data_compare_and_swap_param));
    printf("  }},\\n");
    printf("  \\"offsetof\\": {{\\n");
    printf("    \\"obj_info.magic\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, magic));
    printf("    \\"obj_info.version\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, version));
    printf("    \\"obj_info.devmode\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, devmode));
    printf("    \\"obj_info.msi_data\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, msi_data));
    printf("    \\"obj_info.err_event\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, err_event));
    printf("    \\"obj_info.ep_bar0_phy_addr\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, ep_bar0_phy_addr));
    printf("    \\"obj_info.irq_type_rc\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, irq_type_rc));
    printf("    \\"obj_info.irq_type_ep\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, irq_type_ep));
    printf("    \\"obj_info.irq_user_data_rc\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, irq_user_data_rc));
    printf("    \\"obj_info.irq_user_data_ep\\": %zu,\\n", offsetof(struct pcie_ep_obj_info, irq_user_data_ep));
    printf("    \\"dma_req.vir_id\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, vir_id));
    printf("    \\"dma_req.chn\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, chn));
    printf("    \\"dma_req.wr\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, wr));
    printf("    \\"dma_req.flag\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, flag));
    printf("    \\"dma_req.block.bus_paddr\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, block.bus_paddr));
    printf("    \\"dma_req.block.local_paddr\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, block.local_paddr));
    printf("    \\"dma_req.block.size\\": %zu,\\n", offsetof(struct pcie_ep_dma_block_req, block.size));
    printf("    \\"cont_buf.dma_addr\\": %zu,\\n", offsetof(struct pcie_ep_continuous_buffer_param, dma_addr));
    printf("    \\"cont_buf.size\\": %zu\\n", offsetof(struct pcie_ep_continuous_buffer_param, size));
    printf("  }},\\n");
    printf("  \\"enums\\": {{\\n");
    printf("    \\"PCIE_EP_OBJ_INFO_MAGIC\\": %lu,\\n", (unsigned long)PCIE_EP_OBJ_INFO_MAGIC);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_DBI\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_DBI);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_BAR0\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_BAR0);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_BAR2\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_BAR2);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_BAR4\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_BAR4);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_BAR1\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_BAR1);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_BAR5\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_BAR5);
    printf("    \\"PCIE_EP_MMAP_RESOURCE_CONTINUOUS_BUFFER\\": %d,\\n", PCIE_EP_MMAP_RESOURCE_CONTINUOUS_BUFFER);
    printf("    \\"RKEP_MODE_BOOTROM\\": %d,\\n", RKEP_MODE_BOOTROM);
    printf("    \\"RKEP_MODE_LOADER\\": %d,\\n", RKEP_MODE_LOADER);
    printf("    \\"RKEP_MODE_KERNEL\\": %d,\\n", RKEP_MODE_KERNEL);
    printf("    \\"RKEP_MODE_FUN0\\": %d,\\n", RKEP_MODE_FUN0);
    printf("    \\"RKEP_SMODE_FWDLRDY\\": %d,\\n", RKEP_SMODE_FWDLRDY);
    printf("    \\"RKEP_SMODE_FWDLDONE\\": %d,\\n", RKEP_SMODE_FWDLDONE);
    printf("    \\"RKEP_SMODE_APPRDY\\": %d\\n", RKEP_SMODE_APPRDY);
    printf("  }}\\n");
    printf("}}\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        c_file = Path(td) / "probe.c"
        bin_file = Path(td) / "probe"
        c_file.write_text(c_src, encoding="utf-8")
        subprocess.check_call(["gcc", "-O2", "-Wall", "-Werror", str(c_file), "-o", str(bin_file)])
        out = subprocess.check_output([str(bin_file)], text=True)
        return json.loads(out)


SCRIPT_IOCTL_ALIASES = {
    "GETVER": "PCIE_EP_GET_FUNC_DRV_VERSION",
    "PCIE_EP_GET_FUNC_DRV_VERSION": "PCIE_EP_GET_FUNC_DRV_VERSION",
    "SETRES": "PCIE_EP_SET_MMAP_RESOURCE",
    "PCIE_EP_SET_MMAP_RESOURCE": "PCIE_EP_SET_MMAP_RESOURCE",
    "REQVID": "PCIE_EP_REQUEST_VIRTUAL_ID",
    "PCIE_EP_REQUEST_VIRTUAL_ID": "PCIE_EP_REQUEST_VIRTUAL_ID",
    "RELVID": "PCIE_EP_RELEASE_VIRTUAL_ID",
    "PCIE_EP_RELEASE_VIRTUAL_ID": "PCIE_EP_RELEASE_VIRTUAL_ID",
    "RAISE": "PCIE_EP_RAISE_IRQ_USER",
    "PCIE_EP_RAISE_IRQ_USER": "PCIE_EP_RAISE_IRQ_USER",
    "POLL": "PCIE_EP_POLL_IRQ_USER",
    "PCIE_EP_POLL_IRQ_USER": "PCIE_EP_POLL_IRQ_USER",
    "OBJSYNC": "PCIE_EP_OBJ_INFO_SYNC",
    "PCIE_EP_OBJ_INFO_SYNC": "PCIE_EP_OBJ_INFO_SYNC",
    "DMAXFER": "PCIE_EP_DMA_XFER_BLOCK",
    "PCIE_EP_DMA_XFER_BLOCK": "PCIE_EP_DMA_XFER_BLOCK",
    "ALLOC": "PCIE_EP_CONTINUOUS_BUFFER_ALLOC",
    "PCIE_EP_CONTINUOUS_BUFFER_ALLOC": "PCIE_EP_CONTINUOUS_BUFFER_ALLOC",
    "FREE": "PCIE_EP_CONTINUOUS_BUFFER_FREE",
    "PCIE_EP_CONTINUOUS_BUFFER_FREE": "PCIE_EP_CONTINUOUS_BUFFER_FREE",
    "SETCONT": "PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER",
    "SET_MMAP_RESOURCE_CONTINUOUS_BUFFER": "PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER",
    "PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER": "PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER",
}


def audit_script_ioctl_constants(script_path: Path, kernel_ioctls: dict[str, int]) -> list[str]:
    """Evaluate top-level ioctl constant assignments in a Python script against rk-pcie-ep.h."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    import ctypes
    import rk1828_fw_loader as FWL

    env = {
        "ioc": HC._ioc,
        "_ioc": HC._ioc,
        "_IOC": FWL._IOC,
        "_IOR": FWL._IOR,
        "_IOW": FWL._IOW,
        "_IOWR": FWL._IOWR,
        "ctypes": ctypes,
        "PcieEpDmaCacheCfg": FWL.PcieEpDmaCacheCfg,
        "PcieEpDmaBlockReq": FWL.PcieEpDmaBlockReq,
        "PcieEpContinuousBufferParam": FWL.PcieEpContinuousBufferParam,
        "ord": ord,
    }
    mismatches: list[str] = []
    checked = 0
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in SCRIPT_IOCTL_ALIASES:
                val = eval(compile(ast.Expression(node.value), str(script_path), "eval"), {"__builtins__": {}}, env)
                exp = kernel_ioctls[SCRIPT_IOCTL_ALIASES[name]]
                checked += 1
                if val != exp:
                    mismatches.append(
                        f"{script_path.name}:{name} = 0x{val:08x} != {SCRIPT_IOCTL_ALIASES[name]} (0x{exp:08x})"
                    )
    if checked == 0:
        mismatches.append(f"{script_path.name}: no ioctl constants found")
    return mismatches


class TestB1KernelHeaderConstants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kh = probe_kernel_header()

    def test_host_client_ioctls_and_structs_match_kernel_header(self) -> None:
        ki = self.kh["ioctls"]
        ks = self.kh["sizeof"]
        ko = self.kh["offsetof"]
        ke = self.kh["enums"]

        self.assertEqual(HC.PCIE_EP_SET_MMAP_RESOURCE, ki["PCIE_EP_SET_MMAP_RESOURCE"])
        self.assertEqual(HC.PCIE_EP_REQUEST_VIRTUAL_ID, ki["PCIE_EP_REQUEST_VIRTUAL_ID"])
        self.assertEqual(HC.PCIE_EP_RELEASE_VIRTUAL_ID, ki["PCIE_EP_RELEASE_VIRTUAL_ID"])
        self.assertEqual(HC.PCIE_EP_RAISE_IRQ_USER, ki["PCIE_EP_RAISE_IRQ_USER"])
        self.assertEqual(HC.PCIE_EP_OBJ_INFO_SYNC, ki["PCIE_EP_OBJ_INFO_SYNC"])
        self.assertEqual(HC.PCIE_EP_DMA_XFER_BLOCK, ki["PCIE_EP_DMA_XFER_BLOCK"])
        self.assertEqual(HC.PCIE_EP_CONTINUOUS_BUFFER_ALLOC, ki["PCIE_EP_CONTINUOUS_BUFFER_ALLOC"])
        self.assertEqual(HC.PCIE_EP_CONTINUOUS_BUFFER_FREE, ki["PCIE_EP_CONTINUOUS_BUFFER_FREE"])
        self.assertEqual(
            HC.SET_MMAP_RESOURCE_CONTINUOUS_BUFFER,
            ki["PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER"],
        )

        self.assertEqual(struct.calcsize("<QI4x"), ks["pcie_ep_continuous_buffer_param"])
        self.assertEqual(ko["cont_buf.dma_addr"], 0)
        self.assertEqual(ko["cont_buf.size"], 8)

        self.assertEqual(struct.calcsize("<HBBIQQI4x"), ks["pcie_ep_dma_block_req"])
        self.assertEqual(ko["dma_req.vir_id"], 0)
        self.assertEqual(ko["dma_req.chn"], 2)
        self.assertEqual(ko["dma_req.wr"], 3)
        self.assertEqual(ko["dma_req.flag"], 4)
        self.assertEqual(ko["dma_req.block.bus_paddr"], 8)
        self.assertEqual(ko["dma_req.block.local_paddr"], 16)
        self.assertEqual(ko["dma_req.block.size"], 24)

        self.assertEqual(ks["pcie_ep_obj_info"], 0x400)
        self.assertEqual(ko["obj_info.magic"], 0x00)
        self.assertEqual(ko["obj_info.devmode"], 0x08)
        self.assertEqual(ko["obj_info.err_event"], 0x2C)
        self.assertEqual(ko["obj_info.irq_type_ep"], 0x208)
        self.assertEqual(ko["obj_info.irq_user_data_ep"], 0x218)
        self.assertEqual(ke["PCIE_EP_OBJ_INFO_MAGIC"], 0x524B4550)
        self.assertEqual(ke["PCIE_EP_MMAP_RESOURCE_BAR0"], 1)
        self.assertEqual(ke["PCIE_EP_MMAP_RESOURCE_CONTINUOUS_BUFFER"], 9)

    def test_all_active_hardware_scripts_match_kernel_header(self) -> None:
        active_scripts = [
            PROG_ROOT / "tools/rk1828_host_client.py",
            PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/p2_runner_v9b.py",
            PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/m1_verify.py",
            PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/c2_c3_verify.py",
        ]
        for sp in active_scripts:
            if sp.exists():
                mismatches = audit_script_ioctl_constants(sp, self.kh["ioctls"])
                self.assertEqual(mismatches, [], f"ioctl mismatch in {sp}: {mismatches}")

    def test_gate_catches_historical_t4_1_p2_runner_v9_ioctl_bug(self) -> None:
        buggy_v9 = PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/p2_runner_v9.py"
        mismatches = audit_script_ioctl_constants(buggy_v9, self.kh["ioctls"])
        self.assertGreaterEqual(len(mismatches), 2)
        joined = "\n".join(mismatches)
        self.assertIn("ALLOC = 0xc0105022", joined)
        self.assertIn("SETCONT = 0x40105024", joined)


class TestB2ProtocolInvariants(unittest.TestCase):
    def test_session_id_positive_31bit_and_unique(self) -> None:
        ids = [HC.next_unique_session_id() for _ in range(128)]
        self.assertEqual(len(set(ids)), 128)
        for sid in ids:
            self.assertGreaterEqual(sid, 0)
            self.assertLessEqual(sid, 0x7FFFFFFF)
            self.assertEqual(sid & 0x80000000, 0)
        for bad in (-1, -0x80000000, 0x80000000, 0xFFFFFFFF, 0x100000000):
            with self.assertRaises(ValueError):
                HC.validate_session_id(bad)

    def test_card_msg_id_global_monotonic_across_sessions(self) -> None:
        def simple_responder(hdr: dict, body: bytes) -> bytes:
            seq = struct.unpack_from("<I", body, 0x24)[0]
            op = struct.unpack_from("<I", body, 0x34)[0]
            ctx = 0x5409A4EE0
            return bytes(HC.build_rpc_envelope(op + 1, seq, ctx, 0x100))

        sim = HC.SimulatedRkepBackend(
            assigned_vid=1,
            resident_vid1=False,
            initial_card_msg_id=460,
            reply_responder=simple_responder,
        )
        observed_ranges = []
        for idx in range(3):
            tr = HC.RkepTransport(backend=sim)
            tr.open()
            try:
                with HC.Rk1828HostClient(tr, session_id=0x10010000 + idx) as cl:
                    pass
                observed_ranges.append((cl.first_reply_msg_id, cl.last_reply_msg_id))
            finally:
                tr.close()
        self.assertEqual(observed_ranges, [(460, 461), (462, 463), (464, 465)])

        class NonMonotonicTransport:
            fd = 99
            vid = 1

            def __init__(self) -> None:
                self.replies = [500, 0]
                self.last_seq = 0
                self.last_op = 0

            def open(self) -> None:
                pass

            def close(self) -> None:
                self.fd = -1

            def send_chunks(self, chunks: list[bytes]) -> None:
                hdr = HC.parse_send_header(chunks[0][:0x100])
                if hdr["total_len"] > 0:
                    body = chunks[0][0x100:]
                    self.last_seq = struct.unpack_from("<I", body, 0x24)[0]
                    self.last_op = struct.unpack_from("<I", body, 0x34)[0]

            def recv_frame(self) -> tuple[dict, bytes]:
                mid = self.replies.pop(0)
                rep = bytes(HC.build_rpc_envelope(self.last_op + 1, self.last_seq, 0x5409A4EE0, 0x100))
                return {"session_id": 0x123456, "msg_id": mid}, rep

        cl_bad = HC.Rk1828HostClient(NonMonotonicTransport(), session_id=0x123456)
        cl_bad.open_session()
        with self.assertRaises(RuntimeError):
            cl_bad.create_mem(4096)

    def test_vid_range_1_to_7_enforced(self) -> None:
        for valid_vid in range(1, 8):
            sim = HC.SimulatedRkepBackend(assigned_vid=valid_vid, resident_vid1=(valid_vid != 1))
            tr = HC.RkepTransport(backend=sim)
            tr.open()
            self.assertEqual(tr.vid, valid_vid)
            tr.close()
            self.assertFalse(sim.fd_open)
            self.assertEqual(sim.coherent_bufs, {})

        for invalid_vid in (-1, 0, 8, 31, 255):
            sim = HC.SimulatedRkepBackend(assigned_vid=invalid_vid)
            tr = HC.RkepTransport(backend=sim, hold_on_unconfirmed_destroy=False)
            with self.assertRaises(RuntimeError):
                tr.open()
            self.assertFalse(sim.fd_open)
            self.assertEqual(sim.coherent_bufs, {})

    def test_destroy_barrier_order_vid1_sole_client_and_vid2_and_timeout_hold(self) -> None:
        sim1 = HC.SimulatedRkepBackend(assigned_vid=1, resident_vid1=False)
        tr1 = HC.RkepTransport(backend=sim1)
        tr1.open()
        tr1.close()
        self.assertEqual(
            sim1.ctrl_msgs,
            [
                {"mtype": 1, "vid": 1, "payload": b""},
                {"mtype": 3, "vid": 1, "payload": struct.pack("<III", 2, 1, 1)},
                {"mtype": 3, "vid": 1, "payload": struct.pack("<III", 2, 1, 0)},
                {"mtype": 2, "vid": 1, "payload": b""},
            ],
        )
        self.assertEqual(sim1.bar0[0x5A000], 0)
        self.assertEqual(sim1.bar0[0x5A001], 0)
        ev_names = [e[0] for e in sim1.events]
        destroy_idx = [i for i, e in enumerate(sim1.events) if e[:2] == ("fw_ctrl_msg", 2)][0]
        first_free_idx = ev_names.index("ioctl_free")
        rel_vid_idx = ev_names.index("ioctl_rel_vid")
        close_idx = ev_names.index("close")
        self.assertLess(destroy_idx, first_free_idx)
        self.assertLess(first_free_idx, rel_vid_idx)
        self.assertLess(rel_vid_idx, close_idx)

        sim2 = HC.SimulatedRkepBackend(assigned_vid=2, resident_vid1=True)
        tr2 = HC.RkepTransport(backend=sim2)
        tr2.open()
        tr2.close()
        self.assertEqual(
            sim2.ctrl_msgs[2],
            {"mtype": 3, "vid": 2, "payload": struct.pack("<III", 2, 1, 1)},
        )

        sim_hold = HC.SimulatedRkepBackend(
            assigned_vid=1, resident_vid1=False, simulate_destroy_timeout=True
        )
        tr_hold = HC.RkepTransport(backend=sim_hold, hold_on_unconfirmed_destroy=False)
        tr_hold.open()
        tr_hold.close()
        self.assertTrue(sim_hold.fd_open)
        self.assertEqual(len(sim_hold.coherent_bufs), tr_hold.n_send + tr_hold.n_recv)
        self.assertNotIn("ioctl_free", [e[0] for e in sim_hold.events])

    def test_cmd_2_deinit_srv_server_strictly_rejected(self) -> None:
        for vid in (0, 1, 2):
            with self.assertRaises(PermissionError):
                HC.validate_ctrl_msg(3, struct.pack("<III", 2, 2, vid))

        sim = HC.SimulatedRkepBackend(assigned_vid=1, resident_vid1=False)
        tr = HC.RkepTransport(backend=sim)
        tr.open()
        ctrl_before = len(sim.ctrl_msgs)
        with self.assertRaises(PermissionError):
            tr._send_ctrl_msg(3, struct.pack("<III", 2, 2, 1))
        self.assertEqual(len(sim.ctrl_msgs), ctrl_before)
        tr.close()

        for sp in [
            PROG_ROOT / "tools/rk1828_host_client.py",
            PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/m1_verify.py",
            PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/c2_c3_verify.py",
        ]:
            txt = sp.read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r'pack\(\s*["\']<III["\']\s*,\s*2\s*,\s*2\b', txt),
                f"forbidden cmd=2 pack found in {sp}",
            )


class TestB3ReferenceDryRun(unittest.TestCase):
    RETAINED_T4_GROUPS = [0, 3, 4, 5, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23]

    def setUp(self) -> None:
        self.t4_dir = PROG_ROOT / "results/2026-12-15-host-r/t4-2"
        self.cold2_dir = PROG_ROOT / "results/2026-12-15-host-r/cold-2"
        self.mn_rknn = REPO_ROOT / "research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
        self.mn_weight = REPO_ROOT / "research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
        self.mn_input_npy = PROG_ROOT / "results/2026-11-20-hw/input-fixed-20261120.npy"

    def _make_t4_responder(self):
        rpc_groups = self.RETAINED_T4_GROUPS[:-1]
        idx_box = [0]

        def responder(hdr: dict, body: bytes) -> bytes:
            g = rpc_groups[idx_box[0]]
            idx_box[0] += 1
            raw_rep = (self.t4_dir / "replies" / f"group_{g:02d}.bin").read_bytes()
            rep_body = bytearray(raw_rep[0x100:])
            req_seq = struct.unpack_from("<I", body, 0x24)[0]
            struct.pack_into("<I", rep_body, 0x24, req_seq)
            return bytes(rep_body)

        return responder

    def test_full_mobilenet_dry_run_against_t4_2_and_cold_2(self) -> None:
        sim = HC.SimulatedRkepBackend(
            assigned_vid=1,
            resident_vid1=False,
            initial_card_msg_id=0,
            send0_ep_phy=0x540D5CFC0,
            reply_responder=self._make_t4_responder(),
        )
        tr = HC.RkepTransport(backend=sim)
        tr.open()
        try:
            with HC.Rk1828HostClient(tr, session_id=0) as cl:
                cl.load_model(self.mn_rknn.read_bytes(), self.mn_weight.read_bytes(), core_mask=0x1)
                self.assertEqual(len(cl.input_attrs), 1)
                self.assertEqual(len(cl.output_attrs), 1)
                in_attr = cl.input_attrs[0]
                out_attr = cl.output_attrs[0]
                in_bytes = HC.prepare_input_tensor_bytes(self.mn_input_npy, in_attr)
                h_in = cl.create_mem(in_attr.aligned_size, core_id=in_attr.core_id, host_tag=0x100)
                h_out = cl.create_mem(out_attr.aligned_size, core_id=out_attr.core_id, host_tag=0x200)
                cl.mem_write(h_in, in_bytes, host_tag=0x100)
                cl.run_once([h_in], [h_out])
                out_bytes = cl.mem_read(h_out, out_attr.aligned_size, host_tag=0x200)
                cl.destroy_mem(h_in)
                cl.destroy_mem(h_out)
        finally:
            tr.close()

        ref_out = (self.t4_dir / "output_int8.bin").read_bytes()
        self.assertEqual(out_bytes, ref_out)
        self.assertEqual(HC.fnv1a64_custom(out_bytes), 0x15AD8318E64CE586)

        cold2_cmds = {
            int(json.loads(line)["cmd"], 16): json.loads(line)["size"]
            for line in (self.cold2_dir / "gdb_ioctl.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for rec in sim.ioctl_log:
            if rec["cmd"] not in (HC.PCIE_EP_CONTINUOUS_BUFFER_FREE, HC.PCIE_EP_RELEASE_VIRTUAL_ID):
                self.assertIn(rec["cmd"], cold2_cmds)
                self.assertEqual(rec["size"], cold2_cmds[rec["cmd"]])

        for i, ev in enumerate(sim.events):
            if ev[0] == "ioctl_raise_irq":
                self.assertEqual(sim.events[i - 2], ("cfg_write", 0xE10, 1))
                self.assertEqual(sim.events[i - 1], ("cfg_write", 0xE20, 1 << 1))

        ref_chunks: list[tuple[int, int, bytes]] = []
        for g in self.RETAINED_T4_GROUPS:
            g_files = sorted((self.t4_dir / "sent").glob(f"g{g:02d}_t*.bin"))
            for ti, gf in enumerate(g_files):
                ref_chunks.append((g, ti, gf.read_bytes()))

        self.assertEqual(len(sim.dma_chunks), 32)
        self.assertEqual(len(ref_chunks), 32)

        for (g, ti, ref_c), obs_c in zip(ref_chunks, sim.dma_chunks):
            self.assertEqual(len(obs_c), len(ref_c), f"chunk length mismatch at g{g:02d}_t{ti}")
            if ti > 0:
                self.assertEqual(obs_c, ref_c, f"continuation chunk mismatch at g{g:02d}_t{ti}")
                continue

            self.assertEqual(obs_c[:0x18], ref_c[:0x18], f"SEND header prefix mismatch at g{g:02d}")
            self.assertEqual(obs_c[0x20:0x100], ref_c[0x20:0x100], f"SEND header tail mismatch at g{g:02d}")
            if g == 23:
                continue

            self.assertEqual(obs_c[0x100:0x124], ref_c[0x100:0x124], f"RPC env prefix mismatch at g{g:02d}")
            self.assertEqual(obs_c[0x128:0x180], ref_c[0x128:0x180], f"RPC env tail mismatch at g{g:02d}")

            if g in (4, 5, 8, 12, 22):
                self.assertEqual(obs_c[0x180:], ref_c[0x180:], f"RPC body mismatch at g{g:02d}")
            elif g in (20, 21):
                # MSG_MEM_DESTROY: active field is u64 dev_mem_handle at +0x80..0x88
                self.assertEqual(obs_c[0x180:0x188], ref_c[0x180:0x188], f"MSG_MEM_DESTROY handle mismatch at g{g:02d}")
            elif g == 0:
                self.assertEqual(obs_c[0x180:0x190], ref_c[0x180:0x190])
            elif g == 3:
                hdr_len = struct.unpack_from("<I", obs_c, 0x1C0)[0]
                self.assertEqual(obs_c[0x1C0:0x1C4], ref_c[0x1C0:0x1C4])
                self.assertEqual(obs_c[0x1D0 : 0x1D0 + hdr_len], ref_c[0x1D0 : 0x1D0 + hdr_len])
            elif g in (9, 10, 11, 17, 19):
                self.assertEqual(obs_c[0x188:0x1B4], ref_c[0x188:0x1B4], f"MSG_MEM desc mismatch at g{g:02d}")
                self.assertEqual(obs_c[0x200:], ref_c[0x200:], f"MSG_MEM payload mismatch at g{g:02d}")
            elif g in (15, 16):
                self.assertEqual(obs_c[0x190:0x198], ref_c[0x190:0x198])
                self.assertEqual(obs_c[0x19C:0x1A0], ref_c[0x19C:0x1A0])
                self.assertEqual(obs_c[0x1A4:0x1A8], ref_c[0x1A4:0x1A8])
            elif g == 18:
                self.assertEqual(obs_c[0x180:0x1B0], ref_c[0x180:0x1B0])




class TestB4GdbTracerOfflineSmoke(unittest.TestCase):
    """End-to-end offline execution test of `gdb_d2_startup.py` under real host `gdb`."""

    def test_gdb_d2_startup_script_executes_all_breakpoints_cleanly(self) -> None:
        gdb_script = PROG_ROOT / "results/2026-12-15-host-r/scripts_wo3b/gdb_d2_startup.py"
        c_src = """
        #include <stdint.h>
        #include <string.h>

        struct mock_handle {
            uint8_t pad0[0x58];
            uint32_t bar0_reserved;
            uint8_t pad1[0xF8 - 0x5C];
            void **send_arr;
        };

        __attribute__((noinline)) int mock_ioctl(int fd, unsigned long cmd, void *arg) {
            if (arg) {
                uint32_t *p = (uint32_t *)arg;
                *p = (*p) ^ 0x12340000u;
            }
            return 0;
        }

        __attribute__((noinline)) int cc_cmp_pcie_set_fw_info(
            void *h, const void *buf, uint32_t off, uint32_t sz
        ) {
            return (h && buf && sz) ? 0 : -1;
        }

        __attribute__((noinline)) uint32_t cc_cmp_pcie_get_boot_state(void *h, uint32_t off) {
            return off == 0x7ffdc ? 1u : 0x00004c42u;
        }

        __attribute__((noinline)) int cc_cmp_pcie_boot_run(void *h) {
            return h ? 0 : -1;
        }

        __attribute__((noinline)) int cc_cmp_pcie_start_dma(
            void *h, int dir, uint64_t local_paddr, uint64_t bus_paddr, uint32_t sz, int chn
        ) {
            return (h && sz > 0 && dir >= 0 && chn >= 0 && (local_paddr | bus_paddr)) ? 0 : -1;
        }

        int main(void) {
            uint8_t dma_buf[64];
            memset(dma_buf, 0x5a, sizeof(dma_buf));
            void *arr[1] = { dma_buf };
            struct mock_handle h;
            memset(&h, 0, sizeof(h));
            h.bar0_reserved = 0;
            h.send_arr = arr;

            uint32_t ioctl_arg = 1;
            unsigned long setres_cmd = (1UL << 30) | (4UL << 16) | ((unsigned long)'P' << 8) | 0x06UL;
            mock_ioctl(3, setres_cmd, &ioctl_arg);

            uint8_t fw_pkt[64];
            memset(fw_pkt, 0x42, sizeof(fw_pkt));
            cc_cmp_pcie_set_fw_info(&h, fw_pkt, 0x7ffc0, sizeof(fw_pkt));
            cc_cmp_pcie_get_boot_state(&h, 0x7ffdc);
            cc_cmp_pcie_get_boot_state(&h, 0x7ffdc);
            cc_cmp_pcie_get_boot_state(&h, 0x7ffc0);
            cc_cmp_pcie_start_dma(&h, 0, 0xffe00000ULL, 0x3ffc0000ULL, sizeof(dma_buf), 0);
            cc_cmp_pcie_boot_run(&h);
            return 0;
        }
        """
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src = td_path / "mock_upgrade.c"
            exe = td_path / "mock_upgrade"
            out = td_path / "gdb_out"
            out.mkdir()
            src.write_text(c_src, encoding="utf-8")
            subprocess.run(["gcc", "-O0", "-g", str(src), "-o", str(exe)], check=True)
            env = dict(os.environ)
            env["D2_GDB_OUTDIR"] = str(out)
            env["D2_GDB_USE_SYMBOLS"] = "1"
            res = subprocess.run(
                ["gdb", "-batch", "-nx", "-x", str(gdb_script), "--args", str(exe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, f"GDB exited {res.returncode}:\n{res.stdout}\n{res.stderr}")
            done = json.loads((out / "d2_gdb_done.json").read_text(encoding="utf-8"))
            self.assertEqual(done["exit_code"], 0)
            self.assertEqual(done["trace_errors"], [])
            self.assertEqual(done["bar_writes"], 1)
            self.assertEqual(done["dma_xfers"], 1)
            ioctls = [json.loads(x) for x in (out / "d2_ioctl.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(ioctls), 1)
            self.assertEqual(ioctls[0]["raw_in"], "01000000")
            self.assertEqual(ioctls[0]["raw_out"], "01003412")
            bars = [json.loads(x) for x in (out / "d2_bar.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(bars), 4)
            self.assertEqual(bars[1]["op"], "get_boot_state_read")
            self.assertEqual(bars[1]["count"], 2)
            dmas = [json.loads(x) for x in (out / "d2_dma.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(dmas), 1)
            self.assertEqual((out / dmas[0]["file"]).read_bytes(), b"\x5a" * 64)




class TestStageEAndGOfflineInvariants(unittest.TestCase):
    """Offline unit tests for Stage E1 (multi-slot >256KiB & multi-IO), E3 (errors), E5 (mutex), G1 (API)."""

    def test_multi_slot_reply_over_256kib_reassembles_strictly_by_recv_seq_even_out_of_order(self) -> None:
        # 860,160 B FP16 output (matches containers/nup-vendor/model.rknn, 4 x 256 KiB slots)
        big_tensor = bytes((i * 37 + 11) & 0xFF for i in range(860160))

        def responder(hdr: dict, body: bytes) -> bytes:
            op = struct.unpack_from("<I", body, 0x34)[0]
            seq = struct.unpack_from("<I", body, 0x24)[0]
            ctx = struct.unpack_from("<Q", body, 0x08)[0]
            if op == HC.OP_CONTEXT_INIT:
                rep = HC.build_rpc_envelope(op + 1, seq, 0x540E10000, 0x100)
                struct.pack_into("<i", rep, 0x80, 0)
                return bytes(rep)
            if op == HC.OP_MEM_SYNC:
                want = struct.unpack_from("<Q", body, 0xA0)[0]
                rep = HC.build_rpc_envelope(op + 1, seq, ctx, 0x100 + want)
                rep[0x100 : 0x100 + want] = big_tensor[:want]
                return bytes(rep)
            if op == HC.OP_DEINIT:
                return bytes(HC.build_rpc_envelope(op + 1, seq, ctx, 0x80))
            raise AssertionError(f"unexpected opcode 0x{op:x}")

        sim = HC.SimulatedRkepBackend(assigned_vid=1, resident_vid1=False, reply_responder=responder)
        sim.reverse_recv_slot_order = True  # Places seq=0 in slot 6, seq=1 in slot 5, seq=2 in slot 4, seq=3 in slot 3
        tr = HC.RkepTransport(backend=sim)
        with HC.Rk1828HostClient(tr) as cl:
            got = cl.mem_read(0x12340000, len(big_tensor), host_tag=0x200)
        self.assertEqual(got, big_tensor)

    def test_multi_input_build_msg_run_writes_cumulative_in_sizes_offsets(self) -> None:
        pkt = HC.build_msg_run(
            7,
            0x540E10000,
            [0x1111, 0x2222, 0x3333],
            [0xAAAA, 0xBBBB],
            in_sizes=[322560, 16384, 4096],
        )
        n_in, n_out, shape_id = struct.unpack_from("<IIi", pkt, 0x88)
        self.assertEqual((n_in, n_out, shape_id), (3, 2, 0))
        handles = struct.unpack_from("<5Q", pkt, 0xA0)
        self.assertEqual(handles, (0x1111, 0x2222, 0x3333, 0xAAAA, 0xBBBB))
        offsets = struct.unpack_from("<3I", pkt, 0xA0 + 8 * 5)
        self.assertEqual(offsets, (0, 322560, 322560 + 16384))

    def test_input_size_mismatch_and_bad_container_rejected_boundedly(self) -> None:
        attr = HC.TensorAttr(
            index=0, name="x", n_dims=3, shape=(1, 32, 32), aligned_size=4096,
            n_stride=0, stride=(), core_id=0, layout=0, wire_dtype=1,  # FP16 -> logical 2048 B
            qnt_type=0, scale=1.0, zero_point=0,
        )
        # Valid logical (2048 B) and aligned (4096 B) both succeed
        self.assertEqual(len(HC.format_input_payload_bytes(b"\x01" * 2048, attr, input_fill=0xA5)), 4096)
        self.assertEqual(len(HC.format_input_payload_bytes(b"\x02" * 4096, attr)), 4096)
        # Wrong sizes (too small 17 B, off-by-one 2047 B, too large 5000 B) all raise ValueError
        for bad_len in (0, 17, 2047, 3000, 5000):
            with self.assertRaises(ValueError):
                HC.format_input_payload_bytes(b"\x00" * bad_len, attr)
        with self.assertRaises(ValueError):
            HC.split_rknn_container(b"BAD_MAGIC" + b"\x00" * 128)
        with self.assertRaises(ValueError):
            HC.validate_weight_container(b"BAD_WEIGHT" + b"\x00" * 512)



    def test_cold_boot_delayed_nnservice_registration_rebind_on_seq0(self) -> None:
        b3 = TestB3ReferenceDryRun()
        b3.setUp()
        sim = HC.SimulatedRkepBackend(
            assigned_vid=1,
            resident_vid1=False,
            initial_card_msg_id=0,
            send0_ep_phy=0x540D5CFC0,
            reply_responder=b3._make_t4_responder(),
        )
        sim.ignore_first_service_bind = True
        tr = HC.RkepTransport(backend=sim)
        cl = HC.Rk1828HostClient(tr, session_id=0x123456)
        ctx = cl.open_session()
        try:
            self.assertGreater(ctx, 0)
            self.assertEqual(sim.active_nn_vid, 1)
            type3_msgs = [m for m in sim.ctrl_msgs if m["mtype"] == 3]
            self.assertEqual(len(type3_msgs), 2)
        finally:
            cl.close_session()

    def test_cold_boot_fs_mount_5s_periodic_rebinds_on_seq0(self) -> None:
        b3 = TestB3ReferenceDryRun()
        b3.setUp()
        sim = HC.SimulatedRkepBackend(
            assigned_vid=1,
            resident_vid1=False,
            initial_card_msg_id=0,
            send0_ep_phy=0x540D5CFC0,
            reply_responder=b3._make_t4_responder(),
        )
        # Simulate 11 ignored type=3 binds (~5.25 s RT-Thread fs_mount_oneshot SD mount timeout)
        sim.ignore_service_binds_count = 11
        tr = HC.RkepTransport(backend=sim)
        cl = HC.Rk1828HostClient(tr, session_id=0x234567)
        ctx = cl.open_session()
        try:
            self.assertGreater(ctx, 0)
            self.assertEqual(sim.active_nn_vid, 1)
            type3_msgs = [m for m in sim.ctrl_msgs if m["mtype"] == 3]
            self.assertEqual(len(type3_msgs), 12)
        finally:
            cl.close_session()

    def test_e2_core_mask_contiguity_and_npu_core_count_validation(self) -> None:
        mn_bytes = (PROG_ROOT / "results/2026-11-29-dual-pipeline/model/model.rknn").read_bytes()
        s0_bytes = (
            PROG_ROOT
            / "results/2026-12-15-s0-window1/main/s0.rknn"
        ).read_bytes()
        self.assertEqual(HC.read_rknx_npu_core_number(s0_bytes), 1)
        self.assertEqual(HC.read_rknx_npu_core_number(mn_bytes), 2)
        for m in (0x1, 0x2, 0x4, 0x8, 0x10, 0x80):
            HC.validate_core_mask(m, 1)
        for m in (0x3, 0x6, 0xC, 0x18, 0x60, 0xC0):
            HC.validate_core_mask(m, 2)
        for bad_m in (0x0, 0x100, 0x5, 0x9, 0xA, 0xB):
            with self.assertRaises(ValueError):
                HC.validate_core_mask(bad_m, 2)
        for wrong_pop in (0x3, 0xF):
            with self.assertRaises(ValueError):
                HC.validate_core_mask(wrong_pop, 1)

    def test_e5_mutual_exclusion_host_flock_and_bar0_active_channel(self) -> None:
        # 1. Host flock mutual exclusion: second RkepTransport refuses to open while first is open
        with tempfile.TemporaryDirectory() as td:
            mpath = str(Path(td) / "client.lock")
            sim1 = HC.SimulatedRkepBackend(assigned_vid=1, resident_vid1=False)
            sim2 = HC.SimulatedRkepBackend(assigned_vid=2, resident_vid1=True)
            tr1 = HC.RkepTransport(backend=sim1, mutex_path=mpath)
            tr2 = HC.RkepTransport(backend=sim2, mutex_path=mpath)
            tr1.open()
            try:
                with self.assertRaises(RuntimeError) as ctx:
                    tr2.open()
                self.assertIn("mutex", str(ctx.exception))
                self.assertEqual(len(sim2.coherent_bufs), 0)
            finally:
                tr1.close()
            # After tr1 closes cleanly, tr2 can acquire mutex and open
            tr2.open()
            tr2.close()

        # 2. Hardware BAR0 active-channel check: rejects when another initialized client slot vid>=2 is active
        sim_busy = HC.SimulatedRkepBackend(assigned_vid=3, resident_vid1=True)
        rbase_v2 = 0x59000 + 2 * 0x1000
        sim_busy.bar0[rbase_v2] = 1  # vid=2 already initialized and active on BAR0!
        struct.pack_into(
            "<IIQQ",
            sim_busy.bar0,
            rbase_v2 + 0x08,
            1,
            7,
            HC.RING_SLOT_BYTES,
            HC.RING_SLOT_BYTES,
        )
        tr_busy = HC.RkepTransport(backend=sim_busy)
        with self.assertRaises(RuntimeError) as ctx2:
            tr_busy.open()
        self.assertIn("vid=2", str(ctx2.exception))
        # Must NOT have armed BAR0 or allocated any coherent DMA buffers before rejecting
        self.assertEqual(len(sim_busy.coherent_bufs), 0)
        self.assertFalse(sim_busy.fd_open)

        # 3. Uninitialized boot DDR bytes in unused BAR0 vid pages (e.g. vid=7 0x60000 holding
        # RISC-V instructions starting with byte 0x01, or vid=2 holding ASCII "m >= m->heap_ptr"
        # with byte +0x03 == 0x3d) MUST NOT trigger a false conflict AND must be zero-cleared on open!
        sim_ddr = HC.SimulatedRkepBackend(assigned_vid=2, resident_vid1=True)
        sim_ddr.bar0[0x5B000:0x5B010] = b"m >= m->heap_ptr"
        sim_ddr.bar0[0x60000:0x60010] = bytes.fromhex("01a00100130000007d157dfd82800000")
        self.assertFalse(HC.is_initialized_ring_header(sim_ddr.bar0, 0x5B000))
        self.assertFalse(HC.is_initialized_ring_header(sim_ddr.bar0, 0x60000))
        tr_ddr = HC.RkepTransport(backend=sim_ddr)
        tr_ddr.open()
        try:
            self.assertTrue(HC.is_initialized_ring_header(sim_ddr.bar0, 0x5B000))
            self.assertEqual(sim_ddr.bar0[0x5B003], 0)  # mode_flags cleanly zeroed, not 0x3d!
        finally:
            tr_ddr.close()
        self.assertEqual(sim_ddr.bar0[0x5B000], 0)
        self.assertEqual(sim_ddr.bar0[0x5B001], 0)

        # 4. vid=1 historical orphan slot (seq=582821, st=1 while slot[1] has seq=582881, st=0)
        # is recognized as already-consumed, whereas a genuinely newer slot (seq=582882, st=1) rejects!
        sim_v1_orphan = HC.SimulatedRkepBackend(assigned_vid=2, resident_vid1=True)
        struct.pack_into("<I", sim_v1_orphan.bar0, 0x5A020 + 0 * 0x40 + 0x28, 0x100)
        struct.pack_into("<I", sim_v1_orphan.bar0, 0x5A020 + 0 * 0x40 + 0x30, 582821)
        sim_v1_orphan.bar0[0x5A020 + 0 * 0x40 + 0x38] = 1
        struct.pack_into("<I", sim_v1_orphan.bar0, 0x5A020 + 1 * 0x40 + 0x28, 0x100)
        struct.pack_into("<I", sim_v1_orphan.bar0, 0x5A020 + 1 * 0x40 + 0x30, 582881)
        sim_v1_orphan.bar0[0x5A020 + 1 * 0x40 + 0x38] = 0
        tr_ok = HC.RkepTransport(backend=sim_v1_orphan)
        tr_ok.open()
        tr_ok.close()

        sim_v1_live = HC.SimulatedRkepBackend(assigned_vid=2, resident_vid1=True)
        struct.pack_into("<I", sim_v1_live.bar0, 0x5A020 + 1 * 0x40 + 0x28, 0x100)
        struct.pack_into("<I", sim_v1_live.bar0, 0x5A020 + 1 * 0x40 + 0x30, 582881)
        sim_v1_live.bar0[0x5A020 + 1 * 0x40 + 0x38] = 0
        struct.pack_into("<I", sim_v1_live.bar0, 0x5A020 + 2 * 0x40 + 0x28, 0x100)
        struct.pack_into("<I", sim_v1_live.bar0, 0x5A020 + 2 * 0x40 + 0x30, 582882)
        sim_v1_live.bar0[0x5A020 + 2 * 0x40 + 0x38] = 1
        tr_live_busy = HC.RkepTransport(backend=sim_v1_live)
        with self.assertRaises(RuntimeError) as ctx_v1:
            tr_live_busy.open()
        self.assertIn("slot 2", str(ctx_v1.exception))


class TestD3FwLoaderOffline(unittest.TestCase):
    def test_fw_loader_ioctls_and_structs_match_kernel_header(self) -> None:
        import ctypes
        import rk1828_fw_loader as FWL

        kh = probe_kernel_header()
        for name in (
            "PCIE_EP_GET_FUNC_DRV_VERSION",
            "PCIE_DMA_CACHE_INVALIDE",
            "PCIE_DMA_CACHE_FLUSH",
            "PCIE_EP_SET_MMAP_RESOURCE",
            "PCIE_EP_OBJ_INFO_SYNC",
            "PCIE_EP_DMA_XFER_BLOCK",
            "PCIE_EP_CONTINUOUS_BUFFER_ALLOC",
            "PCIE_EP_CONTINUOUS_BUFFER_FREE",
            "PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER",
        ):
            self.assertEqual(getattr(FWL, name), kh["ioctls"][name], name)
        self.assertEqual(ctypes.sizeof(FWL.PcieEpDmaCacheCfg), kh["sizeof"]["pcie_ep_dma_cache_cfg"])
        self.assertEqual(ctypes.sizeof(FWL.PcieEpDmaBlock), kh["sizeof"]["pcie_ep_dma_block"])
        self.assertEqual(ctypes.sizeof(FWL.PcieEpDmaBlockReq), kh["sizeof"]["pcie_ep_dma_block_req"])
        self.assertEqual(
            ctypes.sizeof(FWL.PcieEpContinuousBufferParam),
            kh["sizeof"]["pcie_ep_continuous_buffer_param"],
        )

    def test_fw_loader_byte_exact_against_pcie_upgrade_tool(self) -> None:
        import rk1828_fw_loader as FWL

        fw = Path("/lib/firmware/rknn3_rk1820.img").read_bytes()
        parsed = FWL.parse_rkfw_image(fw)
        self.assertEqual(parsed.sha256, FWL.EXPECTED_STOCK_FW_SHA256)
        py_idb = FWL.build_idb_buffer(parsed)
        self.assertEqual(len(py_idb), 0xD800)
        self.assertEqual(py_idb[:4], b"RKNS")

        param = [it for it in parsed.rkaf_items if it.name == "parameter"][0]
        specs = FWL.parse_mtdparts_parameter(param.data)
        py_pri, py_bak = FWL.build_gpt_buffers(
            specs, 0x40000, uuid_factory=lambda: bytes(range(16))
        )
        py_rc4 = FWL.rk_rc4(bytes(range(256)) * 2)
        py_req1 = FWL.fill_up_pcie_ep_request(1, FWL.STAGE1_LEGACY_ADDR_ARG, 0x800, 0x0471)
        py_req2 = FWL.fill_up_pcie_ep_request(2, 0x3FFDF, 0x21, 0xFFA5)

        param_blob = bytearray(param.data)
        param_blob[-4:] = b"\x00\x00\x00\x00"
        stub = [
            0xF3, 0x0F, 0x1E, 0xFA,
            0x48, 0xB8, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
            0x48, 0x89, 0x07,
            0x48, 0xB8, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
            0x48, 0x89, 0x47, 0x08,
            0xC3,
        ]
        patch_cmds = "\n".join(
            f"set *(unsigned char*){hex(0x40e795 + i)} = {hex(b)}" for i, b in enumerate(stub)
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            p_in = td_p / "param.bin"
            p_in.write_bytes(param_blob)
            p_rc4_in = td_p / "rc4_in.bin"
            p_rc4_in.write_bytes(bytes(range(256)) * 2)
            p_pri, p_bak, p_rc4 = td_p / "pri.bin", td_p / "bak.bin", td_p / "rc4.bin"
            p_r1, p_r2 = td_p / "r1.bin", td_p / "r2.bin"
            gdb_scr = td_p / "fw_cmp.gdb"
            gdb_scr.write_text(
                f"set pagination off\nset confirm off\nb main\nrun\n{patch_cmds}\n"
                f"set $pvec = (void*)((long(*)(int,int))vector_create)(16, 0x30)\n"
                f"set $uvec = (void*)((long(*)(int,int))vector_create)(16, 0x120)\n"
                f"set $pbuf = (char*)((long(*)(long))malloc)({len(param_blob) + 16})\n"
                f"restore {p_in} binary $pbuf\n"
                f"call ((int(*)(char*,void*))parse_parameter)($pbuf + 8, $pvec)\n"
                f"set $pri = (long)((long(*)(long))malloc)(0x4400)\n"
                f"set $bak = (long)((long(*)(long))malloc)(0x4200)\n"
                f"call ((void(*)(long,int,long))0x401140)($pri, 0, 0x4400)\n"
                f"call ((void(*)(long,int,long))0x401140)($bak, 0, 0x4200)\n"
                f"call ((void(*)(long,void*,void*,long,int,long))create_gpt_buffer)($pri, $pvec, $uvec, 0x40000, 1, 0)\n"
                f"call ((void(*)(long,long,long))0x401060)($bak, $pri + 0x400, 0x4000)\n"
                f"call ((void(*)(long,long,long))0x401060)($bak + 0x4000, $pri + 0x200, 0x200)\n"
                f"call ((void(*)(long,long,int))prepare_gpt_backup)($pri, $bak, 1)\n"
                f"dump binary memory {p_pri} $pri ($pri + 0x4400)\n"
                f"dump binary memory {p_bak} $bak ($bak + 0x4200)\n"
                f"set $rbuf = (long)((long(*)(long))malloc)(512)\n"
                f"restore {p_rc4_in} binary $rbuf\n"
                f"call ((void(*)(long,int))rc4)($rbuf, 512)\n"
                f"dump binary memory {p_rc4} $rbuf ($rbuf + 512)\n"
                f"set $r1 = (long)((long(*)(long))malloc)(0x40)\n"
                f"set $r2 = (long)((long(*)(long))malloc)(0x40)\n"
                f"call ((void(*)(long,int,long))0x401140)($r1, 0, 0x40)\n"
                f"call ((void(*)(long,int,long))0x401140)($r2, 0, 0x40)\n"
                f"call ((void(*)(long,int,long,int,int))fill_up_pcie_ep_request)($r1, 1, 0x12000010, 0x800, 0x0471)\n"
                f"call ((void(*)(long,int,long,int,int))fill_up_pcie_ep_request)($r2, 2, 0x3ffdf, 0x21, 0xffa5)\n"
                f"dump binary memory {p_r1} $r1 ($r1 + 0x40)\n"
                f"dump binary memory {p_r2} $r2 ($r2 + 0x40)\n"
                f"kill\nquit\n",
                encoding="utf-8",
            )
            subprocess.check_call(
                ["gdb", "-batch", "-nx", "-x", str(gdb_scr), "/usr/bin/pcie_upgrade_tool"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.assertEqual(py_pri, p_pri.read_bytes())
            self.assertEqual(py_bak, p_bak.read_bytes())
            self.assertEqual(py_rc4, p_rc4.read_bytes())
            self.assertEqual(py_req1, p_r1.read_bytes())
            self.assertEqual(py_req2, p_r2.read_bytes())

    def test_fw_loader_dry_run_tamper_rejection_and_upfront_idempotency(self) -> None:
        import rk1828_fw_loader as FWL

        fw_raw = bytearray(Path("/lib/firmware/rknn3_rk1820.img").read_bytes())
        fw_raw[0x100] ^= 0xFF
        with self.assertRaises(ValueError):
            FWL.parse_rkfw_image(bytes(fw_raw))

        sim = FWL.SimulatedFwBootBackend()
        res = FWL.load_firmware(backend=sim, uuid_factory=lambda: bytes(range(16)))
        self.assertTrue(res["ok"])
        self.assertFalse(res["already_loaded"])
        self.assertEqual(sim.coh_alloc_count, 1)
        self.assertEqual(sim.coh_free_count, 1)
        self.assertFalse(sim.coh_allocated)
        self.assertEqual(len(sim.dma_transfers), 28)
        self.assertEqual([w["lba"] for w in sim.lba_writes[:4]], [0x40, 0x440, 0x0, 0x3FFDF])

        sim_rdy = FWL.SimulatedFwBootBackend(already_ready=True)
        res_rdy = FWL.load_firmware(backend=sim_rdy)
        self.assertTrue(res_rdy["ok"])
        self.assertTrue(res_rdy["already_loaded"])
        self.assertEqual(len(sim_rdy.bar_writes), 0)
        self.assertEqual(sim_rdy.coh_alloc_count, 0)
        self.assertEqual(sim_rdy.obj_sync_count, 1)


class TestStageG1StatefulApiAndDocsOffline(unittest.TestCase):
    def test_g1_stateful_library_api_and_g2_docs_exist(self) -> None:
        spec_doc = (PROG_ROOT / "specs" / "host-runtime-protocol.md").read_text(encoding="utf-8")
        usage_doc = (PROG_ROOT / "docs" / "host-runtime-usage.md").read_text(encoding="utf-8")
        for doc_txt in (spec_doc, usage_doc):
            self.assertNotIn("已打通", doc_txt)
            self.assertNotIn("完全替代", doc_txt)

        b3 = TestB3ReferenceDryRun()
        b3.setUp()
        with tempfile.TemporaryDirectory() as td:
            sim = HC.SimulatedRkepBackend(
                assigned_vid=1,
                resident_vid1=False,
                initial_card_msg_id=0,
                send0_ep_phy=0x540D5CFC0,
                reply_responder=b3._make_t4_responder(),
            )
            tr = HC.RkepTransport(backend=sim, mutex_path=str(Path(td) / "g1.lock"))
            cli = HC.Rk1828HostClient(transport=tr)
            cli.open()
            try:
                in_attrs, out_attrs = cli.load(b3.mn_rknn, b3.mn_weight)
                self.assertEqual(len(in_attrs), 1)
                self.assertEqual(len(out_attrs), 1)
                in_bytes = HC.prepare_input_tensor_bytes(
                    b3.mn_input_npy, in_attrs[0], npy_layout="nchw"
                )
                cli.set_input(0, in_bytes)
                cli.run(timeout_s=5.0)
                out0 = cli.get_output(0)
                self.assertEqual(HC.fnv1a64_custom(out0), 0x15AD8318E64CE586)
            finally:
                cli.close()
            self.assertEqual(len(sim.coherent_bufs), 0)


if __name__ == "__main__":
    unittest.main()
