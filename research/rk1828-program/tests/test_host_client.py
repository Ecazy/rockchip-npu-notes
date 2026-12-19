#!/usr/bin/env python3
"""Offline unit tests for standalone RK1828 host client (`tools/rk1828_host_client.py`)."""
from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

PROG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROG_ROOT.parents[1]
sys.path.insert(0, str(PROG_ROOT / "tools"))

import rk1828_host_client as HC  # noqa: E402


class TestRk1828HostClientOffline(unittest.TestCase):
    def setUp(self) -> None:
        self.t4_dir = PROG_ROOT / "results/2026-12-15-host-r/t4-2"
        self.mn_rknn = REPO_ROOT / "research/rk182x-re/refs/models/mobilenet_v2_v120.rknn"
        self.mn_weight = REPO_ROOT / "research/rk182x-re/refs/models/mobilenet_v2_v120.weight"
        self.mn_input_npy = PROG_ROOT / "results/2026-11-20-hw/input-fixed-20261120.npy"
        self.s0_dir = PROG_ROOT / "results/2026-12-15-s0-window1"

    def test_next_unique_session_id_is_distinct_and_nonzero(self) -> None:
        ids = [HC.next_unique_session_id() for _ in range(64)]
        self.assertEqual(len(set(ids)), 64)
        self.assertTrue(all(0x10000000 <= x <= 0x7FFFFFFF for x in ids))

    def test_fnv1a64_custom_matches_oracle(self) -> None:
        out_bin = (self.t4_dir / "output_int8.bin").read_bytes()
        self.assertEqual(len(out_bin), 1024)
        self.assertEqual(HC.fnv1a64_custom(out_bin), 0x15AD8318E64CE586)

    def test_container_split_mobilenet_and_s0(self) -> None:
        mn_hdr, mn_cmd = HC.split_rknn_container(self.mn_rknn.read_bytes())
        self.assertEqual(len(mn_hdr), 0x9E0)
        self.assertEqual(len(mn_cmd), 0x2C800)
        self.assertEqual(mn_hdr[:4], b"RKNX")
        self.assertEqual(mn_cmd[:4], b"NNRV")
        HC.validate_weight_container(self.mn_weight.read_bytes())

        s0_hdr, s0_cmd = HC.split_rknn_container((self.s0_dir / "main/s0.rknn").read_bytes())
        self.assertEqual(len(s0_hdr), 0x898)
        self.assertEqual(len(s0_cmd), 0x1F000)
        self.assertEqual(s0_cmd[:4], b"NNRV")
        HC.validate_weight_container((self.s0_dir / "weights/W1.weight").read_bytes())

    def test_parse_ioctl_io_attr_and_internal_mem_against_t4_2(self) -> None:
        r05 = (self.t4_dir / "replies/group_05.bin").read_bytes()
        hdr05 = HC.parse_send_header(r05[:0x100])
        self.assertEqual(hdr05["total_len"], 0x40100)
        ins, outs = HC.parse_ioctl_io_attr(r05[0x100:])
        self.assertEqual(len(ins), 1)
        self.assertEqual(len(outs), 1)

        in0 = ins[0]
        self.assertEqual(in0.name, "input")
        self.assertEqual(in0.n_dims, 4)
        self.assertEqual(in0.shape, (1, 224, 224, 3))
        self.assertEqual(in0.aligned_size, 150528)
        self.assertEqual(in0.stride, (150528, 672, 3, 1))
        self.assertEqual(in0.core_id, 0)
        self.assertEqual(in0.layout, 2)
        self.assertEqual(in0.wire_dtype, 3)
        self.assertEqual(in0.zero_point, -14)

        out0 = outs[0]
        self.assertEqual(out0.name, "output")
        self.assertEqual(out0.n_dims, 2)
        self.assertEqual(out0.shape, (1, 1000))
        self.assertEqual(out0.aligned_size, 1024)
        self.assertEqual(out0.stride, (1000, 1))
        self.assertEqual(out0.core_id, 0)
        self.assertEqual(out0.layout, 0)
        self.assertEqual(out0.wire_dtype, 2)
        self.assertEqual(out0.zero_point, -55)

        r08 = (self.t4_dir / "replies/group_08.bin").read_bytes()
        cores = HC.parse_ioctl_internal_mem(r08[0x100:])
        self.assertEqual(len(cores), 1)
        self.assertEqual(cores[0].cmd_mem_handle, 0x540D63608)
        self.assertEqual(cores[0].cmd_mem_size, 0x2C800)
        self.assertEqual(cores[0].weight_mem_handle, 0x540D63658)
        self.assertEqual(cores[0].weight_mem_size, 0x392400)

    def test_pure_python_npy_nchw_to_nhwc_matches_g17_byte_for_byte(self) -> None:
        r05 = (self.t4_dir / "replies/group_05.bin").read_bytes()
        ins, _ = HC.parse_ioctl_io_attr(r05[0x100:])
        prepared = HC.prepare_input_tensor_bytes(
            self.mn_input_npy, ins[0], input_fill=0, npy_layout="nchw"
        )
        g17_payload = (self.t4_dir / "sent/g17_t0.bin").read_bytes()[0x200:]
        self.assertEqual(len(prepared), 150528)
        self.assertEqual(prepared, g17_payload)

    def test_s0_raw_bin_loader_matches_generic_runner_input_after(self) -> None:
        s0_attr = HC.TensorAttr(
            index=0,
            name="x",
            n_dims=3,
            shape=(1, 192, 128),
            aligned_size=49152,
            n_stride=3,
            stride=(49152, 256, 2),
            core_id=0,
            layout=0,
            wire_dtype=1,
            qnt_type=0,
            scale=1.0,
            zero_point=0,
        )
        x1 = HC.prepare_input_tensor_bytes(
            self.s0_dir / "data/X1.bin", s0_attr, input_fill=0xA5
        )
        ref_x1 = (self.s0_dir / "device/pos_X1_r1/input-after-0.bin").read_bytes()
        self.assertEqual(x1, ref_x1)

    def test_rpc_serializers_and_2mib_multi_slot_chunking_match_t4_2(self) -> None:
        ctx = 0x5409A4CB0
        mn_hdr, mn_cmd = HC.split_rknn_container(self.mn_rknn.read_bytes())
        mn_wt = self.mn_weight.read_bytes()

        # 1. MSG_CONTEXT_INIT (g00)
        b00 = HC.build_msg_context_init(1)
        g00 = (self.t4_dir / "sent/g00_t0.bin").read_bytes()[0x100:]
        self.assertEqual(b00[:0x90], g00[:0x90])

        # 2. MSG_LOAD_NETWORK (g03)
        b03 = HC.build_msg_load_network(4, ctx, mn_hdr)
        g03 = (self.t4_dir / "sent/g03_t0.bin").read_bytes()[0x100:]
        self.assertEqual(len(b03), len(g03))
        self.assertEqual(b03[:0xC4], g03[:0xC4])
        self.assertEqual(b03[0xD0 : 0xD0 + len(mn_hdr)], g03[0xD0 : 0xD0 + len(mn_hdr)])

        # 3. MSG_SETUP_MODEL_MEMORY (g04)
        b04 = HC.build_msg_setup_model_memory(5, ctx, core_mask=0x1)
        g04 = (self.t4_dir / "sent/g04_t0.bin").read_bytes()[0x100:]
        self.assertEqual(b04, g04)

        # 4. MSG_IOCTL cmd=0 (g05) & cmd=4 (g08)
        self.assertEqual(
            HC.build_msg_ioctl(6, ctx, 0x00),
            (self.t4_dir / "sent/g05_t0.bin").read_bytes()[0x100:],
        )
        self.assertEqual(
            HC.build_msg_ioctl(9, ctx, 0x04),
            (self.t4_dir / "sent/g08_t0.bin").read_bytes()[0x100:],
        )

        # 5. MSG_MEM 2 MiB multi-slot chunking (g10: 9 DMA chunks)
        b10 = HC.build_msg_mem_write(
            11, ctx, 0x540D63658, mn_wt[:0x200000], dst_offset=0, host_tag=0
        )
        chunks10 = HC.build_send_chunks(0, 10, b10)
        ref_chunks10 = [
            (self.t4_dir / "sent" / f"g10_t{ti}.bin").read_bytes() for ti in range(9)
        ]
        self.assertEqual([len(c) for c in chunks10], [len(c) for c in ref_chunks10])
        self.assertEqual(chunks10[0][:0x180], ref_chunks10[0][:0x180])
        self.assertEqual(chunks10[0][0x188:0x1B4], ref_chunks10[0][0x188:0x1B4])
        self.assertEqual(chunks10[0][0x200:], ref_chunks10[0][0x200:])
        for ti in range(1, 9):
            self.assertEqual(chunks10[ti], ref_chunks10[ti])

        # 6. MSG_NETWORK_INIT (g12) & MSG_DEINIT (g22) & MSG_FINISH (g23)
        self.assertEqual(
            HC.build_msg_network_init(13, ctx),
            (self.t4_dir / "sent/g12_t0.bin").read_bytes()[0x100:],
        )
        self.assertEqual(
            HC.build_msg_deinit(23, ctx),
            (self.t4_dir / "sent/g22_t0.bin").read_bytes()[0x100:],
        )
        self.assertEqual(
            HC.build_send_chunks(0, 23, b"")[0],
            (self.t4_dir / "sent/g23_t0.bin").read_bytes(),
        )

        # 7. MSG_RUN (g18) active fields
        b18 = HC.build_msg_run(19, ctx, [0x1040007940], [0x1040007BC0])
        g18 = (self.t4_dir / "sent/g18_t0.bin").read_bytes()[0x100:]
        self.assertEqual(len(b18), len(g18))
        self.assertEqual(b18[:0xB0], g18[:0xB0])



    def test_session_id_positive_int32_and_unique(self) -> None:
        ids = [HC.next_unique_session_id() for _ in range(32)]
        self.assertEqual(len(set(ids)), 32)
        for sid in ids:
            self.assertGreaterEqual(sid, 0x10000000)
            self.assertLessEqual(sid, 0x7FFFFFFF)
            self.assertEqual(sid & 0x80000000, 0)
        with self.assertRaises(ValueError):
            HC.validate_session_id(0x80000000)
        with self.assertRaises(ValueError):
            HC.build_send_header(0x80000001, 0, 0)

    def test_load_model_emits_io_attr_before_internal_mem(self) -> None:
        r05_body = (self.t4_dir / "replies/group_05.bin").read_bytes()[0x100:]
        r08_body = (self.t4_dir / "replies/group_08.bin").read_bytes()[0x100:]
        sent_ops: list[tuple[int, int | None]] = []

        class FakeTransport:
            def __init__(self) -> None:
                self.fd = 99
                self.vid = 2
                self.msg_counter = 10
                self._pending_rep: bytes = b""

            def open(self) -> None:
                pass

            def close(self) -> None:
                self.fd = -1

            def send_chunks(self, chunks: list[bytes]) -> None:
                first = chunks[0]
                hdr = HC.parse_send_header(first[:0x100])
                if hdr["total_len"] == 0:
                    sent_ops.append((-1, None))
                    return
                body = first[0x100:] + b"".join(chunks[1:])
                seq = struct.unpack_from("<I", body, 0x24)[0]
                op = struct.unpack_from("<I", body, 0x34)[0]
                cmd = struct.unpack_from("<I", body, 0x80)[0] if op == HC.OP_IOCTL else None
                sent_ops.append((op, cmd))
                ctx = 0x5409A4CB0
                if op == HC.OP_IOCTL and cmd == HC.IOCTL_CMD_IO_ATTR:
                    rep = bytearray(r05_body)
                elif op == HC.OP_IOCTL and cmd == HC.IOCTL_CMD_INTERNAL_MEM:
                    rep = bytearray(r08_body)
                else:
                    rep = HC.build_rpc_envelope(op + 1, seq, ctx, 0x100)
                struct.pack_into("<Q", rep, 0x08, ctx)
                struct.pack_into("<I", rep, 0x24, seq)
                struct.pack_into("<I", rep, 0x34, op + 1)
                self._pending_rep = bytes(rep)

            def recv_frame(self) -> tuple[dict, bytes]:
                self.msg_counter += 1
                return {"session_id": 0x524B0001, "msg_id": self.msg_counter}, self._pending_rep

        fake = FakeTransport()
        with HC.Rk1828HostClient(fake, session_id=0x524B0001) as client:
            client.load_model(self.mn_rknn.read_bytes(), self.mn_weight.read_bytes())

        self.assertEqual(
            sent_ops,
            [
                (HC.OP_CONTEXT_INIT, None),
                (HC.OP_LOAD_NETWORK, None),
                (HC.OP_SETUP_MODEL_MEMORY, None),
                (HC.OP_IOCTL, HC.IOCTL_CMD_IO_ATTR),
                (HC.OP_IOCTL, HC.IOCTL_CMD_INTERNAL_MEM),
                (HC.OP_MEM_SYNC, None),
                (HC.OP_MEM_SYNC, None),
                (HC.OP_MEM_SYNC, None),
                (HC.OP_NETWORK_INIT, None),
                (HC.OP_DEINIT, None),
                (-1, None),
            ],
        )


if __name__ == "__main__":
    unittest.main()
