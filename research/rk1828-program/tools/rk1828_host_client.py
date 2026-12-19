#!/usr/bin/env python3
"""Minimal standalone RK1828 host runtime client over /dev/pcie-rkep-*.

Replaces vendor `librknn3_api.so` and `rknn3_transfer_proxy` without depending on any
replay capture files. Speaks the 4-layer host-to-card protocol specified in
`specs/host-runtime-protocol.md`:

  Layer 1: `/dev/pcie-rkep-0000:02:00.0` minimal ioctl + BAR0 mmap + 3 x 256 KiB DMA ring
  Layer 2: `BAR0 + 0x59000 + vid*0x1000` ring descriptors, `msg_base (+0x400)` control
           messages (`type = 1, 2, 3`), PCIe config-space `0xe10 + 0xe20` ELBI doorbell
           handshake before `PCIE_EP_RAISE_IRQ_USER(0)`, and hardware-synchronized
           `cc_cmp_pcie_task_destroy` barrier (`ring_base + 1: 1 -> 0`)
  Layer 3: Outer 256-byte `SEND` framing (`0x000caffe`, `0xbbb1baac == ~"SEND"`,
           multi-slot 256 KiB chunking/reassembly) + inner 128-byte RPC envelope
           (`0x05019d62`, `0x01352891`, `ctx_handle`, `rpc_seq`, `opcode`)
  Layer 4: `.rknn` (`RKNX` header + `NNRV` command stream) / `.weight` (`RKNX-W`)
           container loading, IO attribute discovery, device memory management,
           execution, output readback, and clean teardown.
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import dataclasses
import fcntl
import hashlib
import json
import math
import mmap
import os
import signal
import struct
import sys
import time
from pathlib import Path

DEFAULT_DEV = "/dev/pcie-rkep-0000:02:00.0"
DEFAULT_CLIENT_MUTEX = "/tmp/rk1828-host-client.lock"
BAR0_MAP_BYTES = 0x400000
RING_SLOT_BYTES = 0x40000          # 262,144 B per coherent ring slot
FIRST_SLICE_MAX = RING_SLOT_BYTES - 0x100  # 0x3ff00 B body in first SEND slot

def is_initialized_ring_header(bar0_buf, ring_base: int) -> bool:
    """Return True iff BAR0 `ring_base` holds a host-initialized task ring header.

    Firmware `subsoc_os` does not zero `BAR0 + 0x59000..0x60fff` at boot; unused `vid`
    pages retain boot DDR bytes (e.g. ASCII strings at `vid=2` or RISC-V instructions
    starting with byte `0x01` at `vid=7`). A page has been initialized as a task ring
    on the current boot iff `(n_send, n_recv)` are in `1..7` and `(send_buf_size,
    recv_buf_size)` both equal `RING_SLOT_BYTES` (`0x40000`).
    """
    n_send, n_recv, send_sz, recv_sz = struct.unpack_from("<IIQQ", bar0_buf, ring_base + 0x08)
    return (
        1 <= n_send <= 7
        and 1 <= n_recv <= 7
        and send_sz == RING_SLOT_BYTES
        and recv_sz == RING_SLOT_BYTES
    )
MEM_CHUNK_MAX = 0x200000           # 2 MiB max payload per outbound MSG_MEM(TO_DEVICE) RPC
MEM_READ_CHUNK_MAX = 0x180000      # 1.5 MiB (<= 7 x 256 KiB recv slots) per MSG_MEM(FROM_DEVICE) RPC

SEND_MAGIC = b"SEND"
SEND_HDR_MAGIC = 0x000CAFFE
SEND_REC_MAGIC = 0xBBB1BAAC        # ~0x444e4553 (~u32("SEND"))

RPC_MAGIC = 0x05019D62
RPC_VERSION = 0x01352891
PROTO_FINGERPRINT = bytes.fromhex("a2ee7986fc0801d14ecb8ad42c2ed9fa")
CLIENT_VERSION_BYTES = b"librknn3_api version: 1.2.0 (rk1828_host_client)\x00"

OP_CONTEXT_INIT = 0x00
OP_DEINIT = 0x02
OP_LOAD_NETWORK = 0x06
OP_SETUP_MODEL_MEMORY = 0x08
OP_NETWORK_INIT = 0x0A
OP_RUN = 0x0F
OP_IOCTL = 0x11
OP_MEM_CREATE = 0x20
OP_MEM_DESTROY = 0x22
OP_MEM_SYNC = 0x24

IOCTL_CMD_IO_ATTR = 0x00
IOCTL_CMD_INTERNAL_MEM = 0x04

MEM_SYNC_TO_DEVICE = 1
MEM_SYNC_FROM_DEVICE = 2


def _ioc(direction: int, ioc_type: str, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord(ioc_type) << 8) | nr


PCIE_EP_SET_MMAP_RESOURCE = _ioc(1, "P", 0x06, 4)                  # 0x40045006
PCIE_EP_REQUEST_VIRTUAL_ID = _ioc(2, "P", 0x10, 4)                 # 0x80045010
PCIE_EP_RELEASE_VIRTUAL_ID = _ioc(1, "P", 0x11, 4)                 # 0x40045011
PCIE_EP_RAISE_IRQ_USER = _ioc(1, "P", 0x12, 4)                     # 0x40045012
PCIE_EP_OBJ_INFO_SYNC = _ioc(1, "P", 0x14, 4)                      # 0x40045014
PCIE_EP_DMA_XFER_BLOCK = _ioc(1, "P", 0x20, 32)                    # 0x40205020
PCIE_EP_CONTINUOUS_BUFFER_ALLOC = _ioc(3, "P", 0x30, 16)           # 0xc0105030
PCIE_EP_CONTINUOUS_BUFFER_FREE = _ioc(1, "P", 0x31, 16)            # 0x40105031
SET_MMAP_RESOURCE_CONTINUOUS_BUFFER = _ioc(1, "P", 0x32, 16)       # 0x40105032


@dataclasses.dataclass(frozen=True)
class CoreInternalMem:
    core_index: int
    cmd_mem_handle: int
    cmd_mem_size: int
    weight_mem_handle: int
    weight_mem_size: int


@dataclasses.dataclass(frozen=True)
class TensorAttr:
    index: int
    name: str
    n_dims: int
    shape: tuple[int, ...]
    aligned_size: int
    n_stride: int
    stride: tuple[int, ...]
    core_id: int
    layout: int       # wire layout: 0=UNDEFINED, 1=NCHW, 2=NHWC, 3=NC1HWC2
    wire_dtype: int   # wire dtype:  0=FP32, 1=FP16, 2=INT8, 3=UINT8
    qnt_type: int
    scale: float
    zero_point: int


_SESSION_SEQ = 0


def validate_session_id(session_id: int) -> int:
    """Validate that `session_id` is a non-negative signed 32-bit integer (`0..0x7fffffff`).

    Firmware `TransferServer::send` (`0x5401d0026: lw s4, 0(s1); 0x5401d0042: bltz s4, 0x1ac`)
    treats `session_id` as signed `int32_t` and drops outbound replies when bit 31 is set.
    """
    if not isinstance(session_id, int) or not (0 <= session_id <= 0x7FFFFFFF):
        raise ValueError(
            f"session_id {session_id!r} must be in signed positive int32 range [0, 0x7fffffff] "
            "(firmware 0x5401d0042 rejects bit 31 == 1)"
        )
    return session_id


def next_unique_session_id() -> int:
    """Generate a unique positive 31-bit `session_id` in `[0x10000000, 0x1fffffff]`.

    Satisfies both firmware constraints:
      1. Bit 31 == 0 (`0 <= session_id <= 0x7fffffff`), required by `TransferServer::send`
         (`0x5401d0026: lw s4, 0(s1); 0x5401d0042: bltz s4, 0x1ac`).
      2. Distinct across rapid back-to-back subprocesses and multi-cycle runs, avoiding
         firmware `0x5401c9cd6`'s 500 ms delayed `MSG_FINISH` cleanup by `session_id`.
    """
    global _SESSION_SEQ
    _SESSION_SEQ = (_SESSION_SEQ + 1) & 0xFF
    pid_part = (os.getpid() & 0xFFF) << 16
    time_part = ((time.monotonic_ns() // 1_000_000) & 0xFF) << 8
    val = 0x10000000 | pid_part | time_part | _SESSION_SEQ
    return validate_session_id(val & 0x7FFFFFFF)


def fnv1a64_custom(data: bytes) -> int:
    """Vendor `rknn3_model_test` custom-seed 64-bit FNV-1a checksum."""
    h = 0x14650FB0739D0383
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def split_rknn_container(rknn_bytes: bytes) -> tuple[bytes, bytes]:
    """Split `.rknn` container into (`RKNX` header slice, `NNRV` command stream)."""
    if len(rknn_bytes) < 0x50 or rknn_bytes[:4] != b"RKNX":
        raise ValueError("invalid .rknn container: missing RKNX magic")
    hdr_len = struct.unpack_from("<Q", rknn_bytes, 0x40)[0]
    if hdr_len < 0x50 or hdr_len > len(rknn_bytes):
        raise ValueError(f"invalid .rknn hdr_len=0x{hdr_len:x} for file size 0x{len(rknn_bytes):x}")
    cmd_bytes = rknn_bytes[hdr_len:]
    if len(cmd_bytes) < 4 or cmd_bytes[:4] != b"NNRV":
        raise ValueError(f"expected NNRV magic at offset 0x{hdr_len:x}, got {cmd_bytes[:4]!r}")
    return rknn_bytes[:hdr_len], cmd_bytes


def validate_weight_container(weight_bytes: bytes) -> None:
    if len(weight_bytes) < 8 or weight_bytes[:6] != b"RKNX-W":
        raise ValueError("invalid .weight container: missing RKNX-W magic")

def read_rknx_npu_core_number(rknn_bytes: bytes) -> int | None:
    """Pure-Python FlatBuffers reader for `Header(0x50).hardware_description.npu_core_number`."""
    if len(rknn_bytes) < 0x60 or rknn_bytes[:4] != b"RKNX":
        return None
    try:
        base = 0x50
        root = base + struct.unpack_from("<I", rknn_bytes, base)[0]
        vt = root - struct.unpack_from("<i", rknn_bytes, root)[0]
        vt_len = struct.unpack_from("<H", rknn_bytes, vt)[0]
        if 14 >= vt_len:
            return None
        hd_foff = struct.unpack_from("<H", rknn_bytes, vt + 14)[0]
        if not hd_foff:
            return None
        hd_pos = root + hd_foff
        hd_tab = hd_pos + struct.unpack_from("<I", rknn_bytes, hd_pos)[0]
        hd_vt = hd_tab - struct.unpack_from("<i", rknn_bytes, hd_tab)[0]
        hd_vt_len = struct.unpack_from("<H", rknn_bytes, hd_vt)[0]
        if 8 >= hd_vt_len:
            return 0
        npu_off = struct.unpack_from("<H", rknn_bytes, hd_vt + 8)[0]
        return struct.unpack_from("<I", rknn_bytes, hd_tab + npu_off)[0] if npu_off else 0
    except struct.error:
        return None


def validate_core_mask(core_mask: int, expected_cores: int | None = None) -> None:
    """Enforce vendor `rknn3_model_init` (`0x8af14..0x8af2d`, `0x8b37f..0x8b3ac`) `core_mask` rules.

    1. `core_mask` must be non-zero within RK1828 8-core range (`0x01..0xFF`).
    2. Set bits must form a contiguous run (`(shifted & (shifted + 1)) == 0`).
    3. `popcount(core_mask)` must equal the compiled `npu_core_number` when known (`> 0`).
    """
    if core_mask <= 0 or (core_mask & ~0xFF) != 0:
        raise ValueError(f"invalid core_mask=0x{core_mask:x} (must be in 0x01..0xff)")
    lsb = core_mask & -core_mask
    shifted = core_mask // lsb
    if (shifted & (shifted + 1)) != 0:
        raise ValueError(
            f"core_mask 0x{core_mask:02x} is not contiguous; set bits must be consecutive"
        )
    if expected_cores is not None and expected_cores > 0:
        n_bits = core_mask.bit_count()
        if n_bits != expected_cores:
            raise ValueError(
                f"core_mask 0x{core_mask:02x} popcount ({n_bits}) does not match container npu_core_number ({expected_cores})"
            )



def parse_npy_bytes(npy_bytes: bytes) -> tuple[str, tuple[int, ...], bool, bytes]:
    """Pure-Python `.npy` v1.0 / v2.0 parser (zero numpy dependency)."""
    if len(npy_bytes) < 10 or npy_bytes[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy file")
    major, minor = npy_bytes[6], npy_bytes[7]
    if major == 1:
        hdr_len = struct.unpack_from("<H", npy_bytes, 8)[0]
        hdr_off = 10
    elif major in (2, 3):
        hdr_len = struct.unpack_from("<I", npy_bytes, 8)[0]
        hdr_off = 12
    else:
        raise ValueError(f"unsupported .npy version {major}.{minor}")
    if hdr_off + hdr_len > len(npy_bytes):
        raise ValueError("truncated .npy header")
    hdr_str = npy_bytes[hdr_off : hdr_off + hdr_len].decode("latin1").strip()
    meta = ast.literal_eval(hdr_str)
    if not isinstance(meta, dict):
        raise ValueError("malformed .npy header dictionary")
    descr = str(meta["descr"])
    fortran_order = bool(meta["fortran_order"])
    shape = tuple(int(x) for x in meta["shape"])
    if fortran_order:
        raise ValueError("Fortran-order .npy inputs are not supported")
    payload = npy_bytes[hdr_off + hdr_len :]
    return descr, shape, fortran_order, payload


def _transpose_4d_u8_0231(src: bytes, d0: int, d1: int, d2: int, d3: int) -> bytes:
    """Pure-Python `(d0, d1, d2, d3) -> (d0, d2, d3, d1)` uint8 transpose.

    Matches `rknn3_model_test.cpp` `convert_uint8_NCHW_to_NHWC` (`batch=shape[0],
    channel=shape[1], h=shape[2], w=shape[3]`) byte-for-byte.
    """
    expected = d0 * d1 * d2 * d3
    if len(src) != expected:
        raise ValueError(f"uint8 4D payload length {len(src)} != {expected}")
    out = bytearray(expected)
    hw = d2 * d3
    chw = d1 * hw
    dst_pos = 0
    for b in range(d0):
        b_off = b * chw
        for hw_idx in range(hw):
            out[dst_pos : dst_pos + d1] = src[b_off + hw_idx : b_off + chw : hw]
            dst_pos += d1
    return bytes(out)


def tensor_logical_bytes(attr: TensorAttr) -> int:
    """Compute logical byte count `prod(shape[:n_dims]) * itemsize(wire_dtype)`."""
    itemsize = {0: 4, 1: 2, 2: 1, 3: 1}.get(attr.wire_dtype)
    if itemsize is None:
        raise ValueError(f"unsupported wire_dtype={attr.wire_dtype} on tensor {attr.name!r}")
    dims = attr.shape[: attr.n_dims] if attr.n_dims > 0 else ()
    elems = math.prod(dims) if dims else 0
    return int(elems * itemsize)


def format_input_payload_bytes(
    payload: bytes,
    attr: TensorAttr,
    *,
    input_fill: int = 0,
    source_label: str = "<memory>",
) -> bytes:
    """Validate raw tensor payload size (`logical_bytes` or `aligned_size`) and pad tail."""
    logical_b = tensor_logical_bytes(attr)
    valid_sizes = {attr.aligned_size}
    if logical_b > 0:
        valid_sizes.add(logical_b)
    if len(payload) not in valid_sizes:
        raise ValueError(
            f"input {source_label} size mismatch for tensor {attr.name!r}: "
            f"got {len(payload)} B, expected {sorted(valid_sizes)} B"
        )
    if len(payload) < attr.aligned_size:
        fill_byte = bytes([input_fill & 0xFF])
        payload = payload + fill_byte * (attr.aligned_size - len(payload))
    return payload


def prepare_input_tensor_bytes(
    path: Path,
    attr: TensorAttr,
    *,
    input_fill: int = 0,
    npy_layout: str = "nchw",
) -> bytes:
    """Load `.bin` or `.npy` file, validate exact size, and format into `attr.aligned_size` bytes."""
    raw_file = path.read_bytes()
    if path.suffix.lower() == ".npy":
        descr, shape, _, payload = parse_npy_bytes(raw_file)
        if (
            npy_layout == "nchw"
            and descr in ("|u1", "u1", "<u1")
            and len(shape) == 4
            and attr.layout == 2       # NHWC
            and attr.wire_dtype == 3   # UINT8
        ):
            payload = _transpose_4d_u8_0231(payload, shape[0], shape[1], shape[2], shape[3])
    else:
        payload = raw_file
    return format_input_payload_bytes(
        payload, attr, input_fill=input_fill, source_label=str(path)
    )


def build_send_header(session_id: int, msg_id: int, total_len: int) -> bytes:
    validate_session_id(session_id)
    first_slice = min(total_len, FIRST_SLICE_MAX)
    hdr = bytearray(0x100)
    hdr[0x00:0x04] = SEND_MAGIC
    struct.pack_into("<I", hdr, 0x04, session_id & 0xFFFFFFFF)
    struct.pack_into("<I", hdr, 0x08, SEND_HDR_MAGIC)
    struct.pack_into("<I", hdr, 0x0C, total_len)
    struct.pack_into("<I", hdr, 0x10, 0)
    struct.pack_into("<I", hdr, 0x14, SEND_REC_MAGIC)
    struct.pack_into("<Q", hdr, 0x18, msg_id & 0xFFFFFFFFFFFFFFFF)
    struct.pack_into("<I", hdr, 0x20, 0)
    struct.pack_into("<I", hdr, 0x24, first_slice)
    return bytes(hdr)


def build_send_chunks(session_id: int, msg_id: int, body: bytes) -> list[bytes]:
    """Frame an RPC `body` (or empty `b""` for `MSG_FINISH`) into <=256 KiB DMA chunks."""
    total_len = len(body)
    hdr = build_send_header(session_id, msg_id, total_len)
    if total_len == 0:
        return [hdr]
    first = hdr + body[:FIRST_SLICE_MAX]
    chunks = [first]
    pos = FIRST_SLICE_MAX
    while pos < total_len:
        chunks.append(body[pos : pos + RING_SLOT_BYTES])
        pos += RING_SLOT_BYTES
    return chunks


def parse_send_header(frame_prefix: bytes) -> dict:
    if len(frame_prefix) < 0x100 or frame_prefix[:4] != SEND_MAGIC:
        raise ValueError(f"invalid SEND frame magic: {frame_prefix[:16].hex()}")
    session_id, magic, total_len, checksum, rec_magic, msg_id, flags, slice_len = struct.unpack_from(
        "<IIIIIQII", frame_prefix, 0x04
    )
    if magic != SEND_HDR_MAGIC or rec_magic != SEND_REC_MAGIC:
        raise ValueError(f"invalid SEND header magics: 0x{magic:x} / 0x{rec_magic:x}")
    return {
        "session_id": session_id,
        "magic": magic,
        "total_len": total_len,
        "checksum": checksum,
        "rec_magic": rec_magic,
        "msg_id": msg_id,
        "flags": flags,
        "slice_len": slice_len,
    }


def build_rpc_envelope(opcode: int, rpc_seq: int, ctx_handle: int, total_len: int) -> bytearray:
    if total_len < 0x80:
        raise ValueError(f"RPC total_len must be >= 0x80, got 0x{total_len:x}")
    buf = bytearray(total_len)
    struct.pack_into("<I", buf, 0x00, RPC_MAGIC)
    struct.pack_into("<I", buf, 0x04, RPC_VERSION)
    struct.pack_into("<Q", buf, 0x08, ctx_handle & 0xFFFFFFFFFFFFFFFF)
    struct.pack_into("<I", buf, 0x24, rpc_seq & 0xFFFFFFFF)
    struct.pack_into("<I", buf, 0x30, RPC_VERSION)
    struct.pack_into("<I", buf, 0x34, opcode & 0xFFFFFFFF)
    struct.pack_into("<Q", buf, 0x38, total_len)
    return buf


def build_msg_context_init(rpc_seq: int) -> bytes:
    buf = build_rpc_envelope(OP_CONTEXT_INIT, rpc_seq, 0xFFFFFFFFFFFFFFFF, 0x100)
    buf[0x80:0x90] = PROTO_FINGERPRINT
    ver = CLIENT_VERSION_BYTES[:0x70]
    buf[0x90 : 0x90 + len(ver)] = ver
    return bytes(buf)


def build_msg_load_network(rpc_seq: int, ctx_handle: int, rknn_header: bytes) -> bytes:
    hdr_len = len(rknn_header)
    total_len = 0xFF + hdr_len  # 0xd0 header prefix + hdr_len + 0x2f trailing pad
    buf = build_rpc_envelope(OP_LOAD_NETWORK, rpc_seq, ctx_handle, total_len)
    struct.pack_into("<I", buf, 0xC0, hdr_len)
    buf[0xD0 : 0xD0 + hdr_len] = rknn_header
    return bytes(buf)


def build_msg_setup_model_memory(
    rpc_seq: int,
    ctx_handle: int,
    *,
    core_mask: int = 0x1,
    priority: int = 0,
    run_timeout: int = 0,
) -> bytes:
    buf = build_rpc_envelope(OP_SETUP_MODEL_MEMORY, rpc_seq, ctx_handle, 0xC0)
    struct.pack_into("<iII", buf, 0x80, priority, run_timeout, core_mask)
    buf[0x8F] = 1
    buf[0x90] = 0
    return bytes(buf)


def build_msg_ioctl(rpc_seq: int, ctx_handle: int, cmd: int) -> bytes:
    buf = build_rpc_envelope(OP_IOCTL, rpc_seq, ctx_handle, 0xC0)
    struct.pack_into("<I", buf, 0x80, cmd)
    return bytes(buf)


def parse_ioctl_internal_mem(rep_body: bytes) -> list[CoreInternalMem]:
    if len(rep_body) < 0xC0:
        raise ValueError(f"short INTERNAL_MEM reply: {len(rep_body)} B")
    status = struct.unpack_from("<i", rep_body, 0x80)[0]
    if status != 0:
        raise RuntimeError(f"MSG_IOCTL(INTERNAL_MEM) failed with status={status}")
    n_cores = struct.unpack_from("<I", rep_body, 0x90)[0]
    if n_cores == 0 or 0x9C + n_cores * 0x80 > len(rep_body) + 0x60:
        raise ValueError(f"unexpected INTERNAL_MEM n_cores={n_cores}")
    cores: list[CoreInternalMem] = []
    for c in range(n_cores):
        base = 0x9C + c * 0x80
        cmd_h, cmd_sz, wt_h, wt_sz = struct.unpack_from("<QQQQ", rep_body, base)
        cores.append(CoreInternalMem(c, cmd_h, cmd_sz, wt_h, wt_sz))
    return cores


def _parse_single_io_attr(rep_body: bytes, entry_off: int, fallback_index: int) -> TensorAttr:
    """Decode `#pragma pack(1)` 0x200-byte tensor attr entry produced by `0x5401c6f60`."""
    idx = struct.unpack_from("<I", rep_body, entry_off + 0x000)[0]
    raw_name = rep_body[entry_off + 0x004 : entry_off + 0x104]
    nul = raw_name.find(b"\x00")
    name = (raw_name[:nul] if nul >= 0 else raw_name).decode("utf-8", errors="replace")
    n_dims = rep_body[entry_off + 0x104]
    if n_dims > 16:
        raise ValueError(f"implausible n_dims={n_dims} for tensor {name!r}")
    dims_all = struct.unpack_from("<16I", rep_body, entry_off + 0x105)
    aligned_size = struct.unpack_from("<Q", rep_body, entry_off + 0x145)[0]
    n_stride = struct.unpack_from("<I", rep_body, entry_off + 0x14D)[0]
    if n_stride > 16:
        raise ValueError(f"implausible n_stride={n_stride} for tensor {name!r}")
    strides_all = struct.unpack_from("<16I", rep_body, entry_off + 0x151)
    core_id = struct.unpack_from("<i", rep_body, entry_off + 0x199)[0]
    layout = rep_body[entry_off + 0x19D]
    wire_dtype = rep_body[entry_off + 0x19E]
    qnt_type = rep_body[entry_off + 0x19F]
    scale, zero_point = struct.unpack_from("<fi", rep_body, entry_off + 0x1A0)
    return TensorAttr(
        index=idx if idx != 0 else fallback_index,
        name=name,
        n_dims=n_dims,
        shape=tuple(dims_all[:n_dims]),
        aligned_size=aligned_size,
        n_stride=n_stride,
        stride=tuple(strides_all[:n_stride]),
        core_id=core_id,
        layout=layout,
        wire_dtype=wire_dtype,
        qnt_type=qnt_type,
        scale=scale,
        zero_point=zero_point,
    )


def parse_ioctl_io_attr(rep_body: bytes) -> tuple[list[TensorAttr], list[TensorAttr]]:
    if len(rep_body) < 0x40100:
        raise ValueError(f"short IO_ATTR reply body: 0x{len(rep_body):x} < 0x40100")
    status = struct.unpack_from("<i", rep_body, 0x80)[0]
    if status != 0:
        raise RuntimeError(f"MSG_IOCTL(IO_ATTR) failed with status={status}")
    n_inputs, n_outputs = struct.unpack_from("<II", rep_body, 0x94)
    if n_inputs > 256 or n_outputs > 256:
        raise ValueError(f"implausible IO counts n_in={n_inputs} n_out={n_outputs}")
    inputs = [_parse_single_io_attr(rep_body, 0xA4 + i * 0x200, i) for i in range(n_inputs)]
    outputs = [_parse_single_io_attr(rep_body, 0x200A4 + j * 0x200, j) for j in range(n_outputs)]
    return inputs, outputs


def build_msg_mem_write(
    rpc_seq: int,
    ctx_handle: int,
    dev_mem_handle: int,
    payload: bytes,
    *,
    dst_offset: int = 0,
    host_tag: int = 0,
) -> bytes:
    chunk_len = len(payload)
    buf = build_rpc_envelope(OP_MEM_SYNC, rpc_seq, ctx_handle, 0x100 + chunk_len)
    struct.pack_into("<QQ", buf, 0x80, host_tag, dev_mem_handle)
    struct.pack_into("<QQI", buf, 0xA0, chunk_len, dst_offset, MEM_SYNC_TO_DEVICE)
    buf[0x100 : 0x100 + chunk_len] = payload
    return bytes(buf)


def build_msg_mem_read(
    rpc_seq: int,
    ctx_handle: int,
    dev_mem_handle: int,
    chunk_len: int,
    *,
    src_offset: int = 0,
    host_tag: int = 0,
) -> bytes:
    buf = build_rpc_envelope(OP_MEM_SYNC, rpc_seq, ctx_handle, 0x100)
    struct.pack_into("<QQ", buf, 0x80, host_tag, dev_mem_handle)
    struct.pack_into("<QQI", buf, 0xA0, chunk_len, src_offset, MEM_SYNC_FROM_DEVICE)
    return bytes(buf)


def build_msg_network_init(rpc_seq: int, ctx_handle: int) -> bytes:
    return bytes(build_rpc_envelope(OP_NETWORK_INIT, rpc_seq, ctx_handle, 0x80))


def build_msg_mem_create(
    rpc_seq: int,
    ctx_handle: int,
    aligned_size: int,
    *,
    host_tag: int = 1,
    flags: int = 1,
    core_id: int = 0,
) -> bytes:
    buf = build_rpc_envelope(OP_MEM_CREATE, rpc_seq, ctx_handle, 0xC0)
    struct.pack_into("<QQIi", buf, 0x80, aligned_size, host_tag, flags, core_id)
    return bytes(buf)


def build_msg_mem_destroy(rpc_seq: int, ctx_handle: int, dev_mem_handle: int) -> bytes:
    buf = build_rpc_envelope(OP_MEM_DESTROY, rpc_seq, ctx_handle, 0x100)
    struct.pack_into("<Q", buf, 0x80, dev_mem_handle)
    return bytes(buf)


def build_msg_run(
    rpc_seq: int,
    ctx_handle: int,
    in_handles: list[int],
    out_handles: list[int],
    *,
    in_sizes: list[int] | None = None,
    shape_id: int = 0,
) -> bytes:
    """Build `OP_RUN` (`0x0f`) RPC body (`librknn3_api.so` `rknn3_run` `0x7e41e..0x7e585`)."""
    n_in = len(in_handles)
    n_out = len(out_handles)
    if in_sizes is not None and len(in_sizes) != n_in:
        raise ValueError(f"in_sizes length {len(in_sizes)} != n_in {n_in}")
    tail_end = 0xA0 + 8 * (n_in + n_out) + 4 * n_in
    total_len = max(0xBF + 8 * (n_in + n_out), tail_end)
    buf = build_rpc_envelope(OP_RUN, rpc_seq, ctx_handle, total_len)
    struct.pack_into("<QIIi", buf, 0x80, 0, n_in, n_out, shape_id)
    for k, h in enumerate(in_handles + out_handles):
        struct.pack_into("<Q", buf, 0xA0 + 8 * k, h)
    if in_sizes is not None and n_in > 0:
        running = 0
        base = 0xA0 + 8 * (n_in + n_out)
        for i, sz in enumerate(in_sizes):
            struct.pack_into("<I", buf, base + 4 * i, running & 0xFFFFFFFF)
            running += int(sz)
    return bytes(buf)


def build_msg_deinit(rpc_seq: int, ctx_handle: int) -> bytes:
    return bytes(build_rpc_envelope(OP_DEINIT, rpc_seq, ctx_handle, 0x80))


def validate_ctrl_msg(mtype: int, payload: bytes) -> None:
    """Enforce control message invariants and Hard Rule 5 (forbid `service_id=2, cmd=2`)."""
    if mtype not in (1, 2, 3):
        raise ValueError(f"unsupported control message type={mtype}")
    if mtype in (1, 2):
        if payload:
            raise ValueError(f"control message type={mtype} expects empty payload, got {len(payload)} B")
        return
    if len(payload) != 12:
        raise ValueError(f"control message type=3 expects 12 B payload, got {len(payload)} B")
    service_id, cmd, target_vid = struct.unpack("<III", payload)
    if cmd == 2:
        raise PermissionError(
            "FORBIDDEN control message type=3 cmd=2 (MSG_DEINIT_SRV_SERVER / cc_cmp_pcie_deinit "
            "shuts down card PCIe subsystem; Hard Rule 5)"
        )
    if service_id != 2 or cmd != 1:
        raise ValueError(f"unsupported type=3 payload service_id={service_id} cmd={cmd}")
    if not (0 <= target_vid <= 7):
        raise ValueError(f"unsupported type=3 target_vid={target_vid} (expected 0..7)")


class SimMmapBuffer(bytearray):
    """Writable buffer implementing `mmap`-compatible `.close()` and `ctypes.from_buffer`."""

    def __init__(self, size: int) -> None:
        super().__init__(size)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class OsDeviceBackend:
    """Live `/dev/pcie-rkep-*` OS syscall backend."""

    is_live_os = True

    def open_dev(self, dev_path: str) -> int:
        return os.open(dev_path, os.O_RDWR)

    def close_dev(self, fd: int) -> None:
        os.close(fd)

    def ioctl(self, fd: int, cmd: int, buf: ctypes.Array) -> None:
        fcntl.ioctl(fd, cmd, buf, True)

    def cfg_read_u32(self, fd: int, off: int) -> int:
        os.lseek(fd, off, os.SEEK_SET)
        raw = os.read(fd, 4)
        if len(raw) != 4:
            raise RuntimeError(f"short PCI config read at 0x{off:x}")
        return struct.unpack("<I", raw)[0]

    def cfg_write_u32(self, fd: int, off: int, val: int) -> None:
        os.lseek(fd, off, os.SEEK_SET)
        n = os.write(fd, struct.pack("<I", val & 0xFFFFFFFF))
        if n != 4:
            raise RuntimeError(f"short PCI config write at 0x{off:x}")

    def mmap_region(self, fd: int, size: int):
        return mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    def on_send_doorbell(self, send_ring_off: int) -> None:
        pass

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class SimulatedRkepBackend:
    """Offline firmware + `/dev/pcie-rkep-*` simulator for Stage B3 dry-run & invariant tests."""

    is_live_os = False

    def __init__(
        self,
        *,
        assigned_vid: int = 1,
        resident_vid1: bool = False,
        initial_card_msg_id: int = 0,
        send0_ep_phy: int = 0x540D5CFC0,
        simulate_destroy_timeout: bool = False,
        reply_responder=None,
    ) -> None:
        self.assigned_vid = assigned_vid
        self.card_msg_id = initial_card_msg_id
        self.send0_ep_phy = send0_ep_phy
        self.simulate_destroy_timeout = simulate_destroy_timeout
        self.reply_responder = reply_responder

        self.fd_open = False
        self.obj_info_synced = resident_vid1
        self.current_mmap_res: int | None = None
        self.current_cont_addr: int | None = None
        self.next_dma_addr = 0xFFFC0000
        self.bar0 = SimMmapBuffer(BAR0_MAP_BYTES)
        struct.pack_into("<IIHH", self.bar0, 0x58000, 0x524B4550, 2, 3, 0x20)
        if resident_vid1:
            self.bar0[0x5A000] = 1
            self.bar0[0x5A001] = 0
            struct.pack_into("<IIQQ", self.bar0, 0x5A008, 7, 7, RING_SLOT_BYTES, RING_SLOT_BYTES)

        self.cfg_space: dict[int, int] = {0xE10: 0, 0xE20: 0}
        self.coherent_bufs: dict[int, SimMmapBuffer] = {}
        self.active_nn_vid: int = 1 if resident_vid1 else 0
        self.ep_staging = bytearray()
        self.pending_in_frame = bytearray()
        self.pending_in_needed: int | None = None
        self.ep_send_seq: int = 0
        self.reverse_recv_slot_order: bool = False
        self.ignore_first_service_bind: bool = False
        self.ignore_service_binds_count: int = 0

        self.events: list[tuple] = []
        self.ioctl_log: list[dict] = []
        self.cfg_writes: list[tuple[int, int]] = []
        self.ctrl_msgs: list[dict] = []
        self.dma_chunks: list[bytes] = []
        self.assembled_requests: list[tuple[dict, bytes]] = []

    def open_dev(self, dev_path: str) -> int:
        self.fd_open = True
        self.events.append(("open", dev_path))
        return 42

    def close_dev(self, fd: int) -> None:
        assert fd == 42 and self.fd_open
        self.fd_open = False
        self.events.append(("close", fd))

    def cfg_read_u32(self, fd: int, off: int) -> int:
        assert fd == 42 and self.fd_open
        return self.cfg_space.get(off, 0)

    def cfg_write_u32(self, fd: int, off: int, val: int) -> None:
        assert fd == 42 and self.fd_open
        v = val & 0xFFFFFFFF
        self.cfg_space[off] = v
        self.cfg_writes.append((off, v))
        self.events.append(("cfg_write", off, v))

    def mmap_region(self, fd: int, size: int):
        assert fd == 42 and self.fd_open
        if self.current_mmap_res == 1:
            assert size == BAR0_MAP_BYTES
            self.events.append(("mmap_bar0", size))
            return self.bar0
        if self.current_mmap_res == 9 and self.current_cont_addr is not None:
            buf = self.coherent_bufs[self.current_cont_addr]
            assert len(buf) == size
            self.events.append(("mmap_coherent", self.current_cont_addr, size))
            return buf
        raise RuntimeError(f"unexpected mmap resource={self.current_mmap_res}")

    def ioctl(self, fd: int, cmd: int, buf: ctypes.Array) -> None:
        assert fd == 42 and self.fd_open
        raw_in = bytes(buf.raw)
        if cmd == PCIE_EP_SET_MMAP_RESOURCE:
            res_id = struct.unpack("<i", raw_in[:4])[0]
            self.current_mmap_res = res_id
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "res_id": res_id})
            self.events.append(("ioctl_set_res", res_id))
        elif cmd == PCIE_EP_REQUEST_VIRTUAL_ID:
            struct.pack_into("<i", buf, 0, self.assigned_vid)
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "vid": self.assigned_vid})
            self.events.append(("ioctl_req_vid", self.assigned_vid))
        elif cmd == PCIE_EP_RELEASE_VIRTUAL_ID:
            vid = struct.unpack("<i", raw_in[:4])[0]
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "vid": vid})
            self.events.append(("ioctl_rel_vid", vid))
        elif cmd == PCIE_EP_CONTINUOUS_BUFFER_ALLOC:
            _, sz = struct.unpack("<QI4x", raw_in)
            addr = self.next_dma_addr
            self.next_dma_addr -= sz
            self.coherent_bufs[addr] = SimMmapBuffer(sz)
            struct.pack_into("<QI4x", buf, 0, addr, sz)
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "dma_addr": addr, "alloc_size": sz})
            self.events.append(("ioctl_alloc", addr, sz))
        elif cmd == SET_MMAP_RESOURCE_CONTINUOUS_BUFFER:
            addr, sz = struct.unpack("<QI4x", raw_in)
            assert addr in self.coherent_bufs
            self.current_mmap_res = 9
            self.current_cont_addr = addr
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "dma_addr": addr, "map_size": sz})
            self.events.append(("ioctl_set_cont", addr, sz))
        elif cmd == PCIE_EP_CONTINUOUS_BUFFER_FREE:
            addr, sz = struct.unpack("<QI4x", raw_in)
            b = self.coherent_bufs.pop(addr)
            assert b.closed, "coherent mmap must be closed before CONTINUOUS_BUFFER_FREE"
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "dma_addr": addr, "free_size": sz})
            self.events.append(("ioctl_free", addr, sz))
        elif cmd == PCIE_EP_OBJ_INFO_SYNC:
            self.obj_info_synced = True
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in)})
            self.events.append(("ioctl_obj_info_sync",))
        elif cmd == PCIE_EP_RAISE_IRQ_USER:
            assert self.obj_info_synced, (
                "PCIE_EP_OBJ_INFO_SYNC (0x40045014) MUST be called before RAISE_IRQ_USER on cold boot "
                "(pcie-rkep.c:1018 updates kernel pcie_rkep->obj_info from +0x0 to +0x58000)"
            )
            irq_idx = struct.unpack("<i", raw_in[:4])[0]
            assert irq_idx == 0
            self.ioctl_log.append({"cmd": cmd, "size": len(raw_in), "irq_idx": irq_idx})
            self.events.append(("ioctl_raise_irq", irq_idx))
            self._emulate_firmware_cc_msg()
        elif cmd == PCIE_EP_DMA_XFER_BLOCK:
            assert self.obj_info_synced, "PCIE_EP_OBJ_INFO_SYNC required before DMA_XFER_BLOCK"
            vir_id, chn, wr, flag, bus_paddr, local_paddr, sz = struct.unpack("<HBBIQQI4x", raw_in)
            assert (vir_id, chn, wr, flag) == (0, 1, 1, 0)
            assert bus_paddr == self.send0_ep_phy
            src = bytes(self.coherent_bufs[local_paddr][:sz])
            self.ep_staging = bytearray(src)
            self.dma_chunks.append(src)
            self.ioctl_log.append({
                "cmd": cmd,
                "size": len(raw_in),
                "vir_id": vir_id,
                "chn": chn,
                "wr": wr,
                "flag": flag,
                "bus_paddr": bus_paddr,
                "local_paddr": local_paddr,
                "xfer_size": sz,
            })
            self.events.append(("ioctl_dma_xfer", sz))
        else:
            raise RuntimeError(f"unsupported ioctl 0x{cmd:08x}")

    def _emulate_firmware_cc_msg(self) -> None:
        bitmap = self.cfg_space.get(0xE20, 0)
        if bitmap == 0:
            return
        for vid in range(1, 8):
            bit = 1 << vid
            if bitmap & bit:
                assert self.cfg_space.get(0xE10, 0) == vid, "0xe10 ELBI lock must equal vid"
                ring_base = 0x59000 + vid * 0x1000
                msg_base = ring_base + 0x400
                ready = self.bar0[msg_base + 0x0C]
                assert ready == 1, "msg_base + 0x0c must be 1 before doorbell"
                mtype, mvid, plen = struct.unpack_from("<III", self.bar0, msg_base)
                assert mvid == vid
                payload = bytes(self.bar0[msg_base + 0x0D : msg_base + 0x0D + plen])
                self.bar0[msg_base + 0x0C] = 0
                self.cfg_space[0xE20] &= ~bit
                self.cfg_space[0xE10] = 0
                rec = {"mtype": mtype, "vid": vid, "payload": payload}
                self.ctrl_msgs.append(rec)
                self.events.append(("fw_ctrl_msg", mtype, vid, payload))
                if mtype == 1:
                    assert self.bar0[ring_base + 0x00] == 1
                    n_send = struct.unpack_from("<I", self.bar0, ring_base + 0x08)[0]
                    n_recv = struct.unpack_from("<I", self.bar0, ring_base + 0x0C)[0]
                    for i in range(n_send):
                        off = ring_base + 0x20 + i * 0x40
                        struct.pack_into("<Q", self.bar0, off + 0x20, self.send0_ep_phy + i * RING_SLOT_BYTES)
                        struct.pack_into("<I", self.bar0, off + 0x28, RING_SLOT_BYTES)
                    for j in range(n_recv):
                        off = ring_base + 0x20 + (n_send + j) * 0x40
                        struct.pack_into("<Q", self.bar0, off + 0x20, 0x540E00000 + j * RING_SLOT_BYTES)
                        struct.pack_into("<I", self.bar0, off + 0x28, RING_SLOT_BYTES)
                    self.ep_send_seq = 0
                    self.bar0[ring_base + 0x01] = 1
                elif mtype == 3:
                    srv, scmd, target_vid = struct.unpack("<III", payload)
                    assert srv == 2 and scmd == 1
                    if self.ignore_first_service_bind:
                        self.ignore_first_service_bind = False
                    elif self.ignore_service_binds_count > 0:
                        self.ignore_service_binds_count -= 1
                    else:
                        self.active_nn_vid = target_vid
                elif mtype == 2:
                    assert self.bar0[ring_base + 0x01] == 1, "host must arm ring_base+1=1 before type=2"
                    assert self.active_nn_vid != vid, "NNService must be parked off vid before task_destroy"
                    if not self.simulate_destroy_timeout:
                        self.bar0[ring_base + 0x01] = 0

    def on_send_doorbell(self, send_ring_off: int) -> None:
        vid = self.active_nn_vid
        if vid <= 0:
            # Emulate early cold-boot window where NNService (service_id=2) had not registered yet
            return
        ring_base = 0x59000 + vid * 0x1000
        assert send_ring_off == ring_base + 0x20
        assert self.bar0[send_ring_off + 0x38] == 1
        sz = struct.unpack_from("<I", self.bar0, send_ring_off + 0x28)[0]
        chunk = bytes(self.ep_staging[:sz])
        self.bar0[send_ring_off + 0x38] = 0

        if self.pending_in_needed is None:
            hdr = parse_send_header(chunk[:0x100])
            self.pending_in_frame = bytearray(chunk)
            self.pending_in_needed = 0x100 + hdr["total_len"]
        else:
            self.pending_in_frame.extend(chunk)

        if len(self.pending_in_frame) >= self.pending_in_needed:
            full = bytes(self.pending_in_frame[: self.pending_in_needed])
            hdr = parse_send_header(full[:0x100])
            body = full[0x100:]
            self.pending_in_frame.clear()
            self.pending_in_needed = None
            self.assembled_requests.append((hdr, body))
            if hdr["total_len"] == 0:
                return
            if hdr["session_id"] & 0x80000000:
                return
            if self.reply_responder is not None:
                rep_body = self.reply_responder(hdr, body)
                rep_chunks = build_send_chunks(hdr["session_id"], self.card_msg_id, rep_body)
                self.card_msg_id += 1
                n_send = struct.unpack_from("<I", self.bar0, ring_base + 0x08)[0]
                n_recv = struct.unpack_from("<I", self.bar0, ring_base + 0x0C)[0]
                recv_ring = ring_base + 0x20 + n_send * 0x40
                assert len(rep_chunks) <= n_recv, "reply exceeds available recv slots"
                slot_indices = list(range(len(rep_chunks)))
                if self.reverse_recv_slot_order and len(slot_indices) > 1:
                    slot_indices = list(reversed(range(n_recv)))[: len(rep_chunks)]
                for sl_idx, rchunk in zip(slot_indices, rep_chunks):
                    roff = recv_ring + sl_idx * 0x40
                    rc_phy = struct.unpack_from("<Q", self.bar0, roff + 0x08)[0]
                    rbuf = self.coherent_bufs[rc_phy]
                    rbuf[: len(rchunk)] = rchunk
                    struct.pack_into("<I", self.bar0, roff + 0x10, len(rchunk))
                    struct.pack_into("<I", self.bar0, roff + 0x30, self.ep_send_seq & 0xFFFFFFFF)
                    self.ep_send_seq = (self.ep_send_seq + 1) & 0xFFFFFFFF
                    self.bar0[roff + 0x38] = 1

    def sleep(self, seconds: float) -> None:
        pass


class RkepTransport:
    """Layer 1 + Layer 2 `/dev/pcie-rkep-*` + `cc_cmp_pcie` ring transport."""

    def __init__(
        self,
        dev_path: str = DEFAULT_DEV,
        *,
        n_send: int = 1,
        n_recv: int = 7,
        hold_on_unconfirmed_destroy: bool = True,
        strict_exclusive: bool = False,
        mutex_path: str | None = None,
        backend: OsDeviceBackend | SimulatedRkepBackend | None = None,
    ) -> None:
        if n_send < 1 or n_recv < 2 or (n_send + n_recv) > 14:
            raise ValueError("require n_send >= 1, n_recv >= 2, n_send + n_recv <= 14")
        self.dev_path = dev_path
        self.n_send = n_send
        self.n_recv = n_recv
        self.hold_on_unconfirmed_destroy = hold_on_unconfirmed_destroy
        self.strict_exclusive = strict_exclusive
        self.backend = OsDeviceBackend() if backend is None else backend
        self.mutex_path = (
            DEFAULT_CLIENT_MUTEX
            if (mutex_path is None and self.backend.is_live_os)
            else mutex_path
        )

        self._mutex_fd: int = -1
        self.fd: int = -1
        self.bar0: mmap.mmap | None = None
        self.vid: int | None = None
        self.ring_base: int = 0
        self.msg_base: int = 0
        self.send_ring: int = 0
        self.recv_ring: int = 0
        self.send0_ep_phy: int = 0
        self.send_slots: list[dict] = []
        self.recv_slots: list[dict] = []
        self.send_seq: int = 0
        self.recv_seq: int = 0

        self._armed = False
        self._task_created = False
        self._destroy_confirmed = False

    def _w8(self, off: int, val: int) -> None:
        assert self.bar0 is not None
        self.bar0[off] = val & 0xFF

    def _r8(self, off: int) -> int:
        assert self.bar0 is not None
        return self.bar0[off]

    def _w32(self, off: int, val: int) -> None:
        assert self.bar0 is not None
        ctypes.c_uint32.from_buffer(self.bar0, off).value = val & 0xFFFFFFFF

    def _r32(self, off: int) -> int:
        assert self.bar0 is not None
        return ctypes.c_uint32.from_buffer(self.bar0, off).value

    def _w64(self, off: int, val: int) -> None:
        assert self.bar0 is not None
        ctypes.c_uint64.from_buffer(self.bar0, off).value = val & 0xFFFFFFFFFFFFFFFF

    def _r64(self, off: int) -> int:
        assert self.bar0 is not None
        return ctypes.c_uint64.from_buffer(self.bar0, off).value

    def _ioc_int(self, cmd: int, val: int = 0) -> int:
        buf = ctypes.create_string_buffer(struct.pack("<i", val), 4)
        self.backend.ioctl(self.fd, cmd, buf)
        return struct.unpack("<i", buf.raw[:4])[0]

    def _cfg_read_u32(self, off: int) -> int:
        return self.backend.cfg_read_u32(self.fd, off)

    def _cfg_write_u32(self, off: int, val: int) -> None:
        self.backend.cfg_write_u32(self.fd, off, val)

    def _set_elbi_irq_flag(self, timeout_s: float = 2.0) -> None:
        assert self.vid is not None
        _ = self._cfg_read_u32(0xE10)
        deadline = time.time() + timeout_s
        while True:
            cur = self._cfg_read_u32(0xE10)
            if cur == 0:
                self._cfg_write_u32(0xE10, self.vid)
                if self._cfg_read_u32(0xE10) == self.vid:
                    break
            if time.time() >= deadline:
                raise TimeoutError(f"ELBI 0xe10 lock timeout (vid={self.vid} cur=0x{cur:x})")
            time.sleep(0.0005)
        reg = 0xE20 + 4 * (self.vid >> 5)
        bit = 1 << (self.vid & 0x1F)
        deadline = time.time() + timeout_s
        while True:
            cur_flag = self._cfg_read_u32(reg)
            if (cur_flag & bit) == 0:
                break
            if time.time() >= deadline:
                raise TimeoutError(f"ELBI 0x{reg:x} bit 0x{bit:x} busy timeout")
            time.sleep(0.0005)
        self._cfg_write_u32(reg, (cur_flag | bit) & 0xFFFFFFFF)

    def _send_ctrl_msg(
        self,
        mtype: int,
        payload: bytes = b"",
        *,
        wait_ack_byte: tuple[int, int] | None = None,
        timeout_s: float = 3.0,
    ) -> float:
        validate_ctrl_msg(mtype, payload)
        assert self.vid is not None
        for k, b in enumerate(payload):
            self._w8(self.msg_base + 0x0D + k, b)
        self._w32(self.msg_base + 0x00, mtype)
        self._w32(self.msg_base + 0x04, self.vid)
        self._w32(self.msg_base + 0x08, len(payload))
        self._w8(self.msg_base + 0x0C, 1)
        self._set_elbi_irq_flag()
        t0 = time.time_ns()
        self._ioc_int(PCIE_EP_RAISE_IRQ_USER, 0)
        reg = 0xE20 + 4 * (self.vid >> 5)
        bit = 1 << (self.vid & 0x1F)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if (
                self._r8(self.msg_base + 0x0C) == 0
                and (self._cfg_read_u32(reg) & bit) == 0
                and (wait_ack_byte is None or self._r8(wait_ack_byte[0]) == wait_ack_byte[1])
            ):
                return round((time.time_ns() - t0) / 1e6, 3)
            time.sleep(0.0005)
        raise TimeoutError(f"control message type={mtype} ACK timeout on vid={self.vid}")

    def _alloc_coherent(self, size: int) -> dict:
        p = ctypes.create_string_buffer(struct.pack("<QI4x", 0, size), 16)
        self.backend.ioctl(self.fd, PCIE_EP_CONTINUOUS_BUFFER_ALLOC, p)
        dma_addr = struct.unpack_from("<Q", p.raw, 0)[0]
        if not dma_addr:
            raise RuntimeError("PCIE_EP_CONTINUOUS_BUFFER_ALLOC returned dma_addr=0")
        s = ctypes.create_string_buffer(struct.pack("<QI4x", dma_addr, size), 16)
        self.backend.ioctl(self.fd, SET_MMAP_RESOURCE_CONTINUOUS_BUFFER, s)
        mm = self.backend.mmap_region(self.fd, size)
        mm[:512] = b"\x00" * 512
        return {"dma_addr": dma_addr, "size": size, "mmap": mm}

    def _free_coherent(self, slot: dict) -> None:
        slot["mmap"].close()
        p = ctypes.create_string_buffer(struct.pack("<QI4x", slot["dma_addr"], slot["size"]), 16)
        self.backend.ioctl(self.fd, PCIE_EP_CONTINUOUS_BUFFER_FREE, p)

    def read_err_event(self) -> bytes:
        """Non-perturbing 8 x 4-byte read of `obj_info.err_event` (`BAR0 + 0x5802c..0x5804b`)."""
        dwords = [self._r32(0x5802C + 4 * i) for i in range(8)]
        return struct.pack("<8I", *dwords)

    def _acquire_client_mutex(self) -> None:
        if not self.mutex_path:
            return
        # Open WITHOUT O_CREAT when the lock file already exists in sticky /tmp so
        # Linux fs.protected_regular never returns EACCES across UIDs (maoyu vs root).
        try:
            mfd = os.open(self.mutex_path, os.O_RDWR)
        except PermissionError:
            mfd = os.open(self.mutex_path, os.O_RDONLY)
        except FileNotFoundError:
            mfd = os.open(self.mutex_path, os.O_CREAT | os.O_RDWR, 0o666)
            try:
                os.fchmod(mfd, 0o666)
            except OSError:
                pass
        try:
            fcntl.flock(mfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(mfd)
            raise RuntimeError(
                f"Active RK1828 client already holds channel mutex {self.mutex_path!r} "
                "(firmware recvThread is singleton)"
            ) from exc
        self._mutex_fd = mfd

    def _release_client_mutex(self) -> None:
        if self._mutex_fd >= 0:
            try:
                fcntl.flock(self._mutex_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._mutex_fd)
            except OSError:
                pass
            self._mutex_fd = -1

    def _is_ring_initialized(self, rbase: int) -> bool:
        n_s = self._r32(rbase + 0x08)
        n_r = self._r32(rbase + 0x0C)
        s_sz = self._r64(rbase + 0x10)
        r_sz = self._r64(rbase + 0x18)
        return (
            1 <= n_s <= 7
            and 1 <= n_r <= 7
            and s_sz == RING_SLOT_BYTES
            and r_sz == RING_SLOT_BYTES
        )

    def _check_no_conflicting_active_channel(self) -> None:
        """Detect an already-active client channel on BAR0 before arming or allocating DMA (E5)."""
        assert self.vid is not None
        for other_vid in range(1, 8):
            if other_vid == self.vid:
                continue
            obase = 0x59000 + other_vid * 0x1000
            if not self._is_ring_initialized(obase) or self._r8(obase + 0x00) != 1:
                continue
            if other_vid >= 2:
                raise RuntimeError(
                    f"Active client channel already in use on BAR0 vid={other_vid} "
                    "(singleton firmware recvThread)"
                )
            if self.strict_exclusive:
                raise RuntimeError(
                    "Channel vid=1 already active under strict_exclusive mode"
                )
            n_s = min(self._r32(obase + 0x08), 14)
            n_r = min(self._r32(obase + 0x0C), 14 - n_s)

            def _find_genuine_inflight_slot() -> int | None:
                # A slot on resident vid=1 is genuinely in-flight iff state_flag(+0x38) != 0
                # AND its seq_counter(+0x30) is newer than the highest already-consumed slot
                # in the same ring direction (st == 0 and size > 0). Historical orphan slots
                # whose seq < max_consumed_seq were already consumed by firmware packets ago.
                for start_sl, count, sz_off in ((0, n_s, 0x28), (n_s, n_r, 0x10)):
                    max_consumed: int | None = None
                    for sl in range(start_sl, start_sl + count):
                        soff = obase + 0x20 + sl * 0x40
                        if self._r8(soff + 0x38) == 0 and self._r32(soff + sz_off) > 0:
                            sq = self._r32(soff + 0x30)
                            if max_consumed is None or (((sq - max_consumed + 0x80000000) & 0xFFFFFFFF) - 0x80000000) > 0:
                                max_consumed = sq
                    for sl in range(start_sl, start_sl + count):
                        soff = obase + 0x20 + sl * 0x40
                        if self._r8(soff + 0x38) != 0:
                            sq = self._r32(soff + 0x30)
                            if max_consumed is None or (((sq - max_consumed + 0x80000000) & 0xFFFFFFFF) - 0x80000000) > 0:
                                return sl
                return None

            deadline = time.monotonic() + (0.05 if self.backend.is_live_os else 0.0)
            while True:
                busy_sl = _find_genuine_inflight_slot()
                if busy_sl is None:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Channel vid=1 has in-flight ring buffer activity on slot {busy_sl}"
                    )
                self.backend.sleep(0.0005)

    def open(self) -> None:
        if self.fd >= 0:
            return
        self._acquire_client_mutex()
        try:
            self.fd = self.backend.open_dev(self.dev_path)
        except Exception:
            self._release_client_mutex()
            raise
        try:
            self._ioc_int(PCIE_EP_SET_MMAP_RESOURCE, 1)
            self.bar0 = self.backend.mmap_region(self.fd, BAR0_MAP_BYTES)
            # Mandatory on cold boot when no vendor proxy has run yet (pcie-rkep.c:1018, 1578):
            # updates kernel driver's pcie_rkep->obj_info from bar0+0x0 to bar0+0x58000 (ELBI USER5).
            self._ioc_int(PCIE_EP_OBJ_INFO_SYNC, 0x58000)
            magic = self._r32(0x58000)
            if magic != 0x524B4550:
                raise RuntimeError(
                    f"firmware obj_info not ready at BAR0+0x58000 (magic=0x{magic:08x}, expected 0x524b4550)"
                )
            self.vid = self._ioc_int(PCIE_EP_REQUEST_VIRTUAL_ID, -1)
            if self.vid <= 0 or self.vid > 7:
                raise RuntimeError(f"unsupported virtual_id={self.vid} (firmware supports 1..7)")
            self._check_no_conflicting_active_channel()

            self.ring_base = 0x59000 + self.vid * 0x1000
            self.msg_base = self.ring_base + 0x400
            self.send_ring = self.ring_base + 0x20
            self.recv_ring = self.ring_base + 0x20 + self.n_send * 0x40

            for _ in range(self.n_recv):
                self.recv_slots.append(self._alloc_coherent(RING_SLOT_BYTES))
            for _ in range(self.n_send):
                self.send_slots.append(self._alloc_coherent(RING_SLOT_BYTES))

            if self.backend.is_live_os:
                for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGPIPE", None)):
                    if sig is not None:
                        try:
                            signal.signal(sig, signal.SIG_IGN)
                        except Exception:
                            pass
            self._armed = True

            zero_dwords = (0x20 + (self.n_send + self.n_recv) * 0x40) // 4
            for i in range(zero_dwords):
                self._w32(self.ring_base + 4 * i, 0)
            for i in range(16):
                self._w32(self.msg_base + 4 * i, 0)

            self._w8(self.ring_base + 0x00, 1)
            self._w32(self.ring_base + 0x08, self.n_send)
            self._w32(self.ring_base + 0x0C, self.n_recv)
            self._w64(self.ring_base + 0x10, RING_SLOT_BYTES)
            self._w64(self.ring_base + 0x18, RING_SLOT_BYTES)

            for i, s in enumerate(self.send_slots):
                self._w64(self.send_ring + i * 0x40 + 0x08, s["dma_addr"])
            for i, s in enumerate(self.recv_slots):
                self._w64(self.recv_ring + i * 0x40 + 0x08, s["dma_addr"])

            self._send_ctrl_msg(1, b"", wait_ack_byte=(self.ring_base + 0x01, 1))
            self._task_created = True
            self.send0_ep_phy = self._r64(self.send_ring + 0x20)
            if self.send0_ep_phy == 0:
                raise RuntimeError("card task_create returned send_slot[0].ep_phy == 0")

            self._send_ctrl_msg(3, struct.pack("<III", 2, 1, self.vid))
            self.backend.sleep(0.01)
            self.send_seq = 0
            self.recv_seq = 0
        except Exception:
            self.close()
            raise

    def send_chunks(self, chunks: list[bytes], timeout_s: float = 5.0) -> None:
        slot = self.send_slots[0]
        for chunk in chunks:
            sz = len(chunk)
            if sz == 0 or sz > RING_SLOT_BYTES:
                raise ValueError(f"invalid chunk size {sz}")
            slot["mmap"][:sz] = chunk
            self._w8(self.send_ring + 0x38, 2)
            req = struct.pack("<HBBIQQI4x", 0, 1, 1, 0, self.send0_ep_phy, slot["dma_addr"], sz)
            self.backend.ioctl(self.fd, PCIE_EP_DMA_XFER_BLOCK, ctypes.create_string_buffer(req, 32))
            self._w32(self.send_ring + 0x28, sz)
            self._w32(self.send_ring + 0x30, self.send_seq)
            self._w8(self.send_ring + 0x38, 1)
            self.backend.on_send_doorbell(self.send_ring)
            t_arm = time.time()
            deadline = t_arm + timeout_s
            rebinds_sent = 0
            next_rebind_t = t_arm + (0.25 if self.backend.is_live_os else 0.0)
            while self._r8(self.send_ring + 0x38) != 0:
                now = time.time()
                if (
                    self.send_seq == 0
                    and self.vid is not None
                    and rebinds_sent < 20
                    and (not self.backend.is_live_os or now >= next_rebind_t)
                ):
                    rebinds_sent += 1
                    next_rebind_t = now + (0.50 if self.backend.is_live_os else 0.0)
                    self._send_ctrl_msg(3, struct.pack("<III", 2, 1, self.vid))
                    self.backend.on_send_doorbell(self.send_ring)
                    continue
                if now >= deadline:
                    raise TimeoutError(f"send_slot[0] flag clear timeout at seq={self.send_seq}")
                time.sleep(0.0005)
            self.send_seq += 1

    def recv_frame(self, timeout_s: float = 15.0) -> tuple[dict, bytes]:
        """Reassemble inbound single- or multi-slot `SEND` frame in strict `+0x30` `recv_seq` order."""
        deadline = time.time() + timeout_s
        assembled = bytearray()
        hdr: dict | None = None
        needed: int | None = None
        while time.time() < deadline:
            progressed = False
            want_seq = self.recv_seq & 0xFFFFFFFF
            for sl in range(self.n_recv):
                slot_off = self.recv_ring + sl * 0x40
                flag_off = slot_off + 0x38
                if self._r8(flag_off) == 1 and self._r32(slot_off + 0x30) == want_seq:
                    used_len = self._r32(slot_off + 0x10)
                    if used_len == 0 or used_len > RING_SLOT_BYTES:
                        raise RuntimeError(f"invalid recv used_len={used_len} on slot {sl}")
                    assembled.extend(self.recv_slots[sl]["mmap"][:used_len])
                    clr = min(used_len, 512)
                    self.recv_slots[sl]["mmap"][:clr] = b"\x00" * clr
                    self._w8(flag_off, 0)
                    self.recv_seq = (self.recv_seq + 1) & 0xFFFFFFFF
                    want_seq = self.recv_seq
                    progressed = True
                    if hdr is None and len(assembled) >= 0x100:
                        hdr = parse_send_header(bytes(assembled[:0x100]))
                        needed = 0x100 + hdr["total_len"]
                    if needed is not None and len(assembled) >= needed:
                        return hdr, bytes(assembled[0x100:needed])
                    break
            if not progressed:
                time.sleep(0.0005)
        raise TimeoutError(f"timeout waiting for SEND reply (got {len(assembled)}/{needed} B)")

    def close(self) -> None:
        if self.fd < 0:
            return
        if self._task_created and not self._destroy_confirmed and self.bar0 is not None and self.vid is not None:
            try:
                other_vid = (
                    1
                    if (self.vid != 1 and self._is_ring_initialized(0x5A000) and self._r8(0x5A000) == 1)
                    else 0
                )
                self._send_ctrl_msg(3, struct.pack("<III", 2, 1, other_vid))
                self.backend.sleep(0.02)
                self._w8(self.ring_base + 0x01, 1)
                self._send_ctrl_msg(2, b"", wait_ack_byte=(self.ring_base + 0x01, 0))
                self._w8(self.ring_base + 0x00, 0)
                self._destroy_confirmed = True
            except Exception as exc:
                sys.stderr.write(f"CRITICAL: card task_destroy barrier failed: {exc!r}\n")
                sys.stderr.flush()

        if self._armed and not self._destroy_confirmed:
            if self.hold_on_unconfirmed_destroy:
                sys.stderr.write(
                    "HOLD: registered DMA buffers kept alive (Hard Rule 2); power-cycle required.\n"
                )
                sys.stderr.flush()
                while True:
                    time.sleep(3600)
            return

        for s in self.send_slots:
            try:
                self._free_coherent(s)
            except Exception:
                pass
        self.send_slots.clear()
        for s in self.recv_slots:
            try:
                self._free_coherent(s)
            except Exception:
                pass
        self.recv_slots.clear()
        if self.vid is not None:
            try:
                self._ioc_int(PCIE_EP_RELEASE_VIRTUAL_ID, self.vid)
            except Exception:
                pass
            self.vid = None
        if self.bar0 is not None:
            try:
                self.bar0.close()
            except Exception:
                pass
            self.bar0 = None
        try:
            self.backend.close_dev(self.fd)
        finally:
            self.fd = -1
            self._armed = False
            self._task_created = False
            self._destroy_confirmed = False
            self._release_client_mutex()


class Rk1828HostClient:
    """Layer 3 + Layer 4 standalone RK1828 RPC session & model execution client.

    Provides both low-level explicit-handle methods and the Stage G1 high-level API:
      `open() -> load(rknn, weight) -> set_input(idx, data) -> run() -> get_output(idx) -> close()`.
    """

    def __init__(
        self,
        transport: RkepTransport | None = None,
        *,
        device: str = DEFAULT_DEV,
        session_id: int | None = None,
        rpc_timeout_s: float = 15.0,
    ) -> None:
        self.transport = RkepTransport(device) if transport is None else transport
        self.session_id = (
            next_unique_session_id() if session_id is None else validate_session_id(session_id)
        )
        self.rpc_timeout_s = rpc_timeout_s
        self.host_msg_id = 0
        self.rpc_seq = 0
        self.ctx_handle: int | None = None
        self.first_reply_msg_id: int | None = None
        self.last_reply_msg_id: int | None = None
        self.input_attrs: list[TensorAttr] = []
        self.output_attrs: list[TensorAttr] = []
        self._allocated_handles: list[int] = []
        self._bound_in_handles: list[int] = []
        self._bound_out_handles: list[int] = []
        self._pending_timed_out_rpcs: list[tuple[int, int]] = []

    def __enter__(self) -> "Rk1828HostClient":
        self.open_session()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close_session()

    def _rpc_call(self, req_opcode: int, body: bytes, *, timeout_s: float | None = None) -> bytes:
        eff_timeout = self.rpc_timeout_s if timeout_s is None else timeout_s
        chunks = build_send_chunks(self.session_id, self.host_msg_id, body)
        self.host_msg_id += 1
        if isinstance(self.transport, RkepTransport):
            send_cap = 10.0 if (req_opcode == OP_CONTEXT_INIT or self.transport.send_seq == 0) else 5.0
            self.transport.send_chunks(chunks, timeout_s=min(max(eff_timeout, 0.5), send_cap))
            try:
                hdr, rep_body = self.transport.recv_frame(timeout_s=eff_timeout)
            except TimeoutError:
                self._pending_timed_out_rpcs.append((self.rpc_seq, req_opcode))
                raise
        else:
            self.transport.send_chunks(chunks)
            hdr, rep_body = self.transport.recv_frame()
        if hdr["session_id"] != self.session_id:
            raise RuntimeError(
                f"reply session_id mismatch: got 0x{hdr['session_id']:x}, expected 0x{self.session_id:x}"
            )
        if self.last_reply_msg_id is not None and hdr["msg_id"] != self.last_reply_msg_id + 1:
            raise RuntimeError(
                f"non-monotonic card msg_id: got {hdr['msg_id']}, prev {self.last_reply_msg_id}"
            )
        if self.first_reply_msg_id is None:
            self.first_reply_msg_id = hdr["msg_id"]
        self.last_reply_msg_id = hdr["msg_id"]

        if len(rep_body) < 0x80:
            raise RuntimeError(f"short RPC reply body: {len(rep_body)} B")
        magic, _, rep_ctx = struct.unpack_from("<IIQ", rep_body, 0x00)
        rep_seq = struct.unpack_from("<I", rep_body, 0x24)[0]
        rep_op = struct.unpack_from("<I", rep_body, 0x34)[0]
        if magic != RPC_MAGIC or rep_seq != self.rpc_seq or rep_op != req_opcode + 1:
            raise RuntimeError(
                f"RPC envelope mismatch: magic=0x{magic:x} seq={rep_seq}/{self.rpc_seq} "
                f"op=0x{rep_op:x}/0x{req_opcode+1:x}"
            )
        if self.ctx_handle is not None and rep_ctx != self.ctx_handle:
            raise RuntimeError(
                f"RPC ctx_handle mismatch: got 0x{rep_ctx:x}, expected 0x{self.ctx_handle:x}"
            )
        return rep_body

    def _next_seq(self) -> int:
        self.rpc_seq += 1
        return self.rpc_seq

    def open_session(self) -> int:
        self.transport.open()
        seq = self._next_seq()
        rep = self._rpc_call(OP_CONTEXT_INIT, build_msg_context_init(seq))
        status = struct.unpack_from("<i", rep, 0x80)[0]
        if status != 0:
            raise RuntimeError(f"MSG_CONTEXT_INIT failed with status={status}")
        self.ctx_handle = struct.unpack_from("<Q", rep, 0x08)[0]
        return self.ctx_handle

    def mem_write(self, dev_mem_handle: int, data: bytes, *, host_tag: int = 0) -> None:
        assert self.ctx_handle is not None
        off = 0
        total = len(data)
        while off < total:
            piece = data[off : off + MEM_CHUNK_MAX]
            seq = self._next_seq()
            _ = self._rpc_call(
                OP_MEM_SYNC,
                build_msg_mem_write(
                    seq, self.ctx_handle, dev_mem_handle, piece, dst_offset=off, host_tag=host_tag
                ),
            )
            off += len(piece)

    def mem_read(self, dev_mem_handle: int, size: int, *, host_tag: int = 0) -> bytes:
        assert self.ctx_handle is not None
        max_chunk = min(MEM_READ_CHUNK_MAX, max(1, (getattr(self.transport, 'n_recv', 7) - 1)) * RING_SLOT_BYTES)
        out = bytearray()
        off = 0
        while off < size:
            want = min(max_chunk, size - off)
            seq = self._next_seq()
            rep = self._rpc_call(
                OP_MEM_SYNC,
                build_msg_mem_read(
                    seq, self.ctx_handle, dev_mem_handle, want, src_offset=off, host_tag=host_tag
                ),
            )
            if len(rep) < 0x100 + want:
                raise RuntimeError(f"short MSG_MEM(FROM_DEVICE) reply: {len(rep)} < {0x100 + want}")
            out.extend(rep[0x100 : 0x100 + want])
            off += want
        return bytes(out)

    def load_model(self, rknn_bytes: bytes, weight_bytes: bytes, *, core_mask: int = 0x1) -> None:
        assert self.ctx_handle is not None
        rknn_hdr, cmd_stream = split_rknn_container(rknn_bytes)
        validate_weight_container(weight_bytes)
        validate_core_mask(core_mask, read_rknx_npu_core_number(rknn_hdr))

        rep = self._rpc_call(
            OP_LOAD_NETWORK, build_msg_load_network(self._next_seq(), self.ctx_handle, rknn_hdr)
        )
        st = struct.unpack_from("<i", rep, 0x80)[0]
        if st != 0:
            raise RuntimeError(f"MSG_LOAD_NETWORK failed with status={st}")

        rep = self._rpc_call(
            OP_SETUP_MODEL_MEMORY,
            build_msg_setup_model_memory(self._next_seq(), self.ctx_handle, core_mask=core_mask),
        )
        st = struct.unpack_from("<i", rep, 0x80)[0]
        if st != 0:
            raise RuntimeError(f"MSG_SETUP_MODEL_MEMORY failed with status={st}")

        # M1-C3 / M1-C4 hardware-proven precondition: IOCTL_CMD_IO_ATTR (cmd=0x00)
        # MUST execute after MSG_SETUP_MODEL_MEMORY and before IOCTL_CMD_INTERNAL_MEM (cmd=0x04).
        rep_io = self._rpc_call(
            OP_IOCTL, build_msg_ioctl(self._next_seq(), self.ctx_handle, IOCTL_CMD_IO_ATTR)
        )
        self.input_attrs, self.output_attrs = parse_ioctl_io_attr(rep_io)

        rep_mem = self._rpc_call(
            OP_IOCTL, build_msg_ioctl(self._next_seq(), self.ctx_handle, IOCTL_CMD_INTERNAL_MEM)
        )
        cores = parse_ioctl_internal_mem(rep_mem)
        total_cmd_cap = sum(c.cmd_mem_size for c in cores)
        total_wt_cap = sum(c.weight_mem_size for c in cores)
        slice_cmd = len(cores) > 1 and len(cmd_stream) > cores[0].cmd_mem_size and len(cmd_stream) <= total_cmd_cap
        slice_wt = len(cores) > 1 and len(weight_bytes) > cores[0].weight_mem_size and len(weight_bytes) <= total_wt_cap
        cmd_off = 0
        wt_off = 0
        for core in cores:
            if slice_cmd:
                c_bytes = cmd_stream[cmd_off : cmd_off + core.cmd_mem_size]
                cmd_off += len(c_bytes)
            else:
                if len(cmd_stream) > core.cmd_mem_size:
                    raise RuntimeError(
                        f"cmd stream ({len(cmd_stream)} B) > card cmd_mem_size ({core.cmd_mem_size} B)"
                    )
                c_bytes = cmd_stream
            if slice_wt:
                w_bytes = weight_bytes[wt_off : wt_off + core.weight_mem_size]
                wt_off += len(w_bytes)
            else:
                if len(weight_bytes) > core.weight_mem_size:
                    raise RuntimeError(
                        f"weight ({len(weight_bytes)} B) > card weight_mem_size ({core.weight_mem_size} B)"
                    )
                w_bytes = weight_bytes
            if c_bytes:
                self.mem_write(core.cmd_mem_handle, c_bytes)
            if w_bytes:
                self.mem_write(core.weight_mem_handle, w_bytes)

        rep_init = self._rpc_call(
            OP_NETWORK_INIT, build_msg_network_init(self._next_seq(), self.ctx_handle)
        )
        st = struct.unpack_from("<i", rep_init, 0x80)[0]
        if st != 0:
            raise RuntimeError(f"MSG_NETWORK_INIT failed with status={st}")

    def create_mem(self, aligned_size: int, *, core_id: int = 0, host_tag: int = 1) -> int:
        assert self.ctx_handle is not None
        rep = self._rpc_call(
            OP_MEM_CREATE,
            build_msg_mem_create(
                self._next_seq(), self.ctx_handle, aligned_size, host_tag=host_tag, core_id=core_id
            ),
        )
        st = struct.unpack_from("<i", rep, 0x98)[0]
        handle = struct.unpack_from("<Q", rep, 0x88)[0]
        if st != 0 or handle == 0:
            raise RuntimeError(f"MSG_MEM_CREATE failed: status={st} handle=0x{handle:x}")
        self._allocated_handles.append(handle)
        return handle

    def destroy_mem(self, handle: int) -> None:
        assert self.ctx_handle is not None
        rep = self._rpc_call(
            OP_MEM_DESTROY, build_msg_mem_destroy(self._next_seq(), self.ctx_handle, handle)
        )
        st = struct.unpack_from("<i", rep, 0x80)[0]
        if st != 0:
            raise RuntimeError(f"MSG_MEM_DESTROY(0x{handle:x}) failed with status={st}")
        if handle in self._allocated_handles:
            self._allocated_handles.remove(handle)

    def run_once(
        self,
        in_handles: list[int],
        out_handles: list[int],
        *,
        in_sizes: list[int] | None = None,
        timeout_s: float | None = None,
    ) -> None:
        assert self.ctx_handle is not None
        eff_sizes = (
            in_sizes
            if in_sizes is not None
            else (
                [a.aligned_size for a in self.input_attrs]
                if len(self.input_attrs) == len(in_handles)
                else None
            )
        )
        rep = self._rpc_call(
            OP_RUN,
            build_msg_run(
                self._next_seq(), self.ctx_handle, in_handles, out_handles, in_sizes=eff_sizes
            ),
            timeout_s=timeout_s,
        )
        st = struct.unpack_from("<i", rep, 0x80)[0]
        if st != 0:
            raise RuntimeError(f"MSG_RUN failed with status={st}")

    # --- Stage G1 clean stateful library API: open / load / set_input / run / get_output / close ---
    def open(self) -> int:
        return self.open_session()

    def _release_bound_io(self) -> None:
        for h in list(reversed(self._bound_in_handles + self._bound_out_handles)):
            if h in self._allocated_handles:
                try:
                    self.destroy_mem(h)
                except Exception:
                    pass
        self._bound_in_handles.clear()
        self._bound_out_handles.clear()

    def load(
        self,
        rknn: str | Path | bytes,
        weight: str | Path | bytes,
        *,
        core_mask: int = 0x1,
        output_fill: int = 0,
    ) -> tuple[list[TensorAttr], list[TensorAttr]]:
        if self.ctx_handle is None:
            self.open_session()
        self._release_bound_io()
        rknn_bytes = rknn if isinstance(rknn, (bytes, bytearray)) else Path(rknn).read_bytes()
        weight_bytes = weight if isinstance(weight, (bytes, bytearray)) else Path(weight).read_bytes()
        self.load_model(bytes(rknn_bytes), bytes(weight_bytes), core_mask=core_mask)
        for i, attr in enumerate(self.input_attrs):
            self._bound_in_handles.append(
                self.create_mem(attr.aligned_size, core_id=attr.core_id, host_tag=0x100 + i)
            )
        fill_b = bytes([output_fill & 0xFF])
        for j, attr in enumerate(self.output_attrs):
            h = self.create_mem(attr.aligned_size, core_id=attr.core_id, host_tag=0x200 + j)
            if output_fill != 0:
                self.mem_write(h, fill_b * attr.aligned_size, host_tag=0x200 + j)
            self._bound_out_handles.append(h)
        return list(self.input_attrs), list(self.output_attrs)

    def _resolve_tensor_index(self, attrs: list[TensorAttr], index_or_name: int | str) -> int:
        if isinstance(index_or_name, int):
            if not (0 <= index_or_name < len(attrs)):
                raise IndexError(f"tensor index {index_or_name} out of range (0..{len(attrs)-1})")
            return index_or_name
        for idx, a in enumerate(attrs):
            if a.name == index_or_name:
                return idx
        raise KeyError(f"unknown tensor name {index_or_name!r}")

    def set_input(
        self,
        index_or_name: int | str,
        data: str | Path | bytes,
        *,
        input_fill: int = 0,
        npy_layout: str = "nchw",
    ) -> None:
        if not self._bound_in_handles:
            raise RuntimeError("load(rknn, weight) must be called before set_input()")
        idx = self._resolve_tensor_index(self.input_attrs, index_or_name)
        attr = self.input_attrs[idx]
        if isinstance(data, (bytes, bytearray)):
            ibytes = format_input_payload_bytes(
                bytes(data), attr, input_fill=input_fill, source_label=f"input[{idx}]"
            )
        else:
            ibytes = prepare_input_tensor_bytes(
                Path(data), attr, input_fill=input_fill, npy_layout=npy_layout
            )
        self.mem_write(self._bound_in_handles[idx], ibytes, host_tag=0x100 + idx)

    def run(self, *, timeout_s: float | None = None) -> None:
        if not self._bound_in_handles and not self._bound_out_handles:
            raise RuntimeError("load(rknn, weight) must be called before run()")
        self.run_once(self._bound_in_handles, self._bound_out_handles, timeout_s=timeout_s)

    def get_output(self, index_or_name: int | str = 0, *, trim_logical: bool = False) -> bytes:
        if not self._bound_out_handles:
            raise RuntimeError("load(rknn, weight) must be called before get_output()")
        idx = self._resolve_tensor_index(self.output_attrs, index_or_name)
        attr = self.output_attrs[idx]
        raw = self.mem_read(self._bound_out_handles[idx], attr.aligned_size, host_tag=0x200 + idx)
        if trim_logical:
            lb = tensor_logical_bytes(attr)
            if 0 < lb < len(raw):
                return raw[:lb]
        return raw

    def close(self) -> None:
        self.close_session()

    def _drain_timed_out_rpcs(self, drain_timeout_s: float = 2.0) -> None:
        """Drain late replies from short-timeout RPCs before freeing NPU tensor buffers (Rule 2 / E3)."""
        if not self._pending_timed_out_rpcs or not isinstance(self.transport, RkepTransport):
            self._pending_timed_out_rpcs.clear()
            return
        while self._pending_timed_out_rpcs:
            exp_seq, _ = self._pending_timed_out_rpcs.pop(0)
            try:
                hdr, rep_body = self.transport.recv_frame(timeout_s=drain_timeout_s)
                if hdr["session_id"] == self.session_id:
                    if self.first_reply_msg_id is None:
                        self.first_reply_msg_id = hdr["msg_id"]
                    self.last_reply_msg_id = hdr["msg_id"]
                _ = (exp_seq, rep_body)
            except TimeoutError:
                # Firmware genuinely sent no reply; proceed directly to task_destroy barrier
                self._pending_timed_out_rpcs.clear()
                break

    def close_session(self) -> None:
        self._bound_in_handles.clear()
        self._bound_out_handles.clear()
        try:
            if self.ctx_handle is not None and self.transport.fd >= 0:
                self._drain_timed_out_rpcs()
                for h in list(reversed(self._allocated_handles)):
                    try:
                        self.destroy_mem(h)
                    except Exception:
                        pass
                try:
                    _ = self._rpc_call(
                        OP_DEINIT, build_msg_deinit(self._next_seq(), self.ctx_handle)
                    )
                    finish_chunks = build_send_chunks(self.session_id, self.host_msg_id, b"")
                    self.host_msg_id += 1
                    self.transport.send_chunks(finish_chunks)
                    time.sleep(0.02)
                except Exception:
                    pass
                self.ctx_handle = None
        finally:
            self.transport.close()


def fw_load(
    image_path: str | Path = "/lib/firmware/rknn3_rk1820.img",
    *,
    device: str = DEFAULT_DEV,
    timeout_s: float = 10.0,
) -> dict:
    """Stage G1 / D3 entry point: load unmodified stock firmware onto RK1828 in RAM."""
    import rk1828_fw_loader as FWL

    return FWL.load_firmware(Path(image_path), dev_path=device, ready_timeout_s=timeout_s)


def execute_inference_session(
    rknn_path: Path,
    weight_path: Path,
    input_paths: list[Path],
    *,
    device: str = DEFAULT_DEV,
    core_mask: int = 0x1,
    input_fill: int = 0,
    npy_layout: str = "nchw",
    session_id: int = 0x524B0001,
    runs_per_session: int = 1,
    rpc_timeout_s: float = 15.0,
) -> dict:
    """Execute one full open -> session -> load -> input -> run -> readback -> release cycle."""
    rknn_bytes = rknn_path.read_bytes()
    weight_bytes = weight_path.read_bytes()
    t0 = time.time_ns()
    transport = RkepTransport(device)
    outputs_bytes: list[bytes] = []
    vid_assigned: int | None = None
    err_before = b""
    err_after = b""
    timings_ms: dict[str, object] = {}

    client = Rk1828HostClient(transport, session_id=session_id, rpc_timeout_s=rpc_timeout_s)
    t_conn0 = time.time_ns()
    try:
        client.open_session()
        timings_ms["connect_ms"] = round((time.time_ns() - t_conn0) / 1e6, 3)
        vid_assigned = transport.vid
        err_before = transport.read_err_event()

        t_load0 = time.time_ns()
        client.load_model(rknn_bytes, weight_bytes, core_mask=core_mask)
        timings_ms["load_ms"] = round((time.time_ns() - t_load0) / 1e6, 3)

        if len(input_paths) != len(client.input_attrs):
            raise ValueError(
                f"model expects {len(client.input_attrs)} inputs, got {len(input_paths)}"
            )
        t_io0 = time.time_ns()
        in_handles: list[int] = []
        out_handles: list[int] = []
        prepared_inputs: list[bytes] = []
        for i, (ipath, attr) in enumerate(zip(input_paths, client.input_attrs)):
            ibytes = prepare_input_tensor_bytes(
                ipath, attr, input_fill=input_fill, npy_layout=npy_layout
            )
            prepared_inputs.append(ibytes)
            h = client.create_mem(attr.aligned_size, core_id=attr.core_id, host_tag=0x100 + i)
            in_handles.append(h)

        fill_byte = bytes([input_fill & 0xFF])
        for j, attr in enumerate(client.output_attrs):
            h = client.create_mem(attr.aligned_size, core_id=attr.core_id, host_tag=0x200 + j)
            if input_fill != 0:
                client.mem_write(h, fill_byte * attr.aligned_size, host_tag=0x200 + j)
            out_handles.append(h)
        timings_ms["alloc_io_ms"] = round((time.time_ns() - t_io0) / 1e6, 3)

        t_in0 = time.time_ns()
        for i, (h, ibytes) in enumerate(zip(in_handles, prepared_inputs)):
            client.mem_write(h, ibytes, host_tag=0x100 + i)
        set_in_ms = round((time.time_ns() - t_in0) / 1e6, 3)
        timings_ms["set_input_ms"] = set_in_ms

        run_checksums: list[list[str]] = []
        run_latencies_ms: list[float] = []
        readback_latencies_ms: list[float] = []
        submit_to_output_ms_list: list[float] = []
        for r_idx in range(runs_per_session):
            t_sub0 = time.time_ns()
            if r_idx > 0:
                for i, (h, ibytes) in enumerate(zip(in_handles, prepared_inputs)):
                    client.mem_write(h, ibytes, host_tag=0x100 + i)
            t_r0 = time.time_ns()
            client.run_once(in_handles, out_handles)
            t_r1 = time.time_ns()
            outputs_bytes = [
                client.mem_read(h, attr.aligned_size, host_tag=0x200 + j)
                for j, (h, attr) in enumerate(zip(out_handles, client.output_attrs))
            ]
            t_r2 = time.time_ns()
            run_latencies_ms.append(round((t_r1 - t_r0) / 1e6, 3))
            readback_latencies_ms.append(round((t_r2 - t_r1) / 1e6, 3))
            if r_idx == 0:
                submit_to_output_ms_list.append(round(set_in_ms + (t_r2 - t_r0) / 1e6, 3))
            else:
                submit_to_output_ms_list.append(round((t_r2 - t_sub0) / 1e6, 3))
            run_checksums.append([f"0x{fnv1a64_custom(ob):016x}" for ob in outputs_bytes])

        timings_ms["run_ms"] = run_latencies_ms[-1] if run_latencies_ms else 0.0
        timings_ms["readback_ms"] = readback_latencies_ms[-1] if readback_latencies_ms else 0.0
        timings_ms["submit_to_output_ms"] = (
            submit_to_output_ms_list[-1] if submit_to_output_ms_list else 0.0
        )
        timings_ms["run_latencies_ms"] = run_latencies_ms
        timings_ms["readback_latencies_ms"] = readback_latencies_ms
        timings_ms["submit_to_output_latencies_ms"] = submit_to_output_ms_list

        err_after = transport.read_err_event()
        in_meta = [dataclasses.asdict(a) for a in client.input_attrs]
        out_meta = [dataclasses.asdict(a) for a in client.output_attrs]
        msg_range = [client.first_reply_msg_id, client.last_reply_msg_id]
        ctx_hex = hex(client.ctx_handle or 0)
        rpc_total = client.rpc_seq
    finally:
        t_rel0 = time.time_ns()
        client.close_session()
        timings_ms["release_ms"] = round((time.time_ns() - t_rel0) / 1e6, 3)

    elapsed_ms = round((time.time_ns() - t0) / 1e6, 2)
    timings_ms["total_ms"] = elapsed_ms
    return {
        "vid": vid_assigned,
        "session_id": hex(session_id),
        "ctx_handle": ctx_hex,
        "rpc_calls": rpc_total,
        "reply_msg_id_range": msg_range,
        "elapsed_ms": elapsed_ms,
        "timings_ms": timings_ms,
        "err_event_before_hex": err_before.hex(),
        "err_event_after_hex": err_after.hex(),
        "err_event_nonzero": {hex(i): err_after[i] for i in range(len(err_after)) if err_after[i] != 0},
        "inputs": in_meta,
        "outputs": [
            {
                **meta,
                "fnv1a64": f"0x{fnv1a64_custom(ob):016x}",
                "sha256": hashlib.sha256(ob).hexdigest(),
                "bytes": ob,
            }
            for meta, ob in zip(out_meta, outputs_bytes)
        ],
        "run_checksums": run_checksums,
    }


def _split_input_arg(arg: str) -> list[Path]:
    parts = [p for p in arg.split("#") if p]
    if not parts:
        raise ValueError("--inputs requires at least one file path")
    return [Path(p).resolve() for p in parts]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone RK1828 host runtime client")
    ap.add_argument("--fw-load", action="store_true", help="Load stock firmware onto cold card (D3/G1)")
    ap.add_argument("--fw-image", default="/lib/firmware/rknn3_rk1820.img", help="Firmware image path for --fw-load")
    ap.add_argument("--rknn", default=None, help="Path to .rknn container")
    ap.add_argument("--weight", default=None, help="Path to .weight container")
    ap.add_argument("--inputs", default=None, help="#-separated .bin or .npy input files")
    ap.add_argument("--out-dir", default=None, help="Directory for output-<i>.bin and record.json")
    ap.add_argument("--device", default=DEFAULT_DEV)
    ap.add_argument("--core-mask", default="0x1")
    ap.add_argument("--input-fill", default="0x0")
    ap.add_argument("--npy-layout", choices=("nchw", "raw"), default="nchw")
    ap.add_argument("--session-cycles", type=int, default=1, help="Number of full open->release cycles")
    ap.add_argument("--runs-per-session", type=int, default=1)
    ap.add_argument("--rpc-timeout", type=float, default=15.0, help="RPC reply timeout in seconds")
    ap.add_argument("--session-id-base", default=None, help="Optional base session_id hex/int")
    ap.add_argument("--expect-oracle", default=None, help="Optional expected output[0] FNV-1a64 hex")
    args = ap.parse_args(argv)

    if args.fw_load:
        fw_res = fw_load(args.fw_image, device=args.device)
        if args.rknn is None:
            print(json.dumps(fw_res, indent=2))
            return 0
    if not (args.rknn and args.weight and args.inputs and args.out_dir):
        ap.error("--rknn, --weight, --inputs, and --out-dir are required unless only --fw-load is used")

    rknn_path = Path(args.rknn).resolve()
    weight_path = Path(args.weight).resolve()
    input_paths = _split_input_arg(args.inputs)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    core_mask = int(args.core_mask, 0)
    input_fill = int(args.input_fill, 0) & 0xFF

    cycles_summary = []
    last_outputs: list[dict] = []
    base_sid = int(args.session_id_base, 0) if args.session_id_base is not None else None
    for cyc in range(args.session_cycles):
        sess_id = validate_session_id(base_sid + cyc) if base_sid is not None else next_unique_session_id()
        res = execute_inference_session(
            rknn_path,
            weight_path,
            input_paths,
            device=args.device,
            core_mask=core_mask,
            input_fill=input_fill,
            npy_layout=args.npy_layout,
            session_id=sess_id,
            runs_per_session=args.runs_per_session,
            rpc_timeout_s=args.rpc_timeout,
        )
        last_outputs = res["outputs"]
        if args.expect_oracle is not None:
            exp = int(args.expect_oracle, 0)
            got = int(last_outputs[0]["fnv1a64"], 0)
            if got != exp:
                raise RuntimeError(
                    f"cycle {cyc}: output[0] checksum {last_outputs[0]['fnv1a64']} != 0x{exp:016x}"
                )
        if res["err_event_nonzero"]:
            raise RuntimeError(f"cycle {cyc}: non-zero err_event {res['err_event_nonzero']}")
        cycles_summary.append({
            "cycle": cyc,
            "vid": res["vid"],
            "session_id": res["session_id"],
            "ctx_handle": res["ctx_handle"],
            "rpc_calls": res["rpc_calls"],
            "reply_msg_id_range": res["reply_msg_id_range"],
            "elapsed_ms": res["elapsed_ms"],
            "timings_ms": res["timings_ms"],
            "output_fnv1a64": [o["fnv1a64"] for o in last_outputs],
            "output_sha256": [o["sha256"] for o in last_outputs],
        })

    saved_outputs = []
    for idx, o in enumerate(last_outputs):
        opath = out_dir / f"output-{idx}.bin"
        opath.write_bytes(o["bytes"])
        meta_copy = {k: v for k, v in o.items() if k != "bytes"}
        meta_copy["file"] = opath.name
        saved_outputs.append(meta_copy)

    record = {
        "client": "rk1828_host_client.py",
        "rknn": str(rknn_path),
        "weight": str(weight_path),
        "inputs": [str(p) for p in input_paths],
        "core_mask": core_mask,
        "input_fill": input_fill,
        "npy_layout": args.npy_layout,
        "session_cycles": args.session_cycles,
        "runs_per_session": args.runs_per_session,
        "outputs": saved_outputs,
        "cycles": cycles_summary,
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "session_cycles": args.session_cycles,
        "vids": sorted({c["vid"] for c in cycles_summary}),
        "output0_fnv1a64": saved_outputs[0]["fnv1a64"] if saved_outputs else None,
        "output0_sha256": saved_outputs[0]["sha256"] if saved_outputs else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
