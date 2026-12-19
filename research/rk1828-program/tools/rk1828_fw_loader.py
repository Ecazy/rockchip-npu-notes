#!/usr/bin/env python3
"""WO-3c Stage D3: Self-contained RK1828 PCIe RAM-boot firmware loader.

Loads unmodified stock `/lib/firmware/rknn3_rk1820.img` onto `/dev/pcie-rkep-0000:02:00.0`
using only stock `pcie-rkep` kernel UAPI ioctls and BAR0/BAR2 mmaps (zero vendor host
binaries: no `rknn3_startup`, no `pcie_upgrade_tool`, no `rknn3_transfer_proxy`).

Safety invariants (Hard Rules 1, 4, 8):
  * Strictly read-only access to `/lib/firmware/rknn3_rk1820.img` with SHA256 check
    (`fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5`).
  * Pure in-memory `RKFW` / `LDR` / `RKAF` / `GPT` / `IDB` assembly (never writes temp
    files into `/usr/bin` or `/lib/firmware`; never touches non-volatile card storage).
  * Upfront safe idempotency: if `BAR0 + 0x58000` already reports `magic == 0x524b4550`
    and `submode == 0x20` (`RKEP_SMODE_APPRDY`), performs zero BAR writes and zero DMA
    allocations (eliminating vendor `pcie_upgrade_tool`'s `-0x58000` underflow bug).
  * Stage 2 coherent DMA buffer (`1 MiB`) is strictly released via `munmap` +
    `PCIE_EP_CONTINUOUS_BUFFER_FREE` in `finally:` before descriptor close.
"""
from __future__ import annotations

import argparse
import binascii
import ctypes
import fcntl
import hashlib
import json
import mmap
import os
import struct
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

DEFAULT_DEV = "/dev/pcie-rkep-0000:02:00.0"
DEFAULT_FW_PATH = Path("/lib/firmware/rknn3_rk1820.img")
EXPECTED_STOCK_FW_SHA256 = "fb911b6d9c33f8fbe74600ab66a28a8fb1e34ef924787cb080273b30fb9da7e5"

# Linux ioctl direction helpers (x86_64)
_IOC_WRITE = 1
_IOC_READ = 2


def _IOC(direction: int, ioc_type: str, nr: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord(ioc_type) << 8) | nr


def _IOW(ioc_type: str, nr: int, size: int) -> int:
    return _IOC(_IOC_WRITE, ioc_type, nr, size)


def _IOR(ioc_type: str, nr: int, size: int) -> int:
    return _IOC(_IOC_READ, ioc_type, nr, size)


def _IOWR(ioc_type: str, nr: int, size: int) -> int:
    return _IOC(_IOC_READ | _IOC_WRITE, ioc_type, nr, size)


# Exact UAPI structs from `/usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h`
class PcieEpDmaCacheCfg(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint64),
        ("size", ctypes.c_uint32),
    ]


class PcieEpDmaBlock(ctypes.Structure):
    _fields_ = [
        ("bus_paddr", ctypes.c_uint64),
        ("local_paddr", ctypes.c_uint64),
        ("size", ctypes.c_uint32),
    ]


class PcieEpDmaBlockReq(ctypes.Structure):
    _fields_ = [
        ("vir_id", ctypes.c_uint16),
        ("chn", ctypes.c_uint8),
        ("wr", ctypes.c_uint8),
        ("flag", ctypes.c_uint32),
        ("block", PcieEpDmaBlock),
    ]


class PcieEpContinuousBufferParam(ctypes.Structure):
    _fields_ = [
        ("dma_addr", ctypes.c_uint64),
        ("size", ctypes.c_uint32),
    ]


PCIE_EP_GET_FUNC_DRV_VERSION = _IOR("P", 0x00, 4)
PCIE_DMA_CACHE_INVALIDE = _IOW("P", 0x01, ctypes.sizeof(PcieEpDmaCacheCfg))
PCIE_DMA_CACHE_FLUSH = _IOW("P", 0x02, ctypes.sizeof(PcieEpDmaCacheCfg))
PCIE_EP_SET_MMAP_RESOURCE = _IOW("P", 0x06, 4)
PCIE_EP_OBJ_INFO_SYNC = _IOW("P", 0x14, 4)
PCIE_EP_DMA_XFER_BLOCK = _IOW("P", 0x20, ctypes.sizeof(PcieEpDmaBlockReq))
PCIE_EP_CONTINUOUS_BUFFER_ALLOC = _IOWR("P", 0x30, ctypes.sizeof(PcieEpContinuousBufferParam))
PCIE_EP_CONTINUOUS_BUFFER_FREE = _IOW("P", 0x31, ctypes.sizeof(PcieEpContinuousBufferParam))
PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER = _IOW(
    "P", 0x32, ctypes.sizeof(PcieEpContinuousBufferParam)
)

PCIE_EP_MMAP_RESOURCE_BAR0 = 1
PCIE_EP_MMAP_RESOURCE_BAR2 = 2
PCIE_EP_MMAP_RESOURCE_CONTINUOUS_BUFFER = 6

PCIE_EP_OBJ_INFO_MAGIC = 0x524B4550  # "RKEP"
RKEP_MODE_KERNEL = 3
RKEP_MODE_FUN0 = 4
RKEP_SMODE_APPRDY = 0x20

BAR0_MAP_SIZE = 0x400000  # 4 MiB
BAR2_ULOG_MAP_SIZE = 0x100000  # 1 MiB covers BAR2 + 0x40000..0x80000
BAR0_OBJ_INFO_OFF = 0x58000
BAR2_ULOG_OFF = 0x40000
ULOG_MAGIC = 0x52424248  # "HBBR"

# Rockchip PCIe boot protocol offsets & constants (`pcie_upgrade_tool`)
STAGE1_BAR0_PAYLOAD_OFF = 0x1000  # `[0x526140]`
STAGE1_EP_DDR_BASE = 0x1200000000  # `[0x526150]`
STAGE1_LEGACY_ADDR_ARG = (STAGE1_EP_DDR_BASE + STAGE1_BAR0_PAYLOAD_OFF) >> 8  # 0x12000010
PROT_BASE_OFF = 0x7FFC0  # `[0x5291f0]`
PROT_ACK_OFF = PROT_BASE_OFF - 0x20  # 0x7FFA0
PROT_XFER_ADDR_OFF = PROT_BASE_OFF - 0x1C  # 0x7FFA4 (64-bit in 0xffa9)
PROT_DDR_ADDR_OFF = PROT_BASE_OFF - 0x18  # 0x7FFA8 (32-bit flash_size in 0xffa4 / 64-bit ddr_addr)
PROT_FLASH_STORAGE_OFF = PROT_BASE_OFF - 0x10  # 0x7FFB0 (32-bit storage in 0xffa4 / 64-bit ddr_start_addr in 0xffa7)
PROT_REQ_STATE_OFF = PROT_BASE_OFF + 0x1C  # 0x7FFDC

BOOT_MAGIC_RK = 0x4B52  # "RK" (Stage 1 MaskROM)
BOOT_MAGIC_EP = 0x5045  # "EP" (ELBI MaskROM)
BOOT_MAGIC_BL = 0x4C42  # "BL" (Stage 2 MiniLoader)

CMD_DL_471 = 0x0471
CMD_DL_472 = 0x0472
CMD_RUN_DDR = 0xFFA0
CMD_GET_FLASH_INFO = 0xFFA4
CMD_WRITE_LBA = 0xFFA5
CMD_GET_DDR_ADDR = 0xFFA7
CMD_GET_XFER_FACTOR = 0xFFA9
CMD_RESET_DEVICE = 0xFFFF

COHERENT_DMA_BUF_SIZE = 0x100000  # 1 MiB
STAGE2_DEFAULT_CHUNK_SIZE = 0x20000  # 128 KiB (`0x409d22`)
SECTOR_SIZE = 512
PRIMARY_GPT_SECTORS = 34  # 0x22 -> 0x4400 B
BACKUP_GPT_SECTORS = 33  # 0x21 -> 0x4200 B
RK_RC4_KEY = bytes.fromhex("7c4e0304550509072d2c7b38170d1711")
EFI_SYSTEM_PART_GUID_STR = "C12A7328F81F11D2BA4B00A0C93EC93B"


@dataclass(frozen=True)
class LdrEntry:
    kind: str  # "471" | "472" | "loader"
    index: int
    name: str
    offset_in_ldr: int
    size: int
    delay_ms: int
    data: bytes


@dataclass(frozen=True)
class RkafItem:
    index: int
    name: str
    filename: str
    part_sectors: int
    pkg_offset: int
    flash_lba: int
    usespace: int
    byte_size: int
    data: bytes


@dataclass(frozen=True)
class ParsedRkfwImage:
    sha256: str
    total_size: int
    chip_tag: bytes
    rc4_flag: int
    entries_471: tuple[LdrEntry, ...]
    entries_472: tuple[LdrEntry, ...]
    entries_loader: tuple[LdrEntry, ...]
    rkaf_items: tuple[RkafItem, ...]


@dataclass(frozen=True)
class GptPartitionSpec:
    name: str
    offset_sectors: int
    size_sectors: int
    is_bootable: bool
    is_efi: bool
    is_grow: bool


def rk_rc4(buf: bytes, key: bytes = RK_RC4_KEY) -> bytes:
    """Exact Rockchip `rc4` (`0x40d068` in `pcie_upgrade_tool`)."""
    s = list(range(256))
    j = 0
    for idx in range(256):
        j = (j + s[idx] + key[idx & 0xF]) & 0xFF
        s[idx], s[j] = s[j], s[idx]
    out = bytearray(buf)
    i = 0
    j = 0
    for pos in range(len(out)):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        out[pos] ^= s[(s[i] + s[j]) & 0xFF]
    return bytes(out)


def crc32_le(data: bytes) -> int:
    """Standard IEEE 802.3 little-endian CRC32 (`0x40d191` in `pcie_upgrade_tool`)."""
    return binascii.crc32(data) & 0xFFFFFFFF


def fill_up_pcie_ep_request(boot_state: int, addr: int, size: int, cmd: int) -> bytes:
    """Build exact 64-byte request written to `BAR0 + 0x7ffc0` (`0x403b24`)."""
    if boot_state == 1:
        magic = BOOT_MAGIC_RK
    elif boot_state == 2:
        magic = BOOT_MAGIC_BL
    else:
        raise ValueError(f"invalid boot_state={boot_state}; expected 1 or 2")
    if addr < 0 or addr > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"request addr out of u64 range: {addr:#x}")
    if size < 0 or size > 0xFFFFFFFF:
        raise ValueError(f"request size out of u32 range: {size:#x}")
    addr_lo = addr & 0xFFFFFFFF
    addr_hi = (addr >> 32) & 0xFFFFFFFF
    hdr32 = struct.pack(
        "<H2xIIIIIIHH",
        magic,
        0,
        0,
        addr_lo,
        size,
        addr_hi,
        0,
        0,
        cmd & 0xFFFF,
    )
    return hdr32 + (b"\x00" * 32)


def _decode_utf16le_z(raw: bytes) -> str:
    chars: list[str] = []
    for i in range(0, len(raw) - 1, 2):
        code = struct.unpack_from("<H", raw, i)[0]
        if code == 0:
            break
        chars.append(chr(code))
    return "".join(chars)


def parse_rkfw_image(
    fw_bytes: bytes,
    *,
    expected_sha256: str | None = EXPECTED_STOCK_FW_SHA256,
) -> ParsedRkfwImage:
    """Parse and validate `RKFW` (`LDR` + `RKAF`) firmware image strictly in memory."""
    digest = hashlib.sha256(fw_bytes).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError(
            f"firmware SHA256 mismatch: got {digest}, expected {expected_sha256.lower()}"
        )
    if len(fw_bytes) < 0x6A or fw_bytes[:4] != b"RKFW":
        raise ValueError("invalid RKFW magic or truncated image header")

    boot_off, boot_sz = struct.unpack_from("<II", fw_bytes, 0x19)
    rkaf_off, rkaf_sz = struct.unpack_from("<II", fw_bytes, 0x21)
    if boot_off + boot_sz > len(fw_bytes):
        raise ValueError("LDR boot section exceeds firmware image bounds")
    if rkaf_off + rkaf_sz > len(fw_bytes):
        raise ValueError("RKAF section exceeds firmware image bounds")

    ldr = fw_bytes[boot_off : boot_off + boot_sz]
    if len(ldr) < 0x6A or ldr[:4] not in (b"LDR ", b"BOOT"):
        raise ValueError(f"invalid LDR magic: {ldr[:4]!r}")

    chip_tag = ldr[0x0E:0x12]
    rc4_flag = ldr[0x2C]
    entry_size = 0x39  # 57 bytes (`get_item_size` `0x40d92c`)

    c471 = ldr[0x19]
    off_471 = struct.unpack_from("<I", ldr, 0x1A)[0]
    c472 = ldr[0x1F]
    off_472 = struct.unpack_from("<I", ldr, 0x20)[0]
    cldr = ldr[0x25]
    off_ldr = struct.unpack_from("<I", ldr, 0x26)[0]

    def read_ldr_entries(kind: str, count: int, table_off: int) -> tuple[LdrEntry, ...]:
        items: list[LdrEntry] = []
        for idx in range(count):
            pos = table_off + idx * entry_size
            if pos + entry_size > len(ldr) - 4:
                raise ValueError(f"LDR {kind}[{idx}] descriptor out of bounds")
            ent = ldr[pos : pos + entry_size]
            ename = _decode_utf16le_z(ent[5:45])
            data_off, data_sz, delay_ms = struct.unpack_from("<III", ent, 45)
            if data_off + data_sz > len(ldr) - 4:
                raise ValueError(f"LDR {kind}[{idx}] ({ename}) payload out of bounds")
            items.append(
                LdrEntry(
                    kind=kind,
                    index=idx,
                    name=ename,
                    offset_in_ldr=data_off,
                    size=data_sz,
                    delay_ms=delay_ms,
                    data=ldr[data_off : data_off + data_sz],
                )
            )
        return tuple(items)

    entries_471 = read_ldr_entries("471", c471, off_471)
    entries_472 = read_ldr_entries("472", c472, off_472)
    entries_loader = read_ldr_entries("loader", cldr, off_ldr)
    if not entries_471:
        raise ValueError("LDR contains zero 471 RAM-boot entries")
    if not entries_loader:
        raise ValueError("LDR contains zero Flash/IDB loader entries")

    rkaf = fw_bytes[rkaf_off : rkaf_off + rkaf_sz]
    if len(rkaf) < 0x90 or rkaf[:4] != b"RKAF":
        raise ValueError("invalid RKAF magic")
    item_cnt = struct.unpack_from("<I", rkaf, 0x88)[0]
    if item_cnt == 0 or 0x8C + item_cnt * 112 > len(rkaf):
        raise ValueError(f"invalid RKAF item_count={item_cnt}")

    rkaf_items: list[RkafItem] = []
    for idx in range(item_cnt):
        base = 0x8C + idx * 112
        iname = rkaf[base : base + 32].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        fname = rkaf[base + 32 : base + 92].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        part_sec, pkg_off, flash_lba, usespace, byte_sz = struct.unpack_from("<5I", rkaf, base + 92)
        if pkg_off + byte_sz > len(rkaf):
            raise ValueError(f"RKAF[{idx}] ({iname}) payload exceeds RKAF bounds")
        rkaf_items.append(
            RkafItem(
                index=idx,
                name=iname,
                filename=fname,
                part_sectors=part_sec,
                pkg_offset=pkg_off,
                flash_lba=flash_lba,
                usespace=usespace,
                byte_size=byte_sz,
                data=rkaf[pkg_off : pkg_off + byte_sz],
            )
        )

    return ParsedRkfwImage(
        sha256=digest,
        total_size=len(fw_bytes),
        chip_tag=chip_tag,
        rc4_flag=rc4_flag,
        entries_471=entries_471,
        entries_472=entries_472,
        entries_loader=entries_loader,
        rkaf_items=tuple(rkaf_items),
    )


def build_idb_buffer(parsed: ParsedRkfwImage) -> bytes:
    """Assemble Stage 2 `idb` buffer (`0x40a1bb..0x40a249` in `pcie_upgrade_tool`)."""
    out = bytearray()
    for ent in parsed.entries_loader:
        chunk = bytearray(ent.data)
        if parsed.rc4_flag != 0 and len(chunk) >= SECTOR_SIZE:
            n_sectors = len(chunk) // SECTOR_SIZE
            for s_idx in range(n_sectors):
                lo = s_idx * SECTOR_SIZE
                hi = lo + SECTOR_SIZE
                chunk[lo:hi] = rk_rc4(bytes(chunk[lo:hi]))
        out.extend(chunk)
    if len(out) > 0x80000:
        raise ValueError(f"assembled idb ({len(out)} B) exceeds 512 KiB limit")
    return bytes(out)


def parse_mtdparts_parameter(param_item_data: bytes) -> list[GptPartitionSpec]:
    """Parse `PARM` item `CMDLINE: mtdparts=...` exactly like `parse_parameter` (`0x40e44c`)."""
    if len(param_item_data) < 12 or param_item_data[:4] != b"PARM":
        raise ValueError("invalid PARM header in parameter item")
    text = param_item_data[8:-4].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    specs: list[GptPartitionSpec] = []
    for raw_line in text.splitlines():
        line = raw_line.strip("\r")
        if "mtdparts" not in line and "CMDLINE" not in line:
            continue
        if ":" not in line:
            continue
        after_first_colon = line.split(":", 1)[1]
        for tok in after_first_colon.split(","):
            tok = tok.strip()
            if not tok:
                continue
            # First token has `<dev_id>:0xSIZE@0xOFF(NAME)`; strip `<dev_id>:` prefix if present.
            if "@" in tok and "(" in tok:
                at_part, paren_part = tok.split("(", 1)
                if ":" in at_part:
                    at_part = at_part.split(":", 1)[1]
                sz_str, off_str = at_part.split("@", 1)
                name_raw = paren_part.rstrip(")")
                is_grow = "grow" in name_raw or sz_str.strip() == "-"
                size_sec = 0 if sz_str.strip() == "-" else int(sz_str.strip(), 0)
                off_sec = int(off_str.strip(), 0)
                # `ParsePartitionInfo` (`0x40e284`) skips `0x2000@0x0(loader)` (`off_sec == 0`).
                if off_sec == 0:
                    continue
                is_bootable = "bootable" in name_raw
                is_efi = "efi" in name_raw
                specs.append(
                    GptPartitionSpec(
                        name=name_raw,
                        offset_sectors=off_sec,
                        size_sectors=size_sec,
                        is_bootable=is_bootable,
                        is_efi=is_efi,
                        is_grow=is_grow,
                    )
                )
        break
    if not specs:
        raise ValueError("no GPT partitions parsed from parameter CMDLINE")
    return specs


def _string_to_uuid_bytes(hex32: str) -> bytes:
    u = uuid.UUID(hex=hex32)
    return u.bytes_le


def build_gpt_buffers(
    partitions: list[GptPartitionSpec],
    total_flash_sectors: int,
    *,
    lba_per_sector: int = 1,
    uuid_factory: Callable[[], bytes] | None = None,
) -> tuple[bytes, bytes]:
    """Build exact Primary (`34` sectors, `0x4400 B`) and Backup (`33` sectors, `0x4200 B`) GPT
    buffers matching `create_gpt_buffer` (`0x40e84e`) and `prepare_gpt_backup` (`0x40ebf4`).
    """
    if total_flash_sectors <= PRIMARY_GPT_SECTORS + BACKUP_GPT_SECTORS:
        raise ValueError(f"total_flash_sectors too small for GPT: {total_flash_sectors}")
    if lba_per_sector != 1:
        raise ValueError(f"unsupported lba_per_sector={lba_per_sector}")

    gen_uuid = uuid_factory if uuid_factory is not None else (lambda: uuid.uuid4().bytes_le)

    pri = bytearray(PRIMARY_GPT_SECTORS * SECTOR_SIZE)  # 0x4400 B
    # Sector 0: Protective MBR (`0x40e914..0x40e935`)
    pri[0x1C2] = 0xEE
    struct.pack_into("<II", pri, 0x1C6, 1, 0xFFFFFFFF)
    struct.pack_into("<H", pri, 0x1FE, 0xAA55)

    # Sector 1: Primary GPT Header (`0x40e948..0x40e9b5`)
    hdr_off = SECTOR_SIZE  # 0x200
    entries_off = 2 * SECTOR_SIZE  # 0x400
    entries_bytes = 32 * SECTOR_SIZE  # 0x4000 (128 entries * 128 B)
    backup_lba = total_flash_sectors - 1
    first_usable_lba = 34  # 0x22
    last_usable_lba = total_flash_sectors - 34  # total - 0x22 (`0x3ffde` when total=`0x40000`)
    # `0x4(%rsp)` in `create_gpt_buffer`: `0x7f // 4 + 2 = 33` (or `0x3f // 1 + 1 = 64` if `backup` partition exists)
    has_backup_part = any(p.name.split(":", 1)[0] == "backup" for p in partitions)
    grow_tail_reserve = 64 if has_backup_part else 33

    disk_guid = gen_uuid()
    if len(disk_guid) != 16:
        raise ValueError("uuid_factory must return 16 bytes")

    pri[hdr_off : hdr_off + 8] = b"EFI PART"
    struct.pack_into("<III", pri, hdr_off + 0x08, 0x00010000, 0x5C, 0)
    struct.pack_into("<I", pri, hdr_off + 0x14, 0)
    struct.pack_into("<QQQQ", pri, hdr_off + 0x18, 1, backup_lba, first_usable_lba, last_usable_lba)
    pri[hdr_off + 0x38 : hdr_off + 0x48] = disk_guid
    struct.pack_into("<QIII", pri, hdr_off + 0x48, 2, 128, 128, 0)

    # Sectors 2..33: Partition entries (`0x40ea7c..0x40ebb0`)
    if len(partitions) > 128:
        raise ValueError(f"too many GPT partitions: {len(partitions)} > 128")
    for idx, part in enumerate(partitions):
        ent_off = entries_off + idx * 128
        type_guid = gen_uuid()
        uniq_guid = gen_uuid()
        first_lba = part.offset_sectors
        last_lba = first_lba + part.size_sectors - 1
        flags = 0
        clean_name = part.name
        if ":" in part.name:
            clean_name = part.name.split(":", 1)[0]
            if part.is_bootable:
                flags = 0x4
            if part.is_efi:
                flags = 0x4
                type_guid = _string_to_uuid_bytes(EFI_SYSTEM_PART_GUID_STR)
            if part.is_grow:
                last_lba = backup_lba - grow_tail_reserve
        name_u16 = clean_name.encode("utf-16le")[:72]
        pri[ent_off : ent_off + 16] = type_guid
        pri[ent_off + 16 : ent_off + 32] = uniq_guid
        struct.pack_into("<QQQ", pri, ent_off + 32, first_lba, last_lba, flags)
        pri[ent_off + 56 : ent_off + 56 + len(name_u16)] = name_u16

    entries_crc = crc32_le(bytes(pri[entries_off : entries_off + entries_bytes]))
    struct.pack_into("<I", pri, hdr_off + 0x58, entries_crc)
    hdr_crc = crc32_le(bytes(pri[hdr_off : hdr_off + 0x5C]))
    struct.pack_into("<I", pri, hdr_off + 0x10, hdr_crc)

    # Backup GPT (`0x40ace1..0x40ad24` + `prepare_gpt_backup` `0x40ebf4`):
    # Sectors 0..31 = partition entries (`0x4000 B`), Sector 32 = backup GPT header (`0x200 B`).
    bak = bytearray(BACKUP_GPT_SECTORS * SECTOR_SIZE)  # 0x4200 B
    bak[:entries_bytes] = pri[entries_off : entries_off + entries_bytes]
    bak_hdr_off = entries_bytes  # 0x4000
    bak[bak_hdr_off : bak_hdr_off + SECTOR_SIZE] = pri[hdr_off : hdr_off + SECTOR_SIZE]
    # Swap `my_lba` (`+0x18`) and `alternate_lba` (`+0x20`), update `partition_entry_lba` (`+0x48` = `backup_lba - 32`).
    struct.pack_into("<QQ", bak, bak_hdr_off + 0x18, backup_lba, 1)
    struct.pack_into("<Q", bak, bak_hdr_off + 0x48, backup_lba - 32)
    struct.pack_into("<I", bak, bak_hdr_off + 0x10, 0)
    bak_hdr_crc = crc32_le(bytes(bak[bak_hdr_off : bak_hdr_off + 0x5C]))
    struct.pack_into("<I", bak, bak_hdr_off + 0x10, bak_hdr_crc)

    return bytes(pri), bytes(bak)


def parse_ulog_blob(ulog_bytes: bytes) -> dict:
    """Decode `BAR2 + 0x40000` firmware boot log (`magic == 0x52424248` `"HBBR"`)."""
    if len(ulog_bytes) < 24:
        return {"valid": False, "reason": "truncated"}
    magic, buf_len, wr_off, wrapped = struct.unpack_from("<IIII", ulog_bytes, 0)
    if magic != ULOG_MAGIC:
        return {"valid": False, "magic_hex": f"0x{magic:08x}"}
    max_body = min(buf_len, len(ulog_bytes) - 0x40) if len(ulog_bytes) > 0x40 else 0
    body = ulog_bytes[0x40 : 0x40 + max(0, min(wr_off if not wrapped else max_body, max_body))]
    text = body.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    fs_mount_done = (
        "fs_mount_oneshot" in text
        or "mount sd success" in text
        or "mount sd ok" in text
    )
    return {
        "valid": True,
        "magic_hex": f"0x{magic:08x}",
        "buf_len": buf_len,
        "wr_off": wr_off,
        "wrapped": wrapped,
        "line_count": len(lines),
        "fs_mount_done": fs_mount_done,
        "tail_lines": lines[-10:],
    }


class FwLoaderBackend:
    """Abstract hardware/simulation backend for `load_firmware`."""

    def open_session(self, *, need_bar2: bool = False) -> None:
        raise NotImplementedError

    def close_session(self) -> None:
        raise NotImplementedError

    def read_bar0_u32(self, offset: int) -> int:
        raise NotImplementedError

    def read_bar0_bytes(self, offset: int, length: int) -> bytes:
        raise NotImplementedError

    def write_bar0_bytes(self, offset: int, data: bytes) -> None:
        raise NotImplementedError

    def sync_obj_info(self) -> None:
        raise NotImplementedError

    def read_bar2_bytes(self, offset: int, length: int) -> bytes:
        raise NotImplementedError

    def alloc_coherent_1m(self) -> int:
        raise NotImplementedError

    def free_coherent_1m(self) -> None:
        raise NotImplementedError

    def dma_write_to_ep(self, data: bytes, ep_paddr: int) -> None:
        raise NotImplementedError


class RealFwLoaderBackend(FwLoaderBackend):
    """Real `/dev/pcie-rkep-0000:02:00.0` backend using stock `pcie-rkep` ioctls and BAR0/BAR2."""

    def __init__(self, dev_path: str = DEFAULT_DEV) -> None:
        self.dev_path = dev_path
        self.fd: int = -1
        self.bar0_mm: mmap.mmap | None = None
        self.bar2_mm: mmap.mmap | None = None
        self.coh_mm: mmap.mmap | None = None
        self.coh_phys: int = 0
        self.coh_size: int = 0

    def open_session(self, *, need_bar2: bool = False) -> None:
        self.close_session()
        self.fd = os.open(self.dev_path, os.O_RDWR | os.O_CLOEXEC)
        res_bar0 = bytearray(struct.pack("<i", PCIE_EP_MMAP_RESOURCE_BAR0))
        fcntl.ioctl(self.fd, PCIE_EP_SET_MMAP_RESOURCE, res_bar0, True)
        self.bar0_mm = mmap.mmap(
            self.fd, BAR0_MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, 0
        )
        if need_bar2:
            res_bar2 = bytearray(struct.pack("<i", PCIE_EP_MMAP_RESOURCE_BAR2))
            fcntl.ioctl(self.fd, PCIE_EP_SET_MMAP_RESOURCE, res_bar2, True)
            self.bar2_mm = mmap.mmap(
                self.fd, BAR2_ULOG_MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ, 0
            )

    def close_session(self) -> None:
        self.free_coherent_1m()
        if self.bar2_mm is not None:
            self.bar2_mm.close()
            self.bar2_mm = None
        if self.bar0_mm is not None:
            self.bar0_mm.close()
            self.bar0_mm = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def read_bar0_u32(self, offset: int) -> int:
        assert self.bar0_mm is not None
        return struct.unpack_from("<I", self.bar0_mm, offset)[0]

    def read_bar0_bytes(self, offset: int, length: int) -> bytes:
        assert self.bar0_mm is not None
        return bytes(self.bar0_mm[offset : offset + length])

    def write_bar0_bytes(self, offset: int, data: bytes) -> None:
        assert self.bar0_mm is not None
        # Word-aligned MMIO writes matching `cc_memcpy_toio`
        mv = memoryview(data)
        full = (len(mv) // 4) * 4
        for pos in range(0, full, 4):
            self.bar0_mm[offset + pos : offset + pos + 4] = mv[pos : pos + 4]
        if full < len(mv):
            self.bar0_mm[offset + full : offset + len(mv)] = mv[full:]

    def sync_obj_info(self) -> None:
        assert self.fd >= 0
        dummy = bytearray(struct.pack("<i", 0))
        fcntl.ioctl(self.fd, PCIE_EP_OBJ_INFO_SYNC, dummy, True)

    def read_bar2_bytes(self, offset: int, length: int) -> bytes:
        if self.bar2_mm is None:
            assert self.fd >= 0
            res_bar2 = bytearray(struct.pack("<i", PCIE_EP_MMAP_RESOURCE_BAR2))
            fcntl.ioctl(self.fd, PCIE_EP_SET_MMAP_RESOURCE, res_bar2, True)
            self.bar2_mm = mmap.mmap(
                self.fd, BAR2_ULOG_MAP_SIZE, mmap.MAP_SHARED, mmap.PROT_READ, 0
            )
        return bytes(self.bar2_mm[offset : offset + length])

    def alloc_coherent_1m(self) -> int:
        assert self.fd >= 0 and self.coh_mm is None
        param = PcieEpContinuousBufferParam(dma_addr=0, size=COHERENT_DMA_BUF_SIZE)
        fcntl.ioctl(self.fd, PCIE_EP_CONTINUOUS_BUFFER_ALLOC, param, True)
        if param.dma_addr == 0:
            raise RuntimeError("PCIE_EP_CONTINUOUS_BUFFER_ALLOC returned dma_addr=0")
        self.coh_phys = int(param.dma_addr)
        self.coh_size = int(param.size) or COHERENT_DMA_BUF_SIZE
        try:
            set_param = PcieEpContinuousBufferParam(dma_addr=self.coh_phys, size=self.coh_size)
            fcntl.ioctl(self.fd, PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER, set_param, True)
            self.coh_mm = mmap.mmap(
                self.fd, self.coh_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, 0
            )
        except Exception:
            free_param = PcieEpContinuousBufferParam(dma_addr=self.coh_phys, size=self.coh_size)
            try:
                fcntl.ioctl(self.fd, PCIE_EP_CONTINUOUS_BUFFER_FREE, free_param, True)
            finally:
                self.coh_phys = 0
                self.coh_size = 0
            raise
        return self.coh_phys

    def free_coherent_1m(self) -> None:
        if self.coh_mm is not None:
            self.coh_mm.close()
            self.coh_mm = None
        if self.coh_phys != 0 and self.fd >= 0:
            free_param = PcieEpContinuousBufferParam(dma_addr=self.coh_phys, size=self.coh_size)
            try:
                fcntl.ioctl(self.fd, PCIE_EP_CONTINUOUS_BUFFER_FREE, free_param, True)
            finally:
                self.coh_phys = 0
                self.coh_size = 0

    def dma_write_to_ep(self, data: bytes, ep_paddr: int) -> None:
        assert self.fd >= 0 and self.coh_mm is not None and self.coh_phys != 0
        n = len(data)
        rb_off = self.coh_size // 2  # 512 KiB second half for EP_TO_RC readback verification
        if n <= 0 or n > rb_off:
            raise ValueError(f"invalid DMA write length {n} (half_coh_size={rb_off})")
        self.coh_mm[:n] = data
        flush_cfg = PcieEpDmaCacheCfg(addr=self.coh_phys, size=n)
        fcntl.ioctl(self.fd, PCIE_DMA_CACHE_FLUSH, flush_cfg, True)
        # 1. RC_TO_EP (`wr=1`, `chn=1`) DMA write into MiniLoader transfer window (`ep_paddr`)
        req_wr = PcieEpDmaBlockReq(
            vir_id=0,
            chn=1,
            wr=1,
            flag=0,
            block=PcieEpDmaBlock(
                bus_paddr=ep_paddr,
                local_paddr=self.coh_phys,
                size=n,
            ),
        )
        fcntl.ioctl(self.fd, PCIE_EP_DMA_XFER_BLOCK, req_wr, True)
        # 2. EP_TO_RC (`wr=0`, `chn=1`) DMA readback + cache invalidate + byte-exact verification
        # matching Stage D2 `pcie_upgrade_tool` trace (serves as PCIe posted-write fence before 0xffa5)
        rb_phys = self.coh_phys + rb_off
        self.coh_mm[rb_off : rb_off + n] = b"\x00" * n
        flush_rb = PcieEpDmaCacheCfg(addr=rb_phys, size=n)
        fcntl.ioctl(self.fd, PCIE_DMA_CACHE_FLUSH, flush_rb, True)
        req_rd = PcieEpDmaBlockReq(
            vir_id=0,
            chn=1,
            wr=0,
            flag=0,
            block=PcieEpDmaBlock(
                bus_paddr=ep_paddr,
                local_paddr=rb_phys,
                size=n,
            ),
        )
        fcntl.ioctl(self.fd, PCIE_EP_DMA_XFER_BLOCK, req_rd, True)
        inv_rb = PcieEpDmaCacheCfg(addr=rb_phys, size=n)
        fcntl.ioctl(self.fd, PCIE_DMA_CACHE_INVALIDE, inv_rb, True)
        if bytes(self.coh_mm[rb_off : rb_off + n]) != data:
            raise RuntimeError(
                f"Stage 2 EP_TO_RC DMA readback mismatch at ep_paddr=0x{ep_paddr:x} (size={n})"
            )


class SimulatedFwBootBackend(FwLoaderBackend):
    """Deterministic card MaskROM -> MiniLoader `"BL"` -> RT-Thread `APPRDY` simulator."""

    def __init__(
        self,
        *,
        already_ready: bool = False,
        transfer_addr: int = 0x542000000,
        flash_sectors: int = 0x40000,
        flash_storage: int = 0x2,
    ) -> None:
        self.bar0 = bytearray(BAR0_MAP_SIZE)
        self.bar2 = bytearray(BAR2_ULOG_MAP_SIZE)
        self.transfer_addr = transfer_addr
        self.flash_sectors = flash_sectors
        self.flash_storage = flash_storage
        self.is_open = False
        self.coh_allocated = False
        self.coh_alloc_count = 0
        self.coh_free_count = 0
        self.bar_writes: list[dict] = []
        self.dma_staging = bytearray()
        self.dma_transfers: list[dict] = []
        self.lba_writes: list[dict] = []
        self.stage1_471_count = 0
        self.obj_sync_count = 0
        if already_ready:
            self._transition_to_apprdy()

    def _transition_to_apprdy(self) -> None:
        struct.pack_into(
            "<III",
            self.bar0,
            BAR0_OBJ_INFO_OFF,
            PCIE_EP_OBJ_INFO_MAGIC,
            2,
            RKEP_MODE_KERNEL | (RKEP_SMODE_APPRDY << 16),
        )
        msg = b"[0] I/drv.rkep: Simulated RK1828 RT-Thread firmware APPRDY\n\x00"
        struct.pack_into("<IIII", self.bar2, BAR2_ULOG_OFF, ULOG_MAGIC, 0x3FC0, len(msg), 0)
        self.bar2[BAR2_ULOG_OFF + 0x40 : BAR2_ULOG_OFF + 0x40 + len(msg)] = msg

    def open_session(self, *, need_bar2: bool = False) -> None:
        self.is_open = True

    def close_session(self) -> None:
        if self.coh_allocated:
            self.free_coherent_1m()
        self.is_open = False

    def read_bar0_u32(self, offset: int) -> int:
        return struct.unpack_from("<I", self.bar0, offset)[0]

    def read_bar0_bytes(self, offset: int, length: int) -> bytes:
        return bytes(self.bar0[offset : offset + length])

    def write_bar0_bytes(self, offset: int, data: bytes) -> None:
        self.bar0[offset : offset + len(data)] = data
        self.bar_writes.append({"offset": offset, "len": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        if offset == PROT_BASE_OFF and len(data) == 64:
            magic, _, _, addr_lo, size, addr_hi, _, _, cmd = struct.unpack_from(
                "<H2xIIIIIIHH", data, 0
            )
            addr = addr_lo | (addr_hi << 32)
            # Complete request immediately (`bit 0 = 1`, `err bits = 0`)
            struct.pack_into("<I", self.bar0, PROT_REQ_STATE_OFF, 1)
            if magic == BOOT_MAGIC_RK and cmd == CMD_DL_471:
                self.stage1_471_count += 1
                if self.stage1_471_count >= 2:
                    # Transition `BAR0 + 0x7ffc0` low 16 bits to `"BL"` (`0x4c42`)
                    struct.pack_into("<I", self.bar0, PROT_BASE_OFF, BOOT_MAGIC_BL)
            elif magic == BOOT_MAGIC_BL:
                if cmd == CMD_GET_DDR_ADDR:
                    struct.pack_into("<I", self.bar0, PROT_ACK_OFF, CMD_GET_DDR_ADDR)
                    struct.pack_into("<Q", self.bar0, PROT_FLASH_STORAGE_OFF, self.transfer_addr)
                elif cmd == CMD_GET_XFER_FACTOR:
                    struct.pack_into("<I", self.bar0, PROT_ACK_OFF, CMD_GET_XFER_FACTOR | (0xFF << 16))
                    struct.pack_into("<Q", self.bar0, PROT_XFER_ADDR_OFF, self.transfer_addr)
                elif cmd == CMD_GET_FLASH_INFO:
                    struct.pack_into("<I", self.bar0, PROT_ACK_OFF, CMD_GET_FLASH_INFO)
                    struct.pack_into("<I", self.bar0, PROT_DDR_ADDR_OFF, self.flash_sectors)
                    struct.pack_into("<I", self.bar0, PROT_FLASH_STORAGE_OFF, self.flash_storage)
                elif cmd == CMD_WRITE_LBA:
                    payload = bytes(self.dma_staging[: size * SECTOR_SIZE])
                    self.lba_writes.append(
                        {
                            "lba": addr,
                            "sectors": size,
                            "byte_len": len(payload),
                            "head16_hex": payload[:16].hex(),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }
                    )
                elif cmd == CMD_RESET_DEVICE:
                    self._transition_to_apprdy()

    def sync_obj_info(self) -> None:
        self.obj_sync_count += 1

    def read_bar2_bytes(self, offset: int, length: int) -> bytes:
        return bytes(self.bar2[offset : offset + length])

    def alloc_coherent_1m(self) -> int:
        assert not self.coh_allocated
        self.coh_allocated = True
        self.coh_alloc_count += 1
        return 0xFFB00000

    def free_coherent_1m(self) -> None:
        if self.coh_allocated:
            self.coh_allocated = False
            self.coh_free_count += 1

    def dma_write_to_ep(self, data: bytes, ep_paddr: int) -> None:
        assert self.coh_allocated
        self.dma_staging = bytearray(data)
        self.dma_transfers.append(
            {
                "ep_paddr": ep_paddr,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )


def _poll_request_complete(backend: FwLoaderBackend, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    last_val = 0
    while True:
        last_val = backend.read_bar0_u32(PROT_REQ_STATE_OFF)
        if (last_val & 0x1) != 0:
            err_code = last_val >> 3
            if err_code != 0:
                raise RuntimeError(
                    f"EP request failed at BAR0+0x7ffdc: raw=0x{last_val:08x} err={err_code}"
                )
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"EP request timed out after {timeout_s:.2f}s (BAR0+0x7ffdc=0x{last_val:08x})"
            )
        time.sleep(0.002)


def _send_bl_cmd(
    backend: FwLoaderBackend,
    cmd: int,
    *,
    addr: int = 0,
    size: int = 0,
    expect_ack_tag: int | None = None,
    timeout_s: float = 5.0,
) -> None:
    pkt = fill_up_pcie_ep_request(2, addr, size, cmd)
    backend.write_bar0_bytes(PROT_BASE_OFF, pkt)
    _poll_request_complete(backend, timeout_s)
    if expect_ack_tag is not None:
        ack_raw = backend.read_bar0_u32(PROT_ACK_OFF)
        ack_tag = ack_raw & 0xFFFF
        if ack_tag != expect_ack_tag:
            raise RuntimeError(
                f"BL ack_tag mismatch: expected 0x{expect_ack_tag:04x}, got 0x{ack_tag:04x} (raw=0x{ack_raw:08x})"
            )


def _read_bar0_u64(backend: FwLoaderBackend, offset: int) -> int:
    lo = backend.read_bar0_u32(offset)
    hi = backend.read_bar0_u32(offset + 4)
    return lo | (hi << 32)


def _inspect_ready_state(backend: FwLoaderBackend) -> dict | None:
    magic = backend.read_bar0_u32(BAR0_OBJ_INFO_OFF)
    version = backend.read_bar0_u32(BAR0_OBJ_INFO_OFF + 4)
    devmode = backend.read_bar0_u32(BAR0_OBJ_INFO_OFF + 8)
    mode = devmode & 0xFFFF
    submode = (devmode >> 16) & 0xFFFF
    if magic == PCIE_EP_OBJ_INFO_MAGIC and submode == RKEP_SMODE_APPRDY:
        backend.sync_obj_info()
        ulog_raw = backend.read_bar2_bytes(BAR2_ULOG_OFF, 0x4000)
        ulog_info = parse_ulog_blob(ulog_raw)
        return {
            "magic_hex": f"0x{magic:08x}",
            "version": version,
            "mode": mode,
            "submode_hex": f"0x{submode:04x}",
            "ulog": ulog_info,
        }
    return None


def load_firmware(
    fw_path: Path = DEFAULT_FW_PATH,
    *,
    dev_path: str = DEFAULT_DEV,
    backend: FwLoaderBackend | None = None,
    expected_sha256: str | None = EXPECTED_STOCK_FW_SHA256,
    req_timeout_s: float = 5.0,
    ready_timeout_s: float = 12.0,
    nnservice_settle_s: float | None = None,
    patch_raw_service: bool = False,
    uuid_factory: Callable[[], bytes] | None = None,
) -> dict:
    """Load `/lib/firmware/rknn3_rk1820.img` onto RK1828 in RAM (optional RawNpuService RAM patch)."""
    t_prep0 = time.monotonic()
    fw_bytes = Path(fw_path).read_bytes()
    patch_summary: dict | None = None
    if patch_raw_service:
        try:
            from tools.rk1828_raw_fw_patch import patch_rkfw_bytes
        except ImportError:
            from rk1828_raw_fw_patch import patch_rkfw_bytes  # type: ignore
        fw_bytes, patch_summary = patch_rkfw_bytes(
            fw_bytes, expected_stock_sha256=expected_sha256
        )
        parsed = parse_rkfw_image(fw_bytes, expected_sha256=None)
    else:
        parsed = parse_rkfw_image(fw_bytes, expected_sha256=expected_sha256)
    if nnservice_settle_s is None:
        nnservice_settle_s = 0.08 if patch_raw_service else 0.5
    idb_buf = build_idb_buffer(parsed)
    param_items = [it for it in parsed.rkaf_items if it.name == "parameter"]
    if len(param_items) != 1:
        raise ValueError(f"expected exactly 1 parameter item in RKAF, got {len(param_items)}")
    gpt_specs = parse_mtdparts_parameter(param_items[0].data)
    host_prep_ms = round((time.monotonic() - t_prep0) * 1000.0, 3)
    t0 = time.monotonic()

    be = backend if backend is not None else RealFwLoaderBackend(dev_path)

    # Phase 0: Upfront safe idempotency check (0 BAR writes, 0 DMA buffers if already APPRDY)
    be.open_session(need_bar2=False)
    try:
        ready = _inspect_ready_state(be)
        if ready is not None:
            return {
                "ok": True,
                "already_loaded": True,
                "fw_path": str(fw_path),
                "fw_sha256": parsed.sha256,
                "patch_raw_service": patch_raw_service,
                "patch_summary": patch_summary,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 3),
                "obj_info": ready,
            }

        # Phase 1: Stage 1 MaskROM -> MiniLoader `"BL"` (`0x4c42`)
        raw_boot = be.read_bar0_u32(PROT_BASE_OFF)
        tag16 = raw_boot & 0xFFFF
        stage1_performed = False
        if tag16 in (0x0000, BOOT_MAGIC_EP):
            stage1_performed = True
            for ent in parsed.entries_471:
                be.write_bar0_bytes(STAGE1_BAR0_PAYLOAD_OFF, ent.data)
                req = fill_up_pcie_ep_request(1, STAGE1_LEGACY_ADDR_ARG, ent.size, CMD_DL_471)
                be.write_bar0_bytes(PROT_BASE_OFF, req)
                _poll_request_complete(be, req_timeout_s)
                if ent.delay_ms > 0:
                    time.sleep(ent.delay_ms / 1000.0)
            for ent in parsed.entries_472:
                be.write_bar0_bytes(STAGE1_BAR0_PAYLOAD_OFF, ent.data)
                req = fill_up_pcie_ep_request(1, STAGE1_LEGACY_ADDR_ARG, ent.size, CMD_DL_472)
                be.write_bar0_bytes(PROT_BASE_OFF, req)
                _poll_request_complete(be, req_timeout_s)
                if ent.delay_ms > 0:
                    time.sleep(ent.delay_ms / 1000.0)

            deadline_bl = time.monotonic() + req_timeout_s
            while True:
                cur = be.read_bar0_u32(PROT_BASE_OFF) & 0xFFFF
                if cur == BOOT_MAGIC_BL:
                    break
                if time.monotonic() >= deadline_bl:
                    raise TimeoutError(
                        f"Stage 1 bootloader did not reach 'BL' (0x4c42); BAR0+0x7ffc0=0x{cur:04x}"
                    )
                time.sleep(0.005)
        elif tag16 != BOOT_MAGIC_BL:
            raise RuntimeError(
                f"unexpected initial boot state at BAR0+0x7ffc0: 0x{raw_boot:08x} (low16=0x{tag16:04x})"
            )
    finally:
        be.close_session()

    t_stage1_ms = round((time.monotonic() - t0) * 1000.0, 3)

    # Phase 2: Re-open device for Stage 2 MiniLoader `"BL"` -> RAMDisk DMA -> `MemBoot` `0xffff`
    t_s2_start = time.monotonic()
    stage2_segments: list[dict] = []
    be.open_session(need_bar2=False)
    try:
        coh_phys = be.alloc_coherent_1m()
        # Legacy/non-ELBI path (`[0x5291d0] == 0`): `0xffa7` -> `get_device_ddr_start_addr`, chunk = 128 KiB
        _send_bl_cmd(be, CMD_GET_DDR_ADDR, expect_ack_tag=CMD_GET_DDR_ADDR, timeout_s=req_timeout_s)
        transfer_addr = _read_bar0_u64(be, PROT_FLASH_STORAGE_OFF)
        if transfer_addr == 0 or transfer_addr == 0xFFFFFFFFFFFFFFFF:
            raise RuntimeError(f"invalid Stage 2 transfer_addr from 0xffa7: 0x{transfer_addr:016x}")
        chunk_size = STAGE2_DEFAULT_CHUNK_SIZE

        _send_bl_cmd(
            be, CMD_GET_FLASH_INFO, expect_ack_tag=CMD_GET_FLASH_INFO, timeout_s=req_timeout_s
        )
        flash_storage = be.read_bar0_u32(PROT_FLASH_STORAGE_OFF)

        def stream_lba_region(label: str, base_lba: int, blob: bytes, *, pad_sector: bool) -> None:
            total = len(blob)
            off = 0
            chunks = 0
            while off < total:
                take = min(chunk_size, total - off)
                piece = blob[off : off + take]
                sectors = (take + SECTOR_SIZE - 1) // SECTOR_SIZE
                if pad_sector and len(piece) < sectors * SECTOR_SIZE:
                    piece = piece + (b"\x00" * (sectors * SECTOR_SIZE - len(piece)))
                lba = base_lba + (0 if off == 0 else ((off - 1) // SECTOR_SIZE) + 1)
                be.dma_write_to_ep(piece, transfer_addr)
                _send_bl_cmd(be, CMD_WRITE_LBA, addr=lba, size=sectors, timeout_s=req_timeout_s)
                off += take
                chunks += 1
            stage2_segments.append(
                {
                    "label": label,
                    "base_lba_hex": f"0x{base_lba:x}",
                    "byte_len": total,
                    "chunks": chunks,
                }
            )

        # Write 2 copies of `idb` (`0x40a2bd..0x40a507`)
        if flash_storage == 3:
            idb_base_lba = 0x80
            idb_step_lba = (((len(idb_buf) - 1) >> 16) + 1) << 7 if len(idb_buf) > 0 else 0
        else:
            idb_base_lba = 0x40
            idb_step_lba = (((len(idb_buf) - 1) >> 19) + 1) << 10 if len(idb_buf) > 0 else 0

        for copy_idx in range(2):
            stream_lba_region(
                f"idb_copy{copy_idx}",
                idb_base_lba + copy_idx * idb_step_lba,
                idb_buf,
                pad_sector=False,
            )

        # Write RKAF items in exact package order (`parameter` -> GPT primary+backup; OS partitions)
        flash_sectors = 0
        for item in parsed.rkaf_items:
            if item.name == "ddr":
                continue
            if item.name == "parameter":
                _send_bl_cmd(
                    be,
                    CMD_GET_FLASH_INFO,
                    expect_ack_tag=CMD_GET_FLASH_INFO,
                    timeout_s=req_timeout_s,
                )
                flash_sectors = be.read_bar0_u32(PROT_DDR_ADDR_OFF)
                pri_gpt, bak_gpt = build_gpt_buffers(
                    gpt_specs, flash_sectors, uuid_factory=uuid_factory
                )
                stream_lba_region("gpt_primary", 0, pri_gpt, pad_sector=False)
                stream_lba_region(
                    "gpt_backup",
                    flash_sectors - BACKUP_GPT_SECTORS,
                    bak_gpt,
                    pad_sector=False,
                )
            else:
                stream_lba_region(item.name, item.flash_lba, item.data, pad_sector=True)

        # Trigger `MemBoot` device reset (`0xffff`)
        _send_bl_cmd(be, CMD_RESET_DEVICE, addr=0, size=0, timeout_s=req_timeout_s)
    finally:
        be.close_session()

    t_stage2_ms = round((time.monotonic() - t_s2_start) * 1000.0, 3)

    # Phase 3: Poll `BAR0 + 0x58000` for `RKEP` (`0x524b4550`) + `APPRDY` (`0x20`), sync `obj_info`,
    # and on live hardware wait for RT-Thread `fs_mount_oneshot` SD mount timeout (~5.0 s after APPRDY:
    # `00:00.668 I/mnt: mounting sd` -> `00:05.668 E/mnt: wait sd for mount timeout!`) in `BAR2 + 0x40000`
    # `ulog` before `main()` starts `NNService` (`service_id = 2`).
    t_rdy_start = time.monotonic()
    fs_mount_wait_ms = 0.0
    be.open_session(need_bar2=False)
    try:
        deadline_rdy = time.monotonic() + ready_timeout_s
        ready_info: dict | None = None
        while True:
            ready_info = _inspect_ready_state(be)
            if ready_info is not None:
                break
            if time.monotonic() >= deadline_rdy:
                m_now = be.read_bar0_u32(BAR0_OBJ_INFO_OFF)
                dm_now = be.read_bar0_u32(BAR0_OBJ_INFO_OFF + 8)
                raise TimeoutError(
                    f"RK1828 firmware did not reach APPRDY within {ready_timeout_s:.2f}s "
                    f"(magic=0x{m_now:08x}, devmode=0x{dm_now:08x})"
                )
            time.sleep(0.01)

        if not isinstance(be, SimulatedFwBootBackend) and not patch_raw_service:
            t_mnt_start = time.monotonic()
            deadline_mnt = min(deadline_rdy, t_mnt_start + 6.5)
            while not ready_info["ulog"].get("fs_mount_done"):
                if time.monotonic() >= deadline_mnt:
                    break
                time.sleep(0.05)
                ulog_raw = be.read_bar2_bytes(BAR2_ULOG_OFF, 0x4000)
                ready_info["ulog"] = parse_ulog_blob(ulog_raw)
            fs_mount_wait_ms = round((time.monotonic() - t_mnt_start) * 1000.0, 3)
    finally:
        be.close_session()

    if not ready_info["ulog"].get("valid") or ready_info["ulog"].get("line_count", 0) <= 0:
        raise RuntimeError(f"BAR2 ulog invalid or empty after APPRDY: {ready_info['ulog']}")

    t_settle_start = time.monotonic()
    if nnservice_settle_s > 0 and not isinstance(be, SimulatedFwBootBackend):
        time.sleep(nnservice_settle_s)
    settle_ms = round((time.monotonic() - t_settle_start) * 1000.0, 3)

    return {
        "ok": True,
        "already_loaded": False,
        "fw_path": str(fw_path),
        "fw_sha256": parsed.sha256,
        "patch_raw_service": patch_raw_service,
        "patch_summary": patch_summary,
        "stage1_performed": stage1_performed,
        "coh_dma_phys_hex": f"0x{coh_phys:x}",
        "transfer_addr_hex": f"0x{transfer_addr:x}",
        "flash_storage": flash_storage,
        "flash_sectors_hex": f"0x{flash_sectors:x}",
        "stage2_segments": stage2_segments,
        "timings_ms": {
            "host_prep_ms": host_prep_ms,
            "stage1_ms": t_stage1_ms,
            "stage2_ms": t_stage2_ms,
            "apprdy_wait_ms": round(max(0.0, (t_settle_start - t_rdy_start) * 1000.0 - fs_mount_wait_ms), 3),
            "fs_mount_wait_ms": fs_mount_wait_ms,
            "nnservice_settle_ms": settle_ms,
            "total_ms": round((time.monotonic() - t0) * 1000.0, 3),
        },
        "obj_info": ready_info,
    }


def _mask_gpt_uuids_and_crcs(gpt_blob: bytes, *, is_backup: bool) -> bytes:
    """Zero random UUIDs and dependent header/entry CRCs for byte-exact structural diffing."""
    b = bytearray(gpt_blob)
    if not is_backup:
        hdr_off = SECTOR_SIZE
        ent_off = 2 * SECTOR_SIZE
    else:
        hdr_off = 32 * SECTOR_SIZE
        ent_off = 0
    # Zero Header CRC32 (+0x10), Disk GUID (+0x38..+0x48), Partition Entry Array CRC32 (+0x58)
    b[hdr_off + 0x10 : hdr_off + 0x14] = b"\x00" * 4
    b[hdr_off + 0x38 : hdr_off + 0x48] = b"\x00" * 16
    b[hdr_off + 0x58 : hdr_off + 0x5C] = b"\x00" * 4
    for idx in range(128):
        eo = ent_off + idx * 128
        if b[eo : eo + 128] != b"\x00" * 128:
            b[eo : eo + 32] = b"\x00" * 32
    return bytes(b)


def compare_with_d2_capture(d2_dir: Path, fw_path: Path = DEFAULT_FW_PATH) -> dict:
    """Strictly verify `load_firmware` BAR0 writes and DMA payloads against a Stage D2 capture."""
    bar_jsonl = d2_dir / "d2_bar.jsonl"
    dma_jsonl = d2_dir / "d2_dma.jsonl"
    if not bar_jsonl.is_file() or not dma_jsonl.is_file():
        raise FileNotFoundError(f"missing d2_bar.jsonl or d2_dma.jsonl in {d2_dir}")

    d2_bars = [
        json.loads(ln) for ln in bar_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    d2_dmas = [
        json.loads(ln) for ln in dma_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    d2_writes = [ev for ev in d2_bars if ev.get("op") == "set_fw_info_write"]
    d2_reads = [ev for ev in d2_bars if ev.get("op") == "get_boot_state_read"]

    xfer_addr = 0x542000000
    for ev in d2_dmas:
        if ev.get("bus_paddr"):
            xfer_addr = int(str(ev["bus_paddr"]), 0)
            break

    # Extract real `flash_sectors` (`0x7ffa8`) and `flash_storage` (`0x7ffb0` after `0xffa4`)
    flash_sectors = 0x40000
    flash_storage = 0x2
    saw_ffa4 = False
    for ev in d2_bars:
        if ev.get("op") == "set_fw_info_write" and ev.get("size") == 64:
            idx = d2_writes.index(ev)
            fbin = d2_dir / "bar" / f"bar_write_{idx:04d}.bin"
            if fbin.is_file():
                cmd = struct.unpack_from("<H", fbin.read_bytes(), 0x1E)[0]
                saw_ffa4 = cmd == CMD_GET_FLASH_INFO
        elif saw_ffa4 and ev.get("op") == "get_boot_state_read":
            off = int(str(ev["offset"]), 0)
            val = int(str(ev["val"]), 0)
            if off == PROT_DDR_ADDR_OFF and val > 0:
                flash_sectors = val
            elif off == PROT_FLASH_STORAGE_OFF:
                flash_storage = val

    sim = SimulatedFwBootBackend(
        transfer_addr=xfer_addr,
        flash_sectors=flash_sectors,
        flash_storage=flash_storage,
    )
    res = load_firmware(fw_path, backend=sim, uuid_factory=lambda: bytes(range(16)))

    bar_mismatches: list[str] = []
    if len(sim.bar_writes) != len(d2_writes):
        bar_mismatches.append(
            f"bar_writes count mismatch: sim={len(sim.bar_writes)} vs d2={len(d2_writes)}"
        )
    for idx, (sw, dw) in enumerate(zip(sim.bar_writes, d2_writes)):
        d_off = int(str(dw["offset"]), 0)
        if sw["offset"] != d_off or sw["len"] != dw["size"] or sw["sha256"] != dw["sha256"]:
            bar_mismatches.append(
                f"bar_write[{idx}]: sim=(off=0x{sw['offset']:x},len={sw['len']},sha={sw['sha256'][:12]}) "
                f"!= d2=(off=0x{d_off:x},len={dw['size']},sha={str(dw['sha256'])[:12]})"
            )

    d2_rc_to_ep = [ev for ev in d2_dmas if ev.get("dir") in (None, "RC_TO_EP")]
    d2_ep_to_rc = [ev for ev in d2_dmas if ev.get("dir") == "EP_TO_RC"]
    dma_mismatches: list[str] = []
    if len(sim.dma_transfers) != len(d2_rc_to_ep):
        dma_mismatches.append(
            f"dma RC_TO_EP count mismatch: sim={len(sim.dma_transfers)} vs d2={len(d2_rc_to_ep)}"
        )
    if d2_ep_to_rc and len(d2_ep_to_rc) != len(d2_rc_to_ep):
        dma_mismatches.append(
            f"dma EP_TO_RC readback count mismatch: rc_to_ep={len(d2_rc_to_ep)} vs ep_to_rc={len(d2_ep_to_rc)}"
        )
    for idx, (ew, er) in enumerate(zip(d2_rc_to_ep, d2_ep_to_rc)):
        if ew.get("bus_paddr") != er.get("bus_paddr") or ew.get("size") != er.get("size"):
            dma_mismatches.append(f"dma[{idx}] readback pair mismatch: {ew} vs {er}")
    for idx, (sd, dd) in enumerate(zip(sim.dma_transfers, d2_rc_to_ep)):
        d_ep = int(str(dd["bus_paddr"]), 0)
        if sd["ep_paddr"] != d_ep or sd["size"] != dd["size"]:
            dma_mismatches.append(
                f"dma[{idx}] addr/size: sim=(0x{sd['ep_paddr']:x},{sd['size']}) != d2=(0x{d_ep:x},{dd['size']})"
            )
            continue
        # Indices 2 and 3 are Primary GPT (`0x4400`) and Backup GPT (`0x4200`) with random UUIDs
        if idx in (2, 3) and dd.get("file") and (d2_dir / dd["file"]).is_file():
            d2_gpt = (d2_dir / dd["file"]).read_bytes()
            specs = parse_mtdparts_parameter(
                [it for it in parse_rkfw_image(fw_path.read_bytes()).rkaf_items if it.name == "parameter"][0].data
            )
            pri_s, bak_s = build_gpt_buffers(specs, flash_sectors, uuid_factory=lambda: bytes(range(16)))
            sim_gpt = pri_s if idx == 2 else bak_s
            is_bak = idx == 3
            if _mask_gpt_uuids_and_crcs(sim_gpt, is_backup=is_bak) != _mask_gpt_uuids_and_crcs(
                d2_gpt, is_backup=is_bak
            ):
                dma_mismatches.append(f"dma[{idx}] GPT structural mismatch after UUID masking")
        elif sd["sha256"] != dd["sha256"]:
            dma_mismatches.append(
                f"dma[{idx}] sha256 mismatch: sim={sd['sha256'][:16]} != d2={str(dd['sha256'])[:16]}"
            )

    ok = res["ok"] and not bar_mismatches and not dma_mismatches
    return {
        "ok": ok,
        "flash_sectors_hex": f"0x{flash_sectors:x}",
        "flash_storage": flash_storage,
        "transfer_addr_hex": f"0x{xfer_addr:x}",
        "sim_bar_writes": len(sim.bar_writes),
        "d2_bar_writes": len(d2_writes),
        "d2_bar_reads": len(d2_reads),
        "sim_dma_transfers": len(sim.dma_transfers),
        "d2_rc_to_ep_transfers": len(d2_rc_to_ep),
        "d2_ep_to_rc_readbacks": len(d2_ep_to_rc),
        "d2_total_dma_ioctls": len(d2_dmas),
        "bar_mismatches": bar_mismatches,
        "dma_mismatches": dma_mismatches,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RK1828 self-contained PCIe RAM-boot firmware loader")
    ap.add_argument("--firmware", type=Path, default=DEFAULT_FW_PATH, help="Stock RKFW image path")
    ap.add_argument("--device", default=DEFAULT_DEV, help="pcie-rkep character device path")
    ap.add_argument("--ready-timeout", type=float, default=10.0, help="APPRDY wait timeout (s)")
    ap.add_argument("--check-only", action="store_true", help="Offline parse + IDB/GPT validation only")
    ap.add_argument("--patch-raw-service", action="store_true", help="Apply in-memory RawNpuService + <1s fast-boot RAM patch")
    ap.add_argument("--dry-run", action="store_true", help="Run full Stage 1+2 over SimulatedFwBootBackend")
    ap.add_argument("--verify-d2-dir", type=Path, help="Compare dry-run against a Stage D2 trace folder")
    ap.add_argument("--out", type=Path, help="Optional JSON report output path")
    args = ap.parse_args(argv)

    if args.check_only:
        raw = args.firmware.read_bytes()
        parsed = parse_rkfw_image(raw)
        idb = build_idb_buffer(parsed)
        param = [it for it in parsed.rkaf_items if it.name == "parameter"][0]
        specs = parse_mtdparts_parameter(param.data)
        pri, bak = build_gpt_buffers(specs, 0x40000, uuid_factory=lambda: bytes(range(16)))
        report = {
            "ok": True,
            "mode": "check_only",
            "fw_sha256": parsed.sha256,
            "entries_471": [{"name": e.name, "size": e.size} for e in parsed.entries_471],
            "entries_loader": [{"name": e.name, "size": e.size} for e in parsed.entries_loader],
            "idb_size": len(idb),
            "idb_magic_ascii": idb[:4].decode("ascii", errors="replace"),
            "gpt_partitions": [p.name for p in specs],
            "pri_gpt_len": len(pri),
            "bak_gpt_len": len(bak),
            "rkaf_items": [
                {"name": it.name, "lba_hex": f"0x{it.flash_lba:x}", "byte_size": it.byte_size}
                for it in parsed.rkaf_items
            ],
        }
    elif args.verify_d2_dir is not None:
        report = compare_with_d2_capture(args.verify_d2_dir, args.firmware)
    elif args.dry_run:
        sim = SimulatedFwBootBackend()
        report = load_firmware(args.firmware, backend=sim, patch_raw_service=args.patch_raw_service, uuid_factory=lambda: bytes(range(16)))
        report["sim_summary"] = {
            "bar_writes": len(sim.bar_writes),
            "dma_transfers": len(sim.dma_transfers),
            "lba_writes": sim.lba_writes,
            "coh_alloc_count": sim.coh_alloc_count,
            "coh_free_count": sim.coh_free_count,
        }
    else:
        report = load_firmware(
            args.firmware,
            dev_path=args.device,
            ready_timeout_s=args.ready_timeout,
            patch_raw_service=args.patch_raw_service,
        )

    out_txt = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
