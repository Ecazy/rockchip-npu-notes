#!/usr/bin/env python3
"""P2-E independent host validation entry for the P2-D-R3 NBUF images (offline prep).

This module is deliberately separate from the Gate runners and default submission paths.
It provides:
  * R3 archived-image loading with manifest SHA256 verification;
  * request construction bound to full external expected_* diagnostic criteria;
  * explicit result/diagnostic block clearing before every submit;
  * fail-closed resource lifecycle: pre-submit failures release buffers, while
    unknown/failed post-submit outcomes quarantine buffers instead of reusing/freeing;
  * an offline device adapter (reuses the existing P2-D machine-code simulator, does not
    extend its modeling) and a thin live RAW-device adapter for a later approved run.

One invocation handles one case only; N0 -> N2 -> N1 -> N3 remain separate archives.
All offline records keep hardware_verified=False.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import struct
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

from rk1828_nbuf_validation_diagnostics import (
    ARG_BYTES,
    ARG_OFF_SHADOW,
    CASE_IDS,
    DIAG_BYTES,
    DIAG_VERSION,
    GUARD_BYTES,
    GUARD_SENTINEL,
    NBUF_TOTAL_BYTES,
    NBUF_USABLE_BYTES,
    SHADOW_SENTINEL,
    SHADOW_VARIANT_FLAGS,
    checksum_words,
    evaluate_diagnostic,
    host_resource_lifecycle_decision,
    pack_arg_block,
    parse_diagnostic,
    pattern_bytes,
    repeated_word_bytes,
    DiagnosticError,
)
from rk1828_nbuf_validation_programs import ENTRY_OFF

PROG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_R3_ARCHIVE = PROG_ROOT / "results/2026-12-17-p2d-r3-nbuf-validation"
DEFAULT_P2F_ARCHIVE = PROG_ROOT / "results/2026-12-17-p2f-shadow-variants"
PROTOCOL_REVISION = "P2-D-R3"
P2F_PROTOCOL_REVISION = "P2-F"
MANIFEST_FORMAT = "rk1828-p2d-r3-offline-validation-v2"
P2F_MANIFEST_FORMAT = "rk1828-p2f-shadow-offline-validation-v1"
SHADOW_VARIANT_CASES = {"N1-D": "N1", "N2-D": "N2", "N3-D": "N3"}
IMAGE_WINDOW_BYTES = 0x2000
DRAM_LOCAL_LIMIT = 0x40000000
DST_GUARD_BYTE = 0x6B
DST_FILL_BYTE = 0xDD
MAX_COPY_SIZE = 65536
DEFAULT_POLL_LIMIT = 1_000_000


class HostValidationPrepError(RuntimeError):
    def __init__(self, code: str, message: str, **detail: Any):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {message}")


@dataclasses.dataclass(frozen=True)
class HostBuffer:
    name: str
    local_addr: int
    ep_paddr: int
    size: int
    bank_id: int = 0


@dataclasses.dataclass(frozen=True)
class JobOutcome:
    status: int
    raw_rc: int = 0
    task_count: int = 1
    done_mask: int = 0
    task_states: tuple[int, ...] = ()
    was_reset: tuple[bool, ...] = ()
    core_ids: tuple[int, ...] = ()
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "raw_rc": self.raw_rc,
            "task_count": self.task_count,
            "done_mask": self.done_mask,
            "task_states": list(self.task_states),
            "was_reset": list(self.was_reset),
            "core_ids": list(self.core_ids),
            "detail": self.detail,
        }


class ValidationDevice(Protocol):
    def alloc_dram(
        self, name: str, size: int, *, bank_id: int = 0, align: int = 256, zero: bool = False
    ) -> HostBuffer: ...
    def free(self, buf: HostBuffer) -> None: ...
    def dma_write(self, buf: HostBuffer, data: bytes, *, offset: int = 0) -> None: ...
    def dma_read(self, buf: HostBuffer, size: int, *, offset: int = 0) -> bytes: ...
    def dcache_maint_image(self, buf: HostBuffer, size: int) -> None: ...
    def submit_rv32(
        self, *, core_id: int, image: HostBuffer, arg: HostBuffer,
        entry_off: int = ENTRY_OFF, timeout_ms: int = 2000,
    ) -> JobOutcome: ...


class LiveValidationDevice:
    """Thin adapter around `RawNpuDevice`; never opens hardware by itself."""

    is_offline = False

    def __init__(self, raw_device: Any) -> None:
        self.device = raw_device

    def alloc_dram(
        self, name: str, size: int, *, bank_id: int = 0, align: int = 256, zero: bool = False
    ) -> HostBuffer:
        b = self.device.alloc_dram(size, bank_id=bank_id, align=align, zero=zero, track=False)
        return HostBuffer(name, int(b.local_addr), int(b.ep_paddr), int(b.size), int(bank_id))

    def free(self, buf: HostBuffer) -> None:
        self.device.free(buf.ep_paddr)

    def dma_write(self, buf: HostBuffer, data: bytes, *, offset: int = 0) -> None:
        self.device.dma_write(buf.ep_paddr, data, offset=offset)

    def dma_read(self, buf: HostBuffer, size: int, *, offset: int = 0) -> bytes:
        return self.device.dma_read(buf.ep_paddr, size, offset=offset)

    def dcache_maint_image(self, buf: HostBuffer, size: int) -> None:
        self.device.backend.dcache_maint(buf.ep_paddr, size, 2)

    def submit_rv32(
        self, *, core_id: int, image: HostBuffer, arg: HostBuffer,
        entry_off: int = ENTRY_OFF, timeout_ms: int = 2000,
    ) -> JobOutcome:
        import rk1828_raw_device as RD

        jr = self.device.raw_submit_rv32(
            core_id,
            image.ep_paddr,
            arg_buf_or_paddr=arg.ep_paddr,
            entry_off=entry_off,
            timeout_ms=timeout_ms,
            sync=True,
        )
        RD.validate_job_result(jr, expected_cores=[core_id], expected_status=0)
        return JobOutcome(
            status=int(jr.status),
            raw_rc=int(jr.raw_rc),
            task_count=int(jr.task_count),
            done_mask=int(jr.done_mask),
            task_states=tuple(int(t.task_state) for t in jr.tasks),
            was_reset=tuple(bool(t.was_reset) for t in jr.tasks),
            core_ids=tuple(int(t.core_id) for t in jr.tasks),
            detail=jr.to_diagnostic_dict(),
        )


class OfflineValidationDevice:
    """Offline device adapter reusing the existing P2-D machine-code simulator."""

    is_offline = True

    def __init__(
        self,
        *,
        pre_kick_csr_sequence: Sequence[int] = (0,),
        post_kick_csr_sequence: Sequence[int] = (0, 0x80000000, 0x80000100),
        repeat_last: bool = True,
        existing_task_active: bool = False,
        max_steps: int = 40000,
    ) -> None:
        import rk1828_nbuf_validation_audit as A

        self._A = A
        self.dram = A.SparseDram()
        self.nbuf = bytearray([0xCC]) * NBUF_TOTAL_BYTES
        # Match the P2-D offline map: keep image/header above the simulator's
        # low-register area (<0x1000) and leave room for the DRAM shadow offset.
        self.next_local = 0x10000
        self.active: dict[int, HostBuffer] = {}
        self.freed: list[int] = []
        self.pre_kick_csr_sequence = list(pre_kick_csr_sequence)
        self.post_kick_csr_sequence = list(post_kick_csr_sequence)
        self.repeat_last = bool(repeat_last)
        self.existing_task_active = bool(existing_task_active)
        self.max_steps = int(max_steps)
        self.last_job: JobOutcome | None = None
        self.last_simulator: dict[str, Any] | None = None
        self.last_result_before_submit: bytes | None = None

    def _require_active(self, buf: HostBuffer) -> None:
        if buf.local_addr not in self.active:
            raise RuntimeError(f"use of inactive/freed buffer {buf.name} local=0x{buf.local_addr:x}")

    def alloc_dram(
        self, name: str, size: int, *, bank_id: int = 0, align: int = 256, zero: bool = False
    ) -> HostBuffer:
        align = max(64, int(align))
        if size <= 0 or (align & (align - 1)) != 0:
            raise ValueError("invalid offline allocation size/alignment")
        off = (self.next_local + align - 1) & ~(align - 1)
        span = ((int(size) + 63) // 64) * 64
        self.next_local = off + span + 64
        if off + int(size) > DRAM_LOCAL_LIMIT:
            raise RuntimeError("offline DRAM window exhausted")
        fill = b"\x00" if zero else b"\xAA"
        self.dram.add_segment(off, fill * int(size))
        buf = HostBuffer(name, off, 0x400000000 + off, int(size), int(bank_id))
        self.active[off] = buf
        return buf

    def free(self, buf: HostBuffer) -> None:
        if buf.local_addr not in self.active:
            raise RuntimeError(f"double/invalid free of {buf.name} local=0x{buf.local_addr:x}")
        del self.active[buf.local_addr]
        self.freed.append(buf.local_addr)

    def dma_write(self, buf: HostBuffer, data: bytes, *, offset: int = 0) -> None:
        self._require_active(buf)
        if offset < 0 or offset + len(data) > buf.size:
            raise RuntimeError("offline DMA write out of buffer bounds")
        self.dram.write(buf.local_addr + offset, data)

    def dma_read(self, buf: HostBuffer, size: int, *, offset: int = 0) -> bytes:
        self._require_active(buf)
        if offset < 0 or offset + size > buf.size:
            raise RuntimeError("offline DMA read out of buffer bounds")
        return self.dram.read(buf.local_addr + offset, size)

    def dcache_maint_image(self, buf: HostBuffer, size: int) -> None:
        self._require_active(buf)
        _ = size

    def submit_rv32(
        self, *, core_id: int, image: HostBuffer, arg: HostBuffer,
        entry_off: int = ENTRY_OFF, timeout_ms: int = 2000,
    ) -> JobOutcome:
        _ = timeout_ms
        self._require_active(image)
        self._require_active(arg)
        # Mimic RAW_SUBMIT header patching (entry_off/core_id/arg_local).
        hdr = bytearray(self.dram.read(image.local_addr, 0x100))
        struct.pack_into("<III", hdr, 0x08, int(entry_off), int(core_id),
                         int(arg.local_addr) & 0x3FFFFFFF)
        self.dram.write(image.local_addr, bytes(hdr))
        result_buf = next((b for b in self.active.values() if b.name == "result"), None)
        if result_buf is not None:
            self.last_result_before_submit = self.dram.read(result_buf.local_addr, DIAG_BYTES)
        image_bytes = self.dram.read(image.local_addr, image.size)
        sim = self._A.Rv32ValidationSimulator(
            image=image_bytes,
            entry_off=entry_off,
            dram=self.dram,
            nbuf=self.nbuf,
            image_base=image.local_addr,
            arg_addr=arg.local_addr,
            result_addr=result_buf.local_addr if result_buf is not None else 0,
            pre_kick_csr_sequence=self.pre_kick_csr_sequence,
            post_kick_csr_sequence=self.post_kick_csr_sequence,
            repeat_last=self.repeat_last,
            existing_task_active=self.existing_task_active,
            max_steps=self.max_steps,
        )
        simres = sim.run()
        self.last_simulator = simres
        if "fault" in simres or not simres.get("completion_seen"):
            job = JobOutcome(
                status=-110,
                raw_rc=0,
                task_count=1,
                done_mask=0,
                task_states=(2,),
                was_reset=(True,),
                core_ids=(int(core_id),),
                detail={"offline_sim": simres},
            )
        else:
            job = JobOutcome(
                status=0,
                raw_rc=0,
                task_count=1,
                done_mask=1,
                task_states=(3,),
                was_reset=(False,),
                core_ids=(int(core_id),),
                detail={"offline_sim": simres},
            )
        self.last_job = job
        return job


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_r3_program(case: str, archive_root: str | Path | None = None) -> dict[str, Any]:
    """Load one archived R3 or P2-F variant image after verifying manifest/file hashes."""
    variant = case in SHADOW_VARIANT_CASES
    base_case = SHADOW_VARIANT_CASES.get(case, case)
    if base_case not in CASE_IDS:
        raise ValueError(f"unknown case {case!r}")
    if archive_root is None:
        archive_root = DEFAULT_P2F_ARCHIVE if variant else DEFAULT_R3_ARCHIVE
    root = Path(archive_root)
    expected_format = P2F_MANIFEST_FORMAT if variant else MANIFEST_FORMAT
    expected_protocol = P2F_PROTOCOL_REVISION if variant else PROTOCOL_REVISION
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise HostValidationPrepError("MANIFEST_MISSING", f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != expected_format:
        raise HostValidationPrepError(
            "MANIFEST_FORMAT_MISMATCH",
            f"format={manifest.get('format')!r} != {expected_format!r}",
        )
    if manifest.get("protocol_revision") != expected_protocol:
        raise HostValidationPrepError(
            "PROTOCOL_REVISION_MISMATCH",
            f"protocol_revision={manifest.get('protocol_revision')!r}",
        )
    if manifest.get("diagnostic_version") != DIAG_VERSION:
        raise HostValidationPrepError("DIAG_VERSION_MISMATCH", "diagnostic_version != 2")
    if manifest.get("bundle_independence_ok") is not True:
        raise HostValidationPrepError("MANIFEST_INDEPENDENCE_FAILED", "bundle_independence_ok != true")
    if manifest.get("hardware_verified") is not False:
        raise HostValidationPrepError("MANIFEST_HARDWARE_CLAIM_REJECTED", "offline manifest must stay false")
    if variant and manifest.get("same_offset_alias_isolation") != "unverified":
        raise HostValidationPrepError(
            "VARIANT_BOUNDARY_MISSING",
            "P2-F manifest must declare same_offset_alias_isolation=unverified",
        )
    entry = manifest.get("cases", {}).get(case)
    if not entry:
        raise HostValidationPrepError("CASE_MISSING_IN_MANIFEST", f"case {case} absent")
    cdir = root / entry.get("archive_dir", case)
    files = entry.get("files", {})
    if not files:
        raise HostValidationPrepError("MANIFEST_FILES_MISSING", f"no files listed for {case}")
    for name, expected_sha in files.items():
        fp = cdir / name
        if not fp.is_file():
            raise HostValidationPrepError("ARCHIVE_FILE_MISSING", f"missing {fp}")
        got = sha256_hex(fp.read_bytes())
        if got != expected_sha:
            raise HostValidationPrepError(
                "ARCHIVE_HASH_MISMATCH", f"{fp.name}: {got} != {expected_sha}",
                file=name, got=got, expected=expected_sha,
            )
    metadata = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("protocol_revision") != expected_protocol:
        raise HostValidationPrepError("METADATA_PROTOCOL_MISMATCH", "metadata protocol mismatch")
    if metadata.get("case") != case:
        raise HostValidationPrepError("METADATA_CASE_MISMATCH", f"metadata case {metadata.get('case')!r}")
    if variant:
        if not metadata.get("shadow_variant"):
            raise HostValidationPrepError("VARIANT_METADATA_MISMATCH", "shadow_variant != true")
        if metadata.get("base_case") != base_case:
            raise HostValidationPrepError("VARIANT_BASE_CASE_MISMATCH", "base_case mismatch")
        if metadata.get("shadow_mode") != "independent_dram":
            raise HostValidationPrepError("VARIANT_SHADOW_MODE_MISMATCH", "shadow_mode != independent_dram")
        if metadata.get("same_offset_alias_isolation") != "unverified":
            raise HostValidationPrepError(
                "VARIANT_BOUNDARY_MISSING",
                "metadata must keep same_offset_alias_isolation=unverified",
            )
        expected_min_flags = SHADOW_VARIANT_FLAGS
        if (int(metadata.get("flags", 0)) & expected_min_flags) != expected_min_flags:
            raise HostValidationPrepError("VARIANT_FLAGS_MISSING", "variant diagnostic flags missing")
    image = (cdir / f"{case}.image.bin").read_bytes()
    if sha256_hex(image) != metadata.get("image_sha256"):
        raise HostValidationPrepError("METADATA_IMAGE_HASH_MISMATCH", "image != metadata image_sha256")
    if len(image) > IMAGE_WINDOW_BYTES:
        raise HostValidationPrepError("IMAGE_TOO_LARGE", f"len={len(image)} > {IMAGE_WINDOW_BYTES}")
    return {
        "case": case,
        "base_case": base_case,
        "shadow_variant": variant,
        "image": image,
        "image_sha256": metadata["image_sha256"],
        "code_sha256": metadata["code_sha256"],
        "entry_off": int(metadata.get("entry_off", ENTRY_OFF)),
        "metadata": metadata,
        "archive_root": str(root),
        "archive_image_sha256": entry.get("files", {}).get(f"{case}.image.bin"),
    }


def _request_id(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _validate_inputs(case: str, *, core_id: int, seed: int, test_size: int,
                     poll_limit: int, bank_id: int) -> None:
    base_case = SHADOW_VARIANT_CASES.get(case, case)
    if base_case not in CASE_IDS:
        raise HostValidationPrepError("BAD_CASE", f"unknown case {case!r}")
    if not (0 <= core_id <= 3):
        raise HostValidationPrepError("BAD_CORE", f"core_id={core_id}")
    if not (0 <= bank_id <= 7):
        raise HostValidationPrepError("BAD_BANK", f"bank_id={bank_id}")
    if bank_id != core_id:
        raise HostValidationPrepError(
            "CORE_BANK_MISMATCH",
            f"bank_id={bank_id} must equal core_id={core_id} for RAW DRAM local address mapping",
        )
    if not (0 <= seed <= 0xFFFFFFFF):
        raise HostValidationPrepError("BAD_SEED", f"seed={seed}")
    if not (4 <= test_size <= MAX_COPY_SIZE and test_size % 4 == 0):
        raise HostValidationPrepError("BAD_SIZE", f"test_size={test_size}")
    if not (1 <= poll_limit <= 0xFFFFFFFF):
        raise HostValidationPrepError("BAD_POLL_LIMIT", f"poll_limit={poll_limit}")


def _pattern_fp16_nan_count(seed: int, test_size: int) -> int:
    vals = struct.unpack(f"<{test_size // 2}H", pattern_bytes(seed, test_size))
    return sum(1 for v in vals if (v & 0x7C00) == 0x7C00 and (v & 0x03FF) != 0)


def _ranges_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    return a0 < b1 and b0 < a1


def _choose_nbuf_offset(test_size: int) -> int:
    """Independent NBUF offset for P2-F variant (does not alias DRAM shadow)."""
    max_start = NBUF_USABLE_BYTES - GUARD_BYTES
    if test_size > max_start - GUARD_BYTES:
        raise HostValidationPrepError(
            "NBUF_RANGE_OVERFLOW", "test_size exceeds NBUF usable window"
        )
    offset = 0x10000
    if offset > max_start - test_size:
        offset = GUARD_BYTES
    if offset > max_start - test_size:
        raise HostValidationPrepError("NBUF_RANGE_OVERFLOW", "no safe NBUF offset")
    return offset


def _choose_unused_offset(buffers: dict[str, HostBuffer], test_size: int) -> int:
    """N0 does not read DRAM shadow; choose a safe in-window offset disjoint from buffers."""
    max_start = NBUF_USABLE_BYTES - GUARD_BYTES
    if test_size > max_start - GUARD_BYTES:
        raise HostValidationPrepError(
            "NBUF_RANGE_OVERFLOW",
            f"test_size={test_size} exceeds NBUF usable window",
        )
    occupied = [
        (b.local_addr, b.local_addr + b.size) for b in buffers.values()
    ]
    dst_payload = (buffers["dst"].local_addr + GUARD_BYTES,
                   buffers["dst"].local_addr + GUARD_BYTES + test_size)
    occupied.append(dst_payload)
    offset = GUARD_BYTES
    while offset <= max_start - test_size:
        if all(not _ranges_overlap(offset, offset + test_size, a, b) for a, b in occupied):
            return offset
        offset += 4
    raise HostValidationPrepError(
        "NO_FREE_NBUF_OFFSET", "no safe non-overlapping NBUF test_offset found"
    )


def _check_layout(buffers: dict[str, HostBuffer], test_size: int, case: str,
                  *,
                  shadow_variant: bool = False) -> tuple[int, int]:
    """Validate host addresses before any write/submit. Returns (offset, dst_addr)."""
    base_case = SHADOW_VARIANT_CASES.get(case, case)
    for name, b in buffers.items():
        if b.local_addr < 0 or b.local_addr + b.size > DRAM_LOCAL_LIMIT:
            raise HostValidationPrepError(
                "BUFFER_LOCAL_OUT_OF_WINDOW", f"{name} local=0x{b.local_addr:x} size={b.size}",
                buffer=name,
            )
    if shadow_variant:
        offset = _choose_nbuf_offset(test_size)
        shadow_base = buffers["shadow"].local_addr
    elif base_case == "N0":
        offset = _choose_unused_offset(buffers, test_size)
        shadow_base = offset
    else:
        offset = buffers["shadow"].local_addr
        shadow_base = offset
    if offset % 4 != 0:
        raise HostValidationPrepError("SHADOW_OFFSET_UNALIGNED", f"offset=0x{offset:x}")
    if offset < GUARD_BYTES:
        raise HostValidationPrepError(
            "SHADOW_OFFSET_TOO_LOW",
            f"offset=0x{offset:x} < GUARD_BYTES={GUARD_BYTES}",
            shadow_local=offset,
        )
    max_start = NBUF_USABLE_BYTES - GUARD_BYTES
    if offset > max_start:
        raise HostValidationPrepError(
            "SHADOW_OFFSET_EXCEEDS_NBUF_WINDOW",
            f"shadow DRAM local=0x{offset:x} > NBUF usable max start 0x{max_start:x}; "
            "R3 image binds DRAM shadow offset to NBUF test_offset",
            shadow_local=offset,
            max_start=max_start,
        )
    if test_size > max_start - offset:
        raise HostValidationPrepError(
            "NBUF_RANGE_OVERFLOW",
            f"test_size={test_size} > remaining {max_start - offset}",
            shadow_local=offset,
        )
    dst_addr = buffers["dst"].local_addr + GUARD_BYTES
    # Match the R3 program's pairwise ranges (the program validates shadow range even for N0).
    ranges = {
        "image": (buffers["image"].local_addr, buffers["image"].local_addr + IMAGE_WINDOW_BYTES),
        "arg": (buffers["arg"].local_addr, buffers["arg"].local_addr + ARG_BYTES),
        "result": (buffers["result"].local_addr, buffers["result"].local_addr + DIAG_BYTES),
        "src": (buffers["src"].local_addr, buffers["src"].local_addr + test_size),
        "dst": (dst_addr, dst_addr + test_size),
        "shadow": (shadow_base, shadow_base + test_size),
    }
    names = list(ranges)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = ranges[names[i]]; b = ranges[names[j]]
            if _ranges_overlap(a[0], a[1], b[0], b[1]):
                raise HostValidationPrepError(
                    "PAIRWISE_OVERLAP",
                    f"{names[i]} [0x{a[0]:x},0x{a[1]:x}) overlaps {names[j]} [0x{b[0]:x},0x{b[1]:x})",
                )
    return offset, dst_addr


def _job_ok(job: JobOutcome, core_id: int) -> bool:
    return bool(
        job.status == 0
        and job.raw_rc == 0
        and job.task_count == 1
        and (job.done_mask & 1) == 1
        and job.task_states == (3,)
        and job.was_reset == (False,)
        and job.core_ids == (core_id,)
    )


def _free_all(device: ValidationDevice, buffers: dict[str, HostBuffer]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for name, buf in reversed(list(buffers.items())):
        try:
            device.free(buf)
        except Exception as exc:  # pragma: no cover - fault-injection path
            errors.append({"buffer": name, "error": f"{type(exc).__name__}: {exc}"})
    return errors


def _release_state(errors: list[dict[str, str]], had_buffers: bool) -> str:
    if not had_buffers:
        return "none"
    return "release_error" if errors else "released"


def _write_json_fsync(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _phase(out_dir: str | Path | None, result: dict[str, Any], name: str,
           **fields: Any) -> None:
    rec: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "time_epoch": round(time.time(), 6),
        "phase": name,
    }
    rec.update(fields)
    result.setdefault("phase_trace", []).append(rec)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n"
        with (out / "phases.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())


def _persist_frontier(out_dir: str | Path | None, result: dict[str, Any]) -> None:
    """Persist request/result frontier so a blocked submit still leaves complete evidence."""
    if out_dir is None:
        return
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    request = result.get("request")
    if request is not None:
        _write_json_fsync(out / "request.json", request)
        result["request_persisted_before_submit"] = True
    _write_json_fsync(out / "result.json", result)


def _base_result(case: str, request_id: str | None, *, hardware_verified: bool = False) -> dict[str, Any]:
    return {
        "case": case,
        "base_case": SHADOW_VARIANT_CASES.get(case, case),
        "shadow_variant": case in SHADOW_VARIANT_CASES,
        "protocol_revision": P2F_PROTOCOL_REVISION if case in SHADOW_VARIANT_CASES else PROTOCOL_REVISION,
        "shadow_mode": "independent_dram" if case in SHADOW_VARIANT_CASES else "same_offset",
        "same_offset_alias_isolation": (
            "unverified" if case in SHADOW_VARIANT_CASES
            else ("not_applicable" if case == "N0" else "checked_by_r3_same_offset")
        ),
        "execution_mode": "offline",
        "request_id": request_id,
        "hardware_verified": hardware_verified,
        "offline_only": True,
        "ok": False,
        "stage": "init",
        "validation_success": False,
        "engine_state_known": False,
        "may_reuse_resources": False,
        "resource_state": "none",
        "reason": "",
        "request_persisted_before_submit": False,
        "result_cleared_verified": False,
        "cleared_readback_hex": None,
        "phase_trace": [],
        "request": None,
        "diagnostic_verdict": None,
        "lifecycle_decision": None,
        "diagnostic_hex": None,
        "diagnostic": None,
        "job": None,
        "external_checks": {},
        "resource_errors": [],
    }


def run_validation(
    device: ValidationDevice,
    *,
    case: str,
    archive_root: str | Path | None = None,
    seed: int = 0x12345678,
    test_size: int = 256,
    poll_limit: int = DEFAULT_POLL_LIMIT,
    core_id: int = 0,
    bank_id: int = 0,
    timeout_ms: int = 2000,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run one P2-E host validation request and return a JSON-serializable record."""
    result = _base_result(case, None)
    is_offline = bool(getattr(device, "is_offline", True))
    result["offline_only"] = is_offline
    result["execution_mode"] = "offline" if is_offline else "live"
    request: dict[str, Any] | None = None
    buffers: dict[str, HostBuffer] = {}
    nan_count = 0
    try:
        _validate_inputs(case, core_id=core_id, seed=seed, test_size=test_size,
                         poll_limit=poll_limit, bank_id=bank_id)
        base_for_check = SHADOW_VARIANT_CASES.get(case, case)
        nan_count = _pattern_fp16_nan_count(seed, test_size)
        if (not is_offline) and base_for_check in ("N0", "N1", "N3") and nan_count > 0:
            raise HostValidationPrepError(
                "PATTERN_CONTAINS_FP16_NAN",
                f"test pattern has {nan_count} FP16 NaN halfwords; DPU copy may canonicalize NaN payload",
                nan_count=nan_count,
            )
        program = load_r3_program(case, archive_root)
    except HostValidationPrepError as exc:
        result.update(stage="preflight", reason=f"{exc.code}: {exc}", error={"code": exc.code,
                      "message": str(exc), "detail": exc.detail})
        return _maybe_archive(result, out_dir, None)
    except Exception as exc:
        result.update(stage="preflight", reason=f"PREFLIGHT_ERROR: {exc}",
                      error={"code": "PREFLIGHT_ERROR", "message": str(exc)})
        return _maybe_archive(result, out_dir, None)

    result["stage"] = "preflight"
    base_case = program["base_case"]
    shadow_variant = bool(program["shadow_variant"])
    result["base_case"] = base_case
    result["shadow_variant"] = shadow_variant
    result["shadow_mode"] = (
        "independent_dram" if shadow_variant else ("not_applicable" if base_case == "N0" else "same_offset")
    )
    result["same_offset_alias_isolation"] = (
        "unverified" if shadow_variant
        else ("not_applicable" if base_case == "N0" else "checked_by_r3_same_offset")
    )
    try:
        buffers["image"] = device.alloc_dram("image", IMAGE_WINDOW_BYTES, bank_id=bank_id,
                                             align=256, zero=True)
        buffers["arg"] = device.alloc_dram("arg", ARG_BYTES, bank_id=bank_id, align=256, zero=True)
        buffers["result"] = device.alloc_dram("result", DIAG_BYTES, bank_id=bank_id, align=256, zero=True)
        buffers["src"] = device.alloc_dram("src", test_size, bank_id=bank_id, align=256, zero=False)
        buffers["dst"] = device.alloc_dram("dst", test_size + 2 * GUARD_BYTES, bank_id=bank_id,
                                           align=256, zero=False)
        if base_case != "N0" or shadow_variant:
            buffers["shadow"] = device.alloc_dram("shadow", test_size, bank_id=bank_id,
                                                  align=256, zero=False)
        offset, dst_addr = _check_layout(buffers, test_size, case, shadow_variant=shadow_variant)
    except HostValidationPrepError as exc:
        result["resource_errors"] = _free_all(device, buffers)
        result.update(stage="preflight",
                      resource_state=_release_state(result["resource_errors"], bool(buffers)),
                      reason=f"{exc.code}: {exc}", resource_names=sorted(buffers),
                      error={"code": exc.code, "message": str(exc), "detail": exc.detail})
        _phase(out_dir, result, "preflight.error", code=exc.code,
               resource_state=result["resource_state"])
        return _maybe_archive(result, out_dir, None)
    except Exception as exc:
        result["resource_errors"] = _free_all(device, buffers)
        result.update(stage="preflight",
                      resource_state=_release_state(result["resource_errors"], bool(buffers)),
                      reason=f"ALLOC_OR_PREFLIGHT_FAILED: {exc}",
                      error={"code": "ALLOC_OR_PREFLIGHT_FAILED", "message": str(exc)})
        _phase(out_dir, result, "preflight.alloc_error", resource_state=result["resource_state"])
        return _maybe_archive(result, out_dir, None)

    pattern = pattern_bytes(seed, test_size)
    words = list(struct.unpack(f"<{test_size // 4}I", pattern))
    pattern_checksum = checksum_words(words)
    shadow_bytes = repeated_word_bytes(SHADOW_SENTINEL, test_size)
    shadow_checksum = checksum_words([SHADOW_SENTINEL] * (test_size // 4))
    arg_bytes = bytearray(pack_arg_block(
        case=base_case,
        result_addr=buffers["result"].local_addr,
        test_offset=offset,
        test_size=test_size,
        src_addr=buffers["src"].local_addr,
        dst_addr=dst_addr,
        seed=seed,
        poll_limit=poll_limit,
        guard_bytes=GUARD_BYTES,
        sentinel=SHADOW_SENTINEL,
    ))
    if shadow_variant:
        struct.pack_into("<I", arg_bytes, ARG_OFF_SHADOW,
                         buffers["shadow"].local_addr & 0xFFFFFFFF)
    arg_blob = bytes(arg_bytes)
    request_payload: dict[str, Any] = {
        "case": case,
        "base_case": base_case,
        "shadow_variant": shadow_variant,
        "shadow_mode": result["shadow_mode"],
        "same_offset_alias_isolation": result["same_offset_alias_isolation"],
        "core_id": core_id,
        "bank_id": bank_id,
        "seed": seed,
        "test_size": test_size,
        "test_offset": offset,
        "poll_limit": poll_limit,
        "guard_bytes": GUARD_BYTES,
        "expected_source_checksum": pattern_checksum,
        "expected_readback_checksum": pattern_checksum,
        "expected_shadow_checksum": shadow_checksum,
        "pattern_fp16_nan_count": nan_count,
        "image_sha256": program["image_sha256"],
        "code_sha256": program["code_sha256"],
        "archive_root": program["archive_root"],
        "addresses": {
            "image_local": buffers["image"].local_addr,
            "arg_local": buffers["arg"].local_addr,
            "result_local": buffers["result"].local_addr,
            "src_local": buffers["src"].local_addr,
            "dst_local": dst_addr,
            "shadow_local": buffers["shadow"].local_addr if "shadow" in buffers else None,
        },
        "arg_block_sha256": sha256_hex(arg_blob),
        "result_cleared_bytes": DIAG_BYTES,
        "binding": "full_expected_* + manifest/image hash + result clear before submit",
    }
    request = dict(request_payload)
    request["request_id"] = _request_id(request_payload)
    result["request_id"] = request["request_id"]
    result["request"] = request
    result["stage"] = "prepare"
    # Persist the full request before any waiting submit can block.
    _persist_frontier(out_dir, result)
    _phase(out_dir, result, "request.persisted", request_id=request["request_id"])

    try:
        image_padded = list(program["image"]) + [0] * (IMAGE_WINDOW_BYTES - len(program["image"]))
        device.dma_write(buffers["image"], bytes(image_padded))
        device.dcache_maint_image(buffers["image"], len(image_padded))
        device.dma_write(buffers["arg"], arg_blob)
        device.dma_write(buffers["src"], pattern)
        dst_blob = (
            bytes([DST_GUARD_BYTE]) * GUARD_BYTES
            + bytes([DST_FILL_BYTE]) * test_size
            + bytes([DST_GUARD_BYTE]) * GUARD_BYTES
        )
        device.dma_write(buffers["dst"], dst_blob)
        if "shadow" in buffers:
            device.dma_write(buffers["shadow"], shadow_bytes)
        # Explicitly clear the result/diagnostic block immediately before submit.
        device.dma_write(buffers["result"], b"\x00" * DIAG_BYTES)
    except Exception as exc:
        result["resource_errors"] = _free_all(device, buffers)
        result.update(stage="prepare",
                      resource_state=_release_state(result["resource_errors"], bool(buffers)),
                      reason=f"PREPARE_WRITE_FAILED: {exc}",
                      error={"code": "PREPARE_WRITE_FAILED", "message": str(exc)})
        _phase(out_dir, result, "prepare.error", error=str(exc),
               resource_state=result["resource_state"])
        return _maybe_archive(result, out_dir, None)

    try:
        # Verify the clear by an actual device readback; never default this check to true.
        cleared_readback = device.dma_read(buffers["result"], DIAG_BYTES)
    except Exception as exc:
        result["resource_errors"] = _free_all(device, buffers)
        result.update(stage="prepare",
                      resource_state=_release_state(result["resource_errors"], bool(buffers)),
                      reason=f"RESULT_CLEAR_READBACK_FAILED: {exc}",
                      error={"code": "RESULT_CLEAR_READBACK_FAILED", "message": str(exc)})
        _phase(out_dir, result, "prepare.clear_readback_failed", error=str(exc),
               resource_state=result["resource_state"])
        return _maybe_archive(result, out_dir, None)

    if cleared_readback != b"\x00" * DIAG_BYTES:
        result["cleared_readback_hex"] = cleared_readback.hex()
        result["resource_errors"] = _free_all(device, buffers)
        result.update(stage="prepare",
                      resource_state=_release_state(result["resource_errors"], bool(buffers)),
                      reason="RESULT_CLEAR_VERIFY_FAILED: result block not zero after clear",
                      error={"code": "RESULT_CLEAR_VERIFY_FAILED",
                             "message": "actual readback was not all zero",
                             "readback_hex": cleared_readback.hex()})
        _phase(out_dir, result, "prepare.clear_verify_failed",
               resource_state=result["resource_state"])
        return _maybe_archive(result, out_dir, None)
    result["result_cleared_verified"] = True
    _phase(out_dir, result, "prepare.done", result_cleared_verified=True)

    result["stage"] = "submit"
    _phase(out_dir, result, "submit.enter", request_id=request["request_id"])
    _persist_frontier(out_dir, result)
    try:
        job = device.submit_rv32(
            core_id=core_id,
            image=buffers["image"],
            arg=buffers["arg"],
            entry_off=program["entry_off"],
            timeout_ms=timeout_ms,
        )
        result["job"] = job.to_dict()
        _phase(out_dir, result, "submit.returned", status=job.status,
               done_mask=job.done_mask)
    except Exception as exc:
        # Submit transport/task failure: engine state unknown -> quarantine, no free.
        result.update(stage="submit", resource_state="quarantined",
                      reason=f"SUBMIT_FAILED: {exc}",
                      error={"code": "SUBMIT_FAILED", "message": str(exc),
                             "error_type": type(exc).__name__},
                      resource_names=sorted(buffers))
        _phase(out_dir, result, "submit.error", error=str(exc),
               resource_state="quarantined")
        _persist_frontier(out_dir, result)
        return _maybe_archive(result, out_dir, None)

    if not _job_ok(job, core_id):
        result.update(stage="submit", resource_state="quarantined",
                      reason="JOB_NOT_CONFIRMED_COMPLETED",
                      resource_names=sorted(buffers))
        _phase(out_dir, result, "submit.job_not_completed", resource_state="quarantined")
        _persist_frontier(out_dir, result)
        return _maybe_archive(result, out_dir, None)

    result["stage"] = "diagnostic"
    try:
        diag_bytes = device.dma_read(buffers["result"], DIAG_BYTES)
        src_after = device.dma_read(buffers["src"], test_size)
        shadow_after = (
            device.dma_read(buffers["shadow"], test_size)
            if "shadow" in buffers else shadow_bytes
        )
        dst_after = device.dma_read(buffers["dst"], test_size + 2 * GUARD_BYTES)
    except Exception as exc:
        result.update(stage="diagnostic", resource_state="quarantined",
                      reason=f"READBACK_FAILED: {exc}",
                      error={"code": "READBACK_FAILED", "message": str(exc)},
                      resource_names=sorted(buffers))
        return _maybe_archive(result, out_dir, None)

    decision = host_resource_lifecycle_decision(
        diag_bytes,
        case=base_case,
        expected_seed=seed,
        expected_size=test_size,
        expected_offset=offset,
        expected_poll_limit=poll_limit,
        expected_source_checksum=pattern_checksum,
        expected_readback_checksum=pattern_checksum,
        expected_shadow_checksum=shadow_checksum,
        shadow_variant=shadow_variant,
    )
    verdict = evaluate_diagnostic(
        diag_bytes,
        case=base_case,
        scenario="normal",
        seed=seed,
        size=test_size,
        test_offset=offset,
        expected_source_checksum=pattern_checksum,
        expected_readback_checksum=pattern_checksum,
        expected_shadow_checksum=shadow_checksum,
        expected_poll_limit=poll_limit,
        shadow_variant=shadow_variant,
    )
    guard = bytes([DST_GUARD_BYTE]) * GUARD_BYTES
    dst_payload = dst_after[GUARD_BYTES:GUARD_BYTES + test_size]
    expected_dst = (
        pattern if base_case in ("N0", "N3") else bytes([DST_FILL_BYTE]) * test_size
    )
    external_checks = {
        "source_unchanged": src_after == pattern,
        "shadow_unchanged": shadow_after == shadow_bytes,
        "dst_guard_before_unchanged": dst_after[:GUARD_BYTES] == guard,
        "dst_guard_after_unchanged": dst_after[GUARD_BYTES + test_size:] == guard,
        "dst_payload_expected": dst_payload == expected_dst,
        "result_block_cleared_before_submit": bool(result.get("result_cleared_verified")),
    }
    parsed_diag = None
    try:
        parsed_diag = parse_diagnostic(diag_bytes)
    except DiagnosticError:
        parsed_diag = None
    all_external = all(bool(v) for v in external_checks.values())
    ok = bool(decision["validation_success"] and all_external)
    result.update(
        stage="completed",
        ok=ok,
        validation_success=bool(decision["validation_success"]),
        engine_state_known=bool(decision["engine_state_known"]),
        may_reuse_resources=bool(decision["may_reuse_resources"] and all_external),
        reason=decision["reason"] if all_external else
        f"{decision['reason']}; external_checks_failed:{[k for k, v in external_checks.items() if not v]}",
        lifecycle_decision=decision,
        diagnostic_verdict=verdict.to_dict(),
        diagnostic_hex=diag_bytes.hex(),
        diagnostic=parsed_diag,
        external_checks=external_checks,
        resource_names=sorted(buffers),
    )
    if ok and result["may_reuse_resources"]:
        result["resource_errors"] = _free_all(device, buffers)
        result["resource_state"] = _release_state(result["resource_errors"], True)
        if result["resource_errors"]:
            result["ok"] = False
            result["may_reuse_resources"] = False
    else:
        # Conservative lifecycle: do not free/reuse buffers after failed/unconfirmed validation.
        result["resource_state"] = "quarantined"
    result["hardware_verified"] = bool((not is_offline) and result["ok"])
    _phase(out_dir, result, "result.done", ok=result["ok"],
           resource_state=result["resource_state"],
           validation_success=result["validation_success"])
    return _maybe_archive(result, out_dir, diag_bytes)


def _maybe_archive(result: dict[str, Any], out_dir: str | Path | None,
                   diag_bytes: bytes | None) -> dict[str, Any]:
    if out_dir is not None:
        write_validation_archive(out_dir, result, diag_bytes)
    return result


def write_validation_archive(out_dir: str | Path, result: dict[str, Any],
                             diag_bytes: bytes | None = None) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    request = result.get("request")
    if request is not None:
        (out / "request.json").write_text(
            json.dumps(request, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if diag_bytes is not None:
        (out / "diagnostic.bin").write_bytes(diag_bytes)
    (out / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    mode = result.get("execution_mode", "offline")
    boundary = (
        "P2-F decoupled DRAM shadow: same_offset_alias_isolation=unverified; "
        "this does not replace the original R3 same-offset isolation criterion."
        if result.get("shadow_variant") else
        ("R3 N0 baseline has no DRAM shadow." if result.get("base_case") == "N0"
         else "R3 same-offset shadow criterion.")
    )
    note = (
        "Live hardware run record (health oracle before/after is in this directory)."
        if mode == "live" else
        "Offline host-entry record; does not establish NBUF hardware access."
    )
    readme = (
        "<!-- claims-header -->\n\n"
        f"# P2-E Host Validation Entry ({result.get('case')})\n\n"
        f"- `execution_mode`: `{mode}`\n"
        f"- `request_id`: `{result.get('request_id')}`\n"
        f"- `ok`: `{result.get('ok')}`\n"
        f"- `validation_success`: `{result.get('validation_success')}`\n"
        f"- `engine_state_known`: `{result.get('engine_state_known')}`\n"
        f"- `may_reuse_resources`: `{result.get('may_reuse_resources')}`\n"
        f"- `resource_state`: `{result.get('resource_state')}`\n"
        f"- `hardware_verified`: `{result.get('hardware_verified', False)}`\n"
        f"- `shadow_mode`: `{result.get('shadow_mode')}`\n"
        f"- `same_offset_alias_isolation`: `{result.get('same_offset_alias_isolation')}`\n"
        f"- `reason`: `{result.get('reason')}`\n\n"
        f"- Evidence boundary: {boundary}\n"
        f"- {note}\n\n"
        f"Authoritative claims ledger: [`CLAIMS.md`]({os.path.relpath(PROG_ROOT / 'CLAIMS.md', out)}).\n"
    )
    (out / "README.md").write_text(readme, encoding="utf-8")
    return {p.name: sha256_hex(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-E independent single-case NBUF host validation entry")
    ap.add_argument("--case", required=True, choices=["N0", "N1", "N2", "N3", "N1-D", "N2-D", "N3-D"])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="offline machine-code simulator adapter")
    mode.add_argument("--live", action="store_true", help="explicit live RAW device run (single case only)")
    ap.add_argument("--archive-root", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0x12345678)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--poll-limit", type=int, default=DEFAULT_POLL_LIMIT)
    ap.add_argument("--core-id", type=int, default=0)
    ap.add_argument("--bank-id", type=int, default=0)
    ap.add_argument("--timeout-ms", type=int, default=2000)
    ap.add_argument("--device", default="/dev/pcie-rkep-0000:02:00.0")
    args = ap.parse_args(argv)

    raw = None
    if args.offline:
        device: ValidationDevice = OfflineValidationDevice()
    else:
        import rk1828_raw_device as RD

        raw = RD.RawNpuDevice(dev_path=args.device)
        raw.open()
        device = LiveValidationDevice(raw)
    try:
        archive_root = args.archive_root
        if archive_root is None:
            archive_root = DEFAULT_P2F_ARCHIVE if args.case in SHADOW_VARIANT_CASES else DEFAULT_R3_ARCHIVE
        result = run_validation(
            device,
            case=args.case,
            archive_root=archive_root,
            seed=args.seed,
            test_size=args.size,
            poll_limit=args.poll_limit,
            core_id=args.core_id,
            bank_id=args.bank_id,
            timeout_ms=args.timeout_ms,
            out_dir=args.out_dir,
        )
    finally:
        if raw is not None:
            try:
                raw.close()
            except Exception:
                pass
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
