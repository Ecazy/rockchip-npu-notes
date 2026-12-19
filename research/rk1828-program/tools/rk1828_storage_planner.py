#!/usr/bin/env python3
"""Independent P2-C1 offline storage planner for DRAM / NBUF / node2_sram.

This module is intentionally standalone: it does not change or import the existing
real-device address conversion / submission path (in particular
`rk1828_raw_device.normalize_npu_local_addr` and the Gate 4B/4C code are untouched).

Design rules (P2-B/P2-C):
  * domains are explicit: `dram`, `nbuf`, `node2_sram`;
  * NBUF is represented by its own offset (`0..0x47fff` planner window), never by the
    unresolved `0x804xxxxx` `nbuf_malloc` pointer form;
  * NBUF banks 9..11 (`0x48000..0x5ffff`, 96 KiB) are a hard reserved range;
  * the first 9 banks (`0x00000..0x47fff`, 288 KiB) are only a planning upper bound;
  * every allocation checks capacity, alignment, guard range and overlap.  Guards are
    reserved immediately before and after the data range inside the same domain window.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class Domain(str, Enum):
    DRAM = "dram"
    NBUF = "nbuf"
    NODE2_SRAM = "node2_sram"


DRAM_BANK_BASE = 0x400000000
DRAM_BANK_STRIDE = 0x40000000
DRAM_BANK_BYTES = 0x40000000
DRAM_BANK_COUNT = 8

NBUF_BASE_GLOBAL = 0x804000000
NBUF_ADDR_SHIFT = 8
NBUF_ADDR7_VALUE = NBUF_BASE_GLOBAL >> NBUF_ADDR_SHIFT  # 0x08040000
NBUF_TOTAL_BYTES = 0x60000
NBUF_BANK_BYTES = 0x8000
NBUF_BANK_COUNT = 12
NBUF_RESERVED_FIRST_BANK = 9
NBUF_RESERVED_START = NBUF_RESERVED_FIRST_BANK * NBUF_BANK_BYTES  # 0x48000
NBUF_RESERVED_BYTES = NBUF_TOTAL_BYTES - NBUF_RESERVED_START       # 0x18000
NBUF_USABLE_BYTES = NBUF_RESERVED_START                            # 0x48000, planning cap

NODE2_SRAM_BASE_GLOBAL = 0x1040000000
NODE2_SRAM_BYTES = 0x20000  # 128 KiB

DEFAULT_ALIGNMENT = 256


class StoragePlanError(ValueError):
    """Raised when a storage allocation violates domain/capacity/overlap rules."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@dataclass(frozen=True)
class Allocation:
    name: str
    domain: Domain
    offset: int
    size: int
    align: int
    guard_bytes: int
    bank_id: int | None = None

    @property
    def data_start(self) -> int:
        return self.offset

    @property
    def data_end(self) -> int:
        return self.offset + self.size

    @property
    def guard_start(self) -> int:
        return self.offset - self.guard_bytes

    @property
    def guard_end(self) -> int:
        return self.offset + self.size + self.guard_bytes

    @property
    def nbuf_bank(self) -> int | None:
        if self.domain is not Domain.NBUF:
            return None
        return self.offset // NBUF_BANK_BYTES

    @property
    def global_start(self) -> int:
        """Descriptive global address; does not alter existing device conversions."""
        if self.domain is Domain.DRAM:
            assert self.bank_id is not None
            return DRAM_BANK_BASE + self.bank_id * DRAM_BANK_STRIDE + self.offset
        if self.domain is Domain.NBUF:
            return NBUF_BASE_GLOBAL + self.offset
        return NODE2_SRAM_BASE_GLOBAL + self.offset

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["domain"] = self.domain.value
        d.update(
            {
                "data_start": self.data_start,
                "data_end": self.data_end,
                "guard_start": self.guard_start,
                "guard_end": self.guard_end,
                "nbuf_bank": self.nbuf_bank,
                "global_start": self.global_start,
            }
        )
        return d


class StoragePlanner:
    """Single-kernel, explicit-offset storage planner for offline P2-C work."""

    def __init__(
        self,
        *,
        guard_bytes: int = 0,
        nbuf_limit: int = NBUF_USABLE_BYTES,
        node2_sram_limit: int = NODE2_SRAM_BYTES,
        dram_bank_limit: int = DRAM_BANK_BYTES,
        dram_bank_count: int = DRAM_BANK_COUNT,
    ):
        if not isinstance(guard_bytes, int) or guard_bytes < 0:
            raise StoragePlanError("BAD_GUARD", "guard_bytes must be a non-negative integer")
        if not (0 < nbuf_limit <= NBUF_USABLE_BYTES):
            raise StoragePlanError(
                "BAD_NBUF_LIMIT",
                f"nbuf_limit must be in 1..{NBUF_USABLE_BYTES} (banks 9..11 are reserved)",
            )
        if not (0 < node2_sram_limit <= NODE2_SRAM_BYTES):
            raise StoragePlanError("BAD_NODE2_LIMIT", "node2_sram_limit out of range")
        if not (0 < dram_bank_limit <= DRAM_BANK_BYTES):
            raise StoragePlanError("BAD_DRAM_LIMIT", "dram_bank_limit out of range")
        if not (1 <= dram_bank_count <= DRAM_BANK_COUNT):
            raise StoragePlanError("BAD_DRAM_BANKS", "dram_bank_count out of range")
        self.guard_bytes = guard_bytes
        self.nbuf_limit = nbuf_limit
        self.node2_sram_limit = node2_sram_limit
        self.dram_bank_limit = dram_bank_limit
        self.dram_bank_count = dram_bank_count
        self._allocs: list[Allocation] = []
        self._by_name: dict[str, Allocation] = {}

    @property
    def allocations(self) -> tuple[Allocation, ...]:
        return tuple(self._allocs)

    def get(self, name: str) -> Allocation:
        try:
            return self._by_name[name]
        except KeyError as exc:
            raise StoragePlanError("UNKNOWN_ALLOCATION", f"unknown allocation {name!r}") from exc

    def _domain_limit(self, domain: Domain, bank_id: int | None) -> int:
        if domain is Domain.NBUF:
            return self.nbuf_limit
        if domain is Domain.NODE2_SRAM:
            return self.node2_sram_limit
        if bank_id is None or not (0 <= bank_id < self.dram_bank_count):
            raise StoragePlanError("BAD_DRAM_BANK", f"bank_id {bank_id!r} out of range")
        return self.dram_bank_limit

    @staticmethod
    def _same_region(a: Allocation, domain: Domain, bank_id: int | None) -> bool:
        if a.domain is not domain:
            return False
        return domain is not Domain.DRAM or a.bank_id == bank_id

    @staticmethod
    def _overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
        return a0 < b1 and b0 < a1

    def _check_region_bounds(
        self, domain: Domain, guard_start: int, guard_end: int, limit: int
    ) -> None:
        if domain is Domain.NBUF and (
            guard_start < 0 or guard_end > NBUF_RESERVED_START
        ):
            if guard_end > NBUF_RESERVED_START and guard_start < NBUF_TOTAL_BYTES:
                raise StoragePlanError(
                    "NBUF_RESERVED_REGION",
                    f"range [{guard_start:#x}, {guard_end:#x}) touches reserved banks 9..11 "
                    f"[{NBUF_RESERVED_START:#x}, {NBUF_TOTAL_BYTES:#x})",
                )
        if guard_start < 0 or guard_end > limit:
            raise StoragePlanError(
                "OUT_OF_RANGE",
                f"range [{guard_start:#x}, {guard_end:#x}) outside {domain.value} "
                f"window [0, {limit:#x})",
            )

    def allocate(
        self,
        name: str,
        domain: Domain | str,
        size: int,
        *,
        align: int = DEFAULT_ALIGNMENT,
        guard_bytes: int | None = None,
        bank_id: int | None = 0,
        fixed_offset: int | None = None,
    ) -> Allocation:
        if not isinstance(name, str) or not name:
            raise StoragePlanError("BAD_NAME", "allocation name must be a non-empty string")
        if name in self._by_name:
            raise StoragePlanError("DUPLICATE_NAME", f"allocation {name!r} already exists")
        try:
            dom = domain if isinstance(domain, Domain) else Domain(domain)
        except ValueError as exc:
            raise StoragePlanError("BAD_DOMAIN", f"unknown storage domain {domain!r}") from exc
        if not isinstance(size, int) or size <= 0:
            raise StoragePlanError("BAD_SIZE", "size must be a positive integer")
        if not isinstance(align, int) or not _is_pow2(align):
            raise StoragePlanError("BAD_ALIGN", f"align must be a power of two, got {align!r}")
        if align > NBUF_BANK_BYTES and dom is Domain.NBUF:
            # Reject obviously pointless/dangerous alignments early, but keep power-of-two check.
            raise StoragePlanError("BAD_ALIGN", "NBUF alignment exceeds one 32 KiB bank")
        guard = self.guard_bytes if guard_bytes is None else guard_bytes
        if not isinstance(guard, int) or guard < 0:
            raise StoragePlanError("BAD_GUARD", "guard_bytes must be a non-negative integer")

        if dom is Domain.DRAM:
            if bank_id is None or not isinstance(bank_id, int):
                raise StoragePlanError("BAD_DRAM_BANK", "DRAM allocations need bank_id")
            limit = self._domain_limit(dom, bank_id)
        else:
            if bank_id not in (None, 0):
                raise StoragePlanError("BAD_BANK", f"{dom.value} does not use bank_id={bank_id}")
            bank_id = None
            limit = self._domain_limit(dom, None)

        existing = [a for a in self._allocs if self._same_region(a, dom, bank_id)]

        if fixed_offset is not None:
            if not isinstance(fixed_offset, int) or fixed_offset < 0:
                raise StoragePlanError("BAD_OFFSET", "fixed_offset must be >= 0")
            if fixed_offset % align != 0:
                raise StoragePlanError(
                    "UNALIGNED_OFFSET",
                    f"offset {fixed_offset:#x} is not aligned to {align:#x}",
                )
            start = fixed_offset
            self._check_region_bounds(dom, start - guard, start + size + guard, limit)
            for a in existing:
                if self._overlap(start - guard, start + size + guard, a.guard_start, a.guard_end):
                    raise StoragePlanError(
                        "OVERLAP",
                        f"{name!r} [{start - guard:#x}, {start + size + guard:#x}) overlaps "
                        f"{a.name!r} [{a.guard_start:#x}, {a.guard_end:#x})",
                    )
        else:
            start = _align_up(guard, align)
            while True:
                res_start, res_end = start - guard, start + size + guard
                if res_end > limit:
                    self._check_region_bounds(dom, res_start, res_end, limit)
                    raise StoragePlanError(
                        "CAPACITY",
                        f"{name!r} size={size:#x} guard={guard:#x} does not fit in "
                        f"{dom.value} limit {limit:#x}",
                    )
                conflicts = [
                    a
                    for a in existing
                    if self._overlap(res_start, res_end, a.guard_start, a.guard_end)
                ]
                if not conflicts:
                    break
                start = _align_up(max(a.guard_end for a in conflicts) + guard, align)

        alloc = Allocation(
            name=name,
            domain=dom,
            offset=start,
            size=size,
            align=align,
            guard_bytes=guard,
            bank_id=bank_id,
        )
        self._allocs.append(alloc)
        self._by_name[name] = alloc
        self.validate()
        return alloc

    def validate(self) -> bool:
        names: set[str] = set()
        for i, a in enumerate(self._allocs):
            if a.name in names:
                raise StoragePlanError("DUPLICATE_NAME", f"duplicate allocation {a.name!r}")
            names.add(a.name)
            if a.align <= 0 or (a.align & (a.align - 1)):
                raise StoragePlanError("BAD_ALIGN", f"{a.name}: invalid alignment")
            if a.offset % a.align != 0:
                raise StoragePlanError("UNALIGNED_OFFSET", f"{a.name}: misaligned offset")
            if a.guard_start < 0:
                raise StoragePlanError("BAD_GUARD", f"{a.name}: guard starts before domain")
            limit = self._domain_limit(a.domain, a.bank_id)
            self._check_region_bounds(a.domain, a.guard_start, a.guard_end, limit)
            for b in self._allocs[i + 1 :]:
                if not self._same_region(a, b.domain, b.bank_id):
                    continue
                if self._overlap(a.guard_start, a.guard_end, b.guard_start, b.guard_end):
                    raise StoragePlanError(
                        "OVERLAP",
                        f"{a.name!r} overlaps {b.name!r} including guard regions",
                    )
        return True

    def locate(self, domain: Domain | str, offset: int, size: int, *, bank_id: int = 0) -> Allocation:
        dom = domain if isinstance(domain, Domain) else Domain(domain)
        if size < 0 or offset < 0:
            raise StoragePlanError("BAD_RANGE", "offset/size must be non-negative")
        for a in self._allocs:
            if a.domain is not dom:
                continue
            if dom is Domain.DRAM and a.bank_id != bank_id:
                continue
            if a.data_start <= offset and offset + size <= a.data_end:
                return a
        raise StoragePlanError(
            "UNMAPPED",
            f"no {dom.value} allocation covers offset {offset:#x} size {size:#x}"
            + (f" bank {bank_id}" if dom is Domain.DRAM else ""),
        )

    def used_bytes(self, domain: Domain | str, *, bank_id: int | None = None) -> int:
        dom = domain if isinstance(domain, Domain) else Domain(domain)
        return sum(
            a.size + 2 * a.guard_bytes
            for a in self._allocs
            if a.domain is dom and (dom is not Domain.DRAM or bank_id is None or a.bank_id == bank_id)
        )

    def summary(self) -> dict[str, Any]:
        return {
            "nbuf": {
                "total_bytes": NBUF_TOTAL_BYTES,
                "planner_limit_bytes": self.nbuf_limit,
                "reserved_start": NBUF_RESERVED_START,
                "reserved_bytes": NBUF_RESERVED_BYTES,
                "used_bytes_including_guards": self.used_bytes(Domain.NBUF),
                "free_bytes_in_planner_window": self.nbuf_limit - self.used_bytes(Domain.NBUF),
            },
            "node2_sram": {
                "total_bytes": NODE2_SRAM_BYTES,
                "used_bytes_including_guards": self.used_bytes(Domain.NODE2_SRAM),
            },
            "dram": {
                "banks": self.dram_bank_count,
                "bank_bytes": DRAM_BANK_BYTES,
                "used_bytes_by_bank": {
                    str(b): self.used_bytes(Domain.DRAM, bank_id=b)
                    for b in range(self.dram_bank_count)
                },
            },
            "allocations": [a.to_dict() for a in self._allocs],
        }
