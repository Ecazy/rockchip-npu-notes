#!/usr/bin/env python3
"""P2-D3 independent diagnostic block format and acceptance criteria for N0..N3.

The RV32 validation programs write a fixed 128-byte (32-word, little-endian)
diagnostic block into a DRAM result buffer.  This module is the single source of
truth for that binary layout, the deterministic pattern checksum, and the
offline acceptance verdict.  All verdicts carry hardware_verified=False.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any

ARG_MAGIC = int.from_bytes(b"NBVA", "little")
DIAG_MAGIC = int.from_bytes(b"NBFV", "little")
CLEANUP_MAGIC = int.from_bytes(b"CLNP", "little")
TIMEOUT_FINAL_MAGIC = int.from_bytes(b"TMOE", "little")
DIAG_VERSION = 2
ARG_BYTES = 64
DIAG_BYTES = 128
GUARD_BYTES = 256
GUARD_SENTINEL = 0xA5A55A5A
MAX_COPY_SIZE = 65536
SHADOW_SENTINEL = 0x5A5AA5A5
PATTERN_STEP = 0x9E3779B9
MASK32 = 0xFFFFFFFF

DEFAULT_AXI_SEL = 0x2AAA4
DEFAULT_ADDR_SEL = 0
DEFAULT_ADDR7 = 0
NBUF_BASE_GLOBAL = 0x804000000
NBUF_ADDR7_VALUE = 0x08040000
NBUF_USABLE_BYTES = 0x48000
NBUF_TOTAL_BYTES = 0x60000

# argument block offsets (DRAM-local address supplied by raw header +0x10)
ARG_OFF_MAGIC = 0x00
ARG_OFF_CASE = 0x04
ARG_OFF_RESULT = 0x08
ARG_OFF_OFFSET = 0x0C
ARG_OFF_SIZE = 0x10
ARG_OFF_SRC = 0x14
ARG_OFF_DST = 0x18
ARG_OFF_SEED = 0x1C
ARG_OFF_POLL_LIMIT = 0x20
ARG_OFF_GUARD = 0x24
ARG_OFF_SENTINEL = 0x28  # R3 reserved / shadow sentinel documentation
ARG_OFF_SHADOW = 0x28    # P2-F decoupled variant: host-allocated DRAM shadow address
ARG_OFF_RESERVED = 0x2C

# diagnostic block word offsets
D_OFF_MAGIC = 0x00
D_OFF_VERSION = 0x04
D_OFF_CASE = 0x08
D_OFF_STATUS = 0x0C
D_OFF_STAGE = 0x10
D_OFF_EVIDENCE = 0x14
D_OFF_FLAGS = 0x18
D_OFF_TEST_OFFSET = 0x1C
D_OFF_TEST_SIZE = 0x20
D_OFF_GUARD_BYTES = 0x24
D_OFF_POLL_LIMIT = 0x28
D_OFF_POLL_ITERS = 0x2C
D_OFF_LAST_CSR = 0x30
D_OFF_EXIT_PATH = 0x34
D_OFF_RESTORE_AXI = 0x38
D_OFF_RESTORE_ADDR_SEL = 0x3C
D_OFF_RESTORE_ADDR7 = 0x40
D_OFF_CLEANUP_MAGIC = 0x44
D_OFF_SOURCE_CKSUM = 0x48
D_OFF_READBACK_CKSUM = 0x4C
D_OFF_SHADOW_CKSUM = 0x50
D_OFF_GUARD_BEFORE_WORD = 0x54
D_OFF_GUARD_AFTER_WORD = 0x58
D_OFF_BOUNDS_OK = 0x5C
D_OFF_READBACK_OK = 0x60
D_OFF_SHADOW_OK = 0x64
D_OFF_GUARD_OK = 0x68
D_OFF_RESERVED = 0x6C
D_OFF_AUX0 = 0x70
D_OFF_TASK_STATE = 0x74
D_OFF_RESTORE_PERFORMED = 0x78
D_OFF_ACK_PERFORMED = 0x7C

STATUS_PASS = 0
STATUS_ABNORMAL_ARG = 1
STATUS_POLL_TIMEOUT = 2
STATUS_DATA_MISMATCH = 3
STATUS_ISOLATION_FAIL = 4
STATUS_GUARD_FAIL = 5
STATUS_READINESS_TIMEOUT = 6

STATUS_NAMES = {
    STATUS_PASS: "pass",
    STATUS_ABNORMAL_ARG: "abnormal_arg",
    STATUS_POLL_TIMEOUT: "poll_timeout",
    STATUS_DATA_MISMATCH: "data_mismatch",
    STATUS_ISOLATION_FAIL: "isolation_fail",
    STATUS_GUARD_FAIL: "guard_fail",
    STATUS_READINESS_TIMEOUT: "readiness_timeout",
}

TASK_NOT_STARTED = 0
TASK_COMPLETED = 1
TASK_TIMEOUT_UNKNOWN = 2
TASK_EXISTING_UNKNOWN = 3
TASK_STATE_NAMES = {
    0: "not_started",
    1: "completed",
    2: "timeout_unknown",
    3: "existing_unknown",
}

EXIT_NORMAL = 0
EXIT_POLL_TIMEOUT = 1
EXIT_ABNORMAL = 2
EXIT_READINESS_TIMEOUT = 3
EXIT_NAMES = {0: "normal", 1: "poll_timeout", 2: "abnormal", 3: "readiness_timeout"}

STAGE_VALIDATE = 1
STAGE_INIT = 10
STAGE_PREP = 20
STAGE_CONFIG = 30
STAGE_POLL = 40
STAGE_CHECK = 50
STAGE_DONE = 90
STAGE_TIMEOUT = 91
STAGE_ABNORMAL = 92
STAGE_GUARD_FAIL = 93
STAGE_DATA_FAIL = 94
STAGE_READINESS_TIMEOUT = 96

CASE_IDS = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}
CASE_FROM_ID = {v: k for k, v in CASE_IDS.items()}

EVIDENCE_VERIFIED_DEVICE = 0
EVIDENCE_VENDOR_STATIC = 1
EVIDENCE_PROVISIONAL = 2
EVIDENCE_NAMES = {
    0: "verified_device_existing",
    1: "vendor_static",
    2: "provisional_assumed",
}
CASE_EVIDENCE = {
    "N0": EVIDENCE_VERIFIED_DEVICE,
    "N1": EVIDENCE_VENDOR_STATIC,
    "N2": EVIDENCE_VENDOR_STATIC,
    "N3": EVIDENCE_PROVISIONAL,
}
EVIDENCE_CASE = {v: k for k, v in CASE_EVIDENCE.items()}

FLAG_ASSUMED_CAPABILITY = 1 << 0
FLAG_DEPENDS_N2_OBSERVER = 1 << 1
FLAG_REQUIRES_HW_VALIDATION = 1 << 2
FLAG_SHADOW_INDEPENDENT = 1 << 3
FLAG_ALIAS_ISOLATION_UNVERIFIED = 1 << 4
SHADOW_VARIANT_FLAGS = FLAG_SHADOW_INDEPENDENT | FLAG_ALIAS_ISOLATION_UNVERIFIED
CASE_FLAGS = {
    "N0": 0,
    "N1": FLAG_DEPENDS_N2_OBSERVER | FLAG_REQUIRES_HW_VALIDATION,
    "N2": FLAG_REQUIRES_HW_VALIDATION,
    "N3": FLAG_ASSUMED_CAPABILITY | FLAG_DEPENDS_N2_OBSERVER | FLAG_REQUIRES_HW_VALIDATION,
}

# One-way observer dependencies; N2 is independent, N1/N3 may observe through N2.
# There is no cycle and N2's verdict never depends on N1/N3.
ARTIFACT_DEPENDENCIES = {
    "N0": [],
    "N1": ["N2"],
    "N2": [],
    "N3": ["N2"],
}

# Expected DDMA configuration programmed before the tested operation.
CASE_CONFIG = {
    "N0": {"axi_sel": 0x2AAA4, "addr_sel": 0, "addr7": 0},
    "N1": {"axi_sel": 0x2EAA4, "addr_sel": 0x07000000, "addr7": 0x08040000},
    "N2": {"axi_sel": 0x3BAA4, "addr_sel": 0x70070000, "addr7": 0x08040000},
    "N3": {"axi_sel": 0x2ABA4, "addr_sel": 0x00007000, "addr7": 0x08040000},
}


class DiagnosticError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def checksum_words(words: list[int] | tuple[int, ...]) -> int:
    c = 0
    for w in words:
        c = (c + (int(w) & MASK32)) & MASK32
        c ^= (c << 5) & MASK32
        c = (c ^ (c >> 3)) & MASK32
    return c & MASK32


def pattern_bytes(seed: int, size: int) -> bytes:
    if size % 4 != 0:
        raise ValueError("size must be a multiple of 4")
    words = []
    w = int(seed) & MASK32
    for _ in range(size // 4):
        words.append(w)
        w = (w + PATTERN_STEP) & MASK32
    return struct.pack(f"<{len(words)}I", *words)


def repeated_word_bytes(word: int, size: int) -> bytes:
    if size % 4 != 0:
        raise ValueError("size must be a multiple of 4")
    return struct.pack(f"<{size // 4}I", *([int(word) & MASK32] * (size // 4)))


def pack_arg_block(
    *,
    case: str,
    result_addr: int,
    test_offset: int,
    test_size: int,
    src_addr: int,
    dst_addr: int,
    seed: int,
    poll_limit: int,
    guard_bytes: int = GUARD_BYTES,
    sentinel: int = SHADOW_SENTINEL,
) -> bytes:
    words = [0] * (ARG_BYTES // 4)
    words[ARG_OFF_MAGIC // 4] = ARG_MAGIC
    words[ARG_OFF_CASE // 4] = CASE_IDS[case]
    words[ARG_OFF_RESULT // 4] = result_addr & MASK32
    words[ARG_OFF_OFFSET // 4] = test_offset & MASK32
    words[ARG_OFF_SIZE // 4] = test_size & MASK32
    words[ARG_OFF_SRC // 4] = src_addr & MASK32
    words[ARG_OFF_DST // 4] = dst_addr & MASK32
    words[ARG_OFF_SEED // 4] = seed & MASK32
    words[ARG_OFF_POLL_LIMIT // 4] = poll_limit & MASK32
    words[ARG_OFF_GUARD // 4] = guard_bytes & MASK32
    words[ARG_OFF_SENTINEL // 4] = sentinel & MASK32
    return struct.pack(f"<{len(words)}I", *words)


def parse_diagnostic(blob: bytes) -> dict[str, Any]:
    if len(blob) < DIAG_BYTES:
        raise DiagnosticError("SHORT_BLOCK", f"need {DIAG_BYTES} bytes, got {len(blob)}")
    words = list(struct.unpack_from(f"<{DIAG_BYTES // 4}I", blob, 0))
    magic = words[D_OFF_MAGIC // 4]
    if magic != DIAG_MAGIC:
        raise DiagnosticError("BAD_MAGIC", f"0x{magic:08x} != 0x{DIAG_MAGIC:08x}")
    version = words[D_OFF_VERSION // 4]
    if version != DIAG_VERSION:
        raise DiagnosticError("BAD_VERSION", f"{version} != {DIAG_VERSION}")
    case_id = words[D_OFF_CASE // 4]
    if case_id not in CASE_FROM_ID:
        raise DiagnosticError("BAD_CASE_ID", f"case_id={case_id}")
    return {
        "words": words,
        "magic": magic,
        "version": version,
        "case": CASE_FROM_ID[case_id],
        "case_id": case_id,
        "status": words[D_OFF_STATUS // 4],
        "status_name": STATUS_NAMES.get(words[D_OFF_STATUS // 4], "unknown"),
        "stage": words[D_OFF_STAGE // 4],
        "evidence_code": words[D_OFF_EVIDENCE // 4],
        "evidence": EVIDENCE_NAMES.get(words[D_OFF_EVIDENCE // 4], "unknown"),
        "flags": words[D_OFF_FLAGS // 4],
        "test_offset": words[D_OFF_TEST_OFFSET // 4],
        "test_size": words[D_OFF_TEST_SIZE // 4],
        "guard_bytes": words[D_OFF_GUARD_BYTES // 4],
        "poll_limit": words[D_OFF_POLL_LIMIT // 4],
        "poll_iters": words[D_OFF_POLL_ITERS // 4],
        "last_csr": words[D_OFF_LAST_CSR // 4],
        "exit_path_code": words[D_OFF_EXIT_PATH // 4],
        "exit_path": EXIT_NAMES.get(words[D_OFF_EXIT_PATH // 4], "unknown"),
        "restore_axi_sel": words[D_OFF_RESTORE_AXI // 4],
        "restore_addr_sel": words[D_OFF_RESTORE_ADDR_SEL // 4],
        "restore_addr7": words[D_OFF_RESTORE_ADDR7 // 4],
        "cleanup_magic": words[D_OFF_CLEANUP_MAGIC // 4],
        "source_checksum": words[D_OFF_SOURCE_CKSUM // 4],
        "readback_checksum": words[D_OFF_READBACK_CKSUM // 4],
        "shadow_checksum": words[D_OFF_SHADOW_CKSUM // 4],
        "guard_before_word": words[D_OFF_GUARD_BEFORE_WORD // 4],
        "guard_after_word": words[D_OFF_GUARD_AFTER_WORD // 4],
        "bounds_ok": words[D_OFF_BOUNDS_OK // 4],
        "readback_ok": words[D_OFF_READBACK_OK // 4],
        "shadow_ok": words[D_OFF_SHADOW_OK // 4],
        "guard_ok": words[D_OFF_GUARD_OK // 4],
        "reserved_zero": words[D_OFF_RESERVED // 4],
        "aux0": words[D_OFF_AUX0 // 4],
        "task_state_code": words[D_OFF_TASK_STATE // 4],
        "task_state": TASK_STATE_NAMES.get(words[D_OFF_TASK_STATE // 4], "unknown"),
        "restore_performed": words[D_OFF_RESTORE_PERFORMED // 4],
        "ack_performed": words[D_OFF_ACK_PERFORMED // 4],
    }


@dataclass
class DiagnosticVerdict:
    case: str
    scenario: str
    passed: bool
    code: str
    message: str
    hardware_verified: bool = False
    evidence_level: str = "unknown"
    assumes_unverified_capability: bool = False
    prerequisites: tuple[str, ...] = ()
    checks: dict[str, bool] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "scenario": self.scenario,
            "passed": self.passed,
            "code": self.code,
            "message": self.message,
            "hardware_verified": self.hardware_verified,
            "evidence_level": self.evidence_level,
            "assumes_unverified_capability": self.assumes_unverified_capability,
            "prerequisites": list(self.prerequisites),
            "checks": dict(self.checks or {}),
        }


def evaluate_diagnostic(
    blob: bytes,
    *,
    case: str,
    scenario: str = "normal",
    seed: int | None = None,
    size: int | None = None,
    test_offset: int | None = None,
    expected_source_checksum: int | None = None,
    expected_readback_checksum: int | None = None,
    expected_shadow_checksum: int | None = None,
    expected_poll_limit: int | None = None,
    shadow_variant: bool = False,
) -> DiagnosticVerdict:
    """Apply independent per-case acceptance criteria to one P2-D-R1 diagnostic block.

    `scenario` is one of:
      * normal: post-kick CSR completed with nonzero/non-busy + ACK; safe restore;
      * poll_timeout: post-kick CSR never completed; task state unknown, NO DDMA
        restore may be claimed (restore_performed=0, timeout finalize magic);
      * abnormal: pre-start functional parameter error with a validated result address;
        task not started and safe restore performed.
    Fatal address-safety failures write no diagnostic block at all and are audited by
    the simulator rather than this parser.  All verdicts always have hardware_verified=False.
    """
    checks: dict[str, bool] = {}
    try:
        d = parse_diagnostic(blob)
    except DiagnosticError as exc:
        return DiagnosticVerdict(
            case, scenario, False, exc.code, str(exc), hardware_verified=False, checks=checks
        )
    expected_flags = CASE_FLAGS[case] | (SHADOW_VARIANT_FLAGS if shadow_variant else 0)
    checks["case_matches"] = d["case"] == case
    checks["evidence_code"] = d["evidence_code"] == CASE_EVIDENCE[case]
    checks["flags"] = d["flags"] == expected_flags
    if shadow_variant:
        checks["shadow_independent_flag"] = bool(d["flags"] & FLAG_SHADOW_INDEPENDENT)
        checks["alias_isolation_unverified_flag"] = bool(
            d["flags"] & FLAG_ALIAS_ISOLATION_UNVERIFIED
        )
    checks["reserved_zero"] = d["reserved_zero"] == 0
    if not all(checks.values()):
        bad = [k for k, v in checks.items() if not v]
        return DiagnosticVerdict(
            case, scenario, False, "COMMON_CHECK_FAILED", f"failed common checks: {bad}",
            hardware_verified=False, evidence_level=d["evidence"],
            assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
            prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
        )

    if scenario == "poll_timeout":
        checks["status_timeout"] = d["status"] == STATUS_POLL_TIMEOUT
        checks["exit_poll_timeout"] = d["exit_path_code"] == EXIT_POLL_TIMEOUT
        checks["task_state_timeout_unknown"] = d["task_state_code"] == TASK_TIMEOUT_UNKNOWN
        checks["no_restore_claimed"] = (
            d["restore_performed"] == 0
            and d["restore_axi_sel"] == 0
            and d["restore_addr_sel"] == 0
            and d["restore_addr7"] == 0
        )
        checks["timeout_final_magic"] = d["cleanup_magic"] == TIMEOUT_FINAL_MAGIC
        checks["no_ack_claimed"] = d["ack_performed"] == 0
        checks["poll_limit_respected"] = (
            d["poll_limit"] > 0 and d["poll_iters"] == d["poll_limit"]
        )
        # last_csr may be 0 (persistent zero) or busy; no nonzero requirement.
        if not all(checks.values()):
            bad = [k for k, v in checks.items() if not v]
            return DiagnosticVerdict(
                case, scenario, False, "TIMEOUT_CHECK_FAILED", f"failed timeout checks: {bad}",
                hardware_verified=False, evidence_level=d["evidence"],
                assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
                prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
            )
        return DiagnosticVerdict(
            case, scenario, True, "OFFLINE_TIMEOUT_UNCONFIRMED_PASS",
            f"{case} post-kick {scenario} correctly reported task state unknown without claiming restore",
            hardware_verified=False, evidence_level=d["evidence"],
            assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
            prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
        )

    if scenario == "readiness_timeout":
        checks["status_readiness_timeout"] = d["status"] == STATUS_READINESS_TIMEOUT
        checks["exit_readiness_timeout"] = d["exit_path_code"] == EXIT_READINESS_TIMEOUT
        checks["stage_readiness_timeout"] = d["stage"] == STAGE_READINESS_TIMEOUT
        checks["task_state_existing_unknown"] = d["task_state_code"] == TASK_EXISTING_UNKNOWN
        checks["no_restore_claimed"] = (
            d["restore_performed"] == 0
            and d["restore_axi_sel"] == 0
            and d["restore_addr_sel"] == 0
            and d["restore_addr7"] == 0
        )
        checks["timeout_final_magic"] = d["cleanup_magic"] == TIMEOUT_FINAL_MAGIC
        checks["no_ack_claimed"] = d["ack_performed"] == 0
        checks["poll_limit_respected"] = (
            d["poll_limit"] > 0 and d["poll_iters"] == d["poll_limit"]
            and (d["last_csr"] & 0x80000300) == 0x80000000
        )
        if not all(checks.values()):
            bad = [k for k, v in checks.items() if not v]
            return DiagnosticVerdict(
                case, scenario, False, "READINESS_TIMEOUT_CHECK_FAILED",
                f"failed readiness_timeout checks: {bad}",
                hardware_verified=False, evidence_level=d["evidence"],
                assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
                prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
            )
        return DiagnosticVerdict(
            case, scenario, True, "OFFLINE_READINESS_TIMEOUT_UNKNOWN_PASS",
            f"{case} entry readiness timeout reported pre-existing engine unknown without restore",
            hardware_verified=False, evidence_level=d["evidence"],
            assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
            prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
        )

    if scenario == "abnormal":
        checks["status_abnormal"] = d["status"] == STATUS_ABNORMAL_ARG
        checks["exit_abnormal"] = d["exit_path_code"] == EXIT_ABNORMAL
        checks["stage_abnormal"] = d["stage"] == STAGE_ABNORMAL
        checks["task_not_started"] = d["task_state_code"] == TASK_NOT_STARTED
        checks["safe_restore_claimed"] = (
            d["restore_performed"] == 1
            and d["restore_axi_sel"] == DEFAULT_AXI_SEL
            and d["restore_addr_sel"] == DEFAULT_ADDR_SEL
            and d["restore_addr7"] == DEFAULT_ADDR7
        )
        checks["cleanup_magic"] = d["cleanup_magic"] == CLEANUP_MAGIC
        checks["no_ack_claimed"] = d["ack_performed"] == 0
        if not all(checks.values()):
            bad = [k for k, v in checks.items() if not v]
            return DiagnosticVerdict(
                case, scenario, False, "ABNORMAL_CHECK_FAILED", f"failed abnormal checks: {bad}",
                hardware_verified=False, evidence_level=d["evidence"],
                assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
                prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
            )
        return DiagnosticVerdict(
            case, scenario, True, "OFFLINE_PRESTART_ABNORMAL_PASS",
            f"{case} pre-start abnormal path restored defaults without starting a task",
            hardware_verified=False, evidence_level=d["evidence"],
            assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
            prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
        )

    if scenario != "normal":
        return DiagnosticVerdict(
            case, scenario, False, "BAD_SCENARIO", f"unknown scenario {scenario!r}", checks=checks
        )

    checks["status_pass"] = d["status"] == STATUS_PASS
    checks["exit_normal"] = d["exit_path_code"] == EXIT_NORMAL
    checks["stage_done"] = d["stage"] == STAGE_DONE
    checks["task_completed"] = d["task_state_code"] == TASK_COMPLETED
    checks["safe_restore_claimed"] = (
        d["restore_performed"] == 1
        and d["restore_axi_sel"] == DEFAULT_AXI_SEL
        and d["restore_addr_sel"] == DEFAULT_ADDR_SEL
        and d["restore_addr7"] == DEFAULT_ADDR7
    )
    checks["cleanup_magic"] = d["cleanup_magic"] == CLEANUP_MAGIC
    expect_ack = 1 if case in ("N0", "N1", "N3") else 0
    checks["ack_performed"] = d["ack_performed"] == expect_ack
    checks["guard_bytes"] = d["guard_bytes"] == GUARD_BYTES
    checks["size_aligned_range"] = (
        4 <= d["test_size"] <= MAX_COPY_SIZE and d["test_size"] % 4 == 0
    )
    checks["offset_aligned_range"] = (
        d["test_offset"] % 4 == 0
        and GUARD_BYTES <= d["test_offset"] <= NBUF_USABLE_BYTES - GUARD_BYTES
    )
    checks["size_within_nbuf_bounds"] = (
        d["test_offset"] <= NBUF_USABLE_BYTES - GUARD_BYTES
        and d["test_size"] <= NBUF_USABLE_BYTES - GUARD_BYTES - d["test_offset"]
    )
    checks["poll_limit_positive"] = d["poll_limit"] > 0
    if expected_poll_limit is not None:
        checks["poll_limit_match"] = d["poll_limit"] == (expected_poll_limit & MASK32)
    if case in ("N0", "N1", "N3"):
        checks["poll_iters_below_limit"] = (
            d["poll_limit"] > 0 and d["poll_iters"] < d["poll_limit"]
        )
        checks["completion_csr_nonzero_nonbusy"] = (
            d["last_csr"] != 0 and (d["last_csr"] & 0x80000300) != 0x80000000
        )
    else:
        checks["no_post_kick_poll"] = (
            d["poll_limit"] > 0 and d["poll_iters"] == 0 and d["last_csr"] == 0
        )
    checks["bounds_ok"] = d["bounds_ok"] == 1
    checks["readback_ok"] = d["readback_ok"] == 1
    if size is not None:
        checks["size_match"] = d["test_size"] == size
    if test_offset is not None:
        checks["offset_match"] = d["test_offset"] == test_offset
    if seed is not None:
        checks["seed_aux"] = d["aux0"] == (seed & MASK32)
    if expected_source_checksum is not None:
        checks["source_checksum"] = d["source_checksum"] == (expected_source_checksum & MASK32)
    if expected_readback_checksum is not None:
        checks["readback_checksum"] = d["readback_checksum"] == (
            expected_readback_checksum & MASK32
        )
    if case in ("N1", "N2", "N3"):
        checks["shadow_ok"] = d["shadow_ok"] == 1
        checks["guard_ok"] = d["guard_ok"] == 1
        checks["guard_before_word"] = d["guard_before_word"] == GUARD_SENTINEL
        checks["guard_after_word"] = d["guard_after_word"] == GUARD_SENTINEL
        if expected_shadow_checksum is not None:
            checks["shadow_checksum"] = d["shadow_checksum"] == (
                expected_shadow_checksum & MASK32
            )
    else:
        # N0 has no NBUF/guard/shadow path; its diagnostic must use the fixed
        # not-applicable sentinels and zero guard/shadow checksum fields.
        checks["shadow_not_applicable"] = d["shadow_ok"] == 2
        checks["guard_not_applicable"] = d["guard_ok"] == 2
        checks["guard_before_word"] = d["guard_before_word"] == 0
        checks["guard_after_word"] = d["guard_after_word"] == 0
        checks["shadow_checksum"] = d["shadow_checksum"] == 0
    if failed := [k for k, v in checks.items() if not v]:
        return DiagnosticVerdict(
            case, scenario, False, "NORMAL_CHECK_FAILED", f"failed normal checks: {failed}",
            hardware_verified=False, evidence_level=d["evidence"],
            assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
            prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
        )
    if shadow_variant:
        pass_code = (
            "OFFLINE_AUDIT_PASS_PROVISIONAL_ALIAS_UNVERIFIED"
            if case == "N3" else "OFFLINE_AUDIT_PASS_ALIAS_UNVERIFIED"
        )
    else:
        pass_code = "OFFLINE_AUDIT_PASS_PROVISIONAL" if case == "N3" else "OFFLINE_AUDIT_PASS"
    return DiagnosticVerdict(
        case, scenario, True, pass_code,
        f"{case} normal offline diagnostic accepted; hardware_verified=False"
        + ("; same_offset_alias_isolation=unverified" if shadow_variant else ""),
        hardware_verified=False, evidence_level=d["evidence"],
        assumes_unverified_capability=bool(d["flags"] & FLAG_ASSUMED_CAPABILITY),
        prerequisites=tuple(ARTIFACT_DEPENDENCIES[case]), checks=checks,
    )


def host_resource_lifecycle_decision(
    blob: bytes | None,
    *,
    case: str | None = None,
    expected_seed: int | None = None,
    expected_size: int | None = None,
    expected_offset: int | None = None,
    expected_source_checksum: int | None = None,
    expected_readback_checksum: int | None = None,
    expected_shadow_checksum: int | None = None,
    expected_poll_limit: int | None = None,
    shadow_variant: bool = False,
) -> dict[str, Any]:
    """Host-side lifecycle rule built on the same normal verdict as evaluate_diagnostic.

    RV32 completion IRQ / jr.status==0 only means the program exited.  Resource
    reuse requires the full normal-completion consistency verdict to pass
    (case/version/status/stage/exit path, task_state/restore markers, ACK per case,
    bounds/guard/shadow/readback, expected parameters/checksums, reserved/evidence).
    Missing, malformed or self-contradictory diagnostics never validate.
    A structurally consistent completed/restored task with data-check failure keeps
    engine_state_known=True but validation_success/may_reuse_resources stay False.
    """
    def _deny(reason: str, **extra: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "validation_success": False,
            "engine_state_known": False,
            "may_reuse_resources": False,
            "reason": reason,
            "hardware_verified": False,
        }
        out.update(extra)
        return out

    if not blob:
        return _deny("NO_DIAGNOSTIC")
    try:
        d = parse_diagnostic(blob)
    except DiagnosticError as exc:
        return _deny(f"INVALID_DIAGNOSTIC:{exc.code}")
    diag_case = d["case"]
    if case is not None and diag_case != case:
        return _deny(
            "CASE_MISMATCH",
            task_state=d["task_state"],
            restore_performed=d["restore_performed"],
            cleanup_magic=d["cleanup_magic"],
        )
    seed = d["aux0"] if expected_seed is None else (expected_seed & MASK32)
    size = d["test_size"] if expected_size is None else expected_size
    expected_src = expected_source_checksum
    expected_rb = expected_readback_checksum
    expected_shadow = expected_shadow_checksum
    if isinstance(size, int) and 4 <= size <= MAX_COPY_SIZE and size % 4 == 0:
        words = list(struct.unpack(f"<{size // 4}I", pattern_bytes(seed, size)))
        pattern_cksum = checksum_words(words)
        shadow_cksum = checksum_words([SHADOW_SENTINEL] * (size // 4))
        if expected_src is None:
            expected_src = pattern_cksum
        if expected_rb is None:
            expected_rb = pattern_cksum
        if expected_shadow is None:
            expected_shadow = shadow_cksum
    verdict = evaluate_diagnostic(
        blob,
        case=diag_case,
        scenario="normal",
        seed=seed,
        size=size,
        test_offset=(d["test_offset"] if expected_offset is None else expected_offset),
        expected_source_checksum=expected_src,
        expected_readback_checksum=expected_rb,
        expected_shadow_checksum=expected_shadow,
        expected_poll_limit=expected_poll_limit,
        shadow_variant=shadow_variant,
    )
    success = bool(verdict.passed)
    expected_flags = CASE_FLAGS[diag_case] | (SHADOW_VARIANT_FLAGS if shadow_variant else 0)
    common_ok = (
        d["evidence_code"] == CASE_EVIDENCE[diag_case]
        and d["flags"] == expected_flags
        and d["reserved_zero"] == 0
    )
    lifecycle_consistent = (
        d["restore_performed"] == 1
        and d["restore_axi_sel"] == DEFAULT_AXI_SEL
        and d["restore_addr_sel"] == DEFAULT_ADDR_SEL
        and d["restore_addr7"] == DEFAULT_ADDR7
        and d["cleanup_magic"] == CLEANUP_MAGIC
    )
    completed_or_prestart = (
        (
            d["task_state_code"] == TASK_COMPLETED
            and (
                (d["status"] == STATUS_PASS
                 and d["exit_path_code"] == EXIT_NORMAL
                 and d["stage"] == STAGE_DONE)
                or (d["status"] in (STATUS_DATA_MISMATCH, STATUS_ISOLATION_FAIL, STATUS_GUARD_FAIL)
                    and d["exit_path_code"] == EXIT_ABNORMAL
                    and d["stage"] in (STAGE_GUARD_FAIL, STAGE_DATA_FAIL))
            )
        )
        or (
            d["task_state_code"] == TASK_NOT_STARTED
            and d["status"] == STATUS_ABNORMAL_ARG
            and d["exit_path_code"] == EXIT_ABNORMAL
            and d["stage"] == STAGE_ABNORMAL
        )
    )
    known_engine_state = bool(
        common_ok and lifecycle_consistent and completed_or_prestart
    )
    return {
        "validation_success": success,
        "engine_state_known": bool(success or known_engine_state),
        "may_reuse_resources": success,
        "reason": "VALIDATED_COMPLETED" if success else f"{verdict.code}:{verdict.message}",
        "diagnostic_code": verdict.code,
        "task_state": d["task_state"],
        "restore_performed": d["restore_performed"],
        "cleanup_magic": d["cleanup_magic"],
        "shadow_mode": "independent_dram" if shadow_variant else "same_offset_r3",
        "same_offset_alias_isolation": "unverified" if shadow_variant else "checked_by_r3_same_offset",
        "hardware_verified": False,
    }


def check_artifact_independence(records: dict[str, dict[str, Any]]) -> tuple[bool, list[str]]:
    """Check separate per-case archives do not create mutual-proof cycles."""
    errors: list[str] = []
    for case, rec in records.items():
        if case not in CASE_IDS:
            errors.append(f"unknown case {case!r}")
            continue
        rec_case = rec.get("case")
        if rec_case != case:
            errors.append(f"{case}: record claims case {rec_case!r}")
        if rec.get("claims_only_case", case) != case:
            errors.append(f"{case}: record claims another case capability")
        expected_deps = set(ARTIFACT_DEPENDENCIES[case])
        got_deps = set(rec.get("prerequisites", []))
        if got_deps != expected_deps:
            errors.append(f"{case}: prerequisites {sorted(got_deps)} != {sorted(expected_deps)}")
        if rec.get("hardware_verified") is not False:
            errors.append(f"{case}: offline artifact must keep hardware_verified=False")
    # Detect cycles in the dependency graph (currently N1/N3 -> N2 only).
    def visit(node: str, stack: set[str]) -> None:
        if node in stack:
            errors.append(f"dependency cycle at {node}")
            return
        stack.add(node)
        for dep in ARTIFACT_DEPENDENCIES.get(node, []):
            visit(dep, stack)
        stack.remove(node)

    for case in ARTIFACT_DEPENDENCIES:
        visit(case, set())
    return (not errors), errors
