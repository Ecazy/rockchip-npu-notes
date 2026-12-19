#!/usr/bin/env python3
"""Independent P2-C2 compile-time storage-domain / DDMA path contract checker.

The checker is intentionally separate from `rk1828_raw_device.py` and the existing
`RawNpuDevice` submission path.  It describes the conservative P2-C rules:

  * every operand names a domain (`dram`, `nbuf`, `node2_sram`) and a DDMA port;
  * all operands sharing one port in one kick must be in the same domain (therefore
    DPU_RDMA reads cannot mix DRAM and NBUF: N4 is rejected by default);
  * independent read and write ports may choose different domains if each port/domain
    capability is allowed;
  * CNA NBUF operands (N5/N6) and node2_sram compute operands are rejected;
  * path switches are stateful and must be configured before a kick/access, must not be
    changed while an engine task is active, and must be explicitly restored before a
    stack access, the next task, or sequence end.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence


class Port(str, Enum):
    RD_LSU = "RD_LSU"
    WR_LSU = "WR_LSU"
    RD_DPU = "RD_DPU"
    WR_DPU = "WR_DPU"
    RD_FDMA = "RD_FDMA"
    RD_PDMA = "RD_PDMA"
    RD_KDMA0 = "RD_KDMA0"
    RD_KDMA1 = "RD_KDMA1"
    RD_INST = "RD_INST"


DPU_READ_PORTS = (Port.RD_DPU,)
DPU_WRITE_PORTS = (Port.WR_DPU,)
LSU_PORTS = (Port.RD_LSU, Port.WR_LSU)
CNA_READ_PORTS = (Port.RD_FDMA, Port.RD_PDMA, Port.RD_KDMA0, Port.RD_KDMA1)
ENGINE_PORTS = (Port.RD_DPU, Port.WR_DPU, *CNA_READ_PORTS, Port.RD_INST)


class Evidence(str, Enum):
    VERIFIED_DEVICE = "verified_device"
    VENDOR_STATIC = "vendor_static"
    PROVISIONAL_ASSUMED = "provisional_assumed"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Capability:
    evidence: Evidence
    matrix_id: str
    note: str

    @property
    def allowed_in_static(self) -> bool:
        return self.evidence in (Evidence.VERIFIED_DEVICE, Evidence.VENDOR_STATIC)

    @property
    def allowed_in_offline(self) -> bool:
        return self.evidence in (
            Evidence.VERIFIED_DEVICE,
            Evidence.VENDOR_STATIC,
            Evidence.PROVISIONAL_ASSUMED,
        )


# Port/domain capability table.  This mirrors P2-A/P2-B evidence and P2-C3 targets,
# deliberately keeping N3 provisional and N4/N5/N6 unsupported.
def _capability(port: Port, domain: str) -> Capability:
    p = port if isinstance(port, Port) else Port(port)
    d = str(domain).lower()
    if d == "dram":
        if p in (Port.RD_DPU, Port.WR_DPU, Port.RD_LSU, Port.WR_LSU):
            return Capability(Evidence.VERIFIED_DEVICE, "N0", "baseline DRAM path (Gate 4B DRAM regression)")
        if p in CNA_READ_PORTS:
            return Capability(Evidence.VERIFIED_DEVICE, "N0", "baseline CNA DRAM read path")
        if p is Port.RD_INST:
            return Capability(Evidence.VERIFIED_DEVICE, "N0", "DTCM/DRAM instruction fetch remains DRAM")
        return Capability(Evidence.UNSUPPORTED, "N-A", f"port {p.value} is not modeled")
    if d == "nbuf":
        if p is Port.WR_DPU:
            return Capability(Evidence.VENDOR_STATIC, "N1", "WR_DPU path3 + ADDR7 -> NBUF (vendor static)")
        if p in (Port.RD_LSU, Port.WR_LSU):
            return Capability(Evidence.VENDOR_STATIC, "N2", "LSU path3 + ADDR7 -> NBUF (vendor static)")
        if p is Port.RD_DPU:
            return Capability(
                Evidence.PROVISIONAL_ASSUMED,
                "N3",
                "RD_DPU path3 + ADDR7 -> NBUF read (provisional, requires hardware validation)",
            )
        if p in CNA_READ_PORTS:
            return Capability(
                Evidence.UNSUPPORTED,
                "N5/N6",
                "CNA activation/weight NBUF access is unproven/unsupported",
            )
        if p is Port.RD_INST:
            return Capability(Evidence.UNSUPPORTED, "N7", "instruction fetch from NBUF unsupported")
        return Capability(Evidence.UNSUPPORTED, "N-A", f"port {p.value} NBUF unsupported")
    if d == "node2_sram":
        return Capability(
            Evidence.UNSUPPORTED,
            "N-SRAM",
            "node2_sram is host/CPU reachable but compute-engine reachability is unproven",
        )
    return Capability(Evidence.UNSUPPORTED, "N-A", f"unknown domain {domain!r}")


@dataclass(frozen=True)
class CapabilityPolicy:
    name: str
    allow_vendor_static: bool = True
    allow_provisional: bool = False

    def allows(self, cap: Capability) -> bool:
        if cap.evidence is Evidence.VERIFIED_DEVICE:
            return True
        if cap.evidence is Evidence.VENDOR_STATIC:
            return self.allow_vendor_static
        if cap.evidence is Evidence.PROVISIONAL_ASSUMED:
            return self.allow_provisional
        return False


STRICT_POLICY = CapabilityPolicy("strict", allow_vendor_static=False, allow_provisional=False)
STATIC_POLICY = CapabilityPolicy("static_evidence", allow_vendor_static=True, allow_provisional=False)
OFFLINE_P2C_POLICY = CapabilityPolicy("offline_p2c", allow_vendor_static=True, allow_provisional=True)


class AccessContractError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True)
class Operand:
    name: str
    port: Port | str
    domain: str

    def normalized(self) -> "Operand":
        p = self.port if isinstance(self.port, Port) else Port(self.port)
        d = str(self.domain).lower()
        return Operand(self.name, p, d)


@dataclass(frozen=True)
class KickSpec:
    name: str
    reads: tuple[Operand, ...] = ()
    writes: tuple[Operand, ...] = ()
    notes: str = ""

    def with_operands(
        self,
        reads: Sequence[Operand] | None = None,
        writes: Sequence[Operand] | None = None,
        name: str | None = None,
    ) -> "KickSpec":
        return KickSpec(
            name or self.name,
            tuple(reads) if reads is not None else self.reads,
            tuple(writes) if writes is not None else self.writes,
            self.notes,
        )


@dataclass
class KickDecision:
    allowed: bool
    code: str
    message: str
    policy: str
    evidence: dict[str, str] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    requires_hardware_validation: list[str] = field(default_factory=list)

    def require_ok(self) -> "KickDecision":
        if not self.allowed:
            raise AccessContractError(self.code, self.message)
        return self


def check_kick(kick: KickSpec, policy: CapabilityPolicy = OFFLINE_P2C_POLICY) -> KickDecision:
    """Validate one kick against storage-domain and capability rules."""
    reads = [op.normalized() for op in kick.reads]
    writes = [op.normalized() for op in kick.writes]
    if not reads and not writes:
        return KickDecision(False, "EMPTY_KICK", f"kick {kick.name!r} has no operands", policy.name)

    evidence: dict[str, str] = {}
    assumptions: list[str] = []
    validation: list[str] = []

    # Reject structurally illegal/unknown domains first so mixed DPU reads always get
    # the stable N4 rejection code regardless of the chosen evidence policy.
    for op in (*reads, *writes):
        if op.port in CNA_READ_PORTS and op.domain == "nbuf":
            return KickDecision(
                False,
                "CNA_NBUF_UNSUPPORTED",
                f"{kick.name}: CNA operand {op.name!r} uses NBUF ({op.port.value}), "
                "which is unproven/unsupported (N5/N6)",
                policy.name,
                evidence,
            )
        if op.domain == "node2_sram":
            return KickDecision(
                False,
                "NODE2_SRAM_COMPUTE_UNSUPPORTED",
                f"{kick.name}: operand {op.name!r} uses node2_sram on compute port "
                f"{op.port.value}",
                policy.name,
                evidence,
            )
        if op.domain not in ("dram", "nbuf"):
            return KickDecision(
                False,
                "UNKNOWN_DOMAIN",
                f"{kick.name}: operand {op.name!r} has unknown domain {op.domain!r}",
                policy.name,
                evidence,
            )

    # A single port has one path/base selector: all operands on that port in one kick
    # must be in the same domain.  This is the N4 default rejection.
    by_port: dict[Port, set[str]] = {}
    for op in (*reads, *writes):
        by_port.setdefault(op.port, set()).add(op.domain)
    for port, domains in by_port.items():
        if len(domains) > 1:
            code = "N4_MIXED_DPU_READ_DOMAIN" if port in DPU_READ_PORTS else "MIXED_PORT_DOMAIN"
            return KickDecision(
                False,
                code,
                f"{kick.name}: port {port.value} receives operands from multiple domains "
                f"{sorted(domains)}; one RD_DPU/DPURD selector cannot mix domains in one kick",
                policy.name,
                evidence,
            )

    # Capability/evidence check per operand.
    for op in (*reads, *writes):
        cap = _capability(op.port, op.domain)
        evidence[op.name] = f"{cap.matrix_id}:{cap.evidence.value}"
        if not policy.allows(cap):
            code = {
                Evidence.PROVISIONAL_ASSUMED: "PROVISIONAL_CAPABILITY_REQUIRES_OFFLINE_POLICY",
                Evidence.VENDOR_STATIC: "STATIC_CAPABILITY_NOT_ALLOWED_BY_POLICY",
            }.get(cap.evidence, "UNPROVEN_CAPABILITY")
            return KickDecision(
                False,
                code,
                f"{kick.name}: operand {op.name!r} port={op.port.value} domain={op.domain} "
                f"evidence={cap.evidence.value} not allowed by policy {policy.name}",
                policy.name,
                evidence,
            )
        if cap.evidence is Evidence.PROVISIONAL_ASSUMED:
            tag = f"{cap.matrix_id}: {cap.note}"
            if tag not in assumptions:
                assumptions.append(tag)
            if cap.matrix_id not in validation:
                validation.append(cap.matrix_id)

    return KickDecision(
        True,
        "OK",
        f"{kick.name}: {len(reads)} read(s), {len(writes)} write(s) accepted under {policy.name}",
        policy.name,
        evidence,
        assumptions,
        validation,
    )


def require_kick(kick: KickSpec, policy: CapabilityPolicy = OFFLINE_P2C_POLICY) -> KickDecision:
    return check_kick(kick, policy).require_ok()


# ---------------------------------------------------------------------------
# Path switch / task completion / restore sequence checks (P2-C2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SetPath:
    port: Port | str
    domain: str


@dataclass(frozen=True)
class RestorePath:
    port: Port | str


@dataclass(frozen=True)
class Access:
    port: Port | str
    domain: str
    name: str = ""
    is_stack: bool = False


@dataclass(frozen=True)
class Kick:
    kick: KickSpec


@dataclass(frozen=True)
class Wait:
    task: str = ""


@dataclass
class SequenceDecision:
    allowed: bool
    code: str
    message: str
    policy: str
    final_paths: dict[str, str] = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    requires_hardware_validation: list[str] = field(default_factory=list)

    def require_ok(self) -> "SequenceDecision":
        if not self.allowed:
            raise AccessContractError(self.code, self.message)
        return self


DEFAULT_DOMAIN = "dram"
LSU_PATH_PORTS = (Port.RD_LSU, Port.WR_LSU)


def _norm_port(port: Port | str) -> Port:
    return port if isinstance(port, Port) else Port(port)


def check_sequence(
    events: Sequence[Any], policy: CapabilityPolicy = OFFLINE_P2C_POLICY
) -> SequenceDecision:
    """Validate path switching/completion/restore ordering for a single offline core."""
    paths: dict[Port, str] = {p: DEFAULT_DOMAIN for p in Port}
    active_task: str | None = None
    active_ports: tuple[Port, ...] = ()
    restore_required: set[Port] = set()
    assumptions: list[str] = []
    validation: list[str] = []

    def fail(code: str, msg: str) -> SequenceDecision:
        return SequenceDecision(
            False,
            code,
            msg,
            policy.name,
            {p.value: d for p, d in paths.items()},
            list(assumptions),
            list(validation),
        )

    def lsu_restored() -> bool:
        return all(paths[p] == DEFAULT_DOMAIN for p in LSU_PATH_PORTS)

    for index, ev in enumerate(events):
        where = f"event[{index}] {type(ev).__name__}"

        if isinstance(ev, SetPath):
            port = _norm_port(ev.port)
            domain = str(ev.domain).lower()
            if active_task is not None:
                return fail(
                    "PATH_CHANGE_WHILE_ACTIVE",
                    f"{where}: cannot change {port.value} to {domain} while task {active_task!r} is active",
                )
            if domain not in ("dram", "nbuf"):
                return fail("BAD_DOMAIN", f"{where}: unsupported path domain {domain!r}")
            if restore_required and domain != DEFAULT_DOMAIN:
                if port in restore_required:
                    return fail(
                        "MISSING_RESTORE_BEFORE_RECONFIG",
                        f"{where}: task-completion path {port.value} must be restored before "
                        "being reconfigured",
                    )
                return fail(
                    "MISSING_RESTORE_BEFORE_RECONFIG",
                    f"{where}: restore completed-task ports {sorted(p.value for p in restore_required)} "
                    "before configuring another non-default path",
                )
            paths[port] = domain
            if domain == DEFAULT_DOMAIN:
                restore_required.discard(port)

        elif isinstance(ev, RestorePath):
            port = _norm_port(ev.port)
            if active_task is not None:
                return fail(
                    "PATH_CHANGE_WHILE_ACTIVE",
                    f"{where}: cannot restore {port.value} while task {active_task!r} is active",
                )
            paths[port] = DEFAULT_DOMAIN
            restore_required.discard(port)

        elif isinstance(ev, Access):
            port = _norm_port(ev.port)
            domain = str(ev.domain).lower()
            if restore_required:
                return fail(
                    "MISSING_RESTORE",
                    f"{where}: restore completed-task ports "
                    f"{sorted(p.value for p in restore_required)} before memory access",
                )
            if port not in LSU_PATH_PORTS:
                return fail(
                    "BAD_SYNC_ACCESS_PORT",
                    f"{where}: synchronous Access supports LSU ports only, got {port.value}",
                )
            if ev.is_stack:
                if not lsu_restored():
                    return fail(
                        "STACK_WHILE_REMAPPED",
                        f"{where}: stack access while LSU mapped to "
                        f"RD_LSU={paths[Port.RD_LSU]}, WR_LSU={paths[Port.WR_LSU]}",
                    )
                if domain != DEFAULT_DOMAIN:
                    return fail(
                        "STACK_DOMAIN_MUST_BE_DRAM",
                        f"{where}: stack access must target the default DRAM domain",
                    )
            if paths[port] != domain:
                return fail(
                    "PATH_DOMAIN_MISMATCH",
                    f"{where}: {port.value} access wants {domain} but path is {paths[port]}",
                )

        elif isinstance(ev, Kick):
            if restore_required:
                return fail(
                    "MISSING_RESTORE",
                    f"{where}: restore completed-task ports "
                    f"{sorted(p.value for p in restore_required)} before next kick",
                )
            decision = check_kick(ev.kick, policy)
            if not decision.allowed:
                return fail(decision.code, decision.message)
            for tag in decision.assumptions:
                if tag not in assumptions:
                    assumptions.append(tag)
            for tag in decision.requires_hardware_validation:
                if tag not in validation:
                    validation.append(tag)
            if active_task is not None:
                return fail(
                    "KICK_WHILE_ACTIVE",
                    f"{where}: cannot kick {ev.kick.name!r} while {active_task!r} is active",
                )
            for op in (*ev.kick.reads, *ev.kick.writes):
                n = op.normalized()
                if paths[n.port] != n.domain:
                    return fail(
                        "PATH_NOT_CONFIGURED",
                        f"{where}: kick {ev.kick.name!r} operand {n.name!r} expects "
                        f"{n.port.value}={n.domain}, current={paths[n.port]}",
                    )
            active_task = ev.kick.name
            active_ports = tuple(
                dict.fromkeys(
                    n.port for n in (op.normalized() for op in (*ev.kick.reads, *ev.kick.writes))
                )
            )

        elif isinstance(ev, Wait):
            if active_task is None:
                return fail("WAIT_WITHOUT_ACTIVE_TASK", f"{where}: no active kick to wait for")
            if ev.task and ev.task != active_task:
                return fail(
                    "WAIT_TASK_MISMATCH",
                    f"{where}: wait requested {ev.task!r}, active is {active_task!r}",
                )
            active_task = None
            restore_required = {p for p in active_ports if paths[p] != DEFAULT_DOMAIN}
            active_ports = ()

        else:
            return fail("UNKNOWN_EVENT", f"{where}: unsupported event type {type(ev).__name__}")

    if active_task is not None:
        return fail(
            "MISSING_COMPLETION",
            f"sequence ended while task {active_task!r} is still active; missing Wait",
        )
    if restore_required:
        return fail(
            "MISSING_RESTORE",
            f"sequence ended with completed-task ports not restored: "
            f"{sorted(p.value for p in restore_required)}",
        )
    not_restored = [p.value for p, d in paths.items() if d != DEFAULT_DOMAIN]
    if not_restored:
        return fail(
            "MISSING_RESTORE",
            f"sequence ended with non-default path domains: {not_restored}",
        )
    return SequenceDecision(
        True,
        "OK",
        "path switch/completion/restore sequence is valid",
        policy.name,
        {p.value: d for p, d in paths.items()},
        assumptions,
        validation,
    )


def require_sequence(events: Sequence[Any], policy: CapabilityPolicy = OFFLINE_P2C_POLICY) -> SequenceDecision:
    return check_sequence(events, policy).require_ok()
