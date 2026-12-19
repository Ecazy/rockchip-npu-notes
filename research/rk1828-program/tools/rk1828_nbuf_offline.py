#!/usr/bin/env python3
"""Independent P2-C3 offline NBUF acceptance models and RoPE 105 KiB reference.

This module is deliberately not imported by `RawNpuDevice` or the Gate 4B/4C
submission path.  It provides deterministic offline storage/dataflow models for
N0..N6 and the proposed RoPE NBUF layout, and labels every simulated capability
with its evidence level so an offline pass cannot be misread as hardware proof.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from rk1828_nbuf_contract import (  # noqa: E402
    OFFLINE_P2C_POLICY,
    STATIC_POLICY,
    STRICT_POLICY,
    KickSpec,
    Operand,
    Port,
    check_kick,
    check_sequence,
    Kick,
    SetPath,
    Wait,
)
from rk1828_storage_planner import (  # noqa: E402
    DEFAULT_ALIGNMENT,
    NBUF_RESERVED_START,
    NBUF_USABLE_BYTES,
    Domain,
    StoragePlanner,
)

ROPE_HEAD_SHAPE = (280, 64)
ROPE_ACT_BYTES = 280 * 64 * 2  # 35,840 B = 35 KiB
ROPE_WEIGHT_BYTES = 64 * 64 * 2  # 8,192 B = 8 KiB
ROPE_NBUF_NOMINAL_BYTES = 3 * ROPE_ACT_BYTES  # 107,520 B = 105 KiB


class OfflineSimError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


@dataclass
class OfflineNbufSimulator:
    """Small independent storage simulator with explicit lift/path state."""

    guard_bytes: int = 0

    def __post_init__(self) -> None:
        self.planner = StoragePlanner(guard_bytes=self.guard_bytes)
        self._mem: dict[str, bytearray] = {}
        self.paths: dict[Port, str] = {p: "dram" for p in Port}

    def allocate(
        self,
        name: str,
        domain: Domain | str,
        size: int,
        *,
        align: int = DEFAULT_ALIGNMENT,
        bank_id: int = 0,
        fixed_offset: int | None = None,
        guard_bytes: int | None = None,
    ):
        alloc = self.planner.allocate(
            name,
            domain,
            size,
            align=align,
            guard_bytes=guard_bytes,
            bank_id=bank_id,
            fixed_offset=fixed_offset,
        )
        self._mem[name] = bytearray(size)
        return alloc

    def _alloc(self, name: str):
        return self.planner.get(name)

    def _slice(self, name: str, offset: int, size: int) -> tuple[bytearray, int]:
        alloc = self._alloc(name)
        if not (0 <= offset and 0 <= size and offset + size <= alloc.size):
            raise OfflineSimError(
                "OUT_OF_BOUNDS",
                f"{name}: [{offset:#x}, {offset + size:#x}) outside allocation size {alloc.size:#x}",
            )
        return self._mem[name], offset

    def host_write(self, name: str, data: bytes) -> None:
        alloc = self._alloc(name)
        if alloc.domain is Domain.NBUF:
            raise OfflineSimError(
                "HOST_CANNOT_WRITE_NBUF",
                "host eDMA cannot directly write NBUF in this offline model",
            )
        self.write(name, 0, data)

    def host_read(self, name: str, size: int | None = None) -> bytes:
        alloc = self._alloc(name)
        if alloc.domain is Domain.NBUF:
            raise OfflineSimError(
                "HOST_CANNOT_READ_NBUF",
                "host eDMA cannot directly read NBUF in this offline model",
            )
        return self.read(name, 0, alloc.size if size is None else size)

    def write(self, name: str, offset: int, data: bytes) -> None:
        buf, off = self._slice(name, offset, len(data))
        buf[off : off + len(data)] = data

    def read(self, name: str, offset: int, size: int) -> bytes:
        buf, off = self._slice(name, offset, size)
        return bytes(buf[off : off + size])

    def set_path(self, port: Port | str, domain: str) -> None:
        p = port if isinstance(port, Port) else Port(port)
        if domain not in ("dram", "nbuf"):
            raise OfflineSimError("BAD_DOMAIN", f"unsupported path domain {domain!r}")
        self.paths[p] = domain

    def restore_path(self, port: Port | str) -> None:
        p = port if isinstance(port, Port) else Port(port)
        self.paths[p] = "dram"

    def lsu_read(self, name: str, offset: int = 0, size: int | None = None) -> bytes:
        alloc = self._alloc(name)
        if self.paths[Port.RD_LSU] != alloc.domain.value:
            raise OfflineSimError(
                "PATH_DOMAIN_MISMATCH",
                f"RD_LSU path is {self.paths[Port.RD_LSU]}, allocation is {alloc.domain.value}",
            )
        return self.read(name, offset, alloc.size if size is None else size)

    def lsu_write(self, name: str, data: bytes, offset: int = 0) -> None:
        alloc = self._alloc(name)
        if self.paths[Port.WR_LSU] != alloc.domain.value:
            raise OfflineSimError(
                "PATH_DOMAIN_MISMATCH",
                f"WR_LSU path is {self.paths[Port.WR_LSU]}, allocation is {alloc.domain.value}",
            )
        self.write(name, offset, data)

    def dpu_copy(
        self,
        src: str,
        dst: str,
        *,
        src_offset: int = 0,
        dst_offset: int = 0,
        size: int | None = None,
        policy=OFFLINE_P2C_POLICY,
        kick_name: str = "dpu_copy",
    ):
        sa, da = self._alloc(src), self._alloc(dst)
        length = sa.size if size is None else size
        kick = KickSpec(
            kick_name,
            reads=(Operand("src", Port.RD_DPU, sa.domain.value),),
            writes=(Operand("dst", Port.WR_DPU, da.domain.value),),
        )
        decision = check_kick(kick, policy)
        if not decision.allowed:
            raise OfflineSimError(decision.code, decision.message)
        if self.paths[Port.RD_DPU] != sa.domain.value:
            raise OfflineSimError(
                "PATH_DOMAIN_MISMATCH",
                f"RD_DPU path is {self.paths[Port.RD_DPU]}, source is {sa.domain.value}",
            )
        if self.paths[Port.WR_DPU] != da.domain.value:
            raise OfflineSimError(
                "PATH_DOMAIN_MISMATCH",
                f"WR_DPU path is {self.paths[Port.WR_DPU]}, destination is {da.domain.value}",
            )
        data = self.read(src, src_offset, length)
        self.write(dst, dst_offset, data)
        return decision

    def dpu_multiply_fp16(
        self,
        src: str,
        table: str,
        dst: str,
        *,
        count: int,
        policy=OFFLINE_P2C_POLICY,
        kick_name: str = "dpu_multiply",
    ):
        """Contract-checked offline elementwise FP16 multiply (not a hardware model)."""
        import numpy as np

        sa, ta, da = self._alloc(src), self._alloc(table), self._alloc(dst)
        kick = KickSpec(
            kick_name,
            reads=(
                Operand("input", Port.RD_DPU, sa.domain.value),
                Operand("table", Port.RD_DPU, ta.domain.value),
            ),
            writes=(Operand("output", Port.WR_DPU, da.domain.value),),
        )
        decision = check_kick(kick, policy)
        if not decision.allowed:
            raise OfflineSimError(decision.code, decision.message)
        need = count * 2
        if sa.size < need or ta.size < need or da.size < need:
            raise OfflineSimError("OUT_OF_BOUNDS", "multiply buffers smaller than count*2")
        if self.paths[Port.RD_DPU] != sa.domain.value or self.paths[Port.RD_DPU] != ta.domain.value:
            raise OfflineSimError("PATH_DOMAIN_MISMATCH", "RD_DPU path does not match read buffers")
        if self.paths[Port.WR_DPU] != da.domain.value:
            raise OfflineSimError("PATH_DOMAIN_MISMATCH", "WR_DPU path does not match output buffer")
        a = np.frombuffer(self.read(src, 0, need), dtype="<f2").astype(np.float32)
        b = np.frombuffer(self.read(table, 0, need), dtype="<f2").astype(np.float32)
        out = (a * b).astype("<f2").tobytes()
        self.write(dst, 0, out)
        return decision


def capability_report() -> dict[str, Any]:
    return {
        "warning": "Offline models only. Model pass != hardware support; N1/N2/N3 require device validation.",
        "N0": {
            "status": "verified_device_existing",
            "modeled": True,
            "hardware_verified": True,
            "this_run_is_hardware_proof": False,
            "note": "existing Gate 4B DRAM regression; no NBUF dependency",
        },
        "N1": {
            "status": "vendor_static",
            "modeled": True,
            "hardware_verified": False,
            "requires_hardware_validation": True,
            "note": "WR_DPU path3 + ADDR7 -> NBUF; observed in DTCM startup copy; device validation pending",
        },
        "N2": {
            "status": "vendor_static",
            "modeled": True,
            "hardware_verified": False,
            "requires_hardware_validation": True,
            "note": "LSU path3 + ADDR7 -> NBUF; observed in DTCM runtime; device validation pending",
        },
        "N3": {
            "status": "provisional_assumed",
            "modeled": True,
            "hardware_verified": False,
            "requires_hardware_validation": True,
            "assumptions": ["RD_DPU path3 + ADDR7 -> NBUF same-domain read is inferred from selector structure"],
        },
        "N4": {
            "status": "rejected_by_contract",
            "modeled": False,
            "hardware_verified": False,
            "note": "one RD_DPU/DPURD selector; mixed-domain DPU read is rejected by default",
        },
        "N5": {
            "status": "unsupported",
            "modeled": False,
            "hardware_verified": False,
            "note": "CNA activation NBUF path/port mapping unproven",
        },
        "N6": {
            "status": "unsupported",
            "modeled": False,
            "hardware_verified": False,
            "note": "CNA weight NBUF path/port mapping unproven; KDMA base selector shared",
        },
    }


def _record(case: str, passed: bool, evidence: str, **extra: Any) -> dict[str, Any]:
    rec = {
        "case": case,
        "model_pass": bool(passed),
        "simulation_only": True,
        "this_run_is_hardware_proof": False,
        "evidence_level": evidence,
        "hardware_verified": evidence == "verified_device_existing",
        "requires_hardware_validation": evidence != "verified_device_existing",
    }
    rec.update(extra)
    return rec


def case_n0_dram_copy() -> dict[str, Any]:
    sim = OfflineNbufSimulator()
    sim.allocate("src", Domain.DRAM, 256, align=64, fixed_offset=0x1000)
    sim.allocate("dst", Domain.DRAM, 256, align=64, fixed_offset=0x2000)
    pattern = bytes((i * 17 + 3) & 0xFF for i in range(256))
    sim.host_write("src", pattern)
    decision = sim.dpu_copy("src", "dst", size=256, policy=STRICT_POLICY, kick_name="N0_dram_copy")
    got = sim.host_read("dst")
    # Negative control: wrong offset must not match.
    neg = sim.read("dst", 1, 256 - 1) + b"\x00"
    return _record(
        "N0",
        got == pattern and neg != pattern and decision.allowed,
        "verified_device_existing",
        detail="DRAM->DRAM byte copy exact; negative offset mismatch",
        hardware_evidence_ref="existing Gate 4B DRAM stage regression",
    )


def case_n1_wr_dpu_nbuf() -> dict[str, Any]:
    sim = OfflineNbufSimulator()
    sim.allocate("n1_nbuf", Domain.NBUF, 128, align=64, fixed_offset=0x10000)
    sim.allocate("n1_dram_shadow", Domain.DRAM, 128, align=64, fixed_offset=0x10000)
    sim.allocate("n1_src", Domain.DRAM, 128, align=64, fixed_offset=0x11000)
    sim.allocate("n1_ctrl", Domain.DRAM, 128, align=64, fixed_offset=0x12000)
    a = bytes((i * 7 + 0x11) & 0xFF for i in range(128))
    b = bytes([0x5A]) * 128
    c = bytes([0xC3]) * 128
    sim.host_write("n1_src", a)
    sim.host_write("n1_dram_shadow", c)
    # N2 static observer: preload NBUF at offset Y with a distinct sentinel.
    sim.set_path(Port.RD_LSU, "nbuf")
    sim.set_path(Port.WR_LSU, "nbuf")
    sim.lsu_write("n1_nbuf", b)
    sim.restore_path(Port.RD_LSU)
    sim.restore_path(Port.WR_LSU)
    shadow_before = sim.host_read("n1_dram_shadow")
    # N1: DPU reads DRAM (baseline), writes NBUF path3.
    sim.set_path(Port.RD_DPU, "dram")
    sim.set_path(Port.WR_DPU, "nbuf")
    dec = sim.dpu_copy("n1_src", "n1_nbuf", size=128, kick_name="N1_wr_dpu_nbuf")
    sim.restore_path(Port.WR_DPU)
    sim.restore_path(Port.RD_DPU)
    # Observe NBUF through LSU path3 (N2) and DRAM shadow through host.
    sim.set_path(Port.RD_LSU, "nbuf")
    got_nbuf = sim.lsu_read("n1_nbuf")
    sim.restore_path(Port.RD_LSU)
    shadow_after = sim.host_read("n1_dram_shadow")
    # DRAM-write control arm.
    sim.set_path(Port.WR_DPU, "dram")
    ctrl_dec = sim.dpu_copy("n1_src", "n1_ctrl", size=128, kick_name="N1_ctrl_dram")
    sim.restore_path(Port.WR_DPU)
    ctrl_ok = sim.host_read("n1_ctrl") == a
    ok = dec.allowed and ctrl_dec.allowed and got_nbuf == a and shadow_before == shadow_after == c and ctrl_ok
    return _record(
        "N1",
        ok,
        "vendor_static",
        evidence_tags=["N1:vendor_static", "N2:vendor_static", "N0:verified_device"],
        assumptions=[],
        observed_nbuf_matches_source=got_nbuf == a,
        dram_shadow_unchanged=shadow_before == shadow_after == c,
        control_dram_write_ok=ctrl_ok,
    )


def case_n2_lsu_nbuf() -> dict[str, Any]:
    sim = OfflineNbufSimulator()
    sim.allocate("n2_nbuf", Domain.NBUF, 128, align=64, fixed_offset=0x20000)
    sim.allocate("n2_dram_shadow", Domain.DRAM, 128, align=64, fixed_offset=0x20000)
    d = bytes([0x3C]) * 128
    l = bytes((i * 29 + 5) & 0xFF for i in range(128))
    sim.host_write("n2_dram_shadow", d)
    # Baseline DRAM path read/write.
    dram_before = sim.lsu_read("n2_dram_shadow")
    sim.set_path(Port.RD_LSU, "nbuf")
    sim.set_path(Port.WR_LSU, "nbuf")
    sim.lsu_write("n2_nbuf", l)
    nbuf_read = sim.lsu_read("n2_nbuf")
    sim.restore_path(Port.RD_LSU)
    sim.restore_path(Port.WR_LSU)
    dram_after = sim.host_read("n2_dram_shadow")
    ok = dram_before == d and nbuf_read == l and dram_after == d
    return _record(
        "N2",
        ok,
        "vendor_static",
        evidence_tags=["N2:vendor_static"],
        assumptions=[],
        dram_shadow_unchanged=dram_after == d,
        nbuf_read_matches_written=nbuf_read == l,
    )


def case_n3_rd_dpu_nbuf() -> dict[str, Any]:
    sim = OfflineNbufSimulator()
    sim.allocate("n3_nbuf", Domain.NBUF, 128, align=64, fixed_offset=0x30000)
    sim.allocate("n3_dram_shadow", Domain.DRAM, 128, align=64, fixed_offset=0x30000)
    sim.allocate("n3_dst", Domain.DRAM, 128, align=64, fixed_offset=0x31000)
    sim.allocate("n3_ctrl_dst", Domain.DRAM, 128, align=64, fixed_offset=0x32000)
    p = bytes((i * 13 + 9) & 0xFF for i in range(128))
    q = bytes([0x77]) * 128
    sim.host_write("n3_dram_shadow", q)
    sim.set_path(Port.RD_LSU, "nbuf")
    sim.set_path(Port.WR_LSU, "nbuf")
    sim.lsu_write("n3_nbuf", p)
    sim.restore_path(Port.RD_LSU)
    sim.restore_path(Port.WR_LSU)
    # N3: RD_DPU path3 -> NBUF, WR_DPU baseline DRAM.
    sim.set_path(Port.RD_DPU, "nbuf")
    sim.set_path(Port.WR_DPU, "dram")
    dec = sim.dpu_copy("n3_nbuf", "n3_dst", size=128, kick_name="N3_rd_dpu_nbuf")
    sim.restore_path(Port.RD_DPU)
    got = sim.host_read("n3_dst")
    # Negative control: RD_DPU path2 reads DRAM shadow, not NBUF.
    sim.set_path(Port.RD_DPU, "dram")
    sim.set_path(Port.WR_DPU, "dram")
    ctrl_dec = sim.dpu_copy("n3_dram_shadow", "n3_ctrl_dst", size=128, kick_name="N3_ctrl_dram")
    sim.restore_path(Port.RD_DPU)
    ctrl_got = sim.host_read("n3_ctrl_dst")
    ok = dec.allowed and ctrl_dec.allowed and got == p and got != q and ctrl_got == q
    return _record(
        "N3",
        ok,
        "provisional_assumed",
        evidence_tags=["N3:provisional_assumed", "N2:vendor_static", "N0:verified_device"],
        assumptions=list(dec.assumptions),
        requires_hardware_validation=True,
        nbuf_read_matches_source=got == p,
        dram_shadow_control_ok=ctrl_got == q and got != q,
    )


def case_n4_mixed_rejected() -> dict[str, Any]:
    kick = KickSpec(
        "N4_mixed_dpu_read",
        reads=(
            Operand("input", Port.RD_DPU, "dram"),
            Operand("table", Port.RD_DPU, "nbuf"),
        ),
        writes=(Operand("output", Port.WR_DPU, "dram"),),
    )
    decisions = [check_kick(kick, p) for p in (OFFLINE_P2C_POLICY, STATIC_POLICY, STRICT_POLICY)]
    seq = check_sequence(
        [
            SetPath(Port.RD_DPU, "nbuf"),
            SetPath(Port.WR_DPU, "dram"),
            Kick(kick),
            Wait("N4_mixed_dpu_read"),
        ],
        OFFLINE_P2C_POLICY,
    )
    ok = all((not d.allowed) and d.code == "N4_MIXED_DPU_READ_DOMAIN" for d in decisions) and (
        not seq.allowed and seq.code == "N4_MIXED_DPU_READ_DOMAIN"
    )
    return {
        "case": "N4",
        "capability_status": "rejected_by_default",
        "modeled": False,
        "contract_guard_pass": ok,
        "simulation_only": True,
        "hardware_verified": False,
        "rejection_code": decisions[0].code,
        "reasons": [d.message for d in decisions],
        "note": "Default refusal of mixed DPU read domains is the expected P2-C behavior; this is not an N4 capability pass.",
    }


def case_n5_n6_unsupported() -> dict[str, Any]:
    recs = []
    for cid, port in (("N5", Port.RD_FDMA), ("N6", Port.RD_KDMA0)):
        kick = KickSpec(
            f"{cid}_cna_nbuf",
            reads=(Operand("cna_operand", port, "nbuf"),),
            writes=(Operand("output", Port.WR_DPU, "dram"),),
        )
        dec = check_kick(kick, OFFLINE_P2C_POLICY)
        recs.append({
            "case": cid,
            "status": "unsupported",
            "rejected": (not dec.allowed) and dec.code == "CNA_NBUF_UNSUPPORTED",
            "code": dec.code,
            "modeled": False,
            "hardware_verified": False,
        })
    ok = all(r["rejected"] for r in recs)
    return {
        "case": "N5/N6",
        "capability_status": "unsupported",
        "modeled": False,
        "contract_guard_pass": ok,
        "simulation_only": True,
        "this_run_is_hardware_proof": False,
        "hardware_verified": False,
        "requires_hardware_validation": True,
        "records": recs,
        "note": "CNA NBUF remains unsupported; guard refusal is not a capability pass.",
    }


def case_rope_105k_reference(seed: int = 20261217) -> dict[str, Any]:
    import numpy as np

    # Nominal layout: input/cos/sin in NBUF; outputs/intermediates/weight in DRAM.
    sim = OfflineNbufSimulator(guard_bytes=0)
    nbuf_names = ("input", "cos", "sin")
    for i, nm in enumerate(nbuf_names):
        sim.allocate(nm, Domain.NBUF, ROPE_ACT_BYTES, align=256, fixed_offset=None)
    sim.allocate("p_cos", Domain.DRAM, ROPE_ACT_BYTES, align=256, fixed_offset=0x0)
    sim.allocate("p_sin", Domain.DRAM, ROPE_ACT_BYTES, align=256, fixed_offset=ROPE_ACT_BYTES)
    sim.allocate("r_wt", Domain.DRAM, ROPE_WEIGHT_BYTES, align=256, fixed_offset=2 * ROPE_ACT_BYTES)
    sim.allocate("output", Domain.DRAM, ROPE_ACT_BYTES, align=256, fixed_offset=2 * ROPE_ACT_BYTES + ROPE_WEIGHT_BYTES)

    # Guarded planning check (103 KiB data + 256 B guards around each of 3 NBUF buffers).
    guarded = StoragePlanner(guard_bytes=256)
    for nm in nbuf_names:
        guarded.allocate(nm, Domain.NBUF, ROPE_ACT_BYTES, align=256)
    guarded_summary = guarded.summary()

    nbuf_used = sim.planner.used_bytes(Domain.NBUF)
    summary = sim.planner.summary()
    layout_ok = (
        nbuf_used == ROPE_NBUF_NOMINAL_BYTES == 105 * 1024
        and nbuf_used <= NBUF_USABLE_BYTES
        and all(a.domain is not Domain.NBUF or a.guard_end <= NBUF_RESERVED_START
                for a in sim.planner.allocations)
        and guarded_summary["nbuf"]["used_bytes_including_guards"] <= NBUF_USABLE_BYTES
    )

    rng = np.random.RandomState(seed)
    xh = (rng.randn(*ROPE_HEAD_SHAPE).astype(np.float32) * 0.5).astype(np.float16)
    cos = (rng.randn(*ROPE_HEAD_SHAPE).astype(np.float32) * 0.5).astype(np.float16)
    sin = (rng.randn(*ROPE_HEAD_SHAPE).astype(np.float32) * 0.5).astype(np.float16)
    rot = (rng.randn(64, 64).astype(np.float32) * 0.25).astype(np.float16)

    # Stage NBUF operands through the modeled LSU NBUF path (N2 vendor-static assumption).
    for port in (Port.RD_LSU, Port.WR_LSU):
        sim.set_path(port, "nbuf")
    sim.lsu_write("input", xh.astype("<f2").tobytes())
    sim.lsu_write("cos", cos.astype("<f2").tobytes())
    sim.lsu_write("sin", sin.astype("<f2").tobytes())
    sim.restore_path(Port.RD_LSU)
    sim.restore_path(Port.WR_LSU)
    sim.host_write("r_wt", rot.astype("<f2").tobytes())

    # Multiply 1/2: all read operands NBUF (same domain), output DRAM (independent write port).
    sim.set_path(Port.RD_DPU, "nbuf")
    sim.set_path(Port.WR_DPU, "dram")
    dec_cos = sim.dpu_multiply_fp16(
        "input", "cos", "p_cos", count=280 * 64, kick_name="RoPE_multiply_cos"
    )
    dec_sin = sim.dpu_multiply_fp16(
        "input", "sin", "p_sin", count=280 * 64, kick_name="RoPE_multiply_sin"
    )
    sim.restore_path(Port.RD_DPU)
    sim.restore_path(Port.WR_DPU)

    p_cos = np.frombuffer(sim.read("p_cos", 0, ROPE_ACT_BYTES), dtype="<f2").astype(np.float32).reshape(ROPE_HEAD_SHAPE)
    p_sin = np.frombuffer(sim.read("p_sin", 0, ROPE_ACT_BYTES), dtype="<f2").astype(np.float32).reshape(ROPE_HEAD_SHAPE)
    w = np.frombuffer(sim.read("r_wt", 0, ROPE_WEIGHT_BYTES), dtype="<f2").astype(np.float32).reshape(64, 64)

    # Baseline Rotation Add path: CNA activation/weight DRAM, DPU residual DRAM, DPU output DRAM.
    rot_kick = KickSpec(
        "RoPE_rotation_add_dram_baseline",
        reads=(
            Operand("p_sin", Port.RD_FDMA, "dram"),
            Operand("r_wt", Port.RD_KDMA0, "dram"),
            Operand("p_cos", Port.RD_DPU, "dram"),
        ),
        writes=(Operand("output", Port.WR_DPU, "dram"),),
    )
    rot_dec = check_kick(rot_kick, OFFLINE_P2C_POLICY)
    if not rot_dec.allowed:
        raise OfflineSimError(rot_dec.code, rot_dec.message)
    out = (p_sin @ w + p_cos).astype(np.float16)
    sim.host_write("output", out.astype("<f2").tobytes())
    got = np.frombuffer(sim.host_read("output"), dtype="<f2").astype(np.float32).reshape(ROPE_HEAD_SHAPE)

    # Independent fp32 reference from original fp16 inputs (Gate 4B RoPE reference shape).
    xf = xh.astype(np.float32)
    ref = (xf * sin.astype(np.float32)) @ rot.astype(np.float32) + xf * cos.astype(np.float32)
    max_abs = float(np.max(np.abs(got - ref)))
    finite = bool(np.isfinite(got).all())
    tolerance = 0.03
    numeric_ok = finite and max_abs < tolerance

    assumptions = list(dec_cos.assumptions)
    for tag in dec_sin.assumptions:
        if tag not in assumptions:
            assumptions.append(tag)
    assumptions.append("N2: NBUF input/cos/sin staged through modeled LSU path3 (vendor_static, not hardware verified)")

    return {
        "case": "RoPE_105KiB_layout_reference",
        "model_pass": bool(layout_ok and numeric_ok and rot_dec.allowed),
        "simulation_only": True,
        "this_run_is_hardware_proof": False,
        "evidence_level": "provisional_assumed",
        "hardware_verified": False,
        "requires_hardware_validation": True,
        "layout": {
            "nbuf_data_bytes": nbuf_used,
            "nbuf_data_KiB": nbuf_used / 1024.0,
            "nbuf_nominal_expected_bytes": ROPE_NBUF_NOMINAL_BYTES,
            "nbuf_planner_limit_bytes": NBUF_USABLE_BYTES,
            "nbuf_reserved_start": NBUF_RESERVED_START,
            "guarded_256B_used_bytes": guarded_summary["nbuf"]["used_bytes_including_guards"],
            "allocations": [a.to_dict() for a in sim.planner.allocations],
        },
        "numeric": {
            "shape": list(ROPE_HEAD_SHAPE),
            "max_abs_vs_fp32_reference": max_abs,
            "tolerance": tolerance,
            "finite": finite,
            "reference_formula": "(input*sin)@r_wt + input*cos",
        },
        "assumptions": assumptions,
        "requires_hardware_validation": True,
        "layout_fits_105KiB_planner_cap": layout_ok,
        "multiply_decisions": [dec_cos.evidence, dec_sin.evidence],
        "rotation_add_decision": rot_dec.evidence,
    }


def run_all_cases() -> dict[str, Any]:
    return {
        "simulation_warning": "All results are offline models, not hardware proof. N4/N5/N6 are rejected/unsupported.",
        "capabilities": capability_report(),
        "cases": {
            "N0": case_n0_dram_copy(),
            "N1": case_n1_wr_dpu_nbuf(),
            "N2": case_n2_lsu_nbuf(),
            "N3": case_n3_rd_dpu_nbuf(),
            "N4": case_n4_mixed_rejected(),
            "N5_N6": case_n5_n6_unsupported(),
            "RoPE": case_rope_105k_reference(),
        },
    }


def main() -> int:
    print(json.dumps(run_all_cases(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
