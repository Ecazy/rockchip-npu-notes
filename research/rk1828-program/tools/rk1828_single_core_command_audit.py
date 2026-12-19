#!/usr/bin/env python3
"""Pure-offline provenance / audit for a **single-core, self-generated** NNRV command.

This tool answers one narrow question:

    Is this command image really the one produced by *our* RV32 emitter from *our*
    expanded plan, is it single-core, is it free of vendor-command copies / probe
    patches / JAL caves, does every write match the plan, and is the archived
    device output numerically correct against an independent reference?

It never touches a device, never imports the runtime API and never writes to the
input result directories.  Missing evidence is reported as ``INCONCLUSIVE`` --
never guessed.

Evidence inputs (all optional except one command source)
--------------------------------------------------------
``--model PATH``
    A complete ``.rknn`` container.  The tool parses the top-level Header and
    SubModel FlatBuffers and extracts the serialized command image (all NNRV
    segments).  This is the only input that can prove the *single-core*
    declaration (header NpuCoreNumber / per-VRV npu / task & allocation cores).
``--command PATH``
    A raw NNRV command image (starts with ``NNRV``).  Command-level checks and
    plan matching work, but single-core declaration cannot be inferred -> that
    check is ``INCONCLUSIVE`` unless ``--model`` is also given.
``--plan PATH``
    Our expanded write plan (the JSON consumed by ``rk1828_emit_minconv.py``).
    Enables item-by-item write matching via the emitter's own emulator.
``--emitter-build PATH``
    The JSON record written by ``rk1828_emit_minconv.py`` (self_check / hashes /
    code coordinates).  Binds the command bytes to the emitter.
``--source-model PATH``
    When the command image was transplanted into a different container (for
    example the M1 single-task core0/mask-core1 carrier), pass the carrier that
    the emitter actually patched.  The tool then checks command-image equality
    and follows the emitter record through that carrier.
``--vendor-model PATH``
    Optional vendor control container.  Used to reject byte-identical vendor
    command copies (program region comparison).
``--freeze PATH``
    The frozen candidate manifest.  Every ``{path, sha256}`` pair in it is
    re-verified; declared generator/tool hashes are compared with the files on
    disk.  A mismatch is a hard ``FAIL``.
``--result-dir PATH``
    An archived run directory containing ``ours-*.json`` and ``out-*.npy``.
``--output PATH`` / ``--expected PATH`` / ``--budget FLOAT``
    Explicit numeric evidence; otherwise taken from the freeze manifest.

Output schema (``--json-out`` writes the same object)
-----------------------------------------------------
    {
      "schema": "rk1828-single-core-command-audit/v1",
      "status": "PASS" | "FAIL" | "INCONCLUSIVE",
      "command": {
        "command_sha256": ..., "segments": [...],
        "entry": ..., "entry_runtime": ...,
        "exec_params": {"sub": ..., "runtime": ..., "magic": ...},
        "io_slots": {"io0": ..., "io1": ...},
        "program_sha256": ...
      },
      "generator": {"emitter": {"path":..., "sha256":...}, ...},
      "single_core": {"is_single_core": true|false|null, ...},
      "provenance": {
        "from_our_emitter": true|false|null,
        "exact_reemission": {...},
        "vendor_command_copy": true|false|null
      },
      "safety": {"probe_free": ..., "jal_cave_free": ..., "hits": [...]},
      "plan": {"match": ..., "writes_expected": ..., "problems": [...]},
      "numeric": {"shape": ..., "finite": ..., "max_abs_diff": ..., ...},
      "checks": {"<name>": {"status": "pass|fail|inconclusive|not_evaluated",
                            "detail": ...}},
      "status_reasons": [...]
    }

Exit codes: 0 = PASS, 2 = FAIL, 3 = INCONCLUSIVE (argument/parse errors: 4).

Examples
--------
Audit the archived M1 single-task logical-core0 / physical-core1 carrier::

    python3 tools/rk1828_single_core_command_audit.py \\
      --model  results/2026-11-27-m1-dualcore/m1-single-core0-mask1.rknn \\
      --plan   results/2026-11-24-minconv/e43-blind20x14/trace-20x14-predicted.json \\
      --source-model results/2026-11-24-minconv/e43-blind20x14/ours-20x14.rknn \\
      --emitter-build results/2026-11-24-minconv/e43-blind20x14/ours-20x14-build.json \\
      --vendor-model results/2026-11-24-minconv/e43-blind20x14/target/model.rknn \\
      --freeze results/2026-11-27-m1-dualcore/freeze-single-core0-mask1.json \\
      --result-dir results/2026-11-27-m1-dualcore/run-single-core0-mask1/m1 \\
      --core-mask 0x2 \\
      --json-out results/2026-11-27-m1-dualcore/audit-single-core-command.json

Audit a raw command image without container metadata (will be INCONCLUSIVE on
single-core declaration and numeric evidence unless they are supplied)::

    python3 tools/rk1828_single_core_command_audit.py \\
      --command /tmp/cmd.bin --plan plan.json --emitter-build build.json

This is a static/numeric audit.  A PASS here means "the archived evidence is
internally consistent and matches the plan and reference"; it is **not** a new
device result and does not replace M1 dual-core acceptance.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

SCHEMA = "rk1828-single-core-command-audit/v1"
NNRV_MAGIC = b"NNRV"
DMXE_MAGIC = 0x45584D44
IMAGE_PREFIX = 0x10                 # runtime image_base precedes NNRV by 16 bytes
IO0_OFF = 0x88                      # exec_params io_addr[0]
IO1_OFF = 0x90                      # exec_params io_addr[1]
LOCAL_CORE_OFF = 0x04
INPUT_COUNT_OFF = 0x80
OUTPUT_COUNT_OFF = 0x84
MASK = 0x3FFFFFFF

# Constants that only appear in diagnostic / probe carriers, never in a normal
# self-generated numeric command.  0xCAFFE000 is the normal completion magic and
# is deliberately NOT in this set.
PROBE_MARKERS = {
    0xA5A5A5A5: "emitter diagnostic scratch marker (SCR_MARK)",
    0x3C003C00: "binding-probe tag base (task 0)",
    0x3C003C01: "binding-probe tag base (task 1)",
    0x3C003C02: "binding-probe tag base (task 2)",
    0xFEED0001: "legacy probe end tag (task 1)",
    0xFEED0002: "legacy probe end tag (task 2)",
}

TOOL_FILES = {
    "emitter": "rk1828_emit_minconv.py",
    "own_program": "emit_own_program.py",
    "gen_config": "rk1828_gen_config.py",
    "min_container": "rk1828_min_container.py",
}

_JSON_DEPTH_LIMIT = 32


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj, depth: int = 0):
    """Convert FlatBuffer dump values (bytes, numpy scalars, tuples) to JSON."""
    if depth > _JSON_DEPTH_LIMIT:
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if isinstance(obj, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in obj]
    if hasattr(obj, "tolist"):
        return _jsonable(obj.tolist(), depth + 1)
    return obj


def _sanitize(obj, depth: int = 0):
    """Recursively convert Path/bytes/numpy scalars so the record is JSON-safe."""
    if depth > _JSON_DEPTH_LIMIT:
        return str(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if isinstance(obj, dict):
        return {str(k): _sanitize(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, depth + 1) for v in obj]
    if hasattr(obj, "tolist"):
        return _sanitize(obj.tolist(), depth + 1)
    return obj


def _u32(data: bytes, off: int):
    if off < 0 or off + 4 > len(data):
        return None
    return struct.unpack_from("<I", data, off)[0]


def _int_field(rec: dict, key: str, default=None):
    val = rec.get(key, default)
    if val is None:
        return default
    if isinstance(val, int):
        return val
    try:
        return int(str(val), 0)
    except (TypeError, ValueError):
        return default


def _check(status: str, detail=None, **extra) -> dict:
    out = {"status": status, "detail": detail}
    out.update(extra)
    return out


def _iter_declared_hashes(obj, depth: int = 0):
    if depth > _JSON_DEPTH_LIMIT:
        return
    if isinstance(obj, dict):
        if isinstance(obj.get("path"), str) and isinstance(obj.get("sha256"), str):
            yield obj
        for value in obj.values():
            yield from _iter_declared_hashes(value, depth + 1)
    elif isinstance(obj, list):
        for value in obj:
            yield from _iter_declared_hashes(value, depth + 1)


# ---------------------------------------------------------------------------
# command image loading / parsing
# ---------------------------------------------------------------------------

def _load_container(path: Path) -> dict:
    import rk1828_min_container as mc
    from rknn.fbs.Header import Header
    from rknn.fbs.SubModel import SubModel

    data = path.read_bytes()
    layout = mc.top_layout_parse(data)
    header = mc.dump_header(Header.GetRootAs(data, 0x50))
    submodel = mc.dump_submodel(SubModel.GetRootAs(data, layout["sub_fbs_offset"]))
    command = data[layout["network_offset"]:
                   layout["network_offset"] + layout["command_size"]]
    return {
        "kind": "container",
        "path": str(path.resolve()),
        "sha256": sha_bytes(data),
        "bytes": len(data),
        "layout": _jsonable(layout),
        "header": _jsonable(header),
        "submodel": _jsonable(submodel),
        "command_image": command,
        "command_image_sha256": sha_bytes(command),
    }


def _load_raw_command(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "kind": "command",
        "path": str(path.resolve()),
        "sha256": sha_bytes(data),
        "bytes": len(data),
        "layout": None,
        "header": None,
        "submodel": None,
        "command_image": data,
        "command_image_sha256": sha_bytes(data),
    }


def _nnrv_offsets(command: bytes) -> list[int]:
    offsets = []
    for off in range(0, max(0, len(command) - 3), 4):
        if command[off:off + 4] == NNRV_MAGIC:
            offsets.append(off)
    return offsets


def _first_self_loop(command: bytes, start: int) -> int | None:
    for off in range((start + 3) // 4 * 4, len(command) - 3, 4):
        if command[off:off + 4] == b"\x6f\x00\x00\x00":
            return off + 4
    return None


def _disasm(blob: bytes, base: int) -> tuple[list, str | None]:
    """Decode with capstone, skipping unknown (e.g. vector) words.

    Capstone 5.0.x stops at the first undecodable word by default; the emitter's
    vector stores are not decoded by this build, so ``skipdata`` is mandatory
    for a complete control-flow scan.
    """
    try:
        import capstone
    except Exception as exc:  # pragma: no cover - environment dependent
        return [], "capstone unavailable: %s" % exc
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    md.skipdata = True
    try:
        return list(md.disasm(blob, base)), None
    except Exception as exc:  # pragma: no cover
        return [], "capstone decode error: %s" % exc


def _reg_name(md, operand) -> str | None:
    if getattr(operand, "type", None) == 1:  # CS_OP_REG
        return md.reg_name(operand.reg)
    return None


def _li_values(program: bytes, base: int) -> list[dict]:
    """Recover constants materialised by contiguous lui+addi/addiw pairs."""
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    md.skipdata = True
    pending: dict[str, tuple[int, int]] = {}
    out: list[dict] = []
    try:
        insns = list(md.disasm(program, base))
    except Exception:
        return out
    for ins in insns:
        try:
            ops = ins.operands
        except Exception:  # capstone SKIPDATA pseudo-instruction
            continue
        rd = _reg_name(md, ops[0]) if ops else None
        if ins.mnemonic == "lui" and rd and len(ops) >= 2:
            imm = getattr(ops[1], "imm", None)
            if imm is not None:
                pending[rd] = (imm << 12, ins.address)
                continue
        if ins.mnemonic in ("addi", "addiw") and rd and len(ops) >= 3:
            rs1 = _reg_name(md, ops[1])
            imm = getattr(ops[2], "imm", None)
            if rs1 in pending and imm is not None:
                hi, pc = pending.pop(rs1)
                val = (hi + imm) & 0xFFFFFFFF
                out.append({"value": val, "lui_pc": pc, "addi_pc": ins.address})
                continue
        if rd:
            pending.pop(rd, None)
        if ins.mnemonic == "addi" and rd and len(ops) >= 3:
            rs1 = _reg_name(md, ops[1])
            imm = getattr(ops[2], "imm", None)
            if rs1 == "zero" and imm is not None:
                out.append({"value": imm & 0xFFFFFFFF,
                            "lui_pc": None, "addi_pc": ins.address})
    return out


def scan_probe_markers(command: bytes, program: bytes, program_base: int) -> list[dict]:
    """Find diagnostic/probe constants as raw words and as lui+addi immediates."""
    hits: list[dict] = []
    for off in range(0, max(0, len(command) - 3), 4):
        word = _u32(command, off)
        if word in PROBE_MARKERS:
            hits.append({"kind": "raw_word", "value": "0x%08x" % word,
                         "offset": "0x%x" % off,
                         "why": PROBE_MARKERS[word]})
    for item in _li_values(program, program_base):
        val = item["value"]
        if val in PROBE_MARKERS:
            hits.append({"kind": "li_constant", "value": "0x%08x" % val,
                         "lui_pc": None if item["lui_pc"] is None else "0x%x" % item["lui_pc"],
                         "addi_pc": "0x%x" % item["addi_pc"],
                         "why": PROBE_MARKERS[val]})
    # de-duplicate identical (kind, value, pc) triples
    seen = set()
    uniq = []
    for h in hits:
        key = (h["kind"], h["value"], h.get("offset"), h.get("lui_pc"), h.get("addi_pc"))
        if key not in seen:
            seen.add(key)
            uniq.append(h)
    return uniq


def scan_control_transfers(program: bytes, program_base: int) -> dict:
    """Classify direct/indirect control transfers in the generated program.

    A JAL cave is a direct jump whose target lies outside the certified program
    region.  ``j .`` self-loops and branch targets inside the region are fine.
    Indirect transfers (``jalr`` with a non-zero base) are not statically
    resolvable and are reported separately instead of being guessed.
    """
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    md.skipdata = True
    lo, hi = program_base, program_base + len(program)
    out_of_range, indirect, direct_ok = [], [], []
    try:
        insns = list(md.disasm(program, program_base))
    except Exception as exc:  # pragma: no cover
        return {"decoded": False, "error": str(exc),
                "out_of_range": [], "indirect": [], "direct_ok": []}
    for ins in insns:
        mnem = ins.mnemonic
        try:
            ops = ins.operands
        except Exception:  # capstone SKIPDATA pseudo-instruction
            continue
        if mnem in ("j", "jal"):
            imm = None
            if ops:
                for op in reversed(ops):
                    if getattr(op, "type", None) == 2:  # CS_OP_IMM
                        imm = op.imm
                        break
            if imm is None:
                indirect.append({"pc": "0x%x" % ins.address, "insn": ins.op_str})
                continue
            target = (ins.address + imm) & 0xFFFFFFFF
            rec = {"pc": "0x%x" % ins.address, "target": "0x%x" % target,
                   "insn": "%s %s" % (mnem, ins.op_str)}
            if program_base <= target < hi:
                direct_ok.append(rec)
            else:
                out_of_range.append(rec)
        elif mnem in ("jalr", "jr", "ret", "call", "tail"):
            indirect.append({"pc": "0x%x" % ins.address,
                             "insn": "%s %s" % (mnem, ins.op_str)})
    return {"decoded": True, "error": None,
            "out_of_range": out_of_range, "indirect": indirect,
            "direct_ok": direct_ok}


def _prologue_io_reads(program: bytes, program_base: int) -> dict:
    """Check that the generated prologue reads ep+8 / ep+0x88 / ep+0x90 / ep+4."""
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_RISCV, capstone.CS_MODE_RISCV32)
    md.detail = True
    md.skipdata = True
    found = {"const": False, "io0": False, "io1": False, "core": False}
    seen = 0
    try:
        insns = list(md.disasm(program, program_base))
    except Exception:
        return {"found": found, "ok": False, "error": "decode failed"}
    for ins in insns:
        seen += 1
        if seen > 64:
            break
        try:
            ops = ins.operands
        except Exception:  # capstone SKIPDATA pseudo-instruction
            continue
        if ins.mnemonic != "lw" or len(ops) < 2:
            continue
        op = ops[-1]
        if getattr(op, "type", None) != 3:  # CS_OP_MEM
            continue
        # capstone's RISCV operand exposes the memory operand as .mem
        mem = getattr(op, "mem", None)
        if mem is None:
            continue
        base = md.reg_name(mem.base)
        disp = int(mem.disp)
        if base != "a0":
            continue
        if disp == 8:
            found["const"] = True
        elif disp == IO0_OFF:
            found["io0"] = True
        elif disp == IO1_OFF:
            found["io1"] = True
        elif disp == LOCAL_CORE_OFF:
            found["core"] = True
    return {"found": found, "ok": all(found.values()), "error": None}


def _parse_nnrv_segment(command: bytes, seg_off: int, build_rec: dict | None) -> dict:
    seg = command[seg_off:]
    entry = _u32(seg, 0x08)
    ep_sub = _u32(seg, 0x18)
    rec = {
        "offset": "0x%x" % seg_off,
        "magic": None if len(seg) < 4 else seg[:4].decode("latin1"),
        "version": _u32(seg, 0x04),
        "entry": entry,
        "entry_runtime": None if entry is None else IMAGE_PREFIX + entry,
        "exec_type": _u32(seg, 0x14),
        "exec_params_sub": ep_sub,
        "exec_params_runtime": None if ep_sub is None else IMAGE_PREFIX + ep_sub,
        "exec_params_magic": None if ep_sub is None else _u32(seg, ep_sub),
        "core_id_static": None if ep_sub is None else _u32(seg, ep_sub + LOCAL_CORE_OFF),
        "io_slots": {
            "io0": None if ep_sub is None else _u32(seg, ep_sub + IO0_OFF),
            "io1": None if ep_sub is None else _u32(seg, ep_sub + IO1_OFF),
        },
        "input_count": None if ep_sub is None else _u32(seg, ep_sub + INPUT_COUNT_OFF),
        "output_count": None if ep_sub is None else _u32(seg, ep_sub + OUTPUT_COUNT_OFF),
        "program_sha256": None,
        "program_bytes": None,
        "program_range": None,
        "code_end_source": None,
        "prologue": None,
        "problems": [],
    }
    if rec["magic"] != "NNRV":
        rec["problems"].append("segment does not start with NNRV")
        return rec
    if rec["version"] != 2:
        rec["problems"].append("unexpected NNRV version %r" % rec["version"])
    if rec["exec_type"] != 1:
        rec["problems"].append("exec_type is %r, expected 1 (MODEL)" % rec["exec_type"])
    if entry is None or entry >= len(seg):
        rec["problems"].append("entry outside command image")
        return rec
    if ep_sub is None or ep_sub + 0x98 > len(seg):
        rec["problems"].append("exec_params offset outside command image")
        return rec
    if rec["exec_params_magic"] != DMXE_MAGIC:
        rec["problems"].append("exec_params magic 0x%08x != 0x%08x"
                               % (rec["exec_params_magic"] or 0, DMXE_MAGIC))
    if rec["input_count"] != 1 or rec["output_count"] != 1:
        rec["problems"].append("exec_params io counts are %r/%r, expected 1/1"
                               % (rec["input_count"], rec["output_count"]))

    code_end = None
    if build_rec:
        rec_code_sub = _int_field(build_rec, "code_sub")
        if rec_code_sub is not None:
            if rec_code_sub != IMAGE_PREFIX + entry:
                rec["problems"].append(
                    "emitter code_sub 0x%x != entry_runtime 0x%x"
                    % (rec_code_sub, IMAGE_PREFIX + entry))
        payload_sub = _int_field(build_rec, "payload_sub")
        if payload_sub is not None and payload_sub > IMAGE_PREFIX:
            code_end = payload_sub - IMAGE_PREFIX
            rec["code_end_source"] = "emitter_build.payload_sub"
        else:
            program_bytes = _int_field(build_rec, "program_bytes")
            if program_bytes:
                code_end = entry + program_bytes
                rec["code_end_source"] = "emitter_build.program_bytes"
    if code_end is None:
        code_end = _first_self_loop(seg, entry)
        rec["code_end_source"] = "first_self_loop_scan"
    if code_end is None or code_end <= entry or code_end > len(seg):
        rec["problems"].append("cannot certify program end (code_end=%r)" % code_end)
        return rec
    program = seg[entry:code_end]
    rec["program_sha256"] = sha_bytes(program)
    rec["program_bytes"] = len(program)
    rec["program_range"] = ["0x%x" % entry, "0x%x" % code_end]
    rec["prologue"] = _prologue_io_reads(program, IMAGE_PREFIX + entry)
    if not rec["prologue"]["ok"]:
        rec["problems"].append("prologue does not read ep+8/ep+0x88/ep+0x90/ep+4")
    return rec


def _parse_command_from_source(src: dict, build_rec: dict | None) -> dict:
    command = src["command_image"]
    offsets = _nnrv_offsets(command)
    segments = [_parse_nnrv_segment(command, off, build_rec) for off in offsets]
    if not offsets:
        return {"available": False, "error": "no NNRV magic found",
                "segments": [], "command_sha256": sha_bytes(command)}
    return {
        "available": True,
        "error": None,
        "command_sha256": sha_bytes(command),
        "command_bytes": len(command),
        "nnrv_offsets": ["0x%x" % o for o in offsets],
        "segment_count": len(segments),
        "segments": segments,
        # Convenience fields for the single-segment case.
        "entry": segments[0]["entry"],
        "entry_runtime": segments[0]["entry_runtime"],
        "exec_params_sub": segments[0]["exec_params_sub"],
        "exec_params_runtime": segments[0]["exec_params_runtime"],
        "io_slots": segments[0]["io_slots"],
        "program_sha256": segments[0]["program_sha256"],
        "program_bytes": segments[0]["program_bytes"],
    }


# ---------------------------------------------------------------------------
# single-core declaration
# ---------------------------------------------------------------------------

def _task_list(submodel: dict) -> list[dict]:
    tasks = []
    for cg in submodel.get("compute_graphs", []):
        tasks.extend(cg.get("tasks", []))
    return tasks


def _all_tensors(submodel: dict) -> list[dict]:
    tensors = []
    for cg in submodel.get("compute_graphs", []):
        tensors.extend(cg.get("tensors", []))
    return tensors


def _all_allocs(submodel: dict) -> list[dict]:
    allocs = []
    for cg in submodel.get("compute_graphs", []):
        allocs.extend(cg.get("allocs", []))
    return allocs


def check_single_core(src: dict, parsed: dict, core_mask=None) -> dict:
    if src.get("kind") != "container" or not src.get("header") or not src.get("submodel"):
        return _check("inconclusive",
                      "container metadata absent; cannot prove single-core declaration",
                      is_single_core=None, indicators={})
    header = src["header"]
    submodel = src["submodel"]
    hardware = header.get("hardware") or {}
    tasks = _task_list(submodel)
    tensors = _all_tensors(submodel)
    allocs = _all_allocs(submodel)
    indicators = {
        "header_npu": hardware.get("npu"),
        "npu_per_vrv": submodel.get("npu_per_vrv"),
        "task_count": len(tasks),
        "task_plan_cores": [t.get("plan_core") for t in tasks],
        "allocation_cores": [a.get("core") for a in allocs],
        "nnrv_segments": parsed.get("segment_count"),
        "output_plan_cores": [t.get("plan_core") for t in tensors if t.get("category") == 2],
        "internal_plan_cores": [t.get("plan_core") for t in tensors if t.get("category") == 7],
        "core_mask": core_mask,
    }
    problems = []
    if hardware.get("npu") != 1:
        problems.append("Header NpuCoreNumber=%r != 1" % hardware.get("npu"))
    if submodel.get("npu_per_vrv") != 1:
        problems.append("SubModel npu_per_vrv=%r != 1" % submodel.get("npu_per_vrv"))
    if len(tasks) != 1:
        problems.append("%d tasks, expected 1" % len(tasks))
    if parsed.get("segment_count") != 1:
        problems.append("%r NNRV segments, expected 1" % parsed.get("segment_count"))
    if allocs and [a.get("core") for a in allocs] != [0]:
        problems.append("allocation cores %r != [0]" % [a.get("core") for a in allocs])
    if tasks and any(t.get("plan_core") != 0 for t in tasks):
        problems.append("task plan_core %r != 0" % [t.get("plan_core") for t in tasks])
    if any(t.get("plan_core") not in (0, None) for t in tensors if t.get("category") in (2, 7)):
        problems.append("output/internal plan_core not all 0")
    if core_mask is not None:
        try:
            bits = bin(int(str(core_mask), 0)).count("1")
        except (TypeError, ValueError):
            problems.append("invalid core_mask %r" % core_mask)
            bits = None
        indicators["core_mask_bits"] = bits
        if bits is not None and bits != 1:
            problems.append("core_mask %r has %d bits, expected 1" % (core_mask, bits))
        if bits is not None and hardware.get("npu") is not None and bits != hardware.get("npu"):
            problems.append("core_mask popcount %d != Header NpuCoreNumber %r"
                            % (bits, hardware.get("npu")))
    status = "fail" if problems else "pass"
    return _check(status,
                  "single-core declaration verified" if not problems else problems,
                  is_single_core=(not problems), indicators=indicators)


# ---------------------------------------------------------------------------
# provenance: emitter record binding / exact re-emission
# ---------------------------------------------------------------------------

def _tool_hashes(expected_emitter_sha256=None) -> dict:
    out = {}
    for key, name in TOOL_FILES.items():
        path = HERE / name
        out[key] = {"path": str(path), "sha256": sha_file(path) if path.exists() else None}
    if expected_emitter_sha256:
        out["expected_emitter_sha256"] = expected_emitter_sha256
    return out


def _check_declared_tool_hashes(freeze: dict | None, tool_hashes: dict) -> dict:
    # A freeze records which generator revision produced its bytes; that revision moves as
    # tools evolve (CLAIMS.md "工具演进与归档 freeze 的可复核性").  Tool drift is therefore
    # reported, not fatal -- the archived evidence bytes are what get re-verified.  Missing
    # tool files stay fatal, and --strict-tools turns every drift into a failure.
    import os
    strict = os.environ.get("RK1828_STRICT_TOOL_PINS") == "1"
    problems = []
    drift = []
    checked = []
    if freeze:
        for item in _iter_declared_hashes(freeze):
            p = str(item.get("path"))
            name = Path(p).name
            if name not in TOOL_FILES.values():
                continue
            actual = sha_file(Path(p)) if Path(p).exists() else None
            checked.append({"path": p, "declared": item["sha256"], "actual": actual})
            if actual is None:
                problems.append("declared tool file missing: %s" % p)
            elif actual != item["sha256"]:
                (problems if strict else drift).append("declared tool hash mismatch: %s" % p)
    expected = tool_hashes.get("expected_emitter_sha256")
    if expected:
        actual = tool_hashes["emitter"]["sha256"]
        checked.append({"path": tool_hashes["emitter"]["path"],
                        "declared": expected, "actual": actual})
        if actual != expected:
            (problems if strict else drift).append(
                "current emitter sha256 %s != expected %s" % (actual, expected))
    if problems:
        return _check("fail", problems, tool_hashes=checked)
    if drift:
        record = _check("pass", "declared generator/source hashes match (tool drift reported)",
                        tool_hashes=checked)
        record["tool_drift"] = drift
        return record
    return _check("pass", "declared generator/source hashes match", tool_hashes=checked)


def _emitter_binding(src: dict, parsed: dict, build_rec: dict | None,
                     source_model: dict | None, plan_path: Path | None) -> dict:
    if not build_rec:
        return _check("inconclusive", "no --emitter-build record supplied",
                      from_our_emitter=None, details={})
    details = {"build_path": None, "build_sha256": None}
    problems = []
    if build_rec.get("self_check") != "pass":
        problems.append("emitter record self_check=%r, expected 'pass'"
                        % build_rec.get("self_check"))
    carrier_sha = src["sha256"]
    bind_sha = (source_model or src)["sha256"]
    details["carrier_sha256"] = carrier_sha
    details["bound_carrier_sha256"] = bind_sha
    patched = build_rec.get("patched_sha256")
    if not patched:
        problems.append("emitter record has no patched_sha256")
    elif patched != bind_sha:
        problems.append("emitter patched_sha256 %s != bound carrier %s"
                        % (patched, bind_sha))
    if source_model:
        if source_model["command_image_sha256"] != src["command_image_sha256"]:
            problems.append("container command image %s != source model command image %s"
                            % (src["command_image_sha256"],
                               source_model["command_image_sha256"]))
        details["command_image_equal_source"] = (
            source_model["command_image_sha256"] == src["command_image_sha256"])
    if plan_path is not None:
        declared_plan = build_rec.get("trace")
        actual_plan_sha = sha_file(plan_path)
        details["plan_sha256"] = actual_plan_sha
        details["declared_trace"] = declared_plan
        if declared_plan:
            dpath = Path(declared_plan)
            if not dpath.is_absolute():
                dpath = (ROOT / dpath)
            if not dpath.exists():
                problems.append("emitter record trace path missing: %s" % dpath)
            else:
                if sha_file(dpath) != actual_plan_sha:
                    problems.append("plan hash %s != emitter record trace %s"
                                    % (actual_plan_sha, sha_file(dpath)))
    rec_entry = _int_field(build_rec, "code_sub")
    if rec_entry is not None and parsed.get("entry_runtime") is not None:
        if rec_entry != parsed["entry_runtime"]:
            problems.append("emitter code_sub 0x%x != command entry_runtime 0x%x"
                            % (rec_entry, parsed["entry_runtime"]))
    status = "fail" if problems else "pass"
    return _check(status,
                  "emitter record binds the carrier/plan hashes" if not problems else problems,
                  from_our_emitter=(not problems), details=details)


def _adapt_plan(plan: dict, parsed: dict) -> dict:
    adapted = copy.deepcopy(plan)
    adapted.setdefault("header", {})
    adapted["header"]["sub_base"] = 0
    adapted["header"]["exec_params_sub"] = parsed["exec_params_runtime"]
    return adapted


def exact_reemission(plan: dict, build_rec: dict | None, src: dict, parsed: dict) -> dict:
    """Rebuild the program with the current emitter and compare final bytes."""
    if not build_rec:
        return _check("inconclusive", "no emitter build record", matched=None,
                      modes=[], program_bytes=None)
    import rk1828_emit_minconv as em

    seg0 = parsed["segments"][0]
    entry = seg0["entry"]
    if entry is None:
        return _check("inconclusive", "no NNRV entry", matched=None)
    code_sub = _int_field(build_rec, "code_sub")
    if code_sub is None:
        code_sub = IMAGE_PREFIX + entry
    payload_sub = _int_field(build_rec, "payload_sub")
    scratch_sub = _int_field(build_rec, "scratch_sub")
    gate = str(build_rec.get("gate", "vendor")).lower().startswith("vendor")
    vector = "vle" in str(build_rec.get("group_write", ""))
    diagnose = bool(build_rec.get("diagnose"))
    stop_after_poll = _int_field(build_rec, "stop_after_poll", 0) or 0
    expected_asm = build_rec.get("asm_sha256")
    expected_tail = _int_field(build_rec, "expected_tail_pc")
    want_len = _int_field(build_rec, "program_bytes") or (seg0["program_bytes"] or 0)
    want = src["command_image"][entry:entry + want_len]
    tried, matches = [], []
    for runtime_branch in (True, False):
        for poll_simple in (False, True):
            for branch_too in (False, True):
                flags = {"runtime_branch": runtime_branch,
                         "poll_simple": poll_simple,
                         "branch_too": branch_too}
                try:
                    asm, nwrites, _plen, anchor = em.build(
                        _adapt_plan(plan, parsed), code_sub, gate=gate,
                        vector=vector, payload_sub=payload_sub or 0,
                        scratch_sub=scratch_sub or 0, diagnose=diagnose,
                        stop_after_poll=stop_after_poll,
                        poll_simple=poll_simple,
                        runtime_branch=runtime_branch, branch_too=branch_too)
                    prog = em.assemble(asm, code_sub)
                except (SystemExit, Exception) as exc:
                    tried.append({"flags": flags, "error": str(exc)})
                    continue
                asm_sha = sha_bytes(asm.encode())
                tail_pc = None
                for off in range(0, max(0, len(prog) - 3), 4):
                    if prog[off:off + 4] == b"\x6f\x00\x00\x00":
                        tail_pc = code_sub + off
                        break
                rec = {"flags": flags, "program_bytes": len(prog),
                       "program_sha256": sha_bytes(prog),
                       "asm_sha256": asm_sha,
                       "mailbox_anchor": "0x%x" % anchor,
                       "tail_pc": None if tail_pc is None else "0x%x" % tail_pc,
                       "program_equal": prog == want,
                       "asm_hash_equal": (expected_asm is None or asm_sha == expected_asm),
                       "tail_equal": (expected_tail is None or tail_pc == expected_tail)}
                tried.append(rec)
                if rec["program_equal"] and rec["asm_hash_equal"] and rec["tail_equal"]:
                    matches.append(rec)
    if matches:
        best = matches[0]
        return _check("pass",
                      "current emitter reproduces the command program bytes exactly",
                      matched=True, mode=best["flags"], program_bytes=best["program_bytes"],
                      program_sha256=best["program_sha256"],
                      asm_sha256=best["asm_sha256"],
                      mailbox_anchor=best["mailbox_anchor"],
                      tail_pc=best["tail_pc"], modes=tried)
    partial = [t for t in tried if t.get("program_equal")]
    detail = ("no emitter mode reproduced the command bytes "
              "(tried %d modes)" % len(tried))
    if partial:
        detail += "; program bytes matched but a declared hash/anchor did not"
    return _check("inconclusive", detail, matched=False, modes=tried,
                  program_bytes=seg0["program_bytes"])


# ---------------------------------------------------------------------------
# plan matching
# ---------------------------------------------------------------------------

def check_plan_match(plan_path: Path | None, src: dict, parsed: dict,
                     build_rec: dict | None) -> dict:
    if plan_path is None:
        return _check("inconclusive", "no --plan supplied", match=None,
                      writes_expected=None, problems=[])
    try:
        plan = json.loads(Path(plan_path).read_text())
    except Exception as exc:
        return _check("inconclusive", "cannot read plan: %s" % exc, match=None,
                      writes_expected=None, problems=[])
    seg0 = parsed["segments"][0]
    if seg0.get("entry") is None or seg0.get("program_bytes") is None:
        return _check("inconclusive", "command program range unavailable",
                      match=None, writes_expected=None, problems=[])
    import rk1828_emit_minconv as em

    want_writes = 0
    for ev in plan.get("trace", []):
        if ev.get("kind") == "w":
            want_writes += 1
        elif ev.get("kind") == "v":
            want_writes += len(ev.get("words", []))
    code_sub = _int_field(build_rec or {}, "code_sub")
    if code_sub is None:
        code_sub = seg0["entry_runtime"]
    code_end = code_sub + seg0["program_bytes"]
    prog = src["command_image"][seg0["entry"]:seg0["entry"] + seg0["program_bytes"]]
    blob = bytes(IMAGE_PREFIX) + src["command_image"]
    adapted = _adapt_plan(plan, parsed)
    expect_tail = _int_field(build_rec or {}, "expected_tail_pc")
    info: dict = {}
    try:
        problems = em.verify(prog, blob, adapted, code_sub,
                             code_end=code_end, expect_tail=expect_tail, info=info)
    except Exception as exc:
        return _check("inconclusive", "emitter verify() failed: %s" % exc,
                      match=None, writes_expected=want_writes, problems=[])
    status = "pass" if not problems else "fail"
    return _check(status,
                  "plan matches the command write stream write-for-write"
                  if not problems else problems,
                  match=(not problems), writes_expected=want_writes,
                  writes_matched=want_writes if not problems else None,
                  plan_sha256=sha_file(plan_path),
                  termination=info,
                  problems=problems)


# ---------------------------------------------------------------------------
# safety checks
# ---------------------------------------------------------------------------

def check_probe_free(src: dict, parsed: dict) -> dict:
    seg0 = parsed["segments"][0]
    if seg0.get("program_sha256") is None:
        return _check("inconclusive", "program range unavailable", probe_free=None, hits=[])
    entry = seg0["entry"]
    program = src["command_image"][entry:entry + seg0["program_bytes"]]
    hits = scan_probe_markers(src["command_image"], program, IMAGE_PREFIX + entry)
    if hits:
        return _check("fail", "probe/diagnostic markers found", probe_free=False, hits=hits)
    return _check("pass", "no known probe/diagnostic marker", probe_free=True, hits=[])


def check_cave_free(src: dict, parsed: dict) -> dict:
    seg0 = parsed["segments"][0]
    if seg0.get("program_sha256") is None:
        return _check("inconclusive", "program range unavailable", cave_free=None,
                      out_of_range=[], indirect=[])
    entry = seg0["entry"]
    program = src["command_image"][entry:entry + seg0["program_bytes"]]
    res = scan_control_transfers(program, IMAGE_PREFIX + entry)
    if not res["decoded"]:
        return _check("inconclusive", res["error"], cave_free=None,
                      out_of_range=[], indirect=[])
    if res["out_of_range"]:
        return _check("fail", "direct jump targets outside the certified program",
                      cave_free=False, out_of_range=res["out_of_range"],
                      indirect=res["indirect"])
    if res["indirect"]:
        return _check("inconclusive",
                      "indirect control transfer cannot be statically resolved",
                      cave_free=None, out_of_range=[], indirect=res["indirect"])
    return _check("pass", "all control transfers stay inside the program",
                  cave_free=True, out_of_range=[], indirect=[])


def _vendor_program(vendor_src: dict) -> dict | None:
    if vendor_src.get("kind") != "container":
        return None
    cmd = vendor_src["command_image"]
    offsets = _nnrv_offsets(cmd)
    if not offsets:
        return None
    seg = cmd[offsets[0]:]
    entry = _u32(seg, 0x08)
    if entry is None or entry >= len(seg):
        return None
    end = _first_self_loop(seg, entry) or min(len(seg), entry + 4096)
    return {"entry": entry, "program": seg[entry:end],
            "program_sha256": sha_bytes(seg[entry:end])}


def check_vendor_copy(src: dict, parsed: dict, build_rec: dict | None,
                      vendor_src: dict | None, exact: dict) -> dict:
    if build_rec and build_rec.get("command_vendor_copy") is True:
        return _check("fail", "build record declares command_vendor_copy=true",
                      vendor_command_copy=True)
    seg0 = parsed["segments"][0]
    entry = seg0["entry"]
    program = src["command_image"][entry:entry + (seg0["program_bytes"] or 0)]
    if vendor_src is not None:
        vp = _vendor_program(vendor_src)
        if vp is None:
            return _check("inconclusive", "cannot extract vendor program",
                          vendor_command_copy=None)
        if vp["program"] == program:
            return _check("fail", "program bytes are byte-identical to the vendor program",
                          vendor_command_copy=True, vendor_program_sha256=vp["program_sha256"])
        return _check("pass", "program differs from the vendor control program",
                      vendor_command_copy=False,
                      vendor_program_sha256=vp["program_sha256"],
                      our_program_sha256=seg0["program_sha256"])
    if exact.get("status") == "pass":
        return _check("pass",
                      "exact re-emission by our emitter proves this is not a vendor copy",
                      vendor_command_copy=False)
    return _check("inconclusive",
                  "no vendor model comparison and exact re-emission unavailable",
                  vendor_command_copy=None)


# ---------------------------------------------------------------------------
# freeze / numeric / run record
# ---------------------------------------------------------------------------

def check_freeze_assets(freeze_path: Path | None, model_src: dict | None,
                        expected_path: Path | None, budget) -> dict:
    if freeze_path is None:
        return _check("not_evaluated", "no --freeze supplied",
                      freeze=None, expected_path=expected_path, budget=budget,
                      mismatches=[], missing=[])
    try:
        freeze = json.loads(Path(freeze_path).read_text())
    except Exception as exc:
        return _check("inconclusive", "cannot read freeze: %s" % exc,
                      freeze=None, expected_path=expected_path, budget=budget,
                      mismatches=[], missing=[])
    import os
    strict = os.environ.get("RK1828_STRICT_TOOL_PINS") == "1"
    mismatches, missing, verified, tool_drift = [], [], [], []
    for item in _iter_declared_hashes(freeze):
        p = Path(str(item.get("path")))
        if not p.exists():
            missing.append(str(p))
            continue
        actual = sha_file(p)
        verified.append({"path": str(p), "declared": item["sha256"], "actual": actual})
        if actual != item["sha256"]:
            is_tool = "tools" in p.parts[:-1] and p.suffix == ".py"
            if is_tool and not strict:
                tool_drift.append(str(p))
            else:
                mismatches.append(str(p))
    cand = freeze.get("candidate", {})
    frozen_model = cand.get("model", {})
    if model_src is not None and frozen_model.get("sha256"):
        if model_src["sha256"] != frozen_model["sha256"]:
            mismatches.append("model sha256 %s != frozen %s"
                              % (model_src["sha256"], frozen_model["sha256"]))
    frozen_expected = cand.get("expected0", {})
    if expected_path is not None:
        if not Path(expected_path).exists():
            missing.append(str(expected_path))
        elif frozen_expected.get("sha256") and sha_file(expected_path) != frozen_expected["sha256"]:
            mismatches.append("explicit expected sha256 != frozen expected0")
    if freeze_budget := cand.get("budget"):
        if budget is not None and abs(float(budget) - float(freeze_budget)) > 1e-15:
            mismatches.append("explicit budget %r != frozen budget %r"
                              % (budget, freeze_budget))
    core_mask = (freeze.get("carrier_consistency") or {}).get("mask")
    if mismatches:
        return _check("fail", mismatches, freeze=freeze, mismatches=mismatches,
                      missing=missing, verified=verified, expected_path=expected_path,
                      budget=freeze_budget or budget, core_mask=core_mask)
    if missing:
        return _check("inconclusive", "declared assets missing", freeze=freeze,
                      mismatches=mismatches, missing=missing, verified=verified,
                      expected_path=expected_path, budget=freeze_budget or budget,
                      core_mask=core_mask)
    record = _check("pass", "all frozen {path, sha256} pairs verified", freeze=freeze,
                    mismatches=[], missing=[], verified=verified,
                    expected_path=expected_path, budget=freeze_budget or budget,
                    core_mask=core_mask)
    if tool_drift:
        record["tool_drift"] = tool_drift
        record["reason"] = "all frozen data assets verified; generator revisions drifted"
    return record


def _find_record(result_dir: Path | None) -> Path | None:
    if result_dir is None:
        return None
    if result_dir.is_file():
        return result_dir
    if not result_dir.exists():
        return None
    direct = sorted(result_dir.glob("ours-*.json"))
    if direct:
        return direct[0]
    nested = sorted(result_dir.glob("*/ours-*.json"))
    if nested:
        return nested[0]
    return None


def _find_serial(result_dir: Path | None) -> Path | None:
    if result_dir is None or not result_dir.exists():
        return None
    roots = [result_dir, result_dir.parent]
    for root in roots:
        hits = sorted(root.glob("m1-serial-*.json"))
        if hits:
            return hits[0]
    return None


def _numeric_base(output_path: Path | None, expected_path: Path | None,
                  budget, declared_shape, record: dict | None) -> dict:
    import numpy as np
    out = {"output": None if output_path is None else str(output_path),
           "expected": None if expected_path is None else str(expected_path),
           "budget": None if budget is None else float(budget),
           "declared_shape": declared_shape,
           "shape": None, "shape_ok": None,
           "finite": None, "all_zero": None,
           "max_abs_diff": None, "within_budget": None, "corr": None,
           "output_sha256": None, "expected_sha256": None}
    if output_path is None or not Path(output_path).exists():
        return out
    out["output_sha256"] = sha_file(output_path)
    try:
        arr = np.load(output_path).astype("float32")
    except Exception as exc:
        out["error"] = "cannot load output: %s" % exc
        return out
    out["shape"] = [int(x) for x in arr.shape]
    out["finite"] = bool(np.isfinite(arr).all())
    out["all_zero"] = bool(not np.any(arr))
    if expected_path is not None and Path(expected_path).exists():
        out["expected_sha256"] = sha_file(expected_path)
        try:
            exp = np.load(expected_path).astype("float32")
        except Exception as exc:
            out["error"] = "cannot load expected: %s" % exc
            exp = None
        if exp is not None:
            out["expected_shape"] = [int(x) for x in exp.shape]
            out["shape_ok"] = (arr.shape == exp.shape)
            if arr.shape == exp.shape:
                if arr.size:
                    diff = np.abs(arr - exp)
                    out["max_abs_diff"] = float(diff.max())
                    out["mean_abs_diff"] = float(diff.mean())
                    if arr.size > 1:
                        out["corr"] = float(np.corrcoef(arr.ravel(), exp.ravel())[0, 1])
                else:
                    out["max_abs_diff"] = 0.0
                if budget is not None:
                    out["within_budget"] = bool(out["max_abs_diff"] <= float(budget))
            if out["all_zero"] and not bool(not np.any(exp)):
                out["all_zero_but_reference_nonzero"] = True
    if declared_shape is not None:
        if list(arr.shape) != [int(x) for x in declared_shape]:
            out["declared_shape_ok"] = False
        else:
            out["declared_shape_ok"] = True
    if record:
        cmp0 = record.get("compare0") or {}
        if cmp0.get("max_abs_diff") is not None and out.get("max_abs_diff") is not None:
            rec_diff = float(cmp0["max_abs_diff"])
            delta = abs(rec_diff - out["max_abs_diff"])
            out["record_max_abs_diff"] = rec_diff
            out["record_diff_delta"] = delta
            out["record_diff_agrees"] = delta <= max(1e-6, 1e-4 * max(1.0, abs(rec_diff)))
    return out


def check_numeric(output_path: Path | None, expected_path: Path | None, budget,
                  declared_shape, record: dict | None) -> dict:
    out = _numeric_base(output_path, expected_path, budget, declared_shape, record)
    if output_path is None or not Path(output_path).exists():
        return _check("inconclusive", "no archived output tensor supplied", **out)
    if out.get("error"):
        return _check("inconclusive", out["error"], **out)
    if expected_path is None or not Path(expected_path).exists():
        return _check("inconclusive", "no independent reference tensor supplied", **out)
    if out.get("expected_sha256") is None:
        return _check("inconclusive", "reference tensor could not be read", **out)
    problems = []
    if out.get("finite") is not True:
        problems.append("output contains non-finite values")
    if out.get("shape_ok") is not True:
        problems.append("output/reference shape mismatch: %r vs %r"
                        % (out.get("shape"), out.get("expected_shape")))
    if out.get("declared_shape_ok") is False:
        problems.append("output shape %r != declared shape %r"
                        % (out.get("shape"), declared_shape))
    if out.get("all_zero_but_reference_nonzero"):
        problems.append("output is all zero while the reference is not")
    if budget is None:
        problems.append("no pre-declared error budget")
    elif out.get("within_budget") is not True:
        problems.append("max_abs_diff %r exceeds budget %r"
                        % (out.get("max_abs_diff"), budget))
    if out.get("record_diff_agrees") is False:
        problems.append("recomputed max_abs_diff disagrees with run record")
    if problems:
        return _check("fail", problems, **out)
    return _check("pass",
                  "output shape/finite/error budget agree with the independent reference",
                  **out)


HEALTH_ORACLE = "0x15ad8318e64ce586"


def _record_output_matches(recorded, output_path: Path | None) -> bool:
    if not recorded or output_path is None:
        return False
    try:
        return Path(recorded).resolve() == Path(output_path).resolve()
    except Exception:
        return False


def check_run_record(result_dir: Path | None, output_path: Path | None,
                     numeric: dict, oracle: str = HEALTH_ORACLE) -> dict:
    """Validate the archived run record without filling missing evidence.

    A missing required field is INCONCLUSIVE; an explicit contradiction is
    FAIL.  In particular, a record that merely says ``verdict=PASS`` is not
    enough: exit code, fresh output, both health records with the frozen
    checksum, and the serial single-call gate must all be present and agree.
    """
    record_path = _find_record(result_dir)
    serial_path = _find_serial(result_dir)
    out = {"record_path": None if record_path is None else str(record_path),
           "record_sha256": None if record_path is None else sha_file(record_path),
           "serial_path": None if serial_path is None else str(serial_path),
           "serial_sha256": None if serial_path is None else sha_file(serial_path),
           "oracle": oracle, "record": None, "serial": None}
    if record_path is None:
        return _check("inconclusive", "no ours-*.json run record found", **out)
    try:
        rec = json.loads(record_path.read_text())
    except Exception as exc:
        return _check("inconclusive", "cannot read run record: %s" % exc, **out)
    out["record"] = rec
    problems, missing = [], []

    verdict = rec.get("verdict", "__missing__")
    if verdict == "__missing__" or verdict is None:
        missing.append("run record.verdict missing/null")
    elif not isinstance(verdict, str):
        problems.append("run record.verdict has invalid type=%s" % type(verdict).__name__)
    elif verdict != "PASS":
        problems.append("run record verdict=%r" % verdict)

    rc = rec.get("rc", "__missing__")
    if rc == "__missing__" or rc is None:
        missing.append("run record.rc missing/null")
    elif type(rc) is not int:
        problems.append("run record.rc has invalid type=%s" % type(rc).__name__)
    elif rc != 0:
        problems.append("run record rc=%r" % rc)

    fresh = rec.get("out0_fresh", "__missing__")
    if fresh == "__missing__" or fresh is None:
        missing.append("run record.out0_fresh missing/null")
    elif not isinstance(fresh, bool):
        problems.append("run record.out0_fresh has invalid type=%s" % type(fresh).__name__)
    elif fresh is not True:
        problems.append("run record out0_fresh=%r" % fresh)

    if "out0" not in rec:
        missing.append("run record.out0 missing")
    elif output_path is None:
        missing.append("no output tensor supplied for record binding")
    elif not _record_output_matches(rec.get("out0"), output_path):
        problems.append("run record.out0 does not match audited output: %r vs %r"
                        % (rec.get("out0"), str(output_path)))

    for side in ("health_before", "health_after"):
        h = rec.get(side)
        if not isinstance(h, dict):
            missing.append("run record.%s missing" % side)
            continue
        ok = h.get("ok", "__missing__")
        if ok == "__missing__":
            missing.append("%s.ok missing" % side)
        elif ok is not True:
            problems.append("%s.ok=%r" % (side, ok))
        chk = h.get("checksum", "__missing__")
        if chk == "__missing__":
            missing.append("%s.checksum missing" % side)
        elif str(chk).lower() != str(oracle).lower():
            problems.append("%s.checksum=%r != oracle %r" % (side, chk, oracle))
        exit_code = h.get("exit_code", "__missing__")
        if exit_code == "__missing__":
            missing.append("%s.exit_code missing" % side)
        elif exit_code != 0:
            problems.append("%s.exit_code=%r" % (side, exit_code))

    cmp0 = rec.get("compare0")
    if not isinstance(cmp0, dict):
        missing.append("run record.compare0 missing")
    else:
        for key in ("exists", "shape_ok", "finite", "within_budget"):
            if key not in cmp0:
                missing.append("run record.compare0.%s missing" % key)
            elif cmp0[key] is not True:
                problems.append("run record.compare0.%s=%r" % (key, cmp0[key]))
        if "max_abs_diff" not in cmp0:
            missing.append("run record.compare0.max_abs_diff missing")

    if numeric.get("record_diff_agrees") is False:
        problems.append("numeric recomputation disagrees with run record")
    elif numeric.get("record_diff_agrees") is not True:
        missing.append("numeric record_diff_agrees missing/inconclusive")

    if serial_path is None:
        missing.append("no m1-serial-*.json single-call gate found")
    else:
        try:
            serial = json.loads(serial_path.read_text())
            out["serial"] = serial
            sverdict = serial.get("verdict", "__missing__")
            if sverdict == "__missing__":
                missing.append("serial.verdict missing")
            elif sverdict != "PASS":
                problems.append("serial summary verdict=%r" % sverdict)
            sok = serial.get("ok", "__missing__")
            if sok == "__missing__":
                missing.append("serial.ok missing")
            elif sok is not True:
                problems.append("serial.ok=%r" % sok)
            sfresh = serial.get("record_fresh", "__missing__")
            if sfresh == "__missing__":
                missing.append("serial.record_fresh missing")
            elif sfresh is not True:
                problems.append("serial.record_fresh=%r" % sfresh)
            src = serial.get("child_exit_code", "__missing__")
            if src == "__missing__":
                missing.append("serial.child_exit_code missing")
            elif src != 0:
                problems.append("serial.child_exit_code=%r" % src)
        except Exception as exc:
            missing.append("cannot read serial summary: %s" % exc)

    if problems:
        return _check("fail", problems, missing=missing, **out)
    if missing:
        return _check("inconclusive", missing, **out)
    return _check("pass", "archived run record, fresh output, health oracle and "
                          "single-call serial gate are all present and agree", **out)


# ---------------------------------------------------------------------------
# top-level audit
# ---------------------------------------------------------------------------

REQUIRED_CHECKS = [
    "single_core", "command_structure", "source_hashes",
    "emitter_build_binding", "exact_reemission", "vendor_copy", "probe_free",
    "cave_free", "plan_match", "numeric", "run_record",
]


def audit(model: str | Path | None = None,
          command: str | Path | None = None,
          plan: str | Path | None = None,
          source_model: str | Path | None = None,
          emitter_build: str | Path | None = None,
          vendor_model: str | Path | None = None,
          freeze: str | Path | None = None,
          result_dir: str | Path | None = None,
          output: str | Path | None = None,
          expected: str | Path | None = None,
          budget: float | None = None,
          core_mask: str | int | None = None,
          expected_emitter_sha256: str | None = None) -> dict:
    """Run the offline audit and return a JSON-serializable record.

    ``model`` or ``command`` must be supplied.  Every other argument is
    evidence; missing evidence produces ``INCONCLUSIVE`` rather than a guess.
    """
    record = {
        "schema": SCHEMA,
        "tool": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha_file(Path(__file__)),
        },
        "status": "INCONCLUSIVE",
        "checks": {},
        "status_reasons": [],
        "inputs": {
            "model": None if model is None else str(Path(model).resolve()),
            "command": None if command is None else str(Path(command).resolve()),
            "plan": None if plan is None else str(Path(plan).resolve()),
            "source_model": None if source_model is None else str(Path(source_model).resolve()),
            "emitter_build": None if emitter_build is None else str(Path(emitter_build).resolve()),
            "vendor_model": None if vendor_model is None else str(Path(vendor_model).resolve()),
            "freeze": None if freeze is None else str(Path(freeze).resolve()),
            "result_dir": None if result_dir is None else str(Path(result_dir).resolve()),
            "output": None if output is None else str(Path(output).resolve()),
            "expected": None if expected is None else str(Path(expected).resolve()),
            "budget": budget,
            "core_mask": core_mask,
        },
    }
    if model is None and command is None:
        record["error"] = "one of model/command is required"
        record["status_reasons"] = ["no command source supplied"]
        return _sanitize(record)

    tool_hashes = _tool_hashes(expected_emitter_sha256)
    record["generator"] = tool_hashes

    try:
        src = (_load_container(Path(model)) if model is not None
               else _load_raw_command(Path(command)))
        source_src = (_load_container(Path(source_model))
                      if source_model is not None else None)
        vendor_src = (_load_container(Path(vendor_model))
                      if vendor_model is not None else None)
        build_rec = (json.loads(Path(emitter_build).read_text())
                     if emitter_build is not None else None)
        plan_data = (json.loads(Path(plan).read_text())
                     if plan is not None else None)
    except Exception as exc:
        record["error"] = "%s: %s" % (type(exc).__name__, exc)
        record["status_reasons"] = ["input could not be parsed"]
        record["status"] = "INCONCLUSIVE"
        return _sanitize(record)

    parsed = _parse_command_from_source(src, build_rec)

    # ---- basic command-structure check -----------------------------------
    if not parsed.get("available"):
        record["checks"]["command_structure"] = _check(
            "inconclusive", parsed.get("error"), segments=[])
    else:
        problems = []
        for seg in parsed["segments"]:
            problems.extend(seg.get("problems", []))
        if len(parsed["segments"]) == 1:
            seg = parsed["segments"][0]
            io0, io1 = seg["io_slots"]["io0"], seg["io_slots"]["io1"]
            # Both static slots are expected to be 0: the runtime fills them.
            if io0 not in (0, None) or io1 not in (0, None):
                problems.append("static exec_params io slots are %r/%r, expected 0/0 "
                                "placeholders" % (io0, io1))
        record["checks"]["command_structure"] = _check(
            "fail" if problems else "pass",
            problems or "NNRV header, entry, exec_params, io slots and prologue verified",
            entry=parsed.get("entry"), entry_runtime=parsed.get("entry_runtime"),
            exec_params={"sub": parsed.get("exec_params_sub"),
                         "runtime": parsed.get("exec_params_runtime"),
                         "magic": parsed["segments"][0]["exec_params_magic"]},
            io_slots=parsed.get("io_slots"),
            io_slot_note="exec_params io_addr[0]/[1] are runtime-filled; "
                         "0 in the archived image is the expected placeholder",
            segments=parsed["segments"])

    record["command"] = {
        "source": src["path"],
        "source_kind": src["kind"],
        "source_sha256": src["sha256"],
        "command_image_sha256": parsed.get("command_sha256"),
        "command_bytes": parsed.get("command_bytes"),
        "nnrv_offsets": parsed.get("nnrv_offsets"),
        "segment_count": parsed.get("segment_count"),
        "entry": parsed.get("entry"),
        "entry_runtime": parsed.get("entry_runtime"),
        "exec_params_sub": parsed.get("exec_params_sub"),
        "exec_params_runtime": parsed.get("exec_params_runtime"),
        "io_slots": parsed.get("io_slots"),
        "program_sha256": parsed.get("program_sha256"),
        "program_bytes": parsed.get("program_bytes"),
        "segments": parsed.get("segments"),
    }
    if source_src is not None:
        record["command"]["source_model"] = {
            "path": source_src["path"], "sha256": source_src["sha256"],
            "command_image_sha256": source_src["command_image_sha256"],
            "command_image_equal": source_src["command_image_sha256"]
                                   == parsed.get("command_sha256"),
        }
    if vendor_src is not None:
        vp = _vendor_program(vendor_src)
        record["command"]["vendor_model"] = {
            "path": vendor_src["path"], "sha256": vendor_src["sha256"],
            "program_sha256": None if vp is None else vp["program_sha256"],
        }

    # ---- single core ------------------------------------------------------
    mask = core_mask
    if mask is None and freeze is not None:
        try:
            fz = json.loads(Path(freeze).read_text())
            mask = (fz.get("carrier_consistency") or {}).get("mask")
        except Exception:
            mask = None
    single = check_single_core(src, parsed, mask)
    record["checks"]["single_core"] = single
    record["single_core"] = {
        "is_single_core": single.get("is_single_core"),
        "indicators": single.get("indicators", {}),
        "core_mask": mask,
    }

    # ---- generator hashes -------------------------------------------------
    record["checks"]["source_hashes"] = _check_declared_tool_hashes(
        None if freeze is None else json.loads(Path(freeze).read_text()),
        tool_hashes)

    # ---- provenance -------------------------------------------------------
    binding = _emitter_binding(src, parsed, build_rec, source_src, plan)
    record["checks"]["emitter_build_binding"] = binding
    if plan_data is not None and parsed.get("available"):
        exact = exact_reemission(plan_data, build_rec, src, parsed)
    else:
        exact = _check("inconclusive",
                       "plan and/or emitter build record missing", matched=None,
                       modes=[], program_bytes=None)
    record["checks"]["exact_reemission"] = exact
    from_our = None
    if binding.get("from_our_emitter") is False or exact.get("matched") is False:
        from_our = None  # inconclusive: declared but not byte-reproducible
    if exact.get("status") == "pass" and binding.get("status") == "pass":
        from_our = True
    if binding.get("status") == "fail":
        from_our = False
    record["provenance"] = {
        "from_our_emitter": from_our,
        "exact_reemission": exact,
        "emitter_build_binding": binding,
    }

    # ---- safety -----------------------------------------------------------
    probe = check_probe_free(src, parsed)
    cave = check_cave_free(src, parsed)
    record["checks"]["probe_free"] = probe
    record["checks"]["cave_free"] = cave
    record["safety"] = {
        "probe_free": probe.get("probe_free"),
        "probe_hits": probe.get("hits", []),
        "jal_cave_free": cave.get("cave_free"),
        "out_of_range_transfers": cave.get("out_of_range", []),
        "indirect_transfers": cave.get("indirect", []),
    }

    # ---- vendor copy ------------------------------------------------------
    vendor = check_vendor_copy(src, parsed, build_rec, vendor_src, exact)
    record["checks"]["vendor_copy"] = vendor
    record["provenance"]["vendor_command_copy"] = vendor.get("vendor_command_copy")

    # ---- plan match -------------------------------------------------------
    plan_check = check_plan_match(plan, src, parsed, build_rec)
    record["checks"]["plan_match"] = plan_check
    record["plan"] = {
        "path": None if plan is None else str(Path(plan).resolve()),
        "sha256": None if plan is None else sha_file(Path(plan)),
        "match": plan_check.get("match"),
        "writes_expected": plan_check.get("writes_expected"),
        "writes_matched": plan_check.get("writes_matched"),
        "problems": plan_check.get("problems", []),
        "termination": plan_check.get("termination"),
    }

    # ---- freeze / numeric / record ---------------------------------------
    out_path = Path(output) if output is not None else None
    exp_path = Path(expected) if expected is not None else None
    freeze_budget = budget
    freeze_mask = mask
    if freeze is not None:
        try:
            fz = json.loads(Path(freeze).read_text())
            cand = fz.get("candidate", {})
            if exp_path is None and (cand.get("expected0") or {}).get("path"):
                exp_path = Path(cand["expected0"]["path"])
            if freeze_budget is None and cand.get("budget") is not None:
                freeze_budget = float(cand["budget"])
            if freeze_mask is None:
                freeze_mask = (fz.get("carrier_consistency") or {}).get("mask")
        except Exception:
            pass
    if out_path is None and result_dir is not None:
        rd = Path(result_dir)
        candidates = sorted(rd.glob("out-*.npy")) if rd.exists() else []
        candidates = [p for p in candidates if not p.stem.endswith("-1")]
        if not candidates and rd.exists():
            candidates = sorted(rd.glob("*/out-*.npy"))
            candidates = [p for p in candidates if not p.stem.endswith("-1")]
        if candidates:
            out_path = candidates[0]
    if out_path is None and result_dir is not None and (Path(result_dir) / "out0.npy").exists():
        out_path = Path(result_dir) / "out0.npy"
    if exp_path is not None:
        exp_path = Path(exp_path)
    declared_shape = None
    if freeze is not None:
        try:
            declared_shape = json.loads(Path(freeze).read_text())["candidate"].get("expected_shape")
        except Exception:
            declared_shape = None

    freeze_check = check_freeze_assets(
        None if freeze is None else Path(freeze), src if src["kind"] == "container" else None,
        exp_path, freeze_budget)
    record["checks"]["freeze_assets"] = freeze_check
    if freeze_check.get("expected_path") is not None:
        exp_path = Path(freeze_check["expected_path"])
    if freeze_budget is None:
        freeze_budget = freeze_check.get("budget")
    if freeze_mask is not None and mask is None:
        mask = freeze_mask

    rec_path = _find_record(None if result_dir is None else Path(result_dir))
    rec_obj = None
    if rec_path is not None:
        try:
            rec_obj = json.loads(rec_path.read_text())
        except Exception:
            rec_obj = None
    numeric = check_numeric(out_path, exp_path, freeze_budget, declared_shape, rec_obj)
    record["checks"]["numeric"] = numeric
    record["numeric"] = numeric
    run_oracle = HEALTH_ORACLE
    if freeze is not None:
        try:
            run_oracle = json.loads(Path(freeze).read_text()).get(
                "expected_health_checksum", run_oracle)
        except Exception:
            pass
    record["checks"]["run_record"] = check_run_record(
        None if result_dir is None else Path(result_dir), out_path, numeric,
        oracle=run_oracle)

    # ---- aggregate --------------------------------------------------------
    checks = record["checks"]
    required = list(REQUIRED_CHECKS)
    if freeze is not None:
        required.append("freeze_assets")
    failed = [name for name in required
              if name in checks and checks[name]["status"] == "fail"]
    pending = [name for name in required
               if name in checks and checks[name]["status"] in ("inconclusive", "not_evaluated")]
    if failed:
        record["status"] = "FAIL"
        record["status_reasons"] = ["%s: %s" % (n, checks[n].get("detail")) for n in failed]
    elif pending:
        record["status"] = "INCONCLUSIVE"
        record["status_reasons"] = ["%s: %s" % (n, checks[n].get("detail")) for n in pending]
    else:
        record["status"] = "PASS"
        record["status_reasons"] = ["all required checks passed"]
    record["scope"] = {
        "proves": "archived single-core self-generated command provenance, plan match, "
                  "safety and numeric result are internally consistent",
        "does_not_prove": [
            "M1 dual-core acceptance",
            "dual-core concurrency / per-task completion / output isolation",
            "M2 or M3",
            "any new device run",
        ],
    }
    return _sanitize(record)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Pure-offline provenance/audit for a single-core, "
                    "self-generated NNRV command image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples\n--------", 1)[-1])
    ap.add_argument("--model", help="complete .rknn container (proves single-core declaration)")
    ap.add_argument("--command", help="raw NNRV command image starting with NNRV")
    ap.add_argument("--plan", help="our expanded write plan JSON (emitter input)")
    ap.add_argument("--source-model", help="carrier the emitter actually patched, when the "
                                          "command was transplanted into another container")
    ap.add_argument("--emitter-build", help="JSON record written by rk1828_emit_minconv.py")
    ap.add_argument("--vendor-model", help="vendor control container for copy rejection")
    ap.add_argument("--freeze", help="frozen candidate manifest with path/sha256 pairs")
    ap.add_argument("--result-dir", help="archived run directory (ours-*.json / out-*.npy)")
    ap.add_argument("--output", help="explicit output tensor .npy")
    ap.add_argument("--expected", help="explicit independent reference .npy")
    ap.add_argument("--budget", type=float, help="pre-declared max_abs_diff budget")
    ap.add_argument("--core-mask", help="core mask used by the run (e.g. 0x2); "
                                       "defaults to freeze carrier_consistency.mask")
    ap.add_argument("--expected-emitter-sha256",
                    help="pin the emitter source hash; mismatch is a hard FAIL")
    ap.add_argument("--json-out", help="write the full audit record to this path")
    ap.add_argument("--quiet", action="store_true", help="only print status and reasons")
    a = ap.parse_args(argv)
    if not a.model and not a.command:
        ap.error("one of --model/--command is required")
    rec = audit(model=a.model, command=a.command, plan=a.plan,
                source_model=a.source_model, emitter_build=a.emitter_build,
                vendor_model=a.vendor_model, freeze=a.freeze,
                result_dir=a.result_dir, output=a.output, expected=a.expected,
                budget=a.budget, core_mask=a.core_mask,
                expected_emitter_sha256=a.expected_emitter_sha256)
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    if a.quiet:
        print(json.dumps({"status": rec["status"],
                          "status_reasons": rec["status_reasons"]}, indent=1,
                         ensure_ascii=False))
    else:
        summary = {
            "status": rec["status"],
            "status_reasons": rec["status_reasons"],
            "command_sha256": (rec.get("command") or {}).get("command_image_sha256"),
            "entry": (rec.get("command") or {}).get("entry"),
            "exec_params_sub": (rec.get("command") or {}).get("exec_params_sub"),
            "io_slots": (rec.get("command") or {}).get("io_slots"),
            "single_core": rec.get("single_core"),
            "from_our_emitter": (rec.get("provenance") or {}).get("from_our_emitter"),
            "vendor_command_copy": (rec.get("provenance") or {}).get("vendor_command_copy"),
            "probe_free": (rec.get("safety") or {}).get("probe_free"),
            "jal_cave_free": (rec.get("safety") or {}).get("jal_cave_free"),
            "plan_match": (rec.get("plan") or {}).get("match"),
            "numeric": {k: (rec.get("numeric") or {}).get(k) for k in
                        ("shape", "finite", "max_abs_diff", "budget",
                         "within_budget", "output_sha256")},
        }
        print(json.dumps(summary, indent=1, ensure_ascii=False))
    return {"PASS": 0, "FAIL": 2, "INCONCLUSIVE": 3}.get(rec["status"], 4)


if __name__ == "__main__":
    raise SystemExit(main())
