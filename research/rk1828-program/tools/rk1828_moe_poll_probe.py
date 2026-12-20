#!/usr/bin/env python3
"""Offline builders for the Stage-B RW polling diagnostics D1/D2/D3.

All three arms start from the archived, frozen activation_T8 event stream
(`results/2026-12-19-moe-ep-B/stages/activation_T8/plan_events.json`) and keep
input/weights/geometry/limits unchanged except for the single diagnostic variable:

  D1  instrumented activation: record a0, a4 and per-poll first/last CSR, a1
      iteration count and completed-op count into an independent DRAM buffer.
      The caller provides the diagnostic buffer local address at build time.
  D2  immediate poll limit: replace `lw a4, 84(a0)` with `li a4, 25000000`.
  D3  Layer-0 poll ordering: drop intermediate poll events that immediately
      follow a kick (the final program poll is kept), so the next poll happens
      after the following config writes, matching the verified Layer-0 trace.

No device access happens here; live execution is a separate, device-locked step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import rk1828_raw_device as RD  # noqa: E402
import rk1828_moe_expert as ME  # noqa: E402
import rk1828_moe_reference as MR  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

A_ROOT_DEFAULT = HERE.parent / "results/2026-12-19-moe-ep-A"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
DEVICE_LOCK = "/tmp/rk1828-device.lock"
DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"

DEFAULT_EVENTS = (
    HERE.parent
    / "results/2026-12-19-moe-ep-B/stages/activation_T8/plan_events.json"
)
KICK_ADDR = 0xFFF00808
DIAG_SIZE = 0x100


def load_events(path: Path = DEFAULT_EVENTS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["events"]


def layer0_poll_order(events: list[dict]) -> list[dict]:
    """Drop poll events immediately following a kick unless it is the final poll."""
    out: list[dict] = []
    for i, ev in enumerate(events):
        if (
            ev.get("kind") == "poll"
            and i > 0
            and events[i - 1].get("kind") == "w"
            and int(events[i - 1].get("addr", 0)) == KICK_ADDR
            and i != len(events) - 1
        ):
            continue
        out.append(ev)
    return out


def compile_variant(arm: str, events: list[dict], *, diag_addr: int | None = None) -> bytes:
    if arm == "ORIG":
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
        )
    if arm == "D1":
        if diag_addr is None:
            raise ValueError("D1 needs diag_addr")
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
            probe_record_addr=int(diag_addr),
        )
    if arm == "D1ALIGN":
        if diag_addr is None:
            raise ValueError("D1ALIGN needs diag_addr")
        # Same diagnostics as D1, but shift poll 3 so its loop starts at a 64-B
        # boundary and its bltu sits in the last word of a 256-B fetch line
        # (0x45fc), matching the original activation layout's 0x44fc branch.
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
            probe_record_addr=int(diag_addr),
            poll_nops={3: 14},
        )
    if arm == "D2":
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
            poll_limit_immediate=25_000_000,
        )
    if arm == "D3":
        return RD.compile_events_to_l1(
            layer0_poll_order(events),
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
        )
    if arm == "C1":
        # Control: original lw a4 + one harmless NOP shifts all later code by 4 B.
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
            prologue_nops=1,
        )
    if arm == "C2":
        # Control: shift only poll pid=3 by one NOP (moves its bltu off line-end 0x44fc).
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
            poll_nops={3: 1},
        )
    if arm == "C4":
        # Control: keep the poll-3 loop label at 0x44c0 (64-B aligned) but add one
        # NOP inside the loop so the bltu moves off the 256-B line's last word.
        return RD.compile_events_to_l1(
            events,
            prepend_init_prefix=True,
            append_final_poll=False,
            poll_limit=25_000_000,
            poll_loop_nops={3: 1},
        )
    if arm in ("D5", "D5S1", "D5S2"):
        return compile_d5(events)
    if arm == "D6":
        return compile_d6(events)
    raise ValueError(f"unknown arm {arm!r}")


def assemble_word(asm_line: str) -> int:
    code = RD._assemble_raw_rv32_code("    " + asm_line + "\n")
    if len(code) != 4:
        raise RuntimeError(f"expected one instruction for {asm_line!r}, got {len(code)} bytes")
    return struct.unpack("<I", code)[0]


def compile_d5(events: list[dict]) -> bytes:
    """Exact ORIG instruction layout with a minimal diagnostic record.

    - Insert ``sw a4, 0x60(a0)`` immediately after the poll-limit load, and delete
      the redundant ``addi t0, t0, 0`` emitted right after ``lui t0, 0x30030`` in
      the init prefix so every later instruction keeps its original address.
    - Replace the timeout tail's ``sw a2, 0x58(a0)`` with ``sw a1, 0x64(a0)`` so
      a timeout records the poll-loop iteration count.  Normal-tail layout is
      untouched.
    """
    img = bytearray(compile_variant("ORIG", events))
    lw_word = assemble_word("lw a4, 84(a0)")
    lw_off = None
    for off in range(0x120, 0x180, 4):
        if struct.unpack_from("<I", img, off)[0] == lw_word:
            lw_off = off
            break
    if lw_off is None:
        raise RuntimeError("D5: poll-limit lw not found in prologue")
    store_a4 = assemble_word("sw a4, 96(a0)")
    # Insert after lw.
    img[lw_off + 4:lw_off + 4] = struct.pack("<I", store_a4)
    # Delete the first zero-offset addi (t0, t0, 0) after the inserted instruction.
    addi_zero = assemble_word("addi t0, t0, 0")
    del_off = None
    for off in range(lw_off + 8, len(img), 4):
        if struct.unpack_from("<I", img, off)[0] == addi_zero:
            del_off = off
            break
    if del_off is None:
        raise RuntimeError("D5: redundant zero addi not found")
    del img[del_off:del_off + 4]
    # Replace the timeout-tail core_id store with a1 (loop iterations) record.
    sw_a2_88 = assemble_word("sw a2, 88(a0)")
    hits = []
    off = 0x100
    while True:
        off = img.find(struct.pack("<I", sw_a2_88), off)
        if off < 0:
            break
        hits.append(off)
        off += 4
    if len(hits) != 2:
        raise RuntimeError(f"D5: expected 2 core-id stores, got {[hex(x) for x in hits]}")
    img[hits[1]:hits[1] + 4] = struct.pack("<I", assemble_word("sw a1, 100(a0)"))
    return bytes(img)


def compile_d6(events: list[dict]) -> bytes:
    """D5 plus timeout-time a4 record at descriptor +0x68.

    Replaces the dead timeout-tail ``lw a2, 12(a0)`` (core-id load is no longer
    stored after the D5 patch) with ``sw a4, 104(a0)``; layout is unchanged.
    """
    img = bytearray(compile_d5(events))
    lw_core = assemble_word("lw a2, 12(a0)")
    # Timeout-tail occurrence is the one after the timeout tail's sw a2,0x4c.
    hits = []
    off = 0x100
    while True:
        off = img.find(struct.pack("<I", lw_core), off)
        if off < 0:
            break
        hits.append(off)
        off += 4
    if len(hits) != 2:
        raise RuntimeError(f"D6: expected 2 core-id loads, got {[hex(x) for x in hits]}")
    img[hits[1]:hits[1] + 4] = struct.pack("<I", assemble_word("sw a4, 104(a0)"))
    return bytes(img)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _bltu_a1_a4_offsets(img: bytes) -> list[int]:
    out: list[int] = []
    for off in range(0x100, len(img) - 3, 4):
        w = struct.unpack_from("<I", img, off)[0]
        if (w & 0x7F) == 0x63 and ((w >> 12) & 7) == 6 and ((w >> 15) & 0x1F) == 11 and ((w >> 20) & 0x1F) == 14:
            out.append(off)
    return out


def describe_image(img: bytes, events: list[dict] | None = None) -> dict:
    hdr = RD.parse_l1_descriptor_header(img[:0x60])
    meta_magic, code_len, poll_count, action_count = struct.unpack_from("<4I", img, 0x60)
    bltu = _bltu_a1_a4_offsets(img)
    return {
        "bytes": len(img),
        "sha256": _sha(img),
        "header": hdr,
        "code_len": code_len,
        "poll_count_meta": poll_count,
        "action_count": action_count,
        "events": len(events) if events is not None else None,
        "contains_lw_a4_84a0": b"\x03\x27\x45\x05" in img,
        "poll_bltu_offsets": [f"0x{x:04x}" for x in bltu],
        "poll_bltu_mod256": [f"0x{x % 256:02x}" for x in bltu],
    }


def build_all(out_dir: Path, *, events_path: Path = DEFAULT_EVENTS, diag_addr: int = 0x300000) -> dict:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    events = load_events(events_path)
    summary = {
        "schema": "rk1828-moe-poll-probe-build-v1",
        "source_events": str(events_path),
        "source_events_sha256": _sha(events_path.read_bytes()),
        "poll_limit": 25_000_000,
        "diag_addr_placeholder": hex(diag_addr),
        "arms": {},
    }
    for arm in ("ORIG", "D1", "D1ALIGN", "D2", "D3", "C1", "C2", "C4", "D5", "D6"):
        ev = layer0_poll_order(events) if arm == "D3" else events
        img = compile_variant(arm, events, diag_addr=diag_addr if arm in ("D1", "D1ALIGN") else None)
        (out_dir / f"{arm}.bin").write_bytes(img)
        (out_dir / f"{arm}_events.json").write_text(
            json.dumps({"arm": arm, "events": ev}, indent=2) + "\n", encoding="utf-8"
        )
        info = describe_image(img, ev)
        if arm == "D2":
            assert not info["contains_lw_a4_84a0"], "D2 still loads poll_limit from header"
        if arm == "D3":
            assert info["poll_count_meta"] == 3, info["poll_count_meta"]
        if arm in ("C1", "C2", "C4", "D5", "D6"):
            assert info["contains_lw_a4_84a0"], f"{arm} must keep header lw"
            assert info["poll_count_meta"] == 4
        if arm in ("ORIG", "D1ALIGN", "D5", "D6"):
            assert info["poll_bltu_mod256"][-1] == "0xfc", (arm, info["poll_bltu_offsets"])
        if arm == "D1ALIGN":
            assert info["poll_bltu_offsets"][-1] == "0x45fc", info["poll_bltu_offsets"]
        if arm == "C4":
            assert info["poll_bltu_offsets"][-1] == "0x4500", info["poll_bltu_offsets"]
        summary["arms"][arm] = info
    arms_all = ("ORIG", "D1", "D1ALIGN", "D2", "D3", "C1", "C2", "C4", "D5", "D6")
    summary["all_arms_distinct"] = len({summary["arms"][a]["sha256"] for a in arms_all}) == len(arms_all)
    (out_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def verify_build(out_dir: Path) -> dict:
    out_dir = out_dir.resolve()
    summary = json.loads((out_dir / "build_summary.json").read_text(encoding="utf-8"))
    bad = []
    arms4 = tuple(a for a in ("ORIG", "D1", "D1ALIGN", "D2", "D3", "C1", "C2", "C4", "D5", "D6") if a in summary["arms"])
    for arm in arms4:
        p = out_dir / f"{arm}.bin"
        if not p.is_file() or _sha(p.read_bytes()) != summary["arms"][arm]["sha256"]:
            bad.append(arm)
    ok = not bad
    return {"ok": ok, "bad": bad, "arms": {a: summary["arms"][a]["sha256"] for a in arms4}}


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True)
    rep = dict(rep)
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def parse_diag(raw: bytes, poll_count: int) -> dict:
    words = list(struct.unpack_from(f"<{len(raw)//4}I", raw, 0))
    polls = []
    for pid in range(poll_count):
        off = 0x20 + pid * 16
        polls.append(
            {
                "pid": pid,
                "first_csr7d0": f"0x{words[off // 4]:08x}",
                "last_csr7d0": f"0x{words[off // 4 + 1]:08x}",
                "a1_iterations": words[off // 4 + 2],
                "completed_ops_before": words[off // 4 + 3],
            }
        )
    return {
        "a0_hex": f"0x{words[0]:08x}",
        "a4_hex": f"0x{words[1]:08x}",
        "a4": words[1],
        "polls": polls,
    }


def run_probe(args) -> int:
    arm = args.arm
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    purpose = args.purpose
    lock_text = Path(DEVICE_LOCK).read_text(errors="replace").strip() if Path(DEVICE_LOCK).exists() else ""
    if ("purpose=" + purpose) not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    if not Path(device).exists():
        print(json.dumps({"ok": False, "failure": "device_missing"}))
        return 5
    result: dict = {
        "schema": "rk1828-moe-poll-probe-run-v1",
        "arm": arm,
        "out_dir": str(out),
        "purpose": purpose,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device_access": True,
        "ok": False,
    }
    health_before = None
    health_after = None
    raw = None
    allocated: list[dict] = []
    try:
        health_before = _health(device, out, "before")
        result["health_before"] = health_before
        if not health_before.get("exact_match") or health_before.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"
            return 4

        a_root = Path(args.a_root).resolve()
        ref_dir = Path(args.ref_dir).resolve()
        weights_dir = Path(args.weights_dir).resolve()
        budget_path = Path(args.budget_json).resolve()
        budget = json.loads(budget_path.read_text(encoding="utf-8"))
        bz = budget["stages"]["Z"]
        result["budget_sha256"] = _sha(budget_path.read_bytes())

        input_name = SimpleNamespace(
            input_npy=args.input_npy, ref_dir=ref_dir, ref_prefix=args.ref_prefix
        )
        input_padded, valid_rows, input_prov = ME._prepare_input("activation", input_name)
        result["input"] = input_prov
        result["valid_rows"] = valid_rows
        g_ref = np.load(ref_dir / f"{args.ref_prefix}_G.npy").astype(np.float32)
        act_ref = MR.silu_fp32(g_ref)
        np.save(out / "reference_activation_from_G.npy", act_ref)
        weight_blobs, weight_meta = ME._load_weights_packed(weights_dir, ["Wg"])
        result["weights"] = weight_meta

        raw = RD.RawNpuDevice(dev_path=device, diagnostic_dir=out, phase_prefix=f"moe_poll_{arm}")
        raw.open()
        ping0 = raw.ping()
        result["raw_ping_before"] = ping0
        used0 = int(ping0["dram_banks"][0]["used_bytes"])
        if result.get("health_before") is None:
            raise RuntimeError("missing health_before")

        sizes = ME.required_buffer_sizes("activation")
        base: dict[str, int] = {}
        for name, size in sizes.items():
            alloc_size = ((int(size) + 255) // 256) * 256
            buf = raw.alloc_dram(alloc_size, bank_id=0, align=256, zero=(name == "S"), track=False)
            base[name] = buf.local_addr
            allocated.append({"name": name, "buf": buf, "requested": int(size), "aligned": alloc_size})
        for name in ("Wg",):
            raw.dma_write(allocated[[a["name"] for a in allocated].index(name)]["buf"].ep_paddr, weight_blobs[name])
        x_item = allocated[[a["name"] for a in allocated].index("x_row")]["buf"]
        raw.dma_write(x_item.ep_paddr, input_padded.astype("<f2").tobytes(order="C"))

        diag_buf = None
        events_loaded = load_events(Path(args.events).resolve())
        if arm in ("D1", "D1ALIGN"):
            # Keep the descriptor at the same deterministic base address as the
            # unmodified activation case (0x292900); allocate the diagnostic buffer after it.
            placeholder = compile_variant(arm, events_loaded, diag_addr=0x300000)
            desc_size = ((len(placeholder) + 255) // 256) * 256
            desc_buf = raw.alloc_dram(desc_size, bank_id=0, align=256, zero=True, track=False)
            diag_buf = raw.alloc_dram(DIAG_SIZE, bank_id=0, align=256, zero=True, track=False)
            base["diag"] = diag_buf.local_addr
            allocated.append(
                {"name": "diag", "buf": diag_buf, "requested": DIAG_SIZE, "aligned": DIAG_SIZE}
            )
            img = compile_variant(arm, events_loaded, diag_addr=diag_buf.local_addr)
            if len(img) != len(placeholder):
                raise RuntimeError(f"{arm} image length changed with diag address: {len(img)} vs {len(placeholder)}")
        else:
            if arm in ("D5S1", "D5S2"):
                shift_bytes = 0x100 if arm == "D5S1" else 0x200
                shift_buf = raw.alloc_dram(shift_bytes, bank_id=0, align=256, zero=True, track=False)
                base["shift_dummy"] = shift_buf.local_addr
                allocated.append(
                    {"name": "shift_dummy", "buf": shift_buf, "requested": shift_bytes, "aligned": shift_bytes}
                )
            img = compile_variant(arm, events_loaded)
            desc_size = ((len(img) + 255) // 256) * 256
            desc_buf = raw.alloc_dram(desc_size, bank_id=0, align=256, zero=True, track=False)
        base["descriptor"] = desc_buf.local_addr
        allocated.append(
            {"name": "descriptor", "buf": desc_buf, "requested": len(img), "aligned": desc_size}
        )
        raw.dma_write(desc_buf.ep_paddr, img)
        raw.backend.dcache_maint(desc_buf.ep_paddr, len(img), 2)
        result["descriptor"] = {
            "bytes": len(img),
            "sha256": _sha(img),
            "local_addr": hex(desc_buf.local_addr),
        }
        result["buffer_addresses"] = {k: hex(v) for k, v in base.items()}

        jr_sub = raw.raw_submit_descriptors_multi([(0, desc_buf)], sync=False, timeout_ms=args.timeout_ms)
        RD.validate_job_result(jr_sub, expected_cores=[0], allow_running=True)
        result["job_submit"] = jr_sub.to_diagnostic_dict()
        jr_done = raw.wait_job(jr_sub.job_id, timeout_ms=args.timeout_ms)
        RD.validate_job_result(jr_done, expected_cores=[0], expected_status=0)
        result["job_done"] = jr_done.to_diagnostic_dict()
        result["job_done"]["card_elapsed_us"] = jr_done.card_elapsed_us

        desc_head = raw.inline_read(desc_buf, 0x6C)
        hdr = RD.parse_l1_descriptor_header(desc_head[:0x60])
        result["descriptor_header"] = hdr
        result["descriptor_completion_ok"] = ME._descriptor_completion_ok(hdr)
        if arm in ("D5", "D6", "D5S1", "D5S2"):
            w60, w64, w68 = struct.unpack_from("<III", desc_head, 0x60)
            rec = {
                "word_0x60_hex": f"0x{w60:08x}",
                "word_0x64_hex": f"0x{w64:08x}",
                "a4_hex": f"0x{w60:08x}",
                "a1_iters_hex": f"0x{w64:08x}",
            }
            if arm == "D6":
                rec["word_0x68_hex"] = f"0x{w68:08x}"
                rec["a4_at_timeout_hex"] = f"0x{w68:08x}"
            result["d6_record" if arm == "D6" else "d5_record"] = rec
        err = raw.read_err_event()
        result["err_event_after_hex"] = err.hex()

        if diag_buf is not None:
            diag_raw = raw.dma_read(diag_buf.ep_paddr, DIAG_SIZE)
            (out / "diag.bin").write_bytes(diag_raw)
            result["diag"] = parse_diag(diag_raw, 4)

        s_item = allocated[[a["name"] for a in allocated].index("S")]["buf"]
        raw_s = raw.dma_read(s_item.ep_paddr, 8 * 512 * 2)
        (out / "raw_S.bin").write_bytes(raw_s)
        s_arr = ME.unpack_compact16(raw_s, 8, 512)
        np.save(out / "S_actual_fp16.npy", s_arr)
        metrics = {
            "activation": ME._compare_stage(
                s_arr, act_ref[:valid_rows], valid_rows, bz["atol"], bz["rtol"],
                "activation=SiLU(G)", "Z",
            )
        }
        result["metrics"] = metrics
        result["metrics_ok"] = bool(metrics["activation"]["ok"])

        raw.free(desc_buf.ep_paddr)
        if diag_buf is not None:
            raw.free(diag_buf.ep_paddr)
        for item in reversed(allocated):
            if item["name"] in ("descriptor", "diag"):
                continue
            raw.free(item["buf"].ep_paddr)
        ping_after = raw.ping()
        result["leak_bytes"] = int(ping_after["dram_banks"][0]["used_bytes"]) - used0
        result["leak_ok"] = result["leak_bytes"] == 0
        result["ok"] = bool(
            result["descriptor_completion_ok"]
            and result["metrics_ok"]
            and result["err_event_after_hex"] == "00" * 32
            and result["leak_ok"]
        )
        if not result["descriptor_completion_ok"]:
            result["failure_class"] = "structural_checks"
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc)}
        result["failure_class"] = result.get("failure_class") or "exception"
    finally:
        if raw is not None:
            try:
                raw.close()
            except BaseException as exc:
                result["close_exception"] = f"{type(exc).__name__}: {exc}"
        try:
            health_after = _health(device, out, "after")
            result["health_after"] = health_after
            if not health_after.get("exact_match") or health_after.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False
                result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = f"{type(exc).__name__}: {exc}"
            result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"arm": arm, "ok": result.get("ok"), "header": result.get("descriptor_header"), "diag": result.get("diag")}, indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build")
    bp.add_argument("--out-dir", type=Path, required=True)
    bp.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    bp.add_argument("--diag-addr", type=lambda s: int(s, 0), default=0x300000)
    vp = sub.add_parser("verify")
    vp.add_argument("--out-dir", type=Path, required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--arm", required=True, choices=["ORIG", "D1", "D1ALIGN", "D2", "D3", "C1", "C2", "C4", "D5", "D6", "D5S1", "D5S2"])
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--purpose", required=True)
    rp.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    rp.add_argument("--a-root", type=Path, default=A_ROOT_DEFAULT)
    rp.add_argument("--input-npy", type=Path, default=A_ROOT_DEFAULT / "inputs/sample_T8.npy")
    rp.add_argument("--weights-dir", type=Path, default=A_ROOT_DEFAULT / "weights")
    rp.add_argument("--ref-dir", type=Path, default=A_ROOT_DEFAULT / "reference/fp16_converted_weights")
    rp.add_argument("--ref-prefix", default="sample_T8")
    rp.add_argument("--budget-json", type=Path, default=A_ROOT_DEFAULT / "budget/frozen_budget.json")
    rp.add_argument("--device", default=DEVICE_DEFAULT)
    rp.add_argument("--timeout-ms", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        rep = build_all(args.out_dir, events_path=args.events, diag_addr=args.diag_addr)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep.get("all_arms_distinct") else 2
    if args.cmd == "verify":
        rep = verify_build(args.out_dir)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 2
    return run_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
