#!/usr/bin/env python3
"""P2-E RoPE NBUF same-domain hardware verification entry (three incremental levels)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG
import rk1828_weight_pack as WP

PROG_ROOT = Path(__file__).resolve().parents[1]
ROTARY_PROFILES = PROG_ROOT / "specs/layer0-rotary-profiles.json"
ROPE_SHAPE = (280, 64)
ROPE_ACT_BYTES = 280 * 64 * 2
ROPE_WEIGHT_BYTES = 64 * 64 * 2
ROPE_TOLERANCE = 0.03

NBUF_INPUT_OFF = 0x00000
NBUF_COS_OFF = 0x08C00
NBUF_SIN_OFF = 0x11800
NBUF_ROPE_END = 0x1A400

COPY_OFF = 0x00100
COPY_END = COPY_OFF + ROPE_ACT_BYTES
GUARD_OFF_BEFORE = 0x00000
GUARD_OFF_AFTER = COPY_END
GUARD_BYTES = 256

AXI_N1_DRAM_TO_NBUF = 0x2EAA4
ADDRSEL_N1 = 0x07000000
AXI_N3_NBUF_TO_DRAM = 0x2ABA4
ADDRSEL_N3 = 0x00007000
AXI_DEFAULT = 0x2AAA4
ADDR7_NBUF = 0x08040000
ADDR7_DEFAULT = 0x00000000

DPU_WORDS_BASE = 0xFFF04010
DPU_TAIL_BASE = 0xFFF04090
DPU_DST = 0xFFF04030
DPU_RDMA_BASE = 0xFFF05020
DPU_RDMA_SRC = 0xFFF05054
PC_KICK = 0xFFF00808
DDMA_AXI_SEL = 0xFFF02404
DDMA_ADDR_SEL = 0xFFF02408
DDMA_ADDR7 = 0xFFF024AC


def _poll():
    return {"kind": "poll", "addr": 0x7D0}


def _w(addr, value):
    return {"kind": "w", "addr": int(addr), "value": int(value) & 0xFFFFFFFF}


def _load_templates():
    return json.loads(ROTARY_PROFILES.read_text(encoding="utf-8"))["templates"]


def _set_path(axi, addr_sel, addr7):
    return [
        _w(DDMA_AXI_SEL, axi),
        _w(DDMA_ADDR_SEL, addr_sel),
        _w(DDMA_ADDR7, addr7),
    ]


def _copy_words(nbytes):
    if nbytes <= 0 or nbytes % 2 != 0 or nbytes > 65536:
        raise ValueError(f"bad copy byte length {nbytes}")
    em1 = nbytes // 2 - 1
    dpu = [
        0x40802211, 0xF8000000, 0, 0,
        0, ((em1 << 16) | em1) & 0xFFFFFFFF, 0, 0,
        0, 0, 1, 0,
        1, 0, 0, 0,
        0x0090001F, 0x1F, 0, 0,
        0x301F, 1, 1, 0,
        0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF,
        0x000F0500, 0, 0, 0,
    ]
    rdma = [
        0x00220005, 0x800, 1, 0x800,
        0, 0, em1, 0,
    ] + [0] * 20
    return dpu, rdma


def _copy_kick(src_local, dst_local, nbytes):
    dpu, rdma = _copy_words(int(nbytes))
    return [
        {"kind": "v", "addr": DPU_WORDS_BASE, "words": dpu},
        {"kind": "v", "addr": DPU_TAIL_BASE, "words": [0, 0, 0, 0]},
        {"kind": "v", "addr": DPU_RDMA_BASE, "words": rdma},
        _w(DPU_DST, int(dst_local)),
        _w(DPU_RDMA_SRC, int(src_local)),
        _w(PC_KICK, 24),
        _poll(),
    ]


def _bind_template(tmpl, mapping):
    evs = []
    for e in tmpl["events"]:
        ce = dict(e)
        if ce.get("kind") == "w" and "port" in ce:
            port = ce.pop("port")
            off = int(ce.pop("offset", 0))
            addr = int(mapping[port]) + off
            ce["value"] = RD.normalize_npu_local_addr(addr)
        evs.append(ce)
    return evs


def _template_kick(tmpl, mapping):
    return _bind_template(tmpl, mapping) + [
        _w(PC_KICK, int(tmpl["kick"])),
        _poll(),
    ]


def make_rope_data(seed=20261217):
    rng = np.random.RandomState(int(seed))
    xh = (rng.randn(*ROPE_SHAPE).astype(np.float32) * 0.5).astype(np.float16)
    cos = (rng.randn(*ROPE_SHAPE).astype(np.float32) * 0.5).astype(np.float16)
    sin = (rng.randn(*ROPE_SHAPE).astype(np.float32) * 0.5).astype(np.float16)
    rot = (rng.randn(64, 64).astype(np.float32) * 0.25).astype(np.float16)
    return xh, cos, sin, rot


def make_copy_data(seed=20261218):
    rng = np.random.RandomState(int(seed))
    arr = (rng.randn(ROPE_ACT_BYTES // 2).astype(np.float32) * 0.5).astype(np.float16)
    if not np.isfinite(arr).all():
        raise RuntimeError("copy test data is not finite")
    return arr.astype("<f2").tobytes()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _write_readme(out, result):
    note = (
        "Live hardware run; health oracle before/after is in this directory. "
        "NBUF-path results keep same_offset_alias_isolation=unverified."
    )
    text = (
        "<!-- claims-header -->\n\n"
        f"# P2-E RoPE NBUF Level (`{result.get('level')}`)\n\n"
        f"- `ok`: `{result.get('ok')}`\n"
        f"- `hardware_verified`: `{result.get('hardware_verified')}`\n"
        f"- `same_offset_alias_isolation`: `{result.get('same_offset_alias_isolation')}`\n"
        f"- `layout`: `{json.dumps(result.get('layout'), sort_keys=True)}`\n"
        f"- `metrics`: `{json.dumps(result.get('metrics'), sort_keys=True)}`\n\n"
        f"- {note}\n\n"
        f"Authoritative claims ledger: [`CLAIMS.md`]({os.path.relpath(PROG_ROOT / 'CLAIMS.md', out)}).\n"
    )
    (out / "README.md").write_text(text, encoding="utf-8")


def _free_buffers(dev, bufs):
    errors = []
    for name, b in reversed(list(bufs.items())):
        try:
            dev.free(b)
        except Exception as exc:
            errors.append({"buffer": name, "error": f"{type(exc).__name__}: {exc}"})
    return errors


def _build_and_submit(dev, out_dir, events, request, level):
    l1 = RD.compile_events_to_l1(events, prepend_init_prefix=True)
    req = dict(request)
    req.update({
        "level": level,
        "protocol": "ropenbuf-v1",
        "l1_header": {
            "op_count": int(RD.parse_l1_descriptor_header(l1)["op_count"]),
            "polls": int(RD.parse_l1_descriptor_header(l1)["polls_done"]),
        },
        "l1_image_sha256": _sha(l1),
    })
    out = Path(out_dir)
    _write_json(out / "request.json", req)
    _write_json(out / "result.json", {
        "level": level, "ok": False, "stage": "submitting",
        "request_id": req.get("request_id"), "hardware_verified": False,
    })
    img = dev.alloc_dram(len(l1), bank_id=0, align=256, track=False)
    dev.dma_write(img, l1)
    dev.backend.dcache_maint(img.ep_paddr, len(l1), 2)
    jr = dev.raw_submit_descriptors(0, img, timeout_ms=2000)
    RD.validate_job_result(jr, expected_cores=[0], expected_status=0)
    hdr = RD.parse_l1_descriptor_header(dev.inline_read(img, 0x60))
    dev.free(img)
    return req, req["l1_image_sha256"], l1, None, jr, hdr


def run_copy35k(dev, out_dir, seed=20261218):
    data = make_copy_data(seed)
    guard = bytes([0x5A]) * GUARD_BYTES
    bufs = {}
    bufs["src"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, track=False)
    bufs["out"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, zero=True, track=False)
    bufs["guard_src"] = dev.alloc_dram(GUARD_BYTES, bank_id=0, align=256, track=False)
    bufs["guard_before_out"] = dev.alloc_dram(GUARD_BYTES, bank_id=0, align=256, zero=True, track=False)
    bufs["guard_after_out"] = dev.alloc_dram(GUARD_BYTES, bank_id=0, align=256, zero=True, track=False)
    dev.dma_write(bufs["src"], data)
    dev.dma_write(bufs["guard_src"], guard)
    events = (
        [_poll()]
        + _set_path(AXI_N1_DRAM_TO_NBUF, ADDRSEL_N1, ADDR7_NBUF)
        + _copy_kick(bufs["guard_src"].local_addr, GUARD_OFF_BEFORE, GUARD_BYTES)
        + _copy_kick(bufs["src"].local_addr, COPY_OFF, ROPE_ACT_BYTES)
        + _copy_kick(bufs["guard_src"].local_addr, GUARD_OFF_AFTER, GUARD_BYTES)
        + _set_path(AXI_N3_NBUF_TO_DRAM, ADDRSEL_N3, ADDR7_NBUF)
        + _copy_kick(COPY_OFF, bufs["out"].local_addr, ROPE_ACT_BYTES)
        + _copy_kick(GUARD_OFF_BEFORE, bufs["guard_before_out"].local_addr, GUARD_BYTES)
        + _copy_kick(GUARD_OFF_AFTER, bufs["guard_after_out"].local_addr, GUARD_BYTES)
        + _set_path(AXI_DEFAULT, 0, ADDR7_DEFAULT)
    )
    request = {
        "level": "copy35k",
        "request_id": hashlib.sha256(("copy35k:%d:%s" % (seed, _sha(data))).encode()).hexdigest()[:32],
        "seed": seed,
        "layout": {
            "nbytes": ROPE_ACT_BYTES,
            "nbuf_offset": COPY_OFF,
            "nbuf_end": COPY_END,
            "guard_offsets": [GUARD_OFF_BEFORE, GUARD_OFF_AFTER],
            "guard_bytes": GUARD_BYTES,
            "crosses_bank_0_1": bool(COPY_OFF < 0x8000 < COPY_END),
        },
        "buffers": {k: {"local_addr": v.local_addr, "ep_paddr": v.ep_paddr, "size": v.size}
                    for k, v in bufs.items()},
        "source_sha256": _sha(data),
        "guard_sha256": _sha(guard),
        "same_offset_alias_isolation": "unverified",
    }
    req, prog_sha, l1, img, jr, hdr = _build_and_submit(dev, out_dir, events, request, "copy35k")
    out = dev.dma_read(bufs["out"], ROPE_ACT_BYTES)
    gb = dev.dma_read(bufs["guard_before_out"], GUARD_BYTES)
    ga = dev.dma_read(bufs["guard_after_out"], GUARD_BYTES)
    metrics = {
        "bytes": ROPE_ACT_BYTES,
        "data_exact": out == data,
        "output_sha256": _sha(out),
        "guard_before_ok": gb == guard,
        "guard_after_ok": ga == guard,
        "crosses_bank_0_1": bool(COPY_OFF < 0x8000 < COPY_END),
        "source_sha256": _sha(data),
    }
    ok = bool(metrics["data_exact"] and metrics["guard_before_ok"] and metrics["guard_after_ok"])
    release_errors = _free_buffers(dev, bufs) if ok else []
    result = {
        "level": "copy35k", "ok": ok, "hardware_verified": bool(ok),
        "execution_mode": "live", "request_id": req["request_id"],
        "same_offset_alias_isolation": "unverified",
        "layout": req["layout"], "metrics": metrics,
        "l1_image_sha256": prog_sha, "l1_header": hdr,
        "job": jr.to_diagnostic_dict(), "resource_state": "released" if ok else "quarantined",
        "resource_errors": release_errors,
    }
    _write_json(Path(out_dir) / "result.json", result)
    _write_readme(Path(out_dir), result)
    return result


def _run_rope_stage(dev, out_dir, level):
    templates = _load_templates()
    xh, cos, sin, rot = make_rope_data()
    inp_b = WP.pack_act(xh, 16).astype("<f2").tobytes()
    cos_b = WP.pack_act(cos, 16).astype("<f2").tobytes()
    sin_b = WP.pack_act(sin, 16).astype("<f2").tobytes()
    rot_b = WP.pack_matrix(rot).astype("<f2").tobytes()
    if not (len(inp_b) == len(cos_b) == len(sin_b) == ROPE_ACT_BYTES):
        raise RuntimeError("packed activation size mismatch")
    if len(rot_b) != ROPE_WEIGHT_BYTES:
        raise RuntimeError("packed rotation weight size mismatch")
    bufs = {}
    bufs["src_input"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, track=False)
    bufs["src_cos"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, track=False)
    bufs["src_sin"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, track=False)
    bufs["p_cos"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, zero=True, track=False)
    bufs["p_sin"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, zero=True, track=False)
    dev.dma_write(bufs["src_input"], inp_b)
    dev.dma_write(bufs["src_cos"], cos_b)
    dev.dma_write(bufs["src_sin"], sin_b)
    if level == "full":
        bufs["r_wt"] = dev.alloc_dram(ROPE_WEIGHT_BYTES, bank_id=0, align=256, track=False)
        bufs["out"] = dev.alloc_dram(ROPE_ACT_BYTES, bank_id=0, align=256, zero=True, track=False)
        dev.dma_write(bufs["r_wt"], rot_b)
    events = (
        [_poll()]
        + _set_path(AXI_N1_DRAM_TO_NBUF, ADDRSEL_N1, ADDR7_NBUF)
        + _copy_kick(bufs["src_input"].local_addr, NBUF_INPUT_OFF, ROPE_ACT_BYTES)
        + _copy_kick(bufs["src_cos"].local_addr, NBUF_COS_OFF, ROPE_ACT_BYTES)
        + _copy_kick(bufs["src_sin"].local_addr, NBUF_SIN_OFF, ROPE_ACT_BYTES)
        + _set_path(AXI_N3_NBUF_TO_DRAM, ADDRSEL_N3, ADDR7_NBUF)
        + _template_kick(
            templates["multiply"],
            {"input": NBUF_INPUT_OFF, "table": NBUF_COS_OFF, "output": bufs["p_cos"].local_addr},
        )
        + _template_kick(
            templates["multiply"],
            {"input": NBUF_INPUT_OFF, "table": NBUF_SIN_OFF, "output": bufs["p_sin"].local_addr},
        )
    )
    if level == "full":
        events += (
            _set_path(AXI_DEFAULT, 0, ADDR7_DEFAULT)
            + _template_kick(
                templates["rotation_add"],
                {
                    "input": bufs["p_sin"].local_addr,
                    "residual": bufs["p_cos"].local_addr,
                    "weight": bufs["r_wt"].local_addr,
                    "output": bufs["out"].local_addr,
                },
            )
        )
    else:
        events += _set_path(AXI_DEFAULT, 0, ADDR7_DEFAULT)
    request = {
        "level": level,
        "request_id": hashlib.sha256(
            f"{level}:{_sha(inp_b)}:{_sha(cos_b)}:{_sha(sin_b)}".encode()
        ).hexdigest()[:32],
        "seed": 20261217,
        "shape": list(ROPE_SHAPE),
        "layout": {
            "input_nbuf_offset": NBUF_INPUT_OFF,
            "cos_nbuf_offset": NBUF_COS_OFF,
            "sin_nbuf_offset": NBUF_SIN_OFF,
            "nbuf_end": NBUF_ROPE_END,
            "nbuf_data_bytes": NBUF_ROPE_END,
            "tolerance": ROPE_TOLERANCE,
        },
        "buffers": {k: {"local_addr": v.local_addr, "ep_paddr": v.ep_paddr, "size": v.size}
                    for k, v in bufs.items()},
        "input_sha256": _sha(inp_b),
        "cos_sha256": _sha(cos_b),
        "sin_sha256": _sha(sin_b),
        "rot_sha256": _sha(rot_b),
        "same_offset_alias_isolation": "unverified",
    }
    req, prog_sha, l1, img, jr, hdr = _build_and_submit(dev, out_dir, events, request, level)
    raw_p_cos = dev.dma_read(bufs["p_cos"], ROPE_ACT_BYTES)
    raw_p_sin = dev.dma_read(bufs["p_sin"], ROPE_ACT_BYTES)
    p_cos = RVG.unpack_act16(raw_p_cos, 280, 64).astype(np.float32)
    p_sin = RVG.unpack_act16(raw_p_sin, 280, 64).astype(np.float32)
    xf = xh.astype(np.float32)
    cos_ref = xf * cos.astype(np.float32)
    sin_ref = xf * sin.astype(np.float32)
    p_cos_err = float(np.max(np.abs(p_cos - cos_ref)))
    p_sin_err = float(np.max(np.abs(p_sin - sin_ref)))
    metrics = {
        "p_cos_max_abs_vs_fp32": p_cos_err,
        "p_sin_max_abs_vs_fp32": p_sin_err,
        "p_cos_finite": bool(np.isfinite(p_cos).all()),
        "p_sin_finite": bool(np.isfinite(p_sin).all()),
        "tolerance": ROPE_TOLERANCE,
        "p_cos_sha256": _sha(raw_p_cos),
        "p_sin_sha256": _sha(raw_p_sin),
    }
    ok = bool(
        metrics["p_cos_finite"] and metrics["p_sin_finite"]
        and p_cos_err < ROPE_TOLERANCE and p_sin_err < ROPE_TOLERANCE
    )
    if level == "full":
        raw_out = dev.dma_read(bufs["out"], ROPE_ACT_BYTES)
        got_out = RVG.unpack_act16(raw_out, 280, 64).astype(np.float32)
        full_ref = (xf * sin.astype(np.float32)) @ rot.astype(np.float32) + cos_ref
        out_err = float(np.max(np.abs(got_out - full_ref)))
        metrics.update({
            "output_max_abs_vs_fp32": out_err,
            "output_finite": bool(np.isfinite(got_out).all()),
            "output_sha256": _sha(raw_out),
            "reference_formula": "(input*sin)@r_wt + input*cos",
        })
        ok = bool(ok and metrics["output_finite"] and out_err < ROPE_TOLERANCE)
    release_errors = _free_buffers(dev, bufs) if ok else []
    result = {
        "level": level, "ok": ok, "hardware_verified": bool(ok),
        "execution_mode": "live", "request_id": req["request_id"],
        "same_offset_alias_isolation": "unverified",
        "layout": req["layout"], "metrics": metrics,
        "l1_image_sha256": prog_sha, "l1_header": hdr,
        "job": jr.to_diagnostic_dict(), "resource_state": "released" if ok else "quarantined",
        "resource_errors": release_errors,
    }
    _write_json(Path(out_dir) / "result.json", result)
    _write_readme(Path(out_dir), result)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="P2-E RoPE NBUF same-domain live verification")
    ap.add_argument("--level", required=True, choices=["copy35k", "multiply", "full"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=RD.DEFAULT_DEV)
    args = ap.parse_args(argv)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "level": args.level, "mode": "live", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": args.device, "ok": False, "health_before": None, "health_after": None,
        "raw_ping": None, "exception": None,
    }
    raw = None
    try:
        meta["health_before"] = RVG.run_mobilenet_coexistence_oracle(dev_path=args.device, live=True)
        _write_json(out / "health_before.json", meta["health_before"])
        raw = RD.RawNpuDevice(dev_path=args.device, diagnostic_dir=out,
                              phase_prefix=f"rope_{args.level}")
        raw.open()
        meta["raw_ping"] = raw.ping()
        if args.level == "copy35k":
            result = run_copy35k(raw, out)
        else:
            result = _run_rope_stage(raw, out, args.level)
        meta["ok"] = bool(result.get("ok"))
        meta["hardware_verified"] = bool(result.get("hardware_verified"))
        rc = 0 if result.get("ok") else 2
    except BaseException as exc:
        meta["exception"] = {"type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()}
        rc = 3
    finally:
        if raw is not None:
            try:
                raw.close()
            except BaseException as exc:
                meta["close_exception"] = {"type": type(exc).__name__, "message": str(exc)}
        try:
            meta["health_after"] = RVG.run_mobilenet_coexistence_oracle(dev_path=args.device, live=True)
            _write_json(out / "health_after.json", meta["health_after"])
            meta["health_ok"] = bool(meta["health_after"].get("exact_match"))
            if not meta["health_ok"] and rc == 0:
                rc = 4
        except BaseException as exc:
            meta["health_ok"] = False
            meta["health_after_exception"] = {"type": type(exc).__name__, "message": str(exc)}
            if rc == 0:
                rc = 5
        _write_json(out / "live_entry_meta.json", meta)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
