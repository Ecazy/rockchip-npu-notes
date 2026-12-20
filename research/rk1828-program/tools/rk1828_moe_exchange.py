#!/usr/bin/env python3
"""Stage E/F exchange research: minimal card-internal cross-core DPU copy probe."""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_raw_device as RD  # noqa: E402
import rk1828_raw_verify_gates as RVG  # noqa: E402

DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
DDMA_BASE = 0xFFF02400
REG_AXI_SEL = DDMA_BASE + 0x04
REG_ADDR_SEL = DDMA_BASE + 0x08
REG_ADDR1 = DDMA_BASE + 0x44
REG_ADDR2 = DDMA_BASE + 0x48
DEFAULT_AXI_SEL = 0x2AAA4

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)

def _set_field(value: int, lo: int, width: int, field: int) -> int:
    mask = ((1 << width) - 1) << lo
    return (value & ~mask) | ((field & ((1 << width) - 1)) << lo)

def cross_axi_values(src_core: int, dst_core: int, ext_mode: str = "read") -> dict:
    """DDMA selector values for cross-core copy.

    RCCL uses only one extended port at a time: remote-read mode sets
    RD_DPU=3/DPURD=1/ADDR1 while WR_DPU stays on local path 2; remote-write
    mode sets WR_DPU=3/DPUWR=2/ADDR2 while RD_DPU stays on local path 2.
    ``both`` is retained only as an explicit failure-control experiment.
    """
    if ext_mode == "read":
        axi = _set_field(DEFAULT_AXI_SEL, 8, 2, 3)
        addr_sel = _set_field(0, 12, 3, 1)
    elif ext_mode == "write":
        axi = _set_field(DEFAULT_AXI_SEL, 14, 2, 3)
        addr_sel = _set_field(0, 24, 3, 2)
    elif ext_mode == "both":
        axi = _set_field(DEFAULT_AXI_SEL, 8, 2, 3)
        axi = _set_field(axi, 14, 2, 3)
        addr_sel = _set_field(0, 12, 3, 1)
        addr_sel = _set_field(addr_sel, 24, 3, 2)
    else:
        raise ValueError(f"unknown ext_mode {ext_mode!r}")
    return {"ext_mode": ext_mode, "axi_sel": axi, "addr_sel": addr_sel,
            "addr1": 0x04000000 + (int(src_core) << 22),
            "addr2": 0x04000000 + (int(dst_core) << 22)}

def _copy_kick_events(src_local: int, dst_local: int, num_bytes: int) -> list[dict]:
    if num_bytes <= 0 or num_bytes % 2 or num_bytes > 65536:
        raise ValueError("minimal copy probe supports 2..65536 even bytes")
    total = num_bytes // 2
    em1 = total - 1
    dpu = [0x40802211, 0xF8000000, 0, 0, 0, ((em1 << 16) | em1) & 0xFFFFFFFF, 0, 0,
           0, 0, 1, 0, 1, 0, 0, 0, 0x0090001F, 0x1F, 0, 0, 0x301F, 1, 1, 0,
           0x80000000, 0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0x000F0500, 0, 0, 0]
    rdma = [0x00220005, 0x800, 1, 0x800, 0, 0, em1, 0] + [0] * 20
    return [
        {"kind": "v", "addr": 0xFFF04010, "words": dpu},
        {"kind": "v", "addr": 0xFFF04090, "words": [0, 0, 0, 0]},
        {"kind": "v", "addr": 0xFFF05020, "words": rdma},
        {"kind": "w", "addr": 0xFFF04030, "value": int(dst_local)},
        {"kind": "w", "addr": 0xFFF05054, "value": int(src_local)},
        {"kind": "poll", "addr": 0x7D0},
        {"kind": "w", "addr": 0xFFF00808, "value": 24},
    ]

def build_copy_descriptor(src_local: int, dst_local: int, num_bytes: int,
                          *, src_core: int, dst_core: int, cross_core: bool,
                          ext_mode: str = "read") -> bytes:
    events = []
    if cross_core:
        v = cross_axi_values(src_core, dst_core, ext_mode=ext_mode)
        events += [
            {"kind": "w", "addr": REG_AXI_SEL, "value": v["axi_sel"]},
            {"kind": "w", "addr": REG_ADDR_SEL, "value": v["addr_sel"]},
            {"kind": "w", "addr": REG_ADDR1, "value": v["addr1"]},
            {"kind": "w", "addr": REG_ADDR2, "value": v["addr2"]},
        ]
    events += _copy_kick_events(src_local, dst_local, num_bytes)
    events.append({"kind": "poll", "addr": 0x7D0})
    if cross_core:
        events += [
            {"kind": "w", "addr": REG_AXI_SEL, "value": DEFAULT_AXI_SEL},
            {"kind": "w", "addr": REG_ADDR_SEL, "value": 0},
        ]
    return RD.compile_events_to_l1(events, prepend_init_prefix=True,
                                   append_final_poll=False, poll_limit=25_000_000)

def _health(dev_path: str, out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = RVG.run_mobilenet_coexistence_oracle(dev_path=dev_path, live=True)
    rep = dict(rep); rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep

def run_xcopy(args) -> int:
    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    purpose = args.purpose; dev_path = args.device
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text})); return 75
    if not Path(dev_path).exists():
        print(json.dumps({"ok": False, "failure": "device_missing"})); return 5
    pairs = []
    for p in args.pairs.split(","):
        s, d = p.split(":"); pairs.append((int(s), int(d)))
    explicit_cases = []
    if getattr(args, "cases", ""):
        for c in args.cases.split(","):
            parts = c.split(":")
            if len(parts) not in (3, 4):
                raise ValueError(f"bad case spec {c!r}; expected ex:src:dst[:mode]")
            ex, sc, dc = (int(x) for x in parts[:3])
            mode = parts[3] if len(parts) == 4 else None
            explicit_cases.append((ex, sc, dc, mode))
    result = {"schema": "rk1828-moe-exchange-xcopy-v1", "pairs": pairs,
              "size_bytes": int(args.size), "ok": False,
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    raw = None; health_before = health_after = None; safe = True
    live_allocs = []
    try:
        health_before = _health(dev_path, out, "before"); result["health_before"] = health_before
        if not health_before.get("exact_match") or health_before.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=dev_path, diagnostic_dir=out, phase_prefix="moe_exchange")
        raw.open()
        ping0 = raw.ping(); result["raw_ping_before"] = ping0
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        size = int(args.size) + 512
        n_half = int(args.size) // 2
        payload = (0x3C00 + (np.arange(n_half, dtype=np.uint32) * 131 % 0x03FF)).astype("<u2").tobytes()
        cases = []
        if explicit_cases:
            for ex, sc, dc, mode in explicit_cases:
                if mode is None:
                    mode = "local" if sc == dc else ("read" if ex == dc else
                                                       ("write" if ex == sc else "both"))
                cases.append({"kind": "cross_core" if mode != "local" else "local_control",
                              "exec_core": ex, "src_core": sc, "dst_core": dc,
                              "ext_mode": mode})
        else:
            if args.local_control:
                cases.append({"kind": "local_control", "src_core": pairs[0][0], "dst_core": pairs[0][0]})
            for s, d in pairs:
                cases.append({"kind": "cross_core", "src_core": s, "dst_core": d})
        for idx, c in enumerate(cases):
            sc, dc = c["src_core"], c["dst_core"]; ex = int(c.get("exec_core", sc))
            mode = c.get("ext_mode", "local" if c["kind"] == "local_control" else "both")
            if mode == "read" and ex != dc:
                raise ValueError("read mode writes to exec core local memory, so exec_core must equal dst_core")
            if mode == "write" and ex != sc:
                raise ValueError("write mode reads from exec core local memory, so exec_core must equal src_core")
            src_buf = raw.alloc_dram(size, bank_id=sc, align=256, zero=False, track=False); live_allocs.append(src_buf.ep_paddr)
            dst_buf = raw.alloc_dram(size, bank_id=dc, align=256, zero=False, track=False); live_allocs.append(dst_buf.ep_paddr)
            # Pre/post guard and payload in source; device-copy destination gets
            # sentinel only (never the expected payload).  Host relay uses a
            # separate destination buffer so it cannot contaminate device copy.
            host_buf = raw.alloc_dram(size, bank_id=dc, align=256, zero=False, track=False); live_allocs.append(host_buf.ep_paddr)
            src_data = bytearray([0xCC]) * size
            src_data[256:256 + len(payload)] = payload
            raw.dma_write(src_buf.ep_paddr, bytes(src_data))
            raw.dma_write(dst_buf.ep_paddr, bytes([0xDD]) * size)
            raw.dma_write(host_buf.ep_paddr, bytes([0xDD]) * size)
            cross = c["kind"] == "cross_core"
            off = int(getattr(args, "offset", 256))
            img = build_copy_descriptor(src_buf.local_addr + off, dst_buf.local_addr + off,
                                        int(args.size), src_core=sc, dst_core=dc,
                                        cross_core=cross, ext_mode=mode)
            desc_size = ((len(img) + 255) // 256) * 256
            desc_buf = raw.alloc_dram(desc_size, bank_id=ex, align=256, zero=True, track=False); live_allocs.append(desc_buf.ep_paddr)
            raw.dma_write(desc_buf.ep_paddr, img)
            raw.backend.dcache_maint(desc_buf.ep_paddr, len(img), 2)
            # Host-mediated transfer comparison into a separate destination buffer.
            t_h = time.monotonic()
            host_data = raw.dma_read(src_buf.ep_paddr, size)
            raw.dma_write(host_buf.ep_paddr, host_data)
            host_ms = (time.monotonic() - t_h) * 1000.0
            host_got = raw.dma_read(host_buf.ep_paddr, size)
            host_valid = (host_got == bytes(src_data))
            # Device copy.
            t_j = time.monotonic(); safe = False
            jr_s = raw.raw_submit_descriptors_multi([(ex, desc_buf)], sync=False, timeout_ms=args.timeout_ms)
            RD.validate_job_result(jr_s, expected_cores=[ex], allow_running=True)
            jr_d = raw.wait_job(jr_s.job_id, timeout_ms=args.timeout_ms)
            RD.validate_job_result(jr_d, expected_cores=[ex], expected_status=0)
            safe = True
            job_wall_ms = (time.monotonic() - t_j) * 1000.0
            hdr = RD.parse_l1_descriptor_header(raw.inline_read(desc_buf, 0x60))
            got = raw.dma_read(dst_buf.ep_paddr, size)
            exp = bytearray([0xDD]) * size
            exp[256:256 + len(payload)] = payload
            (out / f"case{idx}_got.bin").write_bytes(got)
            (out / f"case{idx}_exp.bin").write_bytes(bytes(exp))
            payload_ok = got[256:256 + len(payload)] == payload
            guards_ok = got[:256] == bytes([0xDD]) * 256 and got[256 + len(payload):] == bytes([0xDD]) * (size - 256 - len(payload))
            first_diff = next((i for i in range(size) if got[i] != exp[i]), None)
            src_after = raw.dma_read(src_buf.ep_paddr, size)
            rec = {"kind": c["kind"], "ext_mode": mode, "exec_core": ex, "src_core": sc, "dst_core": dc,
                   "src_local": hex(src_buf.local_addr), "dst_local": hex(dst_buf.local_addr),
                   "src_ep": hex(src_buf.ep_paddr), "dst_ep": hex(dst_buf.ep_paddr),
                   "descriptor_sha256": _sha(img), "descriptor_header": hdr,
                   "payload_ok": bool(payload_ok), "guards_ok": bool(guards_ok),
                   "all_bytes_match": bool(got == bytes(exp)),
                   "first_diff_offset": first_diff,
                   "got_sha256": _sha(got), "exp_sha256": _sha(bytes(exp)),
                   "source_unchanged": bool(src_after == bytes(src_data)),
                   "card_elapsed_us": float(jr_d.card_elapsed_us),
                   "job_wall_ms": round(job_wall_ms, 4),
                   "host_dma_transfer_ms": round(host_ms, 4),
                   "host_relay_valid": bool(host_valid),
                   "job_id": jr_s.job_id}
            result.setdefault("cases", []).append(rec)
            raw.free(desc_buf.ep_paddr); raw.free(host_buf.ep_paddr); raw.free(dst_buf.ep_paddr); raw.free(src_buf.ep_paddr)
            for ep in (desc_buf.ep_paddr, host_buf.ep_paddr, dst_buf.ep_paddr, src_buf.ep_paddr):
                if ep in live_allocs: live_allocs.remove(ep)
            if not (payload_ok and guards_ok and got == bytes(exp) and src_after == bytes(src_data) and host_valid):
                raise RuntimeError(f"copy verification failed: {rec}")
        ping_after = raw.ping()
        result["used_bytes_bank_after_free"] = {c: int(ping_after["dram_banks"][c]["used_bytes"]) for c in range(4)}
        result["leak_bytes_banks"] = {str(c): result["used_bytes_bank_after_free"][c] - used0[c] for c in range(4)}
        result["leak_ok"] = all(v == 0 for v in result["leak_bytes_banks"].values())
        result["err_event_hex"] = raw.read_err_event().hex()
        if not result["leak_ok"] or result["err_event_hex"] != "00" * 32:
            raise RuntimeError(f"leak or err_event: {result['leak_bytes_banks']} {result['err_event_hex']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
    finally:
        if raw is not None:
            if safe and live_allocs:
                for ep in reversed(list(live_allocs)):
                    try: raw.free(ep)
                    except Exception: pass
                live_allocs.clear()
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            health_after = _health(dev_path, out, "after"); result["health_after"] = health_after
            if not health_after.get("exact_match") or health_after.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            hb, ha = result["health_before"], result["health_after"]
            pre = hb.get("wall_monotonic_ms") or hb.get("elapsed_ms") or 0.0
            post = ha.get("wall_monotonic_ms") or ha.get("elapsed_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post, "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"), "cases": result.get("cases")},
                     indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    xp = sub.add_parser("xcopy")
    xp.add_argument("--out-dir", type=Path, required=True)
    xp.add_argument("--pairs", default="0:1")
    xp.add_argument("--size", type=int, default=4096)
    xp.add_argument("--local-control", action="store_true")
    xp.add_argument("--cases", default="")
    xp.add_argument("--offset", type=int, default=256)
    xp.add_argument("--timeout-ms", type=int, default=2000)
    xp.add_argument("--device", default=DEVICE_DEFAULT)
    xp.add_argument("--purpose", required=True)
    args = ap.parse_args(argv)
    return run_xcopy(args)

if __name__ == "__main__":
    raise SystemExit(main())
