#!/usr/bin/env python3
"""Minimal RV32 vector FP16 arithmetic probe (vfmul.vv/vfadd.vv) on device."""
from __future__ import annotations
import argparse, json, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE_DEFAULT = "/dev/pcie-rkep-0000:02:00.0"
EXPECTED_ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
MATTR = "+m,+a,+f,+v,+zfh,+zhinx,+experimental-zvfh"

def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)

def assemble(asm_body: str) -> bytes:
    full = ".option norvc\n.section .text,\"ax\",@progbits\n.globl _raw_entry\n_raw_entry:\n" + asm_body + "\n"
    with tempfile.TemporaryDirectory(prefix="fp16vec_") as td:
        s = Path(td)/"k.s"; o = Path(td)/"k.o"; b = Path(td)/"k.bin"
        s.write_text(full)
        r = subprocess.run(["llvm-mc-16", "-triple=riscv32", "-mattr=" + MATTR,
                            "-filetype=obj", str(s), "-o", str(o)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        subprocess.check_call(["llvm-objcopy-16", "-O", "binary", "--only-section=.text", str(o), str(b)])
        code = b.read_bytes()
    hdr = bytearray(RD.RV32_ENTRY_OFF)
    hdr[0:4] = b"RV32"
    import struct
    struct.pack_into("<II", hdr, 0x04, 1, RD.RV32_ENTRY_OFF)
    raw = bytes(hdr) + code
    raw += b"\x00" * ((-len(raw)) % 64)
    return raw

def _health(dev, out, stage):
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=dev, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--device", default=DEVICE_DEFAULT)
    a = ap.parse_args()
    out = a.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    lock = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={a.purpose}" not in lock:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock})); return 75
    result = {"schema": "rk1828-fp16-vec-probe-v1", "ok": False, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    raw = None; allocs = []; safe = True; hb = ha = None
    try:
        hb = _health(a.device, out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != EXPECTED_ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=a.device, diagnostic_dir=out, phase_prefix="fp16_vec")
        raw.open(); ping0 = raw.ping(); used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        src1 = raw.alloc_dram(256, bank_id=0, align=256, zero=True, track=False); allocs.append(src1.ep_paddr)
        src2 = raw.alloc_dram(256, bank_id=0, align=256, zero=True, track=False); allocs.append(src2.ep_paddr)
        dst = raw.alloc_dram(256, bank_id=0, align=256, zero=True, track=False); allocs.append(dst.ep_paddr)
        src3 = raw.alloc_dram(256, bank_id=0, align=256, zero=True, track=False); allocs.append(src3.ep_paddr)
        x = np.array([1.5, 2.0, -1.0, 0.25, 3.0, 0.5, -2.0, 1.0] * 8, dtype=np.float16)
        y = np.array([2.0, 3.0, 4.0, 0.5, -1.0, 2.0, 1.5, 0.25] * 8, dtype=np.float16)
        z = np.array([0.5, -1.0, 2.0, 4.0, 1.0, 0.25, 3.0, 2.0] * 8, dtype=np.float16)
        raw.dma_write(src1.ep_paddr, x.tobytes()); raw.dma_write(src2.ep_paddr, y.tobytes()); raw.dma_write(src3.ep_paddr, z.tobytes())
        asm = f"""
    li t0, {src1.local_addr}
    li t1, {src2.local_addr}
    li t2, {src3.local_addr}
    li t3, {dst.local_addr}
    li t4, 64
    vsetvli zero, t4, e16, m8, ta, ma
    vle16.v v8, (t0)
    vle16.v v16, (t1)
    vle16.v v24, (t2)
    vfmul.vv v8, v8, v16
    vfadd.vv v8, v8, v24
    vse16.v v8, (t3)
    fence iorw, iorw
    lui t0, 0xfff00
    addi t1, zero, 1
    sw t1, 96(t0)
1:  j 1b
"""
        img = assemble(asm); (out/"probe_descriptor.bin").write_bytes(img)
        desc_local = RD.RV32_ENTRY_OFF
        binbuf = raw.alloc_dram(((len(img)+255)//256)*256, bank_id=0, align=256, zero=True, track=False); allocs.append(binbuf.ep_paddr)
        raw.dma_write(binbuf.ep_paddr, img); raw.backend.dcache_maint(binbuf.ep_paddr, len(img), 2)
        t0 = time.monotonic(); safe = False
        jr_s = raw.raw_submit_rv32(0, binbuf, sync=False, timeout_ms=2000)
        RD.validate_job_result(jr_s, expected_cores=[0], allow_running=True)
        jr_d = raw.wait_job(jr_s.job_id, timeout_ms=2000)
        RD.validate_job_result(jr_d, expected_cores=[0], expected_status=0); safe = True
        wall = (time.monotonic()-t0)*1000.0
        got = np.frombuffer(raw.dma_read(dst.ep_paddr, 128), dtype="<f2")
        exp = (x.astype(np.float32) * y.astype(np.float32) + z.astype(np.float32)).astype(np.float16)
        result.update({"input_x": x.tolist(), "input_y": y.tolist(), "actual": got.tolist(),
                       "expected_fp16": exp.tolist(), "max_abs": float(np.max(np.abs(got.astype(np.float32)-exp.astype(np.float32)))),
                       "exact_match": bool(np.array_equal(got.view("<u2"), exp.view("<u2"))),
                       "job_wall_ms": round(wall,4), "card_elapsed_us": float(jr_d.card_elapsed_us),
                       "descriptor_sha256": __import__("hashlib").sha256(img).hexdigest()})
        result["ok"] = bool(result["exact_match"] or result["max_abs"] < 1e-2)
        for ep in allocs: raw.free(ep)
        allocs.clear()
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
    finally:
        if raw is not None:
            if safe and allocs:
                for ep in reversed(allocs):
                    try: raw.free(ep)
                    except Exception: pass
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(a.device, out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != EXPECTED_ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after_error"
    _write_json(out/"result.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("ok") else 2

if __name__ == "__main__":
    raise SystemExit(main())
