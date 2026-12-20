#!/usr/bin/env python3
"""Controlled cross-core exchange threshold/pattern benchmark.

Uses only corrected one-port-at-a-time modes (read-pull AXI_SEL=0x2ABA4 or
write-push AXI_SEL=0x2EAA4, never simultaneous both).  Compares host eDMA relay,
host-native H2D, card read-pull and card write-push on the same source locations,
destination sets, sync and final visible positions; every timed sample is checked
against sentinel-guarded expected bytes after the job.  Separate timing fields cover
descriptor prep, completion reset/postcheck, submit, wait, card job window, host
transfer bytes and cross-core bytes.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import rk1828_moe_completion as MC
import rk1828_moe_exchange as EX
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
ORACLE = RVG.EXPECTED_MOBILENET_FNV1A64
SENTINEL = 0xDD
PREFIX = 0xCC
OFF = 256


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if k != "buf"}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_json_safe(obj), indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _health(out: Path, stage: str) -> dict:
    t0 = time.monotonic()
    rep = dict(RVG.run_mobilenet_coexistence_oracle(dev_path=DEVICE, live=True))
    rep["wall_monotonic_ms"] = round((time.monotonic() - t0) * 1000.0, 3)
    _write_json(out / f"health_{stage}.json", rep)
    return rep


def _stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "min": float(a.min()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()), "mean": float(a.mean())}


def _payload(size: int, tag: int) -> bytes:
    n = size // 2
    return (0x3C00 + (np.arange(n, dtype=np.uint32) * 131 + tag * 17) % 0x03FF).astype("<u2").tobytes()


def _guard_buffer(payload: bytes, body_byte: int) -> bytes:
    b = bytearray([body_byte]) * (len(payload) + 2 * OFF)
    b[OFF:OFF + len(payload)] = payload
    return bytes(b)


def _expected_len(size: int) -> bytes:
    return bytes([SENTINEL]) * (size + 2 * OFF)


def _expected_for(payload: bytes) -> bytes:
    return _guard_buffer(payload, SENTINEL)


def _branch_audit(img: bytes, base_local: int) -> dict:
    code_len = struct.unpack_from("<4I", img, 0x60)[1]
    controls = 0
    bad = []
    for off in range(0x100, 0x100 + code_len, 4):
        w = struct.unpack_from("<I", img, off)[0]
        if (w & 0x7F) in (0x63, 0x67, 0x6F):
            controls += 1
            if off % 512 in (0xFC, 0x1FC):
                bad.append(hex(off))
            if (int(base_local) + off) % 512 in (0xFC, 0x1FC):
                bad.append("abs:" + hex(int(base_local) + off))
    return {"control_count": controls, "bad": bad, "ok": not bad}


def _compile_events(events: list[dict]) -> bytes:
    return RD.compile_events_to_l1(events, prepend_init_prefix=True, append_final_poll=False,
                                   poll_limit=25_000_000, avoid_branch_512b_end=True)


def _build_single(src_local: int, dst_local: int, size: int, *, src_core: int, dst_core: int,
                  ext_mode: str) -> bytes:
    return _compile_events(_single_events(src_local, dst_local, size, src_core=src_core,
                                          dst_core=dst_core, ext_mode=ext_mode))


def _single_events(src_local: int, dst_local: int, size: int, *, src_core: int,
                   dst_core: int, ext_mode: str) -> list[dict]:
    events = []
    if src_core != dst_core:
        v = EX.cross_axi_values(src_core, dst_core, ext_mode=ext_mode)
        events += [
            {"kind": "w", "addr": EX.REG_AXI_SEL, "value": v["axi_sel"]},
            {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": v["addr_sel"]},
            {"kind": "w", "addr": EX.REG_ADDR1, "value": v["addr1"]},
            {"kind": "w", "addr": EX.REG_ADDR2, "value": v["addr2"]},
        ]
    events += EX._copy_kick_events(src_local, dst_local, size)
    events.append({"kind": "poll", "addr": 0x7D0})
    if src_core != dst_core:
        events += [
            {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
            {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
        ]
    return events


def _build_write_fanout(src_local: int, dsts: list[tuple[int, int]], size: int, src_core: int) -> bytes:
    # dsts: list of (dst_core, dst_local); exec on src_core, sequential write-push kicks.
    events = []
    v = EX.cross_axi_values(src_core, dsts[0][0], ext_mode="write")
    events += [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": v["axi_sel"]},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": v["addr_sel"]},
        {"kind": "w", "addr": EX.REG_ADDR1, "value": v["addr1"]},
    ]
    for dst_core, dst_local in dsts:
        events.append({"kind": "w", "addr": EX.REG_ADDR2,
                       "value": 0x04000000 + (int(dst_core) << 22)})
        events += EX._copy_kick_events(src_local, dst_local, size)
        events.append({"kind": "poll", "addr": 0x7D0})
    events += [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
    ]
    return _compile_events(events)


def _build_read_gather(sources: list[tuple[int, int]], dst_local: int, size: int, dst_core: int) -> bytes:
    # sources: list of (src_core, src_local); exec on dst_core, pull each remote chunk
    # into dst_local + i*size via sequential read-mode kicks.
    events = []
    v = EX.cross_axi_values(sources[0][0], dst_core, ext_mode="read")
    events += [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": v["axi_sel"]},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": v["addr_sel"]},
        {"kind": "w", "addr": EX.REG_ADDR2, "value": v["addr2"]},
    ]
    for i, (src_core, src_local) in enumerate(sources):
        events.append({"kind": "w", "addr": EX.REG_ADDR1,
                       "value": 0x04000000 + (int(src_core) << 22)})
        events += EX._copy_kick_events(src_local, dst_local + i * size, size)
        events.append({"kind": "poll", "addr": 0x7D0})
    events += [
        {"kind": "w", "addr": EX.REG_AXI_SEL, "value": EX.DEFAULT_AXI_SEL},
        {"kind": "w", "addr": EX.REG_ADDR_SEL, "value": 0},
    ]
    return _compile_events(events)


class Bench:
    def __init__(self, raw, out: Path, args):
        self.raw = raw; self.out = out; self.args = args
        self.live = []
        self.tokens = MC.SubmissionTokenSource()
        self.case_idx = 0
        self.cases = []

    def alloc(self, core: int, name: str, size: int, *, zero: bool = False):
        b = self.raw.alloc_dram(size, bank_id=core, align=256, zero=zero, track=False)
        if b.bank_id != core:
            raise RuntimeError(f"bank mismatch alloc {name}")
        self.live.append(b)
        return b

    def free_alloc(self, b) -> None:
        self.raw.free(b.ep_paddr)
        if b in self.live:
            self.live.remove(b)

    def _prepare_desc(self, core: int, img: bytes) -> dict:
        dsize = ((len(img) + 255) // 256) * 256
        db = self.alloc(core, "desc", dsize, zero=True)
        audit = _branch_audit(img, int(db.local_addr))
        if not audit["ok"]:
            raise RuntimeError(f"vulnerable branch in exchange descriptor core {core}: {audit}")
        t0 = time.monotonic()
        self.raw.dma_write(db.ep_paddr, img)
        self.raw.backend.dcache_maint(db.ep_paddr, len(img), 2)
        upload_ms = (time.monotonic() - t0) * 1000.0
        meta = MC.descriptor_meta_from_image(img)
        return {"core": core, "buf": db, "meta": meta, "image_sha256": _sha(img),
                "bytes": len(img), "descriptor_local": hex(int(db.local_addr)),
                "branch_audit": audit, "upload_ms": round(upload_ms, 4)}

    def _reset_tasks(self, tasks) -> dict:
        tokens = []
        t0 = time.monotonic()
        for core, desc, meta in tasks:
            tok = self.tokens.next()
            tokens.append(tok)
            MC.reset_descriptor_telemetry_fast(self.raw, desc["buf"], meta, verify=False,
                                               token=tok, dcache_maint=False)
        return {"tokens": tokens, "reset_ms": (time.monotonic() - t0) * 1000.0}

    def _submit_execute(self, tasks) -> dict:
        pairs = [(int(core), desc["buf"]) for core, desc, meta in tasks]
        t0 = time.monotonic()
        jr_s = self.raw.raw_submit_descriptors_multi(pairs, sync=False, timeout_ms=self.args.timeout_ms)
        t1 = time.monotonic()
        RD.validate_job_result(jr_s, expected_cores=[int(c) for c, db, m in tasks], allow_running=True)
        jr_d = self.raw.wait_job(jr_s.job_id, timeout_ms=self.args.timeout_ms)
        t2 = time.monotonic()
        RD.validate_job_result(jr_d, expected_cores=[int(c) for c, db, m in tasks], expected_status=0)
        return {"job_submit": jr_s, "job_wait": jr_d, "submit_ms": (t1 - t0) * 1000.0,
                "wait_ms": (t2 - t1) * 1000.0, "job_wall_ms": (t2 - t0) * 1000.0,
                "card_elapsed_us": float(jr_d.card_elapsed_us)}

    def _postcheck(self, tasks, tokens: list[int]) -> dict:
        t0 = time.monotonic()
        recs = []
        for (core, desc, meta), tok in zip(tasks, tokens):
            hdr, blob = MC.read_descriptor_header_dma(self.raw, desc["buf"])
            v = MC.validate_completion_header(hdr, expected_core=int(core), meta=meta,
                                              expected_token=tok)
            recs.append({"core": int(core), "ok": bool(v["ok"]), "reasons": v["reasons"],
                         "header": hdr, "token": tok, "raw_header_hex": blob.hex()})
            if not v["ok"]:
                _write_json(self.out / f"failure_completion_case{self.case_idx}.json",
                            {"tasks": [{"core": int(c), "meta": m} for c, d, m in tasks],
                             "records": recs})
                raise RuntimeError(f"exchange per-task completion failed case{self.case_idx}: {v}")
        return {"postcheck_ms": (time.monotonic() - t0) * 1000.0, "records": recs}

    def _run_card_arm(self, name: str, tasks, src_core: int, dst_cores: list[int],
                      check_fn, bytes_info: dict, prep_info: dict, *, kind: str,
                      pattern: str, payload_bytes: int, extra_info: dict | None = None) -> dict:
        samples = []
        for i in range(int(self.args.warmup) + int(self.args.samples)):
            rst = self._reset_tasks(tasks)
            ex = self._submit_execute(tasks)
            pc = self._postcheck(tasks, rst["tokens"])
            t_v0 = time.monotonic()
            ok, detail = check_fn()
            ver_ms = (time.monotonic() - t_v0) * 1000.0
            if not ok:
                _write_json(self.out / f"failure_case{self.case_idx}_{name}_sample{i}.json",
                            {"detail": detail, "tasks": [{"core": c, "meta": m} for c, d, m in tasks],
                             "completion": pc, "bytes": bytes_info})
                raise RuntimeError(f"exchange data check failed {name} sample {i}: {detail}")
            if i >= int(self.args.warmup):
                samples.append({
                    "i": i, "job_wall_ms": ex["job_wall_ms"], "submit_ms": ex["submit_ms"],
                    "wait_ms": ex["wait_ms"], "card_elapsed_us": ex["card_elapsed_us"],
                    "reset_ms": rst["reset_ms"], "postcheck_ms": pc["postcheck_ms"],
                    "verify_ms": ver_ms,
                    "eff_mib_s_job": payload_bytes / (ex["job_wall_ms"] * 1e-3) / (1024 * 1024)
                    if ex["job_wall_ms"] > 0 else None,
                    "eff_mib_s_card": payload_bytes / (ex["card_elapsed_us"] * 1e-6) / (1024 * 1024)
                    if ex["card_elapsed_us"] > 0 else None,
                })
        summ = {}
        for key in ("job_wall_ms", "submit_ms", "wait_ms", "card_elapsed_us",
                    "reset_ms", "postcheck_ms", "verify_ms", "eff_mib_s_job", "eff_mib_s_card"):
            summ[key] = _stats([s[key] for s in samples if s.get(key) is not None])
        rec = {"case": self.case_idx, "name": name, "kind": kind, "pattern": pattern,
               "mode": (extra_info or {}).get("mode", kind),
               "payload_bytes": payload_bytes, "src_core": src_core, "dst_cores": dst_cores,
               "bytes": bytes_info, "descriptor_prep": prep_info,
               "correctness": {"all_samples_ok": True, "detail": detail},
               "summary": summ, "samples": samples}
        if extra_info:
            rec.update(extra_info)
        self.case_idx += 1
        self.cases.append(rec)
        return rec

    def _host_arm(self, name: str, kind: str, pattern: str, payload_bytes: int,
                  src_core: int, dst_cores: list[int], transfer_fn, check_fn,
                  bytes_info: dict, prep_info: dict | None = None,
                  extra_info: dict | None = None) -> dict:
        samples = []
        for i in range(int(self.args.warmup) + int(self.args.samples)):
            t0 = time.monotonic()
            transfer_fn()
            transfer_ms = (time.monotonic() - t0) * 1000.0
            t_v0 = time.monotonic()
            ok, detail = check_fn()
            ver_ms = (time.monotonic() - t_v0) * 1000.0
            if not ok:
                _write_json(self.out / f"failure_case{self.case_idx}_{name}_sample{i}.json",
                            {"detail": detail, "bytes": bytes_info})
                raise RuntimeError(f"exchange host data check failed {name} sample {i}: {detail}")
            if i >= int(self.args.warmup):
                samples.append({
                    "i": i, "host_transfer_ms": transfer_ms, "verify_ms": ver_ms,
                    "eff_mib_s_transfer": payload_bytes / (transfer_ms * 1e-3) / (1024 * 1024)
                    if transfer_ms > 0 else None,
                })
        summ = {key: _stats([s[key] for s in samples if s.get(key) is not None])
                for key in ("host_transfer_ms", "verify_ms", "eff_mib_s_transfer")}
        rec = {"case": self.case_idx, "name": name, "kind": kind, "pattern": pattern,
               "mode": kind, "payload_bytes": payload_bytes, "src_core": src_core,
               "dst_cores": dst_cores, "bytes": bytes_info,
               "descriptor_prep": prep_info or {"required": False},
               "correctness": {"all_samples_ok": True, "detail": detail},
               "summary": summ, "samples": samples}
        if extra_info:
            rec.update(extra_info)
        self.case_idx += 1
        self.cases.append(rec)
        return rec

    def _free_case(self, *bufs) -> None:
        seen = set()
        for b in bufs:
            if b is not None and id(b) not in seen:
                seen.add(id(b))
                try:
                    self.free_alloc(b)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    def single_size(self, size: int, tag: int) -> dict:
        core_src, core_dst = 0, 1
        payload = _payload(size, tag)
        src_data = _guard_buffer(payload, PREFIX)
        src = self.alloc(core_src, "single_src", size + 2 * OFF, zero=False)
        dst_pull = self.alloc(core_dst, "single_dst_pull", size + 2 * OFF, zero=False)
        dst_push = self.alloc(core_dst, "single_dst_push", size + 2 * OFF, zero=False)
        dst_host_relay = self.alloc(core_dst, "single_dst_host_relay", size + 2 * OFF, zero=False)
        dst_host_native = self.alloc(core_dst, "single_dst_host_native", size + 2 * OFF, zero=False)
        try:
            self.raw.dma_write(src.ep_paddr, src_data)
            for b in (dst_pull, dst_push, dst_host_relay, dst_host_native):
                self.raw.dma_write(b.ep_paddr, bytes([SENTINEL]) * (size + 2 * OFF))
            expected = _expected_for(payload)
            off = OFF
            # descriptors
            t0 = time.monotonic()
            img_read = _build_single(src.local_addr + off, dst_pull.local_addr + off, size,
                                     src_core=core_src, dst_core=core_dst, ext_mode="read")
            read_compile_ms = (time.monotonic() - t0) * 1000.0
            desc_read = self._prepare_desc(core_dst, img_read)
            desc_read["compile_ms"] = round(read_compile_ms, 4)
            desc_read["alloc_ms"] = None
            t0 = time.monotonic()
            img_write = _build_single(src.local_addr + off, dst_push.local_addr + off, size,
                                      src_core=core_src, dst_core=core_dst, ext_mode="write")
            write_compile_ms = (time.monotonic() - t0) * 1000.0
            desc_write = self._prepare_desc(core_src, img_write)
            desc_write["compile_ms"] = round(write_compile_ms, 4)
            bytes_single = {"logical_bytes": size, "host_relay_pcie_bytes": 2 * size,
                            "host_native_h2d_bytes": size, "card_cross_core_bytes": size,
                            "card_local_src_read_bytes": size, "card_local_dst_write_bytes": size}
            self._host_arm(f"single_{size}_host_relay", "host_relay_d2h_h2d", "single", size,
                           core_src, [core_dst],
                           lambda: self.raw.dma_write(dst_host_relay.ep_paddr,
                                                      self.raw.dma_read(src.ep_paddr, size, offset=off),
                                                      offset=off),
                           lambda: (self.raw.dma_read(dst_host_relay.ep_paddr, size + 2 * OFF) == expected,
                                    {"dst": hex(dst_host_relay.ep_paddr)}),
                           bytes_single, extra_info={"mode": "host_relay_d2h_h2d"})
            self._host_arm(f"single_{size}_host_native_h2d", "host_native_h2d", "single", size,
                           0, [core_dst],
                           lambda: self.raw.dma_write(dst_host_native.ep_paddr, payload, offset=off),
                           lambda: (self.raw.dma_read(dst_host_native.ep_paddr, size + 2 * OFF) == expected,
                                    {"dst": hex(dst_host_native.ep_paddr)}),
                           bytes_single, extra_info={"mode": "host_native_h2d"})
            self._run_card_arm(f"single_{size}_read_pull", [(core_dst, desc_read, desc_read["meta"])],
                               core_src, [core_dst],
                               lambda: (self.raw.dma_read(dst_pull.ep_paddr, size + 2 * OFF) == expected,
                                        {"dst": hex(dst_pull.ep_paddr)}),
                               bytes_single, {"read_pull": desc_read}, kind="read_pull",
                               pattern="single", payload_bytes=size,
                               extra_info={"mode": "read_pull", "exec_cores": [core_dst]})
            self._run_card_arm(f"single_{size}_write_push", [(core_src, desc_write, desc_write["meta"])],
                               core_src, [core_dst],
                               lambda: (self.raw.dma_read(dst_push.ep_paddr, size + 2 * OFF) == expected,
                                        {"dst": hex(dst_push.ep_paddr)}),
                               bytes_single, {"write_push": desc_write}, kind="write_push",
                               pattern="single", payload_bytes=size,
                               extra_info={"mode": "write_push", "exec_cores": [core_src]})
            src_after = self.raw.dma_read(src.ep_paddr, size + 2 * OFF)
            if src_after != src_data:
                raise RuntimeError(f"single {size}: source buffer changed")
        finally:
            self._free_case(src, dst_pull, dst_push, dst_host_relay, dst_host_native,
                            desc_read["buf"] if 'desc_read' in locals() else None,
                            desc_write["buf"] if 'desc_write' in locals() else None)
        return {"size": size, "ok": True}

    # ------------------------------------------------------------------
    def fanout(self, size: int, tag: int) -> dict:
        src_core = 0
        dst_cores = [1, 2, 3]
        payload = _payload(size, tag)
        src_data = _guard_buffer(payload, PREFIX)
        src = self.alloc(src_core, "fan_src", size + 2 * OFF, zero=False)
        dsts = {c: self.alloc(c, f"fan_dst{c}", size + 2 * OFF, zero=False) for c in dst_cores}
        try:
            self.raw.dma_write(src.ep_paddr, src_data)
            for b in dsts.values():
                self.raw.dma_write(b.ep_paddr, bytes([SENTINEL]) * (size + 2 * OFF))
            expected = _expected_for(payload)
            off = OFF
            # host relay: read source once + write to each destination
            self._host_arm(f"fanout_{size}_host_relay", "host_relay_d2h_h2d", "fanout", 3 * size,
                           src_core, dst_cores,
                           lambda: self._host_relay_fanout(src, dsts, dst_cores, size, off),
                           lambda: self._check_many(dsts, dst_cores, expected),
                           {"logical_bytes": 3 * size, "host_relay_pcie_bytes": 4 * size,
                            "host_native_h2d_bytes": 3 * size, "card_cross_core_bytes": 3 * size,
                            "card_local_src_read_bytes": 3 * size, "card_local_dst_write_bytes": 3 * size})
            # host native: 3 writes from host payload
            self._host_arm(f"fanout_{size}_host_native_h2d", "host_native_h2d", "fanout", 3 * size,
                           0, dst_cores,
                           lambda: [self.raw.dma_write(dsts[c].ep_paddr, payload, offset=off) for c in dst_cores],
                           lambda: self._check_many(dsts, dst_cores, expected),
                           {"logical_bytes": 3 * size, "host_relay_pcie_bytes": 4 * size,
                            "host_native_h2d_bytes": 3 * size, "card_cross_core_bytes": 3 * size,
                            "card_local_src_read_bytes": 3 * size, "card_local_dst_write_bytes": 3 * size})
            # pull: one read-mode descriptor on each destination core reading core0
            pull_tasks = []
            pull_prep = []
            for c in dst_cores:
                t0 = time.monotonic()
                img = _build_single(src.local_addr + off, dsts[c].local_addr + off, size,
                                    src_core=src_core, dst_core=c, ext_mode="read")
                cms = (time.monotonic() - t0) * 1000.0
                d = self._prepare_desc(c, img); d["compile_ms"] = round(cms, 4)
                pull_prep.append(d); pull_tasks.append((c, d, d["meta"]))
            self._run_card_arm(f"fanout_{size}_read_pull", pull_tasks, src_core, dst_cores,
                               lambda: self._check_many(dsts, dst_cores, expected),
                               {"logical_bytes": 3 * size, "host_relay_pcie_bytes": 4 * size,
                                "host_native_h2d_bytes": 3 * size, "card_cross_core_bytes": 3 * size,
                                "card_local_src_read_bytes": 3 * size, "card_local_dst_write_bytes": 3 * size},
                               {"read_pull_each": pull_prep}, kind="read_pull", pattern="fanout",
                               payload_bytes=3 * size,
                               extra_info={"mode": "read_pull", "exec_cores": dst_cores})
            # push: one write-mode composite descriptor on source core
            t0 = time.monotonic()
            img = _build_write_fanout(src.local_addr + off,
                                      [(c, dsts[c].local_addr + off) for c in dst_cores], size, src_core)
            pms = (time.monotonic() - t0) * 1000.0
            d = self._prepare_desc(src_core, img); d["compile_ms"] = round(pms, 4)
            push_desc = d
            self._run_card_arm(f"fanout_{size}_write_push", [(src_core, push_desc, push_desc["meta"])], src_core,
                               dst_cores, lambda: self._check_many(dsts, dst_cores, expected),
                               {"logical_bytes": 3 * size, "host_relay_pcie_bytes": 4 * size,
                                "host_native_h2d_bytes": 3 * size, "card_cross_core_bytes": 3 * size,
                                "card_local_src_read_bytes": 3 * size, "card_local_dst_write_bytes": 3 * size},
                               {"write_push_composite": push_desc}, kind="write_push", pattern="fanout",
                               payload_bytes=3 * size,
                               extra_info={"mode": "write_push", "exec_cores": [src_core]})
            if self.raw.dma_read(src.ep_paddr, size + 2 * OFF) != src_data:
                raise RuntimeError(f"fanout {size}: source changed")
        finally:
            bufs = [src] + list(dsts.values())
            for d in locals().get("pull_prep", []):
                if d and "buf" in d:
                    bufs.append(d["buf"])
            if "push_desc" in locals() and push_desc:
                bufs.append(push_desc["buf"])
            self._free_case(*bufs)
        return {"size": size, "ok": True}

    def _host_relay_fanout(self, src, dsts, dst_cores, size, off) -> None:
        data = self.raw.dma_read(src.ep_paddr, size, offset=off)
        for c in dst_cores:
            self.raw.dma_write(dsts[c].ep_paddr, data, offset=off)

    def _check_many(self, dsts, cores, expected) -> tuple[bool, dict]:
        detail = {}
        ok = True
        for c in cores:
            got = self.raw.dma_read(dsts[c].ep_paddr, len(expected))
            m = got == expected
            detail[str(c)] = {"ok": m, "got_sha": _sha(got), "exp_sha": _sha(expected)}
            ok = ok and m
        return ok, detail

    # ------------------------------------------------------------------
    def gather(self, size: int, tag: int) -> dict:
        dst_core = 0
        src_cores = [1, 2, 3]
        chunks = [_payload(size, tag + 10 + i) for i in range(3)]
        combined = b"".join(chunks)
        srcs = {}
        for c, chunk in zip(src_cores, chunks):
            b = self.alloc(c, f"gather_src{c}", size + 2 * OFF, zero=False)
            self.raw.dma_write(b.ep_paddr, _guard_buffer(chunk, PREFIX))
            srcs[c] = b
        dst = self.alloc(dst_core, "gather_dst", 3 * size + 2 * OFF, zero=False)
        try:
            self.raw.dma_write(dst.ep_paddr, bytes([SENTINEL]) * (3 * size + 2 * OFF))
            expected = _guard_buffer(combined, SENTINEL)
            off = OFF
            bytes_g = {"logical_bytes": 3 * size, "host_relay_pcie_bytes": 6 * size,
                       "host_native_h2d_bytes": 3 * size, "card_cross_core_bytes": 3 * size,
                       "card_local_src_read_bytes": 3 * size, "card_local_dst_write_bytes": 3 * size}
            # host relay: read 3 source chunks + write 3 destination chunks
            self._host_arm(f"gather_{size}_host_relay", "host_relay_d2h_h2d", "partial_gather",
                           3 * size, -1, [dst_core],
                           lambda: self._host_relay_gather(srcs, dst, src_cores, size, off),
                           lambda: (self.raw.dma_read(dst.ep_paddr, 3 * size + 2 * OFF) == expected,
                                    {"dst": hex(dst.ep_paddr)}),
                           bytes_g, extra_info={"mode": "host_relay_d2h_h2d",
                                                "src_cores": src_cores})
            # host native: one contiguous H2D write of combined payload
            self._host_arm(f"gather_{size}_host_native_h2d", "host_native_h2d", "partial_gather",
                           3 * size, -1, [dst_core],
                           lambda: self.raw.dma_write(dst.ep_paddr, combined, offset=off),
                           lambda: (self.raw.dma_read(dst.ep_paddr, 3 * size + 2 * OFF) == expected,
                                    {"dst": hex(dst.ep_paddr)}),
                           bytes_g, extra_info={"mode": "host_native_h2d", "src_cores": src_cores})
            # pull gather: one read-mode composite descriptor on dst core0
            t0 = time.monotonic()
            img = _build_read_gather([(c, srcs[c].local_addr + off) for c in src_cores],
                                     dst.local_addr + off, size, dst_core)
            pms = (time.monotonic() - t0) * 1000.0
            pull_desc = self._prepare_desc(dst_core, img); pull_desc["compile_ms"] = round(pms, 4)
            self._run_card_arm(f"gather_{size}_read_pull", [(dst_core, pull_desc, pull_desc["meta"])],
                               -1, [dst_core],
                               lambda: (self.raw.dma_read(dst.ep_paddr, 3 * size + 2 * OFF) == expected,
                                        {"dst": hex(dst.ep_paddr)}),
                               bytes_g, {"read_pull_composite": pull_desc}, kind="read_pull",
                               pattern="partial_gather", payload_bytes=3 * size,
                               extra_info={"mode": "read_pull", "exec_cores": [dst_core],
                                           "src_cores": src_cores})
            # push gather: one write-mode descriptor on each source core pushing into core0
            push_tasks = []
            push_prep = []
            for i, c in enumerate(src_cores):
                t0 = time.monotonic()
                img = _build_single(srcs[c].local_addr + off, dst.local_addr + off + i * size,
                                    size, src_core=c, dst_core=dst_core, ext_mode="write")
                cms = (time.monotonic() - t0) * 1000.0
                d = self._prepare_desc(c, img); d["compile_ms"] = round(cms, 4)
                push_prep.append(d); push_tasks.append((c, d, d["meta"]))
            self._run_card_arm(f"gather_{size}_write_push", push_tasks, -1, [dst_core],
                               lambda: (self.raw.dma_read(dst.ep_paddr, 3 * size + 2 * OFF) == expected,
                                        {"dst": hex(dst.ep_paddr)}),
                               bytes_g, {"write_push_each": push_prep}, kind="write_push",
                               pattern="partial_gather", payload_bytes=3 * size,
                               extra_info={"mode": "write_push", "exec_cores": src_cores,
                                           "src_cores": src_cores})
            for c in src_cores:
                if self.raw.dma_read(srcs[c].ep_paddr, size + 2 * OFF) != _guard_buffer(chunks[src_cores.index(c)], PREFIX):
                    raise RuntimeError(f"gather {size}: source core {c} changed")
        finally:
            bufs = list(srcs.values()) + [dst]
            if "pull_desc" in locals() and pull_desc:
                bufs.append(pull_desc["buf"])
            for d in locals().get("push_prep", []):
                if d and "buf" in d:
                    bufs.append(d["buf"])
            self._free_case(*bufs)
        return {"size": size, "ok": True}

    def _host_relay_gather(self, srcs, dst, src_cores, size, off) -> None:
        chunks = [self.raw.dma_read(srcs[c].ep_paddr, size, offset=off) for c in src_cores]
        for i, data in enumerate(chunks):
            self.raw.dma_write(dst.ep_paddr, data, offset=off + i * size)


def run(args) -> int:
    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    sizes = [int(x) for x in args.sizes.split(",")]
    result = {"schema": "rk1828-moe-exchange-bench-v1",
              "out_dir": str(out), "sizes": sizes, "samples": int(args.samples),
              "warmup": int(args.warmup), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "mode_contract": ("only corrected one-port modes read_pull AXI_SEL=0x2ABA4 or "
                                "write_push AXI_SEL=0x2EAA4; simultaneous both mode is not used"),
              "ok": False}
    raw = None; bench = None; hb = ha = None
    try:
        hb = _health(out, "before"); result["health_before"] = hb
        if not hb.get("exact_match") or hb.get("fnv1a64_hex") != ORACLE:
            result["failure_class"] = "health_before"; return 4
        raw = RD.RawNpuDevice(dev_path=DEVICE, diagnostic_dir=out, phase_prefix="moe_exchange_bench")
        raw.open(); ping0 = raw.ping(); result["raw_ping_before"] = ping0
        used0 = {c: int(ping0["dram_banks"][c]["used_bytes"]) for c in range(4)}
        if raw.read_err_event() != b"\x00" * 32:
            raise RuntimeError("non-zero err_event before exchange bench")
        bench = Bench(raw, out, args)
        for idx, size in enumerate(sizes):
            if size <= 0 or size > 65536 or size % 2:
                raise ValueError(f"unsupported size {size}")
            bench.single_size(size, idx + 1)
        bench.fanout(32768, 100)
        bench.gather(8192, 200)
        bench.gather(32768, 300)
        result["cases"] = bench.cases
        ping1 = raw.ping()
        used1 = {c: int(ping1["dram_banks"][c]["used_bytes"]) for c in range(4)}
        # ping used_bytes fields are parsed through the existing firmware struct and
        # can report non-zero deltas even with zero live allocations; record them as
        # informational and gate on explicit free completion plus err_event.
        result["ping_used_bytes_diff_info"] = {str(c): used1[c] - used0[c] for c in range(4)}
        result["live_allocations_after_cases"] = len(bench.live)
        result["err_event_hex"] = raw.read_err_event().hex()
        result["leak_ok"] = bool(len(bench.live) == 0 and result["err_event_hex"] == "00" * 32)
        if not result["leak_ok"]:
            raise RuntimeError(f"pending live allocations or err_event: {len(bench.live)} {result['err_event_hex']}")
        result["ok"] = True
    except BaseException as exc:
        result["exception"] = {"type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()}
        result["failure_class"] = result.get("failure_class") or "exception"; result["ok"] = False
        if bench is not None:
            result["cases"] = bench.cases
    finally:
        if bench is not None and raw is not None:
            for b in reversed(list(bench.live)):
                try: raw.free(b.ep_paddr)
                except Exception: pass
            bench.live.clear()
        if raw is not None:
            try: raw.close()
            except BaseException as exc: result["close_exception"] = str(exc)
        try:
            ha = _health(out, "after"); result["health_after"] = ha
            if not ha.get("exact_match") or ha.get("fnv1a64_hex") != ORACLE:
                result["ok"] = False; result["failure_class"] = result.get("failure_class") or "health_after"
        except BaseException as exc:
            result["health_after_error"] = str(exc); result["ok"] = False
            result["failure_class"] = result.get("failure_class") or "health_after_error"
        if isinstance(result.get("health_before"), dict) and isinstance(result.get("health_after"), dict):
            pre = result["health_before"].get("wall_monotonic_ms") or 0.0
            post = result["health_after"].get("wall_monotonic_ms") or 0.0
            result["health_timing"] = {"pre_ms": pre, "post_ms": post,
                                       "ratio_post_over_pre": post / pre if pre else None}
            if pre and post >= 2.0 * pre:
                result["ok"] = False; result["result_failure_class"] = "health_degradation"
                if not result.get("failure_class"):
                    result["failure_class"] = "health_degradation"
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "result.json", result)
    print(json.dumps({"schema": result["schema"], "ok": result.get("ok"),
                      "failure_class": result.get("failure_class"),
                      "case_count": len(result.get("cases", []))}, indent=2))
    return 0 if result.get("ok") else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("run")
    rp.add_argument("--out-dir", type=Path, required=True)
    rp.add_argument("--sizes", default="4096,8192,16384,32768,65536")
    rp.add_argument("--samples", type=int, default=10)
    rp.add_argument("--warmup", type=int, default=2)
    rp.add_argument("--timeout-ms", type=int, default=4000)
    rp.add_argument("--purpose", required=True)
    args = ap.parse_args(argv)
    lock_text = Path("/tmp/rk1828-device.lock").read_text(errors="replace") if Path("/tmp/rk1828-device.lock").exists() else ""
    if f"purpose={args.purpose}" not in lock_text:
        print(json.dumps({"ok": False, "failure": "device_lock", "lock": lock_text}))
        return 75
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
