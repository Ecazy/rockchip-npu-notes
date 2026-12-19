#!/usr/bin/env python3
"""Offline normalization and repeatability analysis for WO-3 stage R captures."""
import json, os, re, struct, hashlib, collections
from pathlib import Path
import capstone

HERE = Path(__file__).resolve().parent
WIN = HERE.parent
ROOT = HERE.parents[2]
MD = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64); MD.detail = True
FILES = {
    "model": Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.rknn").read_bytes(),
    "weight": Path("/home/maoyu/Documents/code/rockchip-npu-notes/research/rk182x-re/refs/models/mobilenet_v2_v120.weight").read_bytes(),
    "input": (ROOT / "results/2026-11-20-hw/input-fixed-20261120.npy").read_bytes(),
}
REG_BASE = {}
for base, al in [("rax",["rax","eax","ax","al","ah"]),("rbx",["rbx","ebx","bx","bl","bh"]),
                 ("rcx",["rcx","ecx","cx","cl","ch"]),("rdx",["rdx","edx","dx","dl","dh"]),
                 ("rsi",["rsi","esi","si","sil"]),("rdi",["rdi","edi","di","dil"]),
                 ("rbp",["rbp","ebp","bp","bpl"]),("rsp",["rsp","esp","sp","spl"])]:
    for a in al: REG_BASE[a] = base
for n in range(8,16):
    for suf in ("","d","w","b"):
        REG_BASE[f"r{n}{suf}"] = f"r{n}"

def reg(regs, name):
    base = REG_BASE.get(name, name)
    return int(regs.get(base) or 0)

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

def parse_bpf(path, proxy_pid):
    events = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln.startswith("T "):
            continue
        parts = ln.split()
        ev = {"t_ns": int(parts[1]), "kind": parts[2]}
        for tok in parts[3:]:
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k in ("comm",):
                ev[k] = v
            else:
                try:
                    if k in ("cmd", "a", "w0", "w1", "w2", "w3", "file", "start", "end", "pgoff", "flags", "a2", "a3"):
                        ev[k] = int(v, 16)
                    else:
                        ev[k] = int(v, 10)
                except ValueError:
                    ev[k] = v
        ev["proxy"] = (ev.get("pid") == proxy_pid)
        events.append(ev)
    return events

def words_bytes(w, n):
    out = b""
    for i in range(4):
        if len(out) >= n: break
        out += int(w.get("w%d" % i, 0)).to_bytes(8, "little")
    return out[:n]

def decode_ioctl(cmd, raw):
    if len(raw) < 4: return None
    try:
        if cmd == 0x40205020 and len(raw) >= 32:
            vir_id, chn, wr, flag, bus, local, size = struct.unpack_from("<HBBIQQI", raw, 0)
            return {"vir_id": vir_id, "chn": chn, "wr": wr, "flag": flag,
                    "bus_paddr": hex(bus), "local_paddr": hex(local), "size": size}
        if cmd in (0xC0105030, 0x40105032, 0x40105031) and len(raw) >= 12:
            dma, size = struct.unpack_from("<QI", raw, 0)
            return {"dma_addr": hex(dma), "size": size}
        if cmd == 0x40105013 and len(raw) >= 16:
            tmo, sync, vid, st = struct.unpack_from("<IIII", raw, 0)
            return {"timeout_ms": tmo, "sync": sync, "virtual_id": vid, "poll_status": st}
        if cmd in (0x40045006, 0x80045010, 0x40045012, 0x40045014,
                   0x80045000, 0x40045011, 0x40045004, 0x40045007, 0x40045008,
                   0x40045015, 0x40045009, 0x40045003, 0x40045001, 0x40045002) and len(raw) >= 4:
            return {"value": struct.unpack_from("<i", raw, 0)[0]}
    except Exception:
        pass
    return None

def parse_frame(cmd, payload):
    if cmd != 0x40205020 or not payload or len(payload) < 256:
        return None
    if payload[:4] != b"SEND":
        return {"kind": "continuation", "len": len(payload)}
    sess, magic, total = struct.unpack_from("<III", payload, 4)
    mid = struct.unpack_from("<I", payload, 0x18)[0]
    lenb = struct.unpack_from("<I", payload, 0x24)[0]
    body = payload[0x100:0x100 + lenb]
    return {"kind": "SEND", "session": sess, "magic": magic, "total_len": total,
            "msg_id": mid, "slice_len": lenb, "body_len": len(body),
            "body_sha256": sha_bytes(body), "body_head": body[:16].hex()}

def decode_bar(rec, bar_base):
    pc = int(rec["pc"], 16)
    ins = next(MD.disasm(bytes.fromhex(rec["insn"]), pc), None)
    if ins is None:
        return None
    regs_b = rec["regs_before"]; regs_a = rec["regs_after"]
    mems = [(i, o) for i, o in enumerate(ins.operands) if o.type == capstone.x86.X86_OP_MEM]
    if not mems:
        return None
    mi, mem = mems[0]
    width = mem.size
    mask = (1 << (8 * width)) - 1
    direction = None; value = None
    m = ins.mnemonic
    if m in ("mov", "movzx", "movsx", "movsxd"):
        if mi == 0:
            direction = "W"
            src = ins.operands[1]
            if src.type == capstone.x86.X86_OP_IMM:
                value = src.imm & mask
            elif src.type == capstone.x86.X86_OP_REG:
                value = reg(regs_b, ins.reg_name(src.reg)) & mask
        else:
            direction = "R"
            dst = ins.operands[0]
            if dst.type == capstone.x86.X86_OP_REG:
                value = reg(regs_a, ins.reg_name(dst.reg)) & mask
    elif m in ("cmp", "test"):
        direction = "R"
        other = ins.operands[1] if mi == 0 else ins.operands[0]
        if other.type == capstone.x86.X86_OP_IMM:
            value = other.imm & mask
        elif other.type == capstone.x86.X86_OP_REG:
            value = reg(regs_b, ins.reg_name(other.reg)) & mask
    elif m in ("add", "sub"):
        other = ins.operands[1] if mi == 0 else ins.operands[0]
        if mi == 1 and other.type == capstone.x86.X86_OP_REG:
            direction = "R"
            before = reg(regs_b, ins.reg_name(other.reg)); after = reg(regs_a, ins.reg_name(other.reg))
            value = ((after - before) if m == "add" else (before - after)) & mask
        else:
            direction = "RW"
            value = None
    else:
        direction = "?"
    fault = int(rec["fault_addr"], 16)
    return {"seq": rec["seq"], "t_ns": rec["t_ns"], "pid": rec["pid"], "tid": rec["tid"],
            "pc": rec["pc"], "bar_offset": rec["bar_offset"],
            "offset": fault - bar_base, "width": width, "direction": direction,
            "value": value, "value_hex": (None if value is None else "0x%x" % value),
            "mnemonic": m, "op_str": ins.op_str, "insn": rec["insn"]}

def load_run(tag):
    base = WIN / tag
    rj = json.loads((base / "run.json").read_text())
    proxy_pid = rj.get("proxy_pid")
    gdb_ios = [json.loads(l) for l in open(base / "gdb_ioctl.jsonl")]
    bpf = parse_bpf(base / "raw-bpftrace.log", proxy_pid)
    # Pair kernel ioctl entry/return per tid (FIFO per thread)
    pending = collections.defaultdict(list); pairs = []
    for ev in bpf:
        if ev["kind"] == "IOCTL":
            pending[ev["tid"]].append(ev)
        elif ev["kind"] == "IOCTL_RET":
            q = pending[ev["tid"]]
            if q:
                ent = q.pop(0)
                pairs.append((ent, ev))
    unused = list(pairs)
    norm_ios = []
    for r in gdb_ios:
        cmd = int(r["cmd"], 16)
        m = None
        for i, (ent, ret) in enumerate(unused):
            if ent["tid"] == r["tid"] and ent["cmd"] == cmd:
                m = unused.pop(i); break
        pre = bytes.fromhex(r["raw"])
        rec = {"seq": r["seq"], "t_gdb_ns": r["t_ns"], "tid": r["tid"],
               "cmd": r["cmd"], "cmd_name": "0x%08x" % cmd,
               "input": decode_ioctl(cmd, pre), "raw_in": r["raw"]}
        if m:
            ent, ret = m
            rec["t_kernel_ns"] = ent["t_ns"]; rec["ret"] = ret.get("ret")
            post = words_bytes(ret, len(pre))
            rec["raw_out"] = post.hex(); rec["output"] = decode_ioctl(cmd, post)
        else:
            rec["t_kernel_ns"] = None; rec["ret"] = None; rec["raw_out"] = None
        if "payload" in r:
            p = r["payload"]
            rec["payload"] = p
            if "path" in p:
                pdata = (base / p["path"]).read_bytes()
                rec["frame"] = parse_frame(cmd, pdata)
        # stable sorting key uses kernel time when present
        norm_ios.append(rec)
    norm_ios.sort(key=lambda x: (x["t_kernel_ns"] is None, x["t_kernel_ns"] or 0, x["seq"]))
    # BAR normalize
    bars = []
    if (base / "gdb_bar.jsonl").exists():
        bar_base = int((json.loads((base / "gdb_ready.json").read_text()).get("bar_base") or
                        (json.loads((base / "gdb_bar_state.json").read_text()).get("bar_base") if
                         (base / "gdb_bar_state.json").exists() else "0x0")), 16)
        for line in open(base / "gdb_bar.jsonl"):
            rec = json.loads(line)
            d = decode_bar(rec, bar_base)
            if d: bars.append(d)
    return rj, bpf, norm_ios, bars

def summarize(tag):
    rj, bpf, ios, bars = load_run(tag)
    outdir = HERE / tag; outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "ioctl.jsonl", "w") as f:
        for r in ios: f.write(json.dumps(r) + "\n")
    with open(outdir / "bar.jsonl", "w") as f:
        for r in bars: f.write(json.dumps(r) + "\n")
    dmas = [r for r in ios if r["cmd"] == "0x40205020"]
    bar_summary = {
        "count": len(bars),
        "by_direction": dict(collections.Counter(r["direction"] for r in bars)),
        "by_width": dict(collections.Counter(r["width"] for r in bars)),
        "by_page": {hex(k * 0x1000): v for k, v in sorted(collections.Counter((r["offset"] // 0x1000) for r in bars).items())},
        "unique_offsets": len({r["offset"] for r in bars}),
        "top_offsets": [{"offset": hex(o), "n": n} for o, n in collections.Counter(r["offset"] for r in bars).most_common(20)],
    }
    open_events = [e for e in bpf if e.get("proxy") and e["kind"] in ("OPEN", "OPEN_RET", "MMAP", "MMAP_RET", "RELEASE")]
    timeline = {
        "run": tag, "mode": rj.get("mode"),
        "kernel_event_counts": dict(collections.Counter(e["kind"] for e in bpf if e.get("proxy"))),
        "kernel_event_counts_allpids": dict(collections.Counter(e["kind"] for e in bpf)),
        "first_kernel_ns": min((e["t_ns"] for e in bpf if e.get("proxy")), default=None),
        "last_kernel_ns": max((e["t_ns"] for e in bpf if e.get("proxy")), default=None),
        "open_mmap_proxy_events": len(open_events),
        "ioctls": len(ios), "dma_calls": len(dmas),
        "dma_sizes": [r["input"]["size"] for r in dmas if r.get("input")],
        "dma_bus_paddrs": sorted({r["input"]["bus_paddr"] for r in dmas if r.get("input")}),
        "dma_local_paddrs": sorted({r["input"]["local_paddr"] for r in dmas if r.get("input")}),
        "ioctl_sequence": [r["cmd"] for r in ios],
        "phase_note": "cold: create=proxy open/mmap/ioctl setup before first DMA; load/DMA=all 38 transfers (SEND/continuation frames); readback=post-DMA poll/close; steady: no create/open, only DMA/POLL.",
    }
    summary = {
        "tag": tag, "mode": rj.get("mode"), "ok": rj.get("ok"),
        "health_pre_ok": rj.get("health_pre", {}).get("ok") if rj.get("health_pre") else None,
        "traced_checksum": rj.get("traced", {}).get("checksum"), "traced_rc": rj.get("traced", {}).get("rc"),
        "health_post_ok": rj.get("health_post", {}).get("ok") if rj.get("health_post") else None,
        "proxy_pid": rj.get("proxy_pid"), "gdb_cleanup": rj.get("gdb_cleanup"),
        "counts": {"ioctls": len(ios), "dma": len(dmas), "bar": len(bars)},
        "cmd_counts": dict(collections.Counter(r["cmd"] for r in ios)),
        "bar": bar_summary,
        "frames": {
            "SEND": sum(1 for r in dmas if r.get("frame", {}).get("kind") == "SEND"),
            "continuation": sum(1 for r in dmas if r.get("frame", {}).get("kind") == "continuation"),
        },
        "frame_sessions": sorted({r["frame"]["session"] for r in dmas if r.get("frame", {}).get("kind") == "SEND"}),
        "frame_msg_ids": [r["frame"]["msg_id"] for r in dmas if r.get("frame", {}).get("kind") == "SEND"],
        "payload_matching": {
            "weight_chunks": [{"seq": r["seq"], "size": r["payload"]["bytes"]} for r in dmas
                              if r.get("payload") and FILES["weight"].find((WIN / tag / r["payload"]["path"]).read_bytes()) >= 0],
        },
    }
    json.dump(summary, open(outdir / "summary.json", "w"), indent=1)
    json.dump(timeline, open(outdir / "timeline.json", "w"), indent=1)
    return summary, timeline, ios, bars, dmas

def load_payload(base, r):
    if not r.get("payload") or "path" not in r["payload"]: return None
    return (base / r["payload"]["path"]).read_bytes()

def compare(tag_a, tag_b, ios_a, bars_a, dm_a, ios_b, bars_b, dm_b):
    res = {"a": tag_a, "b": tag_b}
    seq_a = [r["cmd"] for r in ios_a]; seq_b = [r["cmd"] for r in ios_b]
    res["ioctl_sequence_equal"] = seq_a == seq_b
    res["ioctl_cmd_counts_a"] = dict(collections.Counter(seq_a))
    res["ioctl_cmd_counts_b"] = dict(collections.Counter(seq_b))
    da = [r for r in dm_a if r.get("input")]; db = [r for r in dm_b if r.get("input")]
    res["dma_size_sequence_equal"] = [x["input"]["size"] for x in da] == [x["input"]["size"] for x in db]
    res["dma_sizes"] = [x["input"]["size"] for x in da] if res["dma_size_sequence_equal"] else None
    res["dma_addresses_a"] = {"bus": sorted({x["input"]["bus_paddr"] for x in da}), "local": sorted({x["input"]["local_paddr"] for x in da})}
    res["dma_addresses_b"] = {"bus": sorted({x["input"]["bus_paddr"] for x in db}), "local": sorted({x["input"]["local_paddr"] for x in db})}
    base_a = WIN / tag_a; base_b = WIN / tag_b
    payload_same = 0; payload_diff = []
    for ra, rb in zip(da, db):
        xa = load_payload(base_a, ra); xb = load_payload(base_b, rb)
        if xa is not None and xb is not None and xa == xb:
            payload_same += 1
        else:
            fa = ra.get("frame") or {}; fb = rb.get("frame") or {}
            payload_diff.append({"seq_a": ra["seq"], "seq_b": rb["seq"], "len_a": len(xa) if xa else None,
                                 "len_b": len(xb) if xb else None,
                                 "frame_a": fa, "frame_b": fb,
                                 "diff_offsets": ([i for i in range(min(len(xa), len(xb))) if xa[i] != xb[i]][:16]
                                                  if xa is not None and xb is not None else None)})
    res["payload_identical"] = payload_same; res["payload_total"] = len(da); res["payload_diff"] = payload_diff
    # BAR summary compare
    def bstats(bars):
        c = collections.Counter((r["offset"], r["direction"], r["width"]) for r in bars)
        vals = collections.Counter((r["offset"], r["direction"], r["width"], r["value"]) for r in bars)
        return c, vals
    ca, va = bstats(bars_a); cb, vb = bstats(bars_b)
    res["bar_counts"] = {"a": len(bars_a), "b": len(bars_b)}
    res["bar_unique_offset_dir_width"] = {"a": len(ca), "b": len(cb), "common": len(set(ca) & set(cb)),
                                          "only_a": [list(map(str, k)) for k in sorted(set(ca) - set(cb))][:30],
                                          "only_b": [list(map(str, k)) for k in sorted(set(cb) - set(ca))][:30]}
    res["bar_multiset_equal"] = (ca == cb and va == vb)
    res["bar_direction_counts"] = {"a": dict(collections.Counter(r["direction"] for r in bars_a)),
                                   "b": dict(collections.Counter(r["direction"] for r in bars_b))}
    res["payload_headers_sessions_a"] = sorted({r["frame"]["session"] for r in dm_a if r.get("frame", {}).get("kind") == "SEND"})
    res["payload_headers_sessions_b"] = sorted({r["frame"]["session"] for r in dm_b if r.get("frame", {}).get("kind") == "SEND"})
    return res

def main():
    runs = ["cold-1", "cold-2", "cold-3", "steady-2", "steady-5"]
    data = {}
    for tag in runs:
        if not (WIN / tag / "run.json").exists():
            continue
        summary, timeline, ios, bars, dmas = summarize(tag)
        data[tag] = (summary, timeline, ios, bars, dmas)
        print(tag, "ioctls", len(ios), "dma", len(dmas), "bar", len(bars),
              "ok", summary["ok"], "health_post", summary["health_post_ok"])
    reps = {}
    pairs = [("cold-2", "cold-3"), ("steady-2", "steady-5"), ("cold-1", "cold-2")]
    for a, b in pairs:
        if a in data and b in data:
            reps[f"{a}__vs__{b}"] = compare(a, b, data[a][2], data[a][3], data[a][4], data[b][2], data[b][3], data[b][4])
    json.dump(reps, open(HERE / "repeatability.json", "w"), indent=1)
    overview = {
        "runs": {t: {"summary": data[t][0]} for t in data},
        "repeatability": reps,
    }
    json.dump(overview, open(HERE / "overview.json", "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in (
        "ioctl_sequence_equal", "dma_size_sequence_equal", "payload_identical", "payload_total",
        "bar_counts", "bar_multiset_equal", "bar_unique_offset_dir_width", "payload_headers_sessions_a",
        "payload_headers_sessions_b")} for k, v in reps.items()}, indent=1)[:4000])

if __name__ == "__main__":
    main()
