import os
import sys
sys.path.insert(0, "/home/maoyu/.local/lib/python3.12/site-packages")
sys.path.insert(0, "/home/maoyu/Documents/code/rockchip-npu-notes/research/rk1828-program/.venv/lib/python3.12/site-packages")
import json
import time
import re
import struct
import hashlib
import zlib
import subprocess
import capstone

import gdb

MD = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_64)
MD.detail = True

cfg = json.load(open(os.environ["R_GDB_CONFIG"]))
OUT = cfg["outdir"]
PID = int(cfg["pid"])
MODE = cfg.get("mode", "steady")
IOCTL_PLT = int(cfg["ioctl_plt"], 0)
MMAP_RETS = [int(x, 0) for x in cfg.get("mmap_rets", ["0x41edaa", "0x4211fa"])]
SERVICE = cfg.get("service", "rknn3.service")
WATCH_OFFSETS = [0x58000, 0x59000, 0x5A000]
os.makedirs(os.path.join(OUT, "dma"), exist_ok=True)
os.makedirs(os.path.join(OUT, "bar"), exist_ok=True)

state = {
    "pid": PID, "mode": MODE, "bar_base": None, "pages": [], "protected": [],
    "ioctl_hits": 0, "dma_dumps": 0, "bar_accesses": 0, "bar_errors": [],
    "cleanup": None, "started_ns": time.time_ns(),
}

def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def maps_for_pid():
    out = []
    try:
        for ln in open("/proc/%d/maps" % PID):
            parts = ln.split()
            if len(parts) < 2:
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            if len(parts) >= 6:
                out.append({"lo": lo, "hi": hi, "size": hi - lo, "perms": parts[1], "path": parts[5]})
    except OSError as e:
        state["bar_errors"].append("maps: %s" % e)
    return out

def find_bar0():
    maps = sorted((m for m in maps_for_pid()
                   if m["path"] == "/dev/pcie-rkep-0000:02:00.0" and m["perms"].startswith("rw")),
                  key=lambda m: m["lo"])
    runs = []
    for m in maps:
        if runs and runs[-1][-1]["hi"] == m["lo"]:
            runs[-1].append(m)
        else:
            runs.append([m])
    cands = []
    for run in runs:
        for i in range(len(run)):
            for j in range(i, len(run)):
                if run[j]["hi"] - run[i]["lo"] == 0x400000:
                    cands.append(run[i]["lo"])
    if not cands:
        return None
    if len(cands) != 1:
        raise RuntimeError("expected one 4MiB pcie-rkep sub-run, got %s" %
                           [hex(x) for x in cands])
    return cands[0]

def refresh_phy_map():
    phy = {}
    try:
        maps = maps_for_pid()
        spans = [(m["lo"], m["hi"]) for m in maps]
        def mapped(va, size):
            return any(lo <= va and va + size <= hi for lo, hi in spans)
        txt = subprocess.check_output(["journalctl", "-u", SERVICE, "--no-pager"],
                                      stderr=subprocess.DEVNULL, timeout=10).decode("utf-8", "replace")
        pat = re.compile(r"vir:(0x[0-9a-fA-F]+)\s+phy:(0x[0-9a-fA-F]+)\s+size:(\d+)")
        tag = "rknn3_transfer_proxy[%d]" % PID
        for ln in txt.splitlines():
            if tag not in ln:
                continue
            m = pat.search(ln)
            if not m:
                continue
            vir, ph, sz = int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))
            if mapped(vir, sz):
                phy[ph] = (vir, sz)
    except Exception as e:
        state["bar_errors"].append("journal map: %s" % e)
    return phy

PHY_MAP = refresh_phy_map()

PHY_MAP = refresh_phy_map()
BUFFER_LIST = []
SNAP_DIR = os.path.join(OUT, "buffers")
os.makedirs(SNAP_DIR, exist_ok=True)
SNAP_SEQ = 0
IN_CREATE_PHASE = True
FULL_MAP = bool(cfg.get("full_map_stats", False))
PAGE_TRACK = {}
PAGE_RANGES = []
FULL_PAGES_LOG = os.path.join(OUT, "gdb_full_pages.jsonl")
PAGE_STATS_LOG = os.path.join(OUT, "page_stats.jsonl")
PROTECTED_RANGES_FILE = os.path.join(OUT, "gdb_protected_ranges.json")
BAR_RECV_BASE = 0x5A1E0
WATCH_BAR_PAGES = [0x58000, 0x59000, 0x5A000]
RECV_EVENTS_LOG = os.path.join(OUT, "recv_events.jsonl")
REG_ALIAS = {"eax":"rax","ebx":"rbx","ecx":"rcx","edx":"rdx","esi":"rsi","edi":"rdi","ebp":"rbp","esp":"rsp",
             "ax":"rax","bx":"rbx","cx":"rcx","dx":"rdx","si":"rsi","di":"rdi","bp":"rbp","sp":"rsp",
             "al":"rax","bl":"rbx","cl":"rcx","dl":"rdx","ah":"rax","bh":"rbx","ch":"rcx","dh":"rdx"}
for i in range(8, 16):
    REG_ALIAS["r%dd" % i] = "r%d" % i

def refresh_buffer_list():
    global BUFFER_LIST
    try:
        txt = subprocess.check_output(["journalctl", "-u", SERVICE, "--no-pager"],
                                      stderr=subprocess.DEVNULL, timeout=10).decode("utf-8", "replace")
    except Exception:
        return []
    pat = re.compile(r"vir:(0x[0-9a-fA-F]+)\s+phy:(0x[0-9a-fA-F]+)\s+size:(\d+)")
    tag = "rknn3_transfer_proxy[%d]" % PID
    pairs = []
    seen = set()
    for ln in txt.splitlines():
        if tag not in ln:
            continue
        m = pat.search(ln)
        if not m:
            continue
        vir, ph, sz = int(m.group(1), 16), int(m.group(2), 16), int(m.group(3))
        if sz != 262144 or ph in seen:
            continue
        seen.add(ph)
        pairs.append((ph, vir, sz))
    maps = maps_for_pid()
    def mapped(va, sz):
        for m in maps:
            if m["path"] == "/dev/pcie-rkep-0000:02:00.0" and m["lo"] <= va and va + sz <= m["hi"]:
                return True
        return False
    by_phy = {ph: (vir, sz) for ph, vir, sz in pairs}
    all_maps = [m for m in maps if m["path"] == "/dev/pcie-rkep-0000:02:00.0" and m["size"] == 262144]
    used_va = set()
    slots = []
    for kind, base in (("recv", 0xfffc0000), ("send", 0xffe00000)):
        for i in range(7):
            ph = base - i * 0x40000
            if ph in by_phy and mapped(by_phy[ph][0], by_phy[ph][1]):
                va, sz = by_phy[ph]
                used_va.add(va)
                slots.append((kind, i, ph, va, sz))
            else:
                slots.append((kind, i, ph, None, 262144))
    unassigned_va = sorted([m["lo"] for m in all_maps if m["lo"] not in used_va], reverse=True)
    out = []
    for kind, i, ph, va, sz in slots:
        if va is None:
            if not unassigned_va:
                return []
            va = unassigned_va.pop(0)
        out.append((kind, i, ph, va, sz))
    BUFFER_LIST = out
    return out

def reg_value(regs, name):
    name = REG_ALIAS.get(name, name)
    v = regs.get(name)
    return int(v or 0) & 0xFFFFFFFFFFFFFFFF

def decode_bar_access(pc, insn_hex, regs_b, regs_a, fault, base, page=None):
    try:
        ins = next(MD.disasm(bytes.fromhex(insn_hex), pc), None)
        if ins is None:
            return None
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
                    value = reg_value(regs_b, ins.reg_name(src.reg)) & mask
            else:
                direction = "R"
                dst = ins.operands[0]
                if dst.type == capstone.x86.X86_OP_REG:
                    value = reg_value(regs_a, ins.reg_name(dst.reg)) & mask
        elif m in ("cmp", "test"):
            direction = "R"
            other = ins.operands[1] if mi == 0 else ins.operands[0]
            if other.type == capstone.x86.X86_OP_IMM:
                value = other.imm & mask
            elif other.type == capstone.x86.X86_OP_REG:
                value = reg_value(regs_b, ins.reg_name(other.reg)) & mask
        elif m in ("add", "sub"):
            other = ins.operands[1] if mi == 0 else ins.operands[0]
            if mi == 1 and other.type == capstone.x86.X86_OP_REG:
                direction = "R"
                rn = ins.reg_name(other.reg)
                before = reg_value(regs_b, rn); after = reg_value(regs_a, rn)
                value = ((after - before) if m == "add" else (before - after)) & mask
            else:
                direction = "RW"; value = None
        else:
            direction = "?"
        return {"width": width, "direction": direction, "value": value,
                "mnemonic": m, "op_str": ins.op_str,
                "page_offset": (fault - base) if base is not None else None,
                "page": page}
    except Exception as e:
        state["bar_errors"].append("decode: %s" % e)
        return None

def take_snapshot(tag, reason, extra=None):
    global SNAP_SEQ
    if not BUFFER_LIST:
        refresh_buffer_list()
    if len(BUFFER_LIST) != 14:
        rec = {"ok": False, "tag": tag, "reason": reason, "t_ns": time.time_ns(),
               "error": "expected 14 buffers, got %d" % len(BUFFER_LIST), "extra": extra}
        with open(os.path.join(SNAP_DIR, "index.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        return None
    SNAP_SEQ += 1
    seq = SNAP_SEQ
    inf = gdb.selected_inferior()
    data = bytearray(); per = []
    for kind, i, ph, va, sz in BUFFER_LIST:
        try:
            b = bytes(inf.read_memory(va, sz)); err = None
        except Exception as e:
            b = b""; err = str(e)
        data += b
        per.append({"kind": kind, "index": i, "phy": "0x%x" % ph, "va": "0x%x" % va,
                    "size": sz, "bytes": len(b), "error": err,
                    "sha256": hashlib.sha256(b).hexdigest() if b else None,
                    "nonzero": sum(1 for x in b if x), "head32": b[:32].hex()})
    zpath = os.path.join(SNAP_DIR, "snap_%04d_%s.bin.z" % (seq, tag))
    with open(zpath, "wb") as f:
        f.write(zlib.compress(bytes(data), 1)); f.flush(); os.fsync(f.fileno())
    rec = {"ok": all(p["error"] is None for p in per), "seq": seq, "tag": tag,
           "reason": reason, "t_ns": time.time_ns(), "mode": MODE,
           "data_file": os.path.relpath(zpath, OUT), "data_bytes": len(data),
           "compressed_bytes": os.path.getsize(zpath), "buffers": per, "extra": extra}
    with open(os.path.join(SNAP_DIR, "index.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
    return rec

def recv_meta_event(off, width, direction, value):
    if not (BAR_RECV_BASE <= off < BAR_RECV_BASE + 7 * 0x40):
        return None
    idx = (off - BAR_RECV_BASE) // 0x40
    rel = off - (BAR_RECV_BASE + idx * 0x40)
    if rel == 0x10 and width == 4:
        if direction in ("R", "RW", "?") and value not in (None, 0):
            return "used_len", idx, value
    if rel == 0x38 and width == 1:
        if direction == "R" and value == 1:
            return "flag_set_read", idx, value
        if direction == "W" and value == 0:
            return "flag_clear_write", idx, value
    return None

def write_recv_event(ev):
    with open(RECV_EVENTS_LOG, "a") as f:
        f.write(json.dumps(ev) + "\n"); f.flush()


def ext_mprotect_range(lo, size, prot):
    gdb.execute("set $r_mprot_r = (int) mprotect((void*)%d, %d, %d)" % (lo, size, prot), to_string=True)
    return int(gdb.parse_and_eval("$r_mprot_r"))

def classify_range(lo, hi):
    sz = hi - lo
    if sz == 0x4000000:
        return "BAR2_64M"
    if sz == 0x100000:
        return "WIN_1M"
    if sz == 0x40000:
        return "BUF_256K"
    if sz == 0x400000:
        return "BAR0_4M"
    return "OTHER_0x%x" % sz

def write_protected_ranges():
    write_json(PROTECTED_RANGES_FILE, {"ranges": PAGE_RANGES,
                                       "bar_base": hex(state["bar_base"]) if state["bar_base"] else None})

def protect_new_mappings():
    if not FULL_MAP or not IN_CREATE_PHASE:
        return
    if not state.get("full_map_started"):
        state["full_map_started"] = True
    maps = [m for m in maps_for_pid() if m["path"] == "/dev/pcie-rkep-0000:02:00.0"]
    added = []
    for m in sorted(maps, key=lambda x: x["lo"]):
        lo, hi = m["lo"], m["hi"]
        intervals = [(lo, hi)]
        for r in PAGE_RANGES:
            nxt = []
            for a, b in intervals:
                if b <= r["lo"] or a >= r["hi"]:
                    nxt.append((a, b))
                else:
                    if a < r["lo"]:
                        nxt.append((a, r["lo"]))
                    if b > r["hi"]:
                        nxt.append((r["hi"], b))
            intervals = nxt
        if not intervals:
            continue
        kind = classify_range(lo, hi)
        for a, b in intervals:
            rc = ext_mprotect_range(a, b - a, 0)
            if rc != 0:
                state["bar_errors"].append("mprotect range 0x%x..0x%x rc=%d" % (a, b, rc))
                continue
            rec = {"lo": a, "hi": b, "kind": kind}
            PAGE_RANGES.append(rec)
            added.append(rec)
    if added:
        if not state["bar_base"]:
            for r in added:
                if r["kind"] == "BAR0_4M":
                    bar0 = r["lo"]
                    state["bar_base"] = bar0
                    state["pages"] = [bar0 + o for o in WATCH_OFFSETS]
                    for pg in state["pages"]:
                        PAGE_TRACK.setdefault(pg, {"prot": 0, "selected": True, "written": False,
                                                   "bar_watch": True, "range_kind": "BAR0_WATCH",
                                                   "range_base": bar0})
                    write_json(os.path.join(OUT, "gdb_bar_state.json"), {
                        "bar_base": hex(bar0), "pages": [hex(p) for p in state["pages"]],
                        "watched_offsets": [hex(o) for o in WATCH_OFFSETS],
                        "full_map": True, "protected_ns": time.time_ns(),
                    })
                    break
        write_protected_ranges()

def append_page_stat(rec):
    with open(PAGE_STATS_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush()

def handle_full_page_fault(fault, pc, insn, before):
    page = fault & ~0xfff
    rng = None
    for r in PAGE_RANGES:
        if r["lo"] <= page < r["hi"]:
            rng = r; break
    if rng is None:
        raise RuntimeError("fault outside tracked device mappings: 0x%x" % fault)
    info = PAGE_TRACK.get(page)
    first = info is None
    if first:
        info = {"prot": 0, "selected": False, "written": False, "bar_watch": False,
                "range_kind": rng["kind"], "range_base": rng["lo"], "first_ns": time.time_ns()}
        PAGE_TRACK[page] = info
    dec0 = decode_bar_access(pc, insn, before, before, fault, rng["lo"], page=page)
    dir0 = dec0["direction"] if dec0 else "?"
    selected = bool(info.get("selected"))
    if not selected and dir0 == "R":
        rc = ext_mprotect(page, 1)
        if rc != 0:
            raise RuntimeError("mprotect read page 0x%x rc=%d" % (page, rc))
        gdb.execute("stepi")
        after = read_regs()
        dec = decode_bar_access(pc, insn, before, after, fault, rng["lo"], page=page)
        info["prot"] = 1
        append_page_stat({"t_ns": time.time_ns(), "page": "0x%x" % page,
                          "range_kind": rng["kind"], "range_base": "0x%x" % rng["lo"],
                          "range_offset": "0x%x" % (fault - rng["lo"]), "pc": "0x%x" % pc,
                          "direction": dec["direction"] if dec else dir0,
                          "width": dec["width"] if dec else None,
                          "value": dec["value"] if dec else None,
                          "insn": insn, "event": "first_access"})
        return
    # first write or any access to already-selected page: full record
    info["selected"] = True
    if not info.get("written"):
        info["written"] = True
    rc = ext_mprotect(page, 3)
    if rc != 0:
        raise RuntimeError("mprotect enable full page 0x%x rc=%d" % (page, rc))
    gdb.execute("stepi")
    after = read_regs()
    rc2 = ext_mprotect(page, 0)
    if rc2 != 0:
        raise RuntimeError("mprotect disable full page 0x%x rc=%d" % (page, rc2))
    dec = decode_bar_access(pc, insn, before, after, fault, rng["lo"], page=page)
    if first:
        append_page_stat({"t_ns": time.time_ns(), "page": "0x%x" % page,
                          "range_kind": rng["kind"], "range_base": "0x%x" % rng["lo"],
                          "range_offset": "0x%x" % (fault - rng["lo"]), "pc": "0x%x" % pc,
                          "direction": dec["direction"] if dec else dir0,
                          "width": dec["width"] if dec else None,
                          "value": dec["value"] if dec else None,
                          "insn": insn, "event": "first_access"})
        append_page_stat({"t_ns": time.time_ns(), "page": "0x%x" % page,
                          "range_kind": rng["kind"], "range_base": "0x%x" % rng["lo"],
                          "range_offset": "0x%x" % (fault - rng["lo"]), "pc": "0x%x" % pc,
                          "direction": dec["direction"] if dec else dir0,
                          "width": dec["width"] if dec else None,
                          "value": dec["value"] if dec else None,
                          "insn": insn, "event": "first_write"})
    seq = state.get("full_page_accesses", 0) + 1
    state["full_page_accesses"] = seq
    rec = {"seq": seq, "t_ns": time.time_ns(), "pid": PID, "page": "0x%x" % page,
           "range_kind": rng["kind"], "range_base": "0x%x" % rng["lo"],
           "range_offset": "0x%x" % (fault - rng["lo"]), "fault_addr": "0x%x" % fault,
           "pc": "0x%x" % pc, "insn": insn, "regs_before": before, "regs_after": after,
           "direction": dec["direction"] if dec else dir0,
           "width": dec["width"] if dec else None,
           "value": dec["value"] if dec else None,
           "mnemonic": dec["mnemonic"] if dec else None,
           "op_str": dec["op_str"] if dec else None}
    with open(FULL_PAGES_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush()
    info["prot"] = 0
    info["full_accesses"] = info.get("full_accesses", 0) + 1

def note_watch_page(page, dec, rec):
    info = PAGE_TRACK.get(page)
    if info is None:
        info = {"prot": 0, "selected": True, "written": False, "bar_watch": True,
                "range_kind": "BAR0_WATCH", "range_base": state["bar_base"], "first_ns": time.time_ns()}
        PAGE_TRACK[page] = info
        if dec:
            append_page_stat({"t_ns": rec["t_ns"], "page": "0x%x" % page,
                              "range_kind": "BAR0_WATCH", "range_base": "0x%x" % state["bar_base"],
                              "range_offset": "0x%x" % (dec["page_offset"] or 0), "pc": rec["pc"],
                              "direction": dec["direction"], "width": dec["width"],
                              "value": dec["value"], "insn": rec["insn"], "event": "first_access"})
    if dec and dec["direction"] in ("W", "RW", "?") and not info.get("written"):
        info["written"] = True
        append_page_stat({"t_ns": rec["t_ns"], "page": "0x%x" % page,
                          "range_kind": "BAR0_WATCH", "range_base": "0x%x" % state["bar_base"],
                          "range_offset": "0x%x" % (dec["page_offset"] or 0), "pc": rec["pc"],
                          "direction": dec["direction"], "width": dec["width"],
                          "value": dec["value"], "insn": rec["insn"], "event": "first_write"})
    if info.get("written") or (dec and dec["direction"] in ("W", "RW", "?")):
        info["full_accesses"] = info.get("full_accesses", 0) + 1

def unprotect_all_after_create():
    global IN_CREATE_PHASE
    if not FULL_MAP or not IN_CREATE_PHASE:
        return
    IN_CREATE_PHASE = False
    set_lock("on")
    try:
        released = 0
        errors = []
        for r in PAGE_RANGES:
            rc = ext_mprotect_range(r["lo"], r["hi"] - r["lo"], 3)
            if rc != 0:
                errors.append("release range 0x%x..0x%x rc=%d" % (r["lo"], r["hi"], rc))
            else:
                released += 1
        # re-protect the three watch pages for the rest of the run
        for pg in state["pages"]:
            rc = ext_mprotect(pg, 0)
            if rc != 0:
                errors.append("re-protect watch page 0x%x rc=%d" % (pg, rc))
        for pg, info in PAGE_TRACK.items():
            info["prot"] = 0 if info.get("bar_watch") else 3
        state["create_released_ranges"] = released
        for e in errors:
            state["bar_errors"].append(e)
        summary = {
            "t_ns": time.time_ns(),
            "ranges": PAGE_RANGES,
            "pages_seen": sorted(int(k) for k in PAGE_TRACK.keys()),
            "written_pages": sorted(int(k) for k, v in PAGE_TRACK.items() if v.get("written")),
            "selected_pages": sorted(int(k) for k, v in PAGE_TRACK.items() if v.get("selected")),
            "full_page_accesses": state.get("full_page_accesses", 0),
            "bar_accesses": state.get("bar_accesses", 0),
        }
        write_json(os.path.join(OUT, "page_summary.json"), summary)
    finally:
        set_lock("off")

def phy_lookup(local_paddr, size):
    global PHY_MAP
    ent = PHY_MAP.get(local_paddr)
    if ent is None:
        PHY_MAP = refresh_phy_map()
        ent = PHY_MAP.get(local_paddr)
    if ent is None:
        for ph, (vir, sz) in PHY_MAP.items():
            if ph <= local_paddr < ph + sz:
                ent = (vir + (local_paddr - ph), sz - (local_paddr - ph))
                break
    if ent is None:
        return None
    vir, sz = ent
    if size > sz:
        return None
    return vir

def parse_dma(raw):
    if len(raw) < 32:
        return None
    vir_id, chn, wr, flag, bus, local, size = struct.unpack_from("<HBBIQQI", raw, 0)
    return {"vir_id": vir_id, "chn": chn, "wr": wr, "flag": flag,
            "bus_paddr": bus, "local_paddr": local, "size": size}

def dump_payload(tag, local_paddr, size, raw):
    va = phy_lookup(local_paddr, size)
    if va is None:
        return {"error": "no phy->vir mapping for local_paddr=0x%x size=%d map=%s" %
                         (local_paddr, size, {hex(k): [hex(v[0]), v[1]] for k, v in PHY_MAP.items()})}
    try:
        data = bytes(gdb.selected_inferior().read_memory(va, size))
    except Exception as e:
        return {"error": "read_memory va=0x%x size=%d: %s" % (va, size, e)}
    fn = os.path.join(OUT, "dma", "%s.bin" % tag)
    with open(fn, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return {"va": va, "path": os.path.relpath(fn, OUT), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "head32": data[:32].hex()}

class IoctlBreakpoint(gdb.Breakpoint):
    def __init__(self):
        super().__init__("*0x%x" % IOCTL_PLT, internal=False)

    def stop(self):
        seq = state["ioctl_hits"] + 1
        state["ioctl_hits"] = seq
        ts = time.time_ns()
        try:
            rdi = int(gdb.parse_and_eval("$rdi")) & 0xFFFFFFFFFFFFFFFF
            rsi = int(gdb.parse_and_eval("$rsi")) & 0xFFFFFFFFFFFFFFFF
            rdx = int(gdb.parse_and_eval("$rdx")) & 0xFFFFFFFFFFFFFFFF
            th = gdb.selected_thread()
            tid = th.ptid[1] if th is not None else None
            size = 32 if rsi == 0x40205020 else (16 if rsi in (
                0x40105013, 0xC0105030, 0x40105031, 0x40105032,
                0x40105001, 0x40105002, 0x40105016) else 4)
            try:
                raw = bytes(gdb.selected_inferior().read_memory(rdx, size))
            except Exception as e:
                raw = b""
                read_err = str(e)
            else:
                read_err = None
            rec = {"seq": seq, "t_ns": ts, "pid": PID, "tid": tid,
                   "fd": rdi, "cmd": "0x%x" % rsi, "arg": "0x%x" % rdx,
                   "size": size, "raw": raw.hex(), "read_error": read_err}
            pending_first_dma = False
            if rsi == 0x40205020 and len(raw) == 32:
                d = parse_dma(raw)
                rec["dma"] = d
                if not state.get("before_first_dma_done"):
                    if FULL_MAP:
                        pending_first_dma = True
                    else:
                        snap = take_snapshot("before_first_dma", "first_dma_ioctl")
                        state["before_first_dma_done"] = True
                        state["before_first_dma_snapshot"] = snap.get("seq") if snap else None
                if d["wr"] == 1:
                    p = dump_payload("dma_%03d" % seq, d["local_paddr"], d["size"], raw)
                    rec["payload"] = p
                    state["dma_dumps"] += 1
                else:
                    rec["note"] = "wr=0 (destination snapshot pending)"
            with open(os.path.join(OUT, "gdb_ioctl.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if pending_first_dma:
                state["pending_first_dma"] = True
                return True
        except Exception as e:
            state["bar_errors"].append("ioctl bp: %s" % e)
        return False

class MmapReturnBreakpoint(gdb.Breakpoint):
    def __init__(self, addr):
        super().__init__("*0x%x" % addr, internal=False)
        self.addr = addr

    def stop(self):
        return True

def ext_mprotect(page, prot):
    gdb.execute("set $r_mprot = (int) mprotect((void*)%d, 4096, %d)" % (page, prot),
                to_string=True)
    return int(gdb.parse_and_eval("$r_mprot"))

def set_lock(mode):
    gdb.execute("set scheduler-locking %s" % mode, to_string=True)

def read_regs():
    d = {}
    for r in ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
              "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "rip"):
        try:
            d[r] = int(gdb.parse_and_eval("$" + r)) & 0xFFFFFFFFFFFFFFFF
        except Exception:
            d[r] = None
    return d

def protect_bar0(bar0):
    if state["protected"]:
        return
    state["bar_base"] = bar0
    state["pages"] = [bar0 + o for o in WATCH_OFFSETS]
    set_lock("on")
    try:
        for page in state["pages"]:
            rc = ext_mprotect(page, 0)
            if rc != 0:
                raise RuntimeError("mprotect PROT_NONE failed page=0x%x rc=%d" % (page, rc))
            state["protected"].append(page)
    except Exception:
        for p in state["protected"]:
            try:
                ext_mprotect(p, 3)
            except Exception:
                pass
        state["protected"] = []
        raise
    finally:
        set_lock("off")
    write_json(os.path.join(OUT, "gdb_bar_state.json"), {
        "bar_base": hex(bar0), "pages": [hex(p) for p in state["pages"]],
        "watched_offsets": [hex(o) for o in WATCH_OFFSETS],
        "protected_ns": time.time_ns(),
    })

def main():
    global state
    exit_reason = None
    mmap_bps = []
    bp_ioctl = None
    try:
        write_json(os.path.join(OUT, "gdb_ready.json"), {"ready": False, "pid": PID})
        gdb.execute("set pagination off")
        gdb.execute("set confirm off")
        gdb.execute("set debuginfod enabled off")
        gdb.execute("handle SIGSEGV stop print nopass")
        set_lock("on")
        bp_ioctl = IoctlBreakpoint()
        if cfg.get("bar_base"):
            bar0 = int(cfg["bar_base"], 0)
            found = find_bar0()
            if found != bar0:
                raise RuntimeError("configured bar_base 0x%x != maps 0x%x" % (bar0, found or 0))
            protect_bar0(bar0)
        else:
            for a in MMAP_RETS:
                mmap_bps.append(MmapReturnBreakpoint(a))
        write_json(os.path.join(OUT, "gdb_ready.json"), {
            "ready": True, "pid": PID, "mode": MODE,
            "bar_base": hex(state["bar_base"]) if state["bar_base"] else None,
            "pages": [hex(p) for p in state["pages"]],
            "ioctl_plt": hex(IOCTL_PLT), "mmap_rets": [hex(a) for a in MMAP_RETS],
            "phy_map": {hex(k): [hex(v[0]), v[1]] for k, v in PHY_MAP.items()},
            "buffers": [{"kind": k, "index": i, "phy": hex(ph), "va": hex(va), "size": sz}
                        for k, i, ph, va, sz in (refresh_buffer_list() or [])],
            "full_map_stats": FULL_MAP,
            "protected_ns": time.time_ns(),
        })
        bar_log_path = os.path.join(OUT, "gdb_bar.jsonl")
        while True:
            set_lock("off")
            try:
                gdb.execute("continue")
            except KeyboardInterrupt:
                exit_reason = "runner_sigint"
                break
            except BaseException as e:
                exit_reason = "continue_exception: %r" % (e,)
                break
            if state.pop("pending_first_dma", False):
                set_lock("on")
                try:
                    unprotect_all_after_create()
                    snap = take_snapshot("before_first_dma", "first_dma_ioctl")
                    state["before_first_dma_done"] = True
                    state["before_first_dma_snapshot"] = snap.get("seq") if snap else None
                    if bp_ioctl is not None:
                        bp_ioctl.enabled = False
                        try:
                            gdb.execute("stepi")
                        finally:
                            bp_ioctl.enabled = True
                finally:
                    set_lock("off")
                continue
            # Check for mmap-return breakpoint (cold-start dynamic BAR0 discovery).
            try:
                pc = int(gdb.parse_and_eval("$pc")) & 0xFFFFFFFFFFFFFFFF
            except Exception:
                pc = None
            if pc in MMAP_RETS:
                if FULL_MAP:
                    set_lock("on")
                    try:
                        protect_new_mappings()
                    finally:
                        set_lock("off")
                    continue
                if not state["protected"]:
                    set_lock("on")
                    try:
                        bar0 = find_bar0()
                        if bar0 is not None:
                            protect_bar0(bar0)
                            for b in list(mmap_bps):
                                b.delete()
                            mmap_bps = []
                    finally:
                        set_lock("off")
                    continue
            try:
                signo = int(gdb.parse_and_eval("$_siginfo.si_signo"))
            except Exception:
                signo = None
            if signo != 11:
                exit_reason = "stop_signal_%r" % (signo,)
                break
            try:
                fault = int(gdb.parse_and_eval("$_siginfo._sifields._sigfault.si_addr"))
            except Exception as e:
                exit_reason = "no_fault_addr: %r" % (e,)
                break
            page = None
            for p in state["pages"]:
                if p <= fault < p + 4096:
                    page = p
                    break
            if page is None and FULL_MAP and IN_CREATE_PHASE:
                set_lock("on")
                try:
                    pc = int(gdb.parse_and_eval("$pc")) & 0xFFFFFFFFFFFFFFFF
                    try:
                        insn = bytes(gdb.selected_inferior().read_memory(pc, 16)).hex()
                    except Exception as e:
                        insn = ""
                        state["bar_errors"].append("insn read: %s" % e)
                    before = read_regs()
                    handle_full_page_fault(fault, pc, insn, before)
                finally:
                    set_lock("off")
                continue
            if page is None:
                exit_reason = "sigsegv_outside_watched_pages fault=0x%x" % fault
                break
            set_lock("on")
            try:
                pc = int(gdb.parse_and_eval("$pc")) & 0xFFFFFFFFFFFFFFFF
                try:
                    insn = bytes(gdb.selected_inferior().read_memory(pc, 16)).hex()
                except Exception as e:
                    insn = ""
                    state["bar_errors"].append("insn read: %s" % e)
                before = read_regs()
                rc = ext_mprotect(page, 3)
                if rc != 0:
                    raise RuntimeError("mprotect enable page 0x%x rc=%d" % (page, rc))
                try:
                    gdb.execute("stepi")
                finally:
                    rc2 = ext_mprotect(page, 0)
                    if rc2 != 0:
                        raise RuntimeError("mprotect disable page 0x%x rc=%d" % (page, rc2))
                after = read_regs()
                th = gdb.selected_thread()
                seq = state["bar_accesses"] + 1
                state["bar_accesses"] = seq
                rec = {
                    "seq": seq, "t_ns": time.time_ns(), "pid": PID,
                    "tid": th.ptid[1] if th is not None else None,
                    "thread_num": th.num if th is not None else None,
                    "pc": "0x%x" % pc, "fault_addr": "0x%x" % fault,
                    "bar_offset": "0x%x" % (fault - state["bar_base"]),
                    "page": "0x%x" % page, "insn": insn,
                    "regs_before": before, "regs_after": after,
                }
                with open(bar_log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                boff = fault - state["bar_base"]
                if 0 <= boff < 0x400000:
                    dec = decode_bar_access(pc, rec["insn"], before, after, fault, state["bar_base"], page=page)
                    if dec:
                        if FULL_MAP:
                            note_watch_page(page, dec, rec)
                        mev = recv_meta_event(dec["page_offset"], dec["width"], dec["direction"], dec["value"])
                        if mev:
                            field, idx, val = mev
                            reason = "%s_r%d" % (field, idx)
                            snap = take_snapshot(reason, "recv_" + reason,
                                                 {"bar_seq": seq, "pc": rec["pc"],
                                                  "offset": hex(dec["page_offset"]),
                                                  "field": field, "recv_idx": idx,
                                                  "value": dec["value"], "dir": dec["direction"]})
                            ev = {"t_ns": rec["t_ns"], "bar_seq": seq, "recv_idx": idx,
                                  "field": field, "offset": hex(dec["page_offset"]),
                                  "width": dec["width"], "direction": dec["direction"],
                                  "value": dec["value"], "pc": rec["pc"],
                                  "snapshot_seq": snap.get("seq") if snap else None}
                            write_recv_event(ev)
            finally:
                set_lock("off")
    except KeyboardInterrupt:
        exit_reason = "runner_sigint"
    except BaseException as e:
        exit_reason = "exception: %r" % (e,)
        state["bar_errors"].append(exit_reason)
    finally:
        try:
            for b in mmap_bps:
                b.delete()
        except Exception:
            pass
        try:
            snap = take_snapshot("end", "run_end", {"reason": exit_reason})
            state["end_snapshot"] = snap.get("seq") if snap else None
        except Exception as e:
            state["bar_errors"].append("end snapshot: %s" % e)
        try:
            set_lock("on")
            restored = []
            if FULL_MAP:
                for r in PAGE_RANGES:
                    try:
                        rc = ext_mprotect_range(r["lo"], r["hi"] - r["lo"], 3)
                        restored.append({"range": "0x%x..0x%x" % (r["lo"], r["hi"]),
                                         "kind": r["kind"], "rc": rc})
                        if rc != 0:
                            state["bar_errors"].append("restore range 0x%x..0x%x rc=%d" % (r["lo"], r["hi"], rc))
                    except Exception as e:
                        restored.append({"range": "0x%x..0x%x" % (r["lo"], r["hi"]),
                                         "error": str(e)})
                        state["bar_errors"].append("restore range: %s" % e)
            else:
                for page in state["protected"]:
                    try:
                        rc = ext_mprotect(page, 3)
                        restored.append({"page": "0x%x" % page, "rc": rc})
                        if rc != 0:
                            state["bar_errors"].append("restore page 0x%x rc=%d" % (page, rc))
                    except Exception as e:
                        restored.append({"page": "0x%x" % page, "error": str(e)})
                        state["bar_errors"].append("restore page: %s" % e)
            state["cleanup"] = {
                "exit_reason": exit_reason,
                "restored": restored,
                "all_restored": all(x.get("rc") == 0 for x in restored),
                "bar_base": hex(state["bar_base"]) if state["bar_base"] else None,
                "pages": [hex(p) for p in state["pages"]],
                "bar_accesses": state["bar_accesses"],
                "ioctl_hits": state["ioctl_hits"],
                "dma_dumps": state["dma_dumps"],
                "errors": state["bar_errors"],
                "finished_ns": time.time_ns(),
            }
            write_json(os.path.join(OUT, "gdb_cleanup.json"), state["cleanup"])
        except BaseException as e:
            try:
                write_json(os.path.join(OUT, "gdb_cleanup.json"),
                           {"exit_reason": exit_reason, "cleanup_error": repr(e),
                            "errors": state["bar_errors"]})
            except Exception:
                pass
        try:
            gdb.execute("detach")
        except Exception:
            pass

main()
