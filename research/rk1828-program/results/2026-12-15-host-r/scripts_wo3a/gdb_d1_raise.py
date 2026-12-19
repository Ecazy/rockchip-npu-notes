import os
import sys
import json
import time
import struct

import gdb

cfg = json.load(open(os.environ["R_GDB_CONFIG"]))
OUT = cfg["outdir"]
PID = int(cfg["pid"])
IOCTL_PLT = int(cfg["ioctl_plt"], 0)
SCRIPTS = cfg.get("scripts_dir", ".")
sys.path.insert(0, SCRIPTS)
import snapshot_common as SC

DEVICE = "/dev/pcie-rkep-0000:02:00.0"
RAISE_CMD = 0x40045012
SNAP_DIR = os.path.join(OUT, "snapshots")
TMP_DIR = os.path.join(SNAP_DIR, "d1_inferior_tmp")
os.makedirs(TMP_DIR, exist_ok=True)
state = {"triggered": False, "pre_done": False, "t_anchor_ns": None, "errors": [],
         "mapping": None, "pre_snapshot": None, "sig_stops": 0, "cleanup": None}


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def device_entries_runs():
    entries = []
    for ln in open("/proc/%d/maps" % PID):
        parts = ln.split()
        if len(parts) >= 6 and parts[5] == DEVICE:
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            entries.append({"lo": lo, "hi": hi, "size": hi - lo, "perms": parts[1]})
    entries.sort(key=lambda m: m["lo"])
    runs = []
    for m in entries:
        if runs and runs[-1]["hi"] == m["lo"]:
            runs[-1]["hi"] = m["hi"]
            runs[-1]["size"] = runs[-1]["hi"] - runs[-1]["lo"]
            runs[-1]["entries"].append(m)
        else:
            runs.append({"lo": m["lo"], "hi": m["hi"], "size": m["size"],
                         "entries": [m]})
    return entries, runs


def discover_mapping_no_bar4():
    entries, runs = device_entries_runs()

    def subranges_for(size):
        out = []
        for run in runs:
            ents = run["entries"]
            for i in range(len(ents)):
                for j in range(i, len(ents)):
                    lo = ents[i]["lo"]; hi = ents[j]["hi"]
                    if hi - lo == size:
                        out.append(lo)
        return sorted(set(out))

    bar0 = subranges_for(0x400000)
    bar2 = subranges_for(0x4000000)
    one_mb = subranges_for(0x100000)
    if len(bar0) != 1:
        raise RuntimeError("expected one 4MiB BAR0 subrange, got %r" %
                           ([hex(x) for x in bar0],))
    if len(bar2) != 1:
        raise RuntimeError("expected one 64MiB BAR2 subrange, got %r" %
                           ([hex(x) for x in bar2],))
    return {"entries": [{"lo": hex(e["lo"]), "hi": hex(e["hi"]), "size": e["size"]}
                        for e in entries],
            "runs": [{"lo": hex(r["lo"]), "hi": hex(r["hi"]), "size": r["size"]}
                     for r in runs],
            "bar0_base": hex(bar0[0]), "bar2_base": hex(bar2[0]),
            "bar4_base": None, "one_mb_candidates": [hex(x) for x in one_mb]}


def inferior_write_file(va, size, path):
    """Have the target proxy itself write its mapped bytes to path via write()."""
    try:
        if os.path.exists(path):
            os.unlink(path)
    except Exception:
        pass
    # Use the inferior's own address space (bar mapping is VM_IO/PFNMAP; ptrace reads fail,
    # but the owning process's write() syscall can copy from its own BAR mapping).
    gdb.execute('set $snap_fd = (int) open("%s", 577, 0644)' % path, to_string=True)
    fd = int(gdb.parse_and_eval("$snap_fd"))
    if fd < 0:
        raise RuntimeError("inferior open(%s) failed fd=%d" % (path, fd))
    off = 0
    while off < size:
        chunk = size - off
        gdb.execute("set $snap_w = (long) write($snap_fd, (void*)%d, %d)" %
                    (va + off, chunk), to_string=True)
        w = int(gdb.parse_and_eval("$snap_w"))
        if w <= 0:
            raise RuntimeError("inferior write(%s) at +%d failed w=%d" % (path, off, w))
        off += w
    gdb.execute("call (int) close($snap_fd)", to_string=True)
    # fsync through gdb's own root Python process
    ffd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(ffd)
    finally:
        os.close(ffd)


def remote_read_via_inferior(va, size, tag):
    tmp = os.path.join(TMP_DIR, "raw_%s_%d.bin" % (tag, time.time_ns()))
    inferior_write_file(va, size, tmp)
    with open(tmp, "rb") as f:
        data = f.read()
    try:
        os.unlink(tmp)
    except Exception:
        pass
    if len(data) != size:
        raise RuntimeError("short remote read %s: %d/%d" % (tag, len(data), size))
    return data


def take_snapshot(label, reason, mapping, t_anchor_ns=None):
    t0 = time.time_ns()
    gdb.execute("set scheduler-locking on", to_string=True)
    try:
        bar0 = int(mapping["bar0_base"], 16)
        bar2 = int(mapping["bar2_base"], 16)
        contents = {}
        contents["bar0_0x58000"] = remote_read_via_inferior(bar0 + 0x58000, 4096, label + "_bar0_58000")
        contents["bar0_0x59000"] = remote_read_via_inferior(bar0 + 0x59000, 4096, label + "_bar0_59000")
        contents["bar0_0x5a000"] = remote_read_via_inferior(bar0 + 0x5a000, 4096, label + "_bar0_5a000")
        contents["bar2_0x40000_0x58000"] = remote_read_via_inferior(bar2 + 0x40000, 0x18000, label + "_ulog")
        cand_info = []
        if mapping.get("bar4_base"):
            bar4 = int(mapping["bar4_base"], 16)
            contents["bar4_0x2000"] = remote_read_via_inferior(bar4 + 0x2000, 4096, label + "_bar4")
        else:
            bar4 = None
            for base_hex in mapping.get("one_mb_candidates", []):
                base = int(base_hex, 16)
                try:
                    page = remote_read_via_inferior(base + 0x2000, 4096,
                                                    label + "_cand_" + base_hex)
                    val = struct.unpack_from("<I", page, 0x104)[0]
                    cand_info.append({"base": base_hex, "u32_at_0x2104": hex(val)})
                    if val == 0xC0000000 and bar4 is None:
                        bar4 = base
                        contents["bar4_0x2000"] = page
                except Exception as e:
                    cand_info.append({"base": base_hex, "error": repr(e)})
            if bar4 is None:
                raise RuntimeError("could not identify BAR4 among 1MiB mappings: %r" % cand_info)
            mapping["bar4_base"] = hex(bar4)
            mapping["bar4_identification"] = cand_info
        try:
            cfg_bytes = open(SC.DEVICE_CONFIG_PATH, "rb").read(4096)
        except Exception as e:
            cfg_bytes = b""
            state["errors"].append("config read: %r" % (e,))
    finally:
        try:
            gdb.execute("set scheduler-locking off", to_string=True)
        except Exception:
            pass
    t1 = time.time_ns()
    snap = SC.write_snapshot(
        OUT, label, reason, contents, cfg_bytes, t0, t1,
        t_raise_anchor_ns=t_anchor_ns, helper_pid=None,
        extra={"capture": "gdb inferior open/write from vendor proxy mapping",
               "remote_read_note": "VM_IO BAR mapping not readable by ptrace/process_vm_readv; owning proxy wrote its own mapping via injected write() calls"})
    return snap


class RaiseBreakpoint(gdb.Breakpoint):
    def __init__(self):
        super().__init__("*0x%x" % IOCTL_PLT, internal=False)

    def stop(self):
        try:
            rsi = int(gdb.parse_and_eval("$rsi")) & 0xFFFFFFFFFFFFFFFF
        except Exception as e:
            state["errors"].append("parse rsi: %r" % (e,))
            return False
        if rsi != RAISE_CMD:
            return False
        if state["triggered"]:
            return False
        state["triggered"] = True
        # Stop here so main() can snapshot pre-RAISE, then resume natively.
        return True


def main():
    exit_reason = None
    bp = None
    try:
        write_json(os.path.join(OUT, "gdb_ready.json"),
                   {"ready": False, "pid": PID, "mode": "d1"})
        gdb.execute("set pagination off")
        gdb.execute("set confirm off")
        gdb.execute("set debuginfod enabled off")
        gdb.execute("handle SIGWINCH stop print nopass")
        bp = RaiseBreakpoint()
        write_json(os.path.join(OUT, "gdb_ready.json"),
                   {"ready": True, "pid": PID, "mode": "d1",
                    "ioctl_plt": hex(IOCTL_PLT),
                    "breakpoint": "ioctl@plt:RAISE_CMD_filter",
                    "timed_snapshot_trigger": "SIGUSR1 stop (no breakpoint)",
                    "page_traps": False})
        while True:
            try:
                gdb.execute("continue")
            except KeyboardInterrupt:
                exit_reason = "orchestrator_sigint"
                break
            if state["triggered"] and not state["pre_done"]:
                try:
                    mapping = discover_mapping_no_bar4()
                    snap = take_snapshot("pre_raise",
                                         "vendor proxy RAISE ioctl breakpoint (pre-RAISE)",
                                         mapping, t_anchor_ns=None)
                    state["pre_snapshot"] = snap
                    state["mapping"] = mapping
                    write_json(os.path.join(OUT, "d1_mapping.json"), mapping)
                    t_anchor = time.time_ns()
                    state["t_anchor_ns"] = t_anchor
                    th = gdb.selected_thread()
                    trigger = {
                        "pid": PID, "t_anchor_ns": t_anchor,
                        "raise_cmd": hex(RAISE_CMD),
                        "tid": th.ptid[1] if th is not None else None,
                        "mapping": mapping, "pre_snapshot": snap,
                        "breakpoint_pc": hex(IOCTL_PLT),
                    }
                    write_json(os.path.join(OUT, "raise_trigger.json"), trigger)
                    print("D1_RAISE_PRE_SNAPSHOT_DONE t_anchor_ns=%d" % t_anchor, flush=True)
                except Exception as e:
                    state["errors"].append("pre snapshot: %r" % (e,))
                    try:
                        write_json(os.path.join(OUT, "d1_errors.json"),
                                   {"errors": state["errors"]})
                    except Exception:
                        pass
                    exit_reason = "pre_snapshot_error: %r" % (e,)
                    break
                state["pre_done"] = True
                try:
                    bp.enabled = False
                except Exception:
                    pass
                # continue loop -> resumes RAISE ioctl natively
                continue
            try:
                signo = int(gdb.parse_and_eval("$_siginfo.si_signo"))
            except Exception:
                signo = None
            if signo == 28:  # SIGWINCH: orchestrator requests a timed snapshot
                state["sig_stops"] += 1
                try:
                    reqp = os.path.join(OUT, "snapshot_request.json")
                    req = json.load(open(reqp))
                    label = req["label"]; reason = req.get("reason", "timed vendor snapshot")
                    if label not in ("raise_plus_50ms", "raise_plus_3s"):
                        raise RuntimeError("unexpected snapshot label %r" % label)
                    snap = take_snapshot(label, reason, state["mapping"],
                                         t_anchor_ns=state["t_anchor_ns"])
                    write_json(os.path.join(OUT, "snapshot_ack_%s.json" % label),
                               {"label": label, "snapshot": snap,
                                "t_done_ns": time.time_ns()})
                    print("D1_TIMED_SNAPSHOT_DONE %s" % label, flush=True)
                except Exception as e:
                    state["errors"].append("timed snapshot: %r" % (e,))
                    try:
                        write_json(os.path.join(OUT, "d1_errors.json"),
                                   {"errors": state["errors"]})
                    except Exception:
                        pass
                # continue loop -> resume after SIGWINCH (nopass drops signal)
                continue
            exit_reason = "stop_signal_%r" % (signo,)
            break
    except KeyboardInterrupt:
        exit_reason = "orchestrator_sigint"
    except BaseException as e:
        exit_reason = "exception: %r" % (e,)
        state["errors"].append(exit_reason)
    finally:
        state["cleanup"] = {"exit_reason": exit_reason, "errors": state["errors"],
                            "triggered": state["triggered"], "pre_done": state["pre_done"],
                            "t_anchor_ns": state["t_anchor_ns"],
                            "sig_stops": state["sig_stops"],
                            "finished_ns": time.time_ns()}
        try:
            write_json(os.path.join(OUT, "gdb_cleanup.json"), state["cleanup"])
        except Exception:
            pass
        try:
            gdb.execute("detach")
        except Exception:
            pass


main()
