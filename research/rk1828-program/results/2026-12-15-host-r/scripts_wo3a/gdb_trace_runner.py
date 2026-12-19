import os
import json
import time
import struct
import subprocess

import gdb

cfg = json.load(open(os.environ["R_GDB_CONFIG"]))
OUT = cfg["outdir"]
PID = int(cfg["pid"])
MODE = cfg.get("mode", "d2")
SERVICE = cfg.get("service", "rknn3.service")
WATCH_OFFSETS = [0x58000, 0x59000, 0x5A000]
os.makedirs(os.path.join(OUT, "dma"), exist_ok=True)
os.makedirs(os.path.join(OUT, "bar"), exist_ok=True)

state = {
    "pid": PID, "mode": MODE, "bar_base": None, "pages": [], "protected": [],
    "ioctl_hits": 0, "dma_dumps": 0, "bar_accesses": 0, "bar_errors": [],
    "cleanup": None, "started_ns": time.time_ns(), "signal_gate_seen": False,
    "protected_ns": None,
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
                out.append({"lo": lo, "hi": hi, "perms": parts[1], "path": parts[5]})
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


def parse_dma(raw):
    if len(raw) < 32:
        return None
    vir_id, chn, wr, flag, bus, local, size = struct.unpack_from("<HBBIQQI", raw, 0)
    return {"vir_id": vir_id, "chn": chn, "wr": wr, "flag": flag,
            "bus_paddr": bus, "local_paddr": local, "size": size}


def dump_payload_from_vamap(tag, local_paddr, size):
    import hashlib
    vm_path = os.path.join(OUT, "buffer_va_map.json")
    try:
        vm = json.load(open(vm_path))
    except Exception as e:
        return {"error": "va map unavailable: %s" % e}
    va = None
    for kind in ("send", "recv"):
        for s in vm.get(kind, []):
            if int(s["dma_addr"], 16) == local_paddr:
                va = int(s["va"])
                break
        if va is not None:
            break
    if va is None:
        return {"error": "no VA mapping for local_paddr=0x%x" % local_paddr}
    try:
        data = bytes(gdb.selected_inferior().read_memory(va, size))
    except Exception as e:
        return {"error": "read_memory va=0x%x size=%d: %s" % (va, size, e)}
    fn = os.path.join(OUT, "dma", "%s.bin" % tag)
    with open(fn, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    return {"va": va, "path": os.path.relpath(fn, OUT), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "head32": data[:32].hex()}


class IoctlBreakpoint(gdb.Breakpoint):
    def __init__(self):
        # libc exported ioctl; Python fcntl.ioctl calls this wrapper.
        super().__init__("ioctl", internal=False)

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
                read_err = None
            except Exception as e:
                raw = b""
                read_err = str(e)
            rec = {"seq": seq, "t_ns": ts, "pid": PID, "tid": tid,
                   "fd": rdi, "cmd": "0x%x" % rsi, "arg": "0x%x" % rdx,
                   "size": size, "raw": raw.hex(), "read_error": read_err}
            if rsi == 0x40205020 and len(raw) == 32:
                d = parse_dma(raw)
                rec["dma"] = d
                if d["wr"] == 1:
                    rec["payload"] = dump_payload_from_vamap("dma_%03d" % seq, d["local_paddr"], d["size"])
                    state["dma_dumps"] += 1
                else:
                    rec["note"] = "wr=0 (destination snapshot pending)"
            with open(os.path.join(OUT, "gdb_ioctl.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
        except Exception as e:
            state["bar_errors"].append("ioctl bp: %s" % e)
        return False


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
    state["protected_ns"] = time.time_ns()
    write_json(os.path.join(OUT, "gdb_bar_state.json"), {
        "bar_base": hex(bar0), "pages": [hex(p) for p in state["pages"]],
        "watched_offsets": [hex(o) for o in WATCH_OFFSETS],
        "protected_ns": state["protected_ns"],
    })


def main():
    global state
    exit_reason = None
    try:
        write_json(os.path.join(OUT, "gdb_ready.json"), {"ready": False, "pid": PID})
        gdb.execute("set pagination off")
        gdb.execute("set confirm off")
        gdb.execute("set debuginfod enabled off")
        gdb.execute("set follow-fork-mode parent")
        gdb.execute("set detach-on-fork on")
        gdb.execute("handle SIGSEGV stop print nopass")
        gdb.execute("handle SIGUSR1 stop print nopass")
        set_lock("on")
        IoctlBreakpoint()
        write_json(os.path.join(OUT, "gdb_ready.json"), {
            "ready": True, "pid": PID, "mode": MODE,
            "bar_base": None, "pages": [], "ioctl_breakpoint": "ioctl",
            "signal_gate": "SIGUSR1", "protected_ns": None,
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
            try:
                signo = int(gdb.parse_and_eval("$_siginfo.si_signo"))
            except Exception as e:
                signo = None
            if signo == 10:  # SIGUSR1 explicit protection gate from runner v5
                state["signal_gate_seen"] = True
                set_lock("on")
                try:
                    if not state["protected"]:
                        bar0 = find_bar0()
                        if bar0 is None:
                            raise RuntimeError("signal gate: BAR0 4MiB run not found")
                        protect_bar0(bar0)
                        write_json(os.path.join(OUT, "gdb_ready.json"), {
                            "ready": True, "pid": PID, "mode": MODE,
                            "bar_base": hex(bar0),
                            "pages": [hex(p) for p in state["pages"]],
                            "ioctl_breakpoint": "ioctl", "signal_gate": "SIGUSR1",
                            "protected_ns": state["protected_ns"],
                        })
                finally:
                    set_lock("off")
                continue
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
            finally:
                set_lock("off")
    except KeyboardInterrupt:
        exit_reason = "runner_sigint"
    except BaseException as e:
        exit_reason = "exception: %r" % (e,)
        state["bar_errors"].append(exit_reason)
    finally:
        try:
            set_lock("on")
            restored = []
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
                "signal_gate_seen": state["signal_gate_seen"],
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
