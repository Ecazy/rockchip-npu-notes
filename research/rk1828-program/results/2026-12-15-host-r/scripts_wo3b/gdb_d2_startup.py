"""GDB Python tracer for WO-3c Stage D2 cold-boot `pcie_upgrade_tool` firmware download.

Hooks unstripped symbols in `/usr/bin/pcie_upgrade_tool` (or symbol names in offline smoke test):
  - `__ioctl` (default `*0x47e950`): logs all `P`-magic ioctl calls (input & output buffers)
  - `cc_cmp_pcie_set_fw_info` (default `*0x41153c`): logs & saves every BAR0 MMIO write (`471`,
    `472`, and 64-byte `"RK"` / `"BL"` request packets at `BAR0 + 0x7ffc0`)
  - `cc_cmp_pcie_get_boot_state` (default `*0x4114ec`): logs every BAR0 status/ACK poll
    (deduplicating consecutive identical reads while preserving exact counts and transitions)
  - `cc_cmp_pcie_boot_run` (default `*0x41146c`): logs `BAR0 + 0x400 <- 0x524b4501` if invoked
  - `cc_cmp_pcie_start_dma` (default `*0x413e3d`): logs & saves every DMA transfer payload
    (`idb`, `gpt`, `subsoc_os`, `node2_os`, `node4_os`) with SHA256, `local_paddr`, `bus_paddr`, `size`.

Every breakpoint `stop()` catches all exceptions and returns `False` so a tracer bug can NEVER
halt `pcie_upgrade_tool` mid-download.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from pathlib import Path

import gdb  # type: ignore[import-not-found]

OUT = Path(os.environ["D2_GDB_OUTDIR"]).resolve()
USE_SYMBOL_NAMES = os.environ.get("D2_GDB_USE_SYMBOLS", "0") == "1"
(OUT / "bar").mkdir(parents=True, exist_ok=True)
(OUT / "dma").mkdir(parents=True, exist_ok=True)

ioctl_f = open(OUT / "d2_ioctl.jsonl", "w", encoding="utf-8")
bar_f = open(OUT / "d2_bar.jsonl", "w", encoding="utf-8")
dma_f = open(OUT / "d2_dma.jsonl", "w", encoding="utf-8")

seq_counter = 0
bar_write_idx = 0
dma_idx = 0
trace_errors: list[str] = []
last_poll: dict | None = None


def next_seq() -> int:
    global seq_counter
    seq_counter += 1
    return seq_counter


def flush_last_poll() -> None:
    global last_poll
    if last_poll is not None:
        bar_f.write(json.dumps(last_poll) + "\n")
        bar_f.flush()
        last_poll = None


def read_mem(addr: int, size: int) -> bytes:
    assert isinstance(addr, int), f"addr must be int, got {type(addr)!r}"
    inf = gdb.selected_inferior()
    return bytes(inf.read_memory(addr, size))


def reg_u64(name: str) -> int:
    val = int(gdb.parse_and_eval(f"(unsigned long long)${name}"))
    return val & 0xFFFFFFFFFFFFFFFF


def bp_spec(sym: str, addr_spec: str) -> str:
    return sym if USE_SYMBOL_NAMES else addr_spec


class IoctlFinishBP(gdb.FinishBreakpoint):
    def __init__(self, frame, meta: dict, arg_addr: int) -> None:
        super().__init__(frame, internal=True)
        self.meta = meta
        self.arg_addr = arg_addr

    def stop(self) -> bool:
        try:
            ret = struct.unpack("<q", struct.pack("<Q", reg_u64("rax")))[0]
            raw_out = ""
            if self.meta["size"] > 0 and self.arg_addr != 0:
                try:
                    raw_out = read_mem(self.arg_addr, self.meta["size"]).hex()
                except gdb.error:
                    raw_out = ""
            rec = {
                **self.meta,
                "ret": ret,
                "raw_out": raw_out,
            }
            ioctl_f.write(json.dumps(rec) + "\n")
            ioctl_f.flush()
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"IoctlFinishBP: {exc!r}")
        return False


class IoctlBP(gdb.Breakpoint):
    def __init__(self) -> None:
        super().__init__(bp_spec("mock_ioctl", "*0x47e950"), internal=True)

    def stop(self) -> bool:
        try:
            flush_last_poll()
            fd = reg_u64("rdi") & 0xFFFFFFFF
            cmd = reg_u64("rsi") & 0xFFFFFFFF
            arg = reg_u64("rdx")
            sz = (cmd >> 16) & 0x3FFF
            if ((cmd >> 24) & 0xFF) == ord("P") or (cmd & 0xFF00) == (ord("P") << 8):
                raw_in = ""
                if sz > 0 and arg != 0:
                    try:
                        raw_in = read_mem(arg, sz).hex()
                    except gdb.error:
                        raw_in = ""
                meta = {
                    "seq": next_seq(),
                    "t_ns": time.time_ns(),
                    "fd": fd,
                    "cmd": f"0x{cmd:08x}",
                    "size": sz,
                    "arg": f"0x{arg:x}",
                    "raw_in": raw_in,
                }
                try:
                    IoctlFinishBP(gdb.newest_frame(), meta, arg)
                except ValueError:
                    ioctl_f.write(json.dumps(meta) + "\n")
                    ioctl_f.flush()
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"IoctlBP: {exc!r}")
        return False


class SetFwInfoBP(gdb.Breakpoint):
    def __init__(self) -> None:
        super().__init__(bp_spec("cc_cmp_pcie_set_fw_info", "*0x41153c"), internal=True)

    def stop(self) -> bool:
        global bar_write_idx
        try:
            flush_last_poll()
            handle = reg_u64("rdi")
            buf_va = reg_u64("rsi")
            offset = reg_u64("rdx") & 0xFFFFFFFF
            size = reg_u64("rcx") & 0xFFFFFFFF
            bar0_reserved = struct.unpack("<I", read_mem(handle + 0x58, 4))[0] if handle else 0
            data = read_mem(buf_va, size) if (buf_va and size) else b""
            fname = f"bar_write_{bar_write_idx:04d}.bin"
            bar_write_idx += 1
            (OUT / "bar" / fname).write_bytes(data)
            rec = {
                "seq": next_seq(),
                "t_ns": time.time_ns(),
                "op": "set_fw_info_write",
                "offset": f"0x{offset:08x}",
                "bar0_reserved": f"0x{bar0_reserved:08x}",
                "size": size,
                "sha256": hashlib.sha256(data).hexdigest(),
                "file": f"bar/{fname}",
                "head_hex": data[:64].hex(),
            }
            bar_f.write(json.dumps(rec) + "\n")
            bar_f.flush()
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"SetFwInfoBP: {exc!r}")
        return False


class GetBootStateFinishBP(gdb.FinishBreakpoint):
    def __init__(self, frame, offset: int) -> None:
        super().__init__(frame, internal=True)
        self.offset = offset

    def stop(self) -> bool:
        global last_poll
        try:
            val = reg_u64("rax") & 0xFFFFFFFF
            off_hex = f"0x{self.offset:08x}"
            val_hex = f"0x{val:08x}"
            if (
                last_poll is not None
                and last_poll["offset"] == off_hex
                and last_poll["val"] == val_hex
            ):
                last_poll["count"] += 1
                last_poll["last_t_ns"] = time.time_ns()
            else:
                flush_last_poll()
                last_poll = {
                    "seq": next_seq(),
                    "t_ns": time.time_ns(),
                    "last_t_ns": time.time_ns(),
                    "op": "get_boot_state_read",
                    "offset": off_hex,
                    "val": val_hex,
                    "count": 1,
                }
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"GetBootStateFinishBP: {exc!r}")
        return False


class GetBootStateBP(gdb.Breakpoint):
    def __init__(self) -> None:
        super().__init__(bp_spec("cc_cmp_pcie_get_boot_state", "*0x4114ec"), internal=True)

    def stop(self) -> bool:
        try:
            offset = reg_u64("rsi") & 0xFFFFFFFF
            GetBootStateFinishBP(gdb.newest_frame(), offset)
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"GetBootStateBP: {exc!r}")
        return False


class BootRunBP(gdb.Breakpoint):
    def __init__(self) -> None:
        super().__init__(bp_spec("cc_cmp_pcie_boot_run", "*0x41146c"), internal=True)

    def stop(self) -> bool:
        try:
            flush_last_poll()
            rec = {
                "seq": next_seq(),
                "t_ns": time.time_ns(),
                "op": "boot_run_write",
                "offset": "0x00000400",
                "val": "0x524b4501",
            }
            bar_f.write(json.dumps(rec) + "\n")
            bar_f.flush()
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"BootRunBP: {exc!r}")
        return False


class StartDmaBP(gdb.Breakpoint):
    def __init__(self) -> None:
        super().__init__(bp_spec("cc_cmp_pcie_start_dma", "*0x413e3d"), internal=True)

    def stop(self) -> bool:
        global dma_idx
        try:
            flush_last_poll()
            handle = reg_u64("rdi")
            direction = reg_u64("rsi") & 0xFFFFFFFF
            local_paddr = reg_u64("rdx")
            bus_paddr = reg_u64("rcx")
            size = reg_u64("r8") & 0xFFFFFFFF
            chn = reg_u64("r9") & 0xFFFFFFFF
            data = b""
            if direction == 0 and handle and size:
                send_arr = struct.unpack("<Q", read_mem(handle + 0xF8, 8))[0]
                if send_arr:
                    host_va = struct.unpack("<Q", read_mem(send_arr, 8))[0]
                    if host_va:
                        data = read_mem(host_va, size)
            fname = f"dma_{dma_idx:04d}.bin"
            dma_idx += 1
            if data:
                (OUT / "dma" / fname).write_bytes(data)
            rec = {
                "seq": next_seq(),
                "t_ns": time.time_ns(),
                "dir": "RC_TO_EP" if direction == 0 else "EP_TO_RC",
                "chn": chn,
                "local_paddr": f"0x{local_paddr:x}",
                "bus_paddr": f"0x{bus_paddr:x}",
                "size": size,
                "sha256": hashlib.sha256(data).hexdigest() if data else None,
                "file": f"dma/{fname}" if data else None,
            }
            dma_f.write(json.dumps(rec) + "\n")
            dma_f.flush()
        except Exception as exc:  # noqa: BLE001
            trace_errors.append(f"StartDmaBP: {exc!r}")
        return False


gdb.execute("set pagination off")
gdb.execute("set confirm off")
gdb.execute("set detach-on-fork on")
IoctlBP()
SetFwInfoBP()
GetBootStateBP()
BootRunBP()
StartDmaBP()
gdb.execute("run")
flush_last_poll()
ioctl_f.close()
bar_f.close()
dma_f.close()
ev = gdb.parse_and_eval("$_exitcode")
exit_code = int(ev) if ev.type.code != gdb.TYPE_CODE_VOID else 1
(OUT / "d2_gdb_done.json").write_text(
    json.dumps(
        {
            "exit_code": exit_code,
            "seq_total": seq_counter,
            "bar_writes": bar_write_idx,
            "dma_xfers": dma_idx,
            "trace_errors": trace_errors,
        },
        indent=2,
    ),
    encoding="utf-8",
)
gdb.execute(f"quit {exit_code}")
