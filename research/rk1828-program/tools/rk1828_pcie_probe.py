#!/usr/bin/env python3
"""Minimal pcie-rkep probe: the first steps of a self-written loader.

Contract source: /usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h (dkms 3.3.1).  ioctl numbers are
computed with the standard _IOC encoding and cross-checked in --check against the values a
compiled header dump prints (2026-12-11).

Stages:
  1  open, REQUEST_VIRTUAL_ID, RELEASE_VIRTUAL_ID
  2  allocate 4 KiB, mmap it, write a magic, read it back, free
  3  SET_MMAP_RESOURCE(BAR) + mmap, read a few words (read-only)
  4  read-only DMA: pull `size` bytes from --bus into a host buffer we own

Device access notes:
  * /dev/pcie-rkep-* is root-only by default (crw------- root root);
  * this harness sandbox blocks ioctl on device fds, so the run needs wider sandbox access.
"""
import argparse
import ctypes
import fcntl
import mmap
import os
import struct
import sys

IOC_NONE, IOC_WRITE, IOC_READ = 0, 1, 2
PCIE_BASE = ord('P')


def ioc(direction, nr, size):
    return (direction << 30) | (size << 16) | (PCIE_BASE << 8) | nr


REQUEST_VIRTUAL_ID = ioc(IOC_READ, 0x10, 4)
RELEASE_VIRTUAL_ID = ioc(IOC_WRITE, 0x11, 4)
CONTINUOUS_ALLOC = ioc(IOC_READ | IOC_WRITE, 0x30, 16)
CONTINUOUS_FREE = ioc(IOC_WRITE, 0x31, 16)
SET_MMAP_CONT_BUF = ioc(IOC_WRITE, 0x32, 16)
SET_MMAP_RESOURCE = ioc(IOC_WRITE, 0x06, 4)
DMA_XFER_BLOCK = ioc(IOC_WRITE, 0x20, 32)

EXPECTED = {"REQUEST_VIRTUAL_ID": 0x80045010, "RELEASE_VIRTUAL_ID": 0x40045011,
            "CONTINUOUS_ALLOC": 0xC0105030, "CONTINUOUS_FREE": 0x40105031,
            "SET_MMAP_CONT_BUF": 0x40105032, "SET_MMAP_RESOURCE": 0x40045006,
            "DMA_XFER_BLOCK": 0x40205020}
MMAP_RESOURCE_BAR2 = 2


def eprint(*a):
    print(*a, file=sys.stderr)


def check_numbers():
    pairs = [("REQUEST_VIRTUAL_ID", REQUEST_VIRTUAL_ID), ("RELEASE_VIRTUAL_ID", RELEASE_VIRTUAL_ID),
             ("CONTINUOUS_ALLOC", CONTINUOUS_ALLOC), ("CONTINUOUS_FREE", CONTINUOUS_FREE),
             ("SET_MMAP_CONT_BUF", SET_MMAP_CONT_BUF), ("SET_MMAP_RESOURCE", SET_MMAP_RESOURCE),
             ("DMA_XFER_BLOCK", DMA_XFER_BLOCK)]
    bad = [(k, v, EXPECTED[k]) for k, v in pairs if v != EXPECTED[k]]
    if bad:
        eprint("ioctl number mismatch: %s" % bad)
        return False
    print("ioctl numbers match the compiled header dump")
    return True


def open_device(path, rdonly=False):
    flags = os.O_RDONLY if rdonly else os.O_RDWR
    try:
        return os.open(path, flags)
    except OSError as e:
        eprint("cannot open %s: %s (errno %d)" % (path, e.strerror, e.errno))
        eprint("hint: node is root-only by default; and this sandbox blocks device ioctl")
        raise SystemExit(3)


def alloc_buffer(fd, size):
    param = ctypes.create_string_buffer(struct.pack("<QI", 0, size), 16)
    fcntl.ioctl(fd, CONTINUOUS_ALLOC, param, True)
    dma_addr, got = struct.unpack("<QI", param.raw[:12])
    fcntl.ioctl(fd, SET_MMAP_CONT_BUF,
                ctypes.create_string_buffer(struct.pack("<QI", dma_addr, got), 16), True)
    mem = mmap.mmap(fd, got, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return dma_addr, got, mem


def free_buffer(fd, dma_addr, size):
    fcntl.ioctl(fd, CONTINUOUS_FREE,
                ctypes.create_string_buffer(struct.pack("<QI", dma_addr, size), 16), True)


def dma_xfer(fd, wr, bus_paddr, local_paddr, size, chn=0, vir_id=0):
    req = struct.pack("<HBBIQQI4x", vir_id, chn, wr, 0, bus_paddr, local_paddr, size)
    buf = ctypes.create_string_buffer(req, 32)
    fcntl.ioctl(fd, DMA_XFER_BLOCK, buf, True)
    return struct.unpack("<HBBIQQI4x", buf.raw[:32])


def stage1(fd):
    buf = ctypes.create_string_buffer(4)
    fcntl.ioctl(fd, REQUEST_VIRTUAL_ID, buf, True)
    vir_id = struct.unpack("<i", buf.raw[:4])[0]
    print("REQUEST_VIRTUAL_ID -> %d" % vir_id)
    fcntl.ioctl(fd, RELEASE_VIRTUAL_ID,
                ctypes.create_string_buffer(struct.pack("<i", vir_id), 4), True)
    print("RELEASE_VIRTUAL_ID ok")
    return 0


def stage2(fd, size):
    dma_addr, got, mem = alloc_buffer(fd, size)
    print("ALLOC -> dma_addr=0x%x size=%d" % (dma_addr, got))
    magic = b"RKEP-PROBE-1234"
    mem[0:len(magic)] = magic
    back = bytes(mem[0:len(magic)])
    print("write/read back: %r  %s" % (back, "ok" if back == magic else "MISMATCH"))
    mem.close()
    free_buffer(fd, dma_addr, got)
    print("FREE ok")
    return 0 if back == magic else 1


def stage3(fd, bar_enum, words):
    fcntl.ioctl(fd, SET_MMAP_RESOURCE,
                ctypes.create_string_buffer(struct.pack("<i", bar_enum), 4), True)
    mem = mmap.mmap(fd, 64 * 1024 * 1024, mmap.MAP_SHARED, mmap.PROT_READ)
    vals = [struct.unpack_from("<I", mem, 4 * i)[0] for i in range(words)]
    print("BAR%d first %d words: %s" % (bar_enum, words, ["0x%08x" % v for v in vals]))
    mem.close()
    return 0


def stage4(fd, size, bus_addr):
    """Read-only DMA: pull size bytes from a remote address into a buffer we own."""
    h_addr, h_sz, h_mem = alloc_buffer(fd, size)
    print("host buffer dma_addr=0x%x size=%d" % (h_addr, size))
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 0, bus_addr, h_addr, size)
    data = bytes(h_mem[0:size])
    nz = sum(1 for b in data if b)
    words = [struct.unpack_from("<I", data, 4 * i)[0] for i in range(min(8, size // 4))]
    print("from-bus 0x%x -> host: %d/%d bytes non-zero" % (bus_addr, nz, size))
    print("first words: %s" % ["0x%08x" % w for w in words])
    h_mem.close()
    free_buffer(fd, h_addr, h_sz)
    return 0


def stage5(fd, size):
    """Write-path check with both endpoints being buffers we own (zero risk)."""
    a_addr, a_sz, a_mem = alloc_buffer(fd, size)
    b_addr, b_sz, b_mem = alloc_buffer(fd, size)
    print("A dma_addr=0x%x  B dma_addr=0x%x  size=%d" % (a_addr, b_addr, size))
    magic = bytes(range(0x41, 0x41 + 32))
    a_mem[0:len(magic)] = magic
    b_mem[0:len(magic)] = bytes(len(magic))
    dma_xfer(fd, 1, b_addr, a_addr, size)
    got = bytes(b_mem[0:len(magic)])
    moved = got == magic
    print("wr=1 (local A -> bus B): %s" % ("ok" if moved else "no data moved (%r)" % got[:8]))
    a_mem[0:len(magic)] = bytes(len(magic))
    b_mem[0:len(magic)] = magic
    dma_xfer(fd, 0, b_addr, a_addr, size)
    back = bytes(a_mem[0:len(magic)])
    print("wr=0 (bus B -> local A): %s" % ("ok" if back == magic else "no data moved (%r)" % back[:8]))
    a_mem.close(); b_mem.close()
    free_buffer(fd, b_addr, b_sz); free_buffer(fd, a_addr, a_sz)
    return 0

def stage6(fd, size, bus_addr):
    """Write path, content-neutral: read a card region, write the same bytes back, read again."""
    h_addr, h_sz, h_mem = alloc_buffer(fd, size)
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 0, bus_addr, h_addr, size)
    before = bytes(h_mem[0:size])
    print("read 0x%x -> %d/%d non-zero" % (bus_addr, sum(1 for x in before if x), size))
    dma_xfer(fd, 1, bus_addr, h_addr, size)
    print("write-back of the same %d bytes: ok" % size)
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 0, bus_addr, h_addr, size)
    after = bytes(h_mem[0:size])
    same = before == after
    print("re-read identical: %s" % same)
    h_mem.close()
    free_buffer(fd, h_addr, h_sz)
    return 0 if same else 1

def stage7(fd, start, length, chunk):
    """Read-only survey: report which chunks of a card-side range hold data."""
    h_addr, h_sz, h_mem = alloc_buffer(fd, chunk)
    n = length // chunk
    marks = []
    nzmap = []
    for k in range(n):
        addr = start + k * chunk
        h_mem[0:chunk] = bytes(chunk)
        try:
            dma_xfer(fd, 0, addr, h_addr, chunk)
        except OSError as e:
            marks.append("?" )
            print("chunk %3d @ 0x%x: ioctl failed (%s)" % (k, addr, e.strerror))
            continue
        data = bytes(h_mem[0:chunk])
        nz = sum(1 for x in data if x)
        ratio = nz / chunk
        marks.append("." if nz == 0 else ("#" if ratio > 0.9 else str(min(9, int(ratio * 10))))); nzmap.append(nz)
    h_mem.close()
    free_buffer(fd, h_addr, h_sz)
    print("NZMAP " + " ".join("%d:%d" % (k, v) for k, v in enumerate(nzmap)))
    print("survey 0x%x .. 0x%x (%d chunks of %d B)" % (start, start + length, n, chunk))
    for i in range(0, n, 64):
        print("  0x%09x  %s" % (start + i * chunk, "".join(marks[i:i + 64])))
    return 0

def stage8(fd, big):
    """Learn where the driver places buffers: user-mem window (ioctl 0x4) and a large alloc."""
    GET_USER_MEM_ADDR = ioc(IOC_READ, 0x04, 8)
    buf = ctypes.create_string_buffer(8)
    try:
        fcntl.ioctl(fd, GET_USER_MEM_ADDR, buf, True)
        phys = struct.unpack("<Q", buf.raw[:8])[0]
        print("USER_MEM physical address: 0x%x" % phys)
    except OSError as e:
        print("USER_MEM query failed: %s" % e.strerror)
    for size in (4096, big):
        try:
            dma_addr, got, mem = alloc_buffer(fd, size)
            mem.close()
            free_buffer(fd, dma_addr, got)
            print("ALLOC %8d B -> dma_addr=0x%x" % (got, dma_addr))
        except OSError as e:
            print("ALLOC %8d B failed: %s" % (size, e.strerror))
    return 0

def stage9(fd, size, bus_addr):
    """Write test on a region we first verify is all zero, then restore it."""
    h_addr, h_sz, h_mem = alloc_buffer(fd, size)
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 0, bus_addr, h_addr, size)
    before = bytes(h_mem[0:size])
    if sum(1 for x in before if x):
        print("refusing: 0x%x is not all zero (%d/%d non-zero)" %
              (bus_addr, sum(1 for x in before if x), size))
        h_mem.close(); free_buffer(fd, h_addr, h_sz)
        return 2
    print("0x%x is all zero (%d bytes)" % (bus_addr, size))
    magic = b"RKEP-OWNER-0001"
    h_mem[0:len(magic)] = magic
    dma_xfer(fd, 1, bus_addr, h_addr, size)
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 0, bus_addr, h_addr, size)
    back = bytes(h_mem[0:len(magic)])
    print("write then read back: %s" % ("ok" if back == magic else "MISMATCH %r" % back))
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 1, bus_addr, h_addr, size)
    h_mem[0:size] = bytes(size)
    dma_xfer(fd, 0, bus_addr, h_addr, size)
    restored = sum(1 for x in bytes(h_mem[0:size]) if x) == 0
    print("restore to zero: %s" % restored)
    h_mem.close(); free_buffer(fd, h_addr, h_sz)
    return 0 if back == magic and restored else 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="/dev/pcie-rkep-0000:02:00.0")
    ap.add_argument("--stage", type=int, choices=(1, 2, 3, 4, 5, 6, 7, 8, 9), required=True)
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--bar", type=int, default=MMAP_RESOURCE_BAR2)
    ap.add_argument("--words", type=int, default=8)
    ap.add_argument("--scan-start", default="0x4007d1000")
    ap.add_argument("--scan-len", default="0x600000")
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--big", type=int, default=6291456)
    ap.add_argument("--bus", default="0x4007d1000", help="remote address for the stage-4 read")
    ap.add_argument("--rdonly", action="store_true", help="open O_RDONLY (stages 1 and 3)")
    ap.add_argument("--check", action="store_true", help="verify the ioctl numbers only")
    a = ap.parse_args()

    if not check_numbers():
        return 1
    if a.check:
        return 0

    fd = open_device(a.device, a.rdonly)
    try:
        if a.stage == 1:
            return stage1(fd)
        if a.stage == 2:
            return stage2(fd, a.size)
        if a.stage == 3:
            return stage3(fd, a.bar, a.words)
        if a.stage == 4:
            return stage4(fd, a.size, int(a.bus, 0))
        if a.stage == 5:
            return stage5(fd, a.size)
        if a.stage == 6:
            return stage6(fd, a.size, int(a.bus, 0))
        if a.stage == 7:
            return stage7(fd, int(a.scan_start, 0), int(a.scan_len, 0), a.chunk)
        if a.stage == 8:
            return stage8(fd, a.big)
        return stage9(fd, a.size, int(a.bus, 0))
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
