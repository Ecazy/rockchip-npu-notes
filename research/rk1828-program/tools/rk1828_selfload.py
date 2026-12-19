#!/usr/bin/env python3
"""Self-loader groundwork: dma-heap buffer + pagemap physical addresses, then rkep DMA.

Why: the vendor runtime does not allocate through the rkep driver.  Its buffers come from
/dev/dma_heap/* and the proxy turns them into bus addresses with /proc/self/pagemap
(evidence in specs/pcie-rkep-ioctl.md section 13).  Our rkep CONTINUOUS_BUFFER_ALLOC gives
addresses outside the card-reachable window (0xffxxxxxx), which is why to-bus rejected them.

This tool reproduces the vendor half: allocate from a dma-heap, translate to physical pages,
report whether they fall inside the card window (0x4_00000000 .. 0x4_ffffffff), and then
exercise rkep DMA with those addresses.

**needs root** (pagemap PFNs require CAP_SYS_ADMIN; the vendor proxy also runs as root).

Stages
  1  dma-heap alloc + mmap + pagemap -> print physical ranges and window membership
  2  read a card address into the heap buffer (from-bus) and back out
  3  content-neutral write: read card -> heap, write heap back to the same card address, re-read

Usage (as root)
  tools/rk1828_selfload.py --stage 1 --size 65536
  tools/rk1828_selfload.py --stage 2 --size 4096 --bus 0x4007d1000
  tools/rk1828_selfload.py --stage 3 --size 4096 --bus 0x4007d1000
"""
import argparse
import ctypes
import fcntl
import mmap
import os
import struct
import sys

PAGE = 4096
WINDOW_LO, WINDOW_HI = 0x400000000, 0x500000000


def ioc(direction, typ, nr, size):
    return (direction << 30) | (size << 16) | (ord(typ) << 8) | nr


DMA_HEAP_IOCTL_ALLOC = ioc(3, "H", 0x0, 24)          # struct dma_heap_allocation_data
RKEP_REQUEST_VIRTUAL_ID = ioc(2, "P", 0x10, 4)
RKEP_RELEASE_VIRTUAL_ID = ioc(1, "P", 0x11, 4)
RKEP_DMA_XFER_BLOCK = ioc(1, "P", 0x20, 32)


def eprint(*a):
    print(*a, file=sys.stderr)


def heap_alloc(path, size):
    """Allocate `size` bytes from a dma-heap; returns (fd, mmap)."""
    fd = os.open(path, os.O_RDONLY)
    fd_flags = os.O_RDWR | os.O_CLOEXEC   # without O_RDWR the dma-buf fd cannot be mmapped writable
    info = ctypes.create_string_buffer(struct.pack("<QIIQ", size, 0, fd_flags, 0), 24)
    fcntl.ioctl(fd, DMA_HEAP_IOCTL_ALLOC, info, True)
    length, buf_fd = struct.unpack("<QI", info.raw[:12])
    if length < size or buf_fd <= 0:
        raise SystemExit("dma-heap alloc failed (len=%d fd=%d)" % (length, buf_fd))
    mem = mmap.mmap(buf_fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    return fd, buf_fd, mem, length


def touch_pages(mem, size, value=0):
    """Fault every page in so /proc/self/pagemap reports a PFN."""
    for off in range(0, size, PAGE):
        mem[off] = value

def pagemap_physises(mem_addr, size):
    """Translate a user range to physical page numbers via /proc/self/pagemap."""
    pm = os.open("/proc/self/pagemap", os.O_RDONLY)
    pages = []
    try:
        for off in range(0, size, PAGE):
            vpn = (mem_addr + off) // PAGE
            os.lseek(pm, vpn * 8, os.SEEK_SET)
            entry = struct.unpack("<Q", os.read(pm, 8))[0]
            if not (entry & (1 << 63)):
                eprint("  raw entry for va 0x%x = 0x%016x" % (mem_addr + off, entry))
                raise SystemExit("page at offset %d not present" % off)
            pages.append(entry & ((1 << 55) - 1))
    finally:
        os.close(pm)
    return pages


def ranges_of(pages):
    out = []
    start = prev = pages[0]
    for p in pages[1:]:
        if p == prev + 1:
            prev = p
            continue
        out.append((start, prev))
        start = prev = p
    out.append((start, prev))
    return out


def rkep_open(path):
    return os.open(path, os.O_RDWR)


def rkep_vid(fd):
    buf = ctypes.create_string_buffer(4)
    fcntl.ioctl(fd, RKEP_REQUEST_VIRTUAL_ID, buf, True)
    return struct.unpack("<i", buf.raw[:4])[0]


def rkep_xfer(fd, wr, bus_paddr, local_paddr, size, vir_id=0):
    req = struct.pack("<HBBIQQI4x", vir_id, 0, wr, 0, bus_paddr, local_paddr, size)
    fcntl.ioctl(fd, RKEP_DMA_XFER_BLOCK, ctypes.create_string_buffer(req, 32), True)


def stage1(args):
    hfd, bfd, mem, length = heap_alloc(args.heap, args.size)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mem))
    touch_pages(mem, args.size)
    pages = pagemap_physises(addr, args.size)
    print("heap %s: %d bytes, dma-buf fd=%d, user va=0x%x" % (args.heap, length, bfd, addr))
    rs = ranges_of(pages)
    print("physical ranges (%d):" % len(rs))
    inside = 0
    for lo, hi in rs:
        pa = lo * PAGE
        inwin = WINDOW_LO <= pa < WINDOW_HI
        inside += 1 if inwin else 0
        print("  0x%012x .. 0x%012x  %s" % (pa, (hi + 1) * PAGE - 1, "IN window" if inwin else "outside"))
    print("window membership: %d/%d ranges inside [0x%x,0x%x)" % (inside, len(rs), WINDOW_LO, WINDOW_HI))
    mem.close()
    return 0


def _bus_of(pages):
    return pages[0] * PAGE


def stage2(args):
    hfd, bfd, mem, length = heap_alloc(args.heap, args.size)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mem))
    touch_pages(mem, args.size)
    pages = pagemap_physises(addr, args.size)
    if len(ranges_of(pages)) != 1:
        eprint("buffer is not physically contiguous; stage 2 needs one range")
        return 2
    bus = _bus_of(pages)
    fd = rkep_open(args.device)
    vid = rkep_vid(fd)
    print("heap buffer phys=0x%x  vid=%d" % (bus, vid))
    mem[0:args.size] = bytes(args.size)
    rkep_xfer(fd, 0, args.bus, bus, args.size, vid)
    data = bytes(mem[0:args.size])
    print("from-bus 0x%x -> heap: %d/%d non-zero" % (args.bus, sum(1 for x in data if x), args.size))
    print("first words: %s" % ["0x%08x" % struct.unpack_from("<I", data, 4 * i)[0] for i in range(4)])
    fcntl.ioctl(fd, RKEP_RELEASE_VIRTUAL_ID, ctypes.create_string_buffer(struct.pack("<i", vid), 4), True)
    os.close(fd)
    mem.close()
    return 0


def stage3(args):
    hfd, bfd, mem, length = heap_alloc(args.heap, args.size)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mem))
    touch_pages(mem, args.size)
    pages = pagemap_physises(addr, args.size)
    if len(ranges_of(pages)) != 1:
        eprint("buffer is not physically contiguous; stage 3 needs one range")
        return 2
    bus = _bus_of(pages)
    fd = rkep_open(args.device)
    vid = rkep_vid(fd)
    mem[0:args.size] = bytes(args.size)
    rkep_xfer(fd, 0, args.bus, bus, args.size, vid)
    before = bytes(mem[0:args.size])
    print("read 0x%x -> %d/%d non-zero" % (args.bus, sum(1 for x in before if x), args.size))
    rkep_xfer(fd, 1, args.bus, bus, args.size, vid)
    print("write-back same bytes: ok")
    mem[0:args.size] = bytes(args.size)
    rkep_xfer(fd, 0, args.bus, bus, args.size, vid)
    after = bytes(mem[0:args.size])
    print("re-read identical: %s" % (before == after))
    fcntl.ioctl(fd, RKEP_RELEASE_VIRTUAL_ID, ctypes.create_string_buffer(struct.pack("<i", vid), 4), True)
    os.close(fd)
    mem.close()
    return 0 if before == after else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--heap", default="/dev/dma_heap/system")
    ap.add_argument("--size", type=int, default=65536)
    ap.add_argument("--device", default="/dev/pcie-rkep-0000:02:00.0")
    ap.add_argument("--bus", default="0x4007d1000")
    a = ap.parse_args()
    a.bus = int(a.bus, 0)

    if os.geteuid() != 0:
        eprint("warning: not root; pagemap PFNs will read as zero")
    if a.stage == 1:
        return stage1(a)
    if a.stage == 2:
        return stage2(a)
    return stage3(a)


if __name__ == "__main__":
    raise SystemExit(main())
