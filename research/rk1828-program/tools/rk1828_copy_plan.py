"""Own local FP16 NC1HWC2 rectangle-copy register planner (one N, one C16).

The fixed copy-mode presets are data from the pinned SDK P1 resource, not RV32
instructions. Geometry, strides and runtime-derived addresses are computed here.
The scope is one tile, not the library's general multi-tile/collective dispatcher.
"""
from dataclasses import dataclass

DPU = [0x40004411, 0xf8000000, 0, 0, 0, 0x70007, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
       0x90001f, 0x1f, 0, 0, 0x301f, 1, 1, 0, 0x80000000, 0x7fffffff,
       0x80000000, 0x7fffffff, 0x70500, 0, 0, 0, 0, 0, 0, 0]
RDMA = [0x440005, 0x800, 1, 0x800, 0, 0, 0x70007] + [0] * 21


@dataclass(frozen=True)
class CopyRect:
    src_h: int = 20
    src_w: int = 14
    dst_h: int = 20
    dst_w: int = 14
    height: int = 20
    width: int = 14
    src_y: int = 0
    src_x: int = 0
    dst_y: int = 0
    dst_x: int = 0

    def __post_init__(self):
        values = vars(self)
        if any(type(value) is not int for value in values.values()):
            raise ValueError("copy geometry must be integral")
        if min(self.src_h, self.src_w, self.dst_h, self.dst_w, self.height, self.width) <= 0:
            raise ValueError("copy dimensions must be positive")
        if min(self.src_y, self.src_x, self.dst_y, self.dst_x) < 0:
            raise ValueError("negative crop origin")
        if (self.src_y + self.height > self.src_h or self.src_x + self.width > self.src_w or
                self.dst_y + self.height > self.dst_h or self.dst_x + self.width > self.dst_w):
            raise ValueError("copy rectangle exceeds a declared surface")
        if self.height > 65536 or self.width > 32768:
            raise ValueError("rectangle requires unsupported multi-tile dispatch")
        if max(self.src_h * self.src_w, self.dst_h * self.dst_w) * 32 > 0x40000000:
            raise ValueError("surface exceeds RV32 masked-address range")

    @property
    def src_offset(self):
        return (self.src_y * self.src_w + self.src_x) * 32

    @property
    def dst_offset(self):
        return (self.dst_y * self.dst_w + self.dst_x) * 32


def local_plan(rect, src=0x02220000, dst=0x03330000):
    for address, extent in [(src, rect.src_h * rect.src_w * 32), (dst, rect.dst_h * rect.dst_w * 32)]:
        if address <= 0 or address % 4 or address + extent > 0x40000000:
            raise ValueError("buffer address is outside the masked, aligned range")
    geometry = ((rect.height - 1) << 16) | (rect.width - 1)
    channel_words_minus1 = 16 * 2 // 4 - 1
    channel_geometry = (channel_words_minus1 << 16) | channel_words_minus1
    events = [dict(kind="v", addr=0xfff04010, words=DPU[:32]),
              dict(kind="v", addr=0xfff04090, words=DPU[32:]),
              dict(kind="v", addr=0xfff05020, words=RDMA[:])]
    def word(address, value, source=None):
        event = dict(kind="w", addr=address, value=value & 0xffffffff)
        if source:
            event["src"] = source
        events.append(event)
    word(0xfff05038, (RDMA[6] & 0xffff0000) | channel_words_minus1)
    word(0xfff05030, geometry)
    word(0xfff0503c, rect.src_w - rect.width)
    word(0xfff05040, rect.src_h * rect.src_w - (rect.height - 1) * rect.src_w - rect.width)
    word(0xfff04024, channel_geometry)
    word(0xfff04020, geometry)
    word(0xfff04028, geometry)
    word(0xfff04034, rect.dst_w - rect.width)
    word(0xfff04038, 0)
    word(0xfff0403c, rect.dst_h * rect.dst_w - (rect.height - 1) * rect.dst_w - rect.width)
    word(0xfff05054, src + rect.src_offset, dict(slot="io_addr0", addend=rect.src_offset))
    word(0xfff04030, dst + rect.dst_offset, dict(slot="io_addr1", addend=rect.dst_offset))
    events.append(dict(kind="poll", addr=2000))
    word(0xfff02404, 0x2aaa4)
    word(0xfff02408, 0)
    word(0xfff00808, 24)
    events.append(dict(kind="poll", addr=2000))
    word(0xfff02404, 0x2aaa4)
    word(0xfff02408, 0)
    return events
