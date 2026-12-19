"""Offline P1 remote-read packet specialization for the observed Core0/1 pair.

This only selects the source DDR domain. Source readiness, lifetime, ordering,
and peer completion require a separate device protocol; none is implied here.
"""
from rk1828_copy_plan import local_plan


def peer_read_plan(rect, source_core, local_core, src=0x02220000, dst=0x03330000):
    if type(source_core) is not int or type(local_core) is not int or (source_core, local_core) not in [(0, 1), (1, 0)]:
        raise ValueError("only the observed two-Core remote-read pairs are supported")
    events = local_plan(rect, src, dst)
    position = next(i for i, event in enumerate(events) if event.get("addr") == 0xfff02404)
    if events[position:position + 2] != [dict(kind="w", addr=0xfff02404, value=0x2aaa4),
                                       dict(kind="w", addr=0xfff02408, value=0)]:
        raise ValueError("unexpected local dispatch sequence")
    events[position:position + 2] = [
        dict(kind="w", addr=0xfff02444, value=0x04000000 + (source_core << 22)),
        dict(kind="w", addr=0xfff02404, value=0x2aba4),
        dict(kind="w", addr=0xfff02408, value=0x1000),
    ]
    return events
