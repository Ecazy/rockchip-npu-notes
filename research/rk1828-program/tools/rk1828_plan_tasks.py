#!/usr/bin/env python3
"""Inventory ordered submissions and pointer origins; never infer memory spans or legality."""
import argparse
import hashlib
import json
from pathlib import Path

from rk1828_plan_fields import STRIDE, effective_at_kicks

KICK = 0xFFF00808
POINTER_PORTS = {
    0xFFF0106C: "CNA+0x6c", 0xFFF01070: "CNA+0x70",
    0xFFF01074: "CNA+0x74", 0xFFF01078: "CNA+0x78",
    0xFFF04030: "DPU+0x30", 0xFFF05050: "RDMA+0x50",
    0xFFF05054: "RDMA+0x54", 0xFFF05058: "RDMA+0x58",
    0xFFF0505C: "RDMA+0x5c",
}


def trace_digest(trace):
    return hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inventory(trace):
    unknown = [index for index, event in enumerate(trace)
               if event.get("kind") not in set(STRIDE) | {"poll", "r"}]
    if unknown:
        raise ValueError("unsupported events at %s; cannot propagate state across them" % unknown)
    addresses = set(POINTER_PORTS)
    for event in trace:
        kind = event["kind"]
        if kind not in STRIDE:
            continue
        width = 4 if kind == "w" else STRIDE[kind]
        count = 1 if kind == "w" else len(event["words"])
        for offset in range(width * count):
            address = event["addr"] + offset
            if 0xFFF00000 <= address < 0xFFF20000:
                addresses.add(address & ~3)
    snapshots = effective_at_kicks(trace, addresses, provenance=True)
    previous_event, previous_element = -1, -1
    submissions = []
    for number, snapshot in enumerate(snapshots, 1):
        event_index = snapshot["event_index"]
        event = trace[event_index]
        element = 0 if event["kind"] == "w" else (KICK - event["addr"]) // 4
        if event["kind"] != "w" and len(event["words"]) != 1:
            raise ValueError("kick embedded in a vector event needs element-level windows")
        if event_index == previous_event:
            raise ValueError("multiple kicks in one event are not standalone event windows")
        fields = snapshot["fields"]
        for field in fields.values():
            field["carried_byte_mask"] = sum(
                1 << byte for byte, origin in enumerate(field["byte_origins"])
                if origin is not None and (origin["event_index"], origin["element_index"])
                <= (previous_event, previous_element))
        poll_indices = [index for index in range(previous_event + 1, event_index + 1)
                        if trace[index]["kind"] == "poll"]
        submissions.append({
            "submission": number, "kick_event": event_index, "kick_element": element,
            "kick_value": snapshot["kick"],
            "event_window": [previous_event + 1, event_index + 1],
            "poll_events": poll_indices,
            "writes_before_last_poll": [index for index in range(previous_event + 1,
                                                                   poll_indices[-1] if poll_indices else previous_event + 1)
                                        if trace[index]["kind"] in STRIDE],
            "registers": {hex(address): field for address, field in fields.items()},
            "pointer_candidates": {hex(address): {"port": port, **fields[address],
                                                     "access": "unknown", "bytes": None}
                                   for address, port in POINTER_PORTS.items()},
        })
        previous_event, previous_element = event_index, element
    return {
        "schema": "rk1828-submission-inventory-v1", "trace_sha256": trace_digest(trace),
        "events": len(trace), "polls": sum(event["kind"] == "poll" for event in trace),
        "submissions": submissions, "trailing_event_window": [previous_event + 1, len(trace)],
        "ordered_port_writes": {
            hex(address): [index for index, event in enumerate(trace)
                           if event["kind"] == "w" and event["addr"] == address]
            for address in (0xFFF04104,)
        },
        "limitations": [
            "Software last-written bytes are not proof of hardware latch or completion semantics.",
            "Event windows preserve order; they are not independently reorderable tasks.",
            "Pointer candidates may be inactive; access directions, spans and lifetimes remain unknown.",
            "Repeated port writes remain ordered effects, not a restorable register snapshot.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    plan_path = Path(args.plan)
    raw = plan_path.read_bytes()
    record = inventory(json.loads(raw)["trace"])
    record.update({"plan": str(plan_path.resolve()), "plan_sha256": hashlib.sha256(raw).hexdigest()})
    Path(args.json).write_text(json.dumps(record, indent=1) + "\n")
    print("%d submissions, %d polls, %d events; memory legality not inferred" %
          (len(record["submissions"]), record["polls"], record["events"]))


if __name__ == "__main__":
    main()
