#!/usr/bin/env python3
"""Forward the certified fixed Layer 0 terminal conversion to its output slot.

This is a scoped buffer/flow transformation, not a general copy-elimination pass.
The CLI accepts only the frozen Layer 0 trace and independently rechecks the
archived staging/output bytes. Hardware correctness still needs a fresh run.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from rk1828_plan_fields import effective_at_kicks
from rk1828_plan_tasks import KICK, trace_digest

BASE = Path(__file__).resolve().parents[1]
TRACE_SHA256 = "645fb870dd69c7d3f3a4e6001f6ad1285901953d01119d611d1bc2f1fc2d67b3"
PLAN_SHA256 = "a4f52d7c39c3be109f0ad0e58140267e791e0217acca0064f098c9c0c2b4eb47"
ARENA_SHA256 = "9a13445378c0f8b424033b3879098e1549c23f83eab669502a98a59c777c14f1"
OUTPUT_SHA256 = "024908618b723eb3df09e0243e75477404f3008c29d9c51b6f948ee97560eb38"
OUTPUT, INPUT, LENGTH = 0xFFF04030, 0xFFF05054, 0xFFF05038
COPY_DPU = [0x40802211, 0xF8000000, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0,
            0x90001F, 0x1F, 0, 0, 0x301F, 1, 1, 0, 0x80000000, 0x7FFFFFFF,
            0x80000000, 0x7FFFFFFF, 0xF0500, 0, 0, 0, 0, 0, 0, 0]
COPY_RDMA = [0x220005, 0x800, 1, 0x800] + [0] * 24
EPILOGUE = [{"kind": "poll", "addr": 2000}, {"kind": "w", "addr": 28, "value": 0},
            {"kind": "w", "addr": 32, "value": 0xCAFFE000}, {"kind": "r", "addr": 44}]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def forward_terminal_copies(plan, producer_submission, tensor_bytes):
    """Transform a terminal chain relative to a caller-certified producer extent/layout."""
    trace = plan["trace"]
    require(type(tensor_bytes) is int and tensor_bytes > 0 and tensor_bytes % 2 == 0,
            "tensor bytes must be a positive FP16 extent")
    snapshots = effective_at_kicks(trace, [OUTPUT, INPUT, LENGTH], provenance=True)
    require(all(trace[task["event_index"]]["kind"] == "w" for task in snapshots),
            "scalar kick boundaries required")
    require(type(producer_submission) is int and 1 <= producer_submission < len(snapshots),
            "producer must precede at least one terminal copy")
    producer = snapshots[producer_submission - 1]
    copies = snapshots[producer_submission:]
    require(producer["kick"] == 0x18 and all(task["kick"] == 0x18 for task in copies),
            "terminal tasks must use the certified DPU kick")
    destination = producer["fields"][OUTPUT]
    require(destination["source_kind"] == "runtime" and destination["src"]["slot"] == "internal_addr",
            "producer destination must be one complete internal pointer")
    previous_kick = snapshots[producer_submission - 2]["event_index"] if producer_submission > 1 else -1
    require(len(destination["writer_events"]) == 1 and destination["writer_events"][0] > previous_kick,
            "producer output must have its own scalar definition")
    output_event = destination["writer_events"][0]
    require(trace[output_event]["kind"] == "w" and trace[output_event]["addr"] == OUTPUT,
            "producer output definition must be a scalar pointer write")
    end = copies[-1]["event_index"] + 1
    require(trace[end:] == EPILOGUE, "unexpected terminal consumers or missing completion epilogue")
    start = producer["event_index"] + 1
    cursor, covered, ranges = start, 0, []
    for task in copies:
        chunk = trace[cursor:task["event_index"] + 1]
        require(len(chunk) == 7 and [event["kind"] for event in chunk] ==
                ["v", "v", "v", "w", "w", "poll", "w"], "unrecognised terminal copy window")
        elements = task["fields"][LENGTH]["value"]
        require(elements is not None and 0 <= elements < 65536, "unrecognised copy extent")
        elements += 1
        dpu, rdma = list(COPY_DPU), list(COPY_RDMA)
        dpu[5], rdma[6] = (elements - 1) * 0x10001, elements - 1
        expected_vectors = [{"kind": "v", "addr": 0xFFF04010, "words": dpu[:32]},
                            {"kind": "v", "addr": 0xFFF04090, "words": dpu[32:]},
                            {"kind": "v", "addr": 0xFFF05020, "words": rdma}]
        require(chunk[:3] == expected_vectors, "terminal descriptor is not the certified FP16 raw copy")
        require(chunk[5] == EPILOGUE[0] and chunk[6] == {"kind": "w", "addr": KICK, "value": 0x18},
                "copy must retain its pre-submit poll and kick")
        source, target = task["fields"][INPUT], task["fields"][OUTPUT]
        require(source["source_kind"] == target["source_kind"] == "runtime", "copy pointers must be complete")
        require(source["src"] == {"slot": "internal_addr", "addend": destination["src"]["addend"] + covered}
                and target["src"] == {"slot": "io_addr1", "addend": covered},
                "copy chain must cover contiguous matching source/output intervals")
        require(chunk[3]["addr"] == OUTPUT and chunk[4]["addr"] == INPUT
                and target["writer_events"] == [cursor + 3] and source["writer_events"] == [cursor + 4],
                "copy pointers must be defined inside their own windows")
        require(source["value"] == destination["value"] + covered, "inconsistent source literal")
        if ranges:
            require(target["value"] == ranges[0]["output_literal"] + covered, "inconsistent output literal")
        ranges.append({"submission": producer_submission + len(ranges) + 1,
                       "offset": covered, "bytes": elements * 2, "output_literal": target["value"]})
        covered += elements * 2
        cursor = task["event_index"] + 1
    require(covered == tensor_bytes, "terminal copies do not cover the complete certified output extent")
    transformed = copy.deepcopy(plan)
    transformed["trace"] = copy.deepcopy(trace[:start] + trace[end:])
    replacement = transformed["trace"][output_event]
    replacement["src"] = {"slot": "io_addr1", "addend": 0}
    replacement["value"] = ranges[0]["output_literal"]
    report = {
        "kind": "terminal-output-forward-v1", "source_trace_sha256": trace_digest(trace),
        "transformed_trace_sha256": trace_digest(transformed["trace"]),
        "producer_submission": producer_submission, "output_pointer_event": output_event,
        "removed_event_window": [start, end], "old_destination": destination["src"],
        "new_destination": replacement["src"], "tensor_bytes": tensor_bytes,
        "copy_ranges": ranges, "submissions_before": len(snapshots),
        "submissions_after": producer_submission, "final_poll_preserved": True,
        "legality_scope": "Relative to certified producer extent/layout and distinct runtime allocations; hardware unverified",
    }
    transformed["transformation"] = copy.deepcopy(report)
    transformed["source_emulation"] = {key: transformed.pop(key) for key in
                                        ("status", "steps", "stopped_at", "polls", "counts") if key in transformed}
    transformed["polls"] = sum(event["kind"] == "poll" for event in transformed["trace"])
    transformed["counts"] = {"events": len(transformed["trace"])}
    return transformed, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--snapshot-root", default=str(BASE / "results/2026-12-08-layer0-replay/im-vendor"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    require(not Path(args.out).exists() and not Path(args.json).exists(), "refusing to overwrite existing artifacts")
    raw = Path(args.plan).read_bytes()
    plan = json.loads(raw)
    require(hashlib.sha256(raw).hexdigest() == PLAN_SHA256, "not the certified complete Layer 0 plan/header")
    require(trace_digest(plan["trace"]) == TRACE_SHA256, "not the certified fixed Layer 0 trace")
    snapshot_root = Path(args.snapshot_root)
    arena = (snapshot_root / "run0-internal-core0.bin").read_bytes()
    output = (snapshot_root / "run0-output0.bin").read_bytes()
    require(hashlib.sha256(arena).hexdigest() == ARENA_SHA256
            and hashlib.sha256(output).hexdigest() == OUTPUT_SHA256, "snapshot evidence hash mismatch")
    require(len(output) == 322560 and arena[322560:645120] == output,
            "complete final staging/output bytes differ")
    transformed, report = forward_terminal_copies(plan, 187, 322560)
    report.update({"source_plan_sha256": hashlib.sha256(raw).hexdigest(),
                   "snapshot_arena_sha256": ARENA_SHA256, "snapshot_output_sha256": OUTPUT_SHA256,
                   "snapshot_full_byte_equality": True, "output_shape": [1, 280, 576],
                   "output_dtype": "FP16", "producer_layout": "block16 to row-major",
                   "hardware_validation": "NOT_RUN"})
    transformed["transformation"] = copy.deepcopy(report)
    Path(args.out).write_text(json.dumps(transformed, indent=1) + "\n")
    Path(args.json).write_text(json.dumps(report, indent=1) + "\n")
    print("190 -> 187 submissions; complete 322560-byte output forwarded; hardware NOT_RUN")


if __name__ == "__main__":
    main()
