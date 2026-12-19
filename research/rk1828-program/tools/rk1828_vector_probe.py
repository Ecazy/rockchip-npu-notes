#!/usr/bin/env python3
"""Measure RV32 e32/m8 vector lengths and stored lanes without submitting DPU work."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

import emit_own_program as emitter
import rk1828_onboard as onboard
from rk1828_devlock import device_lock

BASE = Path(__file__).resolve().parents[1]
CODE = 0xa100
PAYLOAD = 0xa800
REQUESTS = (1, 16, 32, 40, 64, 128)
LANES = 128
DATA_OFFSET = 16
RECORD_BYTES = DATA_OFFSET + 4 * LANES
HEADER_BYTES = 16
OUTPUT_BYTES = HEADER_BYTES + RECORD_BYTES * len(REQUESTS)
POISON = 0x35553555
MARK = 0x5a5a5a5a
SOURCE = [0x3c003c00 + index for index in range(LANES)]


def build(blob):
    magic = blob.find(b"NNRV")
    if magic < 0 or magic + PAYLOAD + 4 * LANES > len(blob):
        raise ValueError("container has no bounded probe window")
    exec_params = emitter.exec_params_sub(blob)
    body = ["auipc t0, 0", "li t1, %d" % CODE, "sub t2, t0, t1",
            "addi a0, t2, %d" % exec_params, "lw a1, 144(a0)",
            "li t6, 0x3fffffff", "and a1, a1, t6", "mv t3, a1",
            "li t4, %d" % (OUTPUT_BYTES // 4), "li t5, %d" % POISON,
            "1: sw t5, 0(t3)", "addi t3, t3, 4", "addi t4, t4, -1", "bnez t4, 1b",
            "li t0, %d" % PAYLOAD, "add a2, t2, t0", "li t0, %d" % MARK,
            "sw t0, 0(a1)", "li t0, %d" % len(REQUESTS), "sw t0, 4(a1)"]
    for index, requested in enumerate(REQUESTS):
        offset = HEADER_BYTES + index * RECORD_BYTES
        body += ["li t0, %d" % offset, "add a3, a1, t0", "li t0, %d" % requested,
                 "sw t0, 0(a3)", "vsetvli a4, t0, e32, m8, ta, ma", "sw a4, 4(a3)",
                 "vle32.v v8, (a2)", "addi a3, a3, %d" % DATA_OFFSET, "vse32.v v8, (a3)"]
    body += ["li t0, %d" % MARK, "sw t0, 8(a1)", "lui t0, 1048320",
             "li t1, 1", "sw t1, 96(t0)", "2: j 2b"]
    assembly = emitter.HEADER.format(code=hex(CODE)) + "\n".join(body) + "\n"
    program = emitter._assemble(assembly, CODE)
    if CODE + len(program) > PAYLOAD:
        raise ValueError("probe program overlaps source payload")
    model = bytearray(blob)
    struct.pack_into("<I", model, magic + 8, CODE)
    model[magic + CODE:magic + CODE + len(program)] = program
    struct.pack_into("<%dI" % LANES, model, magic + PAYLOAD, *SOURCE)
    return bytes(model), {"program_bytes": len(program), "code_nnrv": hex(CODE),
                          "entry_file": hex(magic + CODE), "payload_nnrv": hex(PAYLOAD),
                          "output_bytes": OUTPUT_BYTES, "assembly": assembly}


def judge(output):
    array = np.asarray(output)
    if array.shape != (1, 280, 576) or not np.isfinite(array).all():
        return {"ok": False, "reason": "shape or finite check failed"}
    lanes = array.astype(np.float16).view(np.uint16).ravel()
    words = lanes[:OUTPUT_BYTES // 2:2].astype(np.uint32) | (
        lanes[1:OUTPUT_BYTES // 2:2].astype(np.uint32) << 16)
    records = []
    for index, requested in enumerate(REQUESTS):
        offset = (HEADER_BYTES + index * RECORD_BYTES) // 4
        actual = int(words[offset + 1])
        start = offset + DATA_OFFSET // 4
        data = words[start:start + LANES]
        valid_length = 0 < actual <= min(requested, LANES)
        record = {"requested": requested, "vl": actual,
                  "request_matches": int(words[offset]) == requested,
                  "length_valid": valid_length,
                  "payload_matches": valid_length and np.array_equal(data[:actual], SOURCE[:actual]),
                  "tail_intact": valid_length and bool(np.all(data[actual:] == POISON))}
        record["ok"] = all(record[key] for key in (
            "request_matches", "length_valid", "payload_matches", "tail_intact"))
        records.append(record)
    markers_ok = int(words[0]) == MARK and int(words[1]) == len(REQUESTS) and int(words[2]) == MARK
    return {"ok": markers_ok and all(record["ok"] for record in records),
            "markers_ok": markers_ok, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run", action="store_true")
    arguments = parser.parse_args()
    target = Path(arguments.out).resolve()
    target.mkdir(parents=True, exist_ok=False)
    vendor = BASE / "results/2026-12-01-official-layer/vendor/model_full.rknn"
    weight = vendor.with_suffix(".weight")
    input_path = BASE / "results/2026-12-01-official-layer/x.npy"
    model, record = build(vendor.read_bytes())
    model_path = target / "probe.rknn"
    model_path.write_bytes(model)
    (target / "probe.S").write_text(record.pop("assembly"))
    record.update({"model_sha256": onboard.sha256_file(str(model_path)),
                   "source_sha256": onboard.sha256_file(str(vendor)),
                   "weight_sha256": onboard.sha256_file(str(weight)),
                   "input_sha256": onboard.sha256_file(str(input_path)),
                   "requests": list(REQUESTS), "device_run": arguments.run})
    (target / "build.json").write_text(json.dumps(record, indent=2))
    if not arguments.run:
        print(json.dumps(record, indent=2))
        return 0
    with device_lock(timeout_s=5):
        record["health_before"] = onboard.health_check(str(target), "vector-pre")
        record["run"] = onboard.run_device(str(model_path), str(weight), np.load(input_path), str(target), 60)
    if record["run"]["output_fresh"]:
        record["judgement"] = judge(np.load(record["run"]["out_npy"]))
    else:
        record["judgement"] = {"ok": False, "reason": "no fresh output"}
    (target / "result.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record["judgement"], indent=2))
    return 0 if record["judgement"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
