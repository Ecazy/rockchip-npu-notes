#!/usr/bin/env python3
"""Structured observation of RK1828 model load/run via the runtime's own debug log.

`librknn3_api` honours RKNN_LOG_LEVEL=3 and prints the parse and execution accounting
(submodel sizes, weight sync chunks, msg_finish result).  This tool runs the vendor demo,
parses those lines into JSON, and records hashes so the observation is reproducible.

Why it exists: during route-B experiments the only signal for "did the device accept our
container" was an opaque `ret=-1`.  The log turns that into named stages, which is what
made it possible to say *where* a self-built container fails.

Usage:
  python3 rknn3_probe.py --model m.rknn --weight w.weight --input x.npy \
      --label vendor-baseline --out results/<date>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

PATTERNS = {
    "submodel": re.compile(
        r"submodel\[(\d+)\] checksum: (\d+), fbs size: (\d+), const size: (\d+), padding size: (\d+)"),
    "model_desc": re.compile(r"model desc checksum: (\d+), size: (\d+)"),
    "command": re.compile(r"submodel\[(\d+)\] command start: (0x[0-9a-f]+), command size: (\d+)"),
    "core_mem": re.compile(
        r"npu core (\d+), command mem size: (\d+), internal mem size: (\d+), kvcache mem size: (\d+)"),
    "weight_chunk": re.compile(
        r"sync_weight_from_file: weight file offset (\d+), size (\d+), checksum (0x[0-9a-fA-F]+)"),
    "segment": re.compile(r"Host segment info: offset=(\d+), size=(\d+)"),
    "msg_finish": re.compile(r"msg_finish fail, result = (\d+)\((\w+)\)"),
    "checksum": re.compile(r"baseline checksum: (0x[0-9a-f]+)"),
    "loop": re.compile(r"loop (\d+): input sync ([\d.]+) ms, run ([\d.]+) ms"),
}


def sha256(path: str | None) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def parse(text: str) -> dict:
    out: dict = {"submodels": [], "weight_chunks": [], "segments": [],
                 "cores": [], "loops": []}
    for line in text.splitlines():
        m = PATTERNS["submodel"].search(line)
        if m:
            out["submodels"].append({"index": int(m.group(1)), "checksum": int(m.group(2)),
                                     "fbs_size": int(m.group(3)), "const_size": int(m.group(4)),
                                     "padding_size": int(m.group(5))})
            continue
        m = PATTERNS["model_desc"].search(line)
        if m:
            out["model_desc"] = {"checksum": int(m.group(1)), "size": int(m.group(2))}
            continue
        m = PATTERNS["command"].search(line)
        if m:
            out.setdefault("commands", []).append(
                {"index": int(m.group(1)), "start": m.group(2), "size": int(m.group(3))})
            continue
        m = PATTERNS["core_mem"].search(line)
        if m:
            out["cores"].append({"core": int(m.group(1)), "command": int(m.group(2)),
                                 "internal": int(m.group(3)), "kvcache": int(m.group(4))})
            continue
        m = PATTERNS["weight_chunk"].search(line)
        if m:
            out["weight_chunks"].append({"offset": int(m.group(1)), "size": int(m.group(2)),
                                         "checksum": m.group(3)})
            continue
        m = PATTERNS["segment"].search(line)
        if m:
            out["segments"].append({"offset": int(m.group(1)), "size": int(m.group(2))})
            continue
        m = PATTERNS["msg_finish"].search(line)
        if m:
            out["msg_finish"] = {"code": int(m.group(1)), "name": m.group(2)}
            continue
        m = PATTERNS["checksum"].search(line)
        if m:
            out["output_checksum"] = m.group(1)
            continue
        m = PATTERNS["loop"].search(line)
        if m:
            out["loops"].append({"loop": int(m.group(1)), "input_sync_ms": float(m.group(2)),
                                 "run_ms": float(m.group(3))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--core-mask", default="0x1")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cmd = ["rknn3_model_test", args.model, args.weight, args.core_mask, args.input,
           "", "0", "1", "0", "path", "none", "1"]
    env = dict(os.environ, RKNN_LOG_LEVEL="3")
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=args.timeout, env=env)
    text = proc.stdout + proc.stderr

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "%s.log" % args.label)
    open(log_path, "w").write(text)
    # 注意：subprocess.run(timeout=) 在超时时会终止子进程。终止子进程不等于设备已停止，
    # 而关闭设备 fd 会触发 pcie_rkep_release 里的 dma_free_coherent。
    # 因此本工具只用于已知后果可控的观测；任何可能影响设备地址/长度的探针不得调用它。
    if proc.returncode is not None and proc.returncode < 0:
        record_timeout = True
    else:
        record_timeout = False

    record = {
        "label": args.label,
        "command": cmd,
        "env": {"RKNN_LOG_LEVEL": "3"},
        "exit_code": proc.returncode,
        "inputs": {"model": os.path.abspath(args.model), "model_sha256": sha256(args.model),
                   "weight": os.path.abspath(args.weight), "weight_sha256": sha256(args.weight),
                   "input": os.path.abspath(args.input), "input_sha256": sha256(args.input)},
        "observed": parse(text),
        "log": os.path.abspath(log_path),
        "log_sha256": sha256(log_path),
        "child_killed_by_signal": record_timeout,
        "safety_note": "terminating the child is NOT evidence the device stopped; "
                       "do not use this tool for probes that can alter device addresses/lengths",
    }
    json_path = os.path.join(args.out, "%s.json" % args.label)
    json.dump(record, open(json_path, "w"), indent=1)

    o = record["observed"]
    print("label           :", args.label)
    print("exit code       :", proc.returncode)
    print("model desc size :", o.get("model_desc", {}).get("size"))
    for sm in o["submodels"]:
        print("submodel %d     : fbs=%d const=%d padding=%d" %
              (sm["index"], sm["fbs_size"], sm["const_size"], sm["padding_size"]))
    print("weight chunks   :", len(o["weight_chunks"]))
    print("msg_finish      :", o.get("msg_finish", "none"))
    print("output checksum :", o.get("output_checksum", "none"))
    print("wrote", json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
