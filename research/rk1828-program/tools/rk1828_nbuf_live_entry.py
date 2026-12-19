#!/usr/bin/env python3
"""P2-E live single-case entry with mandatory pre/post vendor health oracle.

Run under tools/rk1828_device_lock.py.  Opens RawNpuDevice with its default HOLD
protection, runs exactly one host validation case, closes the device session, and
records health before/after plus the host validation archive.  No automatic case chaining.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from rk1828_nbuf_host_validation import (
    DEFAULT_P2F_ARCHIVE,
    DEFAULT_POLL_LIMIT,
    DEFAULT_R3_ARCHIVE,
    SHADOW_VARIANT_CASES,
    LiveValidationDevice,
    run_validation,
)
import rk1828_raw_device as RD
import rk1828_raw_verify_gates as RVG


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")
        fh.flush()
        import os
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P2-E single-case live NBUF validation with health oracle")
    ap.add_argument("--case", required=True, choices=["N0", "N1", "N2", "N3", "N1-D", "N2-D", "N3-D"])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default=RD.DEFAULT_DEV)
    ap.add_argument("--archive-root", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=17677)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--poll-limit", type=int, default=DEFAULT_POLL_LIMIT)
    ap.add_argument("--core-id", type=int, default=0)
    ap.add_argument("--bank-id", type=int, default=0)
    ap.add_argument("--timeout-ms", type=int, default=2000)
    args = ap.parse_args(argv)

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    archive_root = args.archive_root
    if archive_root is None:
        archive_root = DEFAULT_P2F_ARCHIVE if args.case in SHADOW_VARIANT_CASES else DEFAULT_R3_ARCHIVE
    meta: dict = {
        "case": args.case,
        "mode": "live",
        "hardware_verified": False,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": args.device,
        "archive_root": str(archive_root),
        "started": True,
        "health_before": None,
        "health_after": None,
        "raw_ping": None,
        "exception": None,
        "host_validation_ok": False,
    }
    result = None
    raw = None
    rc = 1
    try:
        health_before = RVG.run_mobilenet_coexistence_oracle(dev_path=args.device, live=True)
        meta["health_before"] = health_before
        _write_json(out / "health_before.json", health_before)
        raw = RD.RawNpuDevice(
            dev_path=args.device,
            diagnostic_dir=out,
            phase_prefix=f"p2e_live_{args.case}",
        )
        raw.open()
        meta["raw_ping"] = raw.ping()
        device = LiveValidationDevice(raw)
        result = run_validation(
            device,
            case=args.case,
            archive_root=archive_root,
            seed=args.seed,
            test_size=args.size,
            poll_limit=args.poll_limit,
            core_id=args.core_id,
            bank_id=args.bank_id,
            timeout_ms=args.timeout_ms,
            out_dir=out,
        )
        meta["host_validation_ok"] = bool(result.get("ok"))
        meta["validation_success"] = bool(result.get("validation_success"))
        meta["may_reuse_resources"] = bool(result.get("may_reuse_resources"))
        meta["resource_state"] = result.get("resource_state")
        meta["hardware_verified"] = bool(result.get("hardware_verified"))
        meta["same_offset_alias_isolation"] = result.get("same_offset_alias_isolation")
        rc = 0 if result.get("ok") else 2
    except BaseException as exc:
        meta["exception"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        rc = 3
    finally:
        if raw is not None:
            try:
                raw.close()
            except BaseException as exc:
                meta["close_exception"] = {"type": type(exc).__name__, "message": str(exc)}
        try:
            health_after = RVG.run_mobilenet_coexistence_oracle(dev_path=args.device, live=True)
            meta["health_after"] = health_after
            _write_json(out / "health_after.json", health_after)
            if not health_after.get("exact_match"):
                meta["health_ok"] = False
                rc = rc if rc != 0 else 4
            else:
                meta["health_ok"] = True
        except BaseException as exc:
            meta["health_ok"] = False
            meta["health_after_exception"] = {"type": type(exc).__name__, "message": str(exc)}
            if rc == 0:
                rc = 5
        meta["finished"] = True
        meta["end_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _write_json(out / "live_entry_meta.json", meta)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
