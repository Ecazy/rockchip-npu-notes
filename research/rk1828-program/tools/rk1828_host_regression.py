#!/usr/bin/env python3
"""WO-3c Stage G3 single-command offline gate + hardware E/F regression runner.

Runs:
  1. Mandatory Stage B4 pre-hardware offline gate (`tools/rk1828_device_gate.py`);
  2. Unless `--offline-only`, executes full Stage E (E1..E5 coverage, core_mask, error
     recovery, 1000+100 long-haul, single-client mutex) + Stage F (F1..F3 >=32x
     interleaved latency benchmark & phase breakdown) hardware regression under
     `tools/rk1828_device_lock.py` with pre/post vendor oracle health checks,
     and archives all artifacts + `README.md` under `results/<run_id>/`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROG_ROOT.parents[1]


def write_json_fsync(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run RK1828 Stage B offline gate and Stage E/F hardware regression"
    )
    ap.add_argument(
        "--run-id",
        default=None,
        help="Result folder name under results/ (default: <YYYY-MM-DD>-host-regression-<HHMMSS>)",
    )
    ap.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Explicit archive directory (overrides --run-id; useful for --offline-only)",
    )
    ap.add_argument(
        "--offline-only",
        action="store_true",
        help="Run only the Stage B4 offline gate (0 hardware calls) and archive gate report",
    )
    args = ap.parse_args(argv)

    ts_tag = time.strftime("%Y-%m-%d")
    hms_tag = time.strftime("%H%M%S")
    run_id = args.run_id or f"{ts_tag}-host-regression-{hms_tag}"
    out_dir = (
        args.archive_dir.resolve()
        if args.archive_dir is not None
        else (PROG_ROOT / "results" / run_id).resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    gate_json = out_dir / "device_gate.json"
    t0 = time.monotonic()

    gate_cmd = [
        sys.executable,
        str(PROG_ROOT / "tools" / "rk1828_device_gate.py"),
        "--archive",
        str(gate_json),
    ]
    gate_proc = subprocess.run(gate_cmd, cwd=PROG_ROOT)
    if gate_proc.returncode != 0:
        manifest = {
            "ok": False,
            "mode": "offline_only" if args.offline_only else "full_regression",
            "stage_failed": "stage_b_offline_gate",
            "gate_report": str(gate_json),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
        write_json_fsync(out_dir / "regression_manifest.json", manifest)
        return gate_proc.returncode

    if args.offline_only:
        manifest = {
            "ok": True,
            "mode": "offline_only",
            "archive_dir": str(out_dir),
            "gate_report": str(gate_json),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
        write_json_fsync(out_dir / "regression_manifest.json", manifest)
        print(json.dumps(manifest, indent=2))
        return 0

    # Hardware Stage E + Stage F regression via `run_ef_steady.sh`
    if out_dir.parent != (PROG_ROOT / "results").resolve():
        raise ValueError("Hardware regression archive must reside directly under results/<run_id>")
    ef_script = (
        PROG_ROOT / "results" / "2026-12-15-host-r" / "scripts_wo3b" / "run_ef_steady.sh"
    )
    hw_proc = subprocess.run(["bash", str(ef_script), out_dir.name], cwd=PROG_ROOT)
    ef_summary_path = out_dir / "ef_summary.json"
    ef_ok = hw_proc.returncode == 0 and ef_summary_path.is_file()
    if ef_ok:
        ef_data = json.loads(ef_summary_path.read_text(encoding="utf-8"))
        ef_ok = bool(ef_data.get("all_pass")) or ef_data.get("status") == "STAGE_E_AND_F_ALL_PASS"

    readme_path = out_dir / "README.md"
    if not readme_path.exists():
        readme_path.write_text(
            f"<!-- claims-header -->\n\n# Host Runtime Regression `{out_dir.name}`\n\n"
            f"- Automated Stage B offline gate (`device_gate.json`) + Stage E/F steady-state hardware regression (`ef_summary.json`).\n"
            f"- Authoritative claims ledger: [`../../CLAIMS.md`](../../CLAIMS.md).\n",
            encoding="utf-8",
        )

    manifest = {
        "ok": ef_ok,
        "mode": "full_regression",
        "run_id": out_dir.name,
        "archive_dir": str(out_dir),
        "gate_report": str(gate_json),
        "ef_summary": str(ef_summary_path),
        "hw_returncode": hw_proc.returncode,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    write_json_fsync(out_dir / "regression_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0 if ef_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
