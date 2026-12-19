#!/usr/bin/env python3
"""Offline paired schedule timing analysis; invocations, not loops, are samples."""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from rk1828_timing_diff import TIMING_RE

METRICS = ("input_sync_ms", "run_ms", "output_sync_ms", "total_ms")


def parse_timings(text, loops):
    matches = TIMING_RE.findall(text)
    if (len(matches) != loops or [int(row[0]) for row in matches] != list(range(1, loops + 1))
            or re.findall(r"Running model (\d+) times", text) != [str(loops)]
            or re.findall(r"All (\d+) loops completed successfully", text) != [str(loops)]):
        raise ValueError("complete ordered timing loops and completion record required")
    rows = [{metric: float(value) for metric, value in zip(METRICS, row[1:])} for row in matches]
    for row in rows:
        if (not all(np.isfinite(value) and value > 0 for value in row.values())
                or abs(row["total_ms"] - sum(row[metric] for metric in METRICS[:3])) > 0.005):
            raise ValueError("nonfinite, nonpositive or inconsistent timing")
    return rows


def analyse_pairs(pairs, warmup=3, measured=20, required_pairs=12, seed=20261208):
    if len(pairs) != required_pairs or required_pairs < 2 or warmup < 0 or measured < 1:
        raise ValueError("the preregistered complete paired sample count is required")
    paired = []
    for index, pair in enumerate(pairs):
        expected_order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
        if pair["pair"] != index or pair["order"] != expected_order:
            raise ValueError("AB/BA order or pair identity differs from preregistration")
        summary = {"pair": index, "order": expected_order}
        for arm in ("baseline", "candidate"):
            samples = pair[arm]
            if len(samples) != warmup + measured:
                raise ValueError("all warm-up and measured loop samples are required")
            values = np.array([[sample[metric] for metric in METRICS] for sample in samples])
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError("invalid timing samples")
            if np.any(np.abs(values[:, 3] - values[:, :3].sum(axis=1)) > 0.005):
                raise ValueError("inconsistent timing samples")
            summary[arm] = {metric: float(np.median(values[warmup:, column]))
                            for column, metric in enumerate(METRICS)}
        summary["run_saving_ms"] = summary["baseline"]["run_ms"] - summary["candidate"]["run_ms"]
        summary["run_saving_fraction"] = summary["run_saving_ms"] / summary["baseline"]["run_ms"]
        paired.append(summary)
    differences = np.array([pair["run_saving_ms"] for pair in paired])
    generator = np.random.default_rng(seed)
    boot = generator.choice(differences, size=(20000, len(differences)), replace=True).mean(axis=1)
    interval = np.quantile(boot, [0.025, 0.975]).tolist()
    fraction = float(np.median([pair["run_saving_fraction"] for pair in paired]))
    mean = float(differences.mean())
    return {"schema": "rk1828-paired-schedule-timing-v1", "pairs": paired,
            "primary_metric": "reported run ms; host-visible execution, not hardware-only compute",
            "warmup_per_invocation": warmup, "measured_per_invocation": measured,
            "independent_samples": len(pairs), "bootstrap_resamples": 20000, "bootstrap_seed": seed,
            "mean_run_saving_ms": mean, "mean_saving_95pct_interval_ms": interval,
            "median_run_saving_fraction": fraction,
            "baseline_pair_median_run_ms": float(np.median([pair["baseline"]["run_ms"] for pair in paired])),
            "candidate_pair_median_run_ms": float(np.median([pair["candidate"]["run_ms"] for pair in paired])),
            "verdict": "PASS" if mean > 0 and interval[0] > 0 and fraction >= 0.01 else "NO_PROVEN_BENEFIT"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--json", required=True)
    args = parser.parse_args()
    pairs = json.loads(Path(args.pairs).read_text())
    result = analyse_pairs(pairs)
    Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: result[key] for key in ("verdict", "mean_run_saving_ms",
                                                  "mean_saving_95pct_interval_ms",
                                                  "median_run_saving_fraction")}, indent=1))


if __name__ == "__main__":
    main()
