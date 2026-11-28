"""Measure LightGBM inference over one low-frequency bucket batch."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from ml.dataset import load_split
from ml.gbdt_model import load_bundle, predict_bundle


def benchmark(args: argparse.Namespace) -> dict[str, object]:
    bundle = load_bundle(args.checkpoint.resolve())
    test = load_split(args.dataset_dir.resolve(), "test")
    x = test["x"][: args.bucket_count]

    def run_once() -> None:
        predict_bundle(bundle, x)

    for _ in range(args.warmup):
        run_once()
    durations = []
    for _ in range(args.iterations):
        started = time.perf_counter_ns()
        run_once()
        durations.append((time.perf_counter_ns() - started) / 1_000_000.0)
    measured = np.asarray(durations, dtype=np.float64)
    result: dict[str, object] = {
        "architecture": "lightgbm",
        "bucket_count": int(x.shape[0]),
        "sequence_length": int(x.shape[1]),
        "features": int(x.shape[2]),
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "mean_ms": statistics.fmean(durations),
        "median_ms": statistics.median(durations),
        "p95_ms": float(np.percentile(measured, 95)),
        "p99_ms": float(np.percentile(measured, 99)),
        "minimum_ms": float(measured.min()),
        "maximum_ms": float(measured.max()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bucket-count", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    benchmark(parse_args())
