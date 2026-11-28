"""Measure one CPU inference pass of the counterfactual-utility model."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from ml.dataset import load_split
from ml.utility_model import (
    load_utility_bundle,
    predict_compact_utility_bundle,
    predict_utility_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bucket-count", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()

    bundle = load_utility_bundle(args.checkpoint.resolve())
    split = load_split(args.dataset_dir.resolve(), "test")
    x = split["x"][: args.bucket_count]
    predict = predict_compact_utility_bundle if args.compact else predict_utility_bundle
    for _ in range(args.warmup):
        predict(bundle, x)
    samples = []
    for _ in range(args.iterations):
        started = time.perf_counter_ns()
        predict(bundle, x)
        samples.append((time.perf_counter_ns() - started) / 1_000_000.0)
    ordered = sorted(samples)
    result = {
        "architecture": (
            "{}-compact".format(bundle["architecture"])
            if args.compact
            else bundle["architecture"]
        ),
        "bucket_count": args.bucket_count,
        "sequence_length": int(x.shape[1]),
        "features": int(x.shape[2]),
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[int(0.95 * len(ordered))],
        "p99_ms": ordered[int(0.99 * len(ordered))],
        "minimum_ms": ordered[0],
        "maximum_ms": ordered[-1],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
