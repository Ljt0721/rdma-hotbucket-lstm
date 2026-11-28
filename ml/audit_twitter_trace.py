"""Audit official Twitter cache traces without modifying the source files."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from ml.import_twitter_trace import READ_OPERATIONS, normalize_cluster, parse_twitter_request


QUANTILES = (0.0, 0.001, 0.01, 0.5, 0.99, 0.999, 1.0)


def quantile_summary(values: List[int]) -> Dict[str, float]:
    if not values:
        return {}
    result = np.quantile(np.asarray(values, dtype=np.float64), QUANTILES)
    return {
        "q{:g}".format(quantile): float(value)
        for quantile, value in zip(QUANTILES, result)
    }


def audit_trace(path: Path, window_seconds: int) -> Dict[str, object]:
    rejected: Counter[str] = Counter()
    warnings: Counter[str] = Counter()
    operations: Counter[str] = Counter()
    timestamps: List[int] = []
    key_sizes: List[int] = []
    value_sizes: List[int] = []
    ttls: List[int] = []
    requests_by_window: Dict[int, int] = defaultdict(int)
    total_rows = 0
    first_timestamp = None
    previous_timestamp = None

    with path.open("r", encoding="utf-8", newline="") as source:
        for line in source:
            total_rows += 1
            request, reason = parse_twitter_request(
                line.rstrip("\r\n").split(",")
            )
            if request is None:
                rejected[str(reason)] += 1
                continue
            timestamp = int(request["timestamp"])
            if first_timestamp is None:
                first_timestamp = timestamp
            elif timestamp < first_timestamp:
                rejected["timestamp_before_trace_start"] += 1
                continue
            if previous_timestamp is not None and timestamp < previous_timestamp:
                warnings["out_of_order_timestamp"] += 1
            previous_timestamp = timestamp
            if request["operation"] in READ_OPERATIONS and int(request["ttl"]) != 0:
                warnings["read_with_nonzero_ttl"] += 1
            timestamps.append(timestamp)
            key_sizes.append(int(request["key_size"]))
            value_sizes.append(int(request["value_size"]))
            ttls.append(int(request["ttl"]))
            operations[str(request["operation"])] += 1
            requests_by_window[(timestamp - first_timestamp) // window_seconds] += 1

    if not timestamps:
        raise ValueError("no valid requests found in {}".format(path))
    positive_gaps = [
        current - previous
        for previous, current in zip(timestamps, timestamps[1:])
        if current >= previous
    ]
    return {
        "source": str(path.resolve()),
        "source_is_modified": False,
        "cleaning_policy": (
            "reject schema-invalid or physically impossible rows; retain valid "
            "workload peaks because they are the target phenomenon"
        ),
        "total_rows": total_rows,
        "accepted_rows": len(timestamps),
        "rejected_rows": int(sum(rejected.values())),
        "rejected_rows_by_reason": dict(rejected),
        "quality_warnings": dict(warnings),
        "operations": dict(operations),
        "first_timestamp": min(timestamps),
        "final_timestamp": max(timestamps),
        "unique_timestamps": len(set(timestamps)),
        "maximum_nonnegative_timestamp_gap": max(positive_gaps, default=0),
        "key_size_quantiles": quantile_summary(key_sizes),
        "value_size_quantiles": quantile_summary(value_sizes),
        "ttl_quantiles": quantile_summary(ttls),
        "requests_per_window_quantiles": quantile_summary(
            list(requests_by_window.values())
        ),
        "window_seconds": window_seconds,
        "window_count": len(requests_by_window),
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=root / "third_party" / "cache-trace" / "samples" / "2020Mar",
    )
    parser.add_argument("--clusters", nargs="+", default=["cluster045"])
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results" / "data-cleaning" / "twitter-trace-audit.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = []
    for value in args.clusters:
        cluster = normalize_cluster(value)
        path = args.source_dir.resolve() / cluster
        if not path.exists():
            raise FileNotFoundError(path)
        print("auditing {}".format(cluster), flush=True)
        reports.append(audit_trace(path, args.window_seconds))
    result = {
        "audit_scope": [normalize_cluster(value) for value in args.clusters],
        "reports": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))
    print("audit={}".format(args.output.resolve()))


if __name__ == "__main__":
    main()
