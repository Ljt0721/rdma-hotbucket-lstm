"""Convert official Twitter cache samples into bucket-window training traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Sequence, Tuple

import numpy as np


READ_OPERATIONS = {"get", "gets"}
WRITE_OPERATIONS = {
    "set", "add", "replace", "cas", "append", "prepend", "incr", "decr"
}
DELETE_OPERATIONS = {"delete"}
KNOWN_OPERATIONS = READ_OPERATIONS | WRITE_OPERATIONS | DELETE_OPERATIONS


def normalize_cluster(value: str) -> str:
    digits = value.lower().replace("cluster", "").strip()
    if not digits.isdigit():
        raise ValueError("invalid cluster identifier: {}".format(value))
    return "cluster{:03d}".format(int(digits))


def stable_bucket(key: str, bucket_count: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % bucket_count


def parse_twitter_request(
    fields: Sequence[str],
) -> Tuple[Dict[str, object] | None, str | None]:
    """Validate one official trace row without changing valid burst values."""
    if len(fields) != 7:
        return None, "wrong_field_count"
    try:
        timestamp = int(fields[0])
        key_size = int(fields[2])
        value_size = int(fields[3])
        ttl = int(fields[6])
    except ValueError:
        return None, "non_integer_numeric_field"
    key = fields[1]
    operation = fields[5].strip().lower()
    if timestamp < 0:
        return None, "negative_timestamp"
    if not key:
        return None, "empty_key"
    if key_size <= 0:
        return None, "non_positive_key_size"
    if value_size < 0:
        return None, "negative_value_size"
    if ttl < 0:
        return None, "negative_ttl"
    if operation not in KNOWN_OPERATIONS:
        return None, "unknown_operation"
    return {
        "timestamp": timestamp,
        "key": key,
        "key_size": key_size,
        "value_size": value_size,
        "client_id": fields[4],
        "operation": operation,
        "ttl": ttl,
    }, None


def parse_cluster(
    path: Path,
    bucket_count: int,
    node_count: int,
    window_seconds: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], Dict[str, object]]:
    gets: DefaultDict[int, np.ndarray] = defaultdict(
        lambda: np.zeros(bucket_count, dtype=np.int64)
    )
    puts: DefaultDict[int, np.ndarray] = defaultdict(
        lambda: np.zeros(bucket_count, dtype=np.int64)
    )
    value_bytes: DefaultDict[int, np.ndarray] = defaultdict(
        lambda: np.zeros(bucket_count, dtype=np.int64)
    )
    operation_counts: Counter[str] = Counter()
    rejected_rows: Counter[str] = Counter()
    quality_warnings: Counter[str] = Counter()
    first_timestamp = None
    final_timestamp = 0
    previous_timestamp = None
    total_rows = 0
    requests = 0

    with path.open("r", encoding="utf-8", newline="") as source:
        for line in source:
            total_rows += 1
            fields = line.rstrip("\r\n").split(",")
            request, reason = parse_twitter_request(fields)
            if request is None:
                rejected_rows[str(reason)] += 1
                continue
            timestamp = int(request["timestamp"])
            if first_timestamp is None:
                first_timestamp = timestamp
            elif timestamp < first_timestamp:
                rejected_rows["timestamp_before_trace_start"] += 1
                continue
            if previous_timestamp is not None and timestamp < previous_timestamp:
                quality_warnings["out_of_order_timestamp"] += 1
            previous_timestamp = timestamp
            final_timestamp = max(final_timestamp, timestamp)
            window = (timestamp - first_timestamp) // window_seconds
            bucket = stable_bucket(str(request["key"]), bucket_count)
            operation = str(request["operation"])
            operation_counts[operation] += 1
            requests += 1
            if operation in READ_OPERATIONS:
                gets[window][bucket] += 1
                if int(request["ttl"]) != 0:
                    quality_warnings["read_with_nonzero_ttl"] += 1
            else:
                puts[window][bucket] += 1
            value_bytes[window][bucket] += int(request["key_size"]) + int(
                request["value_size"]
            )

    if first_timestamp is None or requests == 0:
        raise ValueError("no valid requests found in {}".format(path))
    window_count = (final_timestamp - first_timestamp) // window_seconds + 1
    get_windows = [gets[index] for index in range(window_count)]
    put_windows = [puts[index] for index in range(window_count)]
    byte_windows = [value_bytes[index] for index in range(window_count)]
    summary: Dict[str, object] = {
        "source": str(path),
        "total_rows": total_rows,
        "requests": requests,
        "accepted_rows": requests,
        "rejected_rows": int(sum(rejected_rows.values())),
        "rejected_rows_by_reason": dict(rejected_rows),
        "quality_warnings": dict(quality_warnings),
        "malformed_rows": int(sum(rejected_rows.values())),
        "first_timestamp": first_timestamp,
        "final_timestamp": final_timestamp,
        "duration_seconds": final_timestamp - first_timestamp + 1,
        "window_count": window_count,
        "operations": dict(operation_counts),
        "node_count": node_count,
        "bucket_count": bucket_count,
        "window_seconds": window_seconds,
    }
    return get_windows, put_windows, byte_windows, summary


def calibration_values(
    get_windows: Sequence[np.ndarray],
    put_windows: Sequence[np.ndarray],
    node_count: int,
    calibration_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    calibration_count = max(1, int(len(get_windows) * calibration_fraction))
    bucket_gets = np.concatenate(get_windows[:calibration_count])
    node_operations = []
    for get_counts, put_counts in zip(
        get_windows[:calibration_count], put_windows[:calibration_count]
    ):
        loads = np.zeros(node_count, dtype=np.int64)
        for bucket, operations in enumerate(get_counts + put_counts):
            loads[bucket % node_count] += operations
        node_operations.extend(loads.tolist())
    return bucket_gets, np.asarray(node_operations, dtype=np.int64)


def write_cluster_trace(
    output_path: Path,
    cluster_name: str,
    dataset_split: str,
    get_windows: Sequence[np.ndarray],
    put_windows: Sequence[np.ndarray],
    byte_windows: Sequence[np.ndarray],
    node_count: int,
    severe_quantile: float,
    capacity_quantile: float,
    calibration_fraction: float,
) -> Dict[str, object]:
    bucket_count = int(get_windows[0].shape[0])
    calibration_gets, calibration_node_operations = calibration_values(
        get_windows, put_windows, node_count, calibration_fraction
    )
    severe_threshold = max(1, int(math.ceil(np.quantile(calibration_gets, severe_quantile))))
    node_capacity = max(
        1, int(math.ceil(np.quantile(calibration_node_operations, capacity_quantile)))
    )
    calibration_count = max(1, int(len(get_windows) * calibration_fraction))
    calibration_request_counts = [
        int((get_counts + put_counts).sum())
        for get_counts, put_counts in zip(
            get_windows[:calibration_count], put_windows[:calibration_count]
        )
    ]
    typical_requests = max(1.0, float(np.median(calibration_request_counts)))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "trace_id", "pattern", "dataset_split", "node_count", "bucket_count",
        "window_id", "bucket_id",
        "requests_per_window", "severe_get_threshold", "get_count", "put_count",
        "read_ratio", "request_share", "home_node_logical_load_ratio",
        "mean_request_bytes", "get_to_threshold_ratio", "put_request_share",
        "cluster_request_rate_ratio", "bucket_request_to_average_ratio",
        "home_node_to_average_load_ratio",
    )
    severe_bucket_windows = 0
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for window, (get_counts, put_counts, request_bytes) in enumerate(
            zip(get_windows, put_windows, byte_windows)
        ):
            total_requests = int((get_counts + put_counts).sum())
            average_bucket_requests = total_requests / max(1, bucket_count)
            average_node_operations = total_requests / max(1, node_count)
            node_loads = np.zeros(node_count, dtype=np.int64)
            for bucket, operations in enumerate(get_counts + put_counts):
                node_loads[bucket % node_count] += operations
            for bucket in range(bucket_count):
                bucket_gets = int(get_counts[bucket])
                bucket_puts = int(put_counts[bucket])
                bucket_requests = bucket_gets + bucket_puts
                severe_bucket_windows += bucket_gets >= severe_threshold
                writer.writerow(
                    {
                        "trace_id": "twitter-{}".format(cluster_name),
                        "pattern": "twitter-production",
                        "dataset_split": dataset_split,
                        "node_count": node_count,
                        "bucket_count": bucket_count,
                        "window_id": window,
                        "bucket_id": bucket,
                        "requests_per_window": total_requests,
                        "severe_get_threshold": severe_threshold,
                        "get_count": bucket_gets,
                        "put_count": bucket_puts,
                        "read_ratio": bucket_gets / max(1, bucket_requests),
                        "request_share": bucket_requests / max(1, total_requests),
                        "home_node_logical_load_ratio": (
                            int(node_loads[bucket % node_count]) / node_capacity
                        ),
                        "mean_request_bytes": (
                            int(request_bytes[bucket]) / max(1, bucket_requests)
                        ),
                        "get_to_threshold_ratio": bucket_gets / severe_threshold,
                        "put_request_share": bucket_puts / max(1, total_requests),
                        "cluster_request_rate_ratio": total_requests / typical_requests,
                        "bucket_request_to_average_ratio": (
                            bucket_requests / max(1.0, average_bucket_requests)
                        ),
                        "home_node_to_average_load_ratio": (
                            int(node_loads[bucket % node_count]) /
                            max(1.0, average_node_operations)
                        ),
                    }
                )
    return {
        "trace_id": "twitter-{}".format(cluster_name),
        "dataset_split": dataset_split,
        "node_count": node_count,
        "bucket_count": bucket_count,
        "severe_get_threshold": severe_threshold,
        "node_capacity": node_capacity,
        "severe_bucket_windows": severe_bucket_windows,
        "output": str(output_path),
    }


def assigned_clusters(args: argparse.Namespace) -> Iterable[Tuple[str, str]]:
    seen = set()
    for split, values in (
        ("train", args.train_clusters),
        ("validation", args.validation_clusters),
        ("test", args.test_clusters),
    ):
        for value in values:
            cluster = normalize_cluster(value)
            if cluster in seen:
                raise ValueError("cluster {} is assigned more than once".format(cluster))
            seen.add(cluster)
            yield cluster, split


def convert(args: argparse.Namespace) -> None:
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    manifest = []
    for cluster, dataset_split in assigned_clusters(args):
        source = source_dir / cluster
        if not source.exists():
            raise FileNotFoundError("Twitter sample not found: {}".format(source))
        print("reading {} ({})".format(cluster, dataset_split), flush=True)
        get_windows, put_windows, byte_windows, source_summary = parse_cluster(
            source,
            args.bucket_count,
            args.node_count,
            args.window_seconds,
        )
        output_summary = write_cluster_trace(
            output_dir / "twitter-{}.csv".format(cluster),
            cluster,
            dataset_split,
            get_windows,
            put_windows,
            byte_windows,
            args.node_count,
            args.severe_quantile,
            args.capacity_quantile,
            args.calibration_fraction,
        )
        row = {**source_summary, **output_summary}
        manifest.append(row)
        print(
            "  windows={window_count} requests={requests} severe_threshold="
            "{severe_get_threshold} severe_windows={severe_bucket_windows}".format(**row),
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2)
    print("manifest={}".format(output_dir / "manifest.json"))


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=root / "third_party" / "cache-trace" / "samples" / "2020Mar",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "data" / "traces" / "twitter" / "raw",
    )
    parser.add_argument("--train-clusters", nargs="+", required=True)
    parser.add_argument("--validation-clusters", nargs="+", required=True)
    parser.add_argument("--test-clusters", nargs="+", required=True)
    parser.add_argument("--bucket-count", type=int, default=64)
    parser.add_argument("--node-count", type=int, default=5)
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument("--severe-quantile", type=float, default=0.99)
    parser.add_argument("--capacity-quantile", type=float, default=0.95)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    args = parser.parse_args()
    if args.bucket_count < 2 or args.node_count < 2 or args.window_seconds < 1:
        parser.error("bucket-count, node-count, and window-seconds must be positive")
    if not 0.0 < args.severe_quantile < 1.0:
        parser.error("severe-quantile must be between 0 and 1")
    if not 0.0 < args.capacity_quantile < 1.0:
        parser.error("capacity-quantile must be between 0 and 1")
    if not 0.0 < args.calibration_fraction <= 0.5:
        parser.error("calibration-fraction must be in (0, 0.5]")
    return args


if __name__ == "__main__":
    convert(parse_args())
