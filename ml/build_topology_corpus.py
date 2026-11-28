"""Map one production request stream into several held-out cluster topologies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from ml.import_twitter_trace import (
    normalize_cluster,
    parse_cluster,
    write_cluster_trace,
)


Topology = Tuple[int, int]


def parse_topology(value: str) -> Topology:
    try:
        node_text, bucket_text = value.lower().replace("x", ":").split(":", 1)
        node_count = int(node_text)
        bucket_count = int(bucket_text)
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(
            "topology must be NODE_COUNT:BUCKET_COUNT, for example 4:64"
        ) from error
    if node_count < 2 or bucket_count < 2:
        raise argparse.ArgumentTypeError("node and bucket counts must both be at least 2")
    return node_count, bucket_count


def assigned_topologies(args: argparse.Namespace) -> Iterable[Tuple[str, Topology]]:
    seen = set()
    for split, topologies in (
        ("train", args.train_topologies),
        ("validation", args.validation_topologies),
        ("test", args.test_topologies),
    ):
        for topology in topologies:
            if topology in seen:
                raise ValueError("topology {}:{} is assigned more than once".format(*topology))
            seen.add(topology)
            yield split, topology


def build_corpus(args: argparse.Namespace) -> List[Dict[str, object]]:
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    assignments = list(assigned_topologies(args))
    manifest: List[Dict[str, object]] = []

    for cluster_value in args.clusters:
        cluster = normalize_cluster(cluster_value)
        source = source_dir / cluster
        if not source.exists():
            raise FileNotFoundError("Twitter sample not found: {}".format(source))
        for split, (node_count, bucket_count) in assignments:
            topology_name = "{}-n{}-b{}".format(cluster, node_count, bucket_count)
            print("reading {} ({})".format(topology_name, split), flush=True)
            get_windows, put_windows, byte_windows, source_summary = parse_cluster(
                source,
                bucket_count,
                node_count,
                args.window_seconds,
            )
            output_summary = write_cluster_trace(
                output_dir / "twitter-{}.csv".format(topology_name),
                topology_name,
                split,
                get_windows,
                put_windows,
                byte_windows,
                node_count,
                args.severe_quantile,
                args.capacity_quantile,
                args.calibration_fraction,
            )
            row = {
                **source_summary,
                **output_summary,
                "base_cluster": cluster,
                "topology": "{}:{}".format(node_count, bucket_count),
            }
            manifest.append(row)
            print(
                "  windows={window_count} candidates={severe_bucket_windows} "
                "threshold={severe_get_threshold}".format(**row),
                flush=True,
            )

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2)
    print("manifest={}".format(output_dir / "manifest.json"))
    return manifest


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
        default=root / "data" / "traces" / "twitter" / "topology",
    )
    parser.add_argument("--clusters", nargs="+", default=("045",))
    parser.add_argument(
        "--train-topologies",
        nargs="+",
        type=parse_topology,
        default=((2, 32), (4, 64), (8, 128)),
    )
    parser.add_argument(
        "--validation-topologies",
        nargs="+",
        type=parse_topology,
        default=((3, 48),),
    )
    parser.add_argument(
        "--test-topologies",
        nargs="+",
        type=parse_topology,
        default=((5, 80), (7, 112)),
    )
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument("--severe-quantile", type=float, default=0.99)
    parser.add_argument("--capacity-quantile", type=float, default=0.95)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    args = parser.parse_args()
    if args.window_seconds < 1:
        parser.error("window-seconds must be positive")
    if not 0.0 < args.severe_quantile < 1.0:
        parser.error("severe-quantile must be between 0 and 1")
    if not 0.0 < args.capacity_quantile < 1.0:
        parser.error("capacity-quantile must be between 0 and 1")
    if not 0.0 < args.calibration_fraction <= 0.5:
        parser.error("calibration-fraction must be in (0, 0.5]")
    return args


if __name__ == "__main__":
    build_corpus(parse_args())
