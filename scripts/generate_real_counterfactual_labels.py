#!/usr/bin/env python3
"""Generate counterfactual copy-utility labels for aggregated real traces."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np


def dataset_trace_ids(dataset_dir: Path) -> Set[str]:
    trace_ids: Set[str] = set()
    for split in ("train", "validation", "test"):
        path = dataset_dir / f"{split}.npz"
        if path.exists():
            values = np.load(path, allow_pickle=True)["trace_id"]
            trace_ids.update(str(value) for value in values.tolist())
    return trace_ids


def calibrated_cost(path: Path, percentile: str) -> Tuple[float, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    model = report["cost_models"][f"{percentile}_end_to_end"]
    return float(model["fixed_cost_ms"]), float(model["copy_bandwidth_mib_per_ms"])


def relative_to_root(path: Path, root: Path) -> Path:
    return path.resolve().relative_to(root.resolve())


def run_trace(
    root: Path,
    executable: Path,
    trace_dir: Path,
    output_dir: Path,
    row: Dict[str, object],
    args: argparse.Namespace,
    fixed_cost_ms: float,
    bandwidth_mib_per_ms: float,
) -> Tuple[str, Path]:
    trace_id = str(row["trace_id"])
    trace_path = trace_dir / f"{trace_id}.csv"
    output_path = output_dir / f"{trace_id}.csv"
    command = [
        str(relative_to_root(executable, root)),
        "--counterfactual-labels",
        "--counterfactual-horizon", str(args.horizon),
        "--counterfactual-stateful",
        "--counterfactual-prehot-top-k", str(args.prehot_top_k),
        "--counterfactual-prehot-min-current-ratio", str(args.prehot_min_current_ratio),
        "--workload-trace", str(relative_to_root(trace_path, root)),
        "--nodes", str(row["node_count"]),
        "--buckets", str(row["bucket_count"]),
        "--entities", str(row["bucket_count"]),
        "--node-capacity", str(row["node_capacity"]),
        "--bucket-size-mib", str(args.bucket_size_mib),
        "--copy-bandwidth-mib-per-ms", str(bandwidth_mib_per_ms),
        "--metadata-cost-ms", str(fixed_cost_ms),
        "--output", str(relative_to_root(output_path, root)),
    ]
    subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
    if not output_path.exists():
        raise RuntimeError(f"counterfactual output was not created for {trace_id}")
    return trace_id, output_path


def combine_labels(
    rows: Iterable[Dict[str, object]], completed: Dict[str, Path], output_path: Path
) -> Tuple[int, int]:
    label_count = 0
    positive_count = 0
    expected_fields: List[str] = []
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for row in rows:
            trace_id = str(row["trace_id"])
            with completed[trace_id].open("r", newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                fields = list(reader.fieldnames or [])
                if writer is None:
                    expected_fields = fields
                    writer = csv.DictWriter(output, fieldnames=fields)
                    writer.writeheader()
                elif fields != expected_fields:
                    raise ValueError(f"counterfactual columns differ for {trace_id}")
                for label in reader:
                    writer.writerow(label)
                    label_count += 1
                    positive_count += int(label["copy_beneficial"])
    return label_count, positive_count


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--executable", type=Path, default=root / "build-hybrid" / "hotbucket_sim.exe"
    )
    parser.add_argument(
        "--manifest", type=Path, default=root / "data/traces/twitter/raw/manifest.json"
    )
    parser.add_argument(
        "--trace-dir", type=Path, default=root / "data/traces/twitter/raw"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--rdma-calibration",
        type=Path,
        default=root / "results/rdma-calibration/summary.json",
    )
    parser.add_argument("--calibration-percentile", choices=("p50", "p95"), default="p50")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--prehot-top-k", type=int, default=2)
    parser.add_argument("--prehot-min-current-ratio", type=float, default=0.25)
    parser.add_argument("--bucket-size-mib", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    selected_ids = dataset_trace_ids(args.dataset_dir.resolve())
    manifest = json.loads(args.manifest.resolve().read_text(encoding="utf-8"))
    rows = [row for row in manifest if str(row["trace_id"]) in selected_ids]
    missing = selected_ids.difference(str(row["trace_id"]) for row in rows)
    if missing:
        raise ValueError(f"dataset traces missing from manifest: {sorted(missing)}")
    if not rows:
        raise ValueError("dataset and manifest have no common traces")
    if args.horizon < 1 or args.prehot_top_k < 1 or args.workers < 1:
        raise ValueError("horizon, prehot-top-k, and workers must be positive")

    fixed_cost_ms, bandwidth_mib_per_ms = calibrated_cost(
        args.rdma_calibration.resolve(), args.calibration_percentile
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    completed: Dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                run_trace,
                root,
                args.executable.resolve(),
                args.trace_dir.resolve(),
                output_dir,
                row,
                args,
                fixed_cost_ms,
                bandwidth_mib_per_ms,
            ): str(row["trace_id"])
            for row in rows
        }
        for index, future in enumerate(as_completed(futures), start=1):
            trace_id, path = future.result()
            completed[trace_id] = path
            print(f"[{index}/{len(rows)}] {trace_id}", flush=True)

    combined_path = output_dir / "labels.csv"
    labels, positives = combine_labels(rows, completed, combined_path)
    metadata = {
        "source": "public Twitter cache request traces replayed in the local simulator",
        "trace_count": len(rows),
        "trace_ids": [str(row["trace_id"]) for row in rows],
        "labels": labels,
        "beneficial_labels": positives,
        "beneficial_ratio": positives / labels if labels else 0.0,
        "horizon_windows": args.horizon,
        "stateful": True,
        "state_policy": "recent-window",
        "prehot_top_k": args.prehot_top_k,
        "prehot_min_current_ratio": args.prehot_min_current_ratio,
        "bucket_size_mib": args.bucket_size_mib,
        "copy_cost": {
            "calibration": str(args.rdma_calibration.resolve()),
            "percentile": args.calibration_percentile,
            "fixed_cost_ms": fixed_cost_ms,
            "copy_bandwidth_mib_per_ms": bandwidth_mib_per_ms,
        },
        "claim_boundary": (
            "Real request counts are preserved, but bucket placement and copy outcomes are "
            "counterfactual simulator results rather than Twitter production measurements."
        ),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"labels={labels}")
    print(f"beneficial={positives}")
    print(f"combined={combined_path}")


if __name__ == "__main__":
    main()
