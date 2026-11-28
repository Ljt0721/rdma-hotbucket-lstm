#!/usr/bin/env python3
"""Generate paired copy/no-copy utility labels for every observed hotspot."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple


def relative_to_root(path: Path, root: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return path.resolve()


def calibrated_cost(path: Path, percentile: str) -> Tuple[float, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    model = report["cost_models"]["{}_end_to_end".format(percentile)]
    return float(model["fixed_cost_ms"]), float(model["copy_bandwidth_mib_per_ms"])


def run_trace(
    root: Path,
    executable: Path,
    output_dir: Path,
    row: Dict[str, str],
    args: argparse.Namespace,
) -> Tuple[str, Path]:
    output_path = output_dir / "{}.csv".format(row["trace_id"])
    command = [
        str(relative_to_root(executable, root)),
        "--counterfactual-labels",
        "--counterfactual-horizon", str(args.horizon),
        "--trace-id", row["trace_id"],
        "--workload-pattern", row["pattern"],
        "--nodes", str(args.nodes),
        "--buckets", str(args.buckets),
        "--entities", str(args.entities),
        "--windows", row["windows"],
        "--requests", row["requests_per_window"],
        "--node-capacity", row["node_capacity"],
        "--hotspot-duration", row["hotspot_duration"],
        "--read-ratio", row["read_ratio"],
        "--hotspot-share", row["hotspot_share"],
        "--threshold", row["severe_get_threshold"],
        "--seed", row["seed"],
        "--bucket-size-mib", str(args.bucket_size_mib),
        "--copy-bandwidth-mib-per-ms", str(args.copy_bandwidth_mib_per_ms),
        "--metadata-cost-ms", str(args.metadata_cost_ms),
        "--output", str(relative_to_root(output_path, root)),
    ]
    if args.stateful:
        command.append("--counterfactual-stateful")
    if args.prehot_top_k > 0:
        command.extend(
            [
                "--counterfactual-prehot-top-k", str(args.prehot_top_k),
                "--counterfactual-prehot-min-current-ratio",
                str(args.prehot_min_current_ratio),
            ]
        )
    completed = subprocess.run(
        command,
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    if not output_path.exists():
        raise RuntimeError(
            "counterfactual output was not created for {}:\n{}".format(
                row["trace_id"], completed.stdout
            )
        )
    return row["trace_id"], output_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=root / "build" / "hotbucket_sim.exe")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rdma-calibration", type=Path, required=True)
    parser.add_argument("--calibration-percentile", choices=("p50", "p95"), default="p50")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--nodes", type=int, default=5)
    parser.add_argument("--buckets", type=int, default=64)
    parser.add_argument("--entities", type=int, default=10)
    parser.add_argument("--bucket-size-mib", type=float, default=4.0)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--max-traces", type=int, default=0)
    parser.add_argument("--stateful", action="store_true")
    parser.add_argument("--prehot-top-k", type=int, default=0)
    parser.add_argument("--prehot-min-current-ratio", type=float, default=0.25)
    args = parser.parse_args()

    if args.horizon < 1 or args.workers < 1 or args.prehot_top_k < 0:
        raise ValueError("horizon and workers must be positive; top-k cannot be negative")
    if not 0.0 <= args.prehot_min_current_ratio <= 1.0:
        raise ValueError("pre-hot minimum current ratio must be in [0, 1]")
    args.metadata_cost_ms, args.copy_bandwidth_mib_per_ms = calibrated_cost(
        args.rdma_calibration.resolve(), args.calibration_percentile
    )
    with args.manifest.resolve().open("r", newline="", encoding="utf-8") as source:
        traces = list(csv.DictReader(source))
    if args.max_traces > 0:
        traces = traces[: args.max_traces]
    if not traces:
        raise ValueError("manifest contains no traces")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    executable = args.executable.resolve()
    completed_paths: Dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_trace, root, executable, output_dir, row, args): row["trace_id"]
            for row in traces
        }
        for index, future in enumerate(as_completed(futures), 1):
            trace_id, path = future.result()
            completed_paths[trace_id] = path
            print("[{}/{}] {}".format(index, len(traces), trace_id))

    combined_path = output_dir / "labels.csv"
    fieldnames: List[str] = []
    label_count = 0
    positive_count = 0
    with combined_path.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for row in traces:
            with completed_paths[row["trace_id"]].open(
                "r", newline="", encoding="utf-8"
            ) as source:
                reader = csv.DictReader(source)
                if writer is None:
                    fieldnames = list(reader.fieldnames or [])
                    writer = csv.DictWriter(output, fieldnames=fieldnames)
                    writer.writeheader()
                elif list(reader.fieldnames or []) != fieldnames:
                    raise ValueError("counterfactual CSV columns do not match")
                for label in reader:
                    writer.writerow(label)
                    label_count += 1
                    positive_count += int(label["copy_beneficial"])

    metadata = {
        "manifest": str(args.manifest.resolve()),
        "traces": len(traces),
        "labels": label_count,
        "beneficial_labels": positive_count,
        "beneficial_ratio": positive_count / label_count if label_count else 0.0,
        "horizon_windows": args.horizon,
        "nodes": args.nodes,
        "buckets": args.buckets,
        "entities": args.entities,
        "bucket_size_mib": args.bucket_size_mib,
        "copy_cost": {
            "calibration": str(args.rdma_calibration.resolve()),
            "percentile": args.calibration_percentile,
            "fixed_cost_ms": args.metadata_cost_ms,
            "copy_bandwidth_mib_per_ms": args.copy_bandwidth_mib_per_ms,
        },
        "label_definition": (
            "no-copy future completion minus the best forced-copy future completion "
            "from the current recent-window policy state"
            if args.stateful
            else "no-copy future completion minus the best isolated forced-copy future completion"
        ),
        "stateful": args.stateful,
        "state_policy": "recent-window" if args.stateful else "none",
        "prehot_top_k": args.prehot_top_k,
        "prehot_min_current_ratio": args.prehot_min_current_ratio,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("labels={}".format(label_count))
    print("beneficial={}".format(positive_count))
    print("combined={}".format(combined_path))


if __name__ == "__main__":
    main()
