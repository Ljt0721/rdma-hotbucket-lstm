#!/usr/bin/env python3
"""Replay chronological Twitter test windows under the four main policies."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


POLICIES = ("no-action", "reactive", "recent-window", "lstm")


def parse_summary(stdout: str) -> Dict[str, str]:
    return {
        key.strip(): value.strip()
        for line in stdout.splitlines()
        if "=" in line
        for key, value in (line.split("=", 1),)
    }


def prediction_trace_ids(path: Path) -> set[str]:
    with path.open("r", newline="", encoding="utf-8") as source:
        return {row["trace_id"] for row in csv.DictReader(source)}


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--executable", type=Path, default=root / "build-hybrid" / "hotbucket_sim.exe"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "data" / "traces" / "twitter" / "raw" / "manifest.json",
    )
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--prediction-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-dataset-dir", type=Path)
    parser.add_argument("--evaluation-start-fraction", type=float, default=0.85)
    parser.add_argument("--evaluation-end-fraction", type=float, default=1.0)
    parser.add_argument("--lstm-min-probability", type=float, default=0.97)
    parser.add_argument("--lstm-inference-cost-ms", type=float, default=0.7445)
    parser.add_argument("--lstm-min-placement-utility-ms", type=float, default=0.0)
    parser.add_argument(
        "--policies", nargs="+", choices=POLICIES, default=list(POLICIES)
    )
    parser.add_argument(
        "--lstm-hybrid-mode",
        choices=("none", "candidate", "veto", "residual", "guarded-residual"),
        default="none",
    )
    parser.add_argument("--replica-ttl", type=int, default=3)
    parser.add_argument("--bucket-size-mib", type=float, default=4.0)
    parser.add_argument("--copy-bandwidth-mib-per-ms", type=float, default=0.012051368554152328)
    parser.add_argument("--metadata-cost-ms", type=float, default=2.33723710530255)
    args = parser.parse_args()
    if not 0.0 <= args.evaluation_start_fraction < args.evaluation_end_fraction <= 1.0:
        raise ValueError("evaluation fractions must satisfy 0 <= start < end <= 1")
    if "no-action" not in args.policies or "recent-window" not in args.policies:
        raise ValueError("policy selection must include no-action and recent-window")

    executable = args.executable.resolve()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trace_dir = args.trace_dir.resolve() if args.trace_dir else manifest_path.parent
    predictions = args.prediction_file.resolve()
    prediction_argument = predictions.relative_to(root)
    output_dir = args.output_dir.resolve()
    predicted_traces = prediction_trace_ids(predictions)
    excluded_traces = set()
    if args.exclude_dataset_dir is not None:
        dataset_metadata = json.loads(
            (args.exclude_dataset_dir.resolve() / "metadata.json").read_text(
                encoding="utf-8"
            )
        )
        excluded_traces = {
            Path(path).stem for path in dataset_metadata.get("source_files", [])
        }
    traces = [
        row
        for row in manifest
        if row["trace_id"] in predicted_traces and row["trace_id"] not in excluded_traces
    ]
    if not traces:
        raise ValueError("prediction file has no trace represented in the manifest")
    output_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, object]] = []
    for trace_index, trace in enumerate(traces, start=1):
        trace_id = str(trace["trace_id"])
        trace_path = trace_dir / f"{trace_id}.csv"
        trace_argument = trace_path.relative_to(root)
        evaluation_start = int(int(trace["window_count"]) * args.evaluation_start_fraction)
        evaluation_end = int(int(trace["window_count"]) * args.evaluation_end_fraction)
        evaluation_end = max(evaluation_start + 1, evaluation_end)
        trace_results = []
        for policy in args.policies:
            result_path = output_dir / "runs" / trace_id / f"{policy}.csv"
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_argument = result_path.relative_to(root)
            command = [
                str(executable),
                "--policy", policy,
                "--workload-trace", str(trace_argument),
                "--nodes", str(trace["node_count"]),
                "--buckets", str(trace["bucket_count"]),
                "--node-capacity", str(trace["node_capacity"]),
                "--evaluation-start-window", str(evaluation_start),
                "--evaluation-end-window", str(evaluation_end),
                "--replica-ttl", str(args.replica_ttl),
                "--bucket-size-mib", str(args.bucket_size_mib),
                "--copy-bandwidth-mib-per-ms", str(args.copy_bandwidth_mib_per_ms),
                "--metadata-cost-ms", str(args.metadata_cost_ms),
                "--output", str(result_argument),
            ]
            if policy == "lstm":
                command.extend([
                    "--prediction-file", str(prediction_argument),
                    "--lstm-min-probability", str(args.lstm_min_probability),
                    "--lstm-min-predicted-get-ratio", "0",
                    "--lstm-inference-cost-ms", str(args.lstm_inference_cost_ms),
                    "--lstm-hybrid-mode", args.lstm_hybrid_mode,
                    "--lstm-min-placement-utility-ms",
                    str(args.lstm_min_placement_utility_ms),
                ])
            started = time.perf_counter()
            completed = subprocess.run(
                command, cwd=root, check=True, capture_output=True, text=True
            )
            summary = parse_summary(completed.stdout)
            trace_results.append({
                "trace_id": trace_id,
                "policy": policy,
                "evaluated_windows": int(summary["windows"]),
                "total_completion_ms": float(summary["total_completion_ms"]),
                "max_node_load_ratio": float(summary["max_node_load_ratio"]),
                "copies": int(summary["copies"]),
                "wall_seconds": time.perf_counter() - started,
                "result_csv": str(result_argument),
            })
        by_policy = {str(row["policy"]): row for row in trace_results}
        no_action = float(by_policy["no-action"]["total_completion_ms"])
        recent = float(by_policy["recent-window"]["total_completion_ms"])
        for row in trace_results:
            completion = float(row["total_completion_ms"])
            row["improvement_vs_no_action_pct"] = (no_action - completion) / no_action * 100.0
            row["improvement_vs_recent_pct"] = (recent - completion) / recent * 100.0
            results.append(row)
        message = "[{}/{}] {} windows={} recent={:+.2f}%".format(
            trace_index,
            len(traces),
            trace_id,
            by_policy["no-action"]["evaluated_windows"],
            by_policy["recent-window"]["improvement_vs_no_action_pct"],
        )
        if "lstm" in by_policy:
            message += " lstm={:+.2f}%".format(
                by_policy["lstm"]["improvement_vs_recent_pct"]
            )
        print(message, flush=True)

    write_csv(output_dir / "summary.csv", results)
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in results:
        grouped[str(row["policy"])].append(row)
    aggregate = []
    for policy in args.policies:
        rows = grouped[policy]
        aggregate.append({
            "policy": policy,
            "traces": len(rows),
            "mean_completion_ms": statistics.fmean(
                float(row["total_completion_ms"]) for row in rows
            ),
            "sum_completion_ms": sum(float(row["total_completion_ms"]) for row in rows),
            "mean_improvement_vs_no_action_pct": statistics.fmean(
                float(row["improvement_vs_no_action_pct"]) for row in rows
            ),
            "mean_improvement_vs_recent_pct": statistics.fmean(
                float(row["improvement_vs_recent_pct"]) for row in rows
            ),
            "mean_copies": statistics.fmean(float(row["copies"]) for row in rows),
            "wins_vs_recent": sum(
                float(row["improvement_vs_recent_pct"]) > 1e-9 for row in rows
            ),
        })
    write_csv(output_dir / "aggregate.csv", aggregate)
    settings = {
        "selection": "traces with at least one chronological test prediction",
        "evaluation_start_fraction": args.evaluation_start_fraction,
        "evaluation_end_fraction": args.evaluation_end_fraction,
        "lstm_min_probability": args.lstm_min_probability,
        "lstm_inference_cost_ms": args.lstm_inference_cost_ms,
        "lstm_hybrid_mode": args.lstm_hybrid_mode,
        "lstm_min_placement_utility_ms": args.lstm_min_placement_utility_ms,
        "policies": args.policies,
        "copy_cost": {
            "bucket_size_mib": args.bucket_size_mib,
            "bandwidth_mib_per_ms": args.copy_bandwidth_mib_per_ms,
            "fixed_ms": args.metadata_cost_ms,
        },
        "traces": [str(row["trace_id"]) for row in traces],
        "excluded_traces": sorted(excluded_traces),
    }
    (output_dir / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print("summary={}".format(output_dir / "summary.csv"))
    print("aggregate={}".format(output_dir / "aggregate.csv"))


if __name__ == "__main__":
    main()
