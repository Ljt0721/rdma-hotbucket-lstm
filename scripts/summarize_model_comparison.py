#!/usr/bin/env python3
"""Combine frozen-model replays and compute paired model comparisons."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


DEFAULT_MODELS = (
    "lstm",
    "tcn",
    "tsmixer",
    "dlinear",
    "lightgbm",
    "lightgbm-duration",
    "utility-lightgbm-direct",
    "utility-lightgbm-compact",
    "utility-lstm",
)
BASELINES = ("no-action", "reactive", "recent-window")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty comparison table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_mean_interval(
    values: Sequence[float], resamples: int = 10000, seed: int = 2026
) -> Tuple[float, float]:
    generator = random.Random(seed)
    means = [
        statistics.fmean(values[generator.randrange(len(values))] for _ in values)
        for _ in range(resamples)
    ]
    means.sort()
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def load_results(
    input_dir: Path, model_names: Iterable[str]
) -> Tuple[Dict[str, Dict[str, Dict[str, object]]], Dict[str, Dict[str, object]]]:
    learned: Dict[str, Dict[str, Dict[str, object]]] = {}
    baseline_reference: Dict[str, Dict[str, object]] = {}

    for model_name in model_names:
        rows = read_csv(input_dir / model_name / "summary.csv")
        by_trace_policy = {
            (row["trace_id"], row["policy"]): row for row in rows
        }
        trace_ids = sorted({row["trace_id"] for row in rows})
        learned[model_name] = {}

        for trace_id in trace_ids:
            learned_row = dict(by_trace_policy[(trace_id, "lstm")])
            learned_row["policy"] = model_name
            learned[model_name][trace_id] = learned_row

            for baseline in BASELINES:
                row = dict(by_trace_policy[(trace_id, baseline)])
                key = "{}:{}".format(trace_id, baseline)
                if key not in baseline_reference:
                    baseline_reference[key] = row
                    continue
                expected = float(baseline_reference[key]["total_completion_ms"])
                observed = float(row["total_completion_ms"])
                if abs(expected - observed) > 1e-9:
                    raise ValueError(
                        "baseline mismatch for {} in {}: {} != {}".format(
                            key, model_name, observed, expected
                        )
                    )

    return learned, baseline_reference


def index_baselines(
    baseline_reference: Mapping[str, Dict[str, object]]
) -> Dict[str, Dict[str, Dict[str, object]]]:
    indexed: Dict[str, Dict[str, Dict[str, object]]] = {
        policy: {} for policy in BASELINES
    }
    for key, row in baseline_reference.items():
        trace_id, policy = key.rsplit(":", 1)
        indexed[policy][trace_id] = row
    return indexed


def aggregate_method(
    method: str, rows: Mapping[str, Dict[str, object]]
) -> Dict[str, object]:
    times = [float(row["total_completion_ms"]) for row in rows.values()]
    copies = [float(row["copies"]) for row in rows.values()]
    improvements = [
        float(row["improvement_vs_no_action_pct"]) for row in rows.values()
    ]
    return {
        "method": method,
        "traces": len(rows),
        "mean_completion_ms": statistics.fmean(times),
        "median_completion_ms": statistics.median(times),
        "mean_improvement_vs_no_action_pct": statistics.fmean(improvements),
        "mean_copies": statistics.fmean(copies),
        "wins_vs_no_action": sum(value > 0.0 for value in improvements),
    }


def compare(
    method: str,
    method_rows: Mapping[str, Dict[str, object]],
    comparator: str,
    comparator_rows: Mapping[str, Dict[str, object]],
) -> Dict[str, object]:
    if set(method_rows) != set(comparator_rows):
        raise ValueError("paired comparison requires identical trace IDs")
    differences = []
    for trace_id in sorted(method_rows):
        method_time = float(method_rows[trace_id]["total_completion_ms"])
        comparator_time = float(comparator_rows[trace_id]["total_completion_ms"])
        differences.append((comparator_time - method_time) / comparator_time * 100.0)
    lower, upper = bootstrap_mean_interval(differences)
    return {
        "method": method,
        "comparator": comparator,
        "traces": len(differences),
        "mean_relative_improvement_pct": statistics.fmean(differences),
        "median_relative_improvement_pct": statistics.median(differences),
        "bootstrap_95_lower_pct": lower,
        "bootstrap_95_upper_pct": upper,
        "wins": sum(value > 1e-9 for value in differences),
        "ties": sum(abs(value) <= 1e-9 for value in differences),
        "losses": sum(value < -1e-9 for value in differences),
    }


def pattern_rows(
    methods: Mapping[str, Mapping[str, Dict[str, object]]]
) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for method, rows in methods.items():
        groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for row in rows.values():
            groups[str(row["pattern"])].append(row)
        for pattern, group in sorted(groups.items()):
            output.append(
                {
                    "pattern": pattern,
                    "method": method,
                    "traces": len(group),
                    "mean_completion_ms": statistics.fmean(
                        float(row["total_completion_ms"]) for row in group
                    ),
                    "mean_copies": statistics.fmean(float(row["copies"]) for row in group),
                    "wins_vs_no_action": sum(
                        float(row["improvement_vs_no_action_pct"]) > 0.0
                        for row in group
                    ),
                }
            )
    return output


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=root / "results" / "model-comparison" / "confirmation",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "model-comparison" / "combined",
    )
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()

    learned, raw_baselines = load_results(args.input_dir.resolve(), args.models)
    baselines = index_baselines(raw_baselines)
    methods: Dict[str, Mapping[str, Dict[str, object]]] = {
        **baselines,
        **learned,
    }

    ranking = sorted(
        (aggregate_method(name, rows) for name, rows in methods.items()),
        key=lambda row: float(row["mean_completion_ms"]),
    )
    comparisons = []
    for model_name in args.models:
        for comparator in ("recent-window", "reactive", "lstm"):
            if model_name == comparator:
                continue
            comparisons.append(
                compare(
                    model_name,
                    learned[model_name],
                    comparator,
                    learned[comparator] if comparator in learned else baselines[comparator],
                )
            )

    output_dir = args.output_dir.resolve()
    write_csv(output_dir / "ranking.csv", ranking)
    write_csv(output_dir / "paired_comparisons.csv", comparisons)
    write_csv(output_dir / "patterns.csv", pattern_rows(methods))

    print("baselines_verified={}".format(len(raw_baselines)))
    print("traces={}".format(len(next(iter(learned.values())))))
    print("ranking={}".format(output_dir / "ranking.csv"))
    for row in ranking:
        print(
            "{:<18} mean={:10.3f} ms copies={:5.2f}".format(
                row["method"],
                float(row["mean_completion_ms"]),
                float(row["mean_copies"]),
            )
        )


if __name__ == "__main__":
    main()
