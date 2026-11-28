#!/usr/bin/env python3
"""Compare predicted copy utility with paired counterfactual labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ml.train_utility_gbdt import utility_metrics


def load_values(path: Path, value_column: str) -> dict[tuple[str, int, int], float]:
    values = {}
    with path.open("r", newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (row["trace_id"], int(row["window_id"]), int(row["bucket_id"]))
            values[key] = float(row[value_column])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-window", type=int, default=0)
    args = parser.parse_args()

    actual = load_values(args.labels.resolve(), "oracle_utility_ms")
    predicted = load_values(args.predictions.resolve(), "predicted_oracle_utility_ms")
    keys = sorted(
        key for key in actual.keys() & predicted.keys() if key[1] >= args.minimum_window
    )
    if not keys:
        raise ValueError("labels and predictions have no matching rows")
    actual_values = np.asarray([actual[key] for key in keys], dtype=np.float64)
    predicted_values = np.asarray([predicted[key] for key in keys], dtype=np.float64)
    result = {
        "matched_rows": len(keys),
        "label_rows": len(actual),
        "prediction_rows": len(predicted),
        "minimum_window": args.minimum_window,
        **utility_metrics(actual_values, predicted_values),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
