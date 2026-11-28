"""Export counterfactual-utility LightGBM predictions for the C++ policy."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ml.predict_gbdt import load_inputs
from ml.utility_model import (
    load_utility_bundle,
    predict_compact_utility_bundle,
    predict_utility_bundle,
)


def predict(args: argparse.Namespace) -> None:
    bundle = load_utility_bundle(args.checkpoint.resolve())
    x, rows = load_inputs(args, bundle)
    if args.compact:
        utility_ms, predicted_gets = predict_compact_utility_bundle(bundle, x)
        probability = (utility_ms > 0.0).astype(np.float64)
    else:
        probability, utility_ms, share, _duration = predict_utility_bundle(bundle, x)
        predicted_gets = np.asarray([
            share[index] * float(row["requests_per_window"])
            for index, row in enumerate(rows)
        ])
        if args.decision_source == "classifier":
            utility_ms = probability.copy()
        elif args.decision_source == "regression":
            probability = np.ones_like(probability)
    maximum_horizon = int(bundle["prediction_horizon_windows"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        fields = (
            "trace_id", "window_id", "bucket_id", "hotspot_probability",
            "predicted_gets", "benefit_horizon_windows",
            "requires_current_hotspot", "predicted_oracle_utility_ms",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            predicted_probability = (
                float(probability[index]) if utility_ms[index] > 0.0 else 0.0
            )
            writer.writerow({
                "trace_id": row["trace_id"],
                "window_id": row["window_id"],
                "bucket_id": row["bucket_id"],
                "hotspot_probability": predicted_probability,
                "predicted_gets": float(predicted_gets[index]),
                "benefit_horizon_windows": maximum_horizon,
                "requires_current_hotspot": 1,
                "predicted_oracle_utility_ms": float(utility_ms[index]),
            })
    print("architecture={}".format(
        "{}-compact".format(bundle["architecture"])
        if args.compact
        else bundle["architecture"]
    ))
    print("predictions={}".format(len(rows)))
    print("positive_utility_predictions={}".format(int(np.sum(utility_ms > 0.0))))
    print("csv={}".format(args.output))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-dir", type=Path)
    source.add_argument("--raw-dir", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument(
        "--decision-source",
        choices=("both", "classifier", "regression"),
        default="both",
    )
    return parser.parse_args()


if __name__ == "__main__":
    predict(parse_args())
