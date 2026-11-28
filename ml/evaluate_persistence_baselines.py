"""Evaluate simple persistence rules on an untouched dataset split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict

import numpy as np

from ml.dataset import load_split


def classification_metrics(labels: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    actual = labels >= 0.5
    predicted = predicted.astype(bool)
    true_positive = int(np.logical_and(actual, predicted).sum())
    false_positive = int(np.logical_and(~actual, predicted).sum())
    false_negative = int(np.logical_and(actual, ~predicted).sum())
    true_negative = int(np.logical_and(~actual, ~predicted).sum())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "copy_decisions": true_positive + false_positive,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def load_prediction_probabilities(
    path: Path, split: Dict[str, np.ndarray]
) -> np.ndarray:
    stored = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (
                row["trace_id"],
                int(row["bucket_id"]),
                int(row["target_window"]),
            )
            stored[key] = float(row["predicted_hotspot_probability"])
    probabilities = []
    for trace_id, bucket_id, target_window in zip(
        split["trace_id"], split["bucket_id"], split["target_window"]
    ):
        key = (str(trace_id), int(bucket_id), int(target_window))
        if key not in stored:
            raise ValueError("prediction CSV has no row for {}".format(key))
        probabilities.append(stored[key])
    return np.asarray(probabilities, dtype=np.float32)


def evaluate(args: argparse.Namespace) -> Dict[str, object]:
    dataset_dir = args.dataset_dir.resolve()
    with (dataset_dir / "metadata.json").open(encoding="utf-8") as source:
        metadata = json.load(source)
    split = load_split(dataset_dir, args.split)
    feature_names = metadata["feature_names"]
    try:
        ratio_index = feature_names.index("get_to_threshold_ratio")
    except ValueError as error:
        raise ValueError("dataset has no get_to_threshold_ratio feature") from error

    if "x_raw" in split:
        ratios = split["x_raw"][:, :, ratio_index]
    else:
        mean = float(metadata["feature_mean"][ratio_index])
        standard_deviation = float(metadata["feature_std"][ratio_index])
        ratios = split["x"][:, :, ratio_index] * standard_deviation + mean
    labels = split["y_hot"]

    rules = {
        "copy_every_current_hotspot": np.ones(labels.shape, dtype=bool),
        "latest_two_windows_hot": np.logical_and(
            ratios[:, -1] >= 1.0, ratios[:, -2] >= 1.0
        ),
        "recent_three_window_mean_hot": ratios[:, -3:].mean(axis=1) >= 1.0,
    }
    if args.prediction_csv:
        probabilities = load_prediction_probabilities(
            args.prediction_csv.resolve(), split
        )
        rules["lstm_probability_0_5"] = probabilities >= 0.5

    trace_ids = split["trace_id"].astype(str)
    result: Dict[str, object] = {
        "dataset": str(dataset_dir),
        "split": args.split,
        "samples": int(labels.size),
        "persistent_hotspots": int((labels >= 0.5).sum()),
        "rules": {
            name: classification_metrics(labels, predicted)
            for name, predicted in rules.items()
        },
        "by_trace": {
            trace_id: {
                name: classification_metrics(labels[trace_ids == trace_id], predicted[trace_ids == trace_id])
                for name, predicted in rules.items()
            }
            for trace_id in sorted(set(trace_ids.tolist()))
        },
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prediction-csv", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
