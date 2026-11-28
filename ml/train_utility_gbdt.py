"""Train LightGBM on paired copy/no-copy counterfactual utility labels."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import joblib
import lightgbm as lgb
import numpy as np

from ml.dataset import load_split
from ml.gbdt_model import flatten_sequences
from ml.train_gbdt import model_feature_names
from ml.utility_model import predict_utility_bundle, signed_log1p


def calculate_binary_metrics(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    predicted = probabilities >= threshold
    actual = labels >= 0.5
    true_positive = int(np.logical_and(predicted, actual).sum())
    false_positive = int(np.logical_and(predicted, np.logical_not(actual)).sum())
    false_negative = int(np.logical_and(np.logical_not(predicted), actual).sum())
    true_negative = int(
        np.logical_and(np.logical_not(predicted), np.logical_not(actual)).sum()
    )
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    return {
        "accuracy": (true_positive + true_negative) / max(1, labels.size),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def load_labels(path: Path) -> Dict[Tuple[str, int, int], float]:
    labels: Dict[Tuple[str, int, int], float] = {}
    with path.open("r", newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (row["trace_id"], int(row["window_id"]), int(row["bucket_id"]))
            if key in labels:
                raise ValueError("duplicate counterfactual label: {}".format(key))
            labels[key] = float(row["oracle_utility_ms"])
    return labels


def labels_for_split(split: Dict[str, np.ndarray], labels: Dict[Tuple[str, int, int], float]) -> np.ndarray:
    values = []
    for index in range(split["x"].shape[0]):
        key = (
            str(split["trace_id"][index]),
            int(split["target_window"][index]),
            int(split["bucket_id"][index]),
        )
        if key not in labels:
            raise ValueError("missing counterfactual label: {}".format(key))
        values.append(labels[key])
    return np.asarray(values, dtype=np.float64)


def select_labeled_split(
    split: Dict[str, np.ndarray], labels: Dict[Tuple[str, int, int], float]
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    indices = []
    values = []
    for index in range(split["x"].shape[0]):
        key = (
            str(split["trace_id"][index]),
            int(split["target_window"][index]),
            int(split["bucket_id"][index]),
        )
        if key in labels:
            indices.append(index)
            values.append(labels[key])
    if not values:
        raise ValueError("split has no samples matching the supplied utility labels")
    selected_indices = np.asarray(indices, dtype=np.int64)
    selected = {
        key: value[selected_indices]
        for key, value in split.items()
        if isinstance(value, np.ndarray) and value.shape[0] == split["x"].shape[0]
    }
    return selected, np.asarray(values, dtype=np.float64)


def utility_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    absolute_error = np.abs(predicted - actual)
    binary = calculate_binary_metrics(
        (actual > 0.0).astype(np.float32),
        (predicted > 0.0).astype(np.float32),
    )
    return {
        "utility_mae_ms": float(np.mean(absolute_error)),
        "utility_median_absolute_error_ms": float(np.median(absolute_error)),
        "utility_sign_accuracy": float(np.mean((predicted > 0.0) == (actual > 0.0))),
        "regression_sign_f1": float(binary["f1"]),
    }


def train(args: argparse.Namespace) -> Dict[str, object]:
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    labels = load_labels(args.labels.resolve())
    splits = {name: load_split(dataset_dir, name) for name in ("train", "validation", "test")}
    if args.allow_partial_labels:
        selected = {
            name: select_labeled_split(split, labels)
            for name, split in splits.items()
        }
        splits = {name: value[0] for name, value in selected.items()}
        utility = {name: value[1] for name, value in selected.items()}
    else:
        utility = {name: labels_for_split(split, labels) for name, split in splits.items()}
    x = {name: flatten_sequences(split["x"]) for name, split in splits.items()}
    beneficial = {name: (values > 0.0).astype(np.float32) for name, values in utility.items()}

    positive = float(beneficial["train"].sum())
    negative = float(beneficial["train"].shape[0] - positive)
    positive_weight = negative / positive
    classifier_weights = np.where(beneficial["train"] >= 0.5, positive_weight, 1.0)
    common = {
        "n_estimators": args.estimators,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_child_samples": args.min_child_samples,
        "reg_lambda": args.reg_lambda,
        "random_state": args.seed,
        "n_jobs": args.threads,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }

    started = time.perf_counter()
    classifier = lgb.LGBMClassifier(objective="binary", **common)
    classifier.fit(
        x["train"],
        beneficial["train"],
        sample_weight=classifier_weights,
        eval_set=[(x["validation"], beneficial["validation"])],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )
    utility_regressor = lgb.LGBMRegressor(objective="regression_l1", **common)
    utility_regressor.fit(
        x["train"],
        signed_log1p(utility["train"]),
        eval_set=[(x["validation"], signed_log1p(utility["validation"]))],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )
    positive_mask = beneficial["train"] >= 0.5
    validation_positive = beneficial["validation"] >= 0.5
    load_regressor = lgb.LGBMRegressor(objective="regression_l1", **common)
    load_regressor.fit(
        x["train"][positive_mask],
        splits["train"]["y_get_share"][positive_mask],
        eval_set=[(
            x["validation"][validation_positive],
            splits["validation"]["y_get_share"][validation_positive],
        )],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )
    duration_regressor = lgb.LGBMRegressor(objective="regression_l1", **common)
    duration_regressor.fit(
        x["train"],
        splits["train"]["future_severe_windows"],
        eval_set=[(x["validation"], splits["validation"]["future_severe_windows"])],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )
    training_seconds = time.perf_counter() - started

    bundle: Dict[str, object] = {
        "architecture": "utility-lightgbm",
        "benefit_classifier": classifier,
        "utility_regressor": utility_regressor,
        "load_regressor": load_regressor,
        "duration_regressor": duration_regressor,
        "feature_names": metadata["feature_names"],
        "feature_mean": metadata["feature_mean"],
        "feature_std": metadata["feature_std"],
        "feature_transform": metadata.get("feature_transform"),
        "sequence_length": metadata["sequence_length"],
        "prediction_horizon_windows": metadata["prediction_horizon_windows"],
        "require_current_hotspot": True,
        "training_seed": args.seed,
        "utility_transform": "signed_log1p",
    }
    checkpoint_path = output_dir / "hotbucket_utility_lightgbm.joblib"
    joblib.dump(bundle, checkpoint_path)

    evaluated: Dict[str, object] = {}
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in ("validation", "test"):
        probability, predicted_utility, share, duration = predict_utility_bundle(
            bundle, splits[name]["x"]
        )
        predictions[name] = (probability, predicted_utility, share, duration)
        classification = calculate_binary_metrics(beneficial[name], probability)
        metrics: Dict[str, object] = {
            **classification,
            **utility_metrics(utility[name], predicted_utility),
            "beneficial_ratio": float(np.mean(beneficial[name])),
            "beneficial_probability_mean": float(np.mean(probability)),
            "positive_utility_get_share_mae": float(np.mean(np.abs(
                share[beneficial[name] >= 0.5]
                - splits[name]["y_get_share"][beneficial[name] >= 0.5]
            ))),
            "duration_mae": float(np.mean(np.abs(
                duration - splits[name]["future_severe_windows"]
            ))),
        }
        evaluated[name] = metrics

    test_probability, test_utility, test_share, test_duration = predictions["test"]
    with (output_dir / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        fields = (
            "trace_id", "pattern", "bucket_id", "target_window",
            "actual_utility_ms", "predicted_utility_ms", "copy_beneficial",
            "predicted_benefit_probability", "actual_get_count",
            "predicted_get_count", "actual_severe_windows", "predicted_severe_windows",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index in range(test_probability.shape[0]):
            writer.writerow({
                "trace_id": splits["test"]["trace_id"][index],
                "pattern": splits["test"]["pattern"][index],
                "bucket_id": int(splits["test"]["bucket_id"][index]),
                "target_window": int(splits["test"]["target_window"][index]),
                "actual_utility_ms": float(utility["test"][index]),
                "predicted_utility_ms": float(test_utility[index]),
                "copy_beneficial": int(beneficial["test"][index]),
                "predicted_benefit_probability": float(test_probability[index]),
                "actual_get_count": float(splits["test"]["target_get_count"][index]),
                "predicted_get_count": float(
                    test_share[index] * splits["test"]["requests_per_window"][index]
                ),
                "actual_severe_windows": int(splits["test"]["future_severe_windows"][index]),
                "predicted_severe_windows": float(test_duration[index]),
            })

    importance = sorted(
        zip(
            model_feature_names(metadata["feature_names"], metadata["sequence_length"]),
            classifier.feature_importances_.tolist(),
        ),
        key=lambda row: row[1],
        reverse=True,
    )
    result: Dict[str, object] = {
        "architecture": "utility-lightgbm",
        "training_seconds": training_seconds,
        "matched_labels": {name: int(values.shape[0]) for name, values in utility.items()},
        "positive_class_weight": positive_weight,
        "classifier_trees": classifier.n_estimators_,
        "utility_regressor_trees": utility_regressor.n_estimators_,
        "load_regressor_trees": load_regressor.n_estimators_,
        "duration_regressor_trees": duration_regressor.n_estimators_,
        "validation": evaluated["validation"],
        "test": evaluated["test"],
        "top_classifier_features": [
            {"feature": feature, "importance": value}
            for feature, value in importance[:15]
        ],
        "checkpoint": str(checkpoint_path),
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--estimators", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--min-child-samples", type=int, default=30)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial-labels", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
