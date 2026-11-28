"""Train LightGBM hotspot, conditional-load, and duration predictors."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict

import joblib
import lightgbm as lgb
import numpy as np

from ml.dataset import load_split
from ml.gbdt_model import flatten_sequences, predict_bundle
from ml.train import calculate_metrics


def model_feature_names(feature_names: list[str], sequence_length: int) -> list[str]:
    return [
        "lag{}_{}".format(sequence_length - lag, feature)
        for lag in range(sequence_length)
        for feature in feature_names
    ]


def train(args: argparse.Namespace) -> Dict[str, object]:
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    splits = {name: load_split(dataset_dir, name) for name in ("train", "validation", "test")}
    x = {name: flatten_sequences(split["x"]) for name, split in splits.items()}

    positive = float(splits["train"]["y_hot"].sum())
    negative = float(splits["train"]["y_hot"].shape[0] - positive)
    positive_weight = negative / positive * args.positive_class_weight_scale
    classifier_weights = np.where(
        splits["train"]["y_hot"] >= 0.5, positive_weight, 1.0
    )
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
        splits["train"]["y_hot"],
        sample_weight=classifier_weights,
        eval_set=[(x["validation"], splits["validation"]["y_hot"])],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )

    severe_mask = splits["train"]["y_hot"] >= 0.5
    validation_severe = splits["validation"]["y_hot"] >= 0.5
    load_regressor = lgb.LGBMRegressor(objective="regression_l1", **common)
    load_regressor.fit(
        x["train"][severe_mask],
        splits["train"]["y_get_share"][severe_mask],
        eval_set=[
            (
                x["validation"][validation_severe],
                splits["validation"]["y_get_share"][validation_severe],
            )
        ],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )
    duration_regressor = lgb.LGBMRegressor(objective="regression_l1", **common)
    duration_regressor.fit(
        x["train"],
        splits["train"]["future_severe_windows"],
        eval_set=[
            (
                x["validation"],
                splits["validation"]["future_severe_windows"],
            )
        ],
        callbacks=[lgb.early_stopping(args.early_stopping_rounds, verbose=False)],
    )
    training_seconds = time.perf_counter() - started

    bundle: Dict[str, object] = {
        "architecture": "lightgbm",
        "classifier": classifier,
        "load_regressor": load_regressor,
        "duration_regressor": duration_regressor,
        "feature_names": metadata["feature_names"],
        "feature_mean": metadata["feature_mean"],
        "feature_std": metadata["feature_std"],
        "feature_transform": metadata.get("feature_transform"),
        "sequence_length": metadata["sequence_length"],
        "prediction_horizon_windows": metadata["prediction_horizon_windows"],
        "require_current_hotspot": metadata.get("require_current_hotspot", False),
        "training_seed": args.seed,
    }
    checkpoint_path = output_dir / "hotbucket_lightgbm.joblib"
    joblib.dump(bundle, checkpoint_path)

    evaluated: Dict[str, object] = {}
    predictions: Dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in ("validation", "test"):
        probability, share, duration = predict_bundle(bundle, splits[name]["x"])
        predictions[name] = (probability, share, duration)
        split_metrics = calculate_metrics(
            splits[name]["y_hot"], probability, splits[name]["y_get_share"], share
        )
        split_metrics["duration_mae_all_current_hotspots"] = float(
            np.mean(np.abs(duration - splits[name]["future_severe_windows"]))
        )
        split_metrics["duration_mae_on_persistent_hotspots"] = float(
            np.mean(
                np.abs(
                    duration[splits[name]["y_hot"] >= 0.5]
                    - splits[name]["future_severe_windows"][splits[name]["y_hot"] >= 0.5]
                )
            )
        )
        evaluated[name] = split_metrics

    test_probability, test_share, test_duration = predictions["test"]
    with (output_dir / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        fields = (
            "trace_id",
            "pattern",
            "bucket_id",
            "target_window",
            "actual_severe_hotspot",
            "predicted_hotspot_probability",
            "actual_get_count",
            "predicted_get_count",
            "actual_severe_windows",
            "predicted_severe_windows",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index in range(test_probability.shape[0]):
            writer.writerow(
                {
                    "trace_id": splits["test"]["trace_id"][index],
                    "pattern": splits["test"]["pattern"][index],
                    "bucket_id": int(splits["test"]["bucket_id"][index]),
                    "target_window": int(splits["test"]["target_window"][index]),
                    "actual_severe_hotspot": int(splits["test"]["y_hot"][index]),
                    "predicted_hotspot_probability": float(test_probability[index]),
                    "actual_get_count": float(splits["test"]["target_get_count"][index]),
                    "predicted_get_count": float(
                        test_share[index] * splits["test"]["requests_per_window"][index]
                    ),
                    "actual_severe_windows": int(
                        splits["test"]["future_severe_windows"][index]
                    ),
                    "predicted_severe_windows": float(test_duration[index]),
                }
            )

    importance = sorted(
        zip(
            model_feature_names(metadata["feature_names"], metadata["sequence_length"]),
            classifier.feature_importances_.tolist(),
        ),
        key=lambda row: row[1],
        reverse=True,
    )
    result: Dict[str, object] = {
        "architecture": "lightgbm",
        "training_seconds": training_seconds,
        "positive_class_weight": positive_weight,
        "classifier_trees": classifier.n_estimators_,
        "load_regressor_trees": load_regressor.n_estimators_,
        "duration_regressor_trees": duration_regressor.n_estimators_,
        "validation": evaluated["validation"],
        "test": evaluated["test"],
        "top_classifier_features": [
            {"feature": feature, "importance": importance_value}
            for feature, importance_value in importance[:15]
        ],
        "checkpoint": str(checkpoint_path),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--estimators", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--min-child-samples", type=int, default=30)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--positive-class-weight-scale", type=float, default=1.0)
    parser.add_argument("--early-stopping-rounds", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
