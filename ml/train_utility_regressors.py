"""Train alternative regressors on paired copy/no-copy utility labels."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)

from ml.dataset import load_split
from ml.gbdt_model import flatten_sequences
from ml.train_utility_gbdt import labels_for_split, load_labels, utility_metrics
from ml.utility_model import predict_compact_utility_bundle, signed_log1p


def build_regressor(name: str, args: argparse.Namespace):
    if name == "extra-trees":
        return ExtraTreesRegressor(
            n_estimators=args.estimators,
            min_samples_leaf=args.min_samples_leaf,
            max_features=1.0,
            n_jobs=args.threads,
            random_state=args.seed,
        )
    if name == "random-forest":
        return RandomForestRegressor(
            n_estimators=args.estimators,
            min_samples_leaf=args.min_samples_leaf,
            max_features=1.0,
            n_jobs=args.threads,
            random_state=args.seed,
        )
    if name == "hist-gradient-boosting":
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=args.learning_rate,
            max_iter=args.estimators,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2_regularization,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=args.seed,
        )
    raise ValueError("unknown utility regressor: {}".format(name))


def train_one(
    name: str,
    args: argparse.Namespace,
    metadata: Dict[str, object],
    splits: Dict[str, Dict[str, np.ndarray]],
    utility: Dict[str, np.ndarray],
) -> Dict[str, object]:
    regressor = build_regressor(name, args)
    started = time.perf_counter()
    regressor.fit(flatten_sequences(splits["train"]["x"]), signed_log1p(utility["train"]))
    training_seconds = time.perf_counter() - started
    if hasattr(regressor, "n_jobs"):
        # These models train faster in parallel, but tiny online batches are faster
        # without joblib's per-call worker coordination.
        regressor.set_params(n_jobs=1)
    bundle: Dict[str, object] = {
        "architecture": "utility-{}".format(name),
        "utility_regressor": regressor,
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
    model_dir = args.output_dir.resolve() / name
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_dir / "utility_model.joblib"
    joblib.dump(bundle, checkpoint)

    metrics: Dict[str, object] = {
        "architecture": bundle["architecture"],
        "training_seconds": training_seconds,
        "checkpoint": str(checkpoint),
    }
    for split_name in ("validation", "test"):
        prediction, _ = predict_compact_utility_bundle(bundle, splits[split_name]["x"])
        metrics[split_name] = utility_metrics(utility[split_name], prediction)
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("extra-trees", "random-forest", "hist-gradient-boosting"),
        default=("extra-trees", "random-forest", "hist-gradient-boosting"),
    )
    parser.add_argument("--estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-leaf-nodes", type=int, default=31)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--l2-regularization", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metadata = json.loads(
        (args.dataset_dir.resolve() / "metadata.json").read_text(encoding="utf-8")
    )
    labels = load_labels(args.labels.resolve())
    splits = {
        name: load_split(args.dataset_dir.resolve(), name)
        for name in ("train", "validation", "test")
    }
    utility = {name: labels_for_split(split, labels) for name, split in splits.items()}
    for name in args.models:
        train_one(name, args, metadata, splits, utility)


if __name__ == "__main__":
    main()
