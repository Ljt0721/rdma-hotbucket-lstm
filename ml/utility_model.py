"""Shared helpers for the counterfactual-utility LightGBM model."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np

from ml.gbdt_model import flatten_sequences


def _predict(estimator: object, features: np.ndarray) -> np.ndarray:
    booster = getattr(estimator, "booster_", None)
    if booster is not None:
        return np.asarray(booster.predict(features), dtype=np.float64)
    return np.asarray(estimator.predict(features), dtype=np.float64)


def signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def signed_expm1(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.expm1(np.abs(values))


def predict_utility_bundle(
    bundle: Dict[str, object], x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flattened = flatten_sequences(x)
    probability = _predict(bundle["benefit_classifier"], flattened)
    transformed_utility = _predict(bundle["utility_regressor"], flattened)
    utility_ms = signed_expm1(transformed_utility)
    get_share = np.clip(
        _predict(bundle["load_regressor"], flattened), 0.0, 1.0
    )
    maximum_horizon = int(bundle["prediction_horizon_windows"])
    duration = np.clip(
        _predict(bundle["duration_regressor"], flattened),
        0.0,
        float(maximum_horizon),
    )
    return probability, utility_ms, get_share, duration


def predict_compact_utility_bundle(
    bundle: Dict[str, object], x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict net utility with one model and reuse the latest observed GET load."""
    flattened = flatten_sequences(x)
    transformed_utility = _predict(bundle["utility_regressor"], flattened)
    utility_ms = signed_expm1(transformed_utility)

    return utility_ms, latest_observed_gets(bundle, x)


def _denormalized_feature(
    bundle: Dict[str, object], x: np.ndarray, feature_name: str, time_index: int
) -> np.ndarray:
    feature_names = list(bundle["feature_names"])
    feature_index = feature_names.index(feature_name)
    transform = bundle.get("feature_transform")
    if transform:
        center = np.asarray(transform["center"], dtype=np.float64)
        scale = np.asarray(transform["scale"], dtype=np.float64)
    else:
        center = np.asarray(bundle["feature_mean"], dtype=np.float64)
        scale = np.asarray(bundle["feature_std"], dtype=np.float64)
    return x[:, time_index, feature_index] * scale[feature_index] + center[feature_index]


def latest_observed_gets(
    bundle: Dict[str, object], x: np.ndarray, thresholds=None
) -> np.ndarray:
    feature_names = list(bundle["feature_names"])
    if "get_count" in feature_names:
        latest_gets = _denormalized_feature(bundle, x, "get_count", -1)
    elif "get_to_threshold_ratio" in feature_names and thresholds is not None:
        ratio = _denormalized_feature(bundle, x, "get_to_threshold_ratio", -1)
        latest_gets = ratio * np.asarray(thresholds, dtype=np.float64)
    else:
        raise ValueError(
            "model features need get_count, or get_to_threshold_ratio with thresholds"
        )
    return np.maximum(0.0, latest_gets)


def recent_trend_gets(
    bundle: Dict[str, object], x: np.ndarray, thresholds=None
) -> np.ndarray:
    if x.shape[1] < 2:
        return latest_observed_gets(bundle, x, thresholds)
    feature_names = list(bundle["feature_names"])
    if "get_count" in feature_names:
        recent = _denormalized_feature(bundle, x, "get_count", -1)
        older = _denormalized_feature(bundle, x, "get_count", -2)
    elif "get_to_threshold_ratio" in feature_names and thresholds is not None:
        threshold_values = np.asarray(thresholds, dtype=np.float64)
        recent = (
            _denormalized_feature(bundle, x, "get_to_threshold_ratio", -1)
            * threshold_values
        )
        older = (
            _denormalized_feature(bundle, x, "get_to_threshold_ratio", -2)
            * threshold_values
        )
    else:
        raise ValueError(
            "model features need get_count, or get_to_threshold_ratio with thresholds"
        )
    return np.maximum(0.0, recent + (recent - older))


def load_utility_bundle(path: Path) -> Dict[str, object]:
    bundle = joblib.load(path)
    if not str(bundle.get("architecture", "")).startswith("utility-"):
        raise ValueError("not a utility-model bundle: {}".format(path))
    return bundle
