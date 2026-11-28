"""Helpers shared by the LightGBM training and prediction commands."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np


def flatten_sequences(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3:
        raise ValueError("expected [sample, time, feature] input")
    return x.reshape(x.shape[0], x.shape[1] * x.shape[2])


def predict_bundle(
    bundle: Dict[str, object], x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    flattened = flatten_sequences(x)
    classifier = bundle["classifier"]
    load_regressor = bundle["load_regressor"]
    duration_regressor = bundle["duration_regressor"]
    probability = classifier.booster_.predict(flattened)
    predicted_share = np.clip(load_regressor.booster_.predict(flattened), 0.0, 1.0)
    maximum_horizon = int(bundle["prediction_horizon_windows"])
    predicted_duration = np.clip(
        duration_regressor.booster_.predict(flattened), 0.0, float(maximum_horizon)
    )
    return probability, predicted_share, predicted_duration


def load_bundle(path: Path) -> Dict[str, object]:
    bundle = joblib.load(path)
    if bundle.get("architecture") != "lightgbm":
        raise ValueError("not a hot-bucket LightGBM bundle: {}".format(path))
    return bundle
