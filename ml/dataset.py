"""Build leak-free LSTM samples from policy-independent bucket traces."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Sequence, Tuple

import numpy as np


FEATURE_NAMES = (
    "get_count",
    "put_count",
    "read_ratio",
    "request_share",
    "home_node_logical_load_ratio",
)

BASE_REQUIRED_COLUMNS = {
    "trace_id",
    "pattern",
    "window_id",
    "bucket_id",
    "requests_per_window",
    "severe_get_threshold",
    "get_count",
}
REQUIRED_COLUMNS = BASE_REQUIRED_COLUMNS | set(FEATURE_NAMES)


def _load_rows(
    paths: Sequence[Path], feature_names: Sequence[str]
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            columns = set(reader.fieldnames or [])
            required_columns = BASE_REQUIRED_COLUMNS | set(feature_names)
            if not required_columns.issubset(columns):
                missing = sorted(required_columns - columns)
                raise ValueError("{} is missing columns: {}".format(path, ", ".join(missing)))
            rows.extend(reader)
    if not rows:
        raise ValueError("no trace rows were loaded")
    return rows


def discover_trace_files(raw_dir: Path) -> List[Path]:
    paths = sorted(path for path in raw_dir.glob("*.csv") if path.name != "manifest.csv")
    if not paths:
        raise FileNotFoundError("no trace CSV files found under {}".format(raw_dir))
    return paths


def _sample_arrays(
    samples: List[Dict[str, object]], sequence_length: int, feature_count: int
) -> Dict[str, np.ndarray]:
    if samples:
        x = np.asarray([sample["x"] for sample in samples], dtype=np.float32)
    else:
        x = np.empty((0, sequence_length, feature_count), dtype=np.float32)
    return {
        "x": x,
        "y_hot": np.asarray([sample["y_hot"] for sample in samples], dtype=np.float32),
        "y_get_share": np.asarray(
            [sample["y_get_share"] for sample in samples], dtype=np.float32
        ),
        "trace_id": np.asarray([sample["trace_id"] for sample in samples], dtype=str),
        "pattern": np.asarray([sample["pattern"] for sample in samples], dtype=str),
        "bucket_id": np.asarray([sample["bucket_id"] for sample in samples], dtype=np.int64),
        "target_window": np.asarray(
            [sample["target_window"] for sample in samples], dtype=np.int64
        ),
        "target_get_count": np.asarray(
            [sample["target_get_count"] for sample in samples], dtype=np.float32
        ),
        "future_severe_windows": np.asarray(
            [sample["future_severe_windows"] for sample in samples], dtype=np.int64
        ),
        "current_is_severe": np.asarray(
            [sample["current_is_severe"] for sample in samples], dtype=np.int64
        ),
        "requests_per_window": np.asarray(
            [sample["requests_per_window"] for sample in samples], dtype=np.float32
        ),
        "threshold": np.asarray([sample["threshold"] for sample in samples], dtype=np.float32),
    }


def build_dataset(
    paths: Sequence[Path],
    output_dir: Path,
    sequence_length: int = 6,
    prediction_horizon_windows: int = 1,
    minimum_persistent_hot_windows: int = 1,
    require_current_hotspot: bool = False,
    feature_names: Sequence[str] = FEATURE_NAMES,
    respect_dataset_split: bool = True,
    severe_get_threshold: Optional[int] = None,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    scaler: str = "standard",
    clip_lower_quantile: Optional[float] = None,
    clip_upper_quantile: Optional[float] = None,
) -> Dict[str, object]:
    """Create chronological train/validation/test files and return metadata."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    if prediction_horizon_windows < 1:
        raise ValueError("prediction_horizon_windows must be positive")
    if not 1 <= minimum_persistent_hot_windows <= prediction_horizon_windows:
        raise ValueError(
            "minimum_persistent_hot_windows must be within the prediction horizon"
        )
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("train and validation fractions must be positive")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train and validation fractions must leave a test interval")
    if scaler not in ("standard", "robust"):
        raise ValueError("scaler must be 'standard' or 'robust'")
    if (clip_lower_quantile is None) != (clip_upper_quantile is None):
        raise ValueError("both clipping quantiles must be set together")
    if clip_lower_quantile is not None and not (
        0.0 <= clip_lower_quantile < clip_upper_quantile <= 1.0
    ):
        raise ValueError("clipping quantiles must satisfy 0 <= lower < upper <= 1")

    selected_features = tuple(feature_names)
    if not selected_features or len(set(selected_features)) != len(selected_features):
        raise ValueError("feature_names must contain unique column names")
    rows = _load_rows(paths, selected_features)
    groups: DefaultDict[Tuple[str, int], List[Dict[str, str]]] = defaultdict(list)
    trace_windows: DefaultDict[str, List[int]] = defaultdict(list)
    trace_splits: Dict[str, str] = {}
    for row in rows:
        trace_id = row["trace_id"]
        bucket_id = int(row["bucket_id"])
        groups[(trace_id, bucket_id)].append(row)
        trace_windows[trace_id].append(int(row["window_id"]))
        assigned_split = (
            row.get("dataset_split", "").strip() if respect_dataset_split else ""
        )
        if assigned_split:
            if assigned_split not in ("train", "validation", "test"):
                raise ValueError(
                    "trace {} has invalid dataset_split {}".format(
                        trace_id, assigned_split
                    )
                )
            previous_split = trace_splits.setdefault(trace_id, assigned_split)
            if previous_split != assigned_split:
                raise ValueError("trace {} has inconsistent dataset_split values".format(trace_id))

    if trace_splits and len(trace_splits) != len(trace_windows):
        raise ValueError("dataset_split must be set for every trace or for no traces")

    cutoffs: Dict[str, Tuple[int, int]] = {}
    for trace_id, windows in trace_windows.items():
        window_count = max(windows) + 1
        train_end = max(sequence_length + 1, int(window_count * train_fraction))
        validation_end = max(train_end + 1, int(window_count * (train_fraction + validation_fraction)))
        if validation_end >= window_count:
            raise ValueError("trace {} is too short for all three splits".format(trace_id))
        cutoffs[trace_id] = (train_end, validation_end)

    split_samples: Dict[str, List[Dict[str, object]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    skipped_non_contiguous = 0
    skipped_split_boundary = 0
    skipped_not_currently_hot = 0
    for (trace_id, bucket_id), bucket_rows in sorted(groups.items()):
        ordered = sorted(bucket_rows, key=lambda row: int(row["window_id"]))
        final_target_index = len(ordered) - prediction_horizon_windows + 1
        for target_index in range(sequence_length, final_target_index):
            context = ordered[target_index - sequence_length : target_index]
            target = ordered[target_index]
            target_window = int(target["window_id"])
            expected_windows = list(range(target_window - sequence_length, target_window))
            actual_windows = [int(row["window_id"]) for row in context]
            if actual_windows != expected_windows:
                skipped_non_contiguous += 1
                continue

            future = ordered[target_index : target_index + prediction_horizon_windows]
            expected_future_windows = list(
                range(target_window, target_window + prediction_horizon_windows)
            )
            actual_future_windows = [int(row["window_id"]) for row in future]
            if actual_future_windows != expected_future_windows:
                skipped_non_contiguous += 1
                continue

            threshold = (
                severe_get_threshold
                if severe_get_threshold is not None
                else int(target["severe_get_threshold"])
            )
            current_is_severe = int(context[-1]["get_count"]) >= threshold
            if require_current_hotspot and not current_is_severe:
                skipped_not_currently_hot += 1
                continue

            future_severe_windows = sum(
                int(row["get_count"]) >= threshold for row in future
            )
            target_get_count = float(
                np.mean([int(row["get_count"]) for row in future])
            )
            requests_per_window = float(
                np.mean([int(row["requests_per_window"]) for row in future])
            )
            if trace_splits:
                split = trace_splits[trace_id]
            else:
                train_end, validation_end = cutoffs[trace_id]
                final_future_window = expected_future_windows[-1]
                if final_future_window < train_end:
                    split = "train"
                elif target_window >= train_end and final_future_window < validation_end:
                    split = "validation"
                elif target_window >= validation_end:
                    split = "test"
                else:
                    skipped_split_boundary += 1
                    continue

            split_samples[split].append(
                {
                    "x": [[float(row[name]) for name in selected_features] for row in context],
                    "y_hot": float(
                        future_severe_windows >= minimum_persistent_hot_windows
                    ),
                    "y_get_share": float(target_get_count) / float(requests_per_window),
                    "trace_id": trace_id,
                    "pattern": target["pattern"],
                    "bucket_id": bucket_id,
                    "target_window": target_window,
                    "target_get_count": target_get_count,
                    "requests_per_window": requests_per_window,
                    "threshold": threshold,
                    "future_severe_windows": future_severe_windows,
                    "current_is_severe": int(current_is_severe),
                }
            )

    arrays = {
        name: _sample_arrays(samples, sequence_length, len(selected_features))
        for name, samples in split_samples.items()
    }
    if arrays["train"]["x"].shape[0] == 0:
        raise ValueError("training split contains no samples")

    for name, split in arrays.items():
        if not np.isfinite(split["x"]).all():
            raise ValueError("{} split contains non-finite feature values".format(name))
        split["x_raw"] = split["x"].copy()

    training_x = arrays["train"]["x_raw"]
    if clip_lower_quantile is None:
        lower_bounds = None
        upper_bounds = None
    else:
        lower_bounds = np.quantile(
            training_x, clip_lower_quantile, axis=(0, 1)
        ).astype(np.float32)
        upper_bounds = np.quantile(
            training_x, clip_upper_quantile, axis=(0, 1)
        ).astype(np.float32)

    clipped_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    for name, split in arrays.items():
        raw_x = split["x_raw"]
        if lower_bounds is None or upper_bounds is None:
            clipped = raw_x.copy()
            below = np.zeros(len(selected_features), dtype=np.int64)
            above = np.zeros(len(selected_features), dtype=np.int64)
        else:
            below = (raw_x < lower_bounds).sum(axis=(0, 1), dtype=np.int64)
            above = (raw_x > upper_bounds).sum(axis=(0, 1), dtype=np.int64)
            clipped = np.clip(raw_x, lower_bounds, upper_bounds)
        split["x"] = clipped.astype(np.float32)
        clipped_counts[name] = {
            feature: {
                "below_lower_bound": int(below[index]),
                "above_upper_bound": int(above[index]),
                "total": int(below[index] + above[index]),
            }
            for index, feature in enumerate(selected_features)
        }

    transformed_training_x = arrays["train"]["x"]
    if scaler == "robust":
        feature_center = np.median(
            transformed_training_x, axis=(0, 1)
        ).astype(np.float32)
        lower_quartile = np.quantile(
            transformed_training_x, 0.25, axis=(0, 1)
        ).astype(np.float32)
        upper_quartile = np.quantile(
            transformed_training_x, 0.75, axis=(0, 1)
        ).astype(np.float32)
        feature_scale = upper_quartile - lower_quartile
    else:
        feature_center = transformed_training_x.mean(
            axis=(0, 1), dtype=np.float64
        ).astype(np.float32)
        feature_scale = transformed_training_x.std(
            axis=(0, 1), dtype=np.float64
        ).astype(np.float32)
    feature_scale[feature_scale < 1e-8] = 1.0
    for split in arrays.values():
        split["x"] = (
            (split["x"] - feature_center) / feature_scale
        ).astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in arrays.items():
        np.savez_compressed(output_dir / "{}.npz".format(name), **split)

    split_summary: Dict[str, Dict[str, int]] = {}
    for name, split in arrays.items():
        positive = int(split["y_hot"].sum())
        count = int(split["y_hot"].shape[0])
        split_summary[name] = {
            "samples": count,
            "severe_hotspots": positive,
            "non_hotspots": count - positive,
        }
    metadata: Dict[str, object] = {
        "sequence_length": sequence_length,
        "prediction_horizon_windows": prediction_horizon_windows,
        "minimum_persistent_hot_windows": minimum_persistent_hot_windows,
        "require_current_hotspot": require_current_hotspot,
        "observation_window_seconds": 30,
        "feature_names": list(selected_features),
        # The legacy aliases keep old inference tools and checkpoints readable.
        "feature_mean": feature_center.tolist(),
        "feature_std": feature_scale.tolist(),
        "feature_transform": {
            "scaler": scaler,
            "clip_lower_quantile": clip_lower_quantile,
            "clip_upper_quantile": clip_upper_quantile,
            "lower_bounds": (
                lower_bounds.tolist() if lower_bounds is not None else None
            ),
            "upper_bounds": (
                upper_bounds.tolist() if upper_bounds is not None else None
            ),
            "center": feature_center.tolist(),
            "scale": feature_scale.tolist(),
            "clipped_values": clipped_counts,
        },
        "split_rule": (
            "trace-level split from dataset_split column"
            if trace_splits
            else "chronological targets: first 70%, next 15%, final 15% per trace"
        ),
        "trace_splits": trace_splits,
        "label_rule": (
            "at least {} of the next {} windows exceed the severe GET threshold{}"
        ).format(
            minimum_persistent_hot_windows,
            prediction_horizon_windows,
            "; samples require the latest observed window to be severe"
            if require_current_hotspot
            else "",
        ),
        "regression_rule": "mean GET share across the prediction horizon",
        "source_files": [str(path) for path in paths],
        "trace_count": len(trace_windows),
        "bucket_series_count": len(groups),
        "skipped_non_contiguous_samples": skipped_non_contiguous,
        "skipped_split_boundary_samples": skipped_split_boundary,
        "skipped_not_currently_hot_samples": skipped_not_currently_hot,
        "splits": split_summary,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2)
    return metadata


def load_split(dataset_dir: Path, name: str) -> Dict[str, np.ndarray]:
    path = dataset_dir / "{}.npz".format(name)
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}
