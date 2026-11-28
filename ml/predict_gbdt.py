"""Export LightGBM predictions for prepared splits or new raw traces."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from ml.dataset import discover_trace_files, load_split
from ml.gbdt_model import load_bundle, predict_bundle
from ml.predict_raw_traces import build_samples


def normalize_raw_inputs(x: np.ndarray, bundle: Dict[str, object]) -> np.ndarray:
    transform = bundle.get("feature_transform")
    if transform:
        lower_bounds = transform.get("lower_bounds")
        upper_bounds = transform.get("upper_bounds")
        if lower_bounds is not None and upper_bounds is not None:
            x = np.clip(
                x,
                np.asarray(lower_bounds, dtype=np.float32),
                np.asarray(upper_bounds, dtype=np.float32),
            )
        center = np.asarray(transform["center"], dtype=np.float32)
        scale = np.asarray(transform["scale"], dtype=np.float32)
    else:
        center = np.asarray(bundle["feature_mean"], dtype=np.float32)
        scale = np.asarray(bundle["feature_std"], dtype=np.float32)
    return ((x - center) / scale).astype(np.float32)


def load_inputs(
    args: argparse.Namespace, bundle: Dict[str, object]
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    if args.raw_dir is not None:
        raw_x, rows = build_samples(
            discover_trace_files(args.raw_dir.resolve()),
            int(bundle["sequence_length"]),
            bool(bundle.get("require_current_hotspot", False)),
            list(bundle["feature_names"]),
        )
        return normalize_raw_inputs(raw_x, bundle), rows

    split = load_split(args.dataset_dir.resolve(), args.split)
    rows = [
        {
            "trace_id": split["trace_id"][index],
            "window_id": int(split["target_window"][index]),
            "bucket_id": int(split["bucket_id"][index]),
            "requests_per_window": float(split["requests_per_window"][index]),
            "threshold": float(split["threshold"][index]),
        }
        for index in range(split["x"].shape[0])
    ]
    return split["x"], rows


def predict(args: argparse.Namespace) -> None:
    bundle = load_bundle(args.checkpoint.resolve())
    x, rows = load_inputs(args, bundle)
    probability, predicted_share, predicted_duration = predict_bundle(bundle, x)
    maximum_horizon = int(bundle["prediction_horizon_windows"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        fields = (
            "trace_id",
            "window_id",
            "bucket_id",
            "hotspot_probability",
            "predicted_gets",
            "benefit_horizon_windows",
            "requires_current_hotspot",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            horizon = (
                int(np.clip(np.rint(predicted_duration[index]), 1, maximum_horizon))
                if args.dynamic_duration
                else maximum_horizon
            )
            writer.writerow(
                {
                    "trace_id": row["trace_id"],
                    "window_id": row["window_id"],
                    "bucket_id": row["bucket_id"],
                    "hotspot_probability": float(probability[index]),
                    "predicted_gets": float(
                        predicted_share[index] * float(row["requests_per_window"])
                    ),
                    "benefit_horizon_windows": horizon,
                    "requires_current_hotspot": int(
                        bool(bundle.get("require_current_hotspot", False))
                    ),
                }
            )
    print("architecture=lightgbm")
    print("predictions={}".format(len(rows)))
    print("dynamic_duration={}".format(args.dynamic_duration))
    print("csv={}".format(args.output))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-dir", type=Path)
    source.add_argument("--raw-dir", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dynamic-duration", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    predict(parse_args())
