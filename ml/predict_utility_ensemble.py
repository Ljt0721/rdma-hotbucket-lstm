"""Export conservative predictions from an ensemble of utility LSTMs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ml.model import load_model_from_checkpoint
from ml.predict_gbdt import load_inputs
from ml.utility_model import latest_observed_gets, recent_trend_gets, signed_expm1


def aggregate_predictions(
    probabilities: np.ndarray,
    utilities: np.ndarray,
    utility_aggregation: str,
    probability_penalty: float,
    utility_penalty: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine member predictions and penalize decisions with high disagreement."""
    probability = np.mean(probabilities, axis=0)
    probability -= probability_penalty * np.std(probabilities, axis=0)
    probability = np.clip(probability, 0.0, 1.0)

    if utility_aggregation == "median":
        utility = np.median(utilities, axis=0)
    elif utility_aggregation == "minimum":
        utility = np.min(utilities, axis=0)
    else:
        utility = np.mean(utilities, axis=0)
    utility -= utility_penalty * np.std(utilities, axis=0)
    return probability, utility


def validate_compatibility(checkpoints: Sequence[dict[str, object]]) -> None:
    reference = checkpoints[0]
    required = ("feature_names", "sequence_length", "prediction_horizon_windows")
    for checkpoint in checkpoints[1:]:
        for field in required:
            if checkpoint.get(field) != reference.get(field):
                raise ValueError(f"ensemble checkpoints disagree on {field}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-dir", type=Path)
    source.add_argument("--raw-dir", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--load-source", choices=("current", "recent-trend"), default="current"
    )
    parser.add_argument(
        "--utility-aggregation", choices=("mean", "median", "minimum"), default="mean"
    )
    parser.add_argument("--probability-penalty", type=float, default=0.0)
    parser.add_argument("--utility-penalty", type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    checkpoints = [
        torch.load(path.resolve(), map_location=device, weights_only=False)
        for path in args.checkpoint
    ]
    validate_compatibility(checkpoints)

    probability_members = []
    utility_members = []
    rows = None
    x_reference = None
    for checkpoint in checkpoints:
        x, member_rows = load_inputs(args, checkpoint)
        if rows is None:
            rows = member_rows
            x_reference = x
        elif member_rows != rows:
            raise ValueError("ensemble checkpoints produced different input rows")
        model = load_model_from_checkpoint(checkpoint).to(device)
        model.eval()
        with torch.no_grad():
            logit, transformed_utility = model(torch.from_numpy(x).float().to(device))
        probability_members.append(torch.sigmoid(logit).cpu().numpy())
        utility_members.append(signed_expm1(transformed_utility.cpu().numpy()))

    probabilities = np.stack(probability_members)
    utilities = np.stack(utility_members)
    probability, utility = aggregate_predictions(
        probabilities,
        utilities,
        args.utility_aggregation,
        args.probability_penalty,
        args.utility_penalty,
    )
    assert rows is not None and x_reference is not None
    predicted_gets = (
        recent_trend_gets(checkpoints[0], x_reference)
        if args.load_source == "recent-trend"
        else latest_observed_gets(checkpoints[0], x_reference)
    )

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
            "predicted_oracle_utility_ms",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "trace_id": row["trace_id"],
                    "window_id": row["window_id"],
                    "bucket_id": row["bucket_id"],
                    "hotspot_probability": float(probability[index]),
                    "predicted_gets": float(predicted_gets[index]),
                    "benefit_horizon_windows": int(
                        checkpoints[0]["prediction_horizon_windows"]
                    ),
                    "requires_current_hotspot": 1,
                    "predicted_oracle_utility_ms": float(utility[index]),
                }
            )
    print("architecture=utility-lstm-ensemble")
    print(f"members={len(checkpoints)}")
    print(f"predictions={len(rows)}")
    print(f"positive_utility_predictions={int(np.sum(utility > 0.0))}")
    print(
        "mean_member_utility_std_ms="
        f"{float(np.mean(np.std(utilities, axis=0))):.6f}"
    )
    print(f"csv={args.output}")


if __name__ == "__main__":
    main()
