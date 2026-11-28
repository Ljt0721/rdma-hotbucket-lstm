"""Export neural utility-model decisions for the C++ replication controller."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ml.model import load_model_from_checkpoint
from ml.predict_gbdt import load_inputs
from ml.utility_model import latest_observed_gets, recent_trend_gets, signed_expm1


def select_candidate_indices(
    rows: Sequence[dict[str, object]],
    current_gets: np.ndarray,
    trend_gets: np.ndarray,
    top_k: int,
    minimum_current_ratio: float,
) -> list[int]:
    if top_k <= 0:
        return list(range(len(rows)))
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[(str(row["trace_id"]), int(row["window_id"]))].append(index)

    selected = []
    for indices in groups.values():
        eligible = [
            index
            for index in indices
            if current_gets[index]
            >= float(rows[index]["threshold"]) * minimum_current_ratio
        ]
        eligible.sort(
            key=lambda index: max(current_gets[index], trend_gets[index]),
            reverse=True,
        )
        selected.extend(eligible[:top_k])
    selected.sort()
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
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
        "--decision-source",
        choices=("both", "classifier", "regression"),
        default="both",
    )
    parser.add_argument("--candidate-top-k", type=int, default=0)
    parser.add_argument("--candidate-min-current-ratio", type=float, default=0.25)
    args = parser.parse_args()
    if args.candidate_top_k < 0:
        parser.error("candidate top-k cannot be negative")
    if not 0.0 <= args.candidate_min_current_ratio <= 1.0:
        parser.error("candidate minimum current ratio must be in [0, 1]")

    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint.resolve(), map_location=device, weights_only=False)
    model = load_model_from_checkpoint(checkpoint).to(device)
    model.eval()
    x, rows = load_inputs(args, checkpoint)
    with torch.no_grad():
        logit, transformed_utility = model(torch.from_numpy(x).float().to(device))
    probability = torch.sigmoid(logit).cpu().numpy()
    utility = signed_expm1(transformed_utility.cpu().numpy())
    if args.decision_source == "classifier":
        utility = probability.copy()
    elif args.decision_source == "regression":
        probability = np.ones_like(probability)
    thresholds = np.asarray([float(row["threshold"]) for row in rows])
    current_gets = latest_observed_gets(checkpoint, x, thresholds)
    trend_gets = recent_trend_gets(checkpoint, x, thresholds)
    predicted_gets = (
        trend_gets
        if args.load_source == "recent-trend"
        else current_gets
    )
    selected_indices = select_candidate_indices(
        rows,
        current_gets,
        trend_gets,
        args.candidate_top_k,
        args.candidate_min_current_ratio,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        fields = (
            "trace_id", "window_id", "bucket_id", "hotspot_probability",
            "predicted_gets", "benefit_horizon_windows",
            "requires_current_hotspot", "predicted_oracle_utility_ms",
        )
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index in selected_indices:
            row = rows[index]
            writer.writerow({
                "trace_id": row["trace_id"],
                "window_id": row["window_id"],
                "bucket_id": row["bucket_id"],
                "hotspot_probability": float(probability[index]),
                "predicted_gets": float(predicted_gets[index]),
                "benefit_horizon_windows": int(checkpoint["prediction_horizon_windows"]),
                "requires_current_hotspot": int(
                    bool(checkpoint.get("require_current_hotspot", False))
                ),
                "predicted_oracle_utility_ms": float(utility[index]),
            })
    print("architecture={}".format(checkpoint["architecture"]))
    print("predictions={}".format(len(selected_indices)))
    print(
        "positive_utility_predictions={}".format(
            int(np.sum(utility[selected_indices] > 0.0))
        )
    )
    print("load_source={}".format(args.load_source))
    print("decision_source={}".format(args.decision_source))
    print("candidate_top_k={}".format(args.candidate_top_k))
    print("csv={}".format(args.output))


if __name__ == "__main__":
    main()
